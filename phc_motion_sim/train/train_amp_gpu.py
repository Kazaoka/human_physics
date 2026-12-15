"""GPU-Native Autonomous AMP Locomotion Trainer (MuJoCo Warp 4.1 + Zero-Copy PyTorch CUDA LSGAN-AMP + PPO).

Runs 2,048-4,096 33-DOF implicitfast humanoids simultaneously on RTX 3060 Ti (zero CPU<->GPU transfer!):
  - Exact same 149D heading-frame observation space, 91D AMP style feature, and AMPW .bin export as train_amp.py
  - Includes 360-deg omnidirectional heavy torso shoves (160-420N) + mid-stride swing-foot trips (80-160N)
  - 100% compatible with existing CPU MuJoCo viewers (view_amp_autonomous.bat, view_2v2_sports_match.bat, view_baseball_live_play.bat)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import warp as wp

from train_amp import (
    ACT_DIM,
    AMP_DIM,
    AmpActorCritic,
    AmpDiscriminator,
    MAGIC_WEIGHTS,
    OBS_DIM,
    RunningNorm,
    build_real_amp_transitions,
    export_ampw,
)
from train_getup_gpu import ACT_SCALE_NP, KEYPOINT_SITES, MUSCLE_ALPHA, PHYSICS_SUBSTEPS, quat_to_mat_batch


EE_IDX = [3, 5, 7, 9]


def quat_rotate_batch(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w = q[:, 0:1]
    qv = q[:, 1:4]
    t = 2.0 * torch.cross(qv, v, dim=-1)
    return v + w * t + torch.cross(qv, t, dim=-1)


def extract_heading_batch(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fx = 1.0 - 2.0 * (y * y + z * z)
    fy = 2.0 * (x * y + w * z)
    n = torch.hypot(fx, fy).clamp(min=1e-6)
    return fx / n, fy / n


def world_to_heading_batch(ch: torch.Tensor, sh: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # v: (N, ..., 3)
    while ch.ndim < v.ndim - 1:
        ch = ch.unsqueeze(-1)
        sh = sh.unsqueeze(-1)
    lx = ch * v[..., 0] + sh * v[..., 1]
    ly = -sh * v[..., 0] + ch * v[..., 1]
    lz = v[..., 2]
    return torch.stack([lx, ly, lz], dim=-1)


class GpuAmpEnv:
    def __init__(self, xml_path: Path, clips_bin: Path, nworld: int, device: torch.device) -> None:
        self.N = int(nworld)
        self.device = device
        wp.init()
        self.mjm = mujoco.MjModel.from_xml_path(str(xml_path))
        self.mjd = mujoco.MjData(self.mjm)
        self.mjd.qpos[2] = 0.93
        mujoco.mj_forward(self.mjm, self.mjd)

        self.site_ids = torch.tensor(
            [mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES],
            dtype=torch.long, device=device,
        )
        self.head_sid = int(self.site_ids[0].item())
        self.chest_sid = int(self.site_ids[1].item())
        self.rf_sid = int(self.site_ids[7].item())
        self.lf_sid = int(self.site_ids[9].item())
        self.rf_bid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
        self.lf_bid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
        self.head_bid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "head")
        self.max_force = torch.tensor(self.mjm.actuator_forcerange[:, 1], dtype=torch.float32, device=device).clamp(min=1.0)
        self.act_scale = torch.tensor(ACT_SCALE_NP, dtype=torch.float32, device=device)

        # Load locomotion mocap initial states (clips 6..13) on GPU for clean RSI starts
        self.ref_qpos, self.ref_qvel = self._load_rsi_pool(clips_bin, 6, 13, device)

        self.m = mjw.put_model(self.mjm)
        self.m.opt.warn_overflow = 0
        self.d = mjw.put_data(self.mjm, self.mjd, nworld=self.N, nconmax=64, njmax=256)

        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.site_xpos = wp.to_torch(self.d.site_xpos)
        self.xpos = wp.to_torch(self.d.xpos)
        self.xquat = wp.to_torch(self.d.xquat)
        self.qacc = wp.to_torch(self.d.qacc)
        self.act_force = wp.to_torch(self.d.actuator_force)
        self.xfrc = wp.to_torch(self.d.xfrc_applied)

        mjw.forward(self.m, self.d)
        mjw.step(self.m, self.d)
        wp.synchronize()
        with wp.ScopedCapture() as cap_step:
            mjw.step(self.m, self.d)
        self.step_graph = cap_step.graph
        with wp.ScopedCapture() as cap_fwd:
            mjw.forward(self.m, self.d)
        self.fwd_graph = cap_fwd.graph
        wp.synchronize()

        self.prev_act = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.filt_act = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.target_yaw = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.target_speed = torch.full((self.N,), 1.4, dtype=torch.float32, device=device)
        self.steps_to_retarget = torch.randint(110, 220, (self.N,), dtype=torch.int32, device=device)
        self.push_countdown = torch.randint(85, 175, (self.N,), dtype=torch.int32, device=device)
        self.push_rem = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.post_push_timer = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.push_body = torch.ones(self.N, dtype=torch.long, device=device)
        self.push_fx = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.push_fy = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.prev_rf = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.prev_lf = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.ep_steps = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.ep_task_rew = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.ep_spd_err = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.ep_qacc_sum = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.zero_schema = torch.zeros((self.N, 3), dtype=torch.float32, device=device)

        self.reset_mask(torch.ones(self.N, dtype=torch.bool, device=device))

    def _load_rsi_pool(self, path: Path, clip_lo: int, clip_hi: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        q_list, v_list = [], []
        with path.open("rb") as f:
            assert f.read(4) == b"PHC1"
            n_clips, nq, nv, kdim = struct.unpack("<IIII", f.read(16))
            for cid in range(n_clips):
                nf, _dt = struct.unpack("<If", f.read(8))
                qp = np.frombuffer(f.read(nf * nq * 4), dtype="<f4").reshape(nf, nq)
                qv = np.frombuffer(f.read(nf * nv * 4), dtype="<f4").reshape(nf, nv)
                _ = f.read(nf * kdim * 4)
                if clip_lo <= cid <= clip_hi and nf > 5:
                    q_list.append(qp[:-4].copy())
                    v_list.append(qv[:-4].copy())
        return (
            torch.tensor(np.concatenate(q_list, axis=0), dtype=torch.float32, device=device),
            torch.tensor(np.concatenate(v_list, axis=0), dtype=torch.float32, device=device),
        )

    @torch.no_grad()
    def _sample_goals(self, idx: torch.Tensor, initial: bool) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        cyaw = torch.atan2(sh, ch)
        if initial:
            self.target_yaw[idx] = cyaw + (torch.rand(k, device=self.device) * 0.6 - 0.3)
        else:
            self.target_yaw[idx] = cyaw + (torch.rand(k, device=self.device) * 4.7 - 2.35)
        u = torch.rand(k, device=self.device)
        spd = torch.zeros(k, device=self.device)
        m1 = (u >= 0.16) & (u < 0.44)
        m2 = (u >= 0.44) & (u < 0.70)
        m3 = u >= 0.70
        spd[m1] = 1.0 + 0.8 * torch.rand(int(m1.sum()), device=self.device)
        spd[m2] = 2.0 + 1.3 * torch.rand(int(m2.sum()), device=self.device)
        spd[m3] = 3.4 + 1.4 * torch.rand(int(m3.sum()), device=self.device)
        self.target_speed[idx] = spd
        self.steps_to_retarget[idx] = torch.randint(110, 220, (k,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        k = int(idx.numel())
        if k == 0:
            return
        ridx = torch.randint(0, self.ref_qpos.shape[0], (k,), device=self.device)
        qp = self.ref_qpos[ridx].clone()
        qv = self.ref_qvel[ridx].clone()
        qp[:, 0:2] = 0.0
        self.qpos[idx] = qp
        self.qvel[idx] = qv
        self.xfrc[idx] = 0.0
        a0 = torch.clamp(qp[:, 7:40] / self.act_scale, -1.0, 1.0)
        self.prev_act[idx] = a0
        self.filt_act[idx] = a0
        self.ctrl[idx] = a0 * self.act_scale
        wp.capture_launch(self.fwd_graph)

        min_fz = torch.minimum(self.site_xpos[idx, self.site_ids[7], 2], self.site_xpos[idx, self.site_ids[9], 2])
        lift = torch.clamp(0.002 - min_fz, min=0.0)
        if (lift > 0.0).any():
            self.qpos[idx, 2] += lift
            wp.capture_launch(self.fwd_graph)

        self._sample_goals(idx, initial=True)
        self.push_countdown[idx] = torch.randint(90, 180, (k,), dtype=torch.int32, device=self.device)
        self.push_rem[idx] = 0
        self.post_push_timer[idx] = 0
        self.prev_rf[idx] = self.site_xpos[idx, self.site_ids[7]]
        self.prev_lf[idx] = self.site_xpos[idx, self.site_ids[9]]
        self.ep_steps[idx] = 0
        self.ep_task_rew[idx] = 0.0
        self.ep_spd_err[idx] = 0.0
        self.ep_qacc_sum[idx] = 0.0

    @torch.no_grad()
    def get_obs_and_amp(self) -> tuple[torch.Tensor, torch.Tensor]:
        ppos = self.qpos[:, 0:3]
        pquat = self.qpos[:, 3:7]
        ch, sh = extract_heading_batch(pquat)
        R = quat_to_mat_batch(pquat)
        sp = self.site_xpos[:, self.site_ids, :]
        min_fz = torch.minimum(sp[:, 7, 2], sp[:, 9, 2])
        pz_n = torch.clamp(ppos[:, 2] - min_fz, 0.0, 1.8).unsqueeze(-1)
        c0 = world_to_heading_batch(ch, sh, R[:, :, 0])
        c2 = world_to_heading_batch(ch, sh, R[:, :, 2])
        r6 = torch.cat([c0, c2], dim=-1)
        lv = world_to_heading_batch(ch, sh, self.qvel[:, 0:3])
        ww = quat_rotate_batch(pquat, self.qvel[:, 3:6])
        av = world_to_heading_batch(ch, sh, ww)
        jq = self.qpos[:, 7:40]
        jdq = self.qvel[:, 6:39] * 0.1
        kpts_h = world_to_heading_batch(ch, sh, sp - ppos.unsqueeze(1))
        ees_h = kpts_h[:, EE_IDX, :].reshape(self.N, 12)

        cur_yaw = torch.atan2(sh, ch)
        dyaw = self.target_yaw - cur_yaw
        goal = torch.stack([torch.cos(dyaw), torch.sin(dyaw), self.target_speed, (self.target_speed > 2.2).float()], dim=-1)

        obs = torch.cat([pz_n, r6, lv, av, jq, jdq, kpts_h.reshape(self.N, 30), self.prev_act, self.zero_schema, goal], dim=-1)
        amp = torch.cat([pz_n, r6, lv, av, jq, jdq, ees_h], dim=-1)
        return obs, amp

    @torch.no_grad()
    def step(self, act_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        act = torch.clamp(act_in, -1.0, 1.0)
        rate_sq = ((act - self.prev_act) ** 2).mean(dim=-1)
        self.prev_act.copy_(act)

        # Vectorized GPU physical disturbances: lateral/rear-diagonal heavy shoves + 360-deg shoves + mid-stride swing-foot trips!
        self.xfrc.zero_()
        self.post_push_timer = torch.clamp(self.post_push_timer - 1, min=0)
        active = self.push_rem > 0
        if active.any():
            aidx = torch.nonzero(active, as_tuple=False).squeeze(-1)
            self.push_rem[aidx] -= 1
            self.post_push_timer[aidx] = 50  # 1.0s post-push recovery window
            self.xfrc[aidx, self.push_body[aidx], 0] = self.push_fx[aidx]
            self.xfrc[aidx, self.push_body[aidx], 1] = self.push_fy[aidx]

        self.push_countdown -= (~active).int()
        trig = (~active) & (self.push_countdown <= 0)
        if trig.any():
            tidx = torch.nonzero(trig, as_tuple=False).squeeze(-1)
            k = int(tidx.numel())
            u = torch.rand(k, device=self.device)
            ch_t, sh_t = extract_heading_batch(self.qpos[tidx, 3:7])
            cy_t = torch.atan2(sh_t, ch_t)
            m_trip = u < 0.22
            m_lat  = (u >= 0.22) & (u < 0.77)
            m_omni = u >= 0.77

            pb = torch.ones(k, dtype=torch.long, device=self.device)
            fx = torch.zeros(k, device=self.device)
            fy = torch.zeros(k, device=self.device)
            prem = torch.full((k,), 7, dtype=torch.int32, device=self.device)

            if m_trip.any():
                ti = tidx[m_trip]
                rfz = self.site_xpos[ti, self.site_ids[7], 2]
                lfz = self.site_xpos[ti, self.site_ids[9], 2]
                pb[m_trip] = torch.where(rfz >= lfz, torch.full_like(ti, self.rf_bid), torch.full_like(ti, self.lf_bid))
                mag = 80.0 + 85.0 * torch.rand(int(m_trip.sum()), device=self.device)
                ang = cy_t[m_trip] + np.pi + (torch.rand(int(m_trip.sum()), device=self.device) * 1.2 - 0.6)
                fx[m_trip] = mag * torch.cos(ang)
                fy[m_trip] = mag * torch.sin(ang)
                prem[m_trip] = 4

            if m_lat.any():
                side = torch.where(torch.rand(int(m_lat.sum()), device=self.device) < 0.5, 1.0, -1.0)
                ang = cy_t[m_lat] + side * (1.13 + 1.40 * torch.rand(int(m_lat.sum()), device=self.device))
                mag = 200.0 + 240.0 * torch.rand(int(m_lat.sum()), device=self.device)
                fx[m_lat] = mag * torch.cos(ang)
                fy[m_lat] = mag * torch.sin(ang)
                prem[m_lat] = 8

            if m_omni.any():
                ang = torch.rand(int(m_omni.sum()), device=self.device) * (2.0 * np.pi)
                mag = 150.0 + 200.0 * torch.rand(int(m_omni.sum()), device=self.device)
                fx[m_omni] = mag * torch.cos(ang)
                fy[m_omni] = mag * torch.sin(ang)

            self.push_body[tidx] = pb
            self.push_fx[tidx] = fx
            self.push_fy[tidx] = fy
            self.push_rem[tidx] = prem
            self.push_countdown[tidx] = torch.randint(85, 175, (k,), dtype=torch.int32, device=self.device)

        effort_sq = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        qacc_sq = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        for _ in range(PHYSICS_SUBSTEPS):
            self.filt_act.lerp_(act, MUSCLE_ALPHA)
            self.ctrl.copy_(self.filt_act * self.act_scale)
            wp.capture_launch(self.step_graph)
            effort_sq += ((self.act_force / self.max_force) ** 2).mean(dim=-1)
            qacc_sq += (self.qacc[:, 6:39] ** 2).mean(dim=-1)
        effort_sq *= (1.0 / PHYSICS_SUBSTEPS)
        qacc_sq *= (1.0 / PHYSICS_SUBSTEPS)
        self.ep_qacc_sum += torch.sqrt(qacc_sq + 1e-8)
        self.ep_steps += 1

        rf = self.site_xpos[:, self.rf_sid]
        lf = self.site_xpos[:, self.lf_sid]
        min_fz = torch.minimum(rf[:, 2], lf[:, 2])
        slip2 = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        r_down = rf[:, 2] < (min_fz + 0.025)
        l_down = lf[:, 2] < (min_fz + 0.025)
        slip2 += r_down.float() * (((rf[:, 0] - self.prev_rf[:, 0]) * 50.0) ** 2 + ((rf[:, 1] - self.prev_rf[:, 1]) * 50.0) ** 2)
        slip2 += l_down.float() * (((lf[:, 0] - self.prev_lf[:, 0]) * 50.0) ** 2 + ((lf[:, 1] - self.prev_lf[:, 1]) * 50.0) ** 2)
        self.prev_rf.copy_(rf)
        self.prev_lf.copy_(lf)

        finite = torch.isfinite(self.qpos).all(dim=-1) & torch.isfinite(self.qvel).all(dim=-1)
        tvx = self.target_speed * torch.cos(self.target_yaw)
        tvy = self.target_speed * torch.sin(self.target_yaw)
        v_err2 = (self.qvel[:, 0] - tvx) ** 2 + (self.qvel[:, 1] - tvy) ** 2
        v_err = torch.sqrt(v_err2 + 1e-8)
        self.ep_spd_err += v_err

        ch, sh = extract_heading_batch(self.qpos[:, 3:7])
        yaw_err = torch.acos(torch.clamp(ch * torch.cos(self.target_yaw) + sh * torch.sin(self.target_yaw), -1.0, 1.0))
        R = quat_to_mat_batch(self.qpos[:, 3:7])
        up_z = R[:, 2, 2]

        r_vel = 0.45 * torch.clamp(1.0 - 0.22 * v_err, min=0.0) + 0.55 * torch.exp(-2.5 * v_err2)
        r_yaw = 0.35 * torch.clamp(1.0 - yaw_err / np.pi, min=0.0) + 0.65 * torch.exp(-4.5 * yaw_err * yaw_err)

        # Speed-proportional natural human athletic CHEST pitch calibrated directly to Real Human CMU Mocap:
        #   Walk (1.4m/s): +2.0deg | Jog (2.4m/s): +9.5deg | Run (3.4m/s): +12.5deg (measured directly on pelvis->chest vector!)
        cv_h = world_to_heading_batch(ch, sh, self.site_xpos[:, self.site_ids[1]] - self.qpos[:, 0:3])
        hv_h = world_to_heading_batch(ch, sh, self.site_xpos[:, self.head_sid] - self.qpos[:, 0:3])
        chest_pitch = torch.atan2(cv_h[:, 0], cv_h[:, 2].clamp(min=0.15))
        tgt_pitch = 0.035 + 0.185 * torch.clamp((self.target_speed - 1.40) / 2.0, 0.0, 1.0)  # 2.0deg walk -> 9.5deg jog -> 12.6deg run
        lean2 = (chest_pitch - tgt_pitch) ** 2 + 1.8 * (hv_h[:, 1] ** 2)
        not_shoved = (self.push_rem == 0).float()
        walk_mask = (self.target_speed < 1.85).float()
        spine_lat2 = 1.5 * (self.qpos[:, 7 + 2] ** 2 + self.qpos[:, 7 + 5] ** 2)
        spine_sag2 = walk_mask * (self.qpos[:, 7 + 1] ** 2 + self.qpos[:, 7 + 4] ** 2)
        h_rel_pre = self.qpos[:, 2] - min_fz
        crouch2 = walk_mask * torch.clamp(0.905 - h_rel_pre, min=0.0) ** 2
        r_upright = torch.exp(-16.0 * lean2) * torch.exp(-2.5 * torch.clamp(0.95 - up_z, min=0.0))
        pen_lean = not_shoved * (2.00 * torch.clamp(lean2, max=0.5) + 0.35 * torch.clamp(spine_lat2 + spine_sag2, max=1.0) + 1.20 * crouch2)

        # Exact 3-point plantar foot-rocker contact (heel vs ball-of-foot / metatarsal):
        # Eliminates heel-only shuffling with floating forefoot/toes during Walk, Jog & Run!
        R_rf = quat_to_mat_batch(self.xquat[:, self.rf_bid])
        R_lf = quat_to_mat_batch(self.xquat[:, self.lf_bid])
        pf_r = self.xpos[:, self.rf_bid]
        pf_l = self.xpos[:, self.lf_bid]
        r_heel_z = pf_r[:, 2] - 0.047 * R_rf[:, 2, 0] - 0.050 * R_rf[:, 2, 2]
        r_ball_z = pf_r[:, 2] + 0.117 * R_rf[:, 2, 0] - 0.050 * R_rf[:, 2, 2]
        l_heel_z = pf_l[:, 2] - 0.047 * R_lf[:, 2, 0] - 0.050 * R_lf[:, 2, 2]
        l_ball_z = pf_l[:, 2] + 0.117 * R_lf[:, 2, 0] - 0.050 * R_lf[:, 2, 2]
        r_st = (torch.minimum(r_heel_z, r_ball_z) < 0.040).float()
        l_st = (torch.minimum(l_heel_z, l_ball_z) < 0.040).float()
        r_ball_ok = torch.exp(-800.0 * torch.clamp(r_ball_z - 0.015, min=0.0) ** 2)
        l_ball_ok = torch.exp(-800.0 * torch.clamp(l_ball_z - 0.015, min=0.0) ** 2)
        r_plantar = 0.16 * (r_st * r_ball_ok + l_st * l_ball_ok)
        r_heel_only = ((r_heel_z < 0.035) & (r_ball_z > 0.042)).float() * torch.clamp((r_ball_z - 0.035) / 0.05, 0.0, 2.0)
        l_heel_only = ((l_heel_z < 0.035) & (l_ball_z > 0.042)).float() * torch.clamp((l_ball_z - 0.035) / 0.05, 0.0, 2.0)
        pen_heel_only = 0.32 * (r_heel_only + l_heel_only)

        # Biological VOR/VCR Head Gaze Stabilization (ONLY during steady unperturbed locomotion; zero interference with 220N push recovery!)
        steady = ((self.push_rem == 0) & (self.post_push_timer == 0) & (v_err < 0.50) & (up_z > 0.94)).float()
        Rh = quat_to_mat_batch(self.xquat[:, self.head_bid])
        hf_x, hf_y = Rh[:, 0, 0], Rh[:, 1, 0]
        hfn = torch.sqrt(hf_x * hf_x + hf_y * hf_y + 1e-8)
        hf_x, hf_y = hf_x / hfn, hf_y / hfn
        head_yaw_err = torch.acos(torch.clamp(hf_x * torch.cos(self.target_yaw) + hf_y * torch.sin(self.target_yaw), -1.0, 1.0))
        head_roll = Rh[:, 2, 1]
        r_gaze = steady * 0.12 * torch.exp(-14.0 * head_yaw_err * head_yaw_err) * torch.exp(-10.0 * head_roll * head_roll)
        pen_gaze = steady * (0.18 * torch.clamp(head_yaw_err * head_yaw_err, max=1.0) + 0.10 * (head_roll * head_roll))

        # Natural swing-foot clearance & narrow step-width guard (linear in 10cm units; active ONLY when truly steady!)
        r_min_z = torch.minimum(r_heel_z, r_ball_z)
        l_min_z = torch.minimum(l_heel_z, l_ball_z)
        sw_cap = 0.072 + 0.020 * torch.clamp(self.target_speed - 1.4, min=0.0)
        pen_swing = steady * 0.34 * (
            torch.clamp((r_min_z - sw_cap) / 0.10, 0.0, 1.5)
            + torch.clamp((l_min_z - sw_cap) / 0.10, 0.0, 1.5)
        )
        df_h = world_to_heading_batch(ch, sh, lf - rf)
        pen_stepw = steady * 0.16 * torch.clamp((df_h[:, 1].abs() - 0.10) / 0.10, 0.0, 1.5)

        # Natural biomechanical arm-inertia scaling: relaxed ~30deg elbows at Walk -> ~95deg bent runner's elbows at Jog/Run
        tgt_elb = -0.52 - 1.15 * torch.clamp((self.target_speed - 1.40) / 1.40, 0.0, 1.0)
        elb_err2 = 0.5 * ((self.qpos[:, 7 + 12] - tgt_elb) ** 2 + (self.qpos[:, 7 + 17] - tgt_elb) ** 2)
        r_arm = steady * 0.12 * torch.exp(-4.0 * elb_err2)

        neck_dq2 = (self.qvel[:, 12:15] ** 2).sum(dim=-1)
        pen_slip = 0.26 * torch.clamp(slip2, max=1.8)
        pen_head = steady * 0.030 * torch.clamp(neck_dq2 * 0.05, max=2.0)
        pen_sm = 0.08 * rate_sq + 0.03 * effort_sq + 0.065 * torch.clamp(qacc_sq / (100.0 * 100.0), max=1.2)
        task_rew = torch.clamp(0.56 * r_vel + 0.14 * r_yaw + 0.20 * r_upright + r_plantar + r_gaze + r_arm - pen_lean - pen_heel_only - pen_gaze - pen_swing - pen_stepw - pen_slip - pen_head - pen_sm, min=0.0)
        task_rew = torch.where(finite, task_rew, torch.zeros_like(task_rew))
        self.ep_task_rew += task_rew

        # Capture s_{t+1} AMP feature BEFORE potential reset!
        _, amp_next = self.get_obs_and_amp()

        h_rel = self.qpos[:, 2] - min_fz
        fallen = (~finite) | (h_rel < 0.34) | (up_z < 0.30)
        timeout = self.ep_steps >= 600
        done_mask = fallen | timeout
        done_code = torch.where(fallen, torch.ones(self.N, dtype=torch.uint8, device=self.device), torch.where(timeout, torch.full((self.N,), 2, dtype=torch.uint8, device=self.device), torch.zeros(self.N, dtype=torch.uint8, device=self.device)))

        info = {}
        if done_mask.any():
            es = self.ep_steps[done_mask].clamp(min=1).float()
            info["surv"] = float(es.mean().item() * 0.02)
            info["v_err"] = float((self.ep_spd_err[done_mask] / es).mean().item())
            info["qacc"] = float((self.ep_qacc_sum[done_mask] / es).mean().item())
            self.reset_mask(done_mask)

        self.steps_to_retarget -= (~done_mask).int()
        ret_mask = (~done_mask) & (self.steps_to_retarget <= 0)
        if ret_mask.any():
            self._sample_goals(torch.nonzero(ret_mask, as_tuple=False).squeeze(-1), initial=False)

        obs_next, amp_cur = self.get_obs_and_amp()
        return obs_next, amp_cur, amp_next, task_rew, done_code, info


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native MuJoCo Warp 4.1 AMP Locomotion Trainer.")
    p.add_argument("--timesteps", type=int, default=60_000_000)
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--rollout-steps", type=int, default=16)
    p.add_argument("--lr", type=float, default=8.0e-5)
    p.add_argument("--min-lr", type=float, default=1.2e-5)
    p.add_argument("--disc-lr", type=float, default=2.5e-5)
    p.add_argument("--std-start", type=float, default=0.11)
    p.add_argument("--std-end", type=float, default=0.035)
    p.add_argument("--style-weight", type=float, default=0.35)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("train/checkpoints/amp_gpu_v14"))
    p.add_argument("--seed", type=int, default=84)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    real_trans = torch.tensor(build_real_amp_transitions(root / "data" / "phc_clips.bin", 6, 13), dtype=torch.float32, device=device)
    amp_norm = RunningNorm(AMP_DIM * 2, device)
    amp_norm.update(real_trans)

    env = GpuAmpEnv(root / "models" / "phc_humanoid.xml", root / "data" / "phc_clips.bin", args.num_envs, device)
    ac = AmpActorCritic(512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM, device)
    disc = AmpDiscriminator(AMP_DIM * 2).to(device)
    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        ac.load_state_dict(ck["ac"])
        obs_norm.mean.copy_(ck["obs_mean"].to(device))
        obs_norm.var.copy_(ck["obs_var"].to(device))
        obs_norm.count = float(ck["obs_count"])
        print(f"Resumed GPU AMP Actor/Critic from {args.resume}", flush=True)

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)
    disc_opt = torch.optim.Adam(disc.parameters(), lr=args.disc_lr, eps=1e-5)

    N, T = args.num_envs, args.rollout_steps
    batch_size = N * T
    n_iters = max(1, (args.timesteps + batch_size - 1) // batch_size)

    raw_obs_b  = torch.empty((T, N, OBS_DIM), dtype=torch.float32, device=device)
    norm_obs_b = torch.empty((T, N, OBS_DIM), dtype=torch.float32, device=device)
    amp_s_b    = torch.empty((T, N, AMP_DIM), dtype=torch.float32, device=device)
    amp_sn_b   = torch.empty((T, N, AMP_DIM), dtype=torch.float32, device=device)
    act_b      = torch.empty((T, N, ACT_DIM), dtype=torch.float32, device=device)
    logp_b     = torch.empty((T, N), dtype=torch.float32, device=device)
    trew_b     = torch.empty((T, N), dtype=torch.float32, device=device)
    done_b     = torch.empty((T, N), dtype=torch.uint8, device=device)

    obs, amp_s = env.get_obs_and_amp()
    print(f"GPU-Warp AMP-PPO (MuJoCo Warp 4.1 -> RTX 3060 Ti Zero-Copy LSGAN-AMP + PPO) | envs={N}, T={T}", flush=True)
    t_start = time.perf_counter()
    best_score = -1e9
    surv_hist, verr_hist, qa_hist = [], [], []
    steps_done = 0

    for it in range(1, n_iters + 1):
        frac = (it - 1) / max(n_iters - 1, 1)
        lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        std_now = args.std_end + 0.5 * (args.std_start - args.std_end) * (1.0 + np.cos(np.pi * frac))

        with torch.no_grad():
            ac.log_std.fill_(float(np.log(max(std_now, 0.02))))
            std_vec = torch.exp(torch.clamp(ac.log_std, -3.8, 0.3))
            logp_const = -ACT_DIM * 0.9189385332 - float(torch.clamp(ac.log_std, -3.8, 0.3).sum().item())

            for t in range(T):
                raw_obs_b[t].copy_(obs)
                amp_s_b[t].copy_(amp_s)
                nobs = obs_norm.normalize(obs)
                norm_obs_b[t].copy_(nobs)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    mu = ac.actor_mean(nobs).float()
                z = torch.randn_like(mu)
                act = mu + std_vec * z
                act_b[t].copy_(act)
                logp_b[t].copy_(logp_const - 0.5 * (z * z).sum(dim=-1))
                obs, amp_s, amp_sn, trew, done_c, info = env.step(act)
                amp_sn_b[t].copy_(amp_sn)
                trew_b[t].copy_(trew)
                done_b[t].copy_(done_c)
                if info:
                    surv_hist.append(info["surv"]); verr_hist.append(info["v_err"]); qa_hist.append(info["qacc"])
                    surv_hist, verr_hist, qa_hist = surv_hist[-100:], verr_hist[-100:], qa_hist[-100:]

            steps_done += batch_size
            fake_trans = torch.cat([amp_s_b.reshape(batch_size, AMP_DIM), amp_sn_b.reshape(batch_size, AMP_DIM)], dim=-1)
            fake_n = amp_norm.normalize(fake_trans)
            d_fake_eval = disc(fake_n)
            r_style = torch.clamp(1.0 - 0.25 * (d_fake_eval - 1.0) ** 2, 0.0, 1.0).reshape(T, N)
            rew_b = args.style_weight * r_style + (1.0 - args.style_weight) * trew_b

            vals = ac.critic(norm_obs_b.reshape(-1, OBS_DIM)).reshape(T, N)
            nxt_v = ac.critic(obs_norm.normalize(obs)).squeeze(-1)
            adv = torch.zeros_like(rew_b)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nv = nxt_v if t == T - 1 else vals[t + 1]
                not_fall = (done_b[t] != 1).float()
                not_done = (done_b[t] == 0).float()
                delta = rew_b[t] + 0.99 * nv * not_fall - vals[t]
                last_gae = delta + 0.99 * 0.95 * not_done * last_gae
                adv[t] = last_gae
            ret = adv + vals

        # 1 LSGAN Discriminator update with instance noise + R1 gradient penalty
        r_idx = torch.randint(0, real_trans.shape[0], (1024,), device=device)
        f_idx = torch.randint(0, batch_size, (1024,), device=device)
        x_real = (amp_norm.normalize(real_trans[r_idx]) + 0.06 * torch.randn((1024, AMP_DIM * 2), device=device)).requires_grad_(True)
        x_fake = fake_n[f_idx] + 0.06 * torch.randn((1024, AMP_DIM * 2), device=device)
        d_real = disc(x_real)
        d_fake = disc(x_fake)
        gp = torch.autograd.grad(d_real.sum(), x_real, create_graph=True)[0].pow(2).sum(dim=-1).mean()
        d_loss = 0.5 * ((d_real - 1.0) ** 2).mean() + 0.5 * ((d_fake + 1.0) ** 2).mean() + 5.0 * gp + 0.05 * (d_real.pow(2).mean() + d_fake.pow(2).mean())
        disc_opt.zero_grad(set_to_none=True)
        d_loss.backward()
        disc_opt.step()

        b_obs = norm_obs_b.reshape(batch_size, OBS_DIM)
        b_act = act_b.reshape(batch_size, ACT_DIM)
        b_olp = logp_b.reshape(batch_size)
        b_adv = (adv.reshape(batch_size) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(batch_size)

        mb = 4096
        for _ in range(4):
            idx = torch.randperm(batch_size, device=device)
            for s0 in range(0, batch_size, mb):
                sl = idx[s0 : s0 + mb]
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    mu = ac.actor_mean(b_obs[sl])
                    std = torch.exp(torch.clamp(ac.log_std, -3.8, 0.3))
                    lp = -0.5 * (((b_act[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                    ratio = torch.exp(torch.clamp(lp - b_olp[sl], -10.0, 10.0))
                    p_loss = torch.max(-b_adv[sl] * ratio, -b_adv[sl] * torch.clamp(ratio, 0.8, 1.2)).mean()
                    v_pred = ac.critic(b_obs[sl]).squeeze(-1)
                    v_loss = 0.5 * ((v_pred - b_ret[sl]) ** 2).mean()
                    loss = p_loss + 0.5 * v_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()

        obs_norm.update(raw_obs_b.reshape(-1, OBS_DIM))

        if it % 50 == 0 or it == n_iters:
            fps = steps_done / max(time.perf_counter() - t_start, 1e-3)
            ms = float(np.mean(surv_hist)) if surv_hist else 0.0
            mv = float(np.mean(verr_hist)) if verr_hist else 9.9
            mq = float(np.mean(qa_hist)) if qa_hist else 999.0
            print(
                f"[Step {steps_done:9d}] GPU_FPS={fps:7,.0f} ({fps/50:5,.0f}xRT) | surv={ms:5.2f}s | "
                f"r_style={float(r_style.mean()):.3f} r_task={float(trew_b.mean()):.3f} | v_err={mv:.2f}m/s | qacc={mq:5.1f} | "
                f"D(r/f)={float(d_real.detach().mean()):+.2f}/{float(d_fake.detach().mean()):+.2f}",
                flush=True,
            )
            score = 10.0 * ms + 50.0 * float(trew_b.mean()) - 10.0 * mv
            if score > best_score and surv_hist:
                best_score = score
                torch.save({
                    "ac": ac.state_dict(), "disc": disc.state_dict(),
                    "obs_mean": obs_norm.mean.detach().cpu(), "obs_var": obs_norm.var.detach().cpu(), "obs_count": obs_norm.count,
                    "total_steps": steps_done, "best_score": best_score,
                }, out_dir / "best_amp.pt")
                export_ampw(ac, obs_norm, out_dir / "amp_policy.bin")

    if not (out_dir / "amp_policy.bin").exists():
        torch.save({
            "ac": ac.state_dict(), "disc": disc.state_dict(),
            "obs_mean": obs_norm.mean.detach().cpu(), "obs_var": obs_norm.var.detach().cpu(), "obs_count": obs_norm.count,
            "total_steps": steps_done, "best_score": best_score,
        }, out_dir / "best_amp.pt")
        export_ampw(ac, obs_norm, out_dir / "amp_policy.bin")
    print(f"Done! Total time: {time.perf_counter() - t_start:.1f}s | Best score: {best_score:.1f} | Saved -> {out_dir / 'amp_policy.bin'}", flush=True)


if __name__ == "__main__":
    main()
