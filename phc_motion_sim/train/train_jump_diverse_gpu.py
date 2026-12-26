"""GPU-Native Pure-Physics Diverse Jump Trainer (149D AMPW, MuJoCo Warp 4.1 + RTX 3060 Ti).

Trains ONE unified, style-conditioned pure-physics `jump_policy.bin` covering 5 distinct human jumps
via unused padding slots `obs[142:145]` (0,0,0 keeps backward-compatible running HURDLE default!):
  0 HURDLE   [0, 0, 0]: Walking/Jogging/Sprinting obstacle hurdle leap over fallen agents (high SPR survival!)
  1 VERTICAL [1, 0, 0]: Standing vertical countermovement jump (minimal drift, clean soft landing)
  2 TUCK     [0, 1, 0]: High explosive knee-tuck jump (both knees tucked high mid-air!)
  3 BROAD    [0, 0, 1]: Long horizontal broad/long jump (from standstill / slow approach)
  4 SPIN180  [1, 1, 0]: Upright 180-degree turn-twist jump (rotates cleanly mid-air & sticks landing!)

Pure FP32 throughout (ZERO bfloat16 autocast per TRAINING_PLAYBOOK_LESSONS.md!).
Zero external forces, zero fake vertical boost, zero scripted animation!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import time

import mujoco
import numpy as np
import torch
import torch.nn as nn
import warp as wp

import diagnose_v220_issues as D
from eval_amp import KEYPOINT_SITES
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, export_ampw
from train_amp_gpu import GpuAmpEnv, PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch, world_to_heading_batch
from train_amp_sym_gpu import build_amp_mirror_maps
from train_getup_gpu import MUSCLE_ALPHA


# Verified upright clip groups in data/jump_clips_v2.bin (EXCLUDING flips c25/c26 up_z=-0.78!)
CLIPS_HURDLE   = (7, 8, 13, 14)
CLIPS_VERTICAL = (0, 1, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24)
CLIPS_TUCK     = (2, 3, 11)
CLIPS_BROAD    = (4, 5, 6, 7, 8, 10)
CLIPS_ALL_AMP  = tuple(sorted(set(CLIPS_HURDLE + CLIPS_VERTICAL + CLIPS_TUCK + CLIPS_BROAD)))
APPROACH_LOCO_CLIPS = (6, 7, 8, 9, 10, 11, 12, 13)

STYLE_CODES = torch.tensor([
    [0.0, 0.0, 0.0],  # 0 HURDLE
    [1.0, 0.0, 0.0],  # 1 VERTICAL
    [0.0, 1.0, 0.0],  # 2 TUCK
    [0.0, 0.0, 1.0],  # 3 BROAD
    [1.0, 1.0, 0.0],  # 4 SPIN180
], dtype=torch.float32)

STYLE_NAMES = ("HURDLE", "VERTICAL", "TUCK", "BROAD", "SPIN180")


def load_clip_group(path: Path, clip_ids: tuple[int, ...], device: torch.device, max_frac: float = 0.85, max_frames_per_clip: int = 240):
    q_list, v_list = [], []
    with path.open("rb") as f:
        assert f.read(4) == b"PHC1"
        n_clips, nq, nv, kdim = struct.unpack("<IIII", f.read(16))
        for cid in range(n_clips):
            nf, _dt = struct.unpack("<If", f.read(8))
            qp = np.frombuffer(f.read(nf * nq * 4), dtype="<f4").reshape(nf, nq)
            qv = np.frombuffer(f.read(nf * nv * 4), dtype="<f4").reshape(nf, nv)
            _ = f.read(nf * kdim * 4)
            if cid in clip_ids and nf > 8:
                end = min(max_frames_per_clip, max(5, int(nf * max_frac)))
                q_list.append(qp[:end].copy())
                v_list.append(qv[:end].copy())
    return (
        torch.tensor(np.concatenate(q_list, axis=0), dtype=torch.float32, device=device),
        torch.tensor(np.concatenate(v_list, axis=0), dtype=torch.float32, device=device),
    )


def build_diverse_amp_transitions(path: Path, clip_ids: tuple[int, ...]) -> np.ndarray:
    ee_idx = (3, 5, 7, 9)
    pairs = []
    with path.open("rb") as f:
        assert f.read(4) == b"PHC1"
        n_clips, nq, nv, kdim = struct.unpack("<IIII", f.read(16))
        for cid in range(n_clips):
            nf, _dt = struct.unpack("<If", f.read(8))
            qp = np.frombuffer(f.read(nf * nq * 4), dtype="<f4").reshape(nf, nq)
            qv = np.frombuffer(f.read(nf * nv * 4), dtype="<f4").reshape(nf, nv)
            kp = np.frombuffer(f.read(nf * kdim * 4), dtype="<f4").reshape(nf, 10, 3)
            if cid not in clip_ids or nf < 6:
                continue
            # Cap super-long repeated hop clip c11 so it doesn't dominate AMP
            nf_use = min(nf, 320)
            feats = np.empty((nf_use, AMP_DIM), dtype=np.float32)
            up_ok = np.ones(nf_use, dtype=bool)
            for t in range(nf_use):
                p = qp[t, 0:3]
                q = qp[t, 3:7]
                R = D.quat_to_mat(q)
                up_ok[t] = (R[2, 2] > 0.65)
                hl = math.hypot(R[0, 0], R[1, 0])
                ch, sh = (R[0, 0] / hl, R[1, 0] / hl) if hl > 1e-6 else (1.0, 0.0)
                min_fz = min(float(kp[t, 7, 2]), float(kp[t, 9, 2]))
                c0 = np.array([ch * R[0, 0] + sh * R[1, 0], -sh * R[0, 0] + ch * R[1, 0], R[2, 0]])
                c2 = np.array([ch * R[0, 2] + sh * R[1, 2], -sh * R[0, 2] + ch * R[1, 2], R[2, 2]])
                lv_w = qv[t, 0:3]
                lv = np.array([ch * lv_w[0] + sh * lv_w[1], -sh * lv_w[0] + ch * lv_w[1], lv_w[2]])
                w, x, y, z = q
                loc_av = qv[t, 3:6]
                qv3 = np.array([x, y, z], dtype=np.float64)
                tt = 2.0 * np.cross(qv3, loc_av)
                ww = loc_av + w * tt + np.cross(qv3, tt)
                av = np.array([ch * ww[0] + sh * ww[1], -sh * ww[0] + ch * ww[1], ww[2]])
                ees = []
                for ei in ee_idx:
                    rel = kp[t, ei] - p
                    ees.extend([ch * rel[0] + sh * rel[1], -sh * rel[0] + ch * rel[1], rel[2]])
                k = 0
                feats[t, k] = np.clip(p[2] - min_fz, 0.0, 1.8); k += 1
                feats[t, k:k+3] = c0; k += 3
                feats[t, k:k+3] = c2; k += 3
                feats[t, k:k+3] = lv; k += 3
                feats[t, k:k+3] = av; k += 3
                feats[t, k:k+33] = qp[t, 7:40]; k += 33
                feats[t, k:k+33] = qv[t, 6:39] * 0.1; k += 33
                feats[t, k:k+12] = ees
            rfz = kp[:nf_use, 7, 2]; lfz = kp[:nf_use, 9, 2]
            air = np.minimum(rfz, lfz) > 0.12
            for t in range(nf_use - 1):
                if not (up_ok[t] and up_ok[t + 1]):
                    continue
                pair = np.concatenate([feats[t], feats[t + 1]], axis=0)
                reps = 3 if (air[t] or air[t + 1]) else 1
                for _ in range(reps):
                    pairs.append(pair)
    arr = np.asarray(pairs, dtype=np.float32)
    print(f"Loaded {len(arr)} clean upright diverse jump AMP transitions from {len(clip_ids)} clips", flush=True)
    return arr


class GpuDiverseJumpEnv(GpuAmpEnv):
    def __init__(self, xml_path: Path, jump_clips: Path, loco_clips: Path, nworld: int, device: torch.device) -> None:
        # Allocate ALL child state before super().__init__() triggers reset_mask!
        self.style_codes_dev = STYLE_CODES.to(device)
        self.q_hurdle, self.v_hurdle = load_clip_group(jump_clips, CLIPS_HURDLE, device, max_frac=0.72)
        self.q_vert, self.v_vert     = load_clip_group(jump_clips, CLIPS_VERTICAL, device, max_frac=0.70, max_frames_per_clip=140)
        self.q_tuck, self.v_tuck     = load_clip_group(jump_clips, CLIPS_TUCK, device, max_frac=0.75, max_frames_per_clip=180)
        self.q_broad, self.v_broad   = load_clip_group(jump_clips, CLIPS_BROAD, device, max_frac=0.75)
        self.q_loco, self.v_loco     = load_clip_group(loco_clips, APPROACH_LOCO_CLIPS, device, max_frac=0.95)

        self.style = torch.zeros(nworld, dtype=torch.int64, device=device)
        self.spin_sign = torch.ones(nworld, dtype=torch.float32, device=device)
        self.start_yaw = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.prev_yaw = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.cum_yaw = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.best_spin = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.best_clear = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.best_pz = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.best_tuck_kn = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.best_broad_d = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.had_air = torch.zeros(nworld, dtype=torch.bool, device=device)
        self.air_steps = torch.zeros(nworld, dtype=torch.int32, device=device)
        self.landed = torch.zeros(nworld, dtype=torch.bool, device=device)
        self.land_steps = torch.zeros(nworld, dtype=torch.int32, device=device)
        self.start_x = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.start_y = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.goal_dir_x = torch.ones(nworld, dtype=torch.float32, device=device)
        self.goal_dir_y = torch.zeros(nworld, dtype=torch.float32, device=device)

        # Clean standing pose qpos for realistic IDLE -> JUMP transitions!
        m_tmp = mujoco.MjModel.from_xml_path(str(xml_path))
        self.r_knee_qidx = 7 + int(m_tmp.jnt_qposadr[mujoco.mj_name2id(m_tmp, mujoco.mjtObj.mjOBJ_JOINT, "r_knee")] - 7)
        self.l_knee_qidx = 7 + int(m_tmp.jnt_qposadr[mujoco.mj_name2id(m_tmp, mujoco.mjtObj.mjOBJ_JOINT, "l_knee")] - 7)
        # Verify knee qpos indices explicitly
        print(f"Knee qpos indices: R={self.r_knee_qidx} L={self.l_knee_qidx}", flush=True)
        super().__init__(xml_path, loco_clips, nworld, device)

    def _stand_qpos(self, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        qp = torch.zeros((k, 40), dtype=torch.float32, device=self.device)
        qv = torch.zeros((k, 39), dtype=torch.float32, device=self.device)
        qp[:, 2] = 0.945
        qp[:, 3] = 1.0
        # Slight natural idle jitter (so policy launches robustly from any standing posture!)
        qp[:, 7:40] = (torch.rand((k, 33), device=self.device) - 0.5) * 0.06
        qv[:, 0:2] = (torch.rand((k, 2), device=self.device) - 0.5) * 0.12
        return qp, qv

    @torch.no_grad()
    def _sample_goals(self, idx: torch.Tensor, initial: bool = True) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        cyaw = torch.atan2(sh, ch)
        st = self.style[idx]
        self.start_yaw[idx] = cyaw
        self.prev_yaw[idx] = cyaw
        self.cum_yaw[idx] = 0.0
        self.best_spin[idx] = 0.0
        # Forward bearing aligned closely with heading for 0..3; +180deg for SPIN180!
        dy = (torch.rand(k, device=self.device) * 0.24 - 0.12)
        sgn = torch.where(torch.rand(k, device=self.device) < 0.5, -1.0, 1.0)
        self.spin_sign[idx] = sgn
        ty = torch.where(st == 4, cyaw + sgn * math.pi, cyaw + dy)
        self.target_yaw[idx] = ty
        self.goal_dir_x[idx] = torch.cos(cyaw + dy)
        self.goal_dir_y[idx] = torch.sin(cyaw + dy)

        spd = torch.zeros(k, device=self.device)
        m_h = (st == 0)
        if m_h.any():
            u = torch.rand(int(m_h.sum()), device=self.device)
            s_h = torch.empty_like(u)
            s0 = u < 0.30; s1 = (u >= 0.30) & (u < 0.65); s2 = u >= 0.65
            if s0.any(): s_h[s0] = 1.05 + 0.55 * torch.rand(int(s0.sum()), device=self.device)
            if s1.any(): s_h[s1] = 2.05 + 0.75 * torch.rand(int(s1.sum()), device=self.device)
            if s2.any(): s_h[s2] = 3.05 + 0.90 * torch.rand(int(s2.sum()), device=self.device)
            spd[m_h] = s_h
        m_b = (st == 3)
        if m_b.any():
            spd[m_b] = 0.5 + 1.2 * torch.rand(int(m_b.sum()), device=self.device)
        self.target_speed[idx] = spd
        self.steps_to_retarget[idx] = 200

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        k = int(idx.numel())
        if k == 0:
            return
        # Style mix: 34% HURDLE, 20% VERTICAL, 17% TUCK, 17% BROAD, 12% SPIN180
        u = torch.rand(k, device=self.device)
        st = torch.zeros(k, dtype=torch.int64, device=self.device)
        st = torch.where(u >= 0.34, torch.ones_like(st), st)
        st = torch.where(u >= 0.54, torch.full_like(st, 2), st)
        st = torch.where(u >= 0.71, torch.full_like(st, 3), st)
        st = torch.where(u >= 0.88, torch.full_like(st, 4), st)
        self.style[idx] = st

        qp = torch.empty((k, 40), dtype=torch.float32, device=self.device)
        qv = torch.empty((k, 39), dtype=torch.float32, device=self.device)
        qp_stand, qv_stand = self._stand_qpos(k)

        # Lower stand_prob slightly so early PPO sees abundant explosive crouch/airborne RSI states!
        for sid, (q_pool, v_pool, stand_prob, loco_prob) in [
            (0, (self.q_hurdle, self.v_hurdle, 0.00, 0.55)),
            (1, (self.q_vert,   self.v_vert,   0.42, 0.00)),
            (2, (self.q_tuck,   self.v_tuck,   0.38, 0.00)),
            (3, (self.q_broad,  self.v_broad,  0.38, 0.08)),
            (4, (self.q_vert,   self.v_vert,   0.48, 0.00)),
        ]:
            sm = (st == sid)
            if not sm.any():
                continue
            ns = int(sm.sum())
            rr = torch.rand(ns, device=self.device)
            is_st = rr < stand_prob
            is_lo = (rr >= stand_prob) & (rr < stand_prob + loco_prob)
            is_rs = ~(is_st | is_lo)
            qs = torch.empty((ns, 40), dtype=torch.float32, device=self.device)
            vs = torch.empty((ns, 39), dtype=torch.float32, device=self.device)
            if is_st.any():
                qs[is_st] = qp_stand[sm][is_st]
                vs[is_st] = qv_stand[sm][is_st]
            if is_lo.any():
                ni = int(is_lo.sum())
                li = torch.randint(0, self.q_loco.shape[0], (ni,), device=self.device)
                qs[is_lo] = self.q_loco[li]
                vs[is_lo] = self.v_loco[li]
            if is_rs.any():
                nr = int(is_rs.sum())
                ri = torch.randint(0, q_pool.shape[0], (nr,), device=self.device)
                qs[is_rs] = q_pool[ri]
                vs[is_rs] = v_pool[ri]
            qp[sm] = qs
            qv[sm] = vs

        qp[:, 0:2] = 0.0
        self.qpos[idx] = qp
        self.qvel[idx] = qv
        self.xfrc[idx] = 0.0
        a0 = torch.clamp(qp[:, 7:40] / self.act_scale, -1.0, 1.0)
        self.prev_act[idx] = a0
        self.filt_act[idx] = a0
        self.ctrl[idx] = a0 * self.act_scale
        wp.capture_launch(self.fwd_graph)

        min_fz = torch.minimum(self.site_xpos[idx, self.rf_sid, 2], self.site_xpos[idx, self.lf_sid, 2])
        lift = torch.clamp(0.002 - min_fz, min=0.0)
        if (lift > 0.0).any():
            self.qpos[idx, 2] += lift
            wp.capture_launch(self.fwd_graph)

        self._sample_goals(idx, initial=True)
        # Keep hurdle speed loosely matched to initial approach speed
        mh = (st == 0)
        if mh.any():
            vi = torch.hypot(self.qvel[idx[mh], 0], self.qvel[idx[mh], 1]).clamp(1.0, 3.9)
            self.target_speed[idx[mh]] = vi
        self.best_clear[idx] = 0.0
        self.best_pz[idx] = self.qpos[idx, 2]
        self.best_tuck_kn[idx] = 0.0
        self.best_broad_d[idx] = 0.0
        self.had_air[idx] = False
        self.air_steps[idx] = 0
        self.landed[idx] = False
        self.land_steps[idx] = 0
        self.start_x[idx] = self.qpos[idx, 0]
        self.start_y[idx] = self.qpos[idx, 1]
        self.prev_rf[idx] = self.site_xpos[idx, self.rf_sid]
        self.prev_lf[idx] = self.site_xpos[idx, self.lf_sid]
        self.ep_steps[idx] = 0
        self.ep_task_rew[idx] = 0.0
        self.ep_spd_err[idx] = 0.0
        self.ep_qacc_sum[idx] = 0.0

    @torch.no_grad()
    def get_obs_and_amp(self) -> tuple[torch.Tensor, torch.Tensor]:
        obs, amp = super().get_obs_and_amp()
        # Inject exact jump style encoding into unused padding slots obs[142:145]!
        obs[:, 142:145] = self.style_codes_dev[self.style]
        # obs[148]: 1.0 active jump command, 0.0 cushioned landing absorption!
        jumping_flag = ((~self.landed) & (self.ep_steps < 38)).float()
        obs[:, 148] = jumping_flag
        return obs, amp

    @torch.no_grad()
    def step_jump(self, act_in: torch.Tensor):
        act = torch.clamp(act_in, -1.0, 1.0)
        rate_sq = ((act - self.prev_act) ** 2).mean(dim=-1)
        self.prev_act.copy_(act)
        self.xfrc.zero_()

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

        ppos = self.qpos[:, 0:3]
        pquat = self.qpos[:, 3:7]
        R = quat_to_mat_batch(pquat)
        up_z = R[:, 2, 2]
        pz = ppos[:, 2]
        ch, sh = extract_heading_batch(pquat)
        cur_yaw = torch.atan2(sh, ch)
        dyaw_step = torch.atan2(torch.sin(cur_yaw - self.prev_yaw), torch.cos(cur_yaw - self.prev_yaw))
        self.prev_yaw.copy_(cur_yaw)
        self.cum_yaw += dyaw_step * self.spin_sign

        finite = torch.isfinite(self.qpos).all(dim=-1) & torch.isfinite(self.qvel).all(dim=-1)
        rf = self.site_xpos[:, self.rf_sid]
        lf = self.site_xpos[:, self.lf_sid]
        min_fz = torch.minimum(rf[:, 2], lf[:, 2])
        self.prev_rf.copy_(rf); self.prev_lf.copy_(lf)

        st = self.style
        is_h = (st == 0).float()
        is_v = (st == 1).float()
        is_t = (st == 2).float()
        is_b = (st == 3).float()
        is_s = (st == 4).float()

        in_takeoff = (self.ep_steps <= 26) & (~self.had_air)
        in_air = (min_fz > 0.075) & (up_z > 0.50)
        self.air_steps += in_air.int()
        self.had_air = self.had_air | (self.air_steps >= 4)
        newly_landed = self.had_air & (~self.landed) & (min_fz < 0.050) & (self.ep_steps > 12)
        self.landed = self.landed | newly_landed
        self.land_steps += self.landed.int()

        dx = ppos[:, 0] - self.start_x
        dy = ppos[:, 1] - self.start_y
        disp_fwd = dx * self.goal_dir_x + dy * self.goal_dir_y
        disp_lat = -dx * self.goal_dir_y + dy * self.goal_dir_x
        disp_tot = torch.hypot(dx, dy)
        v_fwd = self.qvel[:, 0] * self.goal_dir_x + self.qvel[:, 1] * self.goal_dir_y
        v_lat = -self.qvel[:, 0] * self.goal_dir_y + self.qvel[:, 1] * self.goal_dir_x
        vz = self.qvel[:, 2]

        # Knees (check flexion in radians; MuJoCo knee bends positive or negative — use abs!)
        r_kn = self.qpos[:, self.r_knee_qidx].abs()
        l_kn = self.qpos[:, self.l_knee_qidx].abs()
        min_kn = torch.minimum(r_kn, l_kn)
        mean_kn = 0.5 * (r_kn + l_kn)

        # ONE-SHOT peak metrics per style
        clear_cap = torch.where(st == 2, 0.72, 0.62)
        clear_now = torch.minimum(torch.clamp(min_fz, min=0.0), clear_cap)
        d_clear = torch.clamp(clear_now - self.best_clear, min=0.0)
        self.best_clear = torch.maximum(self.best_clear, clear_now)

        pz_cap = torch.where((st == 1) | (st == 2), 1.48, 1.38)
        pz_cl = torch.minimum(torch.clamp(pz, min=0.0), pz_cap)
        d_pz = torch.clamp(pz_cl - self.best_pz, min=0.0)
        self.best_pz = torch.maximum(self.best_pz, pz_cl)

        # TUCK knee flexion while genuinely airborne
        tuck_now = torch.where(in_air, torch.clamp(min_kn, 0.0, 1.85), torch.zeros_like(min_kn))
        d_tuck = torch.clamp(tuck_now - self.best_tuck_kn, min=0.0)
        self.best_tuck_kn = torch.maximum(self.best_tuck_kn, tuck_now)

        # BROAD forward distance
        broad_now = torch.where(self.had_air, torch.clamp(disp_fwd, 0.0, 2.10), torch.zeros_like(disp_fwd))
        d_broad = torch.clamp(broad_now - self.best_broad_d, min=0.0)
        self.best_broad_d = torch.maximum(self.best_broad_d, broad_now)

        # SPIN180 cumulative yaw rotation toward 180 deg while airborne
        spin_now = torch.where(in_air, torch.clamp(self.cum_yaw, 0.0, math.pi + 0.25), torch.zeros_like(self.cum_yaw))
        d_spin = torch.clamp(spin_now - self.best_spin, min=0.0)
        self.best_spin = torch.maximum(self.best_spin, spin_now)

        # Base clearance + apex + style-specific one-shot rewards (anti-survival-farming scaling!)
        r_one_shot = (
            (22.0 * is_h + 18.0 * is_v + 24.0 * is_t + 16.0 * is_b + 16.0 * is_s) * d_clear
            + (8.0 * is_h + 14.0 * is_v + 14.0 * is_t + 7.0 * is_b + 11.0 * is_s) * d_pz
            + 9.0 * is_t * d_tuck
            + 11.0 * is_b * d_broad
            + 10.0 * is_s * d_spin
        )

        # Forward / stationary tracking (GATED after jump takeoff so standing still CANNOT farm points!)
        post_air_gate = torch.where(self.had_air, 1.0, 0.12)
        v_des = torch.clamp(self.target_speed, 1.15, 3.90)
        r_hurdle_fwd = torch.exp(-0.9 * (v_fwd - v_des) ** 2) * torch.exp(-1.5 * v_lat * v_lat)
        r_vert_stay = torch.exp(-2.8 * disp_tot * disp_tot) * torch.exp(-1.2 * (v_fwd * v_fwd + v_lat * v_lat)) * post_air_gate
        r_broad_dir = torch.exp(-1.6 * v_lat * v_lat) * torch.clamp(v_fwd / 1.6, 0.0, 1.0)
        r_spin_stay = torch.exp(-2.2 * disp_tot * disp_tot) * post_air_gate
        r_track = 0.40 * is_h * r_hurdle_fwd + 0.35 * (is_v + is_t) * r_vert_stay + 0.45 * is_b * r_broad_dir + 0.25 * is_s * r_spin_stay

        # Airborne style shape + explicit SPIN180 angular-velocity gradient!
        tuck_f = torch.clamp((min_fz - 0.14) / 0.30, 0.0, 1.0)
        wz_dir = self.qvel[:, 5] * self.spin_sign
        r_spin_vel = is_s * torch.clamp(wz_dir / 5.5, 0.0, 1.35)
        r_air = in_air.float() * torch.clamp(up_z, 0.0, 1.0) * (
            0.75 + 1.10 * tuck_f + 0.95 * is_t * torch.clamp(min_kn / 1.4, 0.0, 1.0) + 1.35 * r_spin_vel
        )

        # Strong upward takeoff drive (and slight anticipatory spin torque for SPIN180!)
        r_takeoff = in_takeoff.float() * (
            1.25 * torch.clamp(vz / 2.2, 0.0, 1.25)
            + 0.35 * is_b * torch.clamp(v_fwd / 1.8, 0.0, 1.1)
            + 0.45 * is_s * torch.clamp(wz_dir / 4.5, 0.0, 1.0)
        )

        # Cushioned landing absorption & upright stick bonus
        min_clr_req = torch.where(st == 2, 0.34, torch.where(st == 0, 0.26, 0.20))
        cleared = (self.best_clear >= min_clr_req).float()
        soft_land_win = (self.landed & (self.land_steps <= 10)).float()
        soft_knee = torch.exp(-3.0 * (mean_kn - 0.55) ** 2)
        spin_ok = torch.where(st == 4, torch.exp(-2.0 * (torch.clamp(self.cum_yaw, 0.0, 3.6) - math.pi) ** 2), torch.ones_like(up_z))
        r_land = self.landed.float() * cleared * (
            1.35 * torch.exp(-6.5 * (1.0 - up_z) ** 2) * spin_ok
            + 0.55 * soft_land_win * soft_knee
            + 0.50 * is_h * torch.exp(-0.65 * (v_fwd - 0.85 * v_des) ** 2)
            + 0.45 * (is_v + is_t + is_s) * torch.exp(-2.2 * (v_fwd * v_fwd + v_lat * v_lat))
            + 0.40 * is_b * torch.exp(-1.2 * (v_fwd * v_fwd + v_lat * v_lat))
        )

        # Mild posture/smoothness guards (small upright bonus only when airborne or after jumping!)
        chest_h = world_to_heading_batch(ch, sh, self.site_xpos[:, self.chest_sid] - ppos)
        chest_pitch = torch.atan2(chest_h[:, 0], chest_h[:, 2].clamp(min=0.15))
        chest_roll = torch.atan2(chest_h[:, 1], chest_h[:, 2].clamp(min=0.15))
        tgt_pitch = torch.where((st == 0) | (st == 3), 0.22, 0.08)
        pen_post = 0.45 * torch.clamp(chest_roll * chest_roll, max=0.6) + 0.30 * torch.clamp((chest_pitch - tgt_pitch) ** 2, max=0.8)
        pen_sm = 0.04 * rate_sq + 0.015 * effort_sq + 0.02 * torch.clamp(qacc_sq / (170.0 * 170.0), max=1.5)
        r_upright = 0.08 * torch.exp(-3.5 * torch.clamp(0.88 - up_z, min=0.0) ** 2) * (0.25 + 0.75 * post_air_gate)

        # Small penalty if episode times out without ever leaving the ground!
        h_rel = pz - min_fz
        fallen = (~finite) | (h_rel < 0.30) | (up_z < 0.30)
        timeout = (self.ep_steps >= 95) | (self.land_steps >= 30)
        no_jump_pen = (timeout & (self.best_clear < 0.16)).float() * 4.5

        task_rew = torch.clamp(
            r_track + r_upright + r_takeoff + r_air + r_land + r_one_shot - pen_post - pen_sm - no_jump_pen,
            min=-4.5,
        )
        task_rew = torch.where(finite, task_rew, torch.zeros_like(task_rew))
        self.ep_task_rew += task_rew

        _, amp_next = self.get_obs_and_amp()

        done_mask = fallen | timeout
        done_code = torch.where(
            fallen, torch.ones(self.N, dtype=torch.uint8, device=self.device),
            torch.where(timeout, torch.full((self.N,), 2, dtype=torch.uint8, device=self.device),
                        torch.zeros(self.N, dtype=torch.uint8, device=self.device)),
        )

        info = {}
        if done_mask.any():
            info["surv"] = float((~fallen[done_mask]).float().mean().item())
            info["clear"] = float(self.best_clear[done_mask].mean().item())
            info["air_ms"] = float(self.air_steps[done_mask].float().mean().item() * 20.0)
            ms = done_mask & (st == 4)
            if ms.any():
                info["spin_deg"] = float(torch.rad2deg(self.best_spin[ms]).mean().item())
            self.reset_mask(done_mask)

        obs_next, amp_cur = self.get_obs_and_amp()
        return obs_next, amp_cur, amp_next, task_rew, done_code, info


def eval_diverse_jump(pol_bin: Path, walk_bin: Path, jog_bin: Path, spr_bin: Path) -> dict:
    jpol = D.FastAmpw(pol_bin)
    wpol = D.FastAmpw(walk_bin)
    rpol = D.FastAmpw(jog_bin)
    spol = D.FastAmpw(spr_bin)
    m_base = D.build_archetype_model(1.0, 1.0)
    ss = [mujoco.mj_name2id(m_base, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    rf_id, lf_id = ss[7], ss[9]
    r_kn_i = int(m_base.jnt_qposadr[mujoco.mj_name2id(m_base, mujoco.mjtObj.mjOBJ_JOINT, "r_knee")])
    l_kn_i = int(m_base.jnt_qposadr[mujoco.mj_name2id(m_base, mujoco.mjtObj.mjOBJ_JOINT, "l_knee")])

    out = {}
    # 1) HURDLE from real live WALK / JOG / SPR using exact v2.11 post-apex exit!
    hurdles = []
    for mode, app_pol, app_spd, run_flag in [
        ("WALK", wpol, 1.15, False),
        ("JOG",  rpol, 2.35, True),
        ("SPR",  spol, 3.60, True),
    ]:
        d = mujoco.MjData(m_base); mujoco.mj_resetData(m_base, d)
        d.qpos[2] = 0.945; d.qpos[3] = 1.0; mujoco.mj_forward(m_base, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
        for _ in range(70):
            rot = D.quat_to_mat(d.qpos[3:7]); cy = math.atan2(rot[1, 0], rot[0, 0])
            obs = D.build_obs(d, ss, pa, cy, app_spd, 1.0)
            if run_flag: obs[148] = 1.0
            pa[:] = app_pol.forward(obs)
            for _ in range(4):
                fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m_base, d)
        had_air = False; jumping = True; j_t = 0.0; best_clr = 0.0; air_f = 0; fell = False
        for s in range(80):
            rot = D.quat_to_mat(d.qpos[3:7]); cy = math.atan2(rot[1, 0], rot[0, 0])
            if rot[2, 2] < 0.52 or d.qpos[2] < 0.50: fell = True; break
            obs = D.build_obs(d, ss, pa, cy, app_spd, 1.0)
            if jumping:
                obs[142:145] = (0.0, 0.0, 0.0)
                obs[148] = 1.0 if j_t < 0.72 else 0.0
                pa[:] = jpol.forward(obs)
                j_t += 0.02
            else:
                if run_flag: obs[148] = 1.0
                pa[:] = app_pol.forward(obs)
            for _ in range(4):
                fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m_base, d)
            mfz = min(float(d.site_xpos[rf_id, 2]), float(d.site_xpos[lf_id, 2]))
            if jumping:
                best_clr = max(best_clr, mfz)
                if mfz > 0.075: air_f += 1
                if j_t >= 0.30 and mfz > 0.20: had_air = True
                if (had_air and mfz < 0.06) or j_t >= 1.04: jumping = False
        hurdles.append(dict(mode=mode, clr=round(best_clr, 3), air_ms=air_f * 20, ok=(not fell)))
    out["hurdle"] = hurdles

    # 2) Standing diverse styles: VERTICAL, TUCK, BROAD, SPIN180
    styles = []
    for sid, nm, cmd_spd, yaw_off in [
        (1, "VERTICAL", 0.0, 0.0),
        (2, "TUCK",     0.0, 0.0),
        (3, "BROAD",    1.2, 0.0),
        (4, "SPIN180",  0.0, math.pi),
    ]:
        d = mujoco.MjData(m_base); mujoco.mj_resetData(m_base, d)
        d.qpos[2] = 0.945; d.qpos[3] = 1.0; mujoco.mj_forward(m_base, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
        rot0 = D.quat_to_mat(d.qpos[3:7]); y0 = math.atan2(rot0[1, 0], rot0[0, 0])
        tgt_y = y0 + yaw_off
        best_clr = 0.0; pz_max = 0.0; air_f = 0; max_kn = 0.0; prev_y = y0; cum_y = 0.0; fell = False
        had_air = False; jumping = True; j_t = 0.0
        for s in range(90):
            rot = D.quat_to_mat(d.qpos[3:7]); cy = math.atan2(rot[1, 0], rot[0, 0])
            if rot[2, 2] < 0.50 or d.qpos[2] < 0.48: fell = True; break
            dy = math.atan2(math.sin(cy - prev_y), math.cos(cy - prev_y)); prev_y = cy; cum_y += abs(dy)
            if jumping:
                obs = D.build_obs(d, ss, pa, tgt_y, cmd_spd, 1.0)
                obs[142:145] = STYLE_CODES[sid].numpy()
                obs[148] = 1.0 if j_t < 0.76 else 0.0
                pa[:] = jpol.forward(obs)
                j_t += 0.02
            else:
                # Hold clean upright damped stand post-landing (exact IDLE PD approximation)
                pa[:] = np.clip(-d.qpos[7:40] * 0.45 - d.qvel[6:39] * 0.08, -1.0, 1.0)
            for _ in range(4):
                fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m_base, d)
            mfz = min(float(d.site_xpos[rf_id, 2]), float(d.site_xpos[lf_id, 2]))
            if jumping:
                best_clr = max(best_clr, mfz); pz_max = max(pz_max, float(d.qpos[2]))
                if mfz > 0.075:
                    air_f += 1
                    max_kn = max(max_kn, min(abs(float(d.qpos[r_kn_i])), abs(float(d.qpos[l_kn_i]))))
                if j_t >= 0.28 and mfz > 0.16: had_air = True
                if (had_air and mfz < 0.055) or j_t >= 1.15: jumping = False
        disp = math.hypot(float(d.qpos[0]), float(d.qpos[1]))
        styles.append(dict(
            style=nm, clr=round(best_clr, 3), pz=round(pz_max, 3), air_ms=air_f * 20,
            disp=round(disp, 2), kn_d=round(math.degrees(max_kn), 0), spin_d=round(math.degrees(cum_y), 0),
            ok=(not fell),
        ))
    out["styles"] = styles

    h_ok = sum(1 for r in hurdles if r["ok"])
    s_ok = sum(1 for r in styles if r["ok"])
    h_clr = float(np.mean([r["clr"] for r in hurdles]))
    s_clr = float(np.mean([r["clr"] for r in styles]))
    tuck_b = min(25.0, styles[1]["kn_d"] * 0.25)
    broad_b = min(30.0, styles[2]["disp"] * 18.0)
    spin_b = min(35.0, styles[3]["spin_d"] * 0.22)
    score = (h_ok + s_ok) * 28.0 + (h_clr + s_clr) * 80.0 + tuck_b + broad_b + spin_b
    out["score"] = round(score, 2)
    out["ok_total"] = h_ok + s_ok
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("train/checkpoints/jump_diverse_v2"))
    p.add_argument("--nworld", type=int, default=1024)
    p.add_argument("--rollout-steps", type=int, default=16)
    p.add_argument("--total-steps", type=int, default=42_000_000)
    p.add_argument("--lr", type=float, default=1.4e-4)
    p.add_argument("--min-lr", type=float, default=1.5e-5)
    p.add_argument("--amp-w", type=float, default=0.28)
    p.add_argument("--max-minutes", type=float, default=14.0)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=202612)
    args = p.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdir = Path(r"d:\human_physics\android_demo\app\src\main\assets\policies")

    real_np = build_diverse_amp_transitions(root / "data" / "jump_clips_v2.bin", CLIPS_ALL_AMP)
    real_trans = torch.tensor(real_np, dtype=torch.float32, device=device)
    amp_perm, amp_sign = build_amp_mirror_maps(device)
    r_m = torch.cat([real_trans[:, :AMP_DIM][:, amp_perm] * amp_sign,
                     real_trans[:, AMP_DIM:][:, amp_perm] * amp_sign], dim=-1)
    real_trans = torch.cat([real_trans, r_m], dim=0)
    amp_norm = RunningNorm(AMP_DIM * 2, device)
    amp_norm.update(real_trans)

    env = GpuDiverseJumpEnv(root / "models" / "phc_humanoid.xml",
                            root / "data" / "jump_clips_v2.bin",
                            root / "data" / "phc_clips.bin", args.nworld, device)
    ac = AmpActorCritic(512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM, device)
    disc = AmpDiscriminator(AMP_DIM * 2).to(device)

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)
    disc_opt = torch.optim.Adam(disc.parameters(), lr=2.5e-5, eps=1e-5)

    N, T = args.nworld, args.rollout_steps
    bs = N * T
    n_iters = max(1, (args.total_steps + bs - 1) // bs)
    raw_obs_b = torch.empty((T, N, OBS_DIM), device=device)
    norm_obs_b = torch.empty((T, N, OBS_DIM), device=device)
    amp_s_b = torch.empty((T, N, AMP_DIM), device=device)
    amp_sn_b = torch.empty((T, N, AMP_DIM), device=device)
    act_b = torch.empty((T, N, ACT_DIM), device=device)
    logp_b = torch.empty((T, N), device=device)
    trew_b = torch.empty((T, N), device=device)
    done_b = torch.empty((T, N), dtype=torch.uint8, device=device)

    def normalize_obs_keep_style(o: torch.Tensor) -> torch.Tensor:
        no = obs_norm.normalize(o)
        no[:, 142:145] = o[:, 142:145]  # Keep clean unwarped 0/1 style conditioning!
        return no

    obs, amp_s = env.get_obs_and_amp()
    t0 = time.perf_counter()
    best_sc = -1e9
    hist_surv, hist_clr, hist_air, hist_spin = [], [], [], []
    steps = 0
    print(f"PURE-FP32 Diverse Jump Trainer | envs={N} T={T} amp_w={args.amp_w} max_min={args.max_minutes}", flush=True)

    for it in range(1, n_iters + 1):
        if (time.perf_counter() - t0) / 60.0 >= args.max_minutes:
            break
        frac = min(1.0, (it - 1) / max(n_iters - 1, 1))
        lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * frac))
        for pg in opt.param_groups: pg["lr"] = lr_now
        std_now = 0.045 + 0.5 * (0.145 - 0.045) * (1.0 + np.cos(np.pi * frac))

        with torch.no_grad():
            ac.log_std.fill_(float(np.log(std_now)))
            std_vec = torch.exp(torch.clamp(ac.log_std, -3.5, 0.3))
            lp_c = -ACT_DIM * 0.9189385332 - float(torch.clamp(ac.log_std, -3.5, 0.3).sum().item())
            for t in range(T):
                raw_obs_b[t].copy_(obs); amp_s_b[t].copy_(amp_s)
                nobs = normalize_obs_keep_style(obs); norm_obs_b[t].copy_(nobs)
                mu = ac.actor_mean(nobs)  # Pure FP32!
                z = torch.randn_like(mu); act = mu + std_vec * z
                act_b[t].copy_(act); logp_b[t].copy_(lp_c - 0.5 * (z * z).sum(dim=-1))
                obs, amp_s, amp_sn, trew, dc, info = env.step_jump(act)
                amp_sn_b[t].copy_(amp_sn); trew_b[t].copy_(trew); done_b[t].copy_(dc)
                if info:
                    hist_surv.append(info["surv"]); hist_clr.append(info["clear"])
                    hist_air.append(info["air_ms"])
                    if "spin_deg" in info: hist_spin.append(info["spin_deg"])
                    hist_surv = hist_surv[-80:]; hist_clr = hist_clr[-80:]
                    hist_air = hist_air[-80:]; hist_spin = hist_spin[-80:]
            steps += bs
            fake_t = torch.cat([amp_s_b.reshape(bs, AMP_DIM), amp_sn_b.reshape(bs, AMP_DIM)], dim=-1)
            fake_n = amp_norm.normalize(fake_t)
            r_style = torch.clamp(1.0 - 0.25 * (disc(fake_n) - 1.0) ** 2, 0.0, 1.0).reshape(T, N)
            rew_b = args.amp_w * r_style + (1.0 - args.amp_w) * trew_b

            vals = ac.critic(norm_obs_b.reshape(-1, OBS_DIM)).reshape(T, N)
            nv_last = ac.critic(normalize_obs_keep_style(obs)).squeeze(-1)
            adv = torch.zeros_like(rew_b); gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nv = nv_last if t == T - 1 else vals[t + 1]
                nf = (done_b[t] != 1).float(); nd = (done_b[t] == 0).float()
                gae = (rew_b[t] + 0.99 * nv * nf - vals[t]) + 0.99 * 0.95 * nd * gae
                adv[t] = gae
            ret = adv + vals

        ri = torch.randint(0, real_trans.shape[0], (1024,), device=device)
        fi = torch.randint(0, bs, (1024,), device=device)
        xr = (amp_norm.normalize(real_trans[ri]) + 0.06 * torch.randn((1024, AMP_DIM * 2), device=device)).requires_grad_(True)
        xf = fake_n[fi] + 0.06 * torch.randn((1024, AMP_DIM * 2), device=device)
        dr, df = disc(xr), disc(xf)
        gp = torch.autograd.grad(dr.sum(), xr, create_graph=True)[0].pow(2).sum(dim=-1).mean()
        dl = 0.5 * ((dr - 1.0) ** 2).mean() + 0.5 * ((df + 1.0) ** 2).mean() + 5.0 * gp + 0.05 * (dr.pow(2).mean() + df.pow(2).mean())
        disc_opt.zero_grad(set_to_none=True); dl.backward(); disc_opt.step()

        bo, ba, blp = norm_obs_b.reshape(bs, OBS_DIM), act_b.reshape(bs, ACT_DIM), logp_b.reshape(bs)
        badv = (adv.reshape(bs) - adv.mean()) / (adv.std() + 1e-8)
        bret = ret.reshape(bs)
        for _ in range(4):
            perm = torch.randperm(bs, device=device)
            for s0 in range(0, bs, 4096):
                sl = perm[s0:s0+4096]
                mu = ac.actor_mean(bo[sl])  # Pure FP32!
                std = torch.exp(torch.clamp(ac.log_std, -3.5, 0.3))
                lp = -0.5 * (((ba[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                rat = torch.exp(torch.clamp(lp - blp[sl], -10.0, 10.0))
                pl = torch.max(-badv[sl] * rat, -badv[sl] * torch.clamp(rat, 0.8, 1.2)).mean()
                vp = ac.critic(bo[sl]).squeeze(-1)
                vl = 0.5 * ((vp - bret[sl]) ** 2).mean()
                loss = pl + 0.5 * vl
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()
        obs_norm.update(raw_obs_b.reshape(-1, OBS_DIM))
        # Lock style conditioning channels mean=0, var=1 so export_ampw keeps obs[142:145] untouched!
        with torch.no_grad():
            obs_norm.mean[142:145] = 0.0
            obs_norm.var[142:145] = 1.0

        if it % args.eval_every == 0 or it == n_iters:
            fps = steps / max(time.perf_counter() - t0, 1e-3)
            tmp = out_dir / "jump_policy_latest.bin"
            export_ampw(ac, obs_norm, tmp)
            ev = eval_diverse_jump(tmp, pdir / "amp_policy.bin", pdir / "run_policy.bin", pdir / "sprint_policy.bin")
            sp_avg = float(np.mean(hist_spin)) if hist_spin else 0.0
            h_s = " ".join(f"{r['mode'][0]}(c={r['clr']:.2f},ok={int(r['ok'])})" for r in ev["hurdle"])
            s_s = " ".join(f"{r['style'][0]}(c={r['clr']:.2f},d={r['disp']:.1f},k={r['kn_d']:.0f},y={r['spin_d']:.0f},ok={int(r['ok'])})" for r in ev["styles"])
            print(
                f"[it={it:4d} {steps/1e6:5.1f}M {(time.perf_counter()-t0)/60:4.1f}m FPS={fps:6,.0f}] "
                f"surv={np.mean(hist_surv):.2f} clr={np.mean(hist_clr):.2f} spin={sp_avg:.0f}d | "
                f"sc={ev['score']:6.1f} ok={ev['ok_total']}/7 | {h_s} | {s_s}",
                flush=True,
            )
            if ev["score"] > best_sc:
                best_sc = ev["score"]
                export_ampw(ac, obs_norm, out_dir / "jump_policy_best.bin")
                (out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")

    if not (out_dir / "jump_policy_best.bin").exists():
        export_ampw(ac, obs_norm, out_dir / "jump_policy_best.bin")
    print(f"DONE best_score={best_sc:.2f} -> {out_dir / 'jump_policy_best.bin'}", flush=True)


if __name__ == "__main__":
    main()
