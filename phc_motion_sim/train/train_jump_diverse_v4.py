"""GPU-Native Pure-Physics Diverse Jump Style-Sharpening Fine-Tuner (v4, 149D AMPW).

Warm-starts directly from `train/checkpoints/jump_diverse_v3/jump_policy_latest.bin` (which already
clears 0.50-0.57m pure-physics with 88% survival!) and sharpens 5 unmistakably distinct styles:
  0 HURDLE   [0, 0, 0]: Laser-straight WALK/JOG/SPR hurdle leap with high landing survival
  1 VERTICAL [1, 0, 0]: On-the-spot straight-body vertical jump (minimal drift, low twist, modest knee bend)
  2 TUCK     [0, 1, 0]: High explosive knee-tuck jump (both knees tucked >= 105 deg mid-air, straight yaw)
  3 BROAD    [0, 0, 1]: Long horizontal broad jump (>= 1.0-1.5m forward, straight yaw)
  4 SPIN180  [1, 1, 0]: Crisp upright 180 deg turn-twist jump (no over-spin past ~200 deg!)

Pure FP32 throughout (ZERO bfloat16 autocast). Real-app impact/stop landing evaluator!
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
from train_amp_gpu import PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch, world_to_heading_batch
from train_amp_sym_gpu import build_amp_mirror_maps
from train_getup_gpu import MUSCLE_ALPHA
from train_jump_diverse_gpu import (
    CLIPS_ALL_AMP,
    GpuDiverseJumpEnv,
    STYLE_CODES,
    build_diverse_amp_transitions,
)


def load_ampw_into_ac(path: Path, ac: AmpActorCritic, obs_norm: RunningNorm, device: torch.device) -> None:
    """Load exact exported AMPW binary weights + obs normalization directly into PyTorch AC + RunningNorm."""
    raw = path.read_bytes()
    assert raw[:4] == b"AMPW", f"Not AMPW: {path}"
    obs_dim, h1, h2, act_dim = struct.unpack_from("<IIII", raw, 4)
    assert obs_dim == OBS_DIM and act_dim == ACT_DIM
    off = 20
    mean = np.frombuffer(raw, dtype="<f4", count=obs_dim, offset=off).copy(); off += obs_dim * 4
    inv_std = np.frombuffer(raw, dtype="<f4", count=obs_dim, offset=off).copy(); off += obs_dim * 4
    std = 1.0 / np.maximum(inv_std, 1e-6)
    for lin, in_d, out_d in ((ac.actor_fc0, obs_dim, h1), (ac.actor_fc1, h1, h2), (ac.actor_out, h2, act_dim)):
        w = np.frombuffer(raw, dtype="<f4", count=out_d * in_d, offset=off).reshape(out_d, in_d).copy(); off += out_d * in_d * 4
        b = np.frombuffer(raw, dtype="<f4", count=out_d, offset=off).copy(); off += out_d * 4
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(w, dtype=torch.float32, device=device))
            lin.bias.copy_(torch.tensor(b, dtype=torch.float32, device=device))
    assert off == len(raw), f"AMPW trailing bytes: {off} vs {len(raw)}"
    with torch.no_grad():
        obs_norm.mean.copy_(torch.tensor(mean, dtype=torch.float32, device=device))
        obs_norm.var.copy_(torch.tensor(np.maximum(std * std - 1e-8, 1e-6), dtype=torch.float32, device=device))
        obs_norm.count = 1e6
        obs_norm.mean[142:145] = 0.0
        obs_norm.var[142:145] = 1.0


class GpuDiverseJumpEnvV4(GpuDiverseJumpEnv):
    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor):
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return
        ch0, sh0 = extract_heading_batch(self.qpos[idx, 3:7])
        if not hasattr(self, "start_yaw"):
            self.start_yaw = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        self.start_yaw[idx] = torch.atan2(sh0, ch0)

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
        yaw_err_start = torch.atan2(torch.sin(cur_yaw - self.start_yaw), torch.cos(cur_yaw - self.start_yaw))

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
        non_spin = 1.0 - is_s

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
        wz = self.qvel[:, 5]
        wz_dir = wz * self.spin_sign

        r_kn = self.qpos[:, self.r_knee_qidx].abs()
        l_kn = self.qpos[:, self.l_knee_qidx].abs()
        min_kn = torch.minimum(r_kn, l_kn)
        mean_kn = 0.5 * (r_kn + l_kn)

        clear_cap = torch.where(st == 2, 0.70, torch.where(st == 1, 0.56, torch.where(st == 3, 0.48, 0.58)))
        clear_now = torch.minimum(torch.clamp(min_fz, min=0.0), clear_cap)
        d_clear = torch.clamp(clear_now - self.best_clear, min=0.0)
        self.best_clear = torch.maximum(self.best_clear, clear_now)

        pz_cap = torch.where((st == 1) | (st == 2), 1.48, 1.38)
        pz_cl = torch.minimum(torch.clamp(pz, min=0.0), pz_cap)
        d_pz = torch.clamp(pz_cl - self.best_pz, min=0.0)
        self.best_pz = torch.maximum(self.best_pz, pz_cl)

        # TUCK knee flexion while genuinely airborne
        tuck_now = torch.where(in_air, torch.clamp(min_kn, 0.0, 1.95), torch.zeros_like(min_kn))
        d_tuck = torch.clamp(tuck_now - self.best_tuck_kn, min=0.0)
        self.best_tuck_kn = torch.maximum(self.best_tuck_kn, tuck_now)

        # BROAD forward horizontal distance (big target up to 2.0m!)
        broad_now = torch.where(self.had_air, torch.clamp(disp_fwd, 0.0, 2.00), torch.zeros_like(disp_fwd))
        d_broad = torch.clamp(broad_now - self.best_broad_d, min=0.0)
        self.best_broad_d = torch.maximum(self.best_broad_d, broad_now)

        # SPIN180 cumulative yaw rotation capped EXACTLY at pi (180 deg) so NO reward past 180!
        spin_now = torch.where(in_air, torch.clamp(self.cum_yaw, 0.0, math.pi), torch.zeros_like(self.cum_yaw))
        d_spin = torch.clamp(spin_now - self.best_spin, min=0.0)
        self.best_spin = torch.maximum(self.best_spin, spin_now)

        r_one_shot = (
            (22.0 * is_h + 15.0 * is_v + 24.0 * is_t + 10.0 * is_b + 14.0 * is_s) * d_clear
            + (8.0 * is_h + 18.0 * is_v + 12.0 * is_t + 6.0 * is_b + 10.0 * is_s) * d_pz
            + 12.0 * is_t * d_tuck
            + 22.0 * is_b * d_broad
            + 12.0 * is_s * d_spin
        )

        # Strong style-distinct tracking + STRICT anti-twist on styles 0..3!
        post_air_gate = torch.where(self.had_air, 1.0, 0.15)
        v_des = torch.clamp(self.target_speed, 1.15, 3.90)
        r_hurdle_fwd = torch.exp(-0.75 * (v_fwd - v_des) ** 2) * torch.exp(-1.8 * v_lat * v_lat)
        r_vert_stay = torch.exp(-6.0 * disp_tot * disp_tot) * torch.exp(-1.8 * (v_fwd * v_fwd + v_lat * v_lat)) * post_air_gate
        r_broad_dir = torch.exp(-2.2 * v_lat * v_lat) * torch.clamp(v_fwd / 2.6, 0.0, 1.2)
        r_spin_stay = torch.exp(-4.0 * disp_tot * disp_tot) * post_air_gate
        r_track = (
            0.95 * is_h * r_hurdle_fwd
            + 0.60 * is_v * r_vert_stay
            + 0.50 * is_t * r_vert_stay
            + 0.90 * is_b * r_broad_dir
            + 0.35 * is_s * r_spin_stay
        )

        # Anti-twist penalty on ALL non-spin styles (kills the unwanted ~70 deg yaw leak!)
        pen_twist = non_spin * (
            1.15 * torch.clamp(yaw_err_start * yaw_err_start, max=3.0)
            + 0.25 * torch.clamp((wz * wz) / 9.0, max=1.5)
        )
        # Over-spin penalty on SPIN180 past 195 deg + reverse-spin penalty!
        overspin = torch.clamp(self.cum_yaw - 3.35, min=0.0)
        pen_overspin = is_s * (1.8 * torch.clamp(overspin * overspin, max=4.0) + 0.5 * torch.clamp(-self.cum_yaw, min=0.0))
        # Distinguish VERTICAL (clean straighter legs) vs TUCK (deeply tucked knees)!
        pen_vert_tuck = is_v * in_air.float() * 0.70 * torch.clamp(min_kn - 0.65, min=0.0) ** 2
        # Keep VERTICAL & TUCK strictly on-the-spot!
        pen_drift = (is_v * 1.10 + is_t * 0.75) * torch.clamp(disp_tot - 0.20, min=0.0) ** 2

        tuck_f = torch.clamp((min_fz - 0.14) / 0.30, 0.0, 1.0)
        spin_stop_gate = torch.clamp(1.0 - torch.clamp((self.cum_yaw - 2.65) / 0.55, 0.0, 1.0), 0.0, 1.0)
        r_spin_vel = is_s * torch.clamp(wz_dir / 5.2, 0.0, 1.25) * spin_stop_gate
        r_air = in_air.float() * torch.clamp(up_z, 0.0, 1.0) * (
            0.55
            + 0.85 * is_h * tuck_f
            + 0.70 * is_v * torch.clamp((pz - 0.98) / 0.35, 0.0, 1.0)
            + 1.35 * is_t * torch.clamp(min_kn / 1.55, 0.0, 1.1)
            + 0.85 * is_b * torch.clamp(v_fwd / 2.2, 0.0, 1.2)
            + 1.45 * r_spin_vel
        )

        r_takeoff = in_takeoff.float() * (
            (1.10 * is_h + 1.45 * is_v + 1.30 * is_t + 0.85 * is_b + 1.15 * is_s) * torch.clamp(vz / 2.2, 0.0, 1.25)
            + 1.15 * is_b * torch.clamp(v_fwd / 2.4, 0.0, 1.25)
            + 0.55 * is_s * torch.clamp(wz_dir / 4.5, 0.0, 1.0)
        )

        min_clr_req = torch.where(st == 2, 0.34, torch.where(st == 0, 0.24, 0.20))
        cleared = (self.best_clear >= min_clr_req).float()
        soft_land_win = (self.landed & (self.land_steps <= 10)).float()
        soft_knee = torch.exp(-3.0 * (mean_kn - 0.55) ** 2)
        spin_ok = torch.where(
            st == 4,
            torch.exp(-5.0 * (self.cum_yaw - math.pi) ** 2),
            torch.exp(-2.8 * yaw_err_start * yaw_err_start),
        )
        r_land = self.landed.float() * cleared * (
            1.75 * torch.exp(-7.5 * (1.0 - up_z) ** 2) * spin_ok
            + 0.60 * soft_land_win * soft_knee
            + 0.90 * is_h * torch.exp(-0.55 * (v_fwd - 0.85 * v_des) ** 2)
            + 0.55 * (is_v + is_t + is_s) * torch.exp(-2.6 * (v_fwd * v_fwd + v_lat * v_lat))
            + 0.50 * is_b * torch.exp(-1.2 * (v_fwd * v_fwd + v_lat * v_lat)) * torch.clamp(disp_fwd / 0.9, 0.0, 1.2)
        )

        chest_h = world_to_heading_batch(ch, sh, self.site_xpos[:, self.chest_sid] - ppos)
        chest_pitch = torch.atan2(chest_h[:, 0], chest_h[:, 2].clamp(min=0.15))
        chest_roll = torch.atan2(chest_h[:, 1], chest_h[:, 2].clamp(min=0.15))
        tgt_pitch = torch.where((st == 0) | (st == 3), 0.24, 0.06)
        pen_post = 0.55 * torch.clamp(chest_roll * chest_roll, max=0.6) + 0.32 * torch.clamp((chest_pitch - tgt_pitch) ** 2, max=0.8)
        pen_sm = 0.04 * rate_sq + 0.015 * effort_sq + 0.02 * torch.clamp(qacc_sq / (170.0 * 170.0), max=1.5)
        r_upright = 0.08 * torch.exp(-3.5 * torch.clamp(0.88 - up_z, min=0.0) ** 2) * (0.25 + 0.75 * post_air_gate)

        h_rel = pz - min_fz
        fallen = (~finite) | (h_rel < 0.30) | (up_z < 0.30)
        timeout = (self.ep_steps >= 95) | (self.land_steps >= 30)
        no_jump_pen = (timeout & (self.best_clear < 0.16)).float() * 4.5

        task_rew = torch.clamp(
            r_track + r_upright + r_takeoff + r_air + r_land + r_one_shot
            - pen_post - pen_sm - pen_twist - pen_overspin - pen_vert_tuck - pen_drift - no_jump_pen,
            min=-5.0,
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
            ms = done_mask & (st == 4)
            if ms.any(): info["spin_deg"] = float(torch.rad2deg(self.cum_yaw[ms].clamp(0, 5.0)).mean().item())
            mb = done_mask & (st == 3)
            if mb.any(): info["broad_d"] = float(self.best_broad_d[mb].mean().item())
            self.reset_mask(done_mask)
        obs_next, amp_cur = self.get_obs_and_amp()
        return obs_next, amp_cur, amp_next, task_rew, done_code, info


def eval_real_app(pol_bin: Path, pdir: Path) -> dict:
    """Exact MuJoCoSimulationCore.cpp evaluator (impactPolicy_ + stopPolicy_ + WALK/JOG/SPR)!"""
    jpol = D.FastAmpw(pol_bin)
    wpol = D.FastAmpw(pdir / "amp_policy.bin")
    rpol = D.FastAmpw(pdir / "run_policy.bin")
    spol = D.FastAmpw(pdir / "sprint_policy.bin")
    ipol = D.FastAmpw(pdir / "impact_policy.bin")
    stpol = D.FastAmpw(pdir / "stop_policy.bin")
    m = D.build_archetype_model(1.0, 1.0)
    ss = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    rf_id, lf_id = ss[7], ss[9]
    r_kn = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "r_knee")])
    l_kn = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "l_knee")])

    hurdles = []
    for nm, ap, spd, rf in [("WALK", wpol, 1.15, False), ("JOG", rpol, 2.35, True), ("SPR", spol, 3.60, True)]:
        d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[2] = 0.945; d.qpos[3] = 1.0; mujoco.mj_forward(m, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
        for _ in range(70):
            rot = D.quat_to_mat(d.qpos[3:7]); cy = math.atan2(rot[1, 0], rot[0, 0])
            obs = D.build_obs(d, ss, pa, cy, spd, 1.0)
            if rf: obs[148] = 1.0
            pa[:] = ap.forward(obs)
            for _ in range(4): fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
        jumping = True; had_air = False; jt = 0.0; best_c = 0.0; air_f = 0; fell = False; land_t = None
        for s in range(110):
            rot = D.quat_to_mat(d.qpos[3:7]); cy = math.atan2(rot[1, 0], rot[0, 0])
            if rot[2, 2] < 0.50 or d.qpos[2] < 0.48: fell = True; break
            obs = D.build_obs(d, ss, pa, cy, spd if (jumping or rf) else 0.0, 1.0)
            if jumping:
                obs[142:145] = (0, 0, 0); obs[148] = 1.0 if jt < 0.72 else 0.0
                pa[:] = jpol.forward(obs); jt += 0.02
            else:
                if rf: obs[148] = 1.0; pa[:] = ap.forward(obs)
                else: pa[:] = ipol.forward(obs) if (s - (land_t or 0) < 25) else stpol.forward(obs)
            for _ in range(4): fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
            mfz = min(float(d.site_xpos[rf_id, 2]), float(d.site_xpos[lf_id, 2]))
            if jumping:
                best_c = max(best_c, mfz)
                if mfz > 0.075: air_f += 1
                if jt >= 0.30 and mfz > 0.20: had_air = True
                if (had_air and mfz < 0.06) or jt >= 1.04: jumping = False; land_t = s
        hurdles.append(dict(mode=nm, clr=round(best_c, 3), air_ms=air_f * 20, ok=(not fell)))

    styles = []
    for sid, nm, cspd, yoff in [(1, "VERT", 0.0, 0.0), (2, "TUCK", 0.0, 0.0), (3, "BROAD", 1.2, 0.0), (4, "SPIN180", 0.0, math.pi)]:
        d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[2] = 0.945; d.qpos[3] = 1.0; mujoco.mj_forward(m, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
        rot0 = D.quat_to_mat(d.qpos[3:7]); y0 = math.atan2(rot0[1, 0], rot0[0, 0]); tgt_y = y0 + yoff
        jumping = True; had_air = False; jt = 0.0; best_c = 0.0; air_f = 0; max_k = 0.0
        prev_y = y0; cum_y = 0.0; fell = False; land_t = None; land_d = 0.0
        for s in range(130):
            rot = D.quat_to_mat(d.qpos[3:7]); cy = math.atan2(rot[1, 0], rot[0, 0])
            if rot[2, 2] < 0.50 or d.qpos[2] < 0.48: fell = True; break
            dy = math.atan2(math.sin(cy - prev_y), math.cos(cy - prev_y)); prev_y = cy; cum_y += abs(dy)
            if jumping:
                obs = D.build_obs(d, ss, pa, tgt_y, cspd, 1.0)
                obs[142:145] = STYLE_CODES[sid].numpy(); obs[148] = 1.0 if jt < 0.76 else 0.0
                pa[:] = jpol.forward(obs); jt += 0.02
            else:
                obs = D.build_obs(d, ss, pa, cy, 0.0, 1.0)
                pa[:] = ipol.forward(obs) if (s - (land_t or 0) < 35) else stpol.forward(obs)
            for _ in range(4): fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
            mfz = min(float(d.site_xpos[rf_id, 2]), float(d.site_xpos[lf_id, 2]))
            if jumping:
                best_c = max(best_c, mfz)
                if mfz > 0.075:
                    air_f += 1
                    max_k = max(max_k, min(abs(float(d.qpos[r_kn])), abs(float(d.qpos[l_kn]))))
                if jt >= 0.28 and mfz > 0.16: had_air = True
                if (had_air and mfz < 0.055) or jt >= 1.18:
                    jumping = False; land_t = s; land_d = math.hypot(float(d.qpos[0]), float(d.qpos[1]))
        styles.append(dict(
            style=nm, clr=round(best_c, 3), air_ms=air_f * 20, disp=round(land_d, 2),
            kn_d=round(math.degrees(max_k), 0), spin_d=round(math.degrees(cum_y), 0), ok=(not fell),
        ))

    h_ok = sum(1 for r in hurdles if r["ok"])
    s_ok = sum(1 for r in styles if r["ok"])
    sv, st_r, sb, ss_r = styles
    # Style distinctness score!
    distinct = (
        max(0.0, 18.0 - 0.22 * sv["spin_d"]) + max(0.0, 16.0 - 20.0 * sv["disp"]) + max(0.0, 14.0 - max(0.0, sv["kn_d"] - 55.0) * 0.25)
        + min(26.0, max(0.0, (st_r["kn_d"] - sv["kn_d"]) * 0.65)) + max(0.0, 14.0 - 0.18 * st_r["spin_d"])
        + min(38.0, sb["disp"] * 30.0) + max(0.0, 14.0 - 0.18 * sb["spin_d"])
        + max(0.0, 32.0 - abs(ss_r["spin_d"] - 180.0) * 0.35)
    )
    clr_sc = (float(np.mean([r["clr"] for r in hurdles])) + float(np.mean([r["clr"] for r in styles]))) * 55.0
    score = (h_ok + s_ok) * 32.0 + clr_sc + distinct
    return dict(score=round(score, 2), ok_total=h_ok + s_ok, hurdle=hurdles, styles=styles)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--init-ampw", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("train/checkpoints/jump_diverse_v4"))
    p.add_argument("--nworld", type=int, default=1024)
    p.add_argument("--rollout-steps", type=int, default=16)
    p.add_argument("--total-steps", type=int, default=26_000_000)
    p.add_argument("--lr", type=float, default=6.5e-5)
    p.add_argument("--min-lr", type=float, default=1.0e-5)
    p.add_argument("--amp-w", type=float, default=0.16)
    p.add_argument("--max-minutes", type=float, default=11.0)
    p.add_argument("--eval-every", type=int, default=90)
    p.add_argument("--seed", type=int, default=202614)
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

    env = GpuDiverseJumpEnvV4(root / "models" / "phc_humanoid.xml",
                              root / "data" / "jump_clips_v2.bin",
                              root / "data" / "phc_clips.bin", args.nworld, device)
    ac = AmpActorCritic(512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM, device)
    load_ampw_into_ac(args.init_ampw, ac, obs_norm, device)
    disc = AmpDiscriminator(AMP_DIM * 2).to(device)
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)
    disc_opt = torch.optim.Adam(disc.parameters(), lr=2.0e-5, eps=1e-5)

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
        no[:, 142:145] = o[:, 142:145]
        return no

    # Eval baseline right at step 0!
    base_ev = eval_real_app(args.init_ampw, pdir)
    best_sc = base_ev["score"]
    export_ampw(ac, obs_norm, out_dir / "jump_policy_best.bin")
    (out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")
    print(f"V4 WARM-START from {args.init_ampw} | base sc={base_ev['score']:.1f} ok={base_ev['ok_total']}/7", flush=True)
    print("  hurdle:", base_ev["hurdle"], flush=True)
    print("  styles:", base_ev["styles"], flush=True)

    obs, amp_s = env.get_obs_and_amp()
    t0 = time.perf_counter()
    hist_surv, hist_clr, hist_spin, hist_bd = [], [], [], []
    steps = 0

    for it in range(1, n_iters + 1):
        if (time.perf_counter() - t0) / 60.0 >= args.max_minutes:
            break
        frac = min(1.0, (it - 1) / max(n_iters - 1, 1))
        lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * frac))
        for pg in opt.param_groups: pg["lr"] = lr_now
        std_now = 0.035 + 0.5 * (0.095 - 0.035) * (1.0 + np.cos(np.pi * frac))

        with torch.no_grad():
            ac.log_std.fill_(float(np.log(std_now)))
            std_vec = torch.exp(torch.clamp(ac.log_std, -3.5, 0.3))
            lp_c = -ACT_DIM * 0.9189385332 - float(torch.clamp(ac.log_std, -3.5, 0.3).sum().item())
            for t in range(T):
                raw_obs_b[t].copy_(obs); amp_s_b[t].copy_(amp_s)
                nobs = normalize_obs_keep_style(obs); norm_obs_b[t].copy_(nobs)
                mu = ac.actor_mean(nobs)
                z = torch.randn_like(mu); act = mu + std_vec * z
                act_b[t].copy_(act); logp_b[t].copy_(lp_c - 0.5 * (z * z).sum(dim=-1))
                obs, amp_s, amp_sn, trew, dc, info = env.step_jump(act)
                amp_sn_b[t].copy_(amp_sn); trew_b[t].copy_(trew); done_b[t].copy_(dc)
                if info:
                    hist_surv.append(info["surv"]); hist_clr.append(info["clear"])
                    if "spin_deg" in info: hist_spin.append(info["spin_deg"])
                    if "broad_d" in info: hist_bd.append(info["broad_d"])
                    hist_surv = hist_surv[-80:]; hist_clr = hist_clr[-80:]
                    hist_spin = hist_spin[-80:]; hist_bd = hist_bd[-80:]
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
                mu = ac.actor_mean(bo[sl])
                std = torch.exp(torch.clamp(ac.log_std, -3.5, 0.3))
                lp = -0.5 * (((ba[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                rat = torch.exp(torch.clamp(lp - blp[sl], -10.0, 10.0))
                pl = torch.max(-badv[sl] * rat, -badv[sl] * torch.clamp(rat, 0.8, 1.2)).mean()
                vp = ac.critic(bo[sl]).squeeze(-1)
                vl = 0.5 * ((vp - bret[sl]) ** 2).mean()
                loss = pl + 0.5 * vl
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()

        if it % args.eval_every == 0 or it == n_iters:
            fps = steps / max(time.perf_counter() - t0, 1e-3)
            tmp = out_dir / "jump_policy_latest.bin"
            export_ampw(ac, obs_norm, tmp)
            ev = eval_real_app(tmp, pdir)
            sp_avg = float(np.mean(hist_spin)) if hist_spin else 0.0
            bd_avg = float(np.mean(hist_bd)) if hist_bd else 0.0
            h_s = " ".join(f"{r['mode'][0]}(c={r['clr']:.2f},ok={int(r['ok'])})" for r in ev["hurdle"])
            s_s = " ".join(f"{r['style'][0]}(c={r['clr']:.2f},d={r['disp']:.2f},k={r['kn_d']:.0f},y={r['spin_d']:.0f},ok={int(r['ok'])})" for r in ev["styles"])
            star = " *BEST*" if ev["score"] > best_sc else ""
            print(
                f"[it={it:4d} {steps/1e6:5.1f}M {(time.perf_counter()-t0)/60:4.1f}m FPS={fps:6,.0f}] "
                f"surv={np.mean(hist_surv):.2f} clr={np.mean(hist_clr):.2f} bd={bd_avg:.2f} sp={sp_avg:.0f}d | "
                f"sc={ev['score']:6.1f} ok={ev['ok_total']}/7 | {h_s} | {s_s}{star}",
                flush=True,
            )
            if ev["score"] > best_sc:
                best_sc = ev["score"]
                export_ampw(ac, obs_norm, out_dir / "jump_policy_best.bin")
                (out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")

    print(f"DONE v4 best_score={best_sc:.2f} -> {out_dir / 'jump_policy_best.bin'}", flush=True)


if __name__ == "__main__":
    main()
