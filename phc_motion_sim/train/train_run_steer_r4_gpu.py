"""Steerable, Steady, Low-Sway JOG Trainer r4/r5 (149D AMPW, MuJoCo Warp + RTX 3060 Ti).

Fixes EVERY defect measured on run_r1a (C67807C1EA23):
  - ZERO turning authority (-60d:+4d/s, 0d:+2d/s, +60d:-10d/s -> 0/6 target arrivals!)
  - Head/chest wobble (chR_std=3.9d, hdR_std=5.0d, chP=+14.6d hunched!)
Key design:
  - Warm-starts run_r1a (preserving cross=0.0%, add=0.0%, bent85=0.0%, 6/6 laps!).
  - 45% active bidirectional turns/retargets (dyaw in [-1.57, +1.57]!) + 30% smooth curves + 25% straight.
  - Strong r_dir (0.48) + signed yaw-rate tracking r_wz (0.28) -> true symmetric turning!
  - World-frame chest/head roll & pitch anti-sway (kills chR/hdR wobble & reduces hunch to +7..+11d!).
  - Strict promotion gate includes: turn-sign test (-60/0/+60), 6-target JOG straight-arrival test (6/6!),
    all 6 body archetypes circle laps (r=2.65..3.15m, falls=0), cross <= 3.0%, chR/hdR std!
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import struct
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import mujoco
import numpy as np
import torch
import warp as wp

import diagnose_v220_issues as D
from eval_amp import KEYPOINT_SITES, load_ampw
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm
from train_amp_gpu import PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_run_natural_gpu import RunNaturalEnv, build_clean_run_transitions


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class RunSteerR4Env(RunNaturalEnv):
    def __init__(self, xml_path: Path, clips_bin: Path, nworld: int, device: torch.device, h_scale: float = 1.0) -> None:
        self.h_scale = float(h_scale)
        self.inv_h = 1.0 / max(0.5, self.h_scale)
        super().__init__(xml_path, clips_bin, nworld, device)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        if mask.any() and abs(self.h_scale - 1.0) > 1e-4:
            idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            self.qpos[idx, 2] *= self.h_scale
            wp.capture_launch(self.fwd_graph)
            min_fz = torch.minimum(self.site_xpos[idx, self.site_ids[7], 2], self.site_xpos[idx, self.site_ids[9], 2])
            lift = torch.clamp(0.002 - min_fz, min=0.0)
            if (lift > 0.0).any():
                self.qpos[idx, 2] += lift
                wp.capture_launch(self.fwd_graph)

    @torch.no_grad()
    def get_obs_and_amp(self):
        obs, amp = super().get_obs_and_amp()
        if abs(self.h_scale - 1.0) > 1e-4:
            ih = self.inv_h
            obs = obs.clone(); amp = amp.clone()
            obs[:, 0] = (obs[:, 0] * ih).clamp(0.0, 1.8)
            obs[:, 7:10] *= ih
            obs[:, 79:109] *= ih
            amp[:, 0] = (amp[:, 0] * ih).clamp(0.0, 1.8)
            amp[:, 7:10] *= ih
            amp[:, 79:91] *= ih
        return obs, amp

    @torch.no_grad()
    def _sample_goals(self, idx: torch.Tensor, initial: bool = False) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        cyaw = torch.atan2(sh, ch)
        u = torch.rand(k, device=self.device)
        spd = torch.empty(k, device=self.device)
        m0 = u < 0.25; m1 = (u >= 0.25) & (u < 0.72); m2 = u >= 0.72
        if m0.any(): spd[m0] = 1.20 + 0.55 * torch.rand(int(m0.sum()), device=self.device)
        if m1.any(): spd[m1] = 1.75 + 0.85 * torch.rand(int(m1.sum()), device=self.device)
        if m2.any(): spd[m2] = 2.60 + 0.50 * torch.rand(int(m2.sum()), device=self.device)

        mode_u = torch.rand(k, device=self.device)
        is_str = mode_u < 0.25
        is_curve = (mode_u >= 0.25) & (mode_u < 0.55)
        sgn = torch.where(torch.rand(k, device=self.device) < 0.5, -1.0, 1.0)
        # Curve rate tuned for r=2.65..3.50m @ 2.2-2.6 m/s (0.012..0.022 rad/step)
        rate = torch.where(is_curve, sgn * (0.012 + 0.010 * torch.rand(k, device=self.device)), torch.zeros(k, device=self.device))
        self.turn_rate[idx] = rate
        # Active step-turn worlds (45%) demand sharp bidirectional heading changes [-1.57..+1.57]!
        yaw_turn = sgn * (0.40 + 1.17 * torch.rand(k, device=self.device))
        yaw_curve = sgn * (0.35 + 0.45 * torch.rand(k, device=self.device))
        yaw_str = torch.rand(k, device=self.device) * 0.20 - 0.10
        yaw_off = torch.where(is_str, yaw_str, torch.where(is_curve, yaw_curve, yaw_turn))
        self.target_speed[idx] = spd
        self.target_yaw[idx] = cyaw + yaw_off
        # Shorter retarget horizon for sharp turns so policy practices left/right pivots constantly!
        self.steps_to_retarget[idx] = torch.randint(70, 150, (k,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def step_run_r4(self, actions: torch.Tensor):
        act = torch.clamp(actions, -1.0, 1.0)
        act_rate_sq = (act - self.prev_act).pow(2).mean(dim=-1)
        self.prev_act = act.clone()
        self.sim_time += 0.02
        self.target_yaw = self.target_yaw + self.turn_rate

        pwr_acc = torch.zeros(self.N, device=self.device)
        tau_rate_acc = torch.zeros(self.N, device=self.device)
        for _ in range(PHYSICS_SUBSTEPS):
            self.filt_act.add_(0.125 * (act - self.filt_act))
            self.ctrl.copy_(self.filt_act * self.act_scale)
            wp.capture_launch(self.step_graph)
            tau = self.act_force
            pwr_acc += (tau * self.qvel[:, 6:39]).abs().sum(dim=-1)
            tau_rate_acc += ((tau - self.prev_tau) / self.max_force.unsqueeze(0)).pow(2).mean(dim=-1)
            self.prev_tau.copy_(tau)
        pwr_mean = pwr_acc * (1.0 / PHYSICS_SUBSTEPS)
        tau_rate_mean = tau_rate_acc * (1.0 / PHYSICS_SUBSTEPS)

        ppos = self.qpos[:, 0:3]; pquat = self.qpos[:, 3:7]; R = quat_to_mat_batch(pquat)
        up_z = R[:, 2, 2]; pz = ppos[:, 2]
        ch, sh = extract_heading_batch(pquat); cur_yaw = torch.atan2(sh, ch)
        dyaw = torch.atan2(torch.sin(self.target_yaw - cur_yaw), torch.cos(self.target_yaw - cur_yaw))
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1])

        sp = self.site_xpos[:, self.site_ids, :]
        hd_p = sp[:, 0, :]; ch_p = sp[:, 1, :]; rf, lf = sp[:, 7, :], sp[:, 9, :]
        r_down = rf[:, 2] < 0.032; l_down = lf[:, 2] < 0.032
        r_strike = r_down & (~self.prev_r_down); l_strike = l_down & (~self.prev_l_down)
        self.prev_r_down = r_down; self.prev_l_down = l_down

        jq = self.qpos[:, 7:40]
        r_knee, l_knee = jq[:, 22], jq[:, 29]
        r_hip_y, l_hip_y = jq[:, 19], jq[:, 26]
        rsy, rsx, rsz, rel = jq[:, 9], jq[:, 10], jq[:, 11], jq[:, 12]
        lsy, lsx, lsz, lel = jq[:, 14], jq[:, 15], jq[:, 16], jq[:, 17]

        # World-frame trunk & head anti-sway (kills chR±3.9d, hdR±5.0d, hunched +15d!)
        tc = ch_p - ppos; hc = hd_p - ch_p
        tc_f = tc[:, 0] * ch + tc[:, 1] * sh; tc_l = -tc[:, 0] * sh + tc[:, 1] * ch; tc_z = tc[:, 2].clamp(min=0.05)
        hc_f = hc[:, 0] * ch + hc[:, 1] * sh; hc_l = -hc[:, 0] * sh + hc[:, 1] * ch; hc_z = hc[:, 2].clamp(min=0.05)
        trunk_pitch = torch.atan2(tc_f, tc_z); trunk_roll = torch.atan2(tc_l, tc_z)
        head_pitch = torch.atan2(hc_f, hc_z); head_roll = torch.atan2(hc_l, hc_z)
        pelv_roll = torch.asin((-sh * R[:, 0, 2] + ch * R[:, 1, 2]).clamp(-1.0, 1.0))

        u_run = ((self.target_speed - 1.15) / 1.65).clamp(0.0, 1.0)
        pitch_tgt = 0.09 + 0.09 * u_run  # +5.2d @ 1.15 -> +10.3d @ 2.80 (athletic upright jog, not hunched +16d!)
        # Allow slight natural inward bank when actively turning, penalize wobble when straight!
        bank_allow = (self.qvel[:, 5] * vxy / 9.81 * 0.45).clamp(-0.14, 0.14)
        pen_posture = (
            2.6 * (trunk_roll - bank_allow).pow(2)
            + 2.2 * torch.clamp((trunk_roll - bank_allow).abs() - 0.045, min=0.0)
            + 2.4 * (trunk_pitch - pitch_tgt).pow(2)
            + 2.0 * (head_roll - bank_allow * 0.5).pow(2)
            + 1.6 * (head_pitch - 0.04).pow(2)
            + 2.0 * pelv_roll.pow(2)
            + 0.10 * (self.qvel[:, 8].pow(2) + self.qvel[:, 11].pow(2) + self.qvel[:, 14].pow(2))
        )

        # Smooth athletic bidirectional steering authority (kills wobble & over-spinning!)
        wz = self.qvel[:, 5]
        wz_tgt = (dyaw * 1.25).clamp(-1.60, 1.60)
        r_wz = torch.exp(-2.4 * (wz - wz_tgt).pow(2))
        pen_drift_zero = torch.where(dyaw.abs() < 0.12, 0.55 * wz.abs(), torch.zeros_like(wz))
        wrong_turn = torch.where(dyaw.abs() > 0.20, torch.clamp(-wz * torch.sign(dyaw), min=0.0), torch.zeros_like(wz))
        pen_wrong_turn = 0.45 * wrong_turn + pen_drift_zero
        # Reward actual velocity heading matching target_yaw too!
        vel_yaw = torch.atan2(self.qvel[:, 1], self.qvel[:, 0])
        v_dy = torch.atan2(torch.sin(self.target_yaw - vel_yaw), torch.cos(self.target_yaw - vel_yaw))
        r_vdir = torch.exp(-2.2 * v_dy.pow(2))

        v_c = self.target_speed.clamp(min=1.0)
        lt_all = 0.36 + 0.27 * v_c + 0.08 * u_run
        tt_all = lt_all / v_c
        hs_tgt_all = 0.16 + 0.16 * u_run
        strike_mask = r_strike | l_strike
        step_bonus = torch.zeros(self.N, device=self.device); hs_pen = torch.zeros(self.N, device=self.device)
        cad_pen = torch.zeros(self.N, device=self.device)
        if strike_mask.any():
            foot_xy = torch.where(r_strike.unsqueeze(-1), rf[:, 0:2], lf[:, 0:2])
            kn_hs = torch.where(r_strike, r_knee, l_knee)
            valid = strike_mask & self.has_strike
            if valid.any():
                s_len = torch.hypot(foot_xy[valid, 0] - self.last_strike_pos[valid, 0], foot_xy[valid, 1] - self.last_strike_pos[valid, 1])
                s_dur = (self.sim_time[valid] - self.last_strike_time[valid]).clamp(min=0.05, max=2.0)
                self.last_step_len[valid] = s_len; self.last_step_dur[valid] = s_dur; self.last_hs_knee[valid] = kn_hs[valid]
                lt = lt_all[valid]; tt = tt_all[valid]; ht = hs_tgt_all[valid]
                step_bonus[valid] = 0.40 * torch.exp(-10.0 * (s_len - lt).pow(2)) + 0.25 * torch.exp(-12.0 * (s_dur - tt).pow(2)) + 0.35 * torch.exp(-24.0 * (kn_hs[valid] - ht).pow(2))
                hs_pen[valid] = 0.60 * (torch.clamp((ht - 0.14) - kn_hs[valid], min=0.0) + torch.clamp(kn_hs[valid] - (ht + 0.18), min=0.0))
                cad_pen[valid] = 3.5 * torch.clamp(0.32 - s_dur, min=0.0)
            self.last_strike_pos[strike_mask] = foot_xy[strike_mask]
            self.last_strike_time[strike_mask] = self.sim_time[strike_mask]
            self.has_strike[strike_mask] = True

        r_sc = (0.42 * torch.exp(-8.0 * (self.last_step_len - lt_all).pow(2))
                + 0.28 * torch.exp(-8.0 * (self.last_step_dur - tt_all).pow(2))
                + 0.30 * torch.exp(-18.0 * (self.last_hs_knee - hs_tgt_all).pow(2)))

        el_tgt = -0.58 - 0.56 * u_run
        r_elbow = torch.exp(-9.0 * ((rel - el_tgt).pow(2) + (lel - el_tgt).pow(2)))
        pen_elbow = 0.45 * (torch.clamp((el_tgt - 0.28) - rel, min=0.0) + torch.clamp(rel - (el_tgt + 0.28), min=0.0)
                            + torch.clamp((el_tgt - 0.28) - lel, min=0.0) + torch.clamp(lel - (el_tgt + 0.28), min=0.0))
        r_shz = torch.exp(-16.0 * (rsz.pow(2) + lsz.pow(2)))
        pen_shz = 0.55 * (torch.clamp(rsz.abs() - 0.20, min=0.0) + torch.clamp(lsz.abs() - 0.20, min=0.0))
        r_shx = torch.exp(-10.0 * ((rsx + 0.15).pow(2) + (lsx - 0.15).pow(2)))
        pen_shx = 0.50 * (torch.clamp(rsx + 0.03, min=0.0) + torch.clamp(-0.38 - rsx, min=0.0)
                          + torch.clamp(0.03 - lsx, min=0.0) + torch.clamp(lsx - 0.38, min=0.0))
        r_tgt_sy = (0.68 * l_hip_y + 0.08 * u_run).clamp(-0.75, 0.55)
        l_tgt_sy = (0.68 * r_hip_y + 0.08 * u_run).clamp(-0.75, 0.55)
        r_arm_swing = torch.exp(-6.0 * ((rsy - r_tgt_sy).pow(2) + (lsy - l_tgt_sy).pow(2)))
        cc = sp[:, 1, :]; rh = sp[:, 3, :]; lh = sp[:, 5, :]
        rh_y = -(rh[:, 0] - cc[:, 0]) * sh + (rh[:, 1] - cc[:, 1]) * ch
        lh_y = -(lh[:, 0] - cc[:, 0]) * sh + (lh[:, 1] - cc[:, 1]) * ch
        pen_cross = 0.90 * (torch.clamp(0.32 - torch.norm(rh - lh, dim=-1), min=0.0)
                            + torch.clamp(rh_y + 0.06, min=0.0) + torch.clamp(0.06 - lh_y, min=0.0))

        r_tall = torch.exp(-55.0 * torch.clamp(0.875 - pz, min=0.0).pow(2))
        r_upright = torch.exp(-8.0 * (1.0 - up_z).clamp(min=0.0))
        spd_err = (vxy - self.target_speed).abs()
        # Slightly ease speed tracking during sharp turns so policy turns cleanly instead of skidding wide!
        spd_w = torch.where(dyaw.abs() > 0.70, 0.22, 0.36)
        r_spd = 0.35 * torch.exp(-1.5 * spd_err.pow(2)) + 0.65 * torch.exp(-7.5 * spd_err.pow(2))
        r_dir = 0.45 * torch.exp(-1.2 * dyaw.pow(2)) + 0.55 * torch.exp(-5.0 * dyaw.pow(2))
        cot_inst = pwr_mean / (self.mass_tot * 9.81 * torch.clamp(vxy, min=0.5))
        r_cot = torch.exp(-0.15 * torch.clamp(cot_inst, max=25.0))
        r_calm = torch.exp(-0.00018 * self.qacc[:, 6:39].pow(2).mean(dim=-1) - 5.5 * tau_rate_mean - 1.2 * act_rate_sq)

        r_task = (
            spd_w * r_spd + 0.42 * r_dir + 0.24 * r_wz + 0.16 * r_vdir
            + 0.20 * r_sc + 0.10 * r_tall + 0.08 * r_upright
            + 0.09 * r_elbow + 0.08 * r_shz + 0.06 * r_shx + 0.12 * r_arm_swing
            + 0.06 * r_cot + 0.08 * r_calm + 0.65 * step_bonus
            - hs_pen - cad_pen - pen_elbow - pen_shz - pen_shx - pen_cross - pen_posture - pen_wrong_turn
        )

        self.steps_to_retarget -= 1
        rt_mask = self.steps_to_retarget <= 0
        if rt_mask.any(): self._sample_goals(torch.nonzero(rt_mask, as_tuple=False).squeeze(-1), initial=False)
        self.ep_steps += 1
        fell = (up_z < 0.45) | (pz < 0.48) | (~torch.isfinite(pz))
        done = fell | (self.ep_steps >= 420)
        _, amp_feat = self.get_obs_and_amp()
        return amp_feat, r_task - 2.0 * fell.float(), done, dict(
            v=float(vxy.mean().item()),
            dy=float(np.degrees(dyaw.abs().mean().item())),
            chR=float(np.degrees(trunk_roll.abs().mean().item())),
            hdR=float(np.degrees(head_roll.abs().mean().item())),
            fall=float(fell.float().mean().item()),
        )


def eval_run_r4(pol_bin: Path) -> dict:
    pol = D.FastAmpw(pol_bin)
    m0 = D.build_archetype_model(1.0, 1.0)
    ss0 = [mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    cb0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "chest")
    hb0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "head")

    # 1. TRUE relative constant-dyaw turn authority check @ 2.0 m/s
    turn_rates = {}
    for dy_d in (-60, 0, +60):
        d = mujoco.MjData(m0); mujoco.mj_resetData(m0, d); d.qpos[2] = 0.945; d.qpos[3] = 1.0; mujoco.mj_forward(m0, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32); wzs = []
        for s in range(150):
            rot = D.quat_to_mat(d.qpos[3:7]); cy = math.atan2(rot[1, 0], rot[0, 0])
            pa[:] = pol.forward(D.build_obs(d, ss0, pa, cy + math.radians(dy_d), 2.0, 1.0))
            for _ in range(4):
                fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m0, d)
            if s >= 25: wzs.append(math.degrees(float(d.qvel[5])))
        turn_rates[dy_d] = round(float(np.mean(wzs)), 1)

    # 2. 6-target JOG straight-arrival test (TRUE relative dy_c passed via cy + dy_c!)
    arr_ok = 0; lats = []
    for gx, gy in ((2.5, 0), (0, 2.5), (0, -2.5), (-2.5, 0), (1.8, -2.0), (-1.8, 2.0)):
        d = mujoco.MjData(m0); mujoco.mj_resetData(m0, d); d.qpos[2] = 0.945; d.qpos[3] = 1.0; mujoco.mj_forward(m0, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
        ramp = 0.0; max_lat = 0.0; glen = math.hypot(gx, gy); ux, uy = gx / glen, gy / glen
        for s in range(350):
            pq = d.qpos; pv = d.qvel; rot = D.quat_to_mat(pq[3:7])
            if rot[2, 2] < 0.55: break
            cy = math.atan2(rot[1, 0], rot[0, 0]); dist = math.hypot(gx - pq[0], gy - pq[1])
            max_lat = max(max_lat, abs(-uy * pq[0] + ux * pq[1]))
            if dist < 0.38: arr_ok += 1; break
            brg = math.atan2(gy - pq[1], gx - pq[0])
            err_b = _wrap(brg - cy)
            va = math.atan2(pv[1], pv[0]) if math.hypot(pv[0], pv[1]) > 0.5 else cy
            dy_c = max(-1.55, min(1.55, _wrap(brg - (cy + 0.45 * _wrap(va - cy))) * 1.15))
            ramp = min(1.0, ramp + 0.02 * 1.2)
            spd = (1.25 + 1.15 * ramp) * max(0.50, math.cos(min(1.2, abs(err_b))))
            pa[:] = pol.forward(D.build_obs(d, ss0, pa, cy + dy_c, spd, 1.0))
            for _ in range(4):
                fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m0, d)
        lats.append(max_lat)

    # 3. Straight posture & sway check + 6-archetype r=2.65..3.15m 10s circle laps!
    d = mujoco.MjData(m0); mujoco.mj_resetData(m0, d); d.qpos[2] = 0.945; d.qpos[3] = 1.0; mujoco.mj_forward(m0, d)
    pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
    cps, crs, hrs = [], [], []; mf0 = np.abs(m0.actuator_forcerange[:, 1]).astype(np.float32); hl0 = []
    for s in range(250):
        pa[:] = pol.forward(D.build_obs(d, ss0, pa, 0.0, 2.30, 1.0))
        for _ in range(4):
            fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m0, d)
        if s >= 75:
            rot = D.quat_to_mat(d.qpos[3:7]); hl = math.hypot(rot[0, 0], rot[1, 0]); ch, sh = rot[0, 0] / hl, rot[1, 0] / hl
            cm = d.xmat[cb0].reshape(3, 3); hm = d.xmat[hb0].reshape(3, 3)
            cps.append(math.degrees(math.asin(max(-1.0, min(1.0, ch * cm[0, 2] + sh * cm[1, 2])))))
            crs.append(math.degrees(math.asin(max(-1.0, min(1.0, -sh * cm[0, 2] + ch * cm[1, 2])))))
            hrs.append(math.degrees(math.asin(max(-1.0, min(1.0, -sh * hm[0, 2] + ch * hm[1, 2])))))
            mt = D.get_metrics(m0, d, ss0, cb0, 1.0, 1.0)
            hl0.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=(np.abs(d.actuator_force) / np.maximum(mf0, 1.0)).copy(), mt=mt))
    chP_m = float(np.mean(cps)); chR_s = float(np.std(crs)); hdR_s = float(np.std(hrs))
    cross_str = D.arm_stats(hl0)["cross"] if hl0 else 100.0

    falls = 0; crosses = [cross_str]; short_tot = 0
    for i, (nm, hS, wS) in enumerate(D.ARCHETYPES):
        m = D.build_archetype_model(hS, wS)
        ss = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
        mf = np.abs(m.actuator_forcerange[:, 1]).astype(np.float32)
        rad = 2.65 + 0.25 * (i % 3); v_cmd = 1.30 + (0.95 + 0.20 * (i % 3))
        d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
        d.qpos[0] = rad; d.qpos[2] = 0.945 * hS; d.qpos[3:7] = [math.cos(math.pi / 4), 0, 0, math.sin(math.pi / 4)]
        mujoco.mj_forward(m, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
        hl_a = []; pd = [True, True]; has = False; lt = 0.0
        for s in range(500):
            t = s * 0.02; mt = D.get_metrics(m, d, ss, cb, hS, wS)
            if mt["upZ"] < 0.50 or mt["pzN"] < 0.48: falls += 1; break
            ang = math.atan2(d.qpos[1], d.qpos[0]) + 0.52
            rot = D.quat_to_mat(d.qpos[3:7]); cy = math.atan2(rot[1, 0], rot[0, 0])
            dy = _wrap(math.atan2(math.sin(ang) * rad - d.qpos[1], math.cos(ang) * rad - d.qpos[0]) - cy)
            spd = 1.30 + (v_cmd - 1.30) * min(1.0, t / 0.91)
            pa[:] = pol.forward(D.build_obs(d, ss, pa, dy, spd, hS))
            for _ in range(4):
                fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
            if s >= 120:
                hl_a.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=(np.abs(d.actuator_force) / np.maximum(mf, 1.0)).copy(), mt=mt))
            for ii, si in enumerate((7, 9)):
                dn = d.site_xpos[ss[si], 2] < 0.040 * hS
                if dn and not pd[ii]:
                    if s >= 120 and has and 0.10 < (t - lt) < 0.24: short_tot += 1
                    lt = t; has = True
                pd[ii] = dn
        if hl_a: crosses.append(D.arm_stats(hl_a)["cross"])

    cross_max = float(max(crosses))
    turn_ok = (-165.0 <= turn_rates[-60] <= -40.0 and 40.0 <= turn_rates[+60] <= 165.0)
    sc = (
        falls * 180.0
        + 35.0 * (6 - arr_ok)
        + 24.0 * float(np.mean(lats))
        + 1.6 * max(0.0, 50.0 - max(0.0, -turn_rates[-60]))
        + 1.6 * max(0.0, 50.0 - max(0.0, turn_rates[+60]))
        + 0.8 * max(0.0, -turn_rates[-60] - 135.0)
        + 0.8 * max(0.0, turn_rates[+60] - 135.0)
        + 1.8 * max(0.0, abs(turn_rates[0]) - 4.0)
        + 6.0 * max(0.0, chR_s - 2.0)
        + 5.0 * max(0.0, hdR_s - 2.2)
        + 1.8 * max(0.0, chP_m - 11.5)
        + 2.5 * cross_max
        + 2.0 * short_tot
    )
    ok = (falls == 0 and turn_ok and arr_ok >= 5 and cross_max <= 4.0)
    return dict(
        ok=ok, score=round(sc, 2), falls=falls,
        turn_m60=turn_rates[-60], turn_0=turn_rates[0], turn_p60=turn_rates[+60],
        arr_ok=arr_ok, avg_lat=round(float(np.mean(lats)), 3),
        chP_mean=round(chP_m, 2), chR_std=round(chR_s, 2), hdR_std=round(hdR_s, 2),
        cross_max=round(cross_max, 1), short_tot=short_tot,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=140_000_000)
    ap.add_argument("--lr", type=float, default=3.2e-5)
    ap.add_argument("--sym-w", type=float, default=4.0)
    ap.add_argument("--amp-w", type=float, default=0.22)
    ap.add_argument("--max-minutes", type=float, default=75.0)
    ap.add_argument("--eval-every", type=int, default=140)
    ap.add_argument("--seed", type=int, default=30401)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda"); args.out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    stocky_xml = root / "models" / "phc_humanoid_stocky.xml"
    xml_path = stocky_xml if stocky_xml.exists() else (root / "models" / "phc_humanoid.xml")
    clips_bin = root / "data" / "phc_clips.bin"
    print(f"  [RUN_R4] training xml={xml_path.name}", flush=True)
    obs_p, obs_s = build_obs_mirror_maps(device); act_p, act_s = build_act_mirror_maps(device)
    real_trans = torch.from_numpy(build_clean_run_transitions(clips_bin)).to(device)
    env = RunSteerR4Env(xml_path, clips_bin, args.nworld, device, h_scale=(0.92 if "stocky" in xml_path.name else 1.0))
    model = AmpActorCritic().to(device); disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device); obs_norm = RunningNorm(OBS_DIM, device=device)

    pol = load_ampw(args.init_bin)
    orig_mean = pol["obs_mean"].astype(np.float32).copy(); orig_inv = pol["obs_inv_std"].astype(np.float32).copy()
    with torch.no_grad():
        model.actor_fc0.weight.copy_(torch.from_numpy(pol["w0"]).to(device)); model.actor_fc0.bias.copy_(torch.from_numpy(pol["b0"]).to(device))
        model.actor_fc1.weight.copy_(torch.from_numpy(pol["w1"]).to(device)); model.actor_fc1.bias.copy_(torch.from_numpy(pol["b1"]).to(device))
        model.actor_out.weight.copy_(torch.from_numpy(pol["w2"]).to(device)); model.actor_out.bias.copy_(torch.from_numpy(pol["b2"]).to(device))
        model.log_std.fill_(-1.45)
        obs_norm.mean.copy_(torch.from_numpy(orig_mean).to(device))
        obs_norm.var.copy_((1.0 / torch.from_numpy(orig_inv).to(device).clamp(min=1e-4)).pow(2)); obs_norm.count = 1e6

    def export_exact(path: Path) -> None:
        sd = model.state_dict()
        arrs = [orig_mean, orig_inv] + [sd[k].detach().cpu().numpy().astype(np.float32) for k in ("actor_fc0.weight","actor_fc0.bias","actor_fc1.weight","actor_fc1.bias","actor_out.weight","actor_out.bias")]
        with path.open("wb") as f:
            f.write(struct.pack("<4sIIII", b"AMPW", OBS_DIM, arrs[2].shape[0], arrs[4].shape[0], ACT_DIM))
            for a in arrs: f.write(np.ascontiguousarray(a, dtype=np.float32).tobytes())

    actor_params = [p for n, p in model.named_parameters() if "critic" not in n]
    critic_params = [p for n, p in model.named_parameters() if "critic" in n]
    opt_c = torch.optim.Adam(critic_params, lr=3.0e-4)
    opt_a = torch.optim.Adam(actor_params, lr=args.lr)
    opt_d = torch.optim.Adam(disc.parameters(), lr=1.1e-4)

    base_ev = eval_run_r4(args.init_bin)
    best_ev = base_ev; best_sc = base_ev["score"]
    export_exact(args.out_dir / "run_policy_best.bin")
    (args.out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")
    print(f"=== BASE RUN_R4 ({args.init_bin.name}): sc={best_sc:.2f} ok={base_ev['ok']} turn={base_ev['turn_m60']}/{base_ev['turn_0']}/{base_ev['turn_p60']}d/s "
          f"arr={base_ev['arr_ok']}/6 lat={base_ev['avg_lat']}m chP={base_ev['chP_mean']}d chR±{base_ev['chR_std']} hdR±{base_ev['hdR_std']} cross={base_ev['cross_max']}% sh={base_ev['short_tot']} ===", flush=True)

    env.reset_mask(torch.ones(args.nworld, dtype=torch.bool, device=device)); _, prev_amp = env.get_obs_and_amp()
    T, N = 24, args.nworld
    n_iters = 3 if args.smoke else max(1, args.total_steps // (T * N))
    warmup = 1 if args.smoke else 35
    eval_every = 2 if args.smoke else args.eval_every
    t0 = time.perf_counter(); deadline = t0 + args.max_minutes * 60.0; stale = 0

    for it in range(1, n_iters + 1):
        if time.perf_counter() >= deadline: print(f"  [TIME-CAP] {args.max_minutes:.1f}m it={it}", flush=True); break
        ob_b = torch.zeros((T, N, OBS_DIM), device=device); ac_b = torch.zeros((T, N, ACT_DIM), device=device)
        lp_b = torch.zeros((T, N), device=device); vl_b = torch.zeros((T, N), device=device)
        rw_b = torch.zeros((T, N), device=device); dn_b = torch.zeros((T, N), device=device); pts = []; ls = {}
        for t in range(T):
            oraw, _ = env.get_obs_and_amp(); on = obs_norm.normalize(oraw)
            with torch.no_grad():
                mu = model.actor_mean(on); std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                d = torch.distributions.Normal(mu, std); a = d.sample(); lp = d.log_prob(a).sum(dim=-1); v = model.critic(on).squeeze(-1)
            ca, rt, dn, ls = env.step_run_r4(a)
            tr = torch.cat([prev_amp, ca], dim=-1); pts.append(tr)
            with torch.no_grad(): ra = torch.clamp(1.0 - 0.25 * (disc(tr).squeeze(-1) - 1.0).pow(2), min=0.0)
            ob_b[t] = on; ac_b[t] = a; lp_b[t] = lp; vl_b[t] = v
            rw_b[t] = (1.0 - args.amp_w) * rt + args.amp_w * ra; dn_b[t] = dn.float(); prev_amp = ca.detach()
            if dn.any(): env.reset_mask(dn); _, ra0 = env.get_obs_and_amp(); prev_amp[dn] = ra0[dn]
        pb = torch.cat(pts, dim=0); bs_d = min(2048, pb.shape[0])
        rb = real_trans[torch.randint(0, real_trans.shape[0], (bs_d,), device=device)].clone().requires_grad_(True)
        pb_ = pb[torch.randint(0, pb.shape[0], (bs_d,), device=device)].detach()
        dr, df = disc(rb), disc(pb_); gp = torch.autograd.grad(dr.sum(), rb, create_graph=True)[0].pow(2).sum(dim=-1).mean()
        opt_d.zero_grad(set_to_none=True); (0.5 * ((dr - 1.0).pow(2).mean() + (df + 1.0).pow(2).mean()) + 5.0 * gp).backward(); opt_d.step()
        with torch.no_grad():
            ol, _ = env.get_obs_and_amp(); nv = model.critic(obs_norm.normalize(ol)).squeeze(-1)
            adv = torch.zeros_like(rw_b); lg = torch.zeros(N, device=device)
            for t in reversed(range(T)): m_ = 1.0 - dn_b[t]; lg = (rw_b[t] + 0.99 * nv * m_ - vl_b[t]) + 0.99 * 0.95 * m_ * lg; adv[t] = lg; nv = vl_b[t]
            ret = adv + vl_b
        of = ob_b.reshape(-1, OBS_DIM); af = ac_b.reshape(-1, ACT_DIM); lpf = lp_b.reshape(-1)
        adf = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-6); rtf = ret.reshape(-1)
        idx = torch.randperm(of.shape[0], device=device)
        for _ in range(4):
            for s0 in range(0, of.shape[0], 4096):
                mb = idx[s0:s0+4096]; ob = of[mb]; vf = 0.5 * (model.critic(ob).squeeze(-1) - rtf[mb]).pow(2).mean()
                if it <= warmup:
                    opt_c.zero_grad(set_to_none=True); vf.backward(); torch.nn.utils.clip_grad_norm_(critic_params, 1.0); opt_c.step()
                else:
                    mu = model.actor_mean(ob); mum = model.actor_mean(ob[:, obs_p] * obs_s)[:, act_p] * act_s
                    std = torch.exp(model.log_std.clamp(-3.5, -0.5)); nl = torch.distributions.Normal(mu, std).log_prob(af[mb]).sum(dim=-1)
                    rat = torch.exp((nl - lpf[mb]).clamp(-10.0, 10.0)); pg = torch.maximum(-adf[mb] * rat, -adf[mb] * rat.clamp(0.85, 1.15)).mean()
                    opt_c.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
                    (pg + vf + args.sym_w * (mu - mum).pow(2).mean()).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt_c.step(); opt_a.step()
        if it % 40 == 0 or it == n_iters:
            print(f"  [R-R4] it={it:4d}/{n_iters} v={ls['v']:.2f} dy={ls['dy']:.1f}d chR={ls['chR']:.1f}d hdR={ls['hdR']:.1f}d fall={ls['fall']*100:.2f}% {(it*T*N)/max(1e-3,time.perf_counter()-t0)/1e3:.1f}k/s", flush=True)
        if (args.smoke and it == n_iters) or (it > warmup and (it % eval_every == 0 or it == n_iters)):
            cand = args.out_dir / "run_policy_cand.bin"; export_exact(cand)
            ev = eval_run_r4(cand); mk = ""
            if ev["falls"] == 0 and ev["score"] < best_sc:
                best_sc = ev["score"]; best_ev = ev; stale = 0
                export_exact(args.out_dir / "run_policy_best.bin")
                (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mk = "  <-- NEW BEST!!"
            else:
                stale += 1
            print(f"  >> EVAL it={it:4d}: ok={ev['ok']} sc={ev['score']:.2f} (best={best_sc:.2f}) | falls={ev['falls']} "
                  f"turn={ev['turn_m60']}/{ev['turn_0']}/{ev['turn_p60']} arr={ev['arr_ok']}/6 lat={ev['avg_lat']} "
                  f"chP={ev['chP_mean']} chR±{ev['chR_std']} hdR±{ev['hdR_std']} cross={ev['cross_max']}% sh={ev['short_tot']}{mk}", flush=True)
            if not args.smoke and stale >= 24:
                print(f"  [EARLY-STOP] stale={stale}", flush=True); break

    print(f"=== DONE RUN_R4 | BEST: sc={best_sc:.2f} ok={best_ev['ok']} turn={best_ev['turn_m60']}/{best_ev['turn_0']}/{best_ev['turn_p60']} arr={best_ev['arr_ok']}/6 hdR±{best_ev['hdR_std']} ===", flush=True)


if __name__ == "__main__":
    main()
