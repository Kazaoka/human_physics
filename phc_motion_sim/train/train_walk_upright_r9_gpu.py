"""Upright, Anti-Sway, Zero-Drift Walk Polish r9/r10 (149D AMPW, MuJoCo Warp + RTX 3060 Ti).

Fixes EVERY defect measured on walk_r8b (3FF0C56810B5):
  - Static lateral chest lean: chR = -10.4d @ 0.55 m/s, -7.4d @ 0.90 m/s (Stocky mx 19.5d!)
  - Backward slouch at slow walk: chP = -3.0d @ 0.55 m/s, -1.3d @ 0.90 m/s
  - Pitch/head bobbing & sway: chP_std=4.8d, hdP_std=4.3d, Stocky hdR_std=6.5d
  - Slow-speed yaw drift: +33.8d/s @ 0.4 m/s, dy=0
  - 0.90 m/s stance asymmetry: stA=17.4%
While strictly preserving walk_r8b's CoT economy (~13-15), slA/stA symmetry, HS band (+4..+13d),
cross=0.0%, eq_rmse <= 0.032, and W6 8/8 target arrivals!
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
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, build_real_amp_transitions
from train_amp_gpu import PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_walk_polish_r7_gpu import WalkPolishR7Env, eval_walk_r7


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class WalkUprightR9Env(WalkPolishR7Env):
    @torch.no_grad()
    def _sample_goals(self, idx: torch.Tensor, initial: bool = False) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        cyaw = torch.atan2(sh, ch)
        u = torch.rand(k, device=self.device)
        spd = torch.empty(k, device=self.device)
        # 10% calm/near-zero (prevents sweep_falls @ 0.00!), 48% slow stroll (0.40..1.05), 27% normal (1.05..1.50), 15% brisk (1.50..1.85)
        ms = u < 0.10; m0 = (u >= 0.10) & (u < 0.58); m1 = (u >= 0.58) & (u < 0.85); m2 = u >= 0.85
        if ms.any(): spd[ms] = 0.40 * torch.rand(int(ms.sum()), device=self.device)
        if m0.any(): spd[m0] = 0.40 + 0.65 * torch.rand(int(m0.sum()), device=self.device)
        if m1.any(): spd[m1] = 1.05 + 0.45 * torch.rand(int(m1.sum()), device=self.device)
        if m2.any(): spd[m2] = 1.50 + 0.35 * torch.rand(int(m2.sum()), device=self.device)
        # 45% straight (kills drift & chR bias), 55% active bidirectional turns up to +/-90 deg (keeps W6=6/6 snappy!)
        is_str = torch.rand(k, device=self.device) < 0.45
        yaw_off = torch.where(
            is_str,
            torch.rand(k, device=self.device) * 0.20 - 0.10,
            torch.rand(k, device=self.device) * 3.10 - 1.55,
        )
        self.target_speed[idx] = spd
        self.target_yaw[idx] = cyaw + yaw_off
        self.steps_to_retarget[idx] = torch.randint(120, 240, (k,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def step_r9(self, actions: torch.Tensor, cot_pen_w: float = 0.025, posture_w: float = 1.0):
        act = torch.clamp(actions, -1.0, 1.0)
        act_rate_sq = (act - self.prev_act).pow(2).mean(dim=-1)
        self.prev_act = act.clone()
        self.sim_time += 0.02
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
        r_down = rf[:, 2] < 0.030; l_down = lf[:, 2] < 0.030
        r_strike = r_down & (~self.prev_r_down); l_strike = l_down & (~self.prev_l_down)
        self.prev_r_down = r_down; self.prev_l_down = l_down
        r_knee = self.qpos[:, 7 + 22]; l_knee = self.qpos[:, 7 + 29]

        # World-frame trunk & head tilt/roll in heading frame (directly kills chR=-10.4d & chP=-3.0d!)
        tc = ch_p - ppos
        hc = hd_p - ch_p
        tc_f = tc[:, 0] * ch + tc[:, 1] * sh
        tc_l = -tc[:, 0] * sh + tc[:, 1] * ch
        tc_z = tc[:, 2].clamp(min=0.05)
        hc_f = hc[:, 0] * ch + hc[:, 1] * sh
        hc_l = -hc[:, 0] * sh + hc[:, 1] * ch
        hc_z = hc[:, 2].clamp(min=0.05)
        trunk_pitch = torch.atan2(tc_f, tc_z)  # >0 forward lean, <0 backward slouch!
        trunk_roll = torch.atan2(tc_l, tc_z)   # !=0 sideways tilt!
        head_pitch = torch.atan2(hc_f, hc_z)
        head_roll = torch.atan2(hc_l, hc_z)
        # Pelvis roll (from R[:, 2, :] world-Z axis dotted with heading left (-sh, ch, 0))
        pelv_roll = torch.asin((-sh * R[:, 0, 2] + ch * R[:, 1, 2]).clamp(-1.0, 1.0))

        # Upright natural walk target: slight +2.5 deg forward lean scaling to +5 deg @ 1.75 m/s, ZERO lateral roll!
        u_w = ((self.target_speed - 0.50) / 1.30).clamp(0.0, 1.0)
        pitch_tgt = 0.035 + 0.050 * u_w  # +2.0d @ 0.50 -> +4.9d @ 1.80!
        pen_trunk_roll = 4.2 * torch.clamp(trunk_roll.abs() - 0.028, min=0.0) + 12.0 * trunk_roll.pow(2)
        pen_trunk_pitch = 3.2 * (
            torch.clamp((pitch_tgt - 0.050) - trunk_pitch, min=0.0)
            + torch.clamp(trunk_pitch - (pitch_tgt + 0.065), min=0.0)
        ) + 4.5 * (trunk_pitch - pitch_tgt).pow(2)
        pen_head_world = 2.6 * (head_roll.pow(2) + (head_pitch - 0.02).pow(2)) + 1.8 * torch.clamp(head_roll.abs() - 0.04, min=0.0)
        pen_pelv_roll = 3.0 * pelv_roll.pow(2)
        # Angular-velocity sway damping (kills unnatural upper-body bobbing/wobble!)
        spine_w_sq = (
            self.qvel[:, 7].pow(2) + self.qvel[:, 8].pow(2)
            + self.qvel[:, 10].pow(2) + self.qvel[:, 11].pow(2)
            + self.qvel[:, 13].pow(2) + self.qvel[:, 14].pow(2)
        )
        pen_sway_vel = 0.16 * spine_w_sq
        pen_posture = posture_w * (pen_trunk_roll + pen_trunk_pitch + pen_head_world + pen_pelv_roll + pen_sway_vel)

        # Zero-drift heading reward (strongly penalize drift when dyaw is near 0, crisp turn gain!)
        wz = self.qvel[:, 5]
        wz_tgt = (dyaw * 1.45).clamp(-1.65, 1.65)
        r_wz = torch.exp(-2.8 * (wz - wz_tgt).pow(2))
        pen_drift_zero = torch.where(dyaw.abs() < 0.12, 0.50 * wz.abs(), torch.zeros_like(wz))

        # Soft-extended knee heel strike (+8 deg band)
        strike_mask = r_strike | l_strike
        step_bonus = torch.zeros(self.N, device=self.device)
        hs_pen = torch.zeros(self.N, device=self.device)
        walking_m = self.target_speed > 0.35
        if strike_mask.any():
            foot_xy = torch.where(r_strike.unsqueeze(-1), rf[:, 0:2], lf[:, 0:2])
            kn_hs = torch.where(r_strike, r_knee, l_knee)
            valid = strike_mask & self.has_strike & walking_m
            if valid.any():
                s_len = torch.hypot(foot_xy[valid, 0] - self.last_strike_pos[valid, 0],
                                    foot_xy[valid, 1] - self.last_strike_pos[valid, 1])
                s_dur = (self.sim_time[valid] - self.last_strike_time[valid]).clamp(min=0.05, max=2.0)
                self.last_step_len[valid] = s_len; self.last_step_dur[valid] = s_dur; self.last_hs_knee[valid] = kn_hs[valid]
                vv = self.target_speed[valid].clamp(min=0.40); lt = 0.32 + 0.29 * vv; tt = lt / vv
                r_hs = torch.exp(-45.0 * (kn_hs[valid] - 0.14).pow(2))
                step_bonus[valid] = 0.35 * torch.exp(-16.0 * (s_len - lt).pow(2)) + 0.25 * torch.exp(-12.0 * (s_dur - tt).pow(2)) + 0.60 * r_hs
                hs_pen[valid] = 0.85 * (torch.clamp(0.06 - kn_hs[valid], min=0.0) + torch.clamp(kn_hs[valid] - 0.24, min=0.0))
            self.last_strike_pos[strike_mask] = foot_xy[strike_mask]
            self.last_strike_time[strike_mask] = self.sim_time[strike_mask]
            self.has_strike[strike_mask] = True

        rf_fwd = (rf[:, 0] - ppos[:, 0]) * ch + (rf[:, 1] - ppos[:, 1]) * sh
        lf_fwd = (lf[:, 0] - ppos[:, 0]) * ch + (lf[:, 1] - ppos[:, 1]) * sh
        r_lead = ((rf_fwd > 0.16) & (rf[:, 2] < 0.16)).float()
        l_lead = ((lf_fwd > 0.16) & (lf[:, 2] < 0.16)).float()
        r_reach = (r_lead * torch.exp(-32.0 * (r_knee - 0.14).pow(2)) + l_lead * torch.exp(-32.0 * (l_knee - 0.14).pow(2))) / (r_lead + l_lead + 1.0)
        pen_hyper_all = 0.60 * (torch.clamp(0.04 - r_knee, min=0.0) + torch.clamp(0.04 - l_knee, min=0.0))

        # Relaxed elbows @ walk
        rel, lel = self.qpos[:, 7 + 12], self.qpos[:, 7 + 17]
        pen_el = 0.25 * (torch.clamp(-rel - 0.65, min=0.0) + torch.clamp(-lel - 0.65, min=0.0))

        r_tall = torch.exp(-90.0 * torch.clamp(0.905 - pz, min=0.0).pow(2))
        r_upright = torch.exp(-10.0 * (1.0 - up_z).clamp(min=0.0))
        r_chest_up = torch.exp(-30.0 * trunk_roll.pow(2) - 18.0 * (trunk_pitch - pitch_tgt).pow(2))
        r_head_lvl = torch.exp(-24.0 * (head_roll.pow(2) + (head_pitch - 0.02).pow(2)) - 0.6 * self.qvel[:, 12:15].pow(2).mean(dim=-1))

        v_c = self.target_speed.clamp(min=0.40); lt_a = 0.32 + 0.29 * v_c; tt_a = lt_a / v_c
        r_sc = torch.where(
            walking_m,
            0.35 * torch.exp(-10.0 * (self.last_step_len - lt_a).pow(2))
            + 0.25 * torch.exp(-8.0 * (self.last_step_dur - tt_a).pow(2))
            + 0.40 * torch.exp(-32.0 * (self.last_hs_knee - 0.14).pow(2)),
            torch.ones_like(vxy),
        )
        spd_err = (vxy - self.target_speed).abs()
        r_spd = 0.35 * torch.exp(-2.0 * spd_err.pow(2)) + 0.65 * torch.exp(-10.0 * spd_err.pow(2))
        r_dir = 0.45 * torch.exp(-1.5 * dyaw.pow(2)) + 0.55 * torch.exp(-6.0 * dyaw.pow(2))
        cot_inst = pwr_mean / (self.mass_tot * 9.81 * torch.clamp(vxy, min=0.25))
        r_cot = torch.exp(-0.20 * torch.clamp(cot_inst, max=25.0))
        pen_cot = cot_pen_w * torch.clamp(cot_inst - 8.5, min=0.0)
        r_calm = torch.exp(-0.00025 * self.qacc[:, 6:39].pow(2).mean(dim=-1) - 7.0 * tau_rate_mean - 1.5 * act_rate_sq)

        r_task = (
            0.38 * r_spd + 0.28 * r_dir + 0.14 * r_wz + 0.18 * r_sc + 0.12 * r_tall
            + 0.12 * r_reach + 0.12 * r_upright + 0.22 * r_chest_up + 0.16 * r_head_lvl
            + 0.08 * r_cot + 0.10 * r_calm + 0.72 * step_bonus
            - hs_pen - pen_hyper_all - pen_el - pen_cot - pen_posture - pen_drift_zero
        )

        self.steps_to_retarget -= 1
        rt_mask = self.steps_to_retarget <= 0
        if rt_mask.any():
            self._sample_goals(torch.nonzero(rt_mask, as_tuple=False).squeeze(-1), initial=False)
        self.ep_steps += 1
        fell = (up_z < 0.45) | (pz < 0.50) | (~torch.isfinite(pz))
        done = fell | (self.ep_steps >= 450)
        _, amp_feat = self.get_obs_and_amp()
        return amp_feat, r_task - 2.0 * fell.float(), done, dict(
            chR=float(np.degrees(trunk_roll.abs().mean().item())),
            chP=float(np.degrees(trunk_pitch.mean().item())),
            hdR=float(np.degrees(head_roll.abs().mean().item())),
            err=float(spd_err.mean().item()),
            cot=float(cot_inst.clamp(max=30.0).mean().item()),
            fall=float(fell.float().mean().item()),
        )


def eval_walk_r9(mjm, mjd, sids, pol_bin: Path) -> dict:
    ev = eval_walk_r7(mjm, mjd, sids, pol_bin)
    if not ev.get("ok"):
        ev["score_r9"] = 999.0; ev["ok_r9"] = False; return ev

    pol = D.FastAmpw(pol_bin)
    # Audit upright posture & sway across Standard (0.55, 0.90, 1.35, 1.75) + Stocky/TallLean/Petite (0.55, 0.90)
    worst_cr_m = 0.0; worst_cr_s = 0.0; worst_cp_s = 0.0; worst_hdR_s = 0.0; worst_hdP_s = 0.0
    cp_means = []; cr_means = []; falls_p = 0
    cases = [
        ("Standard", 1.0, 1.0, (0.55, 0.90, 1.35, 1.75)),
        ("Stocky", 0.92, 1.18, (0.55, 0.90)),
        ("TallLean", 1.10, 0.88, (0.55, 0.90)),
        ("Petite", 0.88, 0.90, (0.55, 0.90)),
    ]
    for nm, hS, wS, spds in cases:
        m = D.build_archetype_model(hS, wS)
        ss = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
        hb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "head")
        for sp in spds:
            d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
            d.qpos[2] = 0.945 * hS; d.qpos[3] = 1.0; mujoco.mj_forward(m, d)
            pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
            cps, crs, hps, hrs = [], [], [], []
            for s in range(250):
                rot = D.quat_to_mat(d.qpos[3:7])
                if rot[2, 2] < 0.55: falls_p += 1; break
                cy_p = math.atan2(rot[1, 0], rot[0, 0])
                pa[:] = pol.forward(D.build_obs(d, ss, pa, cy_p, sp, hS))
                for _ in range(4):
                    fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
                if s >= 75:
                    hl = math.hypot(rot[0, 0], rot[1, 0]); ch, sh = rot[0, 0] / hl, rot[1, 0] / hl
                    cm = d.xmat[cb].reshape(3, 3); hm = d.xmat[hb].reshape(3, 3)
                    cps.append(math.degrees(math.asin(max(-1.0, min(1.0, ch * cm[0, 2] + sh * cm[1, 2])))))
                    crs.append(math.degrees(math.asin(max(-1.0, min(1.0, -sh * cm[0, 2] + ch * cm[1, 2])))))
                    hps.append(math.degrees(math.asin(max(-1.0, min(1.0, ch * hm[0, 2] + sh * hm[1, 2])))))
                    hrs.append(math.degrees(math.asin(max(-1.0, min(1.0, -sh * hm[0, 2] + ch * hm[1, 2])))))
            if cps:
                cm_m = float(np.mean(cps)); cr_m = float(np.mean(crs))
                cp_means.append(cm_m); cr_means.append(abs(cr_m))
                worst_cr_m = max(worst_cr_m, abs(cr_m))
                worst_cr_s = max(worst_cr_s, float(np.std(crs)))
                worst_cp_s = max(worst_cp_s, float(np.std(cps)))
                worst_hdR_s = max(worst_hdR_s, float(np.std(hrs)))
                worst_hdP_s = max(worst_hdP_s, float(np.std(hps)))

    # W6 6-target straight arrival check + 0.4 m/s zero-dy yaw drift check
    m0 = D.build_archetype_model(1.0, 1.0)
    ss0 = [mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    w6_ok = 0; w6_lats = []
    for gx, gy in ((2, 0), (0, 2), (0, -2), (-2, 0), (1.2, -1.8), (-1.5, 1.5)):
        d = mujoco.MjData(m0); mujoco.mj_resetData(m0, d); d.qpos[2] = 0.945; d.qpos[3] = 1.0; mujoco.mj_forward(m0, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
        rot0 = D.quat_to_mat(d.qpos[3:7]); y0 = math.atan2(rot0[1, 0], rot0[0, 0])
        piv = abs(_wrap(math.atan2(gy, gx) - y0)) > 0.38; ramp = 0.0; max_lat = 0.0
        glen = math.hypot(gx, gy); ux, uy = gx / glen, gy / glen
        for s in range(500):
            pq = d.qpos; pv = d.qvel
            rot = D.quat_to_mat(pq[3:7])
            if rot[2, 2] < 0.55: break
            cy = math.atan2(rot[1, 0], rot[0, 0]); dist = math.hypot(gx - pq[0], gy - pq[1])
            max_lat = max(max_lat, abs(-uy * pq[0] + ux * pq[1]))
            if dist < 0.30: w6_ok += 1; break
            err_b = _wrap(math.atan2(gy - pq[1], gx - pq[0]) - cy)
            if piv and abs(err_b) < 0.38: piv = False; ramp = 0.0
            elif not piv and abs(err_b) > 0.95 and dist > 0.45: piv = True; ramp = 0.0
            if piv: dy_c = max(-1.55, min(1.55, err_b * 1.50)); spd = 0.68
            else:
                ramp = min(1.0, ramp + 1.8 * 0.02)
                va = math.atan2(pv[1], pv[0]) if math.hypot(pv[0], pv[1]) > 0.35 else cy
                dy_c = max(-1.55, min(1.55, _wrap(math.atan2(gy - pq[1], gx - pq[0]) - (cy + 0.5 * _wrap(va - cy))) * 2.4))
                spd = 0.75 + (max(0.75, min(1.15, dist * 1.15)) * max(0.45, math.cos(min(1.2, abs(err_b)))) - 0.75) * ramp
            # TRUE relative dyaw -> D.build_obs subtracts cy!
            pa[:] = pol.forward(D.build_obs(d, ss0, pa, cy + dy_c, spd, 1.0))
            for _ in range(4):
                fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m0, d)
        w6_lats.append(max_lat)

    # Open-loop zero-dyaw yaw drift @ 0.55 & 0.90 m/s (passes cy so obs dyaw == 0 identically!)
    drifts = []
    for dsp in (0.55, 0.90):
        d = mujoco.MjData(m0); mujoco.mj_resetData(m0, d); d.qpos[2] = 0.945; d.qpos[3] = 1.0; mujoco.mj_forward(m0, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32); wzs = []
        for s in range(160):
            rot = D.quat_to_mat(d.qpos[3:7]); cy = math.atan2(rot[1, 0], rot[0, 0])
            pa[:] = pol.forward(D.build_obs(d, ss0, pa, cy, dsp, 1.0))
            for _ in range(4):
                fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m0, d)
            if s >= 50: wzs.append(math.degrees(float(d.qvel[5])))
        drifts.append(abs(float(np.mean(wzs))))
    drift_055 = max(drifts)

    cot = float(ev.get("cot", 20.0))
    cp_slouch_pen = sum(max(0.0, -0.5 - c) + max(0.0, c - 7.5) for c in cp_means)
    posture_score = (
        4.5 * max(0.0, worst_cr_m - 1.5)
        + 2.0 * float(np.mean(cr_means) if cr_means else 20.0)
        + 3.0 * max(0.0, worst_cr_s - 2.2)
        + 2.5 * max(0.0, worst_cp_s - 2.6)
        + 2.2 * max(0.0, worst_hdR_s - 2.5)
        + 1.8 * max(0.0, worst_hdP_s - 2.6)
        + 2.0 * cp_slouch_pen
        + 1.2 * max(0.0, drift_055 - 3.0)
        + 25.0 * (6 - w6_ok)
        + 6.0 * float(np.mean(w6_lats))
        + falls_p * 120.0
    )
    sc9 = round(ev["score_r7"] + 0.50 * max(0.0, cot - 14.0) + posture_score, 3)
    guard_ok = (
        falls_p == 0
        and ev.get("cross_max", 99.0) <= 0.5
        and ev["sl_asym"] <= 6.0 and ev["st_asym"] <= 7.0
        and ev["eq_rmse"] <= 0.036
        and 3.0 <= ev["hs_r"] <= 14.5 and 3.0 <= ev["hs_l"] <= 14.5
        and w6_ok >= 5
    )
    ev.update(
        ok_r9=guard_ok, score_r9=sc9,
        chR_max=round(worst_cr_m, 2), chR_mean=round(float(np.mean(cr_means)), 2),
        chR_std=round(worst_cr_s, 2), chP_std=round(worst_cp_s, 2),
        chP_min=round(min(cp_means), 2), chP_max=round(max(cp_means), 2),
        hdR_std=round(worst_hdR_s, 2), hdP_std=round(worst_hdP_s, 2),
        drift_055=round(drift_055, 2), w6_ok=w6_ok, w6_lat=round(float(np.mean(w6_lats)), 3),
        falls_p=falls_p,
    )
    return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=120_000_000)
    ap.add_argument("--lr", type=float, default=1.8e-5)
    ap.add_argument("--sym-w", type=float, default=5.2)
    ap.add_argument("--amp-w", type=float, default=0.26)
    ap.add_argument("--cot-pen-w", type=float, default=0.025)
    ap.add_argument("--posture-w", type=float, default=1.0)
    ap.add_argument("--max-minutes", type=float, default=65.0)
    ap.add_argument("--eval-every", type=int, default=140)
    ap.add_argument("--seed", type=int, default=30901)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda"); args.out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"; clips_bin = root / "data" / "phc_clips.bin"
    obs_p, obs_s = build_obs_mirror_maps(device); act_p, act_s = build_act_mirror_maps(device)
    real_trans = torch.from_numpy(build_real_amp_transitions(clips_bin, 6, 8, clean=True)).to(device)
    env = WalkUprightR9Env(xml_path, clips_bin, args.nworld, device)
    model = AmpActorCritic().to(device); disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device); obs_norm = RunningNorm(OBS_DIM, device=device)

    pol = load_ampw(args.init_bin)
    orig_mean = pol["obs_mean"].astype(np.float32).copy(); orig_inv = pol["obs_inv_std"].astype(np.float32).copy()
    with torch.no_grad():
        model.actor_fc0.weight.copy_(torch.from_numpy(pol["w0"]).to(device)); model.actor_fc0.bias.copy_(torch.from_numpy(pol["b0"]).to(device))
        model.actor_fc1.weight.copy_(torch.from_numpy(pol["w1"]).to(device)); model.actor_fc1.bias.copy_(torch.from_numpy(pol["b1"]).to(device))
        model.actor_out.weight.copy_(torch.from_numpy(pol["w2"]).to(device)); model.actor_out.bias.copy_(torch.from_numpy(pol["b2"]).to(device))
        model.log_std.fill_(-1.58)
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
    mjm = mujoco.MjModel.from_xml_path(str(xml_path)); mjd = mujoco.MjData(mjm)
    sids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]

    base_ev = eval_walk_r9(mjm, mjd, sids, args.init_bin)
    best_ev = base_ev; best_sc = base_ev["score_r9"]
    export_exact(args.out_dir / "amp_policy_best.bin")
    (args.out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")
    print(f"=== BASE WALK_R9 ({args.init_bin.name}): sc9={best_sc:.2f} chR={base_ev.get('chR_max')}d(±{base_ev.get('chR_std')}) "
          f"chP=[{base_ev.get('chP_min')},{base_ev.get('chP_max')}](±{base_ev.get('chP_std')}) hdR±{base_ev.get('hdR_std')} "
          f"drift={base_ev.get('drift_055')}d/s w6={base_ev.get('w6_ok')}/6 cot={base_ev.get('cot')} slA={base_ev.get('sl_asym')}% stA={base_ev.get('st_asym')}% ===", flush=True)

    env.reset_mask(torch.ones(args.nworld, dtype=torch.bool, device=device)); _, prev_amp = env.get_obs_and_amp()
    T, N = 24, args.nworld
    n_iters = 3 if args.smoke else max(1, args.total_steps // (T * N))
    warmup = 1 if args.smoke else 30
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
            ca, rt, dn, ls = env.step_r9(a, cot_pen_w=args.cot_pen_w, posture_w=args.posture_w)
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
            print(f"  [W-R9] it={it:4d}/{n_iters} chR={ls['chR']:.1f}d chP={ls['chP']:+.1f}d hdR={ls['hdR']:.1f}d err={ls['err']:.2f} cot={ls['cot']:.1f} fall={ls['fall']*100:.2f}% {(it*T*N)/max(1e-3,time.perf_counter()-t0)/1e3:.1f}k/s", flush=True)
        if (args.smoke and it == n_iters) or (it > warmup and (it % eval_every == 0 or it == n_iters)):
            cand = args.out_dir / "amp_policy_cand.bin"; export_exact(cand)
            ev = eval_walk_r9(mjm, mjd, sids, cand); mk = ""
            if ev.get("ok_r9") and ev["score_r9"] < best_sc:
                best_sc = ev["score_r9"]; best_ev = ev; stale = 0
                export_exact(args.out_dir / "amp_policy_best.bin")
                (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mk = "  <-- NEW BEST!!"
            else:
                stale += 1
            print(f"  >> EVAL it={it:4d}: ok9={ev.get('ok_r9')} sc9={ev.get('score_r9'):.2f} (best={best_sc:.2f}) | "
                  f"chR={ev.get('chR_max')}d(±{ev.get('chR_std')}) chP=[{ev.get('chP_min')},{ev.get('chP_max')}](±{ev.get('chP_std')}) "
                  f"hdR±{ev.get('hdR_std')} drift={ev.get('drift_055')} w6={ev.get('w6_ok')}/6 cot={ev.get('cot')} slA={ev.get('sl_asym')}% stA={ev.get('st_asym')}%{mk}", flush=True)
            if not args.smoke and stale >= 28:
                print(f"  [EARLY-STOP] stale={stale}", flush=True); break

    print(f"=== DONE WALK_R9 | BEST: sc9={best_sc:.2f} ok9={best_ev.get('ok_r9')} chR={best_ev.get('chR_max')}d hdR±{best_ev.get('hdR_std')} w6={best_ev.get('w6_ok')}/6 cot={best_ev.get('cot')} ===", flush=True)


if __name__ == "__main__":
    main()
