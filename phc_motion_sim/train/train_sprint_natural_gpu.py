"""Full-Out Athletic Sprint Trainer (149D AMPW, MuJoCo Warp 4.1 + RTX 3060 Ti).

Creates a dedicated sprint_policy.bin (distinct from JOG run_policy.bin = run_r1a ~2.3-2.8 m/s):
  - Targets full-out human sprinting: 3.2 - 5.2 m/s (with 2.2-3.2 m/s acceleration ramp entry)
  - Real CMU sprint clips 9..13 (3.5 - 6.6 m/s) with retargeted shZ neutralized (zero arm-crossing!)
  - Classic sprinter biomechanics:
      * Long athletic stride (1.35 - 1.85 m) & visible double-float airborne flight phase
      * High knee drive & crisp heel-strike knee band (+14..+22 deg)
      * Vigorous opposite-phase bent-arm pump (elbows ~ -65..-90 deg, shoulder ROM >= 45 deg, shZ ~ 0)
      * Athletic forward trunk lean (+10..+18 deg) with level head gaze
  - Mixed straightaway + wide track curves (r ~ 3.6 - 5.0 m, physically feasible within mu = 1.0!)
  - Promotion gate tests ALL 6 body archetypes (Standard..TallBroad) on wide curves + 5 straight speeds!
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
from train_walk_sym_r3_gpu import WalkSymR3Env


def build_clean_sprint_transitions(clips_bin: Path) -> np.ndarray:
    """Real CMU sprint clips 9..13 (3.5-6.6 m/s) with retargeted internal shZ neutralized."""
    arr = build_real_amp_transitions(clips_bin, 9, 13, clean=True, max_yaw_rate=1.8).copy()
    for base in (0, AMP_DIM):
        # Neutralize internal shoulder Z twist so sprint pump stays sagittal (zero midline cross!)
        arr[:, base + 13 + 11] *= 0.15
        arr[:, base + 13 + 16] *= 0.15
        arr[:, base + 46 + 11] *= 0.20
        arr[:, base + 46 + 16] *= 0.20
        # Preserve athletic ~65-95 deg sprinter elbow pump while preventing extreme collapse
        arr[:, base + 13 + 12] = np.clip(arr[:, base + 13 + 12], -1.68, -0.55)
        arr[:, base + 13 + 17] = np.clip(arr[:, base + 13 + 17], -1.68, -0.55)
        # Keep slight outward shoulder abduction
        arr[:, base + 13 + 10] = np.minimum(arr[:, base + 13 + 10], -0.06)
        arr[:, base + 13 + 15] = np.maximum(arr[:, base + 13 + 15],  0.06)
    return arr


class SprintNaturalEnv(WalkSymR3Env):
    def __init__(self, xml_path: Path, clips_bin: Path, nworld: int, device: torch.device,
                 spd_lo: float = 2.20, spd_hi: float = 5.20,
                 turn_prob: float = 0.45, max_lat_g: float = 5.8) -> None:
        self.spd_lo = float(spd_lo)
        self.spd_hi = float(spd_hi)
        self.turn_prob = float(turn_prob)
        self.max_lat_g = float(max_lat_g)
        self.turn_rate = torch.zeros(nworld, dtype=torch.float32, device=device)
        super().__init__(xml_path, clips_bin, nworld, device)
        # Include clip 8..13 for RSI so agents smoothly accelerate from brisk run -> full sprint
        self.ref_qpos, self.ref_qvel = self._load_rsi_pool(clips_bin, 8, 13, device)

    @torch.no_grad()
    def _sample_goals(self, idx: torch.Tensor, initial: bool = False) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        cyaw = torch.atan2(sh, ch)
        u = torch.rand(k, device=self.device)
        spd = torch.empty(k, device=self.device)
        # 20% accel entry (2.2-3.2), 45% fast sprint cruise (3.2-4.4), 35% max-effort dash (4.4-5.2)
        m0 = u < 0.20
        m1 = (u >= 0.20) & (u < 0.65)
        m2 = u >= 0.65
        if m0.any(): spd[m0] = self.spd_lo + (3.20 - self.spd_lo) * torch.rand(int(m0.sum()), device=self.device)
        if m1.any(): spd[m1] = 3.20 + 1.20 * torch.rand(int(m1.sum()), device=self.device)
        if m2.any(): spd[m2] = 4.40 + (self.spd_hi - 4.40) * torch.rand(int(m2.sum()), device=self.device)

        is_turn = torch.rand(k, device=self.device) < self.turn_prob
        sgn = torch.where(torch.rand(k, device=self.device) < 0.5, -1.0, 1.0)
        max_w = (self.max_lat_g / spd.clamp(min=2.5)).clamp(max=1.45) * 0.02  # rad per 50Hz step
        frac = 0.35 + 0.65 * torch.rand(k, device=self.device)
        rate = torch.where(is_turn, sgn * max_w * frac, torch.zeros(k, device=self.device))
        self.turn_rate[idx] = rate
        yaw_off = torch.where(is_turn, sgn * (0.30 + 0.45 * torch.rand(k, device=self.device)),
                              torch.rand(k, device=self.device) * 0.24 - 0.12)
        self.target_speed[idx] = spd
        self.target_yaw[idx] = cyaw + yaw_off
        self.steps_to_retarget[idx] = torch.randint(100, 200, (k,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def step_sprint(self, actions: torch.Tensor):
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
        tau_rate_mean = tau_rate_acc * (1.0 / PHYSICS_SUBSTEPS)

        ppos = self.qpos[:, 0:3]; pquat = self.qpos[:, 3:7]; R = quat_to_mat_batch(pquat)
        up_z = R[:, 2, 2]; pz = ppos[:, 2]
        ch, sh = extract_heading_batch(pquat); cur_yaw = torch.atan2(sh, ch)
        dyaw = torch.atan2(torch.sin(self.target_yaw - cur_yaw), torch.cos(self.target_yaw - cur_yaw))
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1])

        sp = self.site_xpos[:, self.site_ids, :]; rf, lf = sp[:, 7, :], sp[:, 9, :]
        r_down = rf[:, 2] < 0.036; l_down = lf[:, 2] < 0.036
        airborne = (rf[:, 2] > 0.045) & (lf[:, 2] > 0.045)
        r_strike = r_down & (~self.prev_r_down); l_strike = l_down & (~self.prev_l_down)
        self.prev_r_down = r_down; self.prev_l_down = l_down

        jq = self.qpos[:, 7:40]
        r_knee, l_knee = jq[:, 22], jq[:, 29]
        r_hip_y, l_hip_y = jq[:, 19], jq[:, 26]
        rsy, rsx, rsz, rel = jq[:, 9], jq[:, 10], jq[:, 11], jq[:, 12]
        lsy, lsx, lsz, lel = jq[:, 14], jq[:, 15], jq[:, 16], jq[:, 17]
        ab_y, ch_y = jq[:, 1], jq[:, 4]

        # Full-out sprint stride & cadence law
        v_c = self.target_speed.clamp(min=2.0)
        u_spr = ((self.target_speed - 2.40) / 2.40).clamp(0.0, 1.0)
        lt_all = 0.46 + 0.25 * v_c + 0.12 * u_spr     # 1.11m@2.6, 1.44m@3.6, 1.72m@4.6, 1.89m@5.2
        tt_all = lt_all / v_c                          # 0.42s@2.6 -> 0.36s@5.2 (~2.8 steps/s powerful stride!)
        hs_tgt_all = 0.22 + 0.10 * u_spr               # +12.6d .. +18.3d athletic touchdown!

        strike_mask = r_strike | l_strike
        step_bonus = torch.zeros(self.N, device=self.device)
        hs_pen = torch.zeros(self.N, device=self.device)
        if strike_mask.any():
            foot_xy = torch.where(r_strike.unsqueeze(-1), rf[:, 0:2], lf[:, 0:2])
            kn_hs = torch.where(r_strike, r_knee, l_knee)
            valid = strike_mask & self.has_strike
            if valid.any():
                s_len = torch.hypot(foot_xy[valid, 0] - self.last_strike_pos[valid, 0],
                                    foot_xy[valid, 1] - self.last_strike_pos[valid, 1])
                s_dur = (self.sim_time[valid] - self.last_strike_time[valid]).clamp(min=0.05, max=2.0)
                self.last_step_len[valid] = s_len
                self.last_step_dur[valid] = s_dur
                self.last_hs_knee[valid] = kn_hs[valid]
                lt = lt_all[valid]; tt = tt_all[valid]; ht = hs_tgt_all[valid]
                r_sl = torch.exp(-8.0 * (s_len - lt).pow(2))
                r_sd = torch.exp(-10.0 * (s_dur - tt).pow(2))
                r_hs = torch.exp(-22.0 * (kn_hs[valid] - ht).pow(2))
                step_bonus[valid] = 0.55 * r_sl + 0.25 * r_sd + 0.35 * r_hs
                hs_pen[valid] = 0.60 * (
                    torch.clamp((ht - 0.16) - kn_hs[valid], min=0.0)
                    + torch.clamp(kn_hs[valid] - (ht + 0.20), min=0.0)
                )
            self.last_strike_pos[strike_mask] = foot_xy[strike_mask]
            self.last_strike_time[strike_mask] = self.sim_time[strike_mask]
            self.has_strike[strike_mask] = True

        r_sc = (0.50 * torch.exp(-5.0 * (self.last_step_len - lt_all).pow(2))
                + 0.20 * torch.exp(-8.0 * (self.last_step_dur - tt_all).pow(2))
                + 0.30 * torch.exp(-16.0 * (self.last_hs_knee - hs_tgt_all).pow(2)))

        # Energetic high knee drive & crisp double-float flight phase!
        r_knee_drive = torch.exp(-3.5 * torch.clamp((1.05 + 0.42 * u_spr) - torch.maximum(r_knee, l_knee), min=0.0).pow(2))
        r_flight = (0.04 + 0.10 * u_spr) * airborne.float()

        # Classic ~80-90 deg bent-arm sprinter pump + BIG opposite-phase sagittal drive (zero cross!)
        el_tgt = -1.08 - 0.46 * u_spr  # -62d @ 2.4 -> -88d @ 4.8!
        r_elbow = torch.exp(-7.0 * ((rel - el_tgt).pow(2) + (lel - el_tgt).pow(2)))
        pen_elbow = 0.40 * (
            torch.clamp((el_tgt - 0.34) - rel, min=0.0) + torch.clamp(rel - (el_tgt + 0.34), min=0.0)
            + torch.clamp((el_tgt - 0.34) - lel, min=0.0) + torch.clamp(lel - (el_tgt + 0.34), min=0.0)
        )
        r_shz = torch.exp(-16.0 * (rsz.pow(2) + lsz.pow(2)))
        pen_shz = 0.60 * (torch.clamp(rsz.abs() - 0.20, min=0.0) + torch.clamp(lsz.abs() - 0.20, min=0.0))
        r_shx = torch.exp(-10.0 * ((rsx + 0.16).pow(2) + (lsx - 0.16).pow(2)))
        pen_shx = 0.55 * (
            torch.clamp(rsx + 0.04, min=0.0) + torch.clamp(-0.42 - rsx, min=0.0)
            + torch.clamp(0.04 - lsx, min=0.0) + torch.clamp(lsx - 0.42, min=0.0)
        )
        r_tgt_sy = (0.85 * l_hip_y + 0.04).clamp(-1.08, 0.88)
        l_tgt_sy = (0.85 * r_hip_y + 0.04).clamp(-1.08, 0.88)
        r_arm_swing = torch.exp(-4.5 * ((rsy - r_tgt_sy).pow(2) + (lsy - l_tgt_sy).pow(2)))

        # Zero midline hand crossing
        cc = sp[:, 1, :]; rh = sp[:, 3, :]; lh = sp[:, 5, :]
        hand_dist = torch.norm(rh - lh, dim=-1)
        rh_y = -(rh[:, 0] - cc[:, 0]) * sh + (rh[:, 1] - cc[:, 1]) * ch
        lh_y = -(lh[:, 0] - cc[:, 0]) * sh + (lh[:, 1] - cc[:, 1]) * ch
        pen_cross = 0.95 * (
            torch.clamp(0.32 - hand_dist, min=0.0)
            + torch.clamp(rh_y + 0.06, min=0.0)
            + torch.clamp(0.06 - lh_y, min=0.0)
        )

        # Athletic sprint forward lean (+8..+17 deg), tall pelvis, level head gaze
        lean_tgt = 0.14 + 0.16 * u_spr
        r_spine = torch.exp(-10.0 * ((ab_y + ch_y - lean_tgt).pow(2) + (jq[:, 2] + jq[:, 5]).pow(2)))
        r_tall = torch.exp(-45.0 * torch.clamp(0.84 - pz, min=0.0).pow(2))
        r_upright = torch.exp(-5.0 * (1.0 - up_z).clamp(min=0.0))

        spd_err = (vxy - self.target_speed).abs()
        r_spd = 0.30 * torch.exp(-0.8 * spd_err.pow(2)) + 0.70 * torch.exp(-4.5 * spd_err.pow(2))
        r_dir = 0.45 * torch.exp(-1.2 * dyaw.pow(2)) + 0.55 * torch.exp(-5.0 * dyaw.pow(2))
        r_calm = torch.exp(-0.00010 * self.qacc[:, 6:39].pow(2).mean(dim=-1) - 3.5 * tau_rate_mean - 0.8 * act_rate_sq)
        r_head = torch.exp(-6.0 * ((jq[:, 7] + lean_tgt * 0.75).pow(2) + jq[:, 8].pow(2)) - 0.4 * self.qvel[:, 12:15].pow(2).mean(dim=-1))

        r_task = (
            0.46 * r_spd + 0.14 * r_dir + 0.24 * r_sc + 0.08 * r_tall + 0.07 * r_upright + 0.08 * r_spine
            + 0.09 * r_knee_drive + r_flight
            + 0.10 * r_elbow + 0.09 * r_shz + 0.07 * r_shx + 0.14 * r_arm_swing
            + 0.07 * r_calm + 0.05 * r_head
            + 0.80 * step_bonus
            - hs_pen - pen_elbow - pen_shz - pen_shx - pen_cross
        )

        self.steps_to_retarget -= 1
        rt_mask = self.steps_to_retarget <= 0
        if rt_mask.any():
            self._sample_goals(torch.nonzero(rt_mask, as_tuple=False).squeeze(-1), initial=False)
        self.ep_steps += 1
        fell = (up_z < 0.42) | (pz < 0.46) | (~torch.isfinite(pz))
        done = fell | (self.ep_steps >= 420)
        _, amp_feat = self.get_obs_and_amp()
        return amp_feat, r_task - 2.0 * fell.float(), done, dict(
            v=float(vxy.mean().item()),
            sl=float(self.last_step_len.mean().item()),
            air=float(airborne.float().mean().item()),
            err=float(spd_err.mean().item()),
            el=float(np.degrees(0.5 * (rel + lel).mean().item())),
            sz=float(np.degrees(0.5 * (rsz.abs() + lsz.abs()).mean().item())),
            fall=float(fell.float().mean().item()),
        )


def rollout_track_oval(m, sids, cb, mf, hS, wS, pol, cmd_spd: float, lap_r: float = 3.80,
                       circle: bool = True, secs: float = 7.0) -> dict:
    d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
    d.qpos[0] = lap_r if circle else 0.0
    d.qpos[2] = 0.922 * hS
    d.qpos[3:7] = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)] if circle else [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(m, d)
    pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
    vs = []; air = []; hl = []; cps = []
    rf_sid, lf_sid = sids[7], sids[9]
    strikes = []; prev_rd = False; prev_ld = False
    fell = False
    for s in range(int(secs / 0.02)):
        mt = D.get_metrics(m, d, sids, cb, hS, wS)
        if mt["upZ"] < 0.48 or mt["pzN"] < 0.48:
            fell = True; break
        if circle:
            ang = math.atan2(d.qpos[1], d.qpos[0])
            gx = math.cos(ang + 0.52) * lap_r
            gy = math.sin(ang + 0.52) * lap_r
            dyaw = math.atan2(gy - d.qpos[1], gx - d.qpos[0])
        else:
            dyaw = 0.0
        ramp = min(1.0, s * 0.02 * 0.95)
        cur_cmd = 1.60 + (cmd_spd - 1.60) * ramp
        pa[:] = pol.forward(D.build_obs(d, sids, pa, dyaw, cur_cmd, hS))
        for _ in range(4):
            fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
        if s >= 90:
            vs.append(math.hypot(d.qvel[0], d.qvel[1]))
            rfz = float(d.site_xpos[rf_sid, 2]); lfz = float(d.site_xpos[lf_sid, 2])
            air.append(1.0 if (rfz > 0.04 * hS and lfz > 0.04 * hS) else 0.0)
            rd = rfz < 0.038 * hS; ld = lfz < 0.038 * hS
            if rd and not prev_rd: strikes.append(("R", d.site_xpos[rf_sid, :2].copy(), s * 0.02))
            if ld and not prev_ld: strikes.append(("L", d.site_xpos[lf_sid, :2].copy(), s * 0.02))
            prev_rd, prev_ld = rd, ld
            q = d.qpos[7:40]; fr = np.abs(d.actuator_force) / np.maximum(mf, 1.0)
            hl.append(dict(q=q.copy(), act=pa.copy(), fr=fr.copy(), mt=mt))
            rot = D.quat_to_mat(d.qpos[3:7]); hlen = math.hypot(rot[0, 0], rot[1, 0])
            ch, sh = (rot[0, 0] / hlen, rot[1, 0] / hlen) if hlen > 1e-6 else (1.0, 0.0)
            cm = d.xmat[cb].reshape(3, 3)
            cps.append(math.degrees(math.asin(max(-1.0, min(1.0, ch * cm[0, 2] + sh * cm[1, 2])))))
    slR, slL = [], []
    for i in range(1, len(strikes)):
        if strikes[i][0] != strikes[i - 1][0]:
            dist = float(np.linalg.norm(strikes[i][1] - strikes[i - 1][1]))
            (slR if strikes[i][0] == "R" else slL).append(dist)
    sl_r = float(np.mean(slR)) if slR else 0.0
    sl_l = float(np.mean(slL)) if slL else 0.0
    sl_m = 0.5 * (sl_r + sl_l)
    slA = 100.0 * abs(sl_r - sl_l) / max(sl_m, 1e-3) if (slR and slL) else 99.0
    al = D.arm_stats(hl) if hl else dict(cross=100.0, sh_add=100.0, bent85=100.0, sh_rom="0/0")
    rr, lr = [float(x) for x in al["sh_rom"].split("/")]
    return dict(
        fell=fell, v=round(float(np.mean(vs)) if vs else 0.0, 2),
        sl=round(sl_m, 2), slN=round(sl_m / hS, 2), slA=round(slA, 1),
        air=round(100.0 * float(np.mean(air)) if air else 0.0, 1),
        cp=round(float(np.mean(cps)) if cps else 0.0, 1),
        cross=al["cross"], add=al["sh_add"], rom=[rr, lr],
    )


def eval_sprint(pol_bin: Path) -> dict:
    pol = D.FastAmpw(pol_bin)
    m0 = D.build_archetype_model(1.0, 1.0)
    sids0 = [mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    cb0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "chest")
    mf0 = np.abs(m0.actuator_forcerange[:, 1]).astype(np.float32)

    falls = 0; slAs_str = []; crosses = []; adds = []; roms = []; airs = []; sp_errs = []
    str_sum = {}
    for sp in (2.60, 3.20, 3.80, 4.30, 4.80):
        r = rollout_track_oval(m0, sids0, cb0, mf0, 1.0, 1.0, pol, sp, circle=False, secs=6.5)
        falls += int(r["fell"])
        str_sum[f"{sp:.2f}"] = r
        if not r["fell"]:
            slAs_str.append(r["slA"]); crosses.append(r["cross"]); adds.append(r["add"])
            roms.extend(r["rom"]); airs.append(r["air"]); sp_errs.append(abs(r["v"] - sp))

    arch_sum = {}
    for i, (nm, hS, wS) in enumerate(D.ARCHETYPES):
        m = D.build_archetype_model(hS, wS)
        ss = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
        mf = np.abs(m.actuator_forcerange[:, 1]).astype(np.float32)
        cmd = (3.80 + 0.25 * (i % 3)) * hS  # 3.80, 4.05, 4.30 * hS on r=4.2..5.0m oval track!
        rad = 4.20 + 0.40 * (i % 3)
        r = rollout_track_oval(m, ss, cb, mf, hS, wS, pol, cmd, lap_r=rad, circle=True, secs=8.0)
        falls += int(r["fell"]); arch_sum[nm] = r
        if not r["fell"]:
            crosses.append(r["cross"]); adds.append(r["add"])
            roms.extend(r["rom"]); airs.append(r["air"])

    v_hi = str_sum.get("4.80", {}).get("v", 0.0)
    v_mid = str_sum.get("3.80", {}).get("v", 0.0)
    slA_max = float(max(slAs_str)) if slAs_str else 99.0
    cross_max = float(max(crosses)) if crosses else 100.0
    add_max = float(max(adds)) if adds else 100.0
    min_rom = float(min(roms)) if roms else 0.0
    mean_rom = float(np.mean(roms)) if roms else 0.0
    mean_air = float(np.mean(airs)) if airs else 0.0
    spE = float(np.mean(sp_errs)) if sp_errs else 9.9
    score = (
        falls * 150.0
        + 18.0 * spE
        + 15.0 * max(0.0, 4.40 - v_hi)
        + 10.0 * max(0.0, 3.60 - v_mid)
        + 1.5 * max(0.0, cross_max - 2.0) + 0.8 * float(np.mean(crosses) if crosses else 100.0)
        + 0.7 * max(0.0, add_max - 5.0)
        + 1.0 * max(0.0, slA_max - 6.0) + 0.8 * float(np.mean(slAs_str) if slAs_str else 99.0)
        + 0.7 * max(0.0, 42.0 - min_rom)
        + 0.4 * max(0.0, 15.0 - mean_air)
    )
    ok = (falls == 0 and v_hi >= 3.90 and cross_max <= 5.0)
    return dict(
        ok=ok, falls=falls, score=round(score, 2),
        v_mid=v_mid, v_hi=v_hi, spE=round(spE, 3),
        slA_max=round(slA_max, 1), cross_max=round(cross_max, 1), add_max=round(add_max, 1),
        min_rom=round(min_rom, 1), mean_rom=round(mean_rom, 1), mean_air=round(mean_air, 1),
        straight=str_sum, archetypes=arch_sum,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=110_000_000)
    ap.add_argument("--lr", type=float, default=3.2e-5)
    ap.add_argument("--sym-w", type=float, default=3.4)
    ap.add_argument("--amp-w", type=float, default=0.22)
    ap.add_argument("--log-std-init", type=float, default=-1.45)
    ap.add_argument("--max-minutes", type=float, default=42.0)
    ap.add_argument("--eval-every", type=int, default=140)
    ap.add_argument("--seed", type=int, default=20101)
    ap.add_argument("--turn-prob", type=float, default=0.45)
    ap.add_argument("--max-lat-g", type=float, default=5.8)
    ap.add_argument("--xml", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda"); args.out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    xml_path = args.xml if args.xml is not None else (root / "models" / "phc_humanoid.xml")
    clips_bin = root / "data" / "phc_clips.bin"
    obs_p, obs_s = build_obs_mirror_maps(device); act_p, act_s = build_act_mirror_maps(device)
    real_trans = torch.from_numpy(build_clean_sprint_transitions(clips_bin)).to(device)
    env = SprintNaturalEnv(xml_path, clips_bin, args.nworld, device, turn_prob=args.turn_prob, max_lat_g=args.max_lat_g)
    model = AmpActorCritic().to(device); disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device); obs_norm = RunningNorm(OBS_DIM, device=device)

    pol = load_ampw(args.init_bin)
    orig_mean = pol["obs_mean"].astype(np.float32).copy()
    orig_inv = pol["obs_inv_std"].astype(np.float32).copy()
    with torch.no_grad():
        model.actor_fc0.weight.copy_(torch.from_numpy(pol["w0"]).to(device)); model.actor_fc0.bias.copy_(torch.from_numpy(pol["b0"]).to(device))
        model.actor_fc1.weight.copy_(torch.from_numpy(pol["w1"]).to(device)); model.actor_fc1.bias.copy_(torch.from_numpy(pol["b1"]).to(device))
        model.actor_out.weight.copy_(torch.from_numpy(pol["w2"]).to(device)); model.actor_out.bias.copy_(torch.from_numpy(pol["b2"]).to(device))
        model.log_std.fill_(args.log_std_init)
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

    base_ev = eval_sprint(args.init_bin)
    best_ev = base_ev; best_sc = base_ev["score"]
    export_exact(args.out_dir / "sprint_policy_best.bin")
    (args.out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")
    print(f"=== BASE SPRINT ({args.init_bin.name}): sc={best_sc:.2f} ok={base_ev['ok']} falls={base_ev['falls']} "
          f"v_mid={base_ev['v_mid']} v_hi={base_ev['v_hi']} spE={base_ev['spE']} air={base_ev['mean_air']}% "
          f"rom={base_ev['min_rom']}/{base_ev['mean_rom']}d slA={base_ev['slA_max']}% cross={base_ev['cross_max']}% ===", flush=True)

    env.reset_mask(torch.ones(args.nworld, dtype=torch.bool, device=device))
    _, prev_amp = env.get_obs_and_amp()
    T, N = 24, args.nworld
    n_iters = 3 if args.smoke else max(1, args.total_steps // (T * N))
    warmup = 1 if args.smoke else 35
    eval_every = 2 if args.smoke else args.eval_every
    t0 = time.perf_counter(); deadline = t0 + args.max_minutes * 60.0; stale = 0

    for it in range(1, n_iters + 1):
        if time.perf_counter() >= deadline:
            print(f"  [TIME-CAP] {args.max_minutes:.1f}m at it={it}/{n_iters}", flush=True); break
        ob_b = torch.zeros((T, N, OBS_DIM), device=device); ac_b = torch.zeros((T, N, ACT_DIM), device=device)
        lp_b = torch.zeros((T, N), device=device); vl_b = torch.zeros((T, N), device=device)
        rw_b = torch.zeros((T, N), device=device); dn_b = torch.zeros((T, N), device=device)
        pts = []; ls = {}
        for t in range(T):
            oraw, _ = env.get_obs_and_amp(); on = obs_norm.normalize(oraw)
            with torch.no_grad():
                mu = model.actor_mean(on); std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                d = torch.distributions.Normal(mu, std); a = d.sample(); lp = d.log_prob(a).sum(dim=-1); v = model.critic(on).squeeze(-1)
            ca, rt, dn, ls = env.step_sprint(a)
            tr = torch.cat([prev_amp, ca], dim=-1); pts.append(tr)
            with torch.no_grad():
                ra = torch.clamp(1.0 - 0.25 * (disc(tr).squeeze(-1) - 1.0).pow(2), min=0.0)
            ob_b[t] = on; ac_b[t] = a; lp_b[t] = lp; vl_b[t] = v
            rw_b[t] = (1.0 - args.amp_w) * rt + args.amp_w * ra; dn_b[t] = dn.float()
            prev_amp = ca.detach()
            if dn.any():
                env.reset_mask(dn); _, ra0 = env.get_obs_and_amp(); prev_amp[dn] = ra0[dn]

        pb = torch.cat(pts, dim=0); bs_d = min(2048, pb.shape[0])
        rb = real_trans[torch.randint(0, real_trans.shape[0], (bs_d,), device=device)].clone().requires_grad_(True)
        pb_ = pb[torch.randint(0, pb.shape[0], (bs_d,), device=device)].detach()
        dr, df = disc(rb), disc(pb_)
        gp = torch.autograd.grad(dr.sum(), rb, create_graph=True)[0].pow(2).sum(dim=-1).mean()
        opt_d.zero_grad(set_to_none=True)
        (0.5 * ((dr - 1.0).pow(2).mean() + (df + 1.0).pow(2).mean()) + 5.0 * gp).backward(); opt_d.step()

        with torch.no_grad():
            ol, _ = env.get_obs_and_amp(); nv = model.critic(obs_norm.normalize(ol)).squeeze(-1)
            adv = torch.zeros_like(rw_b); lg = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                m_ = 1.0 - dn_b[t]
                lg = (rw_b[t] + 0.99 * nv * m_ - vl_b[t]) + 0.99 * 0.95 * m_ * lg
                adv[t] = lg; nv = vl_b[t]
            ret = adv + vl_b
        of = ob_b.reshape(-1, OBS_DIM); af = ac_b.reshape(-1, ACT_DIM); lpf = lp_b.reshape(-1)
        adf = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-6); rtf = ret.reshape(-1)
        idx = torch.randperm(of.shape[0], device=device)
        for _ in range(4):
            for s0 in range(0, of.shape[0], 4096):
                mb = idx[s0:s0+4096]; ob = of[mb]
                vf = 0.5 * (model.critic(ob).squeeze(-1) - rtf[mb]).pow(2).mean()
                if it <= warmup:
                    opt_c.zero_grad(set_to_none=True); vf.backward(); torch.nn.utils.clip_grad_norm_(critic_params, 1.0); opt_c.step()
                else:
                    mu = model.actor_mean(ob); mum = model.actor_mean(ob[:, obs_p] * obs_s)[:, act_p] * act_s
                    std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                    nl = torch.distributions.Normal(mu, std).log_prob(af[mb]).sum(dim=-1)
                    rat = torch.exp((nl - lpf[mb]).clamp(-10.0, 10.0))
                    pg = torch.maximum(-adf[mb] * rat, -adf[mb] * rat.clamp(0.85, 1.15)).mean()
                    opt_c.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
                    (pg + vf + args.sym_w * (mu - mum).pow(2).mean()).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt_c.step(); opt_a.step()

        if it % 40 == 0 or it == n_iters:
            sps = (it * T * N) / max(1e-3, time.perf_counter() - t0)
            print(f"  [SPRINT] it={it:4d}/{n_iters} v={ls['v']:.2f} sl={ls['sl']:.2f}m air={ls['air']*100:.1f}% "
                  f"err={ls['err']:.2f} el={ls['el']:.1f}d sz={ls['sz']:.1f}d fall={ls['fall']*100:.2f}% {sps/1e3:.1f}k/s", flush=True)
        if (args.smoke and it == n_iters) or (it > warmup and (it % eval_every == 0 or it == n_iters)):
            cand = args.out_dir / "sprint_policy_cand.bin"; export_exact(cand)
            ev = eval_sprint(cand); mk = ""
            if ev["falls"] == 0 and ev["score"] < best_sc:
                best_sc = ev["score"]; best_ev = ev; stale = 0
                export_exact(args.out_dir / "sprint_policy_best.bin")
                (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mk = "  <-- NEW BEST!!"
            else:
                stale += 1
            print(f"  >> EVAL it={it:4d}: ok={ev['ok']} sc={ev['score']:.2f} (best={best_sc:.2f}) | "
                  f"falls={ev['falls']} v={ev['v_mid']}/{ev['v_hi']} spE={ev['spE']} air={ev['mean_air']}% "
                  f"rom={ev['min_rom']}/{ev['mean_rom']}d slA={ev['slA_max']}% cross={ev['cross_max']}% add={ev['add_max']}%{mk}", flush=True)
            if not args.smoke and stale >= 14:
                print(f"  [EARLY-STOP] stale={stale}", flush=True); break

    print(f"=== DONE SPRINT | BEST: sc={best_sc:.2f} ok={best_ev['ok']} falls={best_ev['falls']} v={best_ev['v_mid']}/{best_ev['v_hi']} air={best_ev['mean_air']}% cross={best_ev['cross_max']}% ===", flush=True)


if __name__ == "__main__":
    main()
