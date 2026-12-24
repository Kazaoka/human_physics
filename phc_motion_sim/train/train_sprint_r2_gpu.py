"""Symmetric Long-Stride Full-Out Sprint Refiner (sprint_r2, MuJoCo Warp 4.1 + RTX 3060 Ti).

Fixes sprint_r1c's measured defect:
  - sprint_r1c straight @ 4.30 m/s hit sl=0.84/1.24m (40% L/R hitch!) and dt=0.20/0.28s (5 steps/s!).
Improvements over sprint_r1c:
  - Warm-starts from sprint_r1c on phc_humanoid_stocky.xml (if present) for 6-archetype lap hardening
  - Mirror symmetry loss boosted: sym_w = 6.0 (eliminates L/R hitch!)
  - Explicit step-duration floor penalty (s_dur < 0.30s) & step-length floor penalty (s_len < lt - 0.22m)
  - Explicit per-step L/R stride & cadence asymmetry penalty (|last_r_sl - last_l_sl|, |last_r_dt - last_l_dt|)
  - Strict eval_sprint gate tracking min_dt, min_sl, slA_max across 5 straight + 6 archetype oval laps!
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
from train_sprint_natural_gpu import SprintNaturalEnv, build_clean_sprint_transitions


class SprintR2Env(SprintNaturalEnv):
    def __init__(self, xml_path: Path, clips_bin: Path, nworld: int, device: torch.device,
                 turn_prob: float = 0.40, max_lat_g: float = 5.4) -> None:
        self.last_r_sl = torch.full((nworld,), 1.40, dtype=torch.float32, device=device)
        self.last_l_sl = torch.full((nworld,), 1.40, dtype=torch.float32, device=device)
        self.last_r_dt = torch.full((nworld,), 0.35, dtype=torch.float32, device=device)
        self.last_l_dt = torch.full((nworld,), 0.35, dtype=torch.float32, device=device)
        self.last_strike_side = torch.full((nworld,), -1, dtype=torch.int32, device=device)
        super().__init__(xml_path, clips_bin, nworld, device,
                         spd_lo=2.40, spd_hi=5.10, turn_prob=turn_prob, max_lat_g=max_lat_g)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        if mask.any():
            self.last_r_sl[mask] = 1.40
            self.last_l_sl[mask] = 1.40
            self.last_r_dt[mask] = 0.35
            self.last_l_dt[mask] = 0.35
            self.last_strike_side[mask] = -1

    @torch.no_grad()
    def step_sprint_r2(self, actions: torch.Tensor):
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
        airborne = (rf[:, 2] > 0.048) & (lf[:, 2] > 0.048)
        r_strike = r_down & (~self.prev_r_down)
        l_strike = l_down & (~self.prev_l_down)
        self.prev_r_down = r_down; self.prev_l_down = l_down

        jq = self.qpos[:, 7:40]
        r_knee, l_knee = jq[:, 22], jq[:, 29]
        r_hip_y, l_hip_y = jq[:, 19], jq[:, 26]
        rsy, rsx, rsz, rel = jq[:, 9], jq[:, 10], jq[:, 11], jq[:, 12]
        lsy, lsx, lsz, lel = jq[:, 14], jq[:, 15], jq[:, 16], jq[:, 17]
        ab_y, ch_y = jq[:, 1], jq[:, 4]

        # Long powerful athletic stride law:
        #   2.6 m/s -> sl=1.12m, dt=0.43s (~2.3/s)
        #   3.6 m/s -> sl=1.42m, dt=0.39s (~2.5/s)
        #   4.4 m/s -> sl=1.64m, dt=0.37s (~2.7/s)
        #   5.0 m/s -> sl=1.78m, dt=0.35s (~2.85/s)
        v_c = self.target_speed.clamp(min=2.2)
        u_spr = ((self.target_speed - 2.40) / 2.40).clamp(0.0, 1.0)
        lt_all = 0.50 + 0.256 * v_c
        tt_all = (lt_all / v_c).clamp(min=0.34, max=0.46)
        hs_tgt_all = 0.22 + 0.09 * u_spr

        # Ignore simultaneous fake double-strikes; handle R and L cleanly
        alt_r = r_strike & (~l_strike) & (self.last_strike_side != 0)
        alt_l = l_strike & (~r_strike) & (self.last_strike_side != 1)
        strike_mask = alt_r | alt_l

        step_bonus = torch.zeros(self.N, device=self.device)
        hs_pen = torch.zeros(self.N, device=self.device)
        cad_pen = torch.zeros(self.N, device=self.device)
        sl_pen = torch.zeros(self.N, device=self.device)
        asym_pen = torch.zeros(self.N, device=self.device)

        if strike_mask.any():
            foot_xy = torch.where(alt_r.unsqueeze(-1), rf[:, 0:2], lf[:, 0:2])
            kn_hs = torch.where(alt_r, r_knee, l_knee)
            valid = strike_mask & self.has_strike
            if valid.any():
                s_len = torch.hypot(foot_xy[valid, 0] - self.last_strike_pos[valid, 0],
                                    foot_xy[valid, 1] - self.last_strike_pos[valid, 1])
                s_dur = (self.sim_time[valid] - self.last_strike_time[valid]).clamp(min=0.05, max=2.0)
                self.last_step_len[valid] = s_len
                self.last_step_dur[valid] = s_dur
                self.last_hs_knee[valid] = kn_hs[valid]

                is_rv = alt_r[valid]
                self.last_r_sl[valid] = torch.where(is_rv, s_len, self.last_r_sl[valid])
                self.last_l_sl[valid] = torch.where(is_rv, self.last_l_sl[valid], s_len)
                self.last_r_dt[valid] = torch.where(is_rv, s_dur, self.last_r_dt[valid])
                self.last_l_dt[valid] = torch.where(is_rv, self.last_l_dt[valid], s_dur)

                lt = lt_all[valid]; tt = tt_all[valid]; ht = hs_tgt_all[valid]
                r_sl = torch.exp(-7.0 * (s_len - lt).pow(2))
                r_sd = torch.exp(-26.0 * (s_dur - tt).pow(2))
                r_hs = torch.exp(-22.0 * (kn_hs[valid] - ht).pow(2))
                step_bonus[valid] = 0.65 * r_sl + 0.55 * r_sd + 0.30 * r_hs
                hs_pen[valid] = 0.55 * (
                    torch.clamp((ht - 0.16) - kn_hs[valid], min=0.0)
                    + torch.clamp(kn_hs[valid] - (ht + 0.20), min=0.0)
                )
                # Direct hard floor against tiny rapid choppy steps!
                cad_pen[valid] = 8.0 * torch.clamp(0.31 - s_dur, min=0.0) + 1.8 * torch.clamp(tt - 0.04 - s_dur, min=0.0)
                sl_pen[valid] = 2.6 * torch.clamp((lt - 0.20) - s_len, min=0.0)
                asym_pen[valid] = (
                    1.4 * (self.last_r_sl[valid] - self.last_l_sl[valid]).abs()
                    + 5.0 * (self.last_r_dt[valid] - self.last_l_dt[valid]).abs()
                )
            self.last_strike_pos[strike_mask] = foot_xy[strike_mask]
            self.last_strike_time[strike_mask] = self.sim_time[strike_mask]
            self.last_strike_side[alt_r] = 0
            self.last_strike_side[alt_l] = 1
            self.has_strike[strike_mask] = True

        # Continuous reward reflecting current stride length, duration, and L/R symmetry
        r_sc = (
            0.40 * torch.exp(-5.0 * (self.last_step_len - lt_all).pow(2))
            + 0.35 * torch.exp(-22.0 * (self.last_step_dur - tt_all).pow(2))
            + 0.15 * torch.exp(-16.0 * (self.last_hs_knee - hs_tgt_all).pow(2))
            + 0.25 * torch.exp(-12.0 * (self.last_r_sl - self.last_l_sl).pow(2) - 45.0 * (self.last_r_dt - self.last_l_dt).pow(2))
        )
        pen_cad_cont = 0.55 * torch.clamp(0.30 - self.last_step_dur, min=0.0)

        r_knee_drive = torch.exp(-3.5 * torch.clamp((1.05 + 0.45 * u_spr) - torch.maximum(r_knee, l_knee), min=0.0).pow(2))
        r_flight = (0.06 + 0.14 * u_spr) * airborne.float()

        el_tgt = -1.12 - 0.44 * u_spr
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

        cc = sp[:, 1, :]; rh = sp[:, 3, :]; lh = sp[:, 5, :]
        hand_dist = torch.norm(rh - lh, dim=-1)
        rh_y = -(rh[:, 0] - cc[:, 0]) * sh + (rh[:, 1] - cc[:, 1]) * ch
        lh_y = -(lh[:, 0] - cc[:, 0]) * sh + (lh[:, 1] - cc[:, 1]) * ch
        pen_cross = 0.95 * (
            torch.clamp(0.32 - hand_dist, min=0.0)
            + torch.clamp(rh_y + 0.06, min=0.0)
            + torch.clamp(0.06 - lh_y, min=0.0)
        )

        lean_tgt = 0.14 + 0.15 * u_spr
        r_spine = torch.exp(-10.0 * ((ab_y + ch_y - lean_tgt).pow(2) + (jq[:, 2] + jq[:, 5]).pow(2)))
        r_tall = torch.exp(-45.0 * torch.clamp(0.84 - pz, min=0.0).pow(2))
        r_upright = torch.exp(-5.0 * (1.0 - up_z).clamp(min=0.0))

        spd_err = (vxy - self.target_speed).abs()
        r_spd = 0.30 * torch.exp(-0.8 * spd_err.pow(2)) + 0.70 * torch.exp(-4.5 * spd_err.pow(2))
        r_dir = 0.45 * torch.exp(-1.2 * dyaw.pow(2)) + 0.55 * torch.exp(-5.0 * dyaw.pow(2))
        r_calm = torch.exp(-0.00012 * self.qacc[:, 6:39].pow(2).mean(dim=-1) - 4.0 * tau_rate_mean - 0.9 * act_rate_sq)
        r_head = torch.exp(-6.0 * ((jq[:, 7] + lean_tgt * 0.75).pow(2) + jq[:, 8].pow(2)) - 0.4 * self.qvel[:, 12:15].pow(2).mean(dim=-1))

        r_task = (
            0.44 * r_spd + 0.14 * r_dir + 0.32 * r_sc + 0.08 * r_tall + 0.07 * r_upright + 0.08 * r_spine
            + 0.10 * r_knee_drive + r_flight
            + 0.10 * r_elbow + 0.09 * r_shz + 0.07 * r_shx + 0.14 * r_arm_swing
            + 0.08 * r_calm + 0.05 * r_head
            + 0.95 * step_bonus
            - hs_pen - cad_pen - sl_pen - asym_pen - pen_cad_cont
            - pen_elbow - pen_shz - pen_shx - pen_cross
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
            dt=float(self.last_step_dur.mean().item()),
            air=float(airborne.float().mean().item()),
            err=float(spd_err.mean().item()),
            as_=float((self.last_r_sl - self.last_l_sl).abs().mean().item()),
            fall=float(fell.float().mean().item()),
        )


def rollout_r2(m, sids, cb, mf, hS, wS, pol, cmd_spd: float, lap_r: float = 4.20,
               circle: bool = True, secs: float = 7.0) -> dict:
    d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
    d.qpos[0] = lap_r if circle else 0.0
    d.qpos[2] = 0.922 * hS
    d.qpos[3:7] = [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)] if circle else [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(m, d)
    pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
    vs = []; air = []; hl = []; cps = []
    rf_sid, lf_sid = sids[7], sids[9]
    strikes = []; prev_rd = False; prev_ld = False; fell = False
    for s in range(int(secs / 0.02)):
        mt = D.get_metrics(m, d, sids, cb, hS, wS)
        if mt["upZ"] < 0.48 or mt["pzN"] < 0.48:
            fell = True; break
        if circle:
            ang = math.atan2(d.qpos[1], d.qpos[0])
            gx = math.cos(ang + 0.50) * lap_r; gy = math.sin(ang + 0.50) * lap_r
            dyaw = math.atan2(gy - d.qpos[1], gx - d.qpos[0])
        else:
            dyaw = 0.0
        ramp = min(1.0, s * 0.02 * 0.95)
        cur_cmd = 1.65 + (cmd_spd - 1.65) * ramp
        pa[:] = pol.forward(D.build_obs(d, sids, pa, dyaw, cur_cmd, hS))
        for _ in range(4):
            fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
        if s >= 90:
            vs.append(math.hypot(d.qvel[0], d.qvel[1]))
            rfz = float(d.site_xpos[rf_sid, 2]); lfz = float(d.site_xpos[lf_sid, 2])
            air.append(1.0 if (rfz > 0.045 * hS and lfz > 0.045 * hS) else 0.0)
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
    slR, slL, dtR, dtL = [], [], [], []
    for i in range(1, len(strikes)):
        if strikes[i][0] != strikes[i - 1][0]:
            dist = float(np.linalg.norm(strikes[i][1] - strikes[i - 1][1]))
            dt_s = strikes[i][2] - strikes[i - 1][2]
            if dt_s > 0.10:
                (slR if strikes[i][0] == "R" else slL).append(dist)
                (dtR if strikes[i][0] == "R" else dtL).append(dt_s)
    sl_r = float(np.mean(slR)) if slR else 0.0
    sl_l = float(np.mean(slL)) if slL else 0.0
    dt_r = float(np.mean(dtR)) if dtR else 0.0
    dt_l = float(np.mean(dtL)) if dtL else 0.0
    sl_m = 0.5 * (sl_r + sl_l); dt_m = 0.5 * (dt_r + dt_l)
    slA = 100.0 * abs(sl_r - sl_l) / max(sl_m, 1e-3) if (slR and slL) else 99.0
    dtA = 100.0 * abs(dt_r - dt_l) / max(dt_m, 1e-3) if (dtR and dtL) else 99.0
    min_dt = float(min(dtR + dtL)) if (dtR or dtL) else 0.0
    min_sl = float(min(slR + slL)) if (slR or slL) else 0.0
    al = D.arm_stats(hl) if hl else dict(cross=100.0, sh_add=100.0, bent85=100.0, sh_rom="0/0")
    rr, lr = [float(x) for x in al["sh_rom"].split("/")]
    return dict(
        fell=fell, v=round(float(np.mean(vs)) if vs else 0.0, 2),
        sl=round(sl_m, 2), slN=round(sl_m / hS, 2), min_sl=round(min_sl, 2),
        dt=round(dt_m, 3), min_dt=round(min_dt, 3),
        slA=round(slA, 1), dtA=round(dtA, 1),
        air=round(100.0 * float(np.mean(air)) if air else 0.0, 1),
        cp=round(float(np.mean(cps)) if cps else 0.0, 1),
        cross=al["cross"], add=al["sh_add"], rom=[rr, lr],
    )


def eval_sprint_r2(pol_bin: Path) -> dict:
    pol = D.FastAmpw(pol_bin)
    m0 = D.build_archetype_model(1.0, 1.0)
    sids0 = [mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    cb0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "chest")
    mf0 = np.abs(m0.actuator_forcerange[:, 1]).astype(np.float32)

    falls = 0; slAs = []; dtAs = []; min_dts = []; min_sls_hi = []; crosses = []; adds = []; roms = []; airs = []; sp_errs = []
    str_sum = {}
    for sp in (2.60, 3.20, 3.80, 4.30, 4.80):
        r = rollout_r2(m0, sids0, cb0, mf0, 1.0, 1.0, pol, sp, circle=False, secs=6.5)
        falls += int(r["fell"]); str_sum[f"{sp:.2f}"] = r
        if not r["fell"]:
            slAs.append(r["slA"]); dtAs.append(r["dtA"]); min_dts.append(r["min_dt"])
            if sp >= 3.80: min_sls_hi.append(r["min_sl"])
            crosses.append(r["cross"]); adds.append(r["add"]); roms.extend(r["rom"]); airs.append(r["air"]); sp_errs.append(abs(r["v"] - sp))

    arch_sum = {}
    for i, (nm, hS, wS) in enumerate(D.ARCHETYPES):
        m = D.build_archetype_model(hS, wS)
        ss = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
        mf = np.abs(m.actuator_forcerange[:, 1]).astype(np.float32)
        cmd = (3.80 + 0.25 * (i % 3)) * hS; rad = 4.20 + 0.40 * (i % 3)
        r = rollout_r2(m, ss, cb, mf, hS, wS, pol, cmd, lap_r=rad, circle=True, secs=8.0)
        falls += int(r["fell"]); arch_sum[nm] = r
        if not r["fell"]:
            slAs.append(r["slA"]); dtAs.append(r["dtA"]); min_dts.append(r["min_dt"])
            crosses.append(r["cross"]); adds.append(r["add"]); roms.extend(r["rom"]); airs.append(r["air"])

    v_hi = str_sum.get("4.80", {}).get("v", 0.0)
    v_mid = str_sum.get("3.80", {}).get("v", 0.0)
    slA_max = float(max(slAs)) if slAs else 99.0
    dtA_max = float(max(dtAs)) if dtAs else 99.0
    min_dt_all = float(min(min_dts)) if min_dts else 0.0
    min_sl_hi = float(min(min_sls_hi)) if min_sls_hi else 0.0
    cross_max = float(max(crosses)) if crosses else 100.0
    add_max = float(max(adds)) if adds else 100.0
    min_rom = float(min(roms)) if roms else 0.0
    mean_air = float(np.mean(airs)) if airs else 0.0
    spE = float(np.mean(sp_errs)) if sp_errs else 9.9
    score = (
        falls * 200.0
        + 16.0 * spE
        + 14.0 * max(0.0, 4.30 - v_hi)
        + 10.0 * max(0.0, 3.60 - v_mid)
        + 260.0 * max(0.0, 0.29 - min_dt_all)   # crush choppy <0.29s rapid stepping!
        + 55.0 * max(0.0, 1.20 - min_sl_hi)     # crush tiny sprint stride!
        + 2.8 * max(0.0, slA_max - 6.0) + 1.4 * float(np.mean(slAs) if slAs else 99.0)
        + 2.2 * max(0.0, dtA_max - 6.0) + 1.2 * float(np.mean(dtAs) if dtAs else 99.0)
        + 1.5 * max(0.0, cross_max - 2.0) + 0.8 * float(np.mean(crosses) if crosses else 100.0)
        + 0.7 * max(0.0, add_max - 5.0)
        + 0.7 * max(0.0, 40.0 - min_rom)
        + 0.4 * max(0.0, 15.0 - mean_air)
    )
    ok = (falls == 0 and v_hi >= 3.85 and min_dt_all >= 0.27 and slA_max <= 10.0 and cross_max <= 5.0)
    return dict(
        ok=ok, falls=falls, score=round(score, 2),
        v_mid=v_mid, v_hi=v_hi, spE=round(spE, 3),
        min_dt=round(min_dt_all, 3), min_sl_hi=round(min_sl_hi, 2),
        slA_max=round(slA_max, 1), dtA_max=round(dtA_max, 1),
        cross_max=round(cross_max, 1), add_max=round(add_max, 1),
        min_rom=round(min_rom, 1), mean_air=round(mean_air, 1),
        straight=str_sum, archetypes=arch_sum,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=100_000_000)
    ap.add_argument("--lr", type=float, default=2.8e-5)
    ap.add_argument("--sym-w", type=float, default=6.0)
    ap.add_argument("--amp-w", type=float, default=0.18)
    ap.add_argument("--log-std-init", type=float, default=-1.55)
    ap.add_argument("--max-minutes", type=float, default=26.0)
    ap.add_argument("--eval-every", type=int, default=140)
    ap.add_argument("--seed", type=int, default=20701)
    ap.add_argument("--xml", type=Path, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda"); args.out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    stocky_xml = root / "models" / "phc_humanoid_stocky.xml"
    xml_path = args.xml if args.xml is not None else (stocky_xml if stocky_xml.exists() else (root / "models" / "phc_humanoid.xml"))
    clips_bin = root / "data" / "phc_clips.bin"
    obs_p, obs_s = build_obs_mirror_maps(device); act_p, act_s = build_act_mirror_maps(device)
    real_trans = torch.from_numpy(build_clean_sprint_transitions(clips_bin)).to(device)
    env = SprintR2Env(xml_path, clips_bin, args.nworld, device)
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
    opt_d = torch.optim.Adam(disc.parameters(), lr=1.0e-4)

    base_ev = eval_sprint_r2(args.init_bin)
    best_ev = base_ev; best_sc = base_ev["score"]
    export_exact(args.out_dir / "sprint_policy_best.bin")
    (args.out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")
    print(f"=== BASE SPRINT_R2 ({args.init_bin.name}, xml={xml_path.name}): sc={best_sc:.2f} ok={base_ev['ok']} "
          f"falls={base_ev['falls']} v={base_ev['v_mid']}/{base_ev['v_hi']} min_dt={base_ev['min_dt']}s min_sl={base_ev['min_sl_hi']}m "
          f"slA={base_ev['slA_max']}% dtA={base_ev['dtA_max']}% air={base_ev['mean_air']}% cross={base_ev['cross_max']}% ===", flush=True)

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
            ca, rt, dn, ls = env.step_sprint_r2(a)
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
            print(f"  [SPR2] it={it:4d}/{n_iters} v={ls['v']:.2f} sl={ls['sl']:.2f}m dt={ls['dt']:.3f}s as={ls['as_']:.2f}m "
                  f"air={ls['air']*100:.1f}% err={ls['err']:.2f} fall={ls['fall']*100:.2f}% {sps/1e3:.1f}k/s", flush=True)
        if (args.smoke and it == n_iters) or (it > warmup and (it % eval_every == 0 or it == n_iters)):
            cand = args.out_dir / "sprint_policy_cand.bin"; export_exact(cand)
            ev = eval_sprint_r2(cand); mk = ""
            if ev["falls"] == 0 and ev["score"] < best_sc:
                best_sc = ev["score"]; best_ev = ev; stale = 0
                export_exact(args.out_dir / "sprint_policy_best.bin")
                (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mk = "  <-- NEW BEST!!"
            else:
                stale += 1
            print(f"  >> EVAL it={it:4d}: ok={ev['ok']} sc={ev['score']:.2f} (best={best_sc:.2f}) | falls={ev['falls']} "
                  f"v={ev['v_mid']}/{ev['v_hi']} min_dt={ev['min_dt']}s min_sl={ev['min_sl_hi']}m slA={ev['slA_max']}% dtA={ev['dtA_max']}% "
                  f"air={ev['mean_air']}% cross={ev['cross_max']}%{mk}", flush=True)
            if not args.smoke and stale >= 14:
                print(f"  [EARLY-STOP] stale={stale}", flush=True); break

    print(f"=== DONE SPRINT_R2 | BEST: sc={best_sc:.2f} ok={best_ev['ok']} falls={best_ev['falls']} "
          f"min_dt={best_ev['min_dt']}s min_sl={best_ev['min_sl_hi']}m slA={best_ev['slA_max']}% dtA={best_ev['dtA_max']}% ===", flush=True)


if __name__ == "__main__":
    main()
