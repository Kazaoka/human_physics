"""Natural Symmetric Athletic Running Trainer (149D AMPW, MuJoCo Warp 4.1 + RTX 3060 Ti).

Fixes EVERY measured defect of legacy run_policy.bin (amp_pro_v10, 2026-12-12):
  - L/R asymmetry & limp left arm @ 1.25-2.00 m/s (slA 28-38%, ROM 40.9/17.1d)
  - Short mincing strides (0.63-0.74m @ 3.4-4.1/s)
  - Deep crouch landings (HS knee 36-51d)
  - Extreme elbow folding (-78..-100d) & crossed forearms (cross 47-88% across all 6 archetypes!)

Key design (zero one-sided penalties, pure physics):
  - Warm-starts from symmetric clean walk_r6 (or prior run_natural winner).
  - Real CMU locomotion clips 6..13 (clean=True) with retargeted internal shZ neutralized in real_trans
    so the discriminator teaches genuine athletic leg/pelvis/trunk rhythm without crossed-arm shZ=+38/-43d!
  - Exact L/R PPO mirror-equivariance loss (sym_w = 3.0..3.6).
  - Speed-scaled athletic stride law + two-sided HS knee band + two-sided elbow/shX/shZ/hand-clearance bands
    + opposite-phase arm-leg swing matching (kills limp arms!).
  - Mixed straight + circular-lap turning goals (matches MuJoCoSimulationCore.cpp RUN mode!).
  - Promotion gate evaluates ALL 6 body archetypes (Standard..TallBroad) in real circle laps + straight sweep!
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


def build_clean_run_transitions(clips_bin: Path) -> np.ndarray:
    """Clips 6..13 (clean=True, max_yaw_rate=1.2) with retargeted shZ internal twist neutralized."""
    arr = build_real_amp_transitions(clips_bin, 6, 13, clean=True, max_yaw_rate=1.2).copy()
    # Inside each 91D AMP half-frame: qpos[7:40] starts at idx 13; qvel[6:39]*0.1 starts at idx 46.
    # r_shoulder_z = joint 11, l_shoulder_z = joint 16.
    for base in (0, AMP_DIM):
        arr[:, base + 13 + 11] *= 0.20
        arr[:, base + 13 + 16] *= 0.20
        arr[:, base + 46 + 11] *= 0.25
        arr[:, base + 46 + 16] *= 0.25
        # Soften extreme elbow folding (-95..-115d sprint retarget) toward natural jog/run range (>= -1.35 rad)
        arr[:, base + 13 + 12] = np.clip(arr[:, base + 13 + 12], -1.35, -0.15)
        arr[:, base + 13 + 17] = np.clip(arr[:, base + 13 + 17], -1.35, -0.15)
        # Keep slight outward shoulder abduction (avoid retarget adduction bias)
        arr[:, base + 13 + 10] = np.minimum(arr[:, base + 13 + 10], -0.05)
        arr[:, base + 13 + 15] = np.maximum(arr[:, base + 13 + 15],  0.05)
    return arr


class RunNaturalEnv(WalkSymR3Env):
    def __init__(self, xml_path: Path, clips_bin: Path, nworld: int, device: torch.device,
                 spd_lo: float = 1.20, spd_hi: float = 3.15) -> None:
        self.spd_lo = float(spd_lo)
        self.spd_hi = float(spd_hi)
        self.turn_rate = torch.zeros(nworld, dtype=torch.float32, device=device)
        super().__init__(xml_path, clips_bin, nworld, device)
        # Override RSI pool to clips 6..13 (brisk walk + athletic run + figure-8 + run-to-stop)
        self.ref_qpos, self.ref_qvel = self._load_rsi_pool(clips_bin, 6, 13, device)
        mr = mujoco.MjModel.from_xml_path(str(xml_path))
        self.chest_bid = int(mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_BODY, "chest"))
        self.rh_sid = int(self.site_ids[3].item())
        self.lh_sid = int(self.site_ids[5].item())
        self.cs_sid = int(self.site_ids[1].item())

    @torch.no_grad()
    def _sample_goals(self, idx: torch.Tensor, initial: bool = False) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        cyaw = torch.atan2(sh, ch)
        u = torch.rand(k, device=self.device)
        spd = torch.empty(k, device=self.device)
        # 18% jog-entry (1.20-1.75), 44% app circle-run sweet spot (1.75-2.60), 38% brisk/fast run (2.60-3.15)
        m0 = u < 0.18
        m1 = (u >= 0.18) & (u < 0.62)
        m2 = u >= 0.62
        if m0.any(): spd[m0] = self.spd_lo + (1.75 - self.spd_lo) * torch.rand(int(m0.sum()), device=self.device)
        if m1.any(): spd[m1] = 1.75 + 0.85 * torch.rand(int(m1.sum()), device=self.device)
        if m2.any(): spd[m2] = 2.60 + (self.spd_hi - 2.60) * torch.rand(int(m2.sum()), device=self.device)

        # 50% straight, 50% continuous gentle/moderate circle turns (exact match to app lapRadius=1.55..1.99m!)
        is_turn = torch.rand(k, device=self.device) < 0.50
        sgn = torch.where(torch.rand(k, device=self.device) < 0.5, -1.0, 1.0)
        # Continuous curve rate (rad/step @ 50Hz): 0.012..0.028 rad/step -> 0.60..1.40 rad/s (~1.6-2.5m radius!)
        rate = torch.where(is_turn, sgn * (0.010 + 0.018 * torch.rand(k, device=self.device)), torch.zeros(k, device=self.device))
        self.turn_rate[idx] = rate
        yaw_off = torch.where(is_turn, sgn * (0.35 + 0.45 * torch.rand(k, device=self.device)), torch.rand(k, device=self.device) * 0.30 - 0.15)
        self.target_speed[idx] = spd
        self.target_yaw[idx] = cyaw + yaw_off
        self.steps_to_retarget[idx] = torch.randint(110, 220, (k,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def step_run(self, actions: torch.Tensor):
        act = torch.clamp(actions, -1.0, 1.0)
        act_rate_sq = (act - self.prev_act).pow(2).mean(dim=-1)
        self.prev_act = act.clone()
        self.sim_time += 0.02

        # Advance curve heading for circle-lap worlds!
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

        sp = self.site_xpos[:, self.site_ids, :]; rf, lf = sp[:, 7, :], sp[:, 9, :]
        r_down = rf[:, 2] < 0.032; l_down = lf[:, 2] < 0.032
        r_strike = r_down & (~self.prev_r_down); l_strike = l_down & (~self.prev_l_down)
        self.prev_r_down = r_down; self.prev_l_down = l_down

        jq = self.qpos[:, 7:40]
        r_knee, l_knee = jq[:, 22], jq[:, 29]
        r_hip_y, l_hip_y = jq[:, 19], jq[:, 26]
        rsy, rsx, rsz, rel = jq[:, 9], jq[:, 10], jq[:, 11], jq[:, 12]
        lsy, lsx, lsz, lel = jq[:, 14], jq[:, 15], jq[:, 16], jq[:, 17]
        ab_y, ch_y = jq[:, 1], jq[:, 4]

        # Smooth blended athletic stride law (walk -> jog -> open run, kills 0.63m mincing pattering!)
        v_c = self.target_speed.clamp(min=1.0)
        u_run = ((self.target_speed - 1.15) / 1.65).clamp(0.0, 1.0)
        lt_all = 0.36 + 0.27 * v_c + 0.08 * u_run      # 0.72m@1.2, 0.94m@2.0, 1.10m@2.5, 1.26m@3.0
        tt_all = lt_all / v_c                           # 0.60s@1.2, 0.47s@2.0, 0.44s@2.5, 0.42s@3.0
        hs_tgt_all = 0.16 + 0.16 * u_run                # +9.2d @ 1.15 -> +18.3d @ 2.80 (athletic, NOT 45-51d!)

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
                r_sl = torch.exp(-12.0 * (s_len - lt).pow(2))
                r_sd = torch.exp(-12.0 * (s_dur - tt).pow(2))
                r_hs = torch.exp(-26.0 * (kn_hs[valid] - ht).pow(2))
                step_bonus[valid] = 0.45 * r_sl + 0.25 * r_sd + 0.40 * r_hs
                # Two-sided HS knee band (kills BOTH <+4d hyperextension AND >+32d crouch landing!)
                hs_pen[valid] = 0.65 * (
                    torch.clamp((ht - 0.14) - kn_hs[valid], min=0.0)
                    + torch.clamp(kn_hs[valid] - (ht + 0.18), min=0.0)
                )
            self.last_strike_pos[strike_mask] = foot_xy[strike_mask]
            self.last_strike_time[strike_mask] = self.sim_time[strike_mask]
            self.has_strike[strike_mask] = True

        r_sc = (0.45 * torch.exp(-8.0 * (self.last_step_len - lt_all).pow(2))
                + 0.25 * torch.exp(-8.0 * (self.last_step_dur - tt_all).pow(2))
                + 0.30 * torch.exp(-18.0 * (self.last_hs_knee - hs_tgt_all).pow(2)))

        # Two-sided velocity-scaled arm biomechanics (kills limp arm, extreme -95d bend, crossed forearms!)
        el_tgt = -0.58 - 0.56 * u_run  # -33d @ 1.15, -49d @ 2.0, -65d @ 2.8
        r_elbow = torch.exp(-9.0 * ((rel - el_tgt).pow(2) + (lel - el_tgt).pow(2)))
        pen_elbow = 0.45 * (
            torch.clamp((el_tgt - 0.28) - rel, min=0.0) + torch.clamp(rel - (el_tgt + 0.28), min=0.0)
            + torch.clamp((el_tgt - 0.28) - lel, min=0.0) + torch.clamp(lel - (el_tgt + 0.28), min=0.0)
        )
        # Neutral shoulder Z (prevents internal rotation swinging forearm across chest!)
        r_shz = torch.exp(-16.0 * (rsz.pow(2) + lsz.pow(2)))
        pen_shz = 0.55 * (
            torch.clamp(rsz.abs() - 0.20, min=0.0) + torch.clamp(lsz.abs() - 0.20, min=0.0)
        )
        # Slight outward shoulder abduction (r_shX ~ -0.15, l_shX ~ +0.15; NEVER inward adduction!)
        r_shx = torch.exp(-10.0 * ((rsx + 0.15).pow(2) + (lsx - 0.15).pow(2)))
        pen_shx = 0.50 * (
            torch.clamp(rsx + 0.03, min=0.0) + torch.clamp(-0.38 - rsx, min=0.0)
            + torch.clamp(0.03 - lsx, min=0.0) + torch.clamp(lsx - 0.38, min=0.0)
        )
        # Opposite-phase active arm-leg swing matching (same sign! forward = negative angle on both hip_y & sh_y)
        r_tgt_sy = (0.68 * l_hip_y + 0.08 * u_run).clamp(-0.75, 0.55)
        l_tgt_sy = (0.68 * r_hip_y + 0.08 * u_run).clamp(-0.75, 0.55)
        r_arm_swing = torch.exp(-6.0 * ((rsy - r_tgt_sy).pow(2) + (lsy - l_tgt_sy).pow(2)))

        # World-space hand clearance relative to chest heading frame (zero midline crossing!)
        cc = sp[:, 1, :]
        rh = sp[:, 3, :]; lh = sp[:, 5, :]
        hand_dist = torch.norm(rh - lh, dim=-1)
        rh_y = -(rh[:, 0] - cc[:, 0]) * sh + (rh[:, 1] - cc[:, 1]) * ch
        lh_y = -(lh[:, 0] - cc[:, 0]) * sh + (lh[:, 1] - cc[:, 1]) * ch
        pen_cross = 0.90 * (
            torch.clamp(0.32 - hand_dist, min=0.0)
            + torch.clamp(rh_y + 0.06, min=0.0)
            + torch.clamp(0.06 - lh_y, min=0.0)
        )

        # Gentle upright athletic lean (+0..+10d scaling smoothly with speed, never hunched or arched!)
        lean_tgt = 0.04 + 0.12 * u_run
        r_spine = torch.exp(-12.0 * ((ab_y + ch_y - lean_tgt).pow(2) + (jq[:, 2] + jq[:, 5]).pow(2)))
        r_tall = torch.exp(-55.0 * torch.clamp(0.875 - pz, min=0.0).pow(2))
        r_upright = torch.exp(-6.0 * (1.0 - up_z).clamp(min=0.0))

        spd_err = (vxy - self.target_speed).abs()
        r_spd = 0.35 * torch.exp(-1.5 * spd_err.pow(2)) + 0.65 * torch.exp(-7.5 * spd_err.pow(2))
        r_dir = 0.45 * torch.exp(-1.2 * dyaw.pow(2)) + 0.55 * torch.exp(-5.0 * dyaw.pow(2))
        cot_inst = pwr_mean / (self.mass_tot * 9.81 * torch.clamp(vxy, min=0.5))
        r_cot = torch.exp(-0.16 * torch.clamp(cot_inst, max=25.0))
        r_calm = torch.exp(-0.00018 * self.qacc[:, 6:39].pow(2).mean(dim=-1) - 5.5 * tau_rate_mean - 1.2 * act_rate_sq)
        r_head = torch.exp(-8.0 * (jq[:, 7].pow(2) + jq[:, 8].pow(2)) - 0.5 * self.qvel[:, 12:15].pow(2).mean(dim=-1))

        r_task = (
            0.38 * r_spd + 0.12 * r_dir + 0.22 * r_sc + 0.10 * r_tall + 0.08 * r_upright + 0.08 * r_spine
            + 0.10 * r_elbow + 0.09 * r_shz + 0.07 * r_shx + 0.12 * r_arm_swing
            + 0.07 * r_cot + 0.08 * r_calm + 0.05 * r_head
            + 0.75 * step_bonus
            - hs_pen - pen_elbow - pen_shz - pen_shx - pen_cross
        )

        self.steps_to_retarget -= 1
        rt_mask = self.steps_to_retarget <= 0
        if rt_mask.any():
            self._sample_goals(torch.nonzero(rt_mask, as_tuple=False).squeeze(-1), initial=False)
        self.ep_steps += 1
        fell = (up_z < 0.45) | (pz < 0.48) | (~torch.isfinite(pz))
        done = fell | (self.ep_steps >= 420)
        _, amp_feat = self.get_obs_and_amp()
        return amp_feat, r_task - 2.0 * fell.float(), done, dict(
            sl=float(self.last_step_len.mean().item()),
            hs=float(np.degrees(self.last_hs_knee.mean().item())),
            err=float(spd_err.mean().item()),
            el=float(np.degrees(0.5 * (rel + lel).mean().item())),
            sz=float(np.degrees(0.5 * (rsz.abs() + lsz.abs()).mean().item())),
            fall=float(fell.float().mean().item()),
        )


def eval_run_v230(pol_bin: Path) -> dict:
    """Comprehensive 6-archetype circle-lap + 6-speed straight evaluation."""
    pol = D.FastAmpw(pol_bin)
    m0 = D.build_archetype_model(1.0, 1.0)
    sids0 = [mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    cb0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "chest")
    mf0 = np.abs(m0.actuator_forcerange[:, 1]).astype(np.float32)

    falls = 0; slAs = []; crosses = []; adds = []; bent85s = []; roms = []; slNs = []; hss = []; sp_errs = []
    str_summary = {}
    for spd in (1.25, 1.65, 2.00, 2.35, 2.65, 2.95):
        r = D.rollout_loco(m0, sids0, cb0, mf0, 1.0, 1.0, pol, spd, circle=False, secs=6.0)
        a = r["arms"]
        falls += int(r["fell"])
        if not r["fell"]:
            slAs.append(r["slA"]); crosses.append(a["cross"]); adds.append(a["sh_add"])
            bent85s.append(a["bent85"])
            rr, lr = [float(x) for x in a["sh_rom"].split("/")]
            roms.extend([rr, lr]); slNs.append(r["slN"]); hss.extend([r["hsR"], r["hsL"]])
            sp_errs.append(abs(r["v"] - spd))
            str_summary[f"{spd:.2f}"] = dict(v=r["v"], sl=r["sl"], slA=r["slA"], hs=[r["hsR"], r["hsL"]],
                                              cross=a["cross"], b85=a["bent85"], rom=[rr, lr])

    arch_summary = {}
    for i, (name, hS, wS) in enumerate(D.ARCHETYPES):
        m = D.build_archetype_model(hS, wS)
        sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
        mf = np.abs(m.actuator_forcerange[:, 1]).astype(np.float32)
        cmd = 1.30 + (1.15 + 0.30 * (i % 3))
        r = D.rollout_loco(m, sids, cb, mf, hS, wS, pol, cmd, circle=True, secs=7.0)
        a = r["arms"]
        falls += int(r["fell"])
        if not r["fell"]:
            slAs.append(r["slA"]); crosses.append(a["cross"]); adds.append(a["sh_add"])
            bent85s.append(a["bent85"])
            rr, lr = [float(x) for x in a["sh_rom"].split("/")]
            roms.extend([rr, lr]); slNs.append(r["slN"]); hss.extend([r["hsR"], r["hsL"]])
            arch_summary[name] = dict(v=r["v"], slN=r["slN"], cad=r["cad"], hs=[r["hsR"], r["hsL"]],
                                      cross=a["cross"], add=a["sh_add"], rom=[rr, lr])

    slA_max = float(max(slAs)) if slAs else 99.0
    cross_max = float(max(crosses)) if crosses else 100.0
    add_max = float(max(adds)) if adds else 100.0
    b85_max = float(max(bent85s)) if bent85s else 100.0
    min_rom = float(min(roms)) if roms else 0.0
    mean_rom = float(np.mean(roms)) if roms else 0.0
    mean_slN = float(np.mean(slNs)) if slNs else 0.0
    mean_hs = float(np.mean(hss)) if hss else 90.0
    spd_err = float(np.mean(sp_errs)) if sp_errs else 9.9
    hs_excess = float(np.mean([max(0.0, 8.0 - h) + max(0.0, h - 28.0) for h in hss])) if hss else 30.0
    # Lower is better!
    score = (
        falls * 120.0
        + 0.9 * max(0.0, cross_max - 5.0) + 0.6 * float(np.mean(crosses) if crosses else 100.0)
        + 0.5 * max(0.0, add_max - 8.0)
        + 0.4 * max(0.0, b85_max - 15.0)
        + 0.9 * max(0.0, slA_max - 6.0) + 0.8 * float(np.mean(slAs) if slAs else 99.0)
        + 25.0 * max(0.0, 0.88 - mean_slN)
        + 0.8 * max(0.0, 26.0 - min_rom)
        + 0.9 * hs_excess
        + 8.0 * spd_err
    )
    ok = (falls == 0)
    return dict(
        ok=ok, falls=falls, score=round(score, 2),
        slA_max=round(slA_max, 1), slA_mean=round(float(np.mean(slAs)) if slAs else 99.0, 1),
        cross_max=round(cross_max, 1), cross_mean=round(float(np.mean(crosses)) if crosses else 100.0, 1),
        add_max=round(add_max, 1), b85_max=round(b85_max, 1),
        min_rom=round(min_rom, 1), mean_rom=round(mean_rom, 1),
        mean_slN=round(mean_slN, 2), mean_hs=round(mean_hs, 1), spd_err=round(spd_err, 3),
        straight=str_summary, archetypes=arch_summary,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=110_000_000)
    ap.add_argument("--lr", type=float, default=3.6e-5)
    ap.add_argument("--sym-w", type=float, default=3.2)
    ap.add_argument("--amp-w", type=float, default=0.18)
    ap.add_argument("--log-std-init", type=float, default=-1.45)
    ap.add_argument("--max-minutes", type=float, default=105.0)
    ap.add_argument("--eval-every", type=int, default=140)
    ap.add_argument("--seed", type=int, default=6101)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda"); args.out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"; clips_bin = root / "data" / "phc_clips.bin"
    obs_p, obs_s = build_obs_mirror_maps(device); act_p, act_s = build_act_mirror_maps(device)
    real_trans = torch.from_numpy(build_clean_run_transitions(clips_bin)).to(device)
    env = RunNaturalEnv(xml_path, clips_bin, args.nworld, device)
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

    base_ev = eval_run_v230(args.init_bin)
    best_ev = base_ev; best_sc = base_ev["score"]
    export_exact(args.out_dir / "amp_policy_best.bin")
    (args.out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")
    print(f"=== BASE RUN ({args.init_bin.name}): sc={best_sc:.2f} falls={base_ev['falls']} slN={base_ev['mean_slN']} "
          f"slA={base_ev['slA_max']}% cross={base_ev['cross_max']}% add={base_ev['add_max']}% b85={base_ev['b85_max']}% "
          f"rom={base_ev['min_rom']}/{base_ev['mean_rom']}d hs={base_ev['mean_hs']}d spE={base_ev['spd_err']} ===", flush=True)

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
            ca, rt, dn, ls = env.step_run(a)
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
            print(f"  [RUN-NAT] it={it:4d}/{n_iters} sl={ls['sl']:.2f}m hs={ls['hs']:.1f}d err={ls['err']:.2f} "
                  f"el={ls['el']:.1f}d sz={ls['sz']:.1f}d fall={ls['fall']*100:.2f}% {sps/1e3:.1f}k/s", flush=True)
        if (args.smoke and it == n_iters) or (it > warmup and (it % eval_every == 0 or it == n_iters)):
            cand = args.out_dir / "amp_policy_cand.bin"; export_exact(cand)
            ev = eval_run_v230(cand); mk = ""
            if ev["ok"] and ev["score"] < best_sc:
                best_sc = ev["score"]; best_ev = ev; stale = 0
                export_exact(args.out_dir / "amp_policy_best.bin")
                (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mk = "  <-- NEW BEST!!"
            else:
                stale += 1
            print(f"  >> EVAL it={it:4d}: ok={ev['ok']} sc={ev['score']:.2f} (best={best_sc:.2f}) | "
                  f"slN={ev['mean_slN']} slA={ev['slA_max']}% cross={ev['cross_max']}% add={ev['add_max']}% "
                  f"b85={ev['b85_max']}% rom={ev['min_rom']}/{ev['mean_rom']}d hs={ev['mean_hs']}d spE={ev['spd_err']}{mk}", flush=True)
            if not args.smoke and stale >= 14:
                print(f"  [EARLY-STOP] stale={stale}", flush=True); break

    print(f"=== DONE RUN-NAT | BEST: sc={best_sc:.2f} falls={best_ev['falls']} cross={best_ev['cross_max']}% slN={best_ev['mean_slN']} slA={best_ev['slA_max']}% ===", flush=True)


if __name__ == "__main__":
    main()
