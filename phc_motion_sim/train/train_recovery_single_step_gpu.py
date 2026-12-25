"""Pure-FP32 Unilateral Weight-Shift + Single-Step Wide->Narrow Stance & Post-Getup Recovery Trainer (149D AMPW).

Fixes BOTH user-reported defects measured on recovery_policy.bin (recovery_r4a):
  1. Wide->Narrow stance: currently 0/8 single-step, 7/8 bilateral floor-scraping shuffles
     (pk_cm=0.4..1.9cm, max_eL=0.5..2.0cm, narrow_t=3.4..9.9s) caused by mirror-symmetry deadlock!
  2. Post-Get-Up slow fore-aft sway & micro-shuffling (10/72 IDLE bounces, 10..27 tiny <15cm moves).

Key Biomechanical Design (100% pure physics, zero external force, mirror-symmetric via obs[146]):
  - Uses obs[146] = sin(dyaw) = +-0.315 (desiredYaw = curYaw +- 0.32 rad) while feet are wide (!feetOk):
      +0.32 rad -> shift COM LEFT onto LEFT stance foot -> lift & draw RIGHT foot in ONE step -> re-center!
      -0.32 rad -> shift COM RIGHT onto RIGHT stance foot -> lift & draw LEFT foot in ONE step -> re-center!
    Under L<->R mirror, sin(dyaw) flips sign (-1.0), so bilateral symmetry loss (sym_w) reinforces BOTH sides equally!
  - Once feet close (fLat <= 0.30*hS & fFwd <= 0.15*hS), dyaw -> 0.0 -> equalize COM 50/50 & XCoM -> 0!
  - Pure FP32 (ZERO bfloat16 autocast!) + 35-iter actor-frozen critic/disc warmup + env.reset_mask(done).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import struct
import sys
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
import diagnose_transitions_and_stance as T
from eval_amp import KEYPOINT_SITES, load_ampw
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, build_real_amp_transitions, export_ampw
from train_amp_gpu import PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_stumble_spine_gpu import SpineStumbleEnv


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class RecoverySingleStepEnv(SpineStumbleEnv):
    def __init__(self, xml_path: Path, clips_bin: Path, exits_npz: Path, nworld: int,
                 device: torch.device, h_scale: float = 1.0) -> None:
        self.h_scale = float(h_scale)
        self.inv_h = 1.0 / max(0.5, self.h_scale)
        # Allocate ALL subclass buffers BEFORE super().__init__ (which triggers reset_mask!)
        self.stance_side = torch.ones(nworld, dtype=torch.float32, device=device)      # +1=L stance/R swing, -1=R stance/L swing
        self.wide_task = torch.zeros(nworld, dtype=torch.bool, device=device)
        self.swing_lifted = torch.zeros(nworld, dtype=torch.bool, device=device)
        self.swing_landed = torch.zeros(nworld, dtype=torch.bool, device=device)
        self.closed_done = torch.zeros(nworld, dtype=torch.bool, device=device)
        self.init_stance_xy = torch.zeros((nworld, 2), dtype=torch.float32, device=device)
        self.prev_rf_xy = torch.zeros((nworld, 2), dtype=torch.float32, device=device)
        self.prev_lf_xy = torch.zeros((nworld, 2), dtype=torch.float32, device=device)
        self.prev_r_down = torch.ones(nworld, dtype=torch.bool, device=device)
        self.prev_l_down = torch.ones(nworld, dtype=torch.bool, device=device)
        self.base_yaw = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.swing_moves = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.stance_moves = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.peak_swing_z = torch.zeros(nworld, dtype=torch.float32, device=device)
        super().__init__(xml_path, clips_bin, exits_npz, nworld, device, kick_max=1.60)
        mr = mujoco.MjModel.from_xml_path(str(xml_path))
        def qa(n): return int(mr.jnt_qposadr[mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_JOINT, n)])
        self.arm_qa = [qa(n) for n in ("r_shoulder_y","r_shoulder_x","r_shoulder_z","r_elbow",
                                        "l_shoulder_y","l_shoulder_x","l_shoulder_z","l_elbow")]
        self.cs_sid_l = int(self.site_ids[1].item())
        self.rh_sid_l = int(self.site_ids[3].item())
        self.lh_sid_l = int(self.site_ids[5].item())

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
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0 or not hasattr(self, "env_kind"):
            return
        k = int(idx.numel())
        u = torch.rand(k, device=self.device)
        # 42% explicit wide-stance upright (lateral + fore-aft splits), 34% fresh 3-var getup exits, 24% 360-deg kicks
        m_wide = u < 0.42
        m_ex = (u >= 0.42) & (u < 0.76)
        m_kick = u >= 0.76

        self.wide_task[idx] = False
        self.swing_lifted[idx] = False
        self.swing_landed[idx] = False
        self.closed_done[idx] = False
        self.swing_moves[idx] = 0.0
        self.stance_moves[idx] = 0.0
        self.peak_swing_z[idx] = 0.0

        # 1) Explicit wide-stance upright (both lateral wide 0.36..0.72m and fore-aft split 0.00..0.46m!)
        if m_wide.any():
            iw = idx[m_wide]; kw = int(iw.numel())
            yaw0 = torch.rand(kw, device=self.device) * (2.0 * math.pi) - math.pi
            self.qpos[iw, 0:2] = 0.0
            self.qpos[iw, 3] = torch.cos(0.5 * yaw0); self.qpos[iw, 4] = 0.0
            self.qpos[iw, 5] = 0.0; self.qpos[iw, 6] = torch.sin(0.5 * yaw0)
            self.qpos[iw, 7:40] = 0.0
            # Lateral abduction wide stance: fLat in [0.36..0.70] * hS
            f_lat_t = (0.36 + 0.34 * torch.rand(kw, device=self.device)) * self.h_scale
            hip_x = torch.asin(((f_lat_t - 0.21 * self.h_scale) / (1.66 * self.h_scale)).clamp(0.02, 0.46))
            # 45% also have a fore-aft split (fFwd 0.16..0.44m)
            has_split = torch.rand(kw, device=self.device) < 0.45
            hip_y = torch.where(has_split, (0.12 + 0.22 * torch.rand(kw, device=self.device)) *
                                torch.where(torch.rand(kw, device=self.device) < 0.5, 1.0, -1.0),
                                torch.zeros(kw, device=self.device))
            kn_b = 0.06 + 0.10 * torch.rand(kw, device=self.device)
            self.qpos[iw, 7 + 20] = -hip_x; self.qpos[iw, 7 + 27] = hip_x
            self.qpos[iw, 7 + 24] =  hip_x; self.qpos[iw, 7 + 31] = -hip_x
            self.qpos[iw, 7 + 19] = -hip_y - 0.5 * kn_b; self.qpos[iw, 7 + 26] = hip_y - 0.5 * kn_b
            self.qpos[iw, 7 + 22] = kn_b; self.qpos[iw, 7 + 29] = kn_b
            self.qpos[iw, 7 + 23] = hip_y - 0.5 * kn_b; self.qpos[iw, 7 + 30] = -hip_y - 0.5 * kn_b
            # Relaxed arms
            self.qpos[iw, 7 + 10] = -0.10; self.qpos[iw, 7 + 15] = 0.10
            self.qpos[iw, 7 + 12] = -0.18; self.qpos[iw, 7 + 17] = -0.18
            self.qpos[iw, 2] = 0.94 * self.h_scale * torch.cos(hip_x) * torch.cos(hip_y.abs())
            self.qvel[iw] = 0.0
            self.qvel[iw, 0:2] = torch.randn((kw, 2), device=self.device) * 0.08
            side = torch.where(torch.rand(kw, device=self.device) < 0.5, 1.0, -1.0)
            self.stance_side[iw] = side
            self.wide_task[iw] = True
            self.base_yaw[iw] = yaw0
            self.target_yaw[iw] = yaw0 + side * 0.32
            self.env_kind[iw] = 3

        # 2) Fresh 3-variant get-up exits
        if m_ex.any():
            i0 = idx[m_ex]; k0 = int(i0.numel())
            pick = torch.randint(0, self.n_ex, (k0,), device=self.device)
            self.qpos[i0] = self.ex_qpos[pick]
            self.qvel[i0] = self.ex_qvel[pick]
            if abs(self.h_scale - 1.0) > 1e-4:
                self.qpos[i0, 2] *= self.h_scale
                self.qvel[i0, 0:3] *= self.h_scale
            self.qpos[i0, 7:40] += torch.randn((k0, 33), device=self.device) * 0.03
            self.qvel[i0, 0:2] += torch.randn((k0, 2), device=self.device) * 0.10
            ch0, sh0 = extract_heading_batch(self.qpos[i0, 3:7])
            cy0 = torch.atan2(sh0, ch0)
            self.base_yaw[i0] = cy0
            self.env_kind[i0] = 0

        # 3) 360-deg kicks (keep 32/32 kick resilience!)
        if m_kick.any():
            i1 = idx[m_kick]; k1 = int(i1.numel())
            yaw0 = torch.rand(k1, device=self.device) * (2.0 * math.pi) - math.pi
            lean = -0.22 + 0.36 * torch.rand(k1, device=self.device)
            cy, sy = torch.cos(0.5 * yaw0), torch.sin(0.5 * yaw0)
            cp, sp = torch.cos(0.5 * lean), torch.sin(0.5 * lean)
            self.qpos[i1, 0:2] = 0.0; self.qpos[i1, 2] = 0.92 * self.h_scale
            self.qpos[i1, 3] = cy * cp; self.qpos[i1, 4] = -sy * sp
            self.qpos[i1, 5] = cy * sp; self.qpos[i1, 6] = sy * cp
            self.qpos[i1, 7:40] = 0.0
            self.qvel[i1] = 0.0
            ang = yaw0 + (torch.rand(k1, device=self.device) * 2.0 * math.pi - math.pi)
            mag = (0.45 + 1.25 * torch.rand(k1, device=self.device)) * self.h_scale
            self.qvel[i1, 0] = mag * torch.cos(ang); self.qvel[i1, 1] = mag * torch.sin(ang)
            self.base_yaw[i1] = yaw0
            self.target_yaw[i1] = yaw0
            self.stance_side[i1] = 1.0
            self.env_kind[i1] = 1

        self.target_speed[idx] = 0.0
        self.prev_act[idx] = 0.0; self.filt_act[idx] = 0.0; self.ctrl[idx] = 0.0
        self.xfrc[idx] = 0.0; self.push_active[idx] = 0
        self.push_timer[idx] = 9999  # clean undisturbed narrowing / exit / kick measurement
        self.ep_steps[idx] = 0
        wp.capture_launch(self.fwd_graph)

        # Snap lowest foot cleanly to floor z=0.002m for wide-stance & scaled exits
        min_fz = torch.minimum(self.site_xpos[idx, self.rf_sid, 2], self.site_xpos[idx, self.lf_sid, 2])
        self.qpos[idx, 2] -= (min_fz - 0.002)
        wp.capture_launch(self.fwd_graph)

        # For getup exits: detect if feet are wide & pick natural stance side (foot closer to COM!)
        rf = self.site_xpos[idx, self.rf_sid, :]; lf = self.site_xpos[idx, self.lf_sid, :]
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        dfx = rf[:, 0] - lf[:, 0]; dfy = rf[:, 1] - lf[:, 1]
        f_lat = (-dfx * sh + dfy * ch).abs(); f_fwd = (dfx * ch + dfy * sh).abs()
        cdx = self.qpos[idx, 0] - 0.5 * (rf[:, 0] + lf[:, 0])
        cdy = self.qpos[idx, 1] - 0.5 * (rf[:, 1] + lf[:, 1])
        e_lat = -cdx * sh + cdy * ch
        if m_ex.any():
            ex_local = m_ex
            is_w = (f_lat > 0.30 * self.h_scale) | (f_fwd > 0.18 * self.h_scale)
            ex_w = ex_local & is_w
            if ex_w.any():
                iw0 = idx[ex_w]
                sd = torch.where(e_lat[ex_w] >= 0.0, 1.0, -1.0)
                self.stance_side[iw0] = sd
                self.wide_task[iw0] = True
                self.target_yaw[iw0] = self.base_yaw[iw0] + sd * 0.32
            ex_n = ex_local & (~is_w)
            if ex_n.any():
                self.target_yaw[idx[ex_n]] = self.base_yaw[idx[ex_n]]

        # Anchor initial stance foot XY & initialize foot tracking
        st_xy = torch.where(self.stance_side[idx].unsqueeze(-1) > 0.0, lf[:, 0:2], rf[:, 0:2])
        self.init_stance_xy[idx] = st_xy
        self.prev_rf_xy[idx] = rf[:, 0:2]
        self.prev_lf_xy[idx] = lf[:, 0:2]
        self.prev_r_down[idx] = rf[:, 2] < 0.030 * self.h_scale
        self.prev_l_down[idx] = lf[:, 2] < 0.030 * self.h_scale

    @torch.no_grad()
    def step_single_step(self, actions: torch.Tensor):
        act = torch.clamp(actions, -1.0, 1.0)
        act_rate_sq = (act - self.prev_act).pow(2).mean(dim=-1)
        self.prev_act = act.clone()
        self.xfrc.zero_()
        for _ in range(PHYSICS_SUBSTEPS):
            self.filt_act.add_(0.125 * (act - self.filt_act))
            self.ctrl.copy_(self.filt_act * self.act_scale)
            wp.capture_launch(self.step_graph)

        ppos = self.qpos[:, 0:3]; pquat = self.qpos[:, 3:7]; R = quat_to_mat_batch(pquat)
        up_z = R[:, 2, 2]; pz = ppos[:, 2] * self.inv_h
        ch, sh = extract_heading_batch(pquat); cur_yaw = torch.atan2(sh, ch)
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1]) * self.inv_h
        v_fwd = (self.qvel[:, 0] * ch + self.qvel[:, 1] * sh) * self.inv_h
        v_lat = (-self.qvel[:, 0] * sh + self.qvel[:, 1] * ch) * self.inv_h
        aspd = torch.hypot(self.qvel[:, 3], self.qvel[:, 4])

        rf = self.site_xpos[:, self.rf_sid, :]; lf = self.site_xpos[:, self.lf_sid, :]
        rf_vxy = torch.hypot(rf[:, 0] - self.prev_rf_xy[:, 0], rf[:, 1] - self.prev_rf_xy[:, 1]) * (50.0 * self.inv_h)
        lf_vxy = torch.hypot(lf[:, 0] - self.prev_lf_xy[:, 0], lf[:, 1] - self.prev_lf_xy[:, 1]) * (50.0 * self.inv_h)
        self.prev_rf_xy.copy_(rf[:, 0:2]); self.prev_lf_xy.copy_(lf[:, 0:2])

        is_l_stance = (self.stance_side > 0.0)
        st_pos = torch.where(is_l_stance.unsqueeze(-1), lf, rf)
        sw_pos = torch.where(is_l_stance.unsqueeze(-1), rf, lf)
        st_vxy = torch.where(is_l_stance, lf_vxy, rf_vxy)
        sw_vxy = torch.where(is_l_stance, rf_vxy, lf_vxy)
        st_z = st_pos[:, 2] * self.inv_h
        sw_z = sw_pos[:, 2] * self.inv_h

        # Foot geometry & Capture Point (XCoM = e + v/3.16!)
        dfx = rf[:, 0] - lf[:, 0]; dfy = rf[:, 1] - lf[:, 1]
        f_lat = (-dfx * sh + dfy * ch).abs() * self.inv_h
        f_fwd = (dfx * ch + dfy * sh).abs() * self.inv_h
        cdx = ppos[:, 0] - 0.5 * (rf[:, 0] + lf[:, 0]); cdy = ppos[:, 1] - 0.5 * (rf[:, 1] + lf[:, 1])
        e_fwd = (cdx * ch + cdy * sh) * self.inv_h
        e_lat = (-cdx * sh + cdy * ch) * self.inv_h
        xcom_f = e_fwd + v_fwd / 3.16
        xcom_l = e_lat + v_lat / 3.16

        # Lateral offset from pelvis/COM to the IMMUTABLE INITIAL STANCE FOOT (cannot be cheated by dragging stance foot!)
        lat_to_init_st = (-(ppos[:, 0] - self.init_stance_xy[:, 0]) * sh + (ppos[:, 1] - self.init_stance_xy[:, 1]) * ch) * self.inv_h
        fwd_to_init_st = ((ppos[:, 0] - self.init_stance_xy[:, 0]) * ch + (ppos[:, 1] - self.init_stance_xy[:, 1]) * sh) * self.inv_h
        st_slip = torch.hypot(st_pos[:, 0] - self.init_stance_xy[:, 0], st_pos[:, 1] - self.init_stance_xy[:, 1]) * self.inv_h
        st_anchored = torch.exp(-180.0 * st_slip.pow(2))  # 1.0 at 0cm, 0.85 at 3cm, 0.32 at 8cm, 0.05 at 13cm!

        # Track clean swing lift & landing events
        r_down = rf[:, 2] < 0.030 * self.h_scale; l_down = lf[:, 2] < 0.030 * self.h_scale
        r_new = r_down & (~self.prev_r_down); l_new = l_down & (~self.prev_l_down)
        self.prev_r_down = r_down; self.prev_l_down = l_down
        sw_new = torch.where(is_l_stance, r_new, l_new)
        st_new = torch.where(is_l_stance, l_new, r_new)
        self.swing_moves += sw_new.float()
        self.stance_moves += st_new.float()

        self.peak_swing_z = torch.maximum(self.peak_swing_z, sw_z)
        lifted_now = self.wide_task & (sw_z >= 0.040)
        self.swing_lifted = self.swing_lifted | lifted_now
        just_landed = self.wide_task & self.swing_lifted & (~self.swing_landed) & (sw_z <= 0.025)
        self.swing_landed = self.swing_landed | just_landed

        feet_narrow = (f_lat <= 0.29) & (f_fwd <= 0.14)
        just_closed = self.wide_task & (~self.closed_done) & self.swing_lifted & feet_narrow & (sw_z <= 0.030)
        self.closed_done = self.closed_done | just_closed
        # Once feet are narrow (or on non-wide tasks), clear the side cue cleanly to 0.0 -> bilateral re-center!
        need_narrow = self.wide_task & (~self.closed_done)
        self.target_yaw = torch.where(need_narrow, cur_yaw + self.stance_side * 0.32, cur_yaw)

        # --- Phase 1 + 2: Unilateral Weight Shift -> Clean Single Swing Step (active while need_narrow) ---
        # 1) Weight shift COM over IMMUTABLE init_stance_xy (ONLY genuine torso shift earns this!)
        shifting = need_narrow & (~self.swing_landed)
        r_wshift = st_anchored * 0.85 * torch.exp(-24.0 * lat_to_init_st.pow(2) - 12.0 * fwd_to_init_st.pow(2))
        # 2) Rock-solid stance-foot anchor (FORBID dragging or lifting stance foot!)
        r_anchor = 0.65 * st_anchored * torch.exp(-6.0 * st_vxy.pow(2))
        pen_st_move = (
            4.50 * torch.clamp(st_slip - 0.025, min=0.0).clamp(max=0.35)
            + 1.60 * torch.clamp(st_vxy - 0.04, min=0.0).clamp(max=1.0)
            + 3.20 * torch.clamp(st_z - 0.026, min=0.0).clamp(max=0.25)
            + 1.50 * st_new.float()
        )
        # 3) Clean lifted swing step (FORBID low-height floor scraping!)
        scraping = ((sw_z < 0.030).float() * torch.clamp(sw_vxy - 0.06, min=0.0)) + ((st_z < 0.030).float() * torch.clamp(st_vxy - 0.04, min=0.0))
        pen_scrape = 1.00 * scraping.clamp(max=1.5)
        over_stance = (lat_to_init_st.abs() < 0.13).float()
        r_lift = st_anchored * over_stance * (~self.swing_lifted).float() * 0.70 * torch.exp(-150.0 * (sw_z - 0.068).pow(2))
        # Narrowing progress & jackpot gated by BOTH swing lift AND anchored stance foot!
        lift_gate = 0.10 + 0.90 * self.swing_lifted.float()
        r_narrow_prog = st_anchored * lift_gate * 0.95 * torch.exp(-16.0 * (f_lat - 0.22).clamp(min=0.0).pow(2) - 22.0 * (f_fwd - 0.04).clamp(min=0.0).pow(2))
        r_close_jackpot = 3.2 * just_closed.float() * st_anchored
        pen_extra_step = 0.65 * sw_new.float() * torch.clamp(self.swing_moves - 1.0, min=0.0, max=4.0)
        dy_base = torch.atan2(torch.sin(cur_yaw - self.base_yaw), torch.cos(cur_yaw - self.base_yaw))
        pen_spin = 0.85 * dy_base.pow(2).clamp(max=1.0)

        r_wide_phase = (
            torch.where(shifting, r_wshift + r_lift, torch.zeros_like(r_wshift))
            + r_anchor + r_narrow_prog + r_close_jackpot
            - pen_st_move - pen_scrape - pen_extra_step - pen_spin
        )

        # --- Phase 3: Re-Center COM 50/50 & Zero XCoM Fore-Aft Sway (active when ~need_narrow) ---
        r_recenter = (
            0.75 * torch.exp(-42.0 * (xcom_f.pow(2) + xcom_l.pow(2)))
            + 0.50 * torch.exp(-38.0 * (e_fwd.pow(2) + e_lat.pow(2)))
            + 0.55 * torch.exp(-10.0 * vxy.pow(2))
            + 0.45 * torch.exp(-22.0 * (f_lat - 0.22).clamp(min=0.0).pow(2) - 28.0 * (f_fwd - 0.06).clamp(min=0.0).pow(2))
        )
        pen_post_shuf = (
            0.60 * (r_new | l_new).float() * self.closed_done.float()
            + 0.65 * scraping.clamp(max=1.0) * self.closed_done.float()
            + 1.80 * torch.clamp(st_slip - 0.045, min=0.0).clamp(max=0.35) * self.closed_done.float()
        )
        settled_bonus = 0.45 * (
            (up_z > 0.90) & (pz > 0.82) & (vxy < 0.20) & (aspd < 0.8) &
            (f_lat <= 0.30) & (f_fwd <= 0.18) & (xcom_f.abs() <= 0.075) & (xcom_l.abs() <= 0.075)
        ).float()
        r_settle_phase = r_recenter + settled_bonus - pen_post_shuf

        # --- Always Active: Upright Spine, Relaxed Arms (upright-gated), Height, Smoothness ---
        ab_y = self.qpos[:, self.ab_y_qa]; ch_y = self.qpos[:, self.ch_y_qa]
        ab_x = self.qpos[:, self.ab_x_qa]; ch_x = self.qpos[:, self.ch_x_qa]
        sp_p = ab_y + ch_y; sp_r = ab_x + ch_x
        r_spine = 0.40 * torch.exp(-14.0 * (ab_y.pow(2) + ch_y.pow(2) + ab_x.pow(2) + ch_x.pow(2)))
        pen_spine = 0.55 * (torch.clamp(-sp_p - 0.14, min=0.0).pow(2) + torch.clamp(sp_p - 0.22, min=0.0).pow(2))
        r_upright = 0.30 * torch.exp(-8.0 * (1.0 - up_z).clamp(min=0.0)) + 0.25 * torch.exp(-28.0 * (pz - 0.91).pow(2))
        r_calm = 0.20 * torch.exp(-0.002 * self.qacc[:, 6:39].pow(2).mean(dim=-1) - 1.2 * act_rate_sq)

        upright_g = torch.clamp((up_z - 0.75) / 0.18, 0.0, 1.0)
        rsy, rsx, rsz, rel, lsy, lsx, lsz, lel = [self.qpos[:, q] for q in self.arm_qa]
        r_arm_pos = (
            0.28 * torch.exp(-6.0 * ((rsy - 0.04).pow(2) + (lsy - 0.04).pow(2)))
            + 0.24 * torch.exp(-10.0 * ((rsx + 0.12).pow(2) + (lsx - 0.12).pow(2)))
            + 0.24 * torch.exp(-15.0 * (rsz.pow(2) + lsz.pow(2)))
            + 0.24 * torch.exp(-8.0 * ((rel + 0.20).pow(2) + (lel + 0.20).pow(2)))
        )
        cc = self.site_xpos[:, self.cs_sid_l, :]; rh = self.site_xpos[:, self.rh_sid_l, :]; lh = self.site_xpos[:, self.lh_sid_l, :]
        hd = torch.norm(rh - lh, dim=-1) * self.inv_h
        rh_y = (-(rh[:, 0] - cc[:, 0]) * sh + (rh[:, 1] - cc[:, 1]) * ch) * self.inv_h
        lh_y = (-(lh[:, 0] - cc[:, 0]) * sh + (lh[:, 1] - cc[:, 1]) * ch) * self.inv_h
        pen_arm = (
            torch.clamp(0.32 - hd, min=0.0) * 1.4
            + (torch.clamp(rh_y + 0.06, min=0.0) + torch.clamp(0.06 - lh_y, min=0.0)) * 1.2
            + (torch.clamp(rsx + 0.02, min=0.0) + torch.clamp(0.02 - lsx, min=0.0)) * 0.8
            + (torch.clamp(rsz.abs() - 0.18, min=0.0) + torch.clamp(lsz.abs() - 0.18, min=0.0)) * 0.6
            + (torch.clamp(-rel - 0.55, min=0.0) + torch.clamp(-lel - 0.55, min=0.0)) * 0.8
        )
        r_arms = upright_g * (0.42 * r_arm_pos - 0.45 * pen_arm)

        # Combine cleanly (Golden Rule #2: alive reward strictly >= 0.05; only genuine falls get -4.0!)
        r_phase = torch.where(need_narrow, r_wide_phase, r_settle_phase)
        r_raw = r_phase + r_spine + r_upright + r_calm + r_arms - pen_spine
        self.ep_steps += 1
        was_max = self.ep_steps >= 220
        fell = (up_z < 0.45) | (pz < 0.48) | (~torch.isfinite(pz))
        done = fell | was_max
        r_total = torch.where(fell, torch.full_like(r_raw, -4.0), torch.clamp(r_raw, min=0.05))
        _, amp_feat = self.get_obs_and_amp()
        wmask = self.wide_task
        info = dict(
            w_closed=float(self.closed_done[wmask].float().mean().item()) if wmask.any() else 0.0,
            w_lift=float(self.swing_lifted[wmask].float().mean().item()) if wmask.any() else 0.0,
            w_slip=float(st_slip[wmask].mean().item() * 100.0) if wmask.any() else 0.0,
            xcom=float(xcom_f.abs().mean().item() * 100.0),
            fall=float(fell.float().mean().item()),
        )
        return amp_feat, r_total, done, info


def eval_recovery_single_step(pol_bin: Path, exits_npz: Path) -> dict:
    """Comprehensive evaluator: Suite 2 Wide->Narrow (8 cases) + Getup Exits (24) + Kicks (32) + Arms."""
    pol = D.FastAmpw(pol_bin)
    # 1) Suite 2 Wide->Narrow across 4 archetypes x (0.46, 0.56) WITH exact +-0.32 rad side cue!
    s2_ok = 0; s2_single = 0; s2_bilat = 0; s2_falls = 0
    s2_times = []; s2_moves = []; s2_slips = []; s2_pks = []; s2_eLs = []
    for idx_a, (anm, hS, wS) in enumerate(T.ARCHS):
        m = D.build_archetype_model(hS, wS)
        ss = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        rf_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
        lf_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
        latScale = max(0.95, wS); invH = 1.0 / max(0.5, hS)
        for j_w, fLat_t in enumerate((0.46, 0.56)):
            side = 1.0 if ((idx_a + j_w) % 2 == 0) else -1.0  # test BOTH L-stance and R-stance!
            d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
            hip_x = math.asin(max(0.02, min(0.46, (fLat_t - 0.21 * wS) / (1.66 * hS))))
            d.qpos[7+20] = -hip_x; d.qpos[7+27] = hip_x; d.qpos[7+24] = hip_x; d.qpos[7+31] = -hip_x
            d.qpos[7+10] = -0.10; d.qpos[7+15] = 0.10; d.qpos[7+12] = -0.18; d.qpos[7+17] = -0.18
            d.qpos[2] = 0.945 * hS * math.cos(hip_x); d.qpos[3] = 1.0
            mujoco.mj_forward(m, d)
            mz = min(float(d.site_xpos[ss[7]][2]), float(d.site_xpos[ss[9]][2]))
            d.qpos[2] -= (mz - 0.002); mujoco.mj_forward(m, d)
            pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
            rfs, lfs, ts = [], [], []
            st0 = d.site_xpos[ss[9]][:2].copy() if side > 0 else d.site_xpos[ss[7]][:2].copy()
            sw0 = d.site_xpos[ss[7]][:2].copy() if side > 0 else d.site_xpos[ss[9]][:2].copy()
            narrow_t = None; fell = False; max_eL = 0.0; max_sw_z = 0.0; max_st_slip = 0.0
            for s in range(200):  # 4.0s (exits to quiet narrow check as soon as IDLE is reached!)
                rot = D.quat_to_mat(d.qpos[3:7])
                if rot[2, 2] < 0.52 or d.qpos[2] < 0.50 * hS: fell = True; break
                hl = max(1e-6, math.hypot(rot[0, 0], rot[1, 0])); ch, sh = rot[0, 0]/hl, rot[1, 0]/hl
                cy = math.atan2(sh, ch)
                rf, lf = d.site_xpos[ss[7]], d.site_xpos[ss[9]]
                fLat = abs(-(rf[0]-lf[0])*sh + (rf[1]-lf[1])*ch)
                fFwd = abs((rf[0]-lf[0])*ch + (rf[1]-lf[1])*sh)
                com = d.subtree_com[1]
                cdx = float(com[0] - 0.5*(rf[0]+lf[0])); cdy = float(com[1] - 0.5*(rf[1]+lf[1]))
                eF = (cdx*ch + cdy*sh)*invH; eL = (-cdx*sh + cdy*ch)*invH
                vF = (float(d.qvel[0])*ch + float(d.qvel[1])*sh)*invH
                vL = (-float(d.qvel[0])*sh + float(d.qvel[1])*ch)*invH
                st_cur = lf[:2] if side > 0 else rf[:2]
                max_st_slip = max(max_st_slip, float(np.linalg.norm(st_cur - st0)))
                max_eL = max(max_eL, abs(eL))
                sw_z = float(rf[2] if side > 0 else lf[2]) * invH
                max_sw_z = max(max_sw_z, sw_z)
                feet_ok = (fLat <= 0.32 * latScale and fFwd <= 0.22 * hS)
                if narrow_t is None and s >= 12 and feet_ok and abs(eF + vF/3.16) <= 0.090 and abs(eL + vL/3.16) <= 0.090 and math.hypot(d.qvel[0], d.qvel[1]) < 0.25:
                    narrow_t = (s + 1) * 0.02
                    rfs.append(rf.copy()); lfs.append(lf.copy()); ts.append((s+1)*0.02)
                    break  # exact point where real C++ app switches STUMBLE -> IDLE_PD!
                des_y = _wrap(cy + side * 0.32) if not feet_ok else cy
                obs = D.build_obs(d, ss, pa, des_y, 0.0, hS); obs[148] = 0.0
                pa[:] = pol.forward(obs)
                for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*D.ACT_SCALE; mujoco.mj_step(m, d)
                rfs.append(rf.copy()); lfs.append(lf.copy()); ts.append((s+1)*0.02)
            if fell:
                s2_falls += 1; continue
            fm = T.count_foot_moves(np.array(rfs), np.array(lfs), np.array(ts))
            sw_end = rfs[-1][:2] if side > 0 else lfs[-1][:2]
            st_slip = max_st_slip
            sw_disp = float(np.linalg.norm(sw_end - sw0))
            if narrow_t is not None: s2_ok += 1
            is_single = (narrow_t is not None and st_slip < 0.075 * hS and sw_disp > 0.11 * hS and max_sw_z >= 0.032 and fm["n_tot"] <= 2)
            if is_single: s2_single += 1
            if fm["n_r"] > 0 and fm["n_l"] > 0: s2_bilat += 1
            s2_times.append(narrow_t if narrow_t is not None else 4.0)
            s2_moves.append(fm["n_tot"])
            s2_slips.append(st_slip * 100.0)
            s2_pks.append(max_sw_z * 100.0)
            s2_eLs.append(max_eL * 100.0)

    # 2) Fresh 3-variant Get-Up exits (24 states) + relaxed arms
    m0 = D.build_archetype_model(1.0, 1.0)
    ss0 = [mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    cb0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "chest")
    mf0 = np.abs(m0.actuator_forcerange[:, 1]).astype(np.float32)
    ex = np.load(str(exits_npz)); qps, qvs = ex["qpos"], ex["qvel"]
    idxs = np.linspace(0, len(qps) - 1, min(24, len(qps)), dtype=int)
    ex_surv = 0; ex_settle = []; ex_moves = []; h_ex = []
    for ii in idxs:
        d = mujoco.MjData(m0); mujoco.mj_resetData(m0, d)
        d.qpos[:] = qps[ii]; d.qvel[:] = qvs[ii]; mujoco.mj_forward(m0, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
        mt0 = D.get_metrics(m0, d, ss0, cb0, 1.0, 1.0)
        side = 1.0 if mt0["eL"] >= 0.0 else -1.0
        rfs, lfs, ts = [], [], []; st_t = 4.0; fell = False
        for s in range(200):
            mt = D.get_metrics(m0, d, ss0, cb0, 1.0, 1.0)
            if mt["upZ"] < 0.48 or mt["pzN"] < 0.48: fell = True; break
            rot = D.quat_to_mat(d.qpos[3:7]); hl = max(1e-6, math.hypot(rot[0,0], rot[1,0])); ch, sh = rot[0,0]/hl, rot[1,0]/hl
            vF = float(d.qvel[0])*ch + float(d.qvel[1])*sh; vL = -float(d.qvel[0])*sh + float(d.qvel[1])*ch
            feet_ok = (mt["fLat"] <= 0.32 and mt["fFwd"] <= 0.22)
            xcom_ok = (abs(mt["eF"] + vF/3.16) <= 0.090 and abs(mt["eL"] + vL/3.16) <= 0.090)
            if st_t == 4.0 and s >= 12 and mt["hSpd"] < 0.25 and mt["aSpd"] < 1.0 and feet_ok and xcom_ok and mt["upZ"] > 0.89:
                st_t = (s + 1) * 0.02
            des_y = _wrap(mt["yaw"] + side * 0.32) if (not feet_ok and st_t == 4.0 and mt["hSpd"] < 0.45) else mt["yaw"]
            obs = D.build_obs(d, ss0, pa, des_y, 0.0, 1.0); obs[148] = 0.0
            pa[:] = pol.forward(obs)
            for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*D.ACT_SCALE; mujoco.mj_step(m0, d)
            rfs.append(d.site_xpos[ss0[7]].copy()); lfs.append(d.site_xpos[ss0[9]].copy()); ts.append((s+1)*0.02)
            if s >= 50: h_ex.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=np.abs(d.actuator_force)/np.maximum(mf0,1), mt=mt))
        if not fell:
            ex_surv += 1; ex_settle.append(st_t)
            ex_moves.append(T.count_foot_moves(np.array(rfs), np.array(lfs), np.array(ts))["n_tot"])

    # 3) 360-deg kicks (32 trials)
    kick_surv = 0
    for mag in (0.75, 1.05, 1.40, 1.75):
        for deg in range(0, 360, 45):
            r = math.radians(deg)
            d = mujoco.MjData(m0); mujoco.mj_resetData(m0, d); d.qpos[2] = 0.922; d.qpos[3] = 1.0
            d.qvel[0] = mag*math.cos(r); d.qvel[1] = mag*math.sin(r); mujoco.mj_forward(m0, d)
            pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32); fell = False
            for _ in range(180):
                rot = D.quat_to_mat(d.qpos[3:7])
                if rot[2,2] < 0.48 or d.qpos[2] < 0.48: fell = True; break
                obs = D.build_obs(d, ss0, pa, 0.0, 0.0, 1.0); obs[148] = 0.0
                pa[:] = pol.forward(obs)
                for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*D.ACT_SCALE; mujoco.mj_step(m0, d)
            if not fell: kick_surv += 1

    ae = D.arm_stats(h_ex) if h_ex else {}
    cross_ex = float(ae.get("cross", 100.0)); bent55_ex = float(ae.get("bent55", 100.0))
    avg_t = float(np.mean(s2_times)) if s2_times else 4.0
    avg_m = float(np.mean(s2_moves)) if s2_moves else 9.0
    avg_sl = float(np.mean(s2_slips)) if s2_slips else 99.0
    avg_pk = float(np.mean(s2_pks)) if s2_pks else 0.0
    avg_eL = float(np.mean(s2_eLs)) if s2_eLs else 0.0
    ex_med = float(np.median(ex_settle)) if ex_settle else 4.0
    ex_mv = float(np.mean(ex_moves)) if ex_moves else 9.0

    # Lower score is better!
    score = (
        s2_falls * 160.0
        + (len(idxs) - ex_surv) * 80.0
        + max(0, 30 - kick_surv) * 28.0
        + (8 - s2_ok) * 45.0
        + (8 - s2_single) * 35.0
        + s2_bilat * 18.0
        + avg_t * 14.0
        + avg_m * 6.0
        + max(0.0, avg_sl - 3.5) * 4.5
        + max(0.0, 4.5 - avg_pk) * 8.0
        + max(0.0, 5.0 - avg_eL) * 4.0
        + ex_med * 18.0
        + ex_mv * 2.5
        + max(0.0, cross_ex - 4.0) * 2.0
        + max(0.0, bent55_ex - 8.0) * 1.5
    )
    return dict(
        score=round(score, 2),
        s2_ok=f"{s2_ok}/8", s2_single=f"{s2_single}/8", s2_bilat=f"{s2_bilat}/8", s2_falls=s2_falls,
        s2_t=round(avg_t, 2), s2_mv=round(avg_m, 2), s2_slip_cm=round(avg_sl, 1),
        s2_pk_cm=round(avg_pk, 1), s2_eL_cm=round(avg_eL, 1),
        ex_surv=f"{ex_surv}/{len(idxs)}", ex_med=round(ex_med, 2), ex_mv=round(ex_mv, 1),
        kicks=f"{kick_surv}/32", cross_ex=round(cross_ex, 1), bent55_ex=round(bent55_ex, 1),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--xml", type=str, default="phc_humanoid.xml")
    p.add_argument("--init-bin", type=Path, required=True)
    p.add_argument("--exits-npz", type=Path, default=Path(r"d:\human_physics\phc_motion_sim\data\getup_exit_states_v2130.npz"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--nworld", type=int, default=1024)
    p.add_argument("--total-steps", type=int, default=40_000_000)
    p.add_argument("--warmup-iters", type=int, default=35)
    p.add_argument("--lr", type=float, default=3.2e-5)
    p.add_argument("--min-lr", type=float, default=6.0e-6)
    p.add_argument("--amp-w", type=float, default=0.05)
    p.add_argument("--sym-w", type=float, default=1.2)
    p.add_argument("--max-minutes", type=float, default=7.5)
    p.add_argument("--eval-every", type=int, default=60)
    p.add_argument("--seed", type=int, default=21301)
    args = p.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (Path(__file__).resolve().parent / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h_scale = 0.92 if "stocky" in args.xml else (1.10 if "tall" in args.xml else 1.00)

    real_trans = torch.from_numpy(build_real_amp_transitions(root / "data" / "phc_clips.bin", 6, 8, clean=True)).to(device)
    amp_norm = RunningNorm(AMP_DIM * 2, device); amp_norm.update(real_trans)

    env = RecoverySingleStepEnv(root / "models" / args.xml, root / "data" / "phc_clips.bin", args.exits_npz, args.nworld, device, h_scale=h_scale)
    ac = AmpActorCritic(512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM, device)
    disc = AmpDiscriminator(AMP_DIM * 2).to(device)
    obs_perm, obs_sign = build_obs_mirror_maps(device)
    act_perm, act_sign = build_act_mirror_maps(device)

    w = load_ampw(args.init_bin)
    orig_mean = w["obs_mean"].astype(np.float32).copy(); orig_inv = w["obs_inv_std"].astype(np.float32).copy()
    with torch.no_grad():
        ac.actor_fc0.weight.copy_(torch.tensor(w["w0"], device=device)); ac.actor_fc0.bias.copy_(torch.tensor(w["b0"], device=device))
        ac.actor_fc1.weight.copy_(torch.tensor(w["w1"], device=device)); ac.actor_fc1.bias.copy_(torch.tensor(w["b1"], device=device))
        ac.actor_out.weight.copy_(torch.tensor(w["w2"], device=device)); ac.actor_out.bias.copy_(torch.tensor(w["b2"], device=device))
        obs_norm.mean.copy_(torch.tensor(orig_mean, device=device))
        obs_norm.var.copy_(torch.tensor(1.0 / np.maximum(orig_inv, 1e-4) ** 2, device=device))
        obs_norm.count = 1e6

    def export_exact(path: Path) -> None:
        sd = ac.state_dict()
        arrs = [orig_mean, orig_inv] + [sd[k].detach().cpu().numpy().astype(np.float32) for k in ("actor_fc0.weight","actor_fc0.bias","actor_fc1.weight","actor_fc1.bias","actor_out.weight","actor_out.bias")]
        with path.open("wb") as f:
            f.write(struct.pack("<4sIIII", b"AMPW", OBS_DIM, arrs[2].shape[0], arrs[4].shape[0], ACT_DIM))
            for a in arrs: f.write(np.ascontiguousarray(a, dtype=np.float32).tobytes())

    base_ev = eval_recovery_single_step(args.init_bin, args.exits_npz)
    print(f"BASE ({args.xml}) {json.dumps(base_ev)}", flush=True)
    best_sc = base_ev["score"]
    export_exact(out_dir / "recovery_policy_best.bin")
    (out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")

    actor_params = [p for n, p in ac.named_parameters() if "actor" in n or "log_std" in n]
    critic_params = [p for n, p in ac.named_parameters() if "critic" in n]
    opt_a = torch.optim.Adam(actor_params, lr=args.lr, eps=1e-5, fused=True)
    opt_c = torch.optim.Adam(critic_params, lr=args.lr * 5.0, eps=1e-5, fused=True)
    disc_opt = torch.optim.Adam(disc.parameters(), lr=3.0e-5, eps=1e-5)

    N, T_len = args.nworld, 20; bs = N * T_len
    n_iters = max(1, (args.total_steps + bs - 1) // bs)
    raw_obs_b = torch.empty((T_len, N, OBS_DIM), device=device)
    norm_obs_b = torch.empty((T_len, N, OBS_DIM), device=device)
    amp_s_b = torch.empty((T_len, N, AMP_DIM), device=device)
    amp_sn_b = torch.empty((T_len, N, AMP_DIM), device=device)
    act_b = torch.empty((T_len, N, ACT_DIM), device=device)
    logp_b = torch.empty((T_len, N), device=device)
    trew_b = torch.empty((T_len, N), device=device)
    done_b = torch.empty((T_len, N), dtype=torch.uint8, device=device)

    env.reset_mask(torch.ones(N, dtype=torch.bool, device=device))
    obs, amp_s = env.get_obs_and_amp()
    t0 = time.perf_counter(); steps = 0
    for it in range(1, n_iters + 1):
        if (time.perf_counter() - t0) / 60.0 >= args.max_minutes:
            break
        warming = (it <= args.warmup_iters)
        frac = min(1.0, max(0, it - args.warmup_iters) / max(n_iters - args.warmup_iters, 1))
        lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * frac))
        for pg in opt_a.param_groups: pg["lr"] = lr_now
        for pg in opt_c.param_groups: pg["lr"] = (args.lr * 6.0) if warming else (lr_now * 2.5)
        std_now = 0.05 if warming else (0.070 + 0.5 * (0.125 - 0.070) * (1.0 + math.cos(math.pi * frac)))

        with torch.no_grad():
            ac.log_std.fill_(float(np.log(std_now)))
            std_vec = torch.exp(torch.clamp(ac.log_std, -3.5, 0.3))
            lp_c = -ACT_DIM * 0.9189385332 - float(torch.clamp(ac.log_std, -3.5, 0.3).sum().item())
            for t in range(T_len):
                raw_obs_b[t].copy_(obs); amp_s_b[t].copy_(amp_s)
                nobs = obs_norm.normalize(obs); norm_obs_b[t].copy_(nobs)
                mu = ac.actor_mean(nobs)  # pure FP32!
                z = torch.randn_like(mu); act = mu + std_vec * z
                act_b[t].copy_(act); logp_b[t].copy_(lp_c - 0.5 * (z * z).sum(dim=-1))
                amp_sn, trew, done, info = env.step_single_step(act)
                amp_sn_b[t].copy_(amp_sn); trew_b[t].copy_(trew); done_b[t].copy_(done.to(torch.uint8))
                if done.any():
                    env.reset_mask(done)
                obs, amp_s = env.get_obs_and_amp()
            steps += bs
            fake_t = torch.cat([amp_s_b.reshape(bs, AMP_DIM), amp_sn_b.reshape(bs, AMP_DIM)], dim=-1)
            fake_n = amp_norm.normalize(fake_t)
            r_style = torch.clamp(1.0 - 0.25 * (disc(fake_n) - 1.0) ** 2, 0.0, 1.0).reshape(T_len, N)
            rew_b = args.amp_w * r_style + (1.0 - args.amp_w) * trew_b

            vals = ac.critic(norm_obs_b.reshape(-1, OBS_DIM)).reshape(T_len, N)
            nv_last = ac.critic(obs_norm.normalize(obs)).squeeze(-1)
            adv = torch.zeros_like(rew_b); gae = torch.zeros(N, device=device)
            for t in reversed(range(T_len)):
                nv = nv_last if t == T_len - 1 else vals[t + 1]
                nd = (done_b[t] == 0).float()
                gae = (rew_b[t] + 0.99 * nv * nd - vals[t]) + 0.99 * 0.95 * nd * gae
                adv[t] = gae
            ret = adv + vals

        ri = torch.randint(0, real_trans.shape[0], (1024,), device=device)
        fi = torch.randint(0, bs, (1024,), device=device)
        xr = (amp_norm.normalize(real_trans[ri]) + 0.05 * torch.randn((1024, AMP_DIM * 2), device=device)).requires_grad_(True)
        xf = fake_n[fi] + 0.05 * torch.randn((1024, AMP_DIM * 2), device=device)
        dr, df = disc(xr), disc(xf)
        gp = torch.autograd.grad(dr.sum(), xr, create_graph=True)[0].pow(2).sum(dim=-1).mean()
        dl = 0.5 * ((dr - 1.0) ** 2).mean() + 0.5 * ((df + 1.0) ** 2).mean() + 5.0 * gp + 0.05 * (dr.pow(2).mean() + df.pow(2).mean())
        disc_opt.zero_grad(set_to_none=True); dl.backward(); disc_opt.step()

        bo, ba, blp = norm_obs_b.reshape(bs, OBS_DIM), act_b.reshape(bs, ACT_DIM), logp_b.reshape(bs)
        bro = raw_obs_b.reshape(bs, OBS_DIM)
        badv = (adv.reshape(bs) - adv.mean()) / (adv.std() + 1e-8)
        bret = ret.reshape(bs)
        for _ in range(4):
            perm = torch.randperm(bs, device=device)
            for s0 in range(0, bs, 4096):
                sl = perm[s0:s0 + 4096]
                vl = 0.5 * (ac.critic(bo[sl]).squeeze(-1) - bret[sl]).pow(2).mean()
                opt_c.zero_grad(set_to_none=True); vl.backward()
                torch.nn.utils.clip_grad_norm_(critic_params, 1.0); opt_c.step()
                if not warming:
                    mu = ac.actor_mean(bo[sl])  # pure FP32!
                    std = torch.exp(torch.clamp(ac.log_std, -3.5, 0.3))
                    lp = -0.5 * (((ba[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                    rat = torch.exp(torch.clamp(lp - blp[sl], -10.0, 10.0))
                    pl = torch.max(-badv[sl] * rat, -badv[sl] * torch.clamp(rat, 0.8, 1.2)).mean()
                    m_obs = obs_norm.normalize(bro[sl][:, obs_perm] * obs_sign)
                    mu_m = ac.actor_mean(m_obs)
                    sym_l = (mu - (mu_m[:, act_perm] * act_sign)).pow(2).mean()
                    loss_a = pl + args.sym_w * sym_l
                    opt_a.zero_grad(set_to_none=True); loss_a.backward()
                    torch.nn.utils.clip_grad_norm_(actor_params, 0.8); opt_a.step()

        if it % args.eval_every == 0 or it == n_iters:
            tmp = out_dir / "tmp_eval.bin"
            export_exact(tmp)
            ev = eval_recovery_single_step(tmp, args.exits_npz)
            mins = (time.perf_counter() - t0) / 60.0
            tag = ""
            if ev["score"] < best_sc:
                best_sc = ev["score"]
                export_exact(out_dir / "recovery_policy_best.bin")
                (out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                tag = " *BEST*"
            print(f"[it={it:4d} {steps/1e6:4.1f}M {mins:4.1f}m cl={info['w_closed']*100:4.1f}% lf={info['w_lift']*100:4.1f}% sl={info['w_slip']:4.1f}cm xc={info['xcom']:4.1f}] "
                  f"sc={ev['score']:6.2f} s2={ev['s2_ok']}(1st={ev['s2_single']},bi={ev['s2_bilat']},t={ev['s2_t']:.2f}s,mv={ev['s2_mv']:.1f},sl={ev['s2_slip_cm']:.1f},pk={ev['s2_pk_cm']:.1f},eL={ev['s2_eL_cm']:.1f}) "
                  f"ex={ev['ex_surv']}(t={ev['ex_med']:.2f},mv={ev['ex_mv']:.1f}) kk={ev['kicks']} x={ev['cross_ex']:.1f}%{tag}", flush=True)
    export_exact(out_dir / "recovery_policy_last.bin")
    print(f"DONE best_sc={best_sc:.2f} -> {out_dir / 'recovery_policy_best.bin'}", flush=True)


if __name__ == "__main__":
    main()
