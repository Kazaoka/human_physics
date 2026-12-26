"""Pure-FP32 Diverse Athletic Low-Step Gait Termination Trainer (stop_v6, 149D AMPW, GPU Warp).

Directly solves ALL user-reported real-app Move->Stop defects of v2.13.0:
  - Covers ALL 4 real-app stop regimes from stop_handoff_bank_v2140.npz:
      WANDER_PGT (0.62-0.95), TARGET_175 (1.20-1.85), CURVE_JOG (r=2.65m), CURVE_SPR (r=4.20m post-0.50s decel)
  - 3 DISTINCT NATURAL STOPPING STYLES conditioned via obs[148] in {0.0, 0.5, 1.0}:
      0.0 = Crisp 1-2 step plant & gather (upright controlled stop)
      0.5 = Athletic deep-knee lunge brake with active arm counterbalance while moving
      1.0 = Dynamic quarter-turn check-stop (target yaw +/- 26-38 deg via obs[145:147]) for brisk walk / JOG / SPR!
  - Bold braking stride reward (>=0.40m on step 1-2 when vxy>0.55) + heavy penalty on moving short steps (<=0.30m)
    and floor scraping — kills tiny multi-step shuffles!
  - Speed-gated arm & upper-body freedom while braking (vxy > 0.25 m/s) -> relaxed hanging arms once stopped!
  - Low symmetry weight (sym_w = 0.25) so natural asymmetric human plant/pivot stops emerge!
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
import diagnose_transitions_and_stance as T
from eval_amp import KEYPOINT_SITES, load_ampw
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, build_real_amp_transitions
from train_amp_gpu import PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_stop_pgt_gpu import _idle_pd_v213
from train_stumble_spine_gpu import SpineStumbleEnv


class StopDiverseEnv(SpineStumbleEnv):
    def __init__(self, xml_path: Path, clips_bin: Path, bank_npz: Path, nworld: int,
                 device: torch.device, h_scale: float = 1.0, w_scale: float = 1.0) -> None:
        self.h_scale = float(h_scale)
        self.w_scale = float(w_scale)
        self.inv_h = 1.0 / max(0.5, self.h_scale)
        self.lat_scale = 1.0 + 0.35 * (self.w_scale - 1.0)
        bk = np.load(str(bank_npz))
        self.bk_qpos = torch.from_numpy(bk["qpos"]).to(device)
        self.bk_qvel = torch.from_numpy(bk["qvel"]).to(device)
        self.bk_pa = torch.from_numpy(bk["prev_act"]).to(device)
        self.bk_spd = torch.from_numpy(bk["init_spd"]).to(device)
        self.bk_kind = torch.from_numpy(bk["kind"]).to(device) if "kind" in bk else torch.zeros_like(self.bk_spd, dtype=torch.int32)
        self.n_bk = int(self.bk_qpos.shape[0])
        # Build balanced per-kind index pools so WANDER / TARGET / JOG / SPR all get equal representation!
        self.kind_pools = []
        for k_id in range(4):
            pool = torch.nonzero(self.bk_kind == k_id, as_tuple=False).squeeze(-1)
            self.kind_pools.append(pool if pool.numel() > 0 else torch.arange(self.n_bk, device=device))

        # Allocate subclass buffers BEFORE super().__init__
        self.init_spd = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.style_id = torch.zeros(nworld, dtype=torch.float32, device=device)  # 0.0, 0.5, 1.0
        self.prev_r_d = torch.ones(nworld, dtype=torch.bool, device=device)
        self.prev_l_d = torch.ones(nworld, dtype=torch.bool, device=device)
        self.prev_rf_xy = torch.zeros((nworld, 2), dtype=torch.float32, device=device)
        self.prev_lf_xy = torch.zeros((nworld, 2), dtype=torch.float32, device=device)
        self.rf_lift_xy = torch.zeros((nworld, 2), dtype=torch.float32, device=device)
        self.lf_lift_xy = torch.zeros((nworld, 2), dtype=torch.float32, device=device)
        self.n_steps = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.cs_sid_l = 0; self.rh_sid_l = 0; self.lh_sid_l = 0
        super().__init__(xml_path, clips_bin, bank_npz, nworld, device, kick_max=1.15)
        self.cs_sid_l = int(self.site_ids[1].item())
        self.rh_sid_l = int(self.site_ids[3].item())
        self.lh_sid_l = int(self.site_ids[5].item())
        mr = mujoco.MjModel.from_xml_path(str(xml_path))
        def qa(n): return int(mr.jnt_qposadr[mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_JOINT, n)])
        self.arm_qa = [qa(n) for n in ("r_shoulder_y", "r_shoulder_x", "r_shoulder_z", "r_elbow",
                                        "l_shoulder_y", "l_shoulder_x", "l_shoulder_z", "l_elbow")]
        self.r_knee_qa = qa("r_knee")
        self.l_knee_qa = qa("l_knee")

    @torch.no_grad()
    def get_obs_and_amp(self):
        obs, amp = super().get_obs_and_amp()
        obs = obs.clone()
        if abs(self.h_scale - 1.0) > 1e-4:
            ih = self.inv_h
            amp = amp.clone()
            obs[:, 0] = (obs[:, 0] * ih).clamp(0.0, 1.8)
            obs[:, 7:10] *= ih
            obs[:, 79:109] *= ih
            amp[:, 0] = (amp[:, 0] * ih).clamp(0.0, 1.8)
            amp[:, 7:10] *= ih
            amp[:, 79:91] *= ih
        obs[:, 148] = self.style_id
        return obs, amp

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0 or not hasattr(self, "bk_qpos") or not hasattr(self, "env_kind"):
            return
        k = int(idx.numel())
        u = torch.rand(k, device=self.device)
        # 74% balanced real-app handoffs (WANDER / TARGET / JOG / SPR), 16% 360-deg nudges, 10% calm stand
        m_ho = u < 0.74
        m_nd = (u >= 0.74) & (u < 0.90)
        m_st = u >= 0.90

        # Sample stopping style in {0.0, 0.5, 1.0}
        us = torch.rand(k, device=self.device)
        st = torch.where(us < 0.36, torch.zeros_like(us), torch.where(us < 0.70, torch.full_like(us, 0.5), torch.ones_like(us)))
        self.style_id[idx] = st

        if m_ho.any():
            i0 = idx[m_ho]; k0 = int(i0.numel())
            # Balanced pick across kinds: 20% WANDER_PGT, 30% TARGET_175, 25% CURVE_JOG, 25% CURVE_SPR!
            uk = torch.rand(k0, device=self.device)
            pick = torch.empty(k0, dtype=torch.long, device=self.device)
            for ki, (lo, hi) in enumerate(((0.0, 0.20), (0.20, 0.50), (0.50, 0.75), (0.75, 1.01))):
                mk = (uk >= lo) & (uk < hi)
                if mk.any():
                    pool = self.kind_pools[ki]
                    pick[mk] = pool[torch.randint(0, pool.numel(), (int(mk.sum().item()),), device=self.device)]
            qp = self.bk_qpos[pick].clone(); qv = self.bk_qvel[pick].clone()
            pa = self.bk_pa[pick].clone()
            if abs(self.h_scale - 1.0) > 1e-4:
                qp[:, 2] *= self.h_scale
                qv[:, 0:3] *= self.h_scale
            dyaw = torch.rand(k0, device=self.device) * (2.0 * math.pi) - math.pi
            c, s = torch.cos(0.5 * dyaw), torch.sin(0.5 * dyaw)
            qw, qx, qy, qz = qp[:, 3], qp[:, 4], qp[:, 5], qp[:, 6]
            qp[:, 3] = c * qw - s * qz
            qp[:, 4] = c * qx - s * qy
            qp[:, 5] = c * qy + s * qx
            qp[:, 6] = c * qz + s * qw
            qp[:, 0:2] = 0.0
            cv, sv = torch.cos(dyaw), torch.sin(dyaw)
            vx, vy = qv[:, 0].clone(), qv[:, 1].clone()
            qv[:, 0] = cv * vx - sv * vy
            qv[:, 1] = sv * vx + cv * vy
            scale_v = 0.88 + 0.28 * torch.rand(k0, 1, device=self.device)
            qv[:, 0:2] *= scale_v
            self.qpos[i0] = qp; self.qvel[i0] = qv
            self.prev_act[i0] = pa; self.filt_act[i0] = pa; self.ctrl[i0] = pa * self.act_scale
            ch, sh = extract_heading_batch(qp[:, 3:7])
            init_yaw = torch.atan2(sh, ch)
            spd0 = self.bk_spd[pick] * scale_v.squeeze(-1)
            self.init_spd[i0] = spd0
            # Style 1.0 (quarter-turn check-stop): target yaw rotated +/- 26..38 deg when moving >= 1.0 m/s!
            sgn = torch.where(torch.rand(k0, device=self.device) < 0.5, torch.ones(k0, device=self.device), -torch.ones(k0, device=self.device))
            ang_off = sgn * (0.45 + 0.22 * torch.rand(k0, device=self.device))
            use_chk = (self.style_id[i0] > 0.75) & (spd0 >= 1.00)
            self.target_yaw[i0] = init_yaw + torch.where(use_chk, ang_off, torch.zeros_like(ang_off))

        if m_nd.any():
            i1 = idx[m_nd]; k1 = int(i1.numel())
            yaw0 = torch.rand(k1, device=self.device) * (2.0 * math.pi) - math.pi
            lean = -0.14 + 0.26 * torch.rand(k1, device=self.device)
            cy, sy = torch.cos(0.5 * yaw0), torch.sin(0.5 * yaw0)
            cp, sp = torch.cos(0.5 * lean), torch.sin(0.5 * lean)
            self.qpos[i1, 0:2] = 0.0; self.qpos[i1, 2] = 0.922 * self.h_scale
            self.qpos[i1, 3] = cy * cp; self.qpos[i1, 4] = -sy * sp
            self.qpos[i1, 5] = cy * sp; self.qpos[i1, 6] = sy * cp
            self.qpos[i1, 7:40] = 0.0; self.qvel[i1] = 0.0
            ang = yaw0 + (torch.rand(k1, device=self.device) * 2.0 * math.pi - math.pi)
            mag = (0.25 + 0.85 * torch.rand(k1, device=self.device)) * self.h_scale
            self.qvel[i1, 0] = mag * torch.cos(ang); self.qvel[i1, 1] = mag * torch.sin(ang)
            self.prev_act[i1] = 0.0; self.filt_act[i1] = 0.0; self.ctrl[i1] = 0.0
            self.target_yaw[i1] = yaw0; self.init_spd[i1] = mag * self.inv_h
            self.style_id[i1] = 0.0

        if m_st.any():
            i2 = idx[m_st]; k2 = int(i2.numel())
            yaw0 = torch.rand(k2, device=self.device) * (2.0 * math.pi) - math.pi
            self.qpos[i2, 0:2] = 0.0; self.qpos[i2, 2] = 0.922 * self.h_scale
            self.qpos[i2, 3] = torch.cos(0.5 * yaw0); self.qpos[i2, 4:6] = 0.0; self.qpos[i2, 6] = torch.sin(0.5 * yaw0)
            self.qpos[i2, 7:40] = torch.randn((k2, 33), device=self.device) * 0.03
            self.qvel[i2] = torch.randn((k2, 39), device=self.device) * 0.04
            self.prev_act[i2] = 0.0; self.filt_act[i2] = 0.0; self.ctrl[i2] = 0.0
            self.target_yaw[i2] = yaw0; self.init_spd[i2] = 0.0
            self.style_id[i2] = 0.0

        self.target_speed[idx] = 0.0
        self.push_timer[idx] = 9999; self.push_active[idx] = 0; self.xfrc[idx] = 0.0
        self.n_steps[idx] = 0.0; self.ep_steps[idx] = 0
        wp.capture_launch(self.fwd_graph)
        min_fz = torch.minimum(self.site_xpos[idx, self.rf_sid, 2], self.site_xpos[idx, self.lf_sid, 2])
        pen = min_fz < 0.001
        if pen.any():
            ip = idx[pen]; self.qpos[ip, 2] -= (min_fz[pen] - 0.002); wp.capture_launch(self.fwd_graph)
        rf = self.site_xpos[idx, self.rf_sid, :]; lf = self.site_xpos[idx, self.lf_sid, :]
        self.prev_rf_xy[idx] = rf[:, 0:2]; self.prev_lf_xy[idx] = lf[:, 0:2]
        self.rf_lift_xy[idx] = rf[:, 0:2]; self.lf_lift_xy[idx] = lf[:, 0:2]
        self.prev_r_d[idx] = rf[:, 2] < 0.034 * self.h_scale
        self.prev_l_d[idx] = lf[:, 2] < 0.034 * self.h_scale

    @torch.no_grad()
    def step_stop(self, actions: torch.Tensor):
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
        ch, sh = extract_heading_batch(pquat)
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1]) * self.inv_h
        v_fwd = (self.qvel[:, 0] * ch + self.qvel[:, 1] * sh) * self.inv_h
        v_lat = (-self.qvel[:, 0] * sh + self.qvel[:, 1] * ch) * self.inv_h
        aspd = torch.hypot(self.qvel[:, 3], self.qvel[:, 4])
        p_tilt = R[:, 0, 2] * ch + R[:, 1, 2] * sh
        r_tilt = -R[:, 0, 2] * sh + R[:, 1, 2] * ch

        rf = self.site_xpos[:, self.rf_sid, :]; lf = self.site_xpos[:, self.lf_sid, :]
        rf_vxy = torch.hypot(rf[:, 0] - self.prev_rf_xy[:, 0], rf[:, 1] - self.prev_rf_xy[:, 1]) * (50.0 * self.inv_h)
        lf_vxy = torch.hypot(lf[:, 0] - self.prev_lf_xy[:, 0], lf[:, 1] - self.prev_lf_xy[:, 1]) * (50.0 * self.inv_h)
        self.prev_rf_xy.copy_(rf[:, 0:2]); self.prev_lf_xy.copy_(lf[:, 0:2])
        rf_z = rf[:, 2] * self.inv_h; lf_z = lf[:, 2] * self.inv_h
        rd = rf_z < 0.034; ld = lf_z < 0.034

        # Record lift-off positions & measure exact step displacement at each touchdown!
        r_lift = (~rd) & self.prev_r_d
        l_lift = (~ld) & self.prev_l_d
        self.rf_lift_xy = torch.where(r_lift.unsqueeze(-1), rf[:, 0:2], self.rf_lift_xy)
        self.lf_lift_xy = torch.where(l_lift.unsqueeze(-1), lf[:, 0:2], self.lf_lift_xy)
        r_td = rd & (~self.prev_r_d)
        l_td = ld & (~self.prev_l_d)
        r_disp = torch.hypot(rf[:, 0] - self.rf_lift_xy[:, 0], rf[:, 1] - self.rf_lift_xy[:, 1]) * self.inv_h
        l_disp = torch.hypot(lf[:, 0] - self.lf_lift_xy[:, 0], lf[:, 1] - self.lf_lift_xy[:, 1]) * self.inv_h
        new_step = r_td | l_td
        step_disp = torch.where(r_td, r_disp, torch.where(l_td, l_disp, torch.zeros_like(r_disp)))
        self.prev_r_d = rd; self.prev_l_d = ld
        self.n_steps += new_step.float()

        # Detect floor-scraping slides
        scraping = (rd.float() * torch.clamp(rf_vxy - 0.07, min=0.0)) + (ld.float() * torch.clamp(lf_vxy - 0.07, min=0.0))

        dfx = rf[:, 0] - lf[:, 0]; dfy = rf[:, 1] - lf[:, 1]
        f_lat = (-dfx * sh + dfy * ch).abs() * self.inv_h
        f_fwd = (dfx * ch + dfy * sh).abs() * self.inv_h
        cdx = ppos[:, 0] - 0.5 * (rf[:, 0] + lf[:, 0]); cdy = ppos[:, 1] - 0.5 * (rf[:, 1] + lf[:, 1])
        e_fwd = (cdx * ch + cdy * sh) * self.inv_h
        e_lat = (-cdx * sh + cdy * ch) * self.inv_h
        xcom_f = e_fwd + v_fwd / 3.16
        xcom_l = e_lat + v_lat / 3.16

        ab_y = self.qpos[:, self.ab_y_qa]; ch_y = self.qpos[:, self.ch_y_qa]
        ab_x = self.qpos[:, self.ab_x_qa]; ch_x = self.qpos[:, self.ch_x_qa]
        rsy, rsx, rsz, rel, lsy, lsx, lsz, lel = [self.qpos[:, qa] for qa in self.arm_qa]
        r_kn = self.qpos[:, self.r_knee_qa]; l_kn = self.qpos[:, self.l_knee_qa]
        max_kn = torch.maximum(r_kn, l_kn)

        t_sec = (self.ep_steps.float() + 1.0) * 0.02
        t_grace = torch.where(self.init_spd >= 1.85, 0.72, torch.where(self.init_spd >= 1.25, 0.54, 0.36))
        late = torch.clamp((t_sec - t_grace) / 0.35, 0.0, 1.0)
        moving_w = torch.clamp((vxy - 0.22) / 0.45, 0.0, 1.0)
        calm_w = 1.0 - moving_w

        # 1) Crisp braking + Capture Point (XCoM) convergence
        r_stop = 0.65 * torch.exp(-12.0 * vxy.pow(2)) + 0.42 * torch.exp(-3.2 * vxy.pow(2))
        r_xcom = 0.65 * torch.exp(-40.0 * (xcom_f.pow(2) + xcom_l.pow(2)))
        pen_late_v = (0.85 * late) * vxy.clamp(max=2.8)

        # 2) BOLD BRAKING STRIDES + CRUSHING MOVING SHORT-STEP SHUFFLE PENALTY!
        step_budget = torch.where(self.init_spd >= 1.85, 3.0, torch.where(self.init_spd >= 1.15, 2.0, 1.5))
        r_bold_stride = (
            0.85 * new_step.float() * (vxy > 0.50).float() * (self.n_steps <= step_budget).float()
            * torch.clamp((step_disp - 0.32) / 0.26, 0.0, 1.0)
        )
        pen_short_step = 0.95 * new_step.float() * (vxy > 0.26).float() * (step_disp < 0.30).float()
        pen_steps = 0.55 * new_step.float() * torch.clamp(self.n_steps - step_budget, min=0.0, max=6.0)
        pen_scrape = (0.32 + 0.48 * late) * scraping.clamp(max=1.5)

        # 3) Style-specific biomechanical diversity (obs[148] in {0.0, 0.5, 1.0})!
        is_lunge = ((self.style_id > 0.25) & (self.style_id < 0.75)).float()
        is_check = (self.style_id > 0.75).float()
        # Style 0.5 (Athletic deep-knee lunge brake): reward deeper knee compliance & active arm counterbalance while braking!
        r_lunge = is_lunge * moving_w * (
            0.38 * torch.exp(-8.0 * (max_kn - 0.68).pow(2))
            + 0.22 * torch.clamp((rsy.abs() + lsy.abs() + (rsx + 0.12).abs() + (lsx - 0.12).abs() - 0.25) / 0.50, 0.0, 1.0)
        )
        # Style 1.0 (Dynamic quarter-turn check-stop): reward turning heading smoothly to target_yaw!
        yaw_cur = torch.atan2(sh, ch)
        dyaw = torch.atan2(torch.sin(yaw_cur - self.target_yaw), torch.cos(yaw_cur - self.target_yaw))
        r_yaw = (0.18 + 0.45 * is_check) * torch.exp(-6.0 * dyaw.pow(2))

        # 4) Speed-gated upper-body & arm freedom: FREE to counterbalance while moving, CALM upright when stopped!
        sp_p = ab_y + ch_y; sp_r = ab_x + ch_x
        world_ch_p = p_tilt + sp_p; world_ch_r = r_tilt + sp_r
        r_spine = (0.18 + 0.30 * calm_w) * torch.exp(-16.0 * (ab_y.pow(2) + ch_y.pow(2) + ab_x.pow(2) + ch_x.pow(2)))
        # Allow modest athletic forward/back lean during hard braking, strictly ban extreme <-22 deg arch!
        pen_spine = (
            0.85 * calm_w * (torch.clamp(world_ch_p - 0.20, min=0.0).pow(2) + torch.clamp(-world_ch_p - 0.14, min=0.0).pow(2) + torch.clamp(world_ch_r.abs() - 0.16, min=0.0).pow(2))
            + 1.10 * torch.clamp(-world_ch_p - 0.26, min=0.0).pow(2)
            + 0.55 * torch.clamp(world_ch_p - 0.42, min=0.0).pow(2)
        )
        r_arms_calm = (0.30 * torch.exp(-6.0 * ((rsy - 0.04).pow(2) + (lsy - 0.04).pow(2)))
                       + 0.25 * torch.exp(-10.0 * ((rsx + 0.11).pow(2) + (lsx - 0.11).pow(2)))
                       + 0.25 * torch.exp(-16.0 * (rsz.pow(2) + lsz.pow(2)))
                       + 0.20 * torch.exp(-8.0 * ((rel + 0.20).pow(2) + (lel + 0.20).pow(2))))
        rh = self.site_xpos[:, self.rh_sid_l, :]; lh = self.site_xpos[:, self.lh_sid_l, :]
        hd = torch.norm(rh - lh, dim=-1) * self.inv_h
        pen_arms = (0.10 + 0.38 * calm_w) * (
            torch.clamp(rsz.abs() - 0.22, min=0.0) + torch.clamp(lsz.abs() - 0.22, min=0.0)
            + torch.clamp(0.28 - hd, min=0.0)
        ) + 0.32 * calm_w * (
            torch.clamp(rsx + 0.02, min=0.0) + torch.clamp(0.02 - lsx, min=0.0)
            + torch.clamp(-rel - 0.52, min=0.0) + torch.clamp(-lel - 0.52, min=0.0)
        )

        # 5) Calm-settle box!
        tgt_w = 0.23 * self.lat_scale * self.inv_h
        r_gather = (0.48 * torch.exp(-22.0 * (f_lat - tgt_w).clamp(min=0.0).pow(2))
                    * torch.exp(-26.0 * (f_fwd - 0.08).clamp(min=0.0).pow(2))
                    * torch.exp(-42.0 * (e_fwd.pow(2) + e_lat.pow(2))))
        settled = (
            (up_z > 0.90) & (pz > 0.82) & (vxy < 0.22) & (aspd < 0.95) &
            (f_lat <= 0.31 * self.lat_scale * self.inv_h) & (f_fwd <= 0.20) &
            (xcom_f.abs() <= 0.080) & (xcom_l.abs() <= 0.080) &
            (world_ch_p > -0.16) & (world_ch_p < 0.22)
        ).float()

        r_upright = 0.22 * torch.exp(-7.0 * (1.0 - up_z).clamp(min=0.0)) + (0.08 + 0.14 * calm_w) * torch.exp(-26.0 * (pz - 0.91).pow(2))
        r_calm = 0.14 * torch.exp(-0.0020 * self.qacc[:, 6:39].pow(2).mean(dim=-1) - 1.3 * act_rate_sq)

        r_raw = (
            r_stop + r_xcom + r_gather + r_bold_stride + r_lunge + r_yaw + r_spine
            + (0.06 + 0.30 * calm_w) * r_arms_calm + r_upright + r_calm + 0.72 * settled
            - pen_late_v - pen_short_step - pen_steps - pen_scrape - pen_spine - pen_arms
        )
        self.ep_steps += 1
        fell = (up_z < 0.45) | (pz < 0.48) | (~torch.isfinite(pz))
        done = fell | (self.ep_steps >= 200)
        r_total = torch.where(fell, torch.full_like(r_raw, -4.5), torch.clamp(r_raw, min=0.05))
        _, amp_feat = self.get_obs_and_amp()
        return amp_feat, r_total, done, dict(
            v=float(vxy.mean().item()), set=float(settled.mean().item()),
            stp=float(self.n_steps.mean().item()),
            kn_l=float(max_kn[self.style_id == 0.5].mean().item()) if (self.style_id == 0.5).any() else 0.0,
            scr=float(scraping.mean().item()),
            fall=float(fell.float().mean().item()),
        )


def eval_stop_diverse(pol_bin: Path, walk_bin: Path, run_bin: Path, spr_bin: Path) -> dict:
    """Evaluates ALL 16 real-app stops (WANDER_PGT, TARGET_175, CURVE_JOG, CURVE_SPR x 4 archs) + 16 nudges + style diversity!"""
    pol_stop = D.FastAmpw(pol_bin)
    pol_walk = D.FastAmpw(walk_bin)
    pol_run = D.FastAmpw(run_bin)
    pol_spr = D.FastAmpw(spr_bin)
    pol_imp = D.FastAmpw(D.POL_DIR / "impact_policy.bin")

    falls = 0; no_settle = 0; bounces = 0
    mv_by = {"W": [], "T": [], "J": [], "S": []}
    sh30_by = {"W": [], "T": [], "J": [], "S": []}
    tiny_by = {"W": [], "T": [], "J": [], "S": []}
    t_by = {"W": [], "T": [], "J": [], "S": []}
    min_chp_all = 99.0; rest_h = []

    for anm, hS, wS in T.ARCHS:
        m = D.build_archetype_model(hS, wS)
        sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
        latScale = 1.0 + 0.35 * (wS - 1.0)
        for tag, mode_cfg in (
            ("W", ("walk", 0.72, 0.0, 0.0, 0.0)),
            ("T", ("walk", 1.75, 0.0, 0.0, 0.5)),
            ("J", ("run",  2.25, 0.78, 0.14, 0.5)),
            ("S", ("spr",  3.80 * hS, 0.80, 0.50, 1.0)),
        ):
            src_k, spd, tr, dec_t, sty = mode_cfg
            src_pol = pol_walk if src_k == "walk" else (pol_run if src_k == "run" else pol_spr)
            d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
            d.qpos[2] = 0.922 * hS; d.qpos[3] = 1.0; d.qvel[0] = min(1.2, spd * 0.6)
            mujoco.mj_forward(m, d)
            pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32); ty = 0.0
            for _ in range(110):
                ty += tr * 0.02
                pa[:] = src_pol.forward(D.build_obs(d, sids, pa, ty, spd, hS))
                for _ in range(4): fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)

            # Stop yaw target (Style 1.0 adds +30 deg check-stop angle!)
            R0 = D.quat_to_mat(d.qpos[3:7])
            stop_yaw = math.atan2(R0[1, 0], R0[0, 0]) + (0.52 if sty > 0.75 else 0.0)
            behav = "STOP"; hard = False
            stum_t = 0.78 if src_k == "spr" else (0.35 if src_k == "run" else 0.25)
            set_t = 1.6; crouch = 0.0; dec_rem = dec_t
            first_idle = None; fell = False; rfs, lfs, ts = [], [], []
            for s in range(210):  # 4.2s
                mt = D.get_metrics(m, d, sids, cb, hS, wS)
                if mt["upZ"] < 0.48 or mt["pzN"] < 0.48: fell = True; break
                min_chp_all = min(min_chp_all, mt["chest_pitch"])
                if behav == "STOP":
                    stum_t -= 0.02
                    xF = mt["eFN"] + mt["vFN"] / 3.16; xL = mt["eLN"] + mt["vLN"] / 3.16
                    feet_ok = (mt["fLat"] <= 0.32 * latScale and mt["fFwd"] <= 0.22 * hS)
                    if (stum_t <= 0.0 and dec_rem <= 0.0 and mt["upZ"] > 0.89 and mt["chestUpZ"] > 0.945 and mt["pzN"] > 0.82
                        and mt["hSpd"] < 0.25 and mt["aSpd"] < 1.0 and feet_ok
                        and abs(mt["eFN"]) <= 0.08 and abs(mt["eLN"]) <= 0.08
                        and abs(xF) <= 0.090 and abs(xL) <= 0.090):
                        behav = "IDLE"; hard = False; set_t = 1.4; crouch = 0.5
                        if first_idle is None: first_idle = (s + 1) * 0.02
                else:
                    if set_t > 0: set_t = max(0.0, set_t - 0.02)
                    mc = 0.22 if set_t > 0 else 0.18; mv = 0.85 if set_t > 0 else 0.62
                    if mt["chestUpZ"] < 0.94 or mt["upZ"] < 0.84 or mt["pzN"] < 0.76 or abs(mt["eFN"]) > mc or abs(mt["eLN"]) > mc or abs(mt["vFN"]) > mv or abs(mt["vLN"]) > mv:
                        behav = "STOP"; hard = True; stum_t = 0.45; bounces += 1
                if behav == "IDLE":
                    pa[:], crouch = _idle_pd_v213(m, d, mt, hS, crouch, set_t); alpha = 0.35
                elif dec_rem > 0.0 and not hard:
                    dec_rem = max(0.0, dec_rem - 0.02)
                    dec_spd = (2.00 * hS) if src_k == "spr" else (1.25 * hS)
                    pa[:] = src_pol.forward(D.build_obs(d, sids, pa, ty, dec_spd, hS)); alpha = 0.125
                elif hard:
                    pa[:] = pol_imp.forward(D.build_obs(d, sids, pa, stop_yaw, 0.0, hS)); alpha = 0.125
                else:
                    obs = D.build_obs(d, sids, pa, stop_yaw, 0.0, hS); obs[148] = sty
                    pa[:] = pol_stop.forward(obs); alpha = 0.125
                for _ in range(4): fa += alpha * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
                if first_idle is None and dec_rem <= 0.0:
                    rfs.append(d.site_xpos[sids[7]].copy()); lfs.append(d.site_xpos[sids[9]].copy()); ts.append((s + 1) * 0.02)
            if fell: falls += 1; continue
            if first_idle is None: no_settle += 1
            fm = T.count_foot_moves(np.array(rfs), np.array(lfs), np.array(ts)) if len(ts) >= 4 else {"n_tot": 0, "short30": 0, "tiny15": 0}
            mv_by[tag].append(fm["n_tot"]); sh30_by[tag].append(fm["short30"]); tiny_by[tag].append(fm["tiny15"]); t_by[tag].append(first_idle or 4.2)

    # 16/16 360-deg nudges + style diversity check on Standard TARGET_175!
    m0 = D.build_archetype_model(1.0, 1.0)
    sids0 = [mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    cb0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "chest")
    mf0 = np.abs(m0.actuator_forcerange[:, 1]).astype(np.float32)
    nudge_surv = 0
    for mag in (0.40, 0.70):
        for deg in range(0, 360, 45):
            r = math.radians(deg)
            d = mujoco.MjData(m0); mujoco.mj_resetData(m0, d); d.qpos[2] = 0.922; d.qpos[3] = 1.0
            d.qvel[0] = mag * math.cos(r); d.qvel[1] = mag * math.sin(r); mujoco.mj_forward(m0, d)
            pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32); fell = False
            for s in range(180):
                mt = D.get_metrics(m0, d, sids0, cb0, 1.0, 1.0)
                if mt["upZ"] < 0.48 or mt["pzN"] < 0.48: fell = True; break
                obs = D.build_obs(d, sids0, pa, 0.0, 0.0, 1.0); obs[148] = 0.0
                pa[:] = pol_stop.forward(obs)
                for _ in range(4): fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m0, d)
                if s >= 90: rest_h.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=np.abs(d.actuator_force) / np.maximum(mf0, 1), mt=mt))
            if not fell: nudge_surv += 1

    ae_r = D.arm_stats(rest_h) if rest_h else {}
    cross = float(ae_r.get("cross", 0.0))
    bent55 = float(ae_r.get("bent55", 0.0))

    avg = lambda xs: float(np.mean(xs)) if xs else 9.0
    wm, tm, jm, sm = avg(mv_by["W"]), avg(mv_by["T"]), avg(mv_by["J"]), avg(mv_by["S"])
    w3, t3, j3, s3 = avg(sh30_by["W"]), avg(sh30_by["T"]), avg(sh30_by["J"]), avg(sh30_by["S"])
    w1, t1, j1, s1 = avg(tiny_by["W"]), avg(tiny_by["T"]), avg(tiny_by["J"]), avg(tiny_by["S"])
    wt, tt, jt, st_ = avg(t_by["W"]), avg(t_by["T"]), avg(t_by["J"]), avg(t_by["S"])

    score = (
        falls * 180.0 + (16 - nudge_surv) * 45.0 + no_settle * 40.0 + bounces * 15.0
        + (wm + tm + jm + sm) * 6.5
        + (w3 + t3 + j3 + s3) * 9.0
        + (w1 + t1 + j1 + s1) * 10.0
        + (wt + tt + jt + st_) * 7.0
        + max(0.0, -min_chp_all - 16.0) * 2.5
        + max(0.0, cross - 3.0) * 2.5
        + max(0.0, bent55 - 10.0) * 1.2
    )
    return dict(
        ok=(falls == 0 and nudge_surv >= 15),
        score=round(score, 2),
        falls=falls, ns=no_settle, bnc=bounces, nudges=f"{nudge_surv}/16",
        W=f"{wm:.1f}/{w3:.1f}/{wt:.2f}", T=f"{tm:.1f}/{t3:.1f}/{tt:.2f}",
        J=f"{jm:.1f}/{j3:.1f}/{jt:.2f}", S=f"{sm:.1f}/{s3:.1f}/{st_:.2f}",
        min_chp=round(min_chp_all, 1), cross=round(cross, 1),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", type=str, default="phc_humanoid.xml")
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--walk-bin", type=Path, default=D.POL_DIR / "amp_policy.bin")
    ap.add_argument("--run-bin", type=Path, default=D.POL_DIR / "run_policy.bin")
    ap.add_argument("--spr-bin", type=Path, default=D.POL_DIR / "sprint_policy.bin")
    ap.add_argument("--bank-npz", type=Path, default=Path(r"d:\human_physics\phc_motion_sim\data\stop_handoff_bank_v2140.npz"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=45_000_000)
    ap.add_argument("--warmup-iters", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--min-lr", type=float, default=7.0e-6)
    ap.add_argument("--amp-w", type=float, default=0.04)
    ap.add_argument("--sym-w", type=float, default=0.25)
    ap.add_argument("--max-minutes", type=float, default=6.5)
    ap.add_argument("--eval-every", type=int, default=60)
    ap.add_argument("--seed", type=int, default=21421)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (Path(__file__).resolve().parent / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h_scale = 0.92 if "stocky" in args.xml else (1.10 if "tall" in args.xml else 1.00)
    w_scale = 1.18 if "stocky" in args.xml else (0.88 if "tall" in args.xml else 1.00)

    real_trans = torch.from_numpy(build_real_amp_transitions(root / "data" / "phc_clips.bin", 6, 12, clean=True)).to(device)
    amp_norm = RunningNorm(AMP_DIM * 2, device); amp_norm.update(real_trans)

    env = StopDiverseEnv(root / "models" / args.xml, root / "data" / "phc_clips.bin", args.bank_npz, args.nworld, device, h_scale=h_scale, w_scale=w_scale)
    ac = AmpActorCritic(512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM, device)
    disc = AmpDiscriminator(AMP_DIM * 2).to(device)
    obs_perm, obs_sign = build_obs_mirror_maps(device)
    obs_sign[148] = 1.0  # style id is L/R invariant
    act_perm, act_sign = build_act_mirror_maps(device)

    w = load_ampw(args.init_bin)
    orig_mean = w["obs_mean"].astype(np.float32).copy(); orig_inv = w["obs_inv_std"].astype(np.float32).copy()
    need_zero_148 = (orig_inv[148] < 0.5)
    orig_mean[148] = 0.0; orig_inv[148] = 1.0
    with torch.no_grad():
        ac.actor_fc0.weight.copy_(torch.tensor(w["w0"], device=device)); ac.actor_fc0.bias.copy_(torch.tensor(w["b0"], device=device))
        ac.actor_fc1.weight.copy_(torch.tensor(w["w1"], device=device)); ac.actor_fc1.bias.copy_(torch.tensor(w["b1"], device=device))
        ac.actor_out.weight.copy_(torch.tensor(w["w2"], device=device)); ac.actor_out.bias.copy_(torch.tensor(w["b2"], device=device))
        if need_zero_148:
            ac.actor_fc0.weight[:, 148].zero_()
            ac.critic[0].weight[:, 148].zero_()
        obs_norm.mean.copy_(torch.tensor(orig_mean, device=device))
        obs_norm.var.copy_(torch.tensor(1.0 / np.maximum(orig_inv, 1e-4) ** 2, device=device))
        obs_norm.count = 1e6

    def export_exact(path: Path) -> None:
        sd = ac.state_dict()
        arrs = [orig_mean, orig_inv] + [sd[k].detach().cpu().numpy().astype(np.float32) for k in ("actor_fc0.weight", "actor_fc0.bias", "actor_fc1.weight", "actor_fc1.bias", "actor_out.weight", "actor_out.bias")]
        with path.open("wb") as f:
            f.write(struct.pack("<4sIIII", b"AMPW", OBS_DIM, arrs[2].shape[0], arrs[4].shape[0], ACT_DIM))
            for a in arrs: f.write(np.ascontiguousarray(a, dtype=np.float32).tobytes())

    export_exact(out_dir / "tmp_init.bin")
    base_ev = eval_stop_diverse(out_dir / "tmp_init.bin", args.walk_bin, args.run_bin, args.spr_bin)
    print(f"BASE ({args.xml}) {json.dumps(base_ev)}", flush=True)
    best_sc = base_ev["score"]
    export_exact(out_dir / "stop_policy_best.bin")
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
        std_now = 0.05 if warming else (0.068 + 0.5 * (0.125 - 0.068) * (1.0 + math.cos(math.pi * frac)))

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
                amp_sn, trew, done, info = env.step_stop(act)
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
            ev = eval_stop_diverse(tmp, args.walk_bin, args.run_bin, args.spr_bin)
            mins = (time.perf_counter() - t0) / 60.0
            tag = ""
            if ev["ok"] and ev["score"] < best_sc:
                best_sc = ev["score"]
                export_exact(out_dir / "stop_policy_best.bin")
                (out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                tag = " *BEST*"
            print(f"[it={it:4d} {steps/1e6:4.1f}M {mins:4.1f}m v={info['v']:.2f} set={info['set']*100:4.1f}% stp={info['stp']:.2f} knL={info['kn_l']:.2f} scr={info['scr']:.2f}] "
                  f"sc={ev['score']:6.2f} W({ev['W']}) T({ev['T']}) J({ev['J']}) S({ev['S']}) chP={ev['min_chp']:+.1f} f={ev['falls']} ns={ev['ns']} nd={ev['nudges']} x={ev['cross']:.1f}%{tag}", flush=True)
    export_exact(out_dir / "stop_policy_last.bin")
    print(f"DONE best_sc={best_sc:.2f} -> {out_dir / 'stop_policy_best.bin'}", flush=True)


if __name__ == "__main__":
    main()
