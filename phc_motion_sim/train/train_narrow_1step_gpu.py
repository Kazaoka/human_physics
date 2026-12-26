"""Pure-FP32 Single-Step Wide->Narrow Weight-Shift-and-Close RL Trainer (149D AMPW, GPU Warp).

Teaches 100% pure-physics human wide->narrow stance narrowing across ALL lateral & diagonal splits,
post-getup stances, and post-ball-hit stances:
  Phase 1: Shift COM smoothly onto the designated planted stance foot (obs[148] = +1 L stance, -1 R stance)
  Phase 2: Lift the unweighted swing foot cleanly off the floor and bring it to shoulder-width & level in ONE step
  Phase 3: Equalize weight 50/50 bilaterally between both feet and hold calm upright stance with ZERO extra steps!

Key invariants:
  - Pure FP32 (ZERO bfloat16 autocast!) + 25-iter actor-frozen critic/disc warmup + env.reset_mask(done)
  - Zero-init obs[148] columns in actor_fc0 & critic[0] before enabling inv_std[148] = 1.0
  - Exact L/R mirror symmetry flips obs_sign[148] = -1.0 (L stance <-> R stance!)
  - Live evaluator tests ALL 20 lateral/diagonal wide stances + 8 Suite 2 wide stances across 4 archetypes!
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
from train_stumble_spine_gpu import SpineStumbleEnv


class NarrowOneStepEnv(SpineStumbleEnv):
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
        self.n_bk = int(self.bk_qpos.shape[0])

        # Allocate subclass buffers BEFORE super().__init__
        self.stance_side = torch.ones(nworld, dtype=torch.float32, device=device)  # +1=L stance/R swing, -1=R stance/L swing
        self.st_init_xy = torch.zeros((nworld, 2), dtype=torch.float32, device=device)
        self.sw_init_xy = torch.zeros((nworld, 2), dtype=torch.float32, device=device)
        self.prev_rf_xy = torch.zeros((nworld, 2), dtype=torch.float32, device=device)
        self.prev_lf_xy = torch.zeros((nworld, 2), dtype=torch.float32, device=device)
        self.prev_sw_d = torch.ones(nworld, dtype=torch.bool, device=device)
        self.prev_st_d = torch.ones(nworld, dtype=torch.bool, device=device)
        self.sw_lifted_peak = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.n_sw_steps = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.n_st_steps = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.was_wide = torch.ones(nworld, dtype=torch.bool, device=device)
        self.closed_ever = torch.zeros(nworld, dtype=torch.bool, device=device)
        self.cs_sid_l = 0; self.rh_sid_l = 0; self.lh_sid_l = 0
        self.chest_bid = 3

        super().__init__(xml_path, clips_bin, bank_npz, nworld, device, kick_max=0.0)
        self.cs_sid_l = int(self.site_ids[1].item())
        self.rh_sid_l = int(self.site_ids[3].item())
        self.lh_sid_l = int(self.site_ids[5].item())
        mr = mujoco.MjModel.from_xml_path(str(xml_path))
        self.chest_bid = int(mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_BODY, "chest"))
        def qa(n): return int(mr.jnt_qposadr[mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_JOINT, n)])
        self.arm_qa = [qa(n) for n in ("r_shoulder_y", "r_shoulder_x", "r_shoulder_z", "r_elbow",
                                        "l_shoulder_y", "l_shoulder_x", "l_shoulder_z", "l_elbow")]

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
        # Encode designated stance foot cleanly in obs[148]: +1.0 = L stance (close R), -1.0 = R stance (close L)!
        obs[:, 148] = self.stance_side
        return obs, amp

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0 or not hasattr(self, "bk_qpos") or not hasattr(self, "env_kind"):
            return
        k = int(idx.numel())
        u = torch.rand(k, device=self.device)
        m_w = u < 0.86
        m_n = ~m_w

        if m_w.any():
            i0 = idx[m_w]; k0 = int(i0.numel())
            pick = torch.randint(0, self.n_bk, (k0,), device=self.device)
            qp = self.bk_qpos[pick].clone(); qv = self.bk_qvel[pick].clone()
            pa = self.bk_pa[pick].clone()
            if abs(self.h_scale - 1.0) > 1e-4:
                qp[:, 2] *= self.h_scale
                qv[:, 0:3] *= self.h_scale
            # Random yaw rotation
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
            # Small realistic horizontal sway noise
            qv[:, 0:2] += torch.randn((k0, 2), device=self.device) * (0.06 * self.h_scale)
            self.qpos[i0] = qp; self.qvel[i0] = qv
            self.prev_act[i0] = pa; self.filt_act[i0] = pa; self.ctrl[i0] = pa * self.act_scale
            ch, sh = extract_heading_batch(qp[:, 3:7])
            self.target_yaw[i0] = torch.atan2(sh, ch)
            self.was_wide[i0] = True

        if m_n.any():
            i1 = idx[m_n]; k1 = int(i1.numel())
            yaw0 = torch.rand(k1, device=self.device) * (2.0 * math.pi) - math.pi
            self.qpos[i1, 0:2] = 0.0; self.qpos[i1, 2] = 0.922 * self.h_scale
            self.qpos[i1, 3] = torch.cos(0.5 * yaw0); self.qpos[i1, 4:6] = 0.0; self.qpos[i1, 6] = torch.sin(0.5 * yaw0)
            self.qpos[i1, 7:40] = torch.randn((k1, 33), device=self.device) * 0.03
            self.qvel[i1] = torch.randn((k1, 39), device=self.device) * 0.05
            self.prev_act[i1] = 0.0; self.filt_act[i1] = 0.0; self.ctrl[i1] = 0.0
            self.target_yaw[i1] = yaw0
            self.was_wide[i1] = False

        self.target_speed[idx] = 0.0
        self.push_timer[idx] = 9999
        self.push_active[idx] = 0
        self.xfrc[idx] = 0.0
        self.ep_steps[idx] = 0
        wp.capture_launch(self.fwd_graph)

        min_fz = torch.minimum(self.site_xpos[idx, self.rf_sid, 2], self.site_xpos[idx, self.lf_sid, 2])
        pen = min_fz < 0.001
        if pen.any():
            ip = idx[pen]
            self.qpos[ip, 2] -= (min_fz[pen] - 0.002)
            wp.capture_launch(self.fwd_graph)

        # Designate stance foot (+1 L stance, -1 R stance):
        # On fore-aft split (>8cm), prefer front foot (natural step-up!); else 70% closer foot / 30% random!
        rf = self.site_xpos[idx, self.rf_sid, :]; lf = self.site_xpos[idx, self.lf_sid, :]
        ppos = self.qpos[idx, 0:3]
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        rf_p = rf[:, 0] * ch + rf[:, 1] * sh
        lf_p = lf[:, 0] * ch + lf[:, 1] * sh
        f_fwd = (rf_p - lf_p).abs()
        front_side = torch.where(lf_p > rf_p, torch.ones_like(f_fwd), -torch.ones_like(f_fwd))
        d_l = torch.hypot(ppos[:, 0] - lf[:, 0], ppos[:, 1] - lf[:, 1])
        d_r = torch.hypot(ppos[:, 0] - rf[:, 0], ppos[:, 1] - rf[:, 1])
        near_side = torch.where(d_l <= d_r, torch.ones_like(f_fwd), -torch.ones_like(f_fwd))
        rand_side = torch.where(torch.rand(k, device=self.device) < 0.5, torch.ones_like(f_fwd), -torch.ones_like(f_fwd))
        side_no_fwd = torch.where(torch.rand(k, device=self.device) < 0.70, near_side, rand_side)
        side = torch.where(f_fwd > 0.08 * self.h_scale, front_side, side_no_fwd)
        self.stance_side[idx] = side

        st_xy = torch.where(side.unsqueeze(-1) > 0, lf[:, 0:2], rf[:, 0:2])
        sw_xy = torch.where(side.unsqueeze(-1) > 0, rf[:, 0:2], lf[:, 0:2])
        self.st_init_xy[idx] = st_xy
        self.sw_init_xy[idx] = sw_xy
        self.prev_rf_xy[idx] = rf[:, 0:2]; self.prev_lf_xy[idx] = lf[:, 0:2]
        st_z = torch.where(side > 0, lf[:, 2], rf[:, 2]) * self.inv_h
        sw_z = torch.where(side > 0, rf[:, 2], lf[:, 2]) * self.inv_h
        self.prev_st_d[idx] = st_z < 0.032
        self.prev_sw_d[idx] = sw_z < 0.032
        self.sw_lifted_peak[idx] = 0.0
        self.n_sw_steps[idx] = 0.0
        self.n_st_steps[idx] = 0.0
        self.closed_ever[idx] = ~self.was_wide[idx]

    @torch.no_grad()
    def step_narrow(self, actions: torch.Tensor):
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

        l_st = self.stance_side > 0
        st_p = torch.where(l_st.unsqueeze(-1), lf, rf)
        sw_p = torch.where(l_st.unsqueeze(-1), rf, lf)
        st_vxy = torch.where(l_st, lf_vxy, rf_vxy)
        sw_vxy = torch.where(l_st, rf_vxy, lf_vxy)
        st_z = st_p[:, 2] * self.inv_h
        sw_z = sw_p[:, 2] * self.inv_h

        st_d = st_z < 0.032; sw_d = sw_z < 0.032
        new_st_td = st_d & (~self.prev_st_d)
        new_sw_td = sw_d & (~self.prev_sw_d)
        self.prev_st_d = st_d; self.prev_sw_d = sw_d
        self.n_st_steps += new_st_td.float()
        self.n_sw_steps += new_sw_td.float()
        self.sw_lifted_peak = torch.maximum(self.sw_lifted_peak, sw_z)

        # Planted stance foot slip from initial position!
        d_st_slip = torch.hypot(st_p[:, 0] - self.st_init_xy[:, 0], st_p[:, 1] - self.st_init_xy[:, 1]) * self.inv_h

        # Foot separation & COM errors
        dfx = rf[:, 0] - lf[:, 0]; dfy = rf[:, 1] - lf[:, 1]
        f_lat = (-dfx * sh + dfy * ch).abs() * self.inv_h
        f_fwd = (dfx * ch + dfy * sh).abs() * self.inv_h
        cdx = ppos[:, 0] - 0.5 * (rf[:, 0] + lf[:, 0]); cdy = ppos[:, 1] - 0.5 * (rf[:, 1] + lf[:, 1])
        e_fwd = (cdx * ch + cdy * sh) * self.inv_h
        e_lat = (-cdx * sh + cdy * ch) * self.inv_h
        xcom_f = e_fwd + v_fwd / 3.16
        xcom_l = e_lat + v_lat / 3.16

        # COM distance to planted stance foot
        d_com_st = torch.hypot(ppos[:, 0] - st_p[:, 0], ppos[:, 1] - st_p[:, 1]) * self.inv_h

        # Target lateral width ~0.23*latScale/hS (never foot-crossing <0.14!)
        tgt_w = 0.23 * self.lat_scale * self.inv_h
        is_narrow = (f_lat <= 0.30 * self.lat_scale * self.inv_h) & (f_lat >= 0.13) & (f_fwd <= 0.14)
        self.closed_ever = self.closed_ever | (is_narrow & sw_d)
        closing_f = (~self.closed_ever).float()
        closed_f = self.closed_ever.float()

        # Spine & arms
        ab_y = self.qpos[:, self.ab_y_qa]; ch_y = self.qpos[:, self.ch_y_qa]
        ab_x = self.qpos[:, self.ab_x_qa]; ch_x = self.qpos[:, self.ch_x_qa]
        rsy, rsx, rsz, rel, lsy, lsx, lsz, lel = [self.qpos[:, qa] for qa in self.arm_qa]
        world_ch_p = p_tilt + ab_y + ch_y
        world_ch_r = r_tilt + ab_x + ch_x

        # Phase 1: Weight shift onto stance foot before/during lift
        r_shift = closing_f * 0.65 * torch.exp(-24.0 * (d_com_st - 0.04).clamp(min=0.0).pow(2))

        # Phase 2: Close swing foot to (tgt_w, 0.00) WITH clean airborne lift (NO floor dragging!)
        lat_err = (f_lat - tgt_w).abs()
        r_close = (0.85 * torch.exp(-20.0 * lat_err.pow(2) - 24.0 * f_fwd.pow(2))
                   - 0.60 * torch.clamp(0.14 - f_lat, min=0.0))
        sw_moving = (sw_vxy > 0.20).float()
        r_lift = closing_f * sw_moving * 0.55 * torch.clamp((sw_z - 0.018) / 0.065, 0.0, 1.0)
        pen_sw_scrape = (0.65 * (sw_z < 0.026).float() * torch.clamp(sw_vxy - 0.08, min=0.0, max=1.5))

        # IRONCLAD stance foot anchor: NEVER lift or slide the planted stance foot!
        pen_st_slip = (
            6.5 * torch.clamp(d_st_slip - 0.022, min=0.0, max=0.50)
            + 2.0 * (~st_d).float()
            + 1.0 * torch.clamp(st_vxy - 0.07, min=0.0, max=1.5)
        )
        # IRONCLAD 1-step budget: ZERO stance steps, at most 1 swing step!
        pen_extra_steps = (
            2.2 * new_sw_td.float() * torch.clamp(self.n_sw_steps - 1.0, min=0.0, max=4.0)
            + 3.0 * new_st_td.float()
            + 0.45 * closed_f * (~sw_d).float()  # once closed, KEEP BOTH FEET PLANTED!
        )

        # Phase 3: Exact 50/50 bilateral weight equalization + calm stillness once closed!
        r_bilat = closed_f * (
            1.10 * torch.exp(-52.0 * (e_fwd.pow(2) + e_lat.pow(2))) * torch.exp(-12.0 * vxy.pow(2))
            + 0.45 * torch.exp(-42.0 * (xcom_f.pow(2) + xcom_l.pow(2)))
        )
        settled = (
            is_narrow & sw_d & st_d & (up_z > 0.90) & (pz > 0.82) & (vxy < 0.16) & (aspd < 0.80) &
            (xcom_f.abs() <= 0.065) & (xcom_l.abs() <= 0.065) & (d_st_slip <= 0.075) &
            (world_ch_p.abs() < 0.18) & (world_ch_r.abs() < 0.18)
        ).float()
        clean_1step_bonus = (
            self.was_wide & is_narrow & sw_d & st_d & (self.sw_lifted_peak >= 0.045) &
            (self.n_sw_steps <= 1.0) & (self.n_st_steps == 0.0) & (d_st_slip <= 0.075)
        ).float()

        # Heading preservation (don't spin around while narrowing!)
        yaw_cur = torch.atan2(sh, ch)
        dyaw = torch.atan2(torch.sin(yaw_cur - self.target_yaw), torch.cos(yaw_cur - self.target_yaw))
        r_yaw = 0.25 * torch.exp(-8.0 * dyaw.pow(2))

        # Calm upright torso & relaxed hanging arms (zero flail/crossing!)
        r_spine = 0.38 * torch.exp(-12.0 * (world_ch_p.pow(2) + world_ch_r.pow(2)))
        pen_spine = 0.70 * (
            torch.clamp(world_ch_p.abs() - 0.18, min=0.0).pow(2)
            + torch.clamp(world_ch_r.abs() - 0.20, min=0.0).pow(2)
        )
        r_arms = (0.28 * torch.exp(-5.0 * ((rsy - 0.04).pow(2) + (lsy - 0.04).pow(2)))
                  + 0.24 * torch.exp(-8.0 * ((rsx + 0.10).pow(2) + (lsx - 0.10).pow(2)))
                  + 0.24 * torch.exp(-14.0 * (rsz.pow(2) + lsz.pow(2)))
                  + 0.24 * torch.exp(-7.0 * ((rel + 0.20).pow(2) + (lel + 0.20).pow(2))))
        rh = self.site_xpos[:, self.rh_sid_l, :]; lh = self.site_xpos[:, self.lh_sid_l, :]
        hd = torch.norm(rh - lh, dim=-1) * self.inv_h
        pen_arms = 0.35 * (
            torch.clamp(rsz.abs() - 0.20, min=0.0) + torch.clamp(lsz.abs() - 0.20, min=0.0)
            + torch.clamp(0.30 - hd, min=0.0)
        )
        r_calm = 0.16 * torch.exp(-0.0020 * self.qacc[:, 6:39].pow(2).mean(dim=-1) - 1.5 * act_rate_sq)
        r_up = 0.20 * torch.exp(-7.0 * (1.0 - up_z).clamp(min=0.0)) + 0.14 * closed_f * torch.exp(-26.0 * (pz - 0.91).pow(2))

        r_raw = (
            r_shift + r_close + r_lift + r_bilat + r_yaw + r_spine + 0.32 * r_arms + r_calm + r_up
            + 0.95 * settled + 0.45 * clean_1step_bonus
            - pen_sw_scrape - pen_st_slip - pen_extra_steps - pen_spine - pen_arms
        )
        self.ep_steps += 1
        fell = (up_z < 0.48) | (pz < 0.50) | (~torch.isfinite(pz))
        done = fell | (self.ep_steps >= 120)
        r_total = torch.where(fell, torch.full_like(r_raw, -4.5), torch.clamp(r_raw, min=0.02))
        _, amp_feat = self.get_obs_and_amp()
        return amp_feat, r_total, done, dict(
            slip=float(d_st_slip.mean().item() * 100.0),
            peak=float(self.sw_lifted_peak.mean().item() * 100.0),
            sw_s=float(self.n_sw_steps.mean().item()),
            st_s=float(self.n_st_steps.mean().item()),
            set=float(settled.mean().item() * 100.0),
            c1=float(clean_1step_bonus.mean().item() * 100.0),
            fall=float(fell.float().mean().item()),
        )


def eval_narrow_1step(pol_bin: Path) -> dict:
    """Evaluate narrow_policy on ALL 20 lateral+diagonal stances + 8 Suite 2 wide stances across 4 archetypes!"""
    pol = D.FastAmpw(pol_bin)
    cases = [
        # 5 lateral + diagonal splits (20 trials)
        (0.36, 0.00), (0.42, 0.12), (0.44, 0.22), (0.48, 0.26), (0.52, 0.20),
        # 2 Suite 2 wide splits (8 trials)
        (0.46, 0.00), (0.56, 0.00),
    ]
    falls = 0; ss20 = 0; ss8 = 0
    slips, sw_moves, peaks, times, n_mv_list = [], [], [], [], []
    for anm, hS, wS in T.ARCHS:
        m = D.build_archetype_model(hS, wS)
        sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
        latScale = 1.0 + 0.35 * (wS - 1.0)
        for ci, (fLat_t, fFwd_t) in enumerate(cases):
            d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
            hip_x = math.asin(max(-0.5, min(0.5, (fLat_t - 0.21 * wS) / (2.0 * 0.83 * hS))))
            hip_y = math.asin(max(-0.4, min(0.4, fFwd_t / (2.0 * 0.83 * hS))))
            d.qpos[7+20] = -hip_x; d.qpos[7+27] = hip_x
            d.qpos[7+24] =  hip_x; d.qpos[7+31] = -hip_x
            d.qpos[7+19] = -hip_y; d.qpos[7+26] =  hip_y
            d.qpos[7+23] =  hip_y; d.qpos[7+30] = -hip_y
            d.qpos[2] = 0.945 * hS * math.cos(max(hip_x, hip_y))
            mujoco.mj_forward(m, d)
            min_z = min(float(d.site_xpos[sids[7]][2]), float(d.site_xpos[sids[9]][2]))
            d.qpos[2] -= (min_z - 0.002); mujoco.mj_forward(m, d)

            # Choose stance side identically to runtime C++: front foot on fore-aft split, else L stance (+1)
            side = -1.0 if fFwd_t > 0.08 * hS else 1.0
            rf0 = d.site_xpos[sids[7]].copy(); lf0 = d.site_xpos[sids[9]].copy()
            pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
            rfs, lfs, ts = [], [], []
            fell = False; done_t = None; sw_pk = 0.0
            for s in range(130):  # 2.6s
                mt = D.get_metrics(m, d, sids, cb, hS, wS)
                if mt["upZ"] < 0.55 or mt["pzN"] < 0.52: fell = True; break
                obs = D.build_obs(d, sids, pa, 0.0, 0.0, hS)
                obs[148] = side
                pa[:] = pol.forward(obs)
                for _ in range(4): fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
                rf = d.site_xpos[sids[7]].copy(); lf = d.site_xpos[sids[9]].copy()
                rfs.append(rf); lfs.append(lf); ts.append((s + 1) * 0.02)
                sw_z = (rf[2] if side > 0 else lf[2]) / hS
                sw_pk = max(sw_pk, float(sw_z))
                if done_t is None and s >= 12:
                    mt2 = D.get_metrics(m, d, sids, cb, hS, wS)
                    xF = mt2["eFN"] + mt2["vFN"] / 3.16; xL = mt2["eLN"] + mt2["vLN"] / 3.16
                    if (mt2["upZ"] > 0.89 and mt2["chestUpZ"] > 0.94 and mt2["hSpd"] < 0.22 and
                        mt2["fLat"] <= 0.32 * latScale and mt2["fFwd"] <= 0.18 * hS and
                        abs(xF) <= 0.085 and abs(xL) <= 0.085):
                        done_t = (s + 1) * 0.02
            if fell:
                falls += 1; continue
            mt_end = D.get_metrics(m, d, sids, cb, hS, wS)
            r_d = float(np.linalg.norm(rfs[-1][:2] - rf0[:2])) * 100.0
            l_d = float(np.linalg.norm(lfs[-1][:2] - lf0[:2])) * 100.0
            st_slip = l_d if side > 0 else r_d
            sw_disp = r_d if side > 0 else l_d
            fm = T.count_foot_moves(np.array(rfs), np.array(lfs), np.array(ts))
            slips.append(st_slip); sw_moves.append(sw_disp); peaks.append(sw_pk * 100.0)
            times.append(done_t or 2.6); n_mv_list.append(fm["n_tot"])
            is_1step = (
                done_t is not None and st_slip < 8.5 and sw_disp > 8.0 and sw_pk >= 0.038 and
                fm["n_tot"] <= 2 and mt_end["fLat"] <= 0.33 * latScale and mt_end["fFwd"] <= 0.19 * hS
            )
            if ci < 5 and is_1step: ss20 += 1
            if ci >= 5 and is_1step: ss8 += 1

    m_slip = float(np.mean(slips)) if slips else 99.0
    m_pk = float(np.mean(peaks)) if peaks else 0.0
    m_t = float(np.mean(times)) if times else 2.6
    m_mv = float(np.mean(n_mv_list)) if n_mv_list else 9.0
    score = (
        falls * 200.0 + (20 - ss20) * 18.0 + (8 - ss8) * 22.0
        + m_slip * 2.5 + max(0.0, 6.0 - m_pk) * 3.0 + m_mv * 8.0 + m_t * 10.0
    )
    return dict(
        ok=(falls == 0),
        score=round(score, 2),
        falls=falls, ss20=ss20, ss8=ss8,
        slip_cm=round(m_slip, 1), peak_cm=round(m_pk, 1),
        mv=round(m_mv, 2), t=round(m_t, 2),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", type=str, default="phc_humanoid.xml")
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--bank-npz", type=Path, default=Path(r"d:\human_physics\phc_motion_sim\data\wide_stance_bank_v2140.npz"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=35_000_000)
    ap.add_argument("--warmup-iters", type=int, default=25)
    ap.add_argument("--lr", type=float, default=4.5e-5)
    ap.add_argument("--min-lr", type=float, default=8.0e-6)
    ap.add_argument("--amp-w", type=float, default=0.04)
    ap.add_argument("--sym-w", type=float, default=1.2)
    ap.add_argument("--max-minutes", type=float, default=5.0)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=21411)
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

    env = NarrowOneStepEnv(root / "models" / args.xml, root / "data" / "phc_clips.bin", args.bank_npz, args.nworld, device, h_scale=h_scale, w_scale=w_scale)
    ac = AmpActorCritic(512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM, device)
    disc = AmpDiscriminator(AMP_DIM * 2).to(device)
    obs_perm, obs_sign = build_obs_mirror_maps(device)
    # CRITICAL: Mirroring L<->R flips stance_side (+1 L stance <-> -1 R stance) in obs[148]!
    obs_sign[148] = -1.0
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
            # Zero-init obs[148] input weights before enabling inv_std[148]=1.0 (Lesson #14!)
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
    base_ev = eval_narrow_1step(out_dir / "tmp_init.bin")
    print(f"BASE ({args.xml}) {json.dumps(base_ev)}", flush=True)
    best_sc = base_ev["score"]
    export_exact(out_dir / "narrow_policy_best.bin")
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
        std_now = 0.05 if warming else (0.065 + 0.5 * (0.125 - 0.065) * (1.0 + math.cos(math.pi * frac)))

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
                amp_sn, trew, done, info = env.step_narrow(act)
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
            ev = eval_narrow_1step(tmp)
            mins = (time.perf_counter() - t0) / 60.0
            tag = ""
            if ev["ok"] and ev["score"] < best_sc:
                best_sc = ev["score"]
                export_exact(out_dir / "narrow_policy_best.bin")
                (out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                tag = " *BEST*"
            print(f"[it={it:4d} {steps/1e6:4.1f}M {mins:4.1f}m slip={info['slip']:4.1f}cm pk={info['peak']:4.1f}cm sw={info['sw_s']:.2f} st={info['st_s']:.2f} c1={info['c1']:4.1f}%] "
                  f"sc={ev['score']:6.2f} ss20={ev['ss20']:2d}/20 ss8={ev['ss8']}/8 slip={ev['slip_cm']:4.1f}cm pk={ev['peak_cm']:4.1f}cm mv={ev['mv']:.2f} t={ev['t']:.2f}s f={ev['falls']}{tag}", flush=True)
    export_exact(out_dir / "narrow_policy_last.bin")
    print(f"DONE best_sc={best_sc:.2f} -> {out_dir / 'narrow_policy_best.bin'}", flush=True)


if __name__ == "__main__":
    main()
