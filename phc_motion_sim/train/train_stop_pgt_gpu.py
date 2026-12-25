"""Pure-FP32 Planned Gait Termination (1-2 Step Crisp Stop) Trainer (149D AMPW, GPU Warp).

Fixes all measured defects of stop_policy.bin (stop_r4a) on Suite 3B:
  - WALK 0.90/1.25 taking 5-8 foot moves (3-6 tiny <=15cm floor-scraping shuffles!)
  - TallLean JOG 2.25 overshooting 2.45m (10 moves) with -26.2 deg backward chest arch
  - Stocky JOG 2.25 taking 11 moves (9 short shuffles)
  - Trained on stale v2.3.0 walk/run handoffs -> now uses fresh stop_handoff_bank_v2130.npz
    collected from current walk_r12_upright + jog_biomech_r12_std!

Key Biomechanical Design (100% pure physics, zero external forces):
  - Pure FP32 (ZERO bfloat16 autocast!) + 30-iter actor-frozen critic/disc warmup + env.reset_mask(done).
  - Penalizes BOTH lifted extra steps (>2 WALK / >3 JOG) AND low-lift floor scraping (z < 3.2cm & vxy > 0.06).
  - Explicit Hof Capture Point (XCoM = e + v/3.16) convergence to 0 inside narrow stance box.
  - Strict two-sided trunk/chest pitch band (eliminates -26.2 deg backward braking arch!).
  - Relaxed hanging arms (zero crossing, zero shZ twist) so calm stops need ZERO vestibular arm reflex.
  - Supports height/mass scaling (phc_humanoid.xml -> phc_humanoid_stocky.xml).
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


class StopPgtEnv(SpineStumbleEnv):
    def __init__(self, xml_path: Path, clips_bin: Path, bank_npz: Path, nworld: int,
                 device: torch.device, h_scale: float = 1.0) -> None:
        self.h_scale = float(h_scale)
        self.inv_h = 1.0 / max(0.5, self.h_scale)
        bk = np.load(str(bank_npz))
        self.bk_qpos = torch.from_numpy(bk["qpos"]).to(device)
        self.bk_qvel = torch.from_numpy(bk["qvel"]).to(device)
        self.bk_pa = torch.from_numpy(bk["prev_act"]).to(device)
        self.bk_spd = torch.from_numpy(bk["init_spd"]).to(device)
        self.n_bk = int(self.bk_qpos.shape[0])

        # Allocate subclass buffers BEFORE super().__init__
        self.init_spd = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.prev_r_d = torch.ones(nworld, dtype=torch.bool, device=device)
        self.prev_l_d = torch.ones(nworld, dtype=torch.bool, device=device)
        self.prev_rf_xy = torch.zeros((nworld, 2), dtype=torch.float32, device=device)
        self.prev_lf_xy = torch.zeros((nworld, 2), dtype=torch.float32, device=device)
        self.n_steps = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.cs_sid_l = 0; self.rh_sid_l = 0; self.lh_sid_l = 0
        super().__init__(xml_path, clips_bin, bank_npz, nworld, device, kick_max=1.15)
        self.cs_sid_l = int(self.site_ids[1].item())
        self.rh_sid_l = int(self.site_ids[3].item())
        self.lh_sid_l = int(self.site_ids[5].item())
        mr = mujoco.MjModel.from_xml_path(str(xml_path))
        def qa(n): return int(mr.jnt_qposadr[mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_JOINT, n)])
        self.arm_qa = [qa(n) for n in ("r_shoulder_y","r_shoulder_x","r_shoulder_z","r_elbow",
                                        "l_shoulder_y","l_shoulder_x","l_shoulder_z","l_elbow")]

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
        if idx.numel() == 0 or not hasattr(self, "bk_qpos") or not hasattr(self, "env_kind"):
            return
        k = int(idx.numel())
        u = torch.rand(k, device=self.device)
        # 64% fresh real walk_r12_upright / jog_biomech_r12_std handoffs, 24% 360-deg nudges, 12% calm stand
        m_ho = u < 0.64
        m_nd = (u >= 0.64) & (u < 0.88)
        m_st = u >= 0.88

        if m_ho.any():
            i0 = idx[m_ho]; k0 = int(i0.numel())
            pick = torch.randint(0, self.n_bk, (k0,), device=self.device)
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
            scale_v = 0.86 + 0.34 * torch.rand(k0, 1, device=self.device)
            qv[:, 0:2] *= scale_v
            self.qpos[i0] = qp; self.qvel[i0] = qv
            self.prev_act[i0] = pa; self.filt_act[i0] = pa; self.ctrl[i0] = pa * self.act_scale
            ch, sh = extract_heading_batch(qp[:, 3:7])
            self.target_yaw[i0] = torch.atan2(sh, ch)
            self.init_spd[i0] = self.bk_spd[pick] * scale_v.squeeze(-1)

        if m_nd.any():
            i1 = idx[m_nd]; k1 = int(i1.numel())
            yaw0 = torch.rand(k1, device=self.device) * (2.0 * math.pi) - math.pi
            lean = -0.15 + 0.28 * torch.rand(k1, device=self.device)
            cy, sy = torch.cos(0.5 * yaw0), torch.sin(0.5 * yaw0)
            cp, sp = torch.cos(0.5 * lean), torch.sin(0.5 * lean)
            self.qpos[i1, 0:2] = 0.0; self.qpos[i1, 2] = 0.922 * self.h_scale
            self.qpos[i1, 3] = cy * cp; self.qpos[i1, 4] = -sy * sp
            self.qpos[i1, 5] = cy * sp; self.qpos[i1, 6] = sy * cp
            self.qpos[i1, 7:40] = 0.0
            self.qvel[i1] = 0.0
            ang = yaw0 + (torch.rand(k1, device=self.device) * 2.0 * math.pi - math.pi)
            mag = (0.25 + 0.85 * torch.rand(k1, device=self.device)) * self.h_scale
            self.qvel[i1, 0] = mag * torch.cos(ang); self.qvel[i1, 1] = mag * torch.sin(ang)
            self.prev_act[i1] = 0.0; self.filt_act[i1] = 0.0; self.ctrl[i1] = 0.0
            self.target_yaw[i1] = yaw0
            self.init_spd[i1] = mag * self.inv_h

        if m_st.any():
            i2 = idx[m_st]; k2 = int(i2.numel())
            yaw0 = torch.rand(k2, device=self.device) * (2.0 * math.pi) - math.pi
            self.qpos[i2, 0:2] = 0.0; self.qpos[i2, 2] = 0.922 * self.h_scale
            self.qpos[i2, 3] = torch.cos(0.5 * yaw0); self.qpos[i2, 4] = 0.0
            self.qpos[i2, 5] = 0.0; self.qpos[i2, 6] = torch.sin(0.5 * yaw0)
            self.qpos[i2, 7:40] = torch.randn((k2, 33), device=self.device) * 0.03
            self.qvel[i2] = torch.randn((k2, 39), device=self.device) * 0.04
            self.prev_act[i2] = 0.0; self.filt_act[i2] = 0.0; self.ctrl[i2] = 0.0
            self.target_yaw[i2] = yaw0
            self.init_spd[i2] = 0.0

        self.target_speed[idx] = 0.0
        self.push_timer[idx] = 9999
        self.push_active[idx] = 0
        self.xfrc[idx] = 0.0
        self.n_steps[idx] = 0.0
        self.ep_steps[idx] = 0
        wp.capture_launch(self.fwd_graph)
        # Ensure scaled handoffs never penetrate floor
        min_fz = torch.minimum(self.site_xpos[idx, self.rf_sid, 2], self.site_xpos[idx, self.lf_sid, 2])
        penetrate = min_fz < 0.001
        if penetrate.any():
            ip = idx[penetrate]
            self.qpos[ip, 2] -= (min_fz[penetrate] - 0.002)
            wp.capture_launch(self.fwd_graph)
        rf = self.site_xpos[idx, self.rf_sid, :]; lf = self.site_xpos[idx, self.lf_sid, :]
        self.prev_rf_xy[idx] = rf[:, 0:2]; self.prev_lf_xy[idx] = lf[:, 0:2]
        self.prev_r_d[idx] = rf[:, 2] < 0.032 * self.h_scale
        self.prev_l_d[idx] = lf[:, 2] < 0.032 * self.h_scale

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
        rd = rf_z < 0.032; ld = lf_z < 0.032
        new_step = (rd & (~self.prev_r_d)) | (ld & (~self.prev_l_d))
        self.prev_r_d = rd; self.prev_l_d = ld
        self.n_steps += new_step.float()

        # Detect BOTH lifted extra steps AND low-lift floor-scraping slides!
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

        t_sec = (self.ep_steps.float() + 1.0) * 0.02
        t_grace = torch.where(self.init_spd >= 1.55, 0.60, 0.40)
        late = torch.clamp((t_sec - t_grace) / 0.35, 0.0, 1.0)

        # 1) Crisp braking + Capture Point (XCoM) convergence
        r_stop = 0.62 * torch.exp(-12.0 * vxy.pow(2)) + 0.40 * torch.exp(-3.4 * vxy.pow(2))
        r_xcom = 0.65 * torch.exp(-40.0 * (xcom_f.pow(2) + xcom_l.pow(2)))
        pen_late_v = (0.80 * late) * vxy.clamp(max=2.5)
        # 2) Strict 1-2 step budget (WALK <= 2, JOG <= 3) + anti-floor-scrape penalty!
        step_budget = torch.where(self.init_spd >= 1.55, 3.0, 2.0)
        pen_steps = 0.40 * new_step.float() * torch.clamp(self.n_steps - step_budget, min=0.0, max=5.0)
        pen_scrape = (0.30 + 0.45 * late) * scraping.clamp(max=1.5)

        # 3) Strict two-sided trunk/chest pitch band (kills -26.2 deg backward braking arch!)
        sp_p = ab_y + ch_y; sp_r = ab_x + ch_x
        world_ch_p = p_tilt + sp_p
        r_spine = 0.45 * torch.exp(-18.0 * (ab_y.pow(2) + ch_y.pow(2) + ab_x.pow(2) + ch_x.pow(2)))
        pen_spine = 0.90 * (
            torch.clamp(sp_p - 0.17, min=0.0).pow(2)
            + torch.clamp(-sp_p - 0.11, min=0.0).pow(2)
            + torch.clamp(-world_ch_p - 0.13, min=0.0).pow(2) * 1.4
            + torch.clamp(world_ch_p - 0.22, min=0.0).pow(2)
            + torch.clamp((r_tilt + sp_r).abs() - 0.15, min=0.0).pow(2)
        )

        # 4) Calm relaxed hanging arms (ZERO reflex flailing, ZERO shZ twist, ZERO crossing!)
        r_arms = (0.30 * torch.exp(-6.0 * ((rsy - 0.04).pow(2) + (lsy - 0.04).pow(2)))
                  + 0.25 * torch.exp(-10.0 * ((rsx + 0.11).pow(2) + (lsx - 0.11).pow(2)))
                  + 0.25 * torch.exp(-16.0 * (rsz.pow(2) + lsz.pow(2)))
                  + 0.20 * torch.exp(-8.0 * ((rel + 0.20).pow(2) + (lel + 0.20).pow(2))))
        cc = self.site_xpos[:, self.cs_sid_l, :]
        rh = self.site_xpos[:, self.rh_sid_l, :]; lh = self.site_xpos[:, self.lh_sid_l, :]
        hd = torch.norm(rh - lh, dim=-1) * self.inv_h
        pen_arms = 0.42 * (
            torch.clamp(rsz.abs() - 0.16, min=0.0) + torch.clamp(lsz.abs() - 0.16, min=0.0)
            + torch.clamp(rsx + 0.02, min=0.0) + torch.clamp(0.02 - lsx, min=0.0)
            + torch.clamp(-rel - 0.52, min=0.0) + torch.clamp(-lel - 0.52, min=0.0)
            + torch.clamp(0.32 - hd, min=0.0)
        )

        # 5) Exact v2.13.0 XCoM calm-settle box!
        r_gather = (0.45 * torch.exp(-22.0 * (f_lat - 0.23).clamp(min=0.0).pow(2))
                    * torch.exp(-28.0 * (f_fwd - 0.08).clamp(min=0.0).pow(2))
                    * torch.exp(-42.0 * (e_fwd.pow(2) + e_lat.pow(2))))
        settled = (
            (up_z > 0.90) & (pz > 0.82) & (vxy < 0.22) & (aspd < 0.95) &
            (f_lat <= 0.30) & (f_fwd <= 0.20) & (xcom_f.abs() <= 0.080) & (xcom_l.abs() <= 0.080) &
            (world_ch_p > -0.14) & (world_ch_p < 0.20)
        ).float()

        r_upright = 0.22 * torch.exp(-7.0 * (1.0 - up_z).clamp(min=0.0)) + 0.18 * torch.exp(-28.0 * (pz - 0.91).pow(2))
        r_calm = 0.14 * torch.exp(-0.0022 * self.qacc[:, 6:39].pow(2).mean(dim=-1) - 1.4 * act_rate_sq)

        r_raw = (
            r_stop + r_xcom + r_gather + r_spine + 0.34 * r_arms + r_upright + r_calm + 0.65 * settled
            - pen_late_v - pen_steps - pen_scrape - pen_spine - pen_arms
        )
        self.ep_steps += 1
        fell = (up_z < 0.45) | (pz < 0.48) | (~torch.isfinite(pz))
        done = fell | (self.ep_steps >= 200)
        r_total = torch.where(fell, torch.full_like(r_raw, -4.0), torch.clamp(r_raw, min=0.05))
        _, amp_feat = self.get_obs_and_amp()
        return amp_feat, r_total, done, dict(
            v=float(vxy.mean().item()), set=float(settled.mean().item()),
            stp=float(self.n_steps.mean().item()),
            ch_b=float(torch.rad2deg((-world_ch_p).clamp(min=0.0)).max().item()),
            scr=float(scraping.mean().item()),
            fall=float(fell.float().mean().item()),
        )


def _idle_pd_v213(m, d, mt, hS, crouch, settle_t):
    """Exact Horak-Nashner hip+ankle IDLE_PD from v2.13.0 prototype."""
    act = np.zeros(33, dtype=np.float32)
    pv = d.qvel
    eF, eL, vF, vL = mt["eFN"], mt["eLN"], mt["vFN"], mt["vLN"]
    pT, rT = mt["pTilt"], mt["rTilt"]
    xcomF = eF + vF / 3.16
    hipS = max(-0.22, min(0.22, 1.35 * (abs(xcomF) - 0.02) * (1.0 if xcomF > 0 else -1.0))) if abs(xcomF) > 0.02 else 0.0
    act[1] = (-0.55 * pT - 0.16 * float(pv[7]) - 0.30 * hipS) / D.ACT_SCALE[1]
    act[2] = (-0.45 * rT - 0.16 * float(pv[8])) / D.ACT_SCALE[2]
    act[4] = (-0.35 * pT - 0.12 * float(pv[10]) - 0.25 * hipS) / D.ACT_SCALE[4]
    act[5] = (-0.35 * rT - 0.12 * float(pv[11])) / D.ACT_SCALE[5]
    act[9] = 0.04 / D.ACT_SCALE[9]; act[10] = -0.07 / D.ACT_SCALE[10]; act[12] = -0.18 / D.ACT_SCALE[12]
    act[14] = 0.04 / D.ACT_SCALE[14]; act[15] = 0.07 / D.ACT_SCALE[15]; act[17] = -0.18 / D.ACT_SCALE[17]
    instab = max(0.0, min(1.0, (abs(eF) + abs(eL) - 0.03) * 8.0 + mt["hSpdN"] * 1.5 + max(0.0, settle_t / 1.4) * 0.6))
    crouch = crouch + (0.50 * instab - crouch) * 0.08
    kneeTgt = 0.04 + 0.32 * crouch
    hipTgt = -0.02 - 0.18 * crouch - hipS
    fwdFade = max(0.0, 1.0 - max(0.0, xcomF) / 0.05)
    ankComp = -0.14 * crouch * fwdFade
    ankY = max(-0.75, min(0.75, 10.5 * eF + 3.6 * vF + ankComp))
    ankX = max(-0.60, min(0.60, -6.0 * eL - 2.2 * vL))
    hipX = max(-0.35, min(0.35, 2.0 * eL + 0.9 * vL))
    act[19] = hipTgt / D.ACT_SCALE[19]; act[26] = hipTgt / D.ACT_SCALE[26]
    act[20] = (-0.015 + hipX) / D.ACT_SCALE[20]; act[27] = (0.015 + hipX) / D.ACT_SCALE[27]
    act[22] = kneeTgt / D.ACT_SCALE[22]; act[29] = kneeTgt / D.ACT_SCALE[29]
    act[23] = ankY / D.ACT_SCALE[23]; act[30] = ankY / D.ACT_SCALE[30]
    act[24] = ankX / D.ACT_SCALE[24]; act[31] = ankX / D.ACT_SCALE[31]
    return np.clip(act, -1.0, 1.0), crouch


def eval_stop_pgt(pol_bin: Path, walk_bin: Path, run_bin: Path) -> dict:
    """Exact Suite 3B evaluator (4 archetypes x WALK090/WALK125/JOG225 + 16 nudges + arms, zero calm-stop arm reflex)."""
    pol_stop = D.FastAmpw(pol_bin)
    pol_walk = D.FastAmpw(walk_bin)
    pol_run = D.FastAmpw(run_bin)
    pol_imp = D.FastAmpw(D.POL_DIR / "impact_policy.bin")

    falls = 0; bounces = 0; no_settle = 0
    w_moves, w_short, w_over, w_st = [], [], [], []
    j_moves, j_short, j_over, j_st = [], [], [], []
    min_chp_all = 99.0; max_chp_all = -99.0
    hs_stop = []

    for anm, hS, wS in T.ARCHS:
        m = D.build_archetype_model(hS, wS)
        sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
        mf = np.abs(m.actuator_forcerange[:, 1]).astype(np.float32)
        latScale = max(0.95, wS)
        for mode_nm, src_pol, spd, is_jog in (
            ("W090", pol_walk, 0.90, False),
            ("W125", pol_walk, 1.25, False),
            ("J225", pol_run,  2.25, True),
        ):
            d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
            d.qpos[2] = 0.922 * hS; d.qpos[3] = 1.0; d.qvel[0] = min(0.9, spd * 0.6) * hS
            mujoco.mj_forward(m, d)
            pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
            for _ in range(110):
                pa[:] = src_pol.forward(D.build_obs(d, sids, pa, 0.0, spd, hS))
                for _ in range(4): fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
            x0 = float(d.qpos[0])
            behav = "STOP"; hard = False; stum_t = 0.35 if is_jog else 0.25; set_t = 1.6; crouch = 0.0
            jog_decel_t = 0.14 if is_jog else 0.0
            first_idle = None; fell = False; min_chp = 99.0; max_chp = -99.0
            rfs, lfs, ts = [], [], []
            for s in range(200):  # 4.0s
                mt = D.get_metrics(m, d, sids, cb, hS, wS)
                if mt["upZ"] < 0.48 or mt["pzN"] < 0.48: fell = True; break
                min_chp = min(min_chp, mt["chest_pitch"]); max_chp = max(max_chp, mt["chest_pitch"])
                if behav == "STOP":
                    stum_t -= 0.02
                    xcomF = mt["eFN"] + mt["vFN"] / 3.16; xcomL = mt["eLN"] + mt["vLN"] / 3.16
                    feet_ok = (mt["fLat"] <= 0.32 * latScale and mt["fFwd"] <= 0.22 * hS)
                    if (stum_t <= 0.0 and jog_decel_t <= 0.0 and mt["upZ"] > 0.89 and mt["chestUpZ"] > 0.945 and mt["pzN"] > 0.82
                        and mt["hSpd"] < 0.25 and mt["aSpd"] < 1.0 and feet_ok
                        and abs(mt["eFN"]) <= 0.08 and abs(mt["eLN"]) <= 0.08
                        and abs(xcomF) <= 0.090 and abs(xcomL) <= 0.090):
                        behav = "IDLE"; hard = False; set_t = 1.4; crouch = 0.5
                        if first_idle is None: first_idle = (s + 1) * 0.02
                else:
                    if set_t > 0: set_t = max(0.0, set_t - 0.02)
                    mc = 0.22 if set_t > 0 else 0.18; mv = 0.85 if set_t > 0 else 0.62
                    tooW = (mt["fLat"] > 0.38 * latScale or mt["fFwd"] > 0.28 * hS)
                    if mt["chestUpZ"] < 0.94 or mt["upZ"] < 0.84 or mt["pzN"] < 0.76 or abs(mt["eFN"]) > mc or abs(mt["eLN"]) > mc or abs(mt["vFN"]) > mv or abs(mt["vLN"]) > mv or tooW:
                        behav = "STOP"; hard = True; stum_t = 0.45; bounces += 1
                if behav == "IDLE":
                    pa[:], crouch = _idle_pd_v213(m, d, mt, hS, crouch, set_t); alpha = 0.35
                elif jog_decel_t > 0.0 and not hard:
                    jog_decel_t = max(0.0, jog_decel_t - 0.02)
                    pa[:] = pol_run.forward(D.build_obs(d, sids, pa, 0.0, 1.25 * hS, hS)); alpha = 0.125
                elif hard:
                    pa[:] = pol_imp.forward(D.build_obs(d, sids, pa, 0.0, 0.0, hS)); alpha = 0.125
                else:
                    pa[:] = pol_stop.forward(D.build_obs(d, sids, pa, 0.0, 0.0, hS)); alpha = 0.125
                for _ in range(4): fa += alpha * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
                if first_idle is None:
                    rfs.append(d.site_xpos[sids[7]].copy()); lfs.append(d.site_xpos[sids[9]].copy()); ts.append((s+1)*0.02)
                if s >= 15 and behav == "STOP" and not hard and jog_decel_t <= 0.0:
                    hs_stop.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=np.abs(d.actuator_force)/np.maximum(mf,1), mt=mt))
            if fell:
                falls += 1; continue
            if first_idle is None: no_settle += 1
            fm = T.count_foot_moves(np.array(rfs), np.array(lfs), np.array(ts)) if len(ts) >= 4 else {"n_tot": 0, "tiny15": 0}
            over = float(d.qpos[0]) - x0
            min_chp_all = min(min_chp_all, min_chp); max_chp_all = max(max_chp_all, max_chp)
            if is_jog:
                j_moves.append(fm["n_tot"]); j_short.append(fm["tiny15"]); j_over.append(over); j_st.append(first_idle or 4.0)
            else:
                w_moves.append(fm["n_tot"]); w_short.append(fm["tiny15"]); w_over.append(over); w_st.append(first_idle or 4.0)

    # 16/16 360-deg nudges + rest arms
    m0 = D.build_archetype_model(1.0, 1.0)
    sids0 = [mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    cb0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "chest")
    mf0 = np.abs(m0.actuator_forcerange[:, 1]).astype(np.float32)
    nudge_surv = 0; rest_h = []
    for mag in (0.40, 0.70):
        for deg in range(0, 360, 45):
            r = math.radians(deg)
            d = mujoco.MjData(m0); mujoco.mj_resetData(m0, d); d.qpos[2]=0.922; d.qpos[3]=1.0
            d.qvel[0] = mag*math.cos(r); d.qvel[1] = mag*math.sin(r); mujoco.mj_forward(m0, d)
            pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32); fell = False
            for s in range(180):
                mt = D.get_metrics(m0, d, sids0, cb0, 1.0, 1.0)
                if mt["upZ"] < 0.48 or mt["pzN"] < 0.48: fell = True; break
                pa[:] = pol_stop.forward(D.build_obs(d, sids0, pa, 0.0, 0.0, 1.0))
                for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*D.ACT_SCALE; mujoco.mj_step(m0, d)
                if s >= 90: rest_h.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=np.abs(d.actuator_force)/np.maximum(mf0,1), mt=mt))
            if not fell: nudge_surv += 1

    ae_s = D.arm_stats(hs_stop) if hs_stop else {}
    ae_r = D.arm_stats(rest_h) if rest_h else {}
    cross = max(float(ae_s.get("cross", 0.0)), float(ae_r.get("cross", 0.0)))
    bent55 = max(float(ae_s.get("bent55", 0.0)), float(ae_r.get("bent55", 0.0)))

    wm = float(np.mean(w_moves)) if w_moves else 9.0
    ws = float(np.mean(w_short)) if w_short else 9.0
    wo = float(np.mean(w_over)) if w_over else 9.0
    wt = float(np.mean(w_st)) if w_st else 4.0
    jm = float(np.mean(j_moves)) if j_moves else 9.0
    js = float(np.mean(j_short)) if j_short else 9.0
    jo = float(np.mean(j_over)) if j_over else 9.0
    jt = float(np.mean(j_st)) if j_st else 4.0

    # Lower score is better!
    score = (
        falls * 150.0 + (16 - nudge_surv) * 45.0 + no_settle * 35.0 + bounces * 15.0
        + wm * 10.0 + ws * 12.0 + wo * 12.0 + wt * 14.0
        + jm * 6.0 + js * 8.0 + jo * 8.0 + jt * 8.0
        + max(0.0, -min_chp_all - 9.0) * 3.5
        + max(0.0, max_chp_all - 14.0) * 2.0
        + max(0.0, cross - 3.0) * 2.0
        + max(0.0, bent55 - 8.0) * 1.2
    )
    return dict(
        ok=(falls == 0 and nudge_surv >= 15),
        score=round(score, 2),
        falls=falls, ns=no_settle, bnc=bounces, nudges=f"{nudge_surv}/16",
        w_mv=round(wm, 2), w_sh=round(ws, 2), w_ov=round(wo, 2), w_t=round(wt, 2),
        j_mv=round(jm, 2), j_sh=round(js, 2), j_ov=round(jo, 2), j_t=round(jt, 2),
        min_chp=round(min_chp_all, 1), max_chp=round(max_chp_all, 1),
        cross=round(cross, 1), bent55=round(bent55, 1),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", type=str, default="phc_humanoid.xml")
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--walk-bin", type=Path, default=D.POL_DIR / "amp_policy.bin")
    ap.add_argument("--run-bin", type=Path, default=D.POL_DIR / "run_policy.bin")
    ap.add_argument("--bank-npz", type=Path, default=Path(r"d:\human_physics\phc_motion_sim\data\stop_handoff_bank_v2130.npz"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=40_000_000)
    ap.add_argument("--warmup-iters", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3.0e-5)
    ap.add_argument("--min-lr", type=float, default=6.0e-6)
    ap.add_argument("--amp-w", type=float, default=0.04)
    ap.add_argument("--sym-w", type=float, default=1.4)
    ap.add_argument("--max-minutes", type=float, default=6.5)
    ap.add_argument("--eval-every", type=int, default=60)
    ap.add_argument("--seed", type=int, default=21311)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (Path(__file__).resolve().parent / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h_scale = 0.92 if "stocky" in args.xml else (1.10 if "tall" in args.xml else 1.00)

    real_trans = torch.from_numpy(build_real_amp_transitions(root / "data" / "phc_clips.bin", 6, 12, clean=True)).to(device)
    amp_norm = RunningNorm(AMP_DIM * 2, device); amp_norm.update(real_trans)

    env = StopPgtEnv(root / "models" / args.xml, root / "data" / "phc_clips.bin", args.bank_npz, args.nworld, device, h_scale=h_scale)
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

    base_ev = eval_stop_pgt(args.init_bin, args.walk_bin, args.run_bin)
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
        std_now = 0.05 if warming else (0.065 + 0.5 * (0.115 - 0.065) * (1.0 + math.cos(math.pi * frac)))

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
            ev = eval_stop_pgt(tmp, args.walk_bin, args.run_bin)
            mins = (time.perf_counter() - t0) / 60.0
            tag = ""
            if ev["ok"] and ev["score"] < best_sc:
                best_sc = ev["score"]
                export_exact(out_dir / "stop_policy_best.bin")
                (out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                tag = " *BEST*"
            print(f"[it={it:4d} {steps/1e6:4.1f}M {mins:4.1f}m v={info['v']:.2f} set={info['set']*100:4.1f}% stp={info['stp']:.2f} scr={info['scr']:.2f} chb={info['ch_b']:4.1f}] "
                  f"sc={ev['score']:6.2f} W(mv={ev['w_mv']:.1f},sh={ev['w_sh']:.1f},ov={ev['w_ov']:.2f}m,t={ev['w_t']:.2f}s) "
                  f"J(mv={ev['j_mv']:.1f},sh={ev['j_sh']:.1f},ov={ev['j_ov']:.2f}m,t={ev['j_t']:.2f}s) "
                  f"chP=[{ev['min_chp']:+.1f},{ev['max_chp']:+.1f}] f={ev['falls']} b={ev['bnc']} nd={ev['nudges']} x={ev['cross']:.1f}%{tag}", flush=True)
    export_exact(out_dir / "stop_policy_last.bin")
    print(f"DONE best_sc={best_sc:.2f} -> {out_dir / 'stop_policy_best.bin'}", flush=True)


if __name__ == "__main__":
    main()
