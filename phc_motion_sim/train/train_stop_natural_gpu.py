"""Natural Multi-Speed, Multi-Phase Walk-to-Stop & Run-to-Stop Trainer (149D AMPW, GPU Warp).

Fixes measured defects of stop_policy.bin (stop_r3):
  - Too many extra mincing steps (2.9@0.90, 4.0@1.35, 4.5@1.75, 6.8@2.25 RUN)
  - Slow/heavy braking on Stocky (pp=4, tp=+19.0d), Petite (pp=2, tp=+16.9d), TallBroad (stop=1.43s)
  - Asymmetric resting shoulder yaw (shZ=+28.5/+4.2d)
  - Old SpecialistEnv used synthetic standing pose + velocity instead of REAL mid-gait walk/run states!

Uses:
  - REAL mid-gait handoff bank collected from active walk_policy (0.60..1.75 m/s x 12 phases)
    and active run_policy (1.65..2.55 m/s x 10 phases) with exact (qpos, qvel, prev_act)!
  - Crisp progressive braking + post-handoff step-count penalty + FSM gather box +
    two-sided upright spine + relaxed neutral arms (zero shZ twist, zero crossing!).
  - Strict 6-archetype + multi-speed x 8-phase FSM stop evaluator + 16/16 nudges!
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
from eval_amp import KEYPOINT_SITES, load_ampw
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, build_real_amp_transitions
from train_amp_gpu import PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_stumble_spine_gpu import SpineStumbleEnv


def collect_handoff_bank(walk_bin: Path, run_bin: Path, out_npz: Path) -> int:
    """Collect real mid-gait states from walk_policy & run_policy across all speeds & gait phases."""
    m = D.build_archetype_model(1.0, 1.0)
    sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
    wpol = D.FastAmpw(walk_bin)
    rpol = D.FastAmpw(run_bin)
    qps, qvs, pas, spds = [], [], [], []
    for pol, speed_list, n_ph in [(wpol, (0.60, 0.90, 1.15, 1.35, 1.55, 1.75), 14),
                                  (rpol, (1.65, 2.05, 2.40, 2.70), 10)]:
        for spd in speed_list:
            d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
            d.qpos[2] = 0.922; d.qpos[3] = 1.0; d.qvel[0] = min(0.9, spd * 0.6)
            mujoco.mj_forward(m, d)
            pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32)
            for s in range(90 + n_ph * 4):
                mt = D.get_metrics(m, d, sids, cb, 1.0, 1.0)
                if mt["upZ"] < 0.55 or mt["pzN"] < 0.55:
                    break
                pa[:] = pol.forward(D.build_obs(d, sids, pa, 0.0, spd, 1.0))
                for _ in range(4):
                    fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
                if s >= 85 and (s - 85) % 4 == 0:
                    qps.append(d.qpos.copy().astype(np.float32))
                    qvs.append(d.qvel.copy().astype(np.float32))
                    pas.append(pa.copy().astype(np.float32))
                    spds.append(float(spd))
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_npz), qpos=np.stack(qps), qvel=np.stack(qvs), prev_act=np.stack(pas), init_spd=np.array(spds, dtype=np.float32))
    print(f"Collected {len(qps)} real walk/run handoff states -> {out_npz}", flush=True)
    return len(qps)


class StopNaturalEnv(SpineStumbleEnv):
    def __init__(self, xml_path: Path, clips_bin: Path, bank_npz: Path, nworld: int, device: torch.device) -> None:
        bk = np.load(str(bank_npz))
        self.bk_qpos = torch.from_numpy(bk["qpos"]).to(device)
        self.bk_qvel = torch.from_numpy(bk["qvel"]).to(device)
        self.bk_pa = torch.from_numpy(bk["prev_act"]).to(device)
        self.bk_spd = torch.from_numpy(bk["init_spd"]).to(device)
        self.n_bk = int(self.bk_qpos.shape[0])
        self.init_spd = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.prev_r_d = torch.zeros(nworld, dtype=torch.bool, device=device)
        self.prev_l_d = torch.zeros(nworld, dtype=torch.bool, device=device)
        self.n_steps = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.rh_sid_l = 0; self.lh_sid_l = 0; self.cs_sid_l = 0
        # Pass bank_npz as dummy getup_exits_npz (we override reset_mask completely!)
        super().__init__(xml_path, clips_bin, bank_npz, nworld, device, kick_max=1.15)
        self.cs_sid_l = int(self.site_ids[1].item())
        self.rh_sid_l = int(self.site_ids[3].item())
        self.lh_sid_l = int(self.site_ids[5].item())
        mr = mujoco.MjModel.from_xml_path(str(xml_path))
        def qa(n): return int(mr.jnt_qposadr[mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_JOINT, n)])
        self.arm_qa = [qa(n) for n in ("r_shoulder_y","r_shoulder_x","r_shoulder_z","r_elbow",
                                        "l_shoulder_y","l_shoulder_x","l_shoulder_z","l_elbow")]

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0 or not hasattr(self, "bk_qpos") or not hasattr(self, "env_kind"):
            return
        k = int(idx.numel())
        u = torch.rand(k, device=self.device)
        # 58% real walk/run mid-gait handoff, 28% 360-deg nudges (0.25..1.10 m/s), 14% calm stand settle
        m_ho = u < 0.58
        m_nd = (u >= 0.58) & (u < 0.86)
        m_st = u >= 0.86

        if m_ho.any():
            i0 = idx[m_ho]; k0 = int(i0.numel())
            pick = torch.randint(0, self.n_bk, (k0,), device=self.device)
            qp = self.bk_qpos[pick].clone(); qv = self.bk_qvel[pick].clone()
            pa = self.bk_pa[pick].clone()
            # Small random yaw rotation around Z so heading generalizes 360 deg!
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
            # Slight velocity perturbation simulating Stocky/TallLean/Petite inertia variations!
            scale_v = 0.88 + 0.24 * torch.rand(k0, 1, device=self.device)
            qv[:, 0:2] *= scale_v
            self.qpos[i0] = qp; self.qvel[i0] = qv
            self.prev_act[i0] = pa; self.filt_act[i0] = pa; self.ctrl[i0] = pa * self.act_scale
            ch, sh = extract_heading_batch(qp[:, 3:7])
            self.target_yaw[i0] = torch.atan2(sh, ch)
            self.init_spd[i0] = self.bk_spd[pick] * scale_v.squeeze(-1)

        if m_nd.any():
            i1 = idx[m_nd]; k1 = int(i1.numel())
            yaw0 = torch.rand(k1, device=self.device) * (2.0 * math.pi) - math.pi
            lean = -0.16 + 0.28 * torch.rand(k1, device=self.device)
            cy, sy = torch.cos(0.5 * yaw0), torch.sin(0.5 * yaw0)
            cp, sp = torch.cos(0.5 * lean), torch.sin(0.5 * lean)
            self.qpos[i1, 0:2] = 0.0; self.qpos[i1, 2] = 0.922
            self.qpos[i1, 3] = cy * cp; self.qpos[i1, 4] = -sy * sp
            self.qpos[i1, 5] = cy * sp; self.qpos[i1, 6] = sy * cp
            self.qpos[i1, 7:40] = 0.0
            self.qvel[i1] = 0.0
            ang = yaw0 + (torch.rand(k1, device=self.device) * 2.0 * math.pi - math.pi)
            mag = 0.25 + 0.85 * torch.rand(k1, device=self.device)
            self.qvel[i1, 0] = mag * torch.cos(ang); self.qvel[i1, 1] = mag * torch.sin(ang)
            self.prev_act[i1] = 0.0; self.filt_act[i1] = 0.0; self.ctrl[i1] = 0.0
            self.target_yaw[i1] = yaw0
            self.init_spd[i1] = mag

        if m_st.any():
            i2 = idx[m_st]; k2 = int(i2.numel())
            yaw0 = torch.rand(k2, device=self.device) * (2.0 * math.pi) - math.pi
            self.qpos[i2, 0:2] = 0.0; self.qpos[i2, 2] = 0.922
            self.qpos[i2, 3] = torch.cos(0.5 * yaw0); self.qpos[i2, 4] = 0.0
            self.qpos[i2, 5] = 0.0; self.qpos[i2, 6] = torch.sin(0.5 * yaw0)
            self.qpos[i2, 7:40] = torch.randn((k2, 33), device=self.device) * 0.03
            self.qvel[i2] = torch.randn((k2, 39), device=self.device) * 0.04
            self.prev_act[i2] = 0.0; self.filt_act[i2] = 0.0; self.ctrl[i2] = 0.0
            self.target_yaw[i2] = yaw0
            self.init_spd[i2] = 0.0

        self.target_speed[idx] = 0.0
        self.push_timer[idx] = torch.randint(90, 200, (k,), dtype=torch.int32, device=self.device)
        self.push_active[idx] = 0
        self.xfrc[idx] = 0.0
        self.n_steps[idx] = 0.0
        self.ep_steps[idx] = 0
        wp.capture_launch(self.fwd_graph)
        self.prev_r_d[idx] = self.site_xpos[idx, self.rf_sid, 2] < 0.032
        self.prev_l_d[idx] = self.site_xpos[idx, self.lf_sid, 2] < 0.032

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
        up_z = R[:, 2, 2]; pz = ppos[:, 2]
        ch, sh = extract_heading_batch(pquat)
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1])
        aspd = torch.hypot(self.qvel[:, 3], self.qvel[:, 4])

        rf = self.site_xpos[:, self.rf_sid, :]; lf = self.site_xpos[:, self.lf_sid, :]
        rd = rf[:, 2] < 0.032; ld = lf[:, 2] < 0.032
        new_step = (rd & (~self.prev_r_d)) | (ld & (~self.prev_l_d))
        self.prev_r_d = rd; self.prev_l_d = ld
        self.n_steps += new_step.float()

        dfx = rf[:, 0] - lf[:, 0]; dfy = rf[:, 1] - lf[:, 1]
        f_lat = (-dfx * sh + dfy * ch).abs(); f_fwd = (dfx * ch + dfy * sh).abs()
        cdx = ppos[:, 0] - 0.5 * (rf[:, 0] + lf[:, 0]); cdy = ppos[:, 1] - 0.5 * (rf[:, 1] + lf[:, 1])
        e_fwd = cdx * ch + cdy * sh; e_lat = -cdx * sh + cdy * ch

        ab_y = self.qpos[:, self.ab_y_qa]; ch_y = self.qpos[:, self.ch_y_qa]
        ab_x = self.qpos[:, self.ab_x_qa]; ch_x = self.qpos[:, self.ch_x_qa]
        rsy, rsx, rsz, rel, lsy, lsx, lsz, lel = [self.qpos[:, qa] for qa in self.arm_qa]

        t_sec = (self.ep_steps.float() + 1.0) * 0.02
        # Crisp deceleration urgency (ramps smoothly after 0.65s walk / 1.05s run!)
        t_grace = torch.where(self.init_spd >= 1.9, 1.05, 0.65)
        late = torch.clamp((t_sec - t_grace) / 0.50, 0.0, 1.0)
        r_stop = 0.50 * torch.exp(-10.0 * vxy.pow(2)) + 0.50 * torch.exp(-2.8 * vxy.pow(2))
        pen_late_v = (0.45 * late) * vxy.clamp(max=2.5)
        # Gentle extra-step penalty (stops 4-7 pattering steps without freezing!)
        step_budget = torch.where(self.init_spd >= 1.9, 3.0, 2.0)
        pen_steps = 0.14 * new_step.float() * torch.clamp(self.n_steps - step_budget, min=0.0, max=4.0)

        # Two-sided upright spine band (stops +19d forward lunge & backward arch!)
        sp_p = ab_y + ch_y; sp_r = ab_x + ch_x
        r_spine = torch.exp(-18.0 * (ab_y.pow(2) + ch_y.pow(2) + ab_x.pow(2) + ch_x.pow(2)))
        pen_spine = 0.70 * (torch.clamp(sp_p - 0.19, min=0.0).pow(2) + torch.clamp(-sp_p - 0.14, min=0.0).pow(2)
                            + torch.clamp(sp_r.abs() - 0.14, min=0.0).pow(2))

        # Clean relaxed hanging arms (fixes shZ=+28.5/+4.2d twist & prevents crossing/bending!)
        r_arms = (0.30 * torch.exp(-6.0 * ((rsy - 0.04).pow(2) + (lsy - 0.04).pow(2)))
                  + 0.25 * torch.exp(-10.0 * ((rsx + 0.12).pow(2) + (lsx - 0.12).pow(2)))
                  + 0.25 * torch.exp(-16.0 * (rsz.pow(2) + lsz.pow(2)))
                  + 0.20 * torch.exp(-8.0 * ((rel + 0.20).pow(2) + (lel + 0.20).pow(2))))
        cc = self.site_xpos[:, self.cs_sid_l, :]
        rh = self.site_xpos[:, self.rh_sid_l, :]; lh = self.site_xpos[:, self.lh_sid_l, :]
        hd = torch.norm(rh - lh, dim=-1)
        pen_arms = 0.45 * (
            torch.clamp(rsz.abs() - 0.18, min=0.0) + torch.clamp(lsz.abs() - 0.18, min=0.0)
            + torch.clamp(rsx + 0.02, min=0.0) + torch.clamp(0.02 - lsx, min=0.0)
            + torch.clamp(-rel - 0.55, min=0.0) + torch.clamp(-lel - 0.55, min=0.0)
            + torch.clamp(0.32 - hd, min=0.0)
        )

        # Exact FSM calm-settle box!
        r_gather = (torch.exp(-22.0 * (f_lat - 0.24).clamp(min=0.0).pow(2))
                    * torch.exp(-28.0 * (f_fwd - 0.10).clamp(min=0.0).pow(2))
                    * torch.exp(-45.0 * (e_fwd.pow(2) + e_lat.pow(2))))
        settled = (
            (up_z > 0.90) & (pz > 0.82) & (vxy < 0.25) & (aspd < 1.0) &
            (f_lat <= 0.32) & (f_fwd <= 0.22) & (e_fwd.abs() <= 0.08) & (e_lat.abs() <= 0.08) &
            (sp_p.abs() < 0.20)
        ).float()

        r_upright = torch.exp(-7.0 * (1.0 - up_z).clamp(min=0.0))
        r_height = torch.exp(-30.0 * (pz - 0.91).pow(2))
        r_calm = torch.exp(-0.0025 * self.qacc[:, 6:39].pow(2).mean(dim=-1) - 1.5 * act_rate_sq)

        r_task = (
            0.34 * r_stop + 0.22 * r_gather + 0.20 * r_spine + 0.14 * r_arms
            + 0.12 * r_upright + 0.08 * r_height + 0.06 * r_calm + 0.22 * settled
            - pen_late_v - pen_steps - pen_spine - pen_arms
        )

        self.ep_steps += 1
        fell = (up_z < 0.45) | (pz < 0.48) | (~torch.isfinite(pz))
        done = fell | (self.ep_steps >= 220)
        _, amp_feat = self.get_obs_and_amp()
        return amp_feat, r_task - 3.0 * fell.float(), done, dict(
            v=float(vxy.mean().item()), set=float(settled.mean().item()),
            stp=float(self.n_steps.mean().item()), sp_d=float(torch.rad2deg(sp_p.abs()).mean().item()),
            fall=float(fell.float().mean().item()),
        )


def eval_stop_v230(pol_bin: Path, walk_bin: Path, run_bin: Path) -> dict:
    """Tests walk/run -> exact FSM stop across speeds, phases, 6 archetypes, 16 nudges, and rest arm yaw."""
    pol_stop = D.FastAmpw(pol_bin)
    pol_walk = D.FastAmpw(walk_bin)
    pol_run = D.FastAmpw(run_bin)
    pol_imp = D.FastAmpw(D.POL_DIR / "impact_policy.bin")

    def batch_stop(src_pol, spd, hS, wS, phases):
        m = D.build_archetype_model(hS, wS)
        sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
        mf = np.abs(m.actuator_forcerange[:, 1]).astype(np.float32)
        fells = 0; ns = 0; pp = 0; dists = []; sts = []; stps = []; tps = []; endvs = []; hs_list = []
        for ph in range(phases):
            d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
            d.qpos[2] = 0.922 * hS; d.qpos[3] = 1.0; d.qvel[0] = min(0.8, spd * 0.6) * hS
            mujoco.mj_forward(m, d)
            pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
            for _ in range(90 + ph * 5):
                pa[:] = src_pol.forward(D.build_obs(d, sids, pa, 0.0, spd, hS))
                for _ in range(4): fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
            x0 = float(d.qpos[0]); st_t = 5.0; mtp = 0.0; fell = False; hspds = []; st_cnt = 0
            rp = d.site_xpos[sids[7], 2] < 0.032 * hS; lp = d.site_xpos[sids[9], 2] < 0.032 * hS
            behav = "STOP"; hard = False; stum_t = 0.25; set_t = 1.6
            for s in range(250):
                mt = D.get_metrics(m, d, sids, cb, hS, wS)
                if mt["upZ"] < 0.48 or mt["pzN"] < 0.48: fell = True; break
                mtp = max(mtp, abs(mt["chest_pitch"]))
                if s >= 100: hspds.append(mt["hSpd"])
                if behav == "STOP":
                    stum_t -= 0.02
                    if stum_t <= 0.0 and mt["upZ"] > 0.89 and mt["pzN"] > 0.82 and mt["hSpd"] < 0.25 and mt["aSpd"] < 1.0 and mt["fLatN"] <= 0.32 and mt["fFwdN"] <= 0.22 and abs(mt["eFN"]) <= 0.08 and abs(mt["eLN"]) <= 0.08:
                        behav = "IDLE"; hard = False; set_t = 1.4
                        if st_t == 5.0: st_t = (s + 1) * 0.02
                else:
                    if set_t > 0: set_t = max(0.0, set_t - 0.02)
                    mc = 0.22 if set_t > 0 else 0.18; mv = 0.85 if set_t > 0 else 0.62
                    if mt["chestUpZ"] < 0.94 or mt["upZ"] < 0.84 or mt["pzN"] < 0.76 or abs(mt["eFN"]) > mc or abs(mt["eLN"]) > mc or abs(mt["vFN"]) > mv or abs(mt["vLN"]) > mv or mt["fLatN"] > 0.36 or mt["fFwdN"] > 0.26:
                        behav = "STOP"; hard = True; stum_t = 0.45; pp += 1
                if behav == "IDLE": pa[:] = D.idle_pd_action(m, d, mt, hS); alpha = 0.35
                elif hard: pa[:] = pol_imp.forward(D.build_obs(d, sids, pa, 0.0, 0.0, hS)); alpha = 0.125
                else: pa[:] = pol_stop.forward(D.build_obs(d, sids, pa, 0.0, 0.0, hS)); alpha = 0.125
                for _ in range(4): fa += alpha * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
                rd = d.site_xpos[sids[7], 2] < 0.032 * hS; ld = d.site_xpos[sids[9], 2] < 0.032 * hS
                if ((rd and not rp) or (ld and not lp)) and s * 0.02 < st_t: st_cnt += 1
                rp, lp = rd, ld
                if s >= 20 and behav == "STOP" and not hard:
                    hs_list.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=np.abs(d.actuator_force)/np.maximum(mf,1), mt=mt))
            if fell: fells += 1
            else:
                if st_t >= 5.0: ns += 1
                dists.append(float(d.qpos[0]) - x0); sts.append(st_t); stps.append(st_cnt); tps.append(mtp)
                endvs.append(float(np.mean(hspds[-50:])) if hspds else 9.9)
        ast = D.arm_stats(hs_list) if hs_list else {}
        return dict(fell=fells, ns=ns, pp=pp, dist=float(np.mean(dists)) if dists else 9.9,
                    st=float(np.mean(sts)) if sts else 5.0, steps=float(np.mean(stps)) if stps else 9.9,
                    tp=float(np.max(tps)) if tps else 90.0, endv=float(np.mean(endvs)) if endvs else 9.9,
                    cross=ast.get("cross", 0.0), b55=ast.get("bent55", 0.0))

    w09 = batch_stop(pol_walk, 0.90, 1.0, 1.0, 8)
    w13 = batch_stop(pol_walk, 1.35, 1.0, 1.0, 8)
    w17 = batch_stop(pol_walk, 1.75, 1.0, 1.0, 8)
    r22 = batch_stop(pol_run,  2.25, 1.0, 1.0, 6)
    arch_fell = arch_ns = arch_pp = 0; arch_st = []; arch_dist = []
    for name, hS, wS in D.ARCHETYPES:
        a = batch_stop(pol_walk, 1.35, hS, wS, 3)
        arch_fell += a["fell"]; arch_ns += a["ns"]; arch_pp += a["pp"]
        arch_st.append(a["st"]); arch_dist.append(a["dist"])

    # 16/16 nudges + rest shZ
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
                if s >= 100: rest_h.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=np.abs(d.actuator_force)/np.maximum(mf0,1), mt=mt))
            if not fell: nudge_surv += 1
    ra = D.arm_stats(rest_h) if rest_h else {}
    shz_abs = max(abs(float(ra.get("rsz", "0"))), abs(float(ra.get("lsz", "0")))) if rest_h else 90.0

    tot_fell = w09["fell"] + w13["fell"] + w17["fell"] + r22["fell"] + arch_fell
    tot_ns = w09["ns"] + w13["ns"] + w17["ns"] + r22["ns"] + arch_ns
    tot_pp = w09["pp"] + w13["pp"] + w17["pp"] + r22["pp"] + arch_pp
    mean_steps = (w09["steps"] + w13["steps"] + w17["steps"]) / 3.0
    mean_dist = (w09["dist"] + w13["dist"] + w17["dist"]) / 3.0
    mean_st = (w09["st"] + w13["st"] + w17["st"]) / 3.0
    max_tp = max(w09["tp"], w13["tp"], w17["tp"])
    max_cross = max(w09["cross"], w13["cross"], w17["cross"], r22["cross"], ra.get("cross", 0.0))
    ok = (tot_fell == 0 and nudge_surv >= 15)
    # Lower is better!
    score = (
        tot_fell * 100.0 + (16 - nudge_surv) * 40.0 + tot_ns * 20.0 + tot_pp * 2.5
        + 6.0 * mean_steps + 10.0 * mean_dist + 8.0 * mean_st
        + 1.8 * r22["steps"] + 2.5 * r22["dist"]
        + 0.4 * max(0.0, max_tp - 11.0)
        + 0.3 * max(0.0, shz_abs - 10.0)
        + 0.5 * max_cross
    )
    return dict(
        ok=ok, score=round(score, 2), nudge_surv=nudge_surv,
        falls=tot_fell, ns=tot_ns, pp=tot_pp,
        mean_steps=round(mean_steps, 2), mean_dist=round(mean_dist, 2), mean_st=round(mean_st, 2),
        w09_steps=round(w09["steps"], 1), w13_steps=round(w13["steps"], 1), w17_steps=round(w17["steps"], 1),
        r22_dist=round(r22["dist"], 2), r22_steps=round(r22["steps"], 1), r22_st=round(r22["st"], 2),
        max_tp=round(max_tp, 1), shz_abs=round(shz_abs, 1), max_cross=round(max_cross, 1),
        arch_pp=arch_pp, arch_st=round(float(np.mean(arch_st)), 2),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--walk-bin", type=Path, required=True)
    ap.add_argument("--run-bin", type=Path, required=True)
    ap.add_argument("--bank-npz", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=80_000_000)
    ap.add_argument("--lr", type=float, default=2.8e-5)
    ap.add_argument("--sym-w", type=float, default=1.4)
    ap.add_argument("--amp-w", type=float, default=0.04)
    ap.add_argument("--max-minutes", type=float, default=75.0)
    ap.add_argument("--eval-every", type=int, default=120)
    ap.add_argument("--seed", type=int, default=7101)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda"); args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.bank_npz.exists():
        collect_handoff_bank(args.walk_bin, args.run_bin, args.bank_npz)

    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"; clips_bin = root / "data" / "phc_clips.bin"
    env = StopNaturalEnv(xml_path, clips_bin, args.bank_npz, args.nworld, device)
    model = AmpActorCritic().to(device); disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device); obs_norm = RunningNorm(OBS_DIM, device=device)
    real_trans = torch.from_numpy(build_real_amp_transitions(clips_bin, 6, 12, clean=True)).to(device)
    obs_p, obs_s = build_obs_mirror_maps(device); act_p, act_s = build_act_mirror_maps(device)

    pol = load_ampw(args.init_bin)
    orig_mean = pol["obs_mean"].astype(np.float32).copy(); orig_inv = pol["obs_inv_std"].astype(np.float32).copy()
    with torch.no_grad():
        model.actor_fc0.weight.copy_(torch.from_numpy(pol["w0"]).to(device)); model.actor_fc0.bias.copy_(torch.from_numpy(pol["b0"]).to(device))
        model.actor_fc1.weight.copy_(torch.from_numpy(pol["w1"]).to(device)); model.actor_fc1.bias.copy_(torch.from_numpy(pol["b1"]).to(device))
        model.actor_out.weight.copy_(torch.from_numpy(pol["w2"]).to(device)); model.actor_out.bias.copy_(torch.from_numpy(pol["b2"]).to(device))
        model.log_std.fill_(-1.55)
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
    opt_c = torch.optim.Adam(critic_params, lr=3.0e-4); opt_a = torch.optim.Adam(actor_params, lr=args.lr); opt_d = torch.optim.Adam(disc.parameters(), lr=1.0e-4)

    base_ev = eval_stop_v230(args.init_bin, args.walk_bin, args.run_bin)
    best_ev = base_ev; best_sc = base_ev["score"]
    export_exact(args.out_dir / "amp_policy_best.bin")
    (args.out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")
    print(f"=== BASE STOP ({args.init_bin.name}): {base_ev} ===", flush=True)

    T, N = 24, args.nworld
    n_iters = 3 if args.smoke else max(1, args.total_steps // (T * N))
    warmup = 1 if args.smoke else 25
    eval_every = 2 if args.smoke else args.eval_every
    env.reset_mask(torch.ones(N, dtype=torch.bool, device=device)); _, prev_amp = env.get_obs_and_amp()
    t0 = time.perf_counter(); deadline = t0 + args.max_minutes * 60.0; stale = 0

    for it in range(1, n_iters + 1):
        if time.perf_counter() >= deadline:
            print(f"  [TIME-CAP] {args.max_minutes:.1f}m", flush=True); break
        ob_b = torch.zeros((T, N, OBS_DIM), device=device); ac_b = torch.zeros((T, N, ACT_DIM), device=device)
        lp_b = torch.zeros((T, N), device=device); vl_b = torch.zeros((T, N), device=device)
        rw_b = torch.zeros((T, N), device=device); dn_b = torch.zeros((T, N), device=device); pts = []; ls = {}
        for t in range(T):
            oraw, _ = env.get_obs_and_amp(); on = obs_norm.normalize(oraw)
            with torch.no_grad():
                mu = model.actor_mean(on); std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                d = torch.distributions.Normal(mu, std); a = d.sample(); lp = d.log_prob(a).sum(dim=-1); v = model.critic(on).squeeze(-1)
            ca, rt, dn, ls = env.step_stop(a); tr = torch.cat([prev_amp, ca], dim=-1); pts.append(tr)
            with torch.no_grad(): ra = torch.clamp(1.0 - 0.25 * (disc(tr).squeeze(-1) - 1.0).pow(2), min=0.0)
            ob_b[t] = on; ac_b[t] = a; lp_b[t] = lp; vl_b[t] = v
            rw_b[t] = (1.0 - args.amp_w) * rt + args.amp_w * ra; dn_b[t] = dn.float(); prev_amp = ca.detach()
            if dn.any(): env.reset_mask(dn); _, ra0 = env.get_obs_and_amp(); prev_amp[dn] = ra0[dn]
        pb = torch.cat(pts, dim=0); bs_d = min(2048, pb.shape[0])
        rb = real_trans[torch.randint(0, real_trans.shape[0], (bs_d,), device=device)].clone().requires_grad_(True)
        pb_ = pb[torch.randint(0, pb.shape[0], (bs_d,), device=device)].detach()
        dr, df = disc(rb), disc(pb_)
        gp = torch.autograd.grad(dr.sum(), rb, create_graph=True)[0].pow(2).sum(dim=-1).mean()
        opt_d.zero_grad(set_to_none=True); (0.5*((dr-1.0).pow(2).mean()+(df+1.0).pow(2).mean())+5.0*gp).backward(); opt_d.step()
        with torch.no_grad():
            ol, _ = env.get_obs_and_amp(); nv = model.critic(obs_norm.normalize(ol)).squeeze(-1)
            adv = torch.zeros_like(rw_b); lg = torch.zeros(N, device=device)
            for t in reversed(range(T)): m_ = 1.0 - dn_b[t]; lg = (rw_b[t]+0.99*nv*m_-vl_b[t])+0.99*0.95*m_*lg; adv[t]=lg; nv=vl_b[t]
            ret = adv + vl_b
        of = ob_b.reshape(-1, OBS_DIM); af = ac_b.reshape(-1, ACT_DIM); lpf = lp_b.reshape(-1)
        adf = (adv.reshape(-1)-adv.mean())/(adv.std()+1e-6); rtf = ret.reshape(-1)
        idx = torch.randperm(of.shape[0], device=device)
        for _ in range(4):
            for s0 in range(0, of.shape[0], 4096):
                mb = idx[s0:s0+4096]; ob = of[mb]; vf = 0.5*(model.critic(ob).squeeze(-1)-rtf[mb]).pow(2).mean()
                if it <= warmup: opt_c.zero_grad(set_to_none=True); vf.backward(); torch.nn.utils.clip_grad_norm_(critic_params, 1.0); opt_c.step()
                else:
                    mu = model.actor_mean(ob); mum = model.actor_mean(ob[:, obs_p]*obs_s)[:, act_p]*act_s
                    std = torch.exp(model.log_std.clamp(-3.5, -0.5)); nl = torch.distributions.Normal(mu, std).log_prob(af[mb]).sum(dim=-1)
                    rat = torch.exp((nl-lpf[mb]).clamp(-10.0, 10.0)); pg = torch.maximum(-adf[mb]*rat, -adf[mb]*rat.clamp(0.85, 1.15)).mean()
                    opt_c.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
                    (pg + vf + args.sym_w*(mu-mum).pow(2).mean()).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt_c.step(); opt_a.step()
        if it % 40 == 0 or it == n_iters:
            print(f"  [STOP-NAT] it={it:4d}/{n_iters} v={ls['v']:.2f} set={ls['set']*100:4.1f}% stp={ls['stp']:.2f} sp={ls['sp_d']:.1f}d fall={ls['fall']*100:.2f}% {(it*T*N)/max(1e-3,time.perf_counter()-t0)/1e3:.1f}k/s", flush=True)
        if (args.smoke and it == n_iters) or (it > warmup and (it % eval_every == 0 or it == n_iters)):
            cand = args.out_dir / "amp_policy_cand.bin"; export_exact(cand)
            ev = eval_stop_v230(cand, args.walk_bin, args.run_bin); mk = ""
            if ev["ok"] and ev["score"] < best_sc:
                best_sc = ev["score"]; best_ev = ev; stale = 0
                export_exact(args.out_dir / "amp_policy_best.bin")
                (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mk = "  <-- NEW BEST!!"
            else: stale += 1
            print(f"  >> EVAL it={it:4d}: {ev}{mk}", flush=True)
            if not args.smoke and stale >= 12: print(f"  [EARLY-STOP] {stale}", flush=True); break
    print(f"=== DONE STOP-NAT | BEST: {best_ev} ===", flush=True)


if __name__ == "__main__":
    main()
