"""Long-Run GPU STUMBLE Recovery Trainer with Compliant Crouch (MuJoCo Warp 4.1 + RTX 3060 Ti).

Designed specifically to improve PHYSHUMAN v1.6.6's STUMBLE behavior over multi-round
long training (up to 6.5 hours wall-clock safety cap), ALWAYS gating promotion on the
EXACT 50-trial v1.6.6 benchmark (Suites A=24 getups, B=10 standing/back-drift, D=16 360-deg kicks):
  Baseline v1.6.6 (omnipush_r1 + c=0.5 crouch IDLE):
    TOTAL = 46/50  [A=23/24(rf=0,pp=6,stum=2.01s)  B=10/10(rf=0)  D=13/16(rf=3,pp=18,stum=2.88s)]

Key biomechanical improvements over previous trainers:
  1. Adaptive compliant-crouch target: while recovering from momentum (instab > 0),
     rewards lowering COM slightly (pz_tgt = 0.90 - 0.10*instab) & soft bilateral knee flexion
     (0.04 + 0.30*instab rad) -> smoothly straightening upright as velocity damps to 0!
  2. Reset distribution matches ALL real STUMBLE entries:
     - 40% 360-deg velocity kicks & pushes (0.4-1.5 m/s, oversampling back/side 90-270 deg)
     - 35% real GETTING_UP exit states (data/getup_exit_states.npz)
     - 25% walking-to-stop deceleration (0.7-1.8 m/s -> cmdSpd=0.0)
  3. Direct app-gate matching: rewards narrow shoulder-width feet (fLat<=0.28, fFwd<=0.14),
     centered COM (eF_raw->0, eL->0), low hSpd & low aSpd -> fast, clean STUMBLE->IDLE exit!
  4. Strict multi-round autonomous loop with wall-clock cap (--max-hours) & never-regress promotion!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import sys
import time

import mujoco
import numpy as np
import torch
import warp as wp

from eval_amp import load_ampw
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, build_real_amp_transitions
from train_amp_gpu import GpuAmpEnv, PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps

SCRATCH_DIR = Path(r"C:\Users\hkaza\.gemini\antigravity\brain\0602217d-9f96-43e6-8920-0b1d4c25c45b\scratch")
if str(SCRATCH_DIR) not in sys.path:
    sys.path.insert(0, str(SCRATCH_DIR))


class StumbleCrouchEnv(GpuAmpEnv):
    def __init__(self, xml_path: Path, clips_bin: Path, getup_exits_npz: Path, nworld: int, device: torch.device,
                 kick_max: float = 1.45) -> None:
        super().__init__(xml_path, clips_bin, nworld, device)
        ex = np.load(str(getup_exits_npz))
        self.ex_qpos = torch.from_numpy(ex["qpos"]).to(device)
        self.ex_qvel = torch.from_numpy(ex["qvel"]).to(device)
        self.n_ex = int(self.ex_qpos.shape[0])
        self.kick_max = float(kick_max)

        self.env_kind = torch.zeros(self.N, dtype=torch.int32, device=device)  # 0=getup_exit, 1=stand_kick, 2=walk_stop
        self.push_timer = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.push_active = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.push_vec = torch.zeros((self.N, 2), dtype=torch.float32, device=device)

        m_ref = mujoco.MjModel.from_xml_path(str(xml_path))
        self.rf_sid = mujoco.mj_name2id(m_ref, mujoco.mjtObj.mjOBJ_SITE, "r_foot_site")
        self.lf_sid = mujoco.mj_name2id(m_ref, mujoco.mjtObj.mjOBJ_SITE, "l_foot_site")
        self.rk_qadr = int(m_ref.jnt_qposadr[mujoco.mj_name2id(m_ref, mujoco.mjtObj.mjOBJ_JOINT, "r_knee")])
        self.lk_qadr = int(m_ref.jnt_qposadr[mujoco.mj_name2id(m_ref, mujoco.mjtObj.mjOBJ_JOINT, "l_knee")])

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0 or not hasattr(self, "env_kind"):
            return
        k = int(idx.numel())
        u = torch.rand(k, device=self.device)
        kind = torch.where(u < 0.35, 0, torch.where(u < 0.75, 1, 2)).to(torch.int32)
        self.env_kind[idx] = kind

        # 0) Real GETTING_UP exit states (wide split stance)
        m0 = kind == 0
        if m0.any():
            i0 = idx[m0]; k0 = int(i0.numel())
            pick = torch.randint(0, self.n_ex, (k0,), device=self.device)
            self.qpos[i0] = self.ex_qpos[pick]
            self.qvel[i0] = self.ex_qvel[pick]
            self.qpos[i0, 7:40] += torch.randn((k0, 33), device=self.device) * 0.04
            self.qvel[i0, 0:2] += torch.randn((k0, 2), device=self.device) * 0.14
            ch, sh = extract_heading_batch(self.qpos[i0, 3:7])
            self.target_yaw[i0] = torch.atan2(sh, ch)
            self.target_speed[i0] = 0.0
            self.push_timer[i0] = torch.randint(100, 240, (k0,), dtype=torch.int32, device=self.device)

        # 1) Standing + 360-deg velocity kick / lean (oversample back & side!)
        m1 = kind == 1
        if m1.any():
            i1 = idx[m1]; k1 = int(i1.numel())
            yaw0 = torch.rand(k1, device=self.device) * (2.0 * math.pi) - math.pi
            lean = -0.26 + 0.44 * torch.rand(k1, device=self.device)
            cy, sy = torch.cos(0.5 * yaw0), torch.sin(0.5 * yaw0)
            cp, sp = torch.cos(0.5 * lean), torch.sin(0.5 * lean)
            self.qpos[i1, 0] = 0.0; self.qpos[i1, 1] = 0.0; self.qpos[i1, 2] = 0.92
            self.qpos[i1, 3] = cy * cp; self.qpos[i1, 4] = -sy * sp
            self.qpos[i1, 5] = cy * sp; self.qpos[i1, 6] = sy * cp
            self.qpos[i1, 7:40] = 0.0
            self.qvel[i1] = 0.0
            uk = torch.rand(k1, device=self.device)
            rel = torch.where(
                uk < 0.60,
                math.pi + (torch.rand(k1, device=self.device) * 2.4 - 1.2),  # back +/- 70 deg
                torch.rand(k1, device=self.device) * (2.0 * math.pi) - math.pi,
            )
            mag = (0.35 + (self.kick_max - 0.35) * torch.rand(k1, device=self.device)) * (torch.rand(k1, device=self.device) < 0.85).float()
            ang = yaw0 + rel
            self.qvel[i1, 0] = mag * torch.cos(ang)
            self.qvel[i1, 1] = mag * torch.sin(ang)
            self.target_yaw[i1] = yaw0
            self.target_speed[i1] = 0.0
            self.push_timer[i1] = torch.randint(55, 130, (k1,), dtype=torch.int32, device=self.device)

        # 2) Walking -> calm stop (cmdSpd = 0.0)
        m2 = kind == 2
        if m2.any():
            i2 = idx[m2]; k2 = int(i2.numel())
            yaw0 = torch.rand(k2, device=self.device) * (2.0 * math.pi) - math.pi
            self.qpos[i2, 0] = 0.0; self.qpos[i2, 1] = 0.0; self.qpos[i2, 2] = 0.92
            self.qpos[i2, 3] = torch.cos(0.5 * yaw0); self.qpos[i2, 4] = 0.0
            self.qpos[i2, 5] = 0.0; self.qpos[i2, 6] = torch.sin(0.5 * yaw0)
            self.qpos[i2, 7:40] = 0.0
            self.qpos[i2, 7 + 19] = -0.18; self.qpos[i2, 7 + 26] = 0.18; self.qpos[i2, 7 + 22] = 0.15
            self.qvel[i2] = 0.0
            w_spd = 0.65 + 1.20 * torch.rand(k2, device=self.device)
            self.qvel[i2, 0] = torch.cos(yaw0) * w_spd
            self.qvel[i2, 1] = torch.sin(yaw0) * w_spd
            self.target_yaw[i2] = yaw0
            self.target_speed[i2] = 0.0
            self.push_timer[i2] = torch.randint(85, 180, (k2,), dtype=torch.int32, device=self.device)

        self.prev_act[idx] = 0.0
        self.filt_act[idx] = 0.0
        self.ctrl[idx] = 0.0
        self.xfrc[idx] = 0.0
        self.push_active[idx] = 0
        wp.capture_launch(self.fwd_graph)

    @torch.no_grad()
    def _trigger_push(self, idx: torch.Tensor) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        cyaw = torch.atan2(sh, ch)
        u = torch.rand(k, device=self.device)
        rel_ang = torch.where(
            u < 0.55,
            math.pi + (torch.rand(k, device=self.device) * 2.2 - 1.1),
            torch.rand(k, device=self.device) * (2.0 * math.pi) - math.pi,
        )
        ang = cyaw + rel_ang
        force = 140.0 + 290.0 * torch.rand(k, device=self.device)
        self.push_vec[idx, 0] = force * torch.cos(ang)
        self.push_vec[idx, 1] = force * torch.sin(ang)
        self.push_active[idx] = torch.randint(5, 8, (k,), dtype=torch.int32, device=self.device)
        self.push_timer[idx] = torch.randint(90, 190, (k,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def step_stumble(self, actions: torch.Tensor, stop_w: float = 0.22, calm_w: float = 0.08) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        act = torch.clamp(actions, -1.0, 1.0)
        self.prev_act = act.clone()

        self.push_timer -= 1
        trig = (self.push_timer <= 0) & (self.push_active <= 0)
        if trig.any():
            self._trigger_push(torch.nonzero(trig, as_tuple=False).squeeze(-1))

        active_m = self.push_active > 0
        self.xfrc.zero_()
        if active_m.any():
            self.xfrc[active_m, 1, 0] = self.push_vec[active_m, 0]
            self.xfrc[active_m, 1, 1] = self.push_vec[active_m, 1]
            self.push_active[active_m] -= 1

        for _ in range(PHYSICS_SUBSTEPS):
            self.filt_act.add_(0.125 * (act - self.filt_act))
            self.ctrl.copy_(self.filt_act * self.act_scale)
            wp.capture_launch(self.step_graph)

        ppos = self.qpos[:, 0:3]
        pquat = self.qpos[:, 3:7]
        R = quat_to_mat_batch(pquat)
        up_z = R[:, 2, 2]
        pz = ppos[:, 2]
        ch, sh = extract_heading_batch(pquat)
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1])
        aspd = torch.hypot(self.qvel[:, 3], self.qvel[:, 4])

        rf = self.site_xpos[:, self.rf_sid, :]
        lf = self.site_xpos[:, self.lf_sid, :]
        com_dx = ppos[:, 0] - 0.5 * (rf[:, 0] + lf[:, 0])
        com_dy = ppos[:, 1] - 0.5 * (rf[:, 1] + lf[:, 1])
        e_fwd = com_dx * ch + com_dy * sh
        e_lat = -com_dx * sh + com_dy * ch
        dfx = rf[:, 0] - lf[:, 0]; dfy = rf[:, 1] - lf[:, 1]
        f_lat = (-dfx * sh + dfy * ch).abs()
        f_fwd = ( dfx * ch + dfy * sh).abs()

        # Instability factor: 1.0 when absorbing momentum/off-balance -> 0.0 when settled upright!
        instab = ((e_fwd.abs() + e_lat.abs() - 0.03).clamp(min=0.0) * 6.0 + vxy * 1.1).clamp(0.0, 1.0)
        # Adaptive compliant crouch height & knee flexion target
        pz_tgt = 0.905 - 0.095 * instab
        rk = self.qpos[:, self.rk_qadr]; lk = self.qpos[:, self.lk_qadr]
        knee_tgt = 0.05 + 0.28 * instab

        r_upright = torch.exp(-6.5 * (1.0 - up_z).clamp(min=0.0))
        r_height = torch.exp(-22.0 * (pz - pz_tgt).pow(2))
        r_crouch = torch.exp(-10.0 * ((rk - knee_tgt).pow(2) + (lk - knee_tgt).pow(2)))
        r_com = torch.exp(-42.0 * e_fwd.pow(2)) * torch.exp(-42.0 * e_lat.pow(2))
        r_narrow = torch.exp(-14.0 * (f_lat - 0.24).clamp(min=0.0).pow(2)) * torch.exp(-18.0 * (f_fwd - 0.08).clamp(min=0.0).pow(2))
        r_stop = 0.5 * torch.exp(-2.5 * vxy.pow(2)) + 0.5 * torch.exp(-16.0 * vxy.pow(2))
        r_ang = torch.exp(-1.5 * aspd.pow(2))
        eff = (self.act_force.abs() / self.max_force.unsqueeze(0)).mean(dim=-1)
        r_eff = torch.exp(-2.0 * eff)
        r_calm = torch.exp(-0.0035 * self.qacc[:, 6:39].pow(2).mean(dim=-1))

        # Bonus when meeting the EXACT v1.6.6 STUMBLE->IDLE exit gate!
        settled_ok = (
            (up_z > 0.90) & (pz > 0.82) & (vxy < 0.25) & (aspd < 1.0) &
            (f_lat <= 0.32) & (f_fwd <= 0.22) & (e_fwd.abs() <= 0.08) & (e_lat.abs() <= 0.08)
        ).float()

        r_task = (
            0.22 * r_upright +
            0.10 * r_height +
            0.08 * r_crouch +
            0.16 * r_com +
            0.12 * r_narrow +
            stop_w * r_stop +
            0.06 * r_ang +
            0.04 * r_eff +
            calm_w * r_calm +
            0.18 * settled_ok
        )

        self.ep_steps += 1
        fell = (up_z < 0.45) | (pz < 0.48) | (~torch.isfinite(pz))
        r_task = r_task - 2.8 * fell.float()
        done = fell | (self.ep_steps >= 240)

        _, amp_feat = self.get_obs_and_amp()
        stats = {
            "fall": float(fell.float().mean().item()),
            "settled": float(settled_ok.mean().item()),
            "vxy": float(vxy.mean().item()),
            "fL": float(f_lat.mean().item()),
            "fF": float(f_fwd.mean().item()),
            "rew": float(r_task.mean().item()),
        }
        return amp_feat, r_task, done, stats


def eval_v166_50(pol_bin: Path) -> dict:
    """Evaluate candidate directly inside the EXACT v1.6.6 (c=0.5 compliant crouch) 50-trial suite!"""
    import benchmark_app_v162 as B

    m = B.M
    cand = B.BinPolicy(str(pol_bin))
    ab_y_va = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "abdomen_y")])
    ab_x_va = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "abdomen_x")])
    ch_y_va = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "chest_y")])
    ch_x_va = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "chest_x")])

    def apply_idle_pd(d, mt, crouch, raw):
        knee_tgt = 0.04 + 0.32 * crouch
        hip_tgt  = -0.02 - 0.18 * crouch
        ank_comp = -0.14 * crouch
        raw[1] = (-0.55*mt["pTilt"] - 0.16*float(d.qvel[ab_y_va]))/B.ACT_SCALE[1]
        raw[2] = (-0.45*mt["rTilt"] - 0.16*float(d.qvel[ab_x_va]))/B.ACT_SCALE[2]
        raw[4] = (-0.35*mt["pTilt"] - 0.12*float(d.qvel[ch_y_va]))/B.ACT_SCALE[4]
        raw[5] = (-0.35*mt["rTilt"] - 0.12*float(d.qvel[ch_x_va]))/B.ACT_SCALE[5]
        raw[10] = -0.07/B.ACT_SCALE[10]; raw[12] = -0.18/B.ACT_SCALE[12]
        raw[15] =  0.07/B.ACT_SCALE[15]; raw[17] = -0.18/B.ACT_SCALE[17]
        eF = mt["eFwd_raw"]; eL = mt["eLat"]; vF = mt["vFwd"]; vL = mt["vLat"]
        ay = max(-0.75, min(0.75, 9.0*eF + 3.0*vF + ank_comp))
        ax = max(-0.60, min(0.60, -6.0*eL - 2.2*vL))
        hx = max(-0.35, min(0.35, 2.0*eL + 0.9*vL))
        raw[19] = hip_tgt/B.ACT_SCALE[19]; raw[26] = hip_tgt/B.ACT_SCALE[26]
        raw[20] = (-0.015+hx)/B.ACT_SCALE[20]; raw[27] = (0.015+hx)/B.ACT_SCALE[27]
        raw[22] = knee_tgt/B.ACT_SCALE[22]; raw[29] = knee_tgt/B.ACT_SCALE[29]
        raw[23] = ay/B.ACT_SCALE[23]; raw[30] = ay/B.ACT_SCALE[30]
        raw[24] = ax/B.ACT_SCALE[24]; raw[31] = ax/B.ACT_SCALE[31]

    def run_one(init_fn, secs=14.0, kick_t=None, kick_v=(0.0, 0.0), init_b="IDLE", init_ig=False):
        d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[2] = 0.918; d.qpos[3] = 1.0
        init_fn(d); mujoco.mj_forward(m, d)
        pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32)
        beh = init_b; ig = init_ig; st = 0.0; set_t = 0.0; kicked = False
        rf = 0; pp = 0; prev_b = beh; ever = not init_ig; stum_s = 0.0; stable_t = None; streak = 0; crouch = 0.0
        for s in range(int(secs / 0.02)):
            t = s * 0.02
            if kick_t is not None and not kicked and t >= kick_t:
                d.qvel[0] += kick_v[0]; d.qvel[1] += kick_v[1]; kicked = True
            mt = B.get_metrics(d); eF = mt["eFwd_raw"]; eL = mt["eLat"]; vF = mt["vFwd"]; vL = mt["vLat"]
            if not ig and (mt["upZ"] < 0.55 or mt["pz"] < 0.52):
                ig = True; beh = "FALLEN"
                if ever: rf += 1
            elif ig and mt["upZ"] > 0.86 and mt["pz"] > 0.82:
                ig = False; ever = True; beh = "STUMBLE"; st = 0.25; set_t = 1.6
            elif ig:
                beh = "GETTING_UP" if (mt["pz"] > 0.36 or mt["upZ"] > 0.45) else "FALLEN"
            elif beh == "STUMBLE":
                st -= 0.02
                ok1 = (mt["upZ"] > 0.89 and mt["pz"] > 0.82 and mt["hSpd"] < 0.25 and mt["aSpd"] < 1.0 and
                       mt["fLat"] <= 0.32 and mt["fFwd"] <= 0.22 and abs(eF) <= 0.08 and abs(eL) <= 0.08)
                if st <= 0.0 and ok1:
                    beh = "IDLE"; set_t = 1.4; crouch = 0.5
            elif mt["aSpd"] > 2.8 or mt["upZ"] < 0.72:
                beh = "STUMBLE"; st = 0.45
            if set_t > 0: set_t = max(0.0, set_t - 0.02)
            if beh == "IDLE" and not ig:
                mc = 0.22 if set_t > 0 else 0.18; mv = 0.85 if set_t > 0 else 0.62
                if mt["upZ"] < 0.84 or mt["pz"] < 0.76 or abs(eF) > mc or abs(eL) > mc or abs(vF) > mv or abs(vL) > mv or mt["fLat"] > 0.36 or mt["fFwd"] > 0.26:
                    beh = "STUMBLE"; st = 0.40
                    if prev_b == "IDLE": pp += 1
            prev_b = beh
            if beh == "STUMBLE": stum_s += 0.02
            if beh == "IDLE" and not ig:
                streak += 1
                if streak == 50 and stable_t is None and (kick_t is None or t - 1.0 >= kick_t): stable_t = t - 1.0
            else:
                streak = 0
            raw = np.zeros(33, dtype=np.float32)
            if beh == "IDLE" and not ig:
                instab = max(0.0, min(1.0, (abs(eF) + abs(eL) - 0.03) * 8.0 + mt["hSpd"] * 1.5 + max(0.0, set_t / 1.4) * 0.6))
                crouch += (0.5 * instab - crouch) * 0.08
                apply_idle_pd(d, mt, crouch, raw)
            elif ig:
                raw = B.GET_POL.forward(B.build_getup_obs(m, d, B.SITE_IDS, pa, 0.0))
            else:
                raw = cand.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, 0.0, 0.0))
            pa[:] = raw; al = 0.35 if (beh == "IDLE" and not ig) else 0.125
            for _ in range(4):
                fa += al * (pa - fa); d.ctrl[:] = fa * B.ACT_SCALE; mujoco.mj_step(m, d)
        return rf, pp, stable_t, stum_s

    poses = {
        "supine":      lambda d: (d.qpos.__setitem__(2, 0.16), d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0], -math.pi/2))),
        "prone":       lambda d: (d.qpos.__setitem__(2, 0.16), d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0],  math.pi/2))),
        "left_side":   lambda d: (d.qpos.__setitem__(2, 0.18), d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([1,0,0],  math.pi/2))),
        "right_side":  lambda d: (d.qpos.__setitem__(2, 0.18), d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([1,0,0], -math.pi/2))),
        "seated_back": lambda d: (d.qpos.__setitem__(2, 0.22), d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0], -0.9)), d.qpos.__setitem__(7+19, -1.2), d.qpos.__setitem__(7+26, -1.2)),
        "kneel_fwd":   lambda d: (d.qpos.__setitem__(2, 0.50), d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0],  0.4)), d.qpos.__setitem__(7+22, 1.5), d.qpos.__setitem__(7+29, 1.5)),
    }
    a_ok = a_rf = a_pp = 0; a_st = []
    for pfn in poses.values():
        for y in [0, math.pi/2, math.pi, -math.pi/2]:
            rf, pp, st, ss = run_one(lambda d, f=pfn, yy=y: (f(d), d.qpos.__setitem__(slice(3,7), B.quat_mul(B.quat_from_axis_angle([0,0,1], yy), d.qpos[3:7]))), 14.0, init_b="FALLEN", init_ig=True)
            a_rf += rf; a_pp += pp; a_st.append(ss); a_ok += (rf == 0 and st is not None)
    b_ok = b_rf = 0
    for fn in [lambda d:None, lambda d:d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0], -0.10)),
               lambda d:d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0], -0.21)),
               lambda d:d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0],  0.10)),
               lambda d:d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0],  0.21)),
               lambda d:d.qvel.__setitem__(0, -0.30), lambda d:d.qvel.__setitem__(0, -0.50),
               lambda d:d.qvel.__setitem__(0,  0.50), lambda d:d.qvel.__setitem__(1,  0.40), lambda d:d.qvel.__setitem__(1,  0.60)]:
        rf, pp, st, ss = run_one(fn, 10.0); b_rf += rf; b_ok += (rf == 0)
    d_ok = d_rf = d_pp = 0; d_st = []
    for mag in [0.75, 1.15]:
        for deg in [0, 45, 90, 135, 180, 225, 270, 315]:
            r = math.radians(deg)
            rf, pp, st, ss = run_one(lambda d:None, 10.0, 0.5, (mag*math.cos(r), mag*math.sin(r)))
            d_rf += rf; d_pp += pp; d_st.append(ss); d_ok += (rf == 0 and st is not None)
    total = int(a_ok + b_ok + d_ok)
    return dict(
        total=total, a_ok=int(a_ok), a_rf=int(a_rf), a_pp=int(a_pp), a_stum=round(float(np.mean(a_st)), 2),
        b_ok=int(b_ok), b_rf=int(b_rf),
        d_ok=int(d_ok), d_rf=int(d_rf), d_pp=int(d_pp), d_stum=round(float(np.mean(d_st)), 2),
        tot_rf=int(a_rf + b_rf + d_rf), tot_pp=int(a_pp + d_pp),
        mean_stum=round(float(np.mean(a_st + d_st)), 2),
    )


def run_round(env, model, disc, obs_norm, real_trans, obs_p, obs_s, act_p, act_s,
              orig_obs_mean, orig_obs_inv_std, out_dir: Path, best_score, best_ev,
              steps: int, lr: float, amp_w: float, sym_w: float, stop_w: float, calm_w: float,
              eval_every: int, deadline: float, rname: str, device: torch.device):
    actor_params = [p for n, p in model.named_parameters() if "critic" not in n]
    critic_params = [p for n, p in model.named_parameters() if "critic" in n]
    opt_critic = torch.optim.Adam(critic_params, lr=3.0e-4)
    opt_actor = torch.optim.Adam(actor_params, lr=lr)
    opt_disc = torch.optim.Adam(disc.parameters(), lr=1.2e-4)

    def export_exact(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        sd = model.state_dict()
        w0 = sd["actor_fc0.weight"].detach().cpu().numpy().astype(np.float32)
        b0 = sd["actor_fc0.bias"].detach().cpu().numpy().astype(np.float32)
        w1 = sd["actor_fc1.weight"].detach().cpu().numpy().astype(np.float32)
        b1 = sd["actor_fc1.bias"].detach().cpu().numpy().astype(np.float32)
        w2 = sd["actor_out.weight"].detach().cpu().numpy().astype(np.float32)
        b2 = sd["actor_out.bias"].detach().cpu().numpy().astype(np.float32)
        header = struct.pack("<4sIIII", b"AMPW", OBS_DIM, w0.shape[0], w1.shape[0], ACT_DIM)
        with path.open("wb") as f:
            f.write(header)
            for arr in (orig_obs_mean, orig_obs_inv_std, w0, b0, w1, b1, w2, b2):
                f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    T = 24; N = env.N
    total_iters = max(1, steps // (T * N))
    warmup_iters = 25
    t0 = time.perf_counter()
    env.reset_mask(torch.ones(N, dtype=torch.bool, device=device))
    _, prev_amp = env.get_obs_and_amp()

    print(f"\n=== START {rname}: {steps/1e6:.0f}M steps (lr={lr}, amp_w={amp_w}, sym_w={sym_w}, stop_w={stop_w}, calm_w={calm_w}) ===", flush=True)
    for it in range(1, total_iters + 1):
        if time.time() >= deadline:
            print(f"  [DEADLINE] Wall-clock cap reached during {rname} at it={it}/{total_iters}. Stopping cleanly.", flush=True)
            break
        obs_buf = torch.zeros((T, N, OBS_DIM), device=device)
        act_buf = torch.zeros((T, N, ACT_DIM), device=device)
        logp_buf = torch.zeros((T, N), device=device)
        val_buf = torch.zeros((T, N), device=device)
        rew_buf = torch.zeros((T, N), device=device)
        done_buf = torch.zeros((T, N), device=device)
        pol_trans_list = []
        last_stats = {}

        for t in range(T):
            obs_raw, _ = env.get_obs_and_amp()
            obs_n = obs_norm.normalize(obs_raw)
            with torch.no_grad():
                mean = model.actor_mean(obs_n)
                std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                dist = torch.distributions.Normal(mean, std)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)
                val = model.critic(obs_n).squeeze(-1)
            cur_amp, r_task, done, stats = env.step_stumble(act, stop_w=stop_w, calm_w=calm_w)
            pol_tr = torch.cat([prev_amp, cur_amp], dim=-1)
            pol_trans_list.append(pol_tr)
            with torch.no_grad():
                d_score = disc(pol_tr).squeeze(-1)
                r_amp = torch.clamp(1.0 - 0.25 * (d_score - 1.0).pow(2), min=0.0)
            rew = (1.0 - amp_w) * r_task + amp_w * r_amp
            last_stats = stats
            obs_buf[t] = obs_n; act_buf[t] = act; logp_buf[t] = logp
            val_buf[t] = val; rew_buf[t] = rew; done_buf[t] = done.float()
            prev_amp = cur_amp.detach()
            if done.any():
                env.reset_mask(done)
                _, reset_amp = env.get_obs_and_amp()
                prev_amp[done] = reset_amp[done]

        pol_batch = torch.cat(pol_trans_list, dim=0)
        idx_d = torch.randint(0, pol_batch.shape[0], (2048,), device=device)
        idx_r = torch.randint(0, real_trans.shape[0], (2048,), device=device)
        r_b = real_trans[idx_r].clone().requires_grad_(True)
        p_b = pol_batch[idx_d].detach()
        d_real = disc(r_b); d_fake = disc(p_b)
        grad_r = torch.autograd.grad(d_real.sum(), r_b, create_graph=True)[0]
        d_loss = 0.5 * ((d_real - 1.0).pow(2).mean() + (d_fake + 1.0).pow(2).mean()) + 5.0 * grad_r.pow(2).sum(dim=-1).mean()
        opt_disc.zero_grad(set_to_none=True); d_loss.backward(); opt_disc.step()

        with torch.no_grad():
            obs_last, _ = env.get_obs_and_amp()
            next_val = model.critic(obs_norm.normalize(obs_last)).squeeze(-1)
            adv_buf = torch.zeros_like(rew_buf); last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                mask = 1.0 - done_buf[t]
                delta = rew_buf[t] + 0.99 * next_val * mask - val_buf[t]
                last_gae = delta + 0.99 * 0.95 * mask * last_gae
                adv_buf[t] = last_gae
                next_val = val_buf[t]
            ret_buf = adv_buf + val_buf

        obs_f = obs_buf.reshape(-1, OBS_DIM); act_f = act_buf.reshape(-1, ACT_DIM)
        logp_f = logp_buf.reshape(-1); adv_f = adv_buf.reshape(-1)
        adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-6)
        ret_f = ret_buf.reshape(-1)

        idx_all = torch.randperm(obs_f.shape[0], device=device)
        for _ in range(4):
            for start in range(0, obs_f.shape[0], 4096):
                mb = idx_all[start : start + 4096]; ob = obs_f[mb]
                vf_loss = 0.5 * (model.critic(ob).squeeze(-1) - ret_f[mb]).pow(2).mean()
                if it <= warmup_iters:
                    opt_critic.zero_grad(set_to_none=True); vf_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic_params, 1.0); opt_critic.step()
                else:
                    mu = model.actor_mean(ob)
                    mu_m = model.actor_mean(ob[:, obs_p] * obs_s)[:, act_p] * act_s
                    sym_loss = (mu - mu_m).pow(2).mean()
                    std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                    dist = torch.distributions.Normal(mu, std)
                    new_lp = dist.log_prob(act_f[mb]).sum(dim=-1)
                    ratio = torch.exp((new_lp - logp_f[mb]).clamp(-10.0, 10.0))
                    pg_loss = torch.maximum(-adv_f[mb] * ratio, -adv_f[mb] * ratio.clamp(0.85, 1.15)).mean()
                    loss = pg_loss + vf_loss + sym_w * sym_loss
                    opt_critic.zero_grad(set_to_none=True); opt_actor.zero_grad(set_to_none=True)
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_critic.step(); opt_actor.step()

        if it % 40 == 0 or it == total_iters:
            sps = (it * T * N) / max(1e-3, time.perf_counter() - t0)
            ph = "WARM" if it <= warmup_iters else rname
            print(f"  [{ph}] it={it:4d}/{total_iters} ({it*T*N/1e6:5.1f}M) rew={last_stats['rew']:.3f} set={last_stats['settled']*100:4.1f}% fall={last_stats['fall']*100:.2f}% v={last_stats['vxy']:.2f} fL={last_stats['fL']:.2f} fF={last_stats['fF']:.2f} {sps/1e3:.1f}k/s", flush=True)

        if it > warmup_iters and (it % eval_every == 0 or it == total_iters):
            cand = out_dir / "amp_policy_cand.bin"
            export_exact(cand)
            ev = eval_v166_50(cand)
            score = (ev["total"], -ev["tot_rf"], -ev["tot_pp"], -ev["mean_stum"])
            mark = ""
            if score > best_score:
                best_score = score; best_ev = ev
                export_exact(out_dir / "amp_policy_best.bin")
                (out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mark = "  <-- NEW BEST!!"
            print(f"  >> EVAL {rname} it={it}: TOTAL={ev['total']}/50 [A={ev['a_ok']}/24(rf={ev['a_rf']},pp={ev['a_pp']},st={ev['a_stum']}s) B={ev['b_ok']}/10 D={ev['d_ok']}/16(rf={ev['d_rf']},pp={ev['d_pp']},st={ev['d_stum']}s)] (best={best_ev['total']}/50 rf={best_ev['tot_rf']} pp={best_ev['tot_pp']}){mark}", flush=True)

    return best_score, best_ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, default=Path(r"d:\human_physics\android_demo\app\src\main\assets\policies\recovery_policy.bin"))
    ap.add_argument("--getup-exits", type=Path, default=Path(r"d:\human_physics\phc_motion_sim\data\getup_exit_states.npz"))
    ap.add_argument("--out-dir", type=Path, default=Path(r"d:\human_physics\phc_motion_sim\checkpoints\stumble_long_run"))
    ap.add_argument("--nworld", type=int, default=2048)
    ap.add_argument("--max-hours", type=float, default=6.2)
    ap.add_argument("--eval-every", type=int, default=160)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda")
    xml_path = Path(r"d:\human_physics\phc_motion_sim\models\phc_humanoid.xml")
    clips_bin = Path(r"d:\human_physics\phc_motion_sim\data\phc_clips.bin")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + args.max_hours * 3600.0

    env = StumbleCrouchEnv(xml_path, clips_bin, args.getup_exits, args.nworld, device, kick_max=1.50)
    model = AmpActorCritic().to(device)
    disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device)
    obs_norm = RunningNorm(OBS_DIM, device=device)
    real_trans = torch.from_numpy(build_real_amp_transitions(clips_bin, 6, 8, clean=True)).to(device)
    obs_p, obs_s = build_obs_mirror_maps(device)
    act_p, act_s = build_act_mirror_maps(device)

    pol = load_ampw(args.init_bin)
    orig_obs_mean = pol["obs_mean"].astype(np.float32).copy()
    orig_obs_inv_std = pol["obs_inv_std"].astype(np.float32).copy()
    def load_actor(path: Path) -> None:
        p = load_ampw(path)
        with torch.no_grad():
            model.actor_fc0.weight.copy_(torch.from_numpy(p["w0"]).to(device))
            model.actor_fc0.bias.copy_(torch.from_numpy(p["b0"]).to(device))
            model.actor_fc1.weight.copy_(torch.from_numpy(p["w1"]).to(device))
            model.actor_fc1.bias.copy_(torch.from_numpy(p["b1"]).to(device))
            model.actor_out.weight.copy_(torch.from_numpy(p["w2"]).to(device))
            model.actor_out.bias.copy_(torch.from_numpy(p["b2"]).to(device))
            model.log_std.fill_(-1.60)
            obs_norm.mean.copy_(torch.from_numpy(orig_obs_mean).to(device))
            inv = torch.from_numpy(orig_obs_inv_std).to(device).clamp(min=1e-4)
            obs_norm.var.copy_((1.0 / inv).pow(2))
            obs_norm.count = 1e6

    load_actor(args.init_bin)
    best_ev = eval_v166_50(args.init_bin)
    best_score = (best_ev["total"], -best_ev["tot_rf"], -best_ev["tot_pp"], -best_ev["mean_stum"])
    best_path = args.out_dir / "amp_policy_best.bin"
    best_path.write_bytes(args.init_bin.read_bytes())
    (args.out_dir / "best_metrics.json").write_text(json.dumps(best_ev, indent=2), encoding="utf-8")
    print(f"=== BASELINE v1.6.6: TOTAL={best_ev['total']}/50 [A={best_ev['a_ok']}/24(rf={best_ev['a_rf']},pp={best_ev['a_pp']},st={best_ev['a_stum']}s) B={best_ev['b_ok']}/10 D={best_ev['d_ok']}/16(rf={best_ev['d_rf']},pp={best_ev['d_pp']},st={best_ev['d_stum']}s)] ===", flush=True)

    if args.smoke:
        run_round(env, model, disc, obs_norm, real_trans, obs_p, obs_s, act_p, act_s,
                  orig_obs_mean, orig_obs_inv_std, args.out_dir, best_score, best_ev,
                  steps=24 * args.nworld * 3, lr=3e-5, amp_w=0.18, sym_w=0.20, stop_w=0.20, calm_w=0.06,
                  eval_every=999, deadline=deadline, rname="SMOKE", device=device)
        print("SMOKE TEST OK!", flush=True)
        return

    # 3-Round Progressive Curriculum (~350M-450M steps total within 6.2h cap!)
    rounds = [
        ("R1_CROUCH", 100_000_000, 3.0e-5, 0.16, 0.20, 0.22, 0.06, 1.50),
        ("R2_SETTLE", 120_000_000, 2.2e-5, 0.18, 0.24, 0.26, 0.08, 1.60),
        ("R3_POLISH", 120_000_000, 1.4e-5, 0.22, 0.28, 0.28, 0.10, 1.65),
        ("R4_MASTER", 120_000_000, 1.0e-5, 0.24, 0.30, 0.30, 0.10, 1.70),
    ]
    for rname, rsteps, rlr, ramp_w, rsym_w, rstop_w, rcalm_w, rkick in rounds:
        if time.time() >= deadline:
            break
        env.kick_max = rkick
        load_actor(best_path) # always warm-start from the STRICTLY BEST verified policy!
        best_score, best_ev = run_round(
            env, model, disc, obs_norm, real_trans, obs_p, obs_s, act_p, act_s,
            orig_obs_mean, orig_obs_inv_std, args.out_dir, best_score, best_ev,
            steps=rsteps, lr=rlr, amp_w=ramp_w, sym_w=rsym_w, stop_w=rstop_w, calm_w=rcalm_w,
            eval_every=args.eval_every, deadline=deadline, rname=rname, device=device,
        )

    print(f"\n=== ALL DONE | BEST={best_ev['total']}/50 rf={best_ev['tot_rf']} pp={best_ev['tot_pp']} mean_stum={best_ev['mean_stum']}s -> {best_path} ===", flush=True)


if __name__ == "__main__":
    main()
