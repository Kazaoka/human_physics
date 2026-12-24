"""GPU-Native Pure-Physics Jump-Over-Obstacle Trainer (149D AMPW, MuJoCo Warp 4.1 + RTX 3060 Ti).

Trains an athletic, human-like forward/running jump policy from CMU mocap (`data/jump_clips.bin`)
so agents in PHYSHUMAN can occasionally attempt to leap over a fallen human obstacle (pure physics:
zero external forces, zero fake vertical boost, zero scripted animation — outcome emerges naturally!).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import time

import mujoco
import numpy as np
import torch
import torch.nn as nn
import warp as wp

import diagnose_v220_issues as D
from eval_amp import KEYPOINT_SITES
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, export_ampw
from train_amp_gpu import GpuAmpEnv, PHYSICS_SUBSTEPS, extract_heading_batch, quat_rotate_batch, quat_to_mat_batch, world_to_heading_batch
from train_getup_gpu import MUSCLE_ALPHA
from train_amp_sym_gpu import build_amp_mirror_maps, build_obs_mirror_maps


JUMP_CLIP_IDS = (1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13)  # excludes stationary in-place 16_01/02
APPROACH_WALK_CLIPS = (6, 7, 8, 9, 10, 11, 12, 13)


def load_selected_clips(path: Path, clip_ids: tuple[int, ...], device: torch.device, max_frac: float = 1.0):
    q_list, v_list = [], []
    with path.open("rb") as f:
        assert f.read(4) == b"PHC1"
        n_clips, nq, nv, kdim = struct.unpack("<IIII", f.read(16))
        for cid in range(n_clips):
            nf, _dt = struct.unpack("<If", f.read(8))
            qp = np.frombuffer(f.read(nf * nq * 4), dtype="<f4").reshape(nf, nq)
            qv = np.frombuffer(f.read(nf * nv * 4), dtype="<f4").reshape(nf, nv)
            _ = f.read(nf * kdim * 4)
            if cid in clip_ids and nf > 8:
                end = max(5, int(nf * max_frac))
                q_list.append(qp[:end].copy())
                v_list.append(qv[:end].copy())
    return (
        torch.tensor(np.concatenate(q_list, axis=0), dtype=torch.float32, device=device),
        torch.tensor(np.concatenate(v_list, axis=0), dtype=torch.float32, device=device),
    )


def build_jump_amp_transitions(path: Path, clip_ids: tuple[int, ...]) -> np.ndarray:
    """Build 182D (s_t, s_{t+1}) AMP transitions from jump_clips.bin (selected forward/leap/high clips)."""
    ee_idx = (3, 5, 7, 9)
    pairs = []
    with path.open("rb") as f:
        assert f.read(4) == b"PHC1"
        n_clips, nq, nv, kdim = struct.unpack("<IIII", f.read(16))
        for cid in range(n_clips):
            nf, _dt = struct.unpack("<If", f.read(8))
            qp = np.frombuffer(f.read(nf * nq * 4), dtype="<f4").reshape(nf, nq)
            qv = np.frombuffer(f.read(nf * nv * 4), dtype="<f4").reshape(nf, nv)
            kp = np.frombuffer(f.read(nf * kdim * 4), dtype="<f4").reshape(nf, 10, 3)
            if cid not in clip_ids or nf < 6:
                continue
            feats = np.empty((nf, AMP_DIM), dtype=np.float32)
            for t in range(nf):
                p = qp[t, 0:3]
                q = qp[t, 3:7]
                R = D.quat_to_mat(q)
                hl = math.hypot(R[0, 0], R[1, 0])
                ch, sh = (R[0, 0] / hl, R[1, 0] / hl) if hl > 1e-6 else (1.0, 0.0)
                min_fz = min(float(kp[t, 7, 2]), float(kp[t, 9, 2]))
                c0 = np.array([ch * R[0, 0] + sh * R[1, 0], -sh * R[0, 0] + ch * R[1, 0], R[2, 0]])
                c2 = np.array([ch * R[0, 2] + sh * R[1, 2], -sh * R[0, 2] + ch * R[1, 2], R[2, 2]])
                lv_w = qv[t, 0:3]
                lv = np.array([ch * lv_w[0] + sh * lv_w[1], -sh * lv_w[0] + ch * lv_w[1], lv_w[2]])
                w, x, y, z = q
                loc_av = qv[t, 3:6]
                qv3 = np.array([x, y, z], dtype=np.float64)
                tt = 2.0 * np.cross(qv3, loc_av)
                ww = loc_av + w * tt + np.cross(qv3, tt)
                av = np.array([ch * ww[0] + sh * ww[1], -sh * ww[0] + ch * ww[1], ww[2]])
                ees = []
                for ei in ee_idx:
                    rel = kp[t, ei] - p
                    ees.extend([ch * rel[0] + sh * rel[1], -sh * rel[0] + ch * rel[1], rel[2]])
                k = 0
                feats[t, k] = np.clip(p[2] - min_fz, 0.0, 1.8); k += 1
                feats[t, k:k+3] = c0; k += 3
                feats[t, k:k+3] = c2; k += 3
                feats[t, k:k+3] = lv; k += 3
                feats[t, k:k+3] = av; k += 3
                feats[t, k:k+33] = qp[t, 7:40]; k += 33
                feats[t, k:k+33] = qv[t, 6:39] * 0.1; k += 33
                feats[t, k:k+12] = ees
            # Oversample airborne frames 3x so discriminator strongly prioritizes clean flight mechanics!
            rfz = kp[:, 7, 2]; lfz = kp[:, 9, 2]
            air = np.minimum(rfz, lfz) > 0.12
            for t in range(nf - 1):
                pair = np.concatenate([feats[t], feats[t + 1]], axis=0)
                reps = 3 if (air[t] or air[t + 1]) else 1
                for _ in range(reps):
                    pairs.append(pair)
    arr = np.asarray(pairs, dtype=np.float32)
    print(f"Loaded {len(arr)} jump AMP transitions (air 3x oversampled) from clips {JUMP_CLIP_IDS}", flush=True)
    return arr


class GpuJumpEnv(GpuAmpEnv):
    def __init__(self, xml_path: Path, jump_clips: Path, loco_clips: Path, nworld: int, device: torch.device) -> None:
        # Prepare state before super().__init__ calls reset_mask!
        self.jump_qpos, self.jump_qvel = load_selected_clips(jump_clips, JUMP_CLIP_IDS, device, max_frac=0.72)
        self.walk_qpos, self.walk_qvel = load_selected_clips(loco_clips, APPROACH_WALK_CLIPS, device, max_frac=0.95)
        self.best_clear = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.best_pz = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.best_vz = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.had_air = torch.zeros(nworld, dtype=torch.bool, device=device)
        self.air_steps = torch.zeros(nworld, dtype=torch.int32, device=device)
        self.landed = torch.zeros(nworld, dtype=torch.bool, device=device)
        self.land_steps = torch.zeros(nworld, dtype=torch.int32, device=device)
        self.start_x = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.start_y = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.goal_dir_x = torch.ones(nworld, dtype=torch.float32, device=device)
        self.goal_dir_y = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.ep_disp_ok = torch.zeros(nworld, dtype=torch.float32, device=device)
        super().__init__(xml_path, loco_clips, nworld, device)

    @torch.no_grad()
    def _sample_goals(self, idx: torch.Tensor, initial: bool = True) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        cyaw = torch.atan2(sh, ch)
        # Forward jump bearing aligned closely with approach heading (+/- 10 deg)
        self.target_yaw[idx] = cyaw + (torch.rand(k, device=self.device) * 0.34 - 0.17)
        self.goal_dir_x[idx] = torch.cos(self.target_yaw[idx])
        self.goal_dir_y[idx] = torch.sin(self.target_yaw[idx])
        # Speed spectrum matching WALK (1.0..1.5), JOG (2.1..2.7), and SPR (3.2..3.9)
        u = torch.rand(k, device=self.device)
        spd = torch.empty(k, device=self.device)
        m0 = u < 0.45; m1 = (u >= 0.45) & (u < 0.80); m2 = u >= 0.80
        if m0.any(): spd[m0] = 1.0 + 0.6 * torch.rand(int(m0.sum()), device=self.device)
        if m1.any(): spd[m1] = 2.0 + 0.8 * torch.rand(int(m1.sum()), device=self.device)
        if m2.any(): spd[m2] = 3.0 + 0.9 * torch.rand(int(m2.sum()), device=self.device)
        self.target_speed[idx] = spd
        self.steps_to_retarget[idx] = 200

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        k = int(idx.numel())
        if k == 0:
            return
        # Mix 35% CMU jump RSI + 65% real walk/jog/run approach states so policy launches reliably from live locomotion!
        is_rsi = torch.rand(k, device=self.device) < 0.35
        qp = torch.empty((k, 40), dtype=torch.float32, device=self.device)
        qv = torch.empty((k, 39), dtype=torch.float32, device=self.device)
        if is_rsi.any():
            nr = int(is_rsi.sum())
            ri = torch.randint(0, self.jump_qpos.shape[0], (nr,), device=self.device)
            qp[is_rsi] = self.jump_qpos[ri]
            qv[is_rsi] = self.jump_qvel[ri]
        nm = ~is_rsi
        if nm.any():
            nw = int(nm.sum())
            wi = torch.randint(0, self.walk_qpos.shape[0], (nw,), device=self.device)
            qp[nm] = self.walk_qpos[wi]
            qv[nm] = self.walk_qvel[wi]
        qp[:, 0:2] = 0.0
        self.qpos[idx] = qp
        self.qvel[idx] = qv
        self.xfrc[idx] = 0.0
        a0 = torch.clamp(qp[:, 7:40] / self.act_scale, -1.0, 1.0)
        self.prev_act[idx] = a0
        self.filt_act[idx] = a0
        self.ctrl[idx] = a0 * self.act_scale
        wp.capture_launch(self.fwd_graph)

        min_fz = torch.minimum(self.site_xpos[idx, self.rf_sid, 2], self.site_xpos[idx, self.lf_sid, 2])
        lift = torch.clamp(0.002 - min_fz, min=0.0)
        if (lift > 0.0).any():
            self.qpos[idx, 2] += lift
            wp.capture_launch(self.fwd_graph)

        self._sample_goals(idx, initial=True)
        # Keep non-RSI speed matched reasonably to initial approach velocity!
        if nm.any():
            vi = torch.hypot(self.qvel[idx[nm], 0], self.qvel[idx[nm], 1]).clamp(0.85, 3.80)
            self.target_speed[idx[nm]] = vi
        self.best_clear[idx] = 0.0
        self.best_pz[idx] = self.qpos[idx, 2]
        self.best_vz[idx] = 0.0
        self.had_air[idx] = False
        self.air_steps[idx] = 0
        self.landed[idx] = False
        self.land_steps[idx] = 0
        self.start_x[idx] = self.qpos[idx, 0]
        self.start_y[idx] = self.qpos[idx, 1]
        self.prev_rf[idx] = self.site_xpos[idx, self.rf_sid]
        self.prev_lf[idx] = self.site_xpos[idx, self.lf_sid]
        self.ep_steps[idx] = 0
        self.ep_task_rew[idx] = 0.0
        self.ep_spd_err[idx] = 0.0
        self.ep_qacc_sum[idx] = 0.0

    @torch.no_grad()
    def get_obs_and_amp(self) -> tuple[torch.Tensor, torch.Tensor]:
        obs, amp = super().get_obs_and_amp()
        # obs[148]: 1.0 signals active jump takeoff/flight command, 0.0 signals landing absorption!
        jumping_flag = ((~self.landed) & (self.ep_steps < 36)).float()
        obs[:, 148] = jumping_flag
        return obs, amp

    @torch.no_grad()
    def step_jump(self, act_in: torch.Tensor):
        act = torch.clamp(act_in, -1.0, 1.0)
        rate_sq = ((act - self.prev_act) ** 2).mean(dim=-1)
        self.prev_act.copy_(act)
        self.xfrc.zero_()

        effort_sq = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        qacc_sq = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        for _ in range(PHYSICS_SUBSTEPS):
            self.filt_act.lerp_(act, MUSCLE_ALPHA)
            self.ctrl.copy_(self.filt_act * self.act_scale)
            wp.capture_launch(self.step_graph)
            effort_sq += ((self.act_force / self.max_force) ** 2).mean(dim=-1)
            qacc_sq += (self.qacc[:, 6:39] ** 2).mean(dim=-1)
        effort_sq *= (1.0 / PHYSICS_SUBSTEPS)
        qacc_sq *= (1.0 / PHYSICS_SUBSTEPS)
        self.ep_qacc_sum += torch.sqrt(qacc_sq + 1e-8)
        self.ep_steps += 1

        ppos = self.qpos[:, 0:3]
        pquat = self.qpos[:, 3:7]
        R = quat_to_mat_batch(pquat)
        up_z = R[:, 2, 2]
        pz = ppos[:, 2]
        ch, sh = extract_heading_batch(pquat)
        finite = torch.isfinite(self.qpos).all(dim=-1) & torch.isfinite(self.qvel).all(dim=-1)

        rf = self.site_xpos[:, self.rf_sid]
        lf = self.site_xpos[:, self.lf_sid]
        min_fz = torch.minimum(rf[:, 2], lf[:, 2])
        self.prev_rf.copy_(rf); self.prev_lf.copy_(lf)

        # Forward progress along target jump direction
        v_fwd = self.qvel[:, 0] * self.goal_dir_x + self.qvel[:, 1] * self.goal_dir_y
        v_lat = -self.qvel[:, 0] * self.goal_dir_y + self.qvel[:, 1] * self.goal_dir_x
        vz = self.qvel[:, 2]
        v_des = torch.clamp(self.target_speed, 1.15, 3.80)
        r_fwd = torch.exp(-0.9 * (v_fwd - v_des) ** 2) * torch.exp(-1.5 * v_lat * v_lat)

        # ONE-SHOT peak clearance + apex reward (prevents bunny-hopping spam!)
        clear_now = torch.clamp(min_fz, 0.0, 0.62)
        in_takeoff = (self.ep_steps <= 26) & (~self.had_air)
        in_air = (min_fz > 0.075) & (up_z > 0.55)
        self.air_steps += in_air.int()
        self.had_air = self.had_air | (self.air_steps >= 4)
        newly_landed = self.had_air & (~self.landed) & (min_fz < 0.045) & (self.ep_steps > 12)
        self.landed = self.landed | newly_landed
        self.land_steps += self.landed.int()

        d_clear = torch.clamp(clear_now - self.best_clear, min=0.0)
        self.best_clear = torch.maximum(self.best_clear, clear_now)
        d_pz = torch.clamp(torch.clamp(pz, 0.0, 1.40) - self.best_pz, min=0.0)
        self.best_pz = torch.maximum(self.best_pz, torch.clamp(pz, 0.0, 1.40))
        d_vz = torch.clamp(torch.clamp(vz, 0.0, 2.75) - self.best_vz, min=0.0)
        self.best_vz = torch.maximum(self.best_vz, torch.clamp(vz, 0.0, 2.75))

        # Strong reward for clearing >=0.34-0.55m (fallen human body height ~0.24-0.30m) once per jump!
        r_one_shot = 14.0 * d_clear + 4.5 * d_pz + 1.2 * d_vz
        # Upright tuck bonus while genuinely airborne
        tuck = torch.clamp((min_fz - 0.14) / 0.30, 0.0, 1.0)
        r_air = in_air.float() * (0.45 + 0.85 * tuck) * torch.clamp(up_z, 0.0, 1.0)
        # Landing absorption & balance bonus (ONLY earned after genuine >=0.28m clearance!)
        cleared = (self.best_clear >= 0.28).float()
        r_land = self.landed.float() * cleared * (
            0.75 * torch.exp(-6.0 * (1.0 - up_z) ** 2)
            + 0.35 * torch.exp(-0.7 * (v_fwd - 0.85 * v_des) ** 2)
        )
        # Takeoff urge: avoid standing still waiting for reset
        r_takeoff = in_takeoff.float() * 0.25 * torch.clamp(vz / 2.2, 0.0, 1.0)

        # Mild posture/smoothness guards (allow natural forward athletic leap lean & dynamic arm drive!)
        chest_h = world_to_heading_batch(ch, sh, self.site_xpos[:, self.chest_sid] - ppos)
        chest_pitch = torch.atan2(chest_h[:, 0], chest_h[:, 2].clamp(min=0.15))
        chest_roll = torch.atan2(chest_h[:, 1], chest_h[:, 2].clamp(min=0.15))
        pen_post = 0.55 * torch.clamp(chest_roll * chest_roll, max=0.6) + 0.35 * torch.clamp((chest_pitch - 0.22) ** 2, max=0.8)
        pen_sm = 0.06 * rate_sq + 0.02 * effort_sq + 0.03 * torch.clamp(qacc_sq / (160.0 * 160.0), max=1.5)
        r_upright = torch.exp(-3.5 * torch.clamp(0.88 - up_z, min=0.0) ** 2)

        task_rew = torch.clamp(
            0.40 * r_fwd + 0.22 * r_upright + r_takeoff + r_air + r_land + r_one_shot - pen_post - pen_sm,
            min=0.0,
        )
        task_rew = torch.where(finite, task_rew, torch.zeros_like(task_rew))
        self.ep_task_rew += task_rew

        _, amp_next = self.get_obs_and_amp()

        h_rel = pz - min_fz
        fallen = (~finite) | (h_rel < 0.32) | (up_z < 0.32)
        timeout = (self.ep_steps >= 85) | (self.land_steps >= 28)
        done_mask = fallen | timeout
        done_code = torch.where(
            fallen, torch.ones(self.N, dtype=torch.uint8, device=self.device),
            torch.where(timeout, torch.full((self.N,), 2, dtype=torch.uint8, device=self.device),
                        torch.zeros(self.N, dtype=torch.uint8, device=self.device)),
        )

        info = {}
        if done_mask.any():
            es = self.ep_steps[done_mask].clamp(min=1).float()
            info["surv"] = float((~fallen[done_mask]).float().mean().item())
            info["clear"] = float(self.best_clear[done_mask].mean().item())
            info["air_ms"] = float(self.air_steps[done_mask].float().mean().item() * 20.0)
            info["pz_max"] = float(self.best_pz[done_mask].mean().item())
            dx = self.qpos[done_mask, 0] - self.start_x[done_mask]
            dy = self.qpos[done_mask, 1] - self.start_y[done_mask]
            info["disp"] = float(torch.hypot(dx, dy).mean().item())
            self.reset_mask(done_mask)

        obs_next, amp_cur = self.get_obs_and_amp()
        return obs_next, amp_cur, amp_next, task_rew, done_code, info


def eval_jump_policy(pol_bin: Path, walk_bin: Path, jog_bin: Path, spr_bin: Path) -> dict:
    """Measure real physics jumps launched straight from live WALK / JOG / SPR approach states
    (plus 0.28m-tall lying-human capsule obstacle clearance test!). Zero external forces."""
    jpol = D.FastAmpw(pol_bin)
    wpol = D.FastAmpw(walk_bin)
    rpol = D.FastAmpw(jog_bin)
    spol = D.FastAmpw(spr_bin)
    m_base = D.build_archetype_model(1.0, 1.0)
    ss = [mujoco.mj_name2id(m_base, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    rf_id, lf_id = ss[7], ss[9]

    results = []
    for mode, app_pol, app_spd, run_flag in [
        ("WALK", wpol, 1.15, False),
        ("JOG",  rpol, 2.35, True),
        ("SPR",  spol, 3.60, True),
    ]:
        d = mujoco.MjData(m_base); mujoco.mj_resetData(m_base, d)
        d.qpos[2] = 0.945; d.qpos[3] = 1.0; mujoco.mj_forward(m_base, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
        # Warm up 1.4s in real locomotion
        for s in range(70):
            rot = D.quat_to_mat(d.qpos[3:7]); cy = math.atan2(rot[1, 0], rot[0, 0])
            obs = D.build_obs(d, ss, pa, cy, app_spd, 1.0)
            if run_flag: obs[148] = 1.0
            pa[:] = app_pol.forward(obs)
            for _ in range(4):
                fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m_base, d)
        x0, y0 = float(d.qpos[0]), float(d.qpos[1])
        best_clear = 0.0; air_f = 0; peak_pz = 0.0; peak_vz = 0.0; fell = False; landed_ok = False
        min_up = 1.0
        for s in range(75): # 1.50s jump + landing
            rot = D.quat_to_mat(d.qpos[3:7]); cy = math.atan2(rot[1, 0], rot[0, 0])
            up = float(rot[2, 2]); min_up = min(min_up, up)
            if up < 0.55 or d.qpos[2] < 0.52: fell = True; break
            obs = D.build_obs(d, ss, pa, cy, app_spd, 1.0)
            obs[148] = 1.0 if s < 36 else 0.0
            if s < 55:
                pa[:] = jpol.forward(obs)
            else:
                pa[:] = app_pol.forward(D.build_obs(d, ss, pa, cy, 0.0 if mode == "WALK" else app_spd, 1.0))
            for _ in range(4):
                fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m_base, d)
            mfz = min(float(d.site_xpos[rf_id, 2]), float(d.site_xpos[lf_id, 2]))
            best_clear = max(best_clear, mfz)
            peak_pz = max(peak_pz, float(d.qpos[2]))
            peak_vz = max(peak_vz, float(d.qvel[2]))
            if mfz > 0.075: air_f += 1
        disp = math.hypot(float(d.qpos[0]) - x0, float(d.qpos[1]) - y0)
        landed_ok = (not fell)
        results.append(dict(mode=mode, clear_m=round(best_clear, 3), air_ms=air_f * 20,
                            pz_max=round(peak_pz, 3), vz_max=round(peak_vz, 2),
                            disp=round(disp, 2), min_up=round(min_up, 2), ok=landed_ok))
    avg_clear = float(np.mean([r["clear_m"] for r in results]))
    ok_cnt = sum(1 for r in results if r["ok"])
    avg_air = float(np.mean([r["air_ms"] for r in results]))
    score = avg_clear * 100.0 + avg_air * 0.15 + ok_cnt * 25.0
    return dict(score=round(score, 2), ok_cnt=ok_cnt, avg_clear=round(avg_clear, 3),
                avg_air_ms=round(avg_air, 1), modes=results)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("train/checkpoints/jump_v1"))
    p.add_argument("--nworld", type=int, default=1024)
    p.add_argument("--rollout-steps", type=int, default=16)
    p.add_argument("--total-steps", type=int, default=45_000_000)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--min-lr", type=float, default=1.5e-5)
    p.add_argument("--amp-w", type=float, default=0.32)
    p.add_argument("--max-minutes", type=float, default=16.0)
    p.add_argument("--eval-every", type=int, default=80)
    p.add_argument("--init-bin", type=Path, default=None)
    p.add_argument("--seed", type=int, default=7711)
    args = p.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdir = Path(r"d:\human_physics\android_demo\app\src\main\assets\policies")

    real_np = build_jump_amp_transitions(root / "data" / "jump_clips.bin", JUMP_CLIP_IDS)
    real_trans = torch.tensor(real_np, dtype=torch.float32, device=device)
    # Mirror transitions to ensure unbiased left/right jumping
    amp_perm, amp_sign = build_amp_mirror_maps(device)
    r_m = torch.cat([real_trans[:, :AMP_DIM][:, amp_perm] * amp_sign,
                     real_trans[:, AMP_DIM:][:, amp_perm] * amp_sign], dim=-1)
    real_trans = torch.cat([real_trans, r_m], dim=0)
    amp_norm = RunningNorm(AMP_DIM * 2, device)
    amp_norm.update(real_trans)

    env = GpuJumpEnv(root / "models" / "phc_humanoid.xml", root / "data" / "jump_clips.bin",
                     root / "data" / "phc_clips.bin", args.nworld, device)
    ac = AmpActorCritic(512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM, device)
    disc = AmpDiscriminator(AMP_DIM * 2).to(device)

    if args.init_bin is not None and args.init_bin.exists():
        w = D.load_ampw(args.init_bin)
        with torch.no_grad():
            ac.actor_fc0.weight.copy_(torch.tensor(w["w0"], device=device))
            ac.actor_fc0.bias.copy_(torch.tensor(w["b0"], device=device))
            ac.actor_fc1.weight.copy_(torch.tensor(w["w1"], device=device))
            ac.actor_fc1.bias.copy_(torch.tensor(w["b1"], device=device))
            ac.actor_out.weight.copy_(torch.tensor(w["w2"], device=device))
            ac.actor_out.bias.copy_(torch.tensor(w["b2"], device=device))
            obs_norm.mean.copy_(torch.tensor(w["obs_mean"], device=device))
            obs_norm.var.copy_(torch.tensor(1.0 / np.maximum(w["obs_inv_std"], 1e-4) ** 2, device=device))
            obs_norm.count = 1e6
        print(f"Warm-started jump actor from {args.init_bin}", flush=True)

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)
    disc_opt = torch.optim.Adam(disc.parameters(), lr=2.5e-5, eps=1e-5)

    N, T = args.nworld, args.rollout_steps
    bs = N * T
    n_iters = max(1, (args.total_steps + bs - 1) // bs)
    raw_obs_b = torch.empty((T, N, OBS_DIM), device=device)
    norm_obs_b = torch.empty((T, N, OBS_DIM), device=device)
    amp_s_b = torch.empty((T, N, AMP_DIM), device=device)
    amp_sn_b = torch.empty((T, N, AMP_DIM), device=device)
    act_b = torch.empty((T, N, ACT_DIM), device=device)
    logp_b = torch.empty((T, N), device=device)
    trew_b = torch.empty((T, N), device=device)
    done_b = torch.empty((T, N), dtype=torch.uint8, device=device)

    obs, amp_s = env.get_obs_and_amp()
    t0 = time.perf_counter()
    best_sc = -1e9
    hist_surv, hist_clr, hist_air, hist_disp = [], [], [], []
    steps = 0
    print(f"GPU Jump Trainer | envs={N} T={T} amp_w={args.amp_w} max_min={args.max_minutes}", flush=True)

    for it in range(1, n_iters + 1):
        if (time.perf_counter() - t0) / 60.0 >= args.max_minutes:
            break
        frac = min(1.0, (it - 1) / max(n_iters - 1, 1))
        lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * frac))
        for pg in opt.param_groups: pg["lr"] = lr_now
        std_now = 0.04 + 0.5 * (0.14 - 0.04) * (1.0 + np.cos(np.pi * frac))

        with torch.no_grad():
            ac.log_std.fill_(float(np.log(std_now)))
            std_vec = torch.exp(torch.clamp(ac.log_std, -3.5, 0.3))
            lp_c = -ACT_DIM * 0.9189385332 - float(torch.clamp(ac.log_std, -3.5, 0.3).sum().item())
            for t in range(T):
                raw_obs_b[t].copy_(obs); amp_s_b[t].copy_(amp_s)
                nobs = obs_norm.normalize(obs); norm_obs_b[t].copy_(nobs)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    mu = ac.actor_mean(nobs).float()
                z = torch.randn_like(mu); act = mu + std_vec * z
                act_b[t].copy_(act); logp_b[t].copy_(lp_c - 0.5 * (z * z).sum(dim=-1))
                obs, amp_s, amp_sn, trew, dc, info = env.step_jump(act)
                amp_sn_b[t].copy_(amp_sn); trew_b[t].copy_(trew); done_b[t].copy_(dc)
                if info:
                    hist_surv.append(info["surv"]); hist_clr.append(info["clear"])
                    hist_air.append(info["air_ms"]); hist_disp.append(info["disp"])
                    hist_surv = hist_surv[-80:]; hist_clr = hist_clr[-80:]
                    hist_air = hist_air[-80:]; hist_disp = hist_disp[-80:]
            steps += bs
            fake_t = torch.cat([amp_s_b.reshape(bs, AMP_DIM), amp_sn_b.reshape(bs, AMP_DIM)], dim=-1)
            fake_n = amp_norm.normalize(fake_t)
            r_style = torch.clamp(1.0 - 0.25 * (disc(fake_n) - 1.0) ** 2, 0.0, 1.0).reshape(T, N)
            rew_b = args.amp_w * r_style + (1.0 - args.amp_w) * trew_b

            vals = ac.critic(norm_obs_b.reshape(-1, OBS_DIM)).reshape(T, N)
            nv_last = ac.critic(obs_norm.normalize(obs)).squeeze(-1)
            adv = torch.zeros_like(rew_b); gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nv = nv_last if t == T - 1 else vals[t + 1]
                nf = (done_b[t] != 1).float(); nd = (done_b[t] == 0).float()
                gae = (rew_b[t] + 0.99 * nv * nf - vals[t]) + 0.99 * 0.95 * nd * gae
                adv[t] = gae
            ret = adv + vals

        ri = torch.randint(0, real_trans.shape[0], (1024,), device=device)
        fi = torch.randint(0, bs, (1024,), device=device)
        xr = (amp_norm.normalize(real_trans[ri]) + 0.06 * torch.randn((1024, AMP_DIM * 2), device=device)).requires_grad_(True)
        xf = fake_n[fi] + 0.06 * torch.randn((1024, AMP_DIM * 2), device=device)
        dr, df = disc(xr), disc(xf)
        gp = torch.autograd.grad(dr.sum(), xr, create_graph=True)[0].pow(2).sum(dim=-1).mean()
        dl = 0.5 * ((dr - 1.0) ** 2).mean() + 0.5 * ((df + 1.0) ** 2).mean() + 5.0 * gp + 0.05 * (dr.pow(2).mean() + df.pow(2).mean())
        disc_opt.zero_grad(set_to_none=True); dl.backward(); disc_opt.step()

        bo, ba, blp = norm_obs_b.reshape(bs, OBS_DIM), act_b.reshape(bs, ACT_DIM), logp_b.reshape(bs)
        badv = (adv.reshape(bs) - adv.mean()) / (adv.std() + 1e-8)
        bret = ret.reshape(bs)
        for _ in range(4):
            perm = torch.randperm(bs, device=device)
            for s0 in range(0, bs, 4096):
                sl = perm[s0:s0+4096]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    mu = ac.actor_mean(bo[sl])
                    std = torch.exp(torch.clamp(ac.log_std, -3.5, 0.3))
                    lp = -0.5 * (((ba[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                    rat = torch.exp(torch.clamp(lp - blp[sl], -10.0, 10.0))
                    pl = torch.max(-badv[sl] * rat, -badv[sl] * torch.clamp(rat, 0.8, 1.2)).mean()
                    vp = ac.critic(bo[sl]).squeeze(-1)
                    vl = 0.5 * ((vp - bret[sl]) ** 2).mean()
                    loss = pl + 0.5 * vl
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()
        obs_norm.update(raw_obs_b.reshape(-1, OBS_DIM))

        if it % args.eval_every == 0 or it == n_iters:
            fps = steps / max(time.perf_counter() - t0, 1e-3)
            tmp = out_dir / "jump_policy_latest.bin"
            export_ampw(ac, obs_norm, tmp)
            ev = eval_jump_policy(tmp, pdir / "amp_policy.bin", pdir / "run_policy.bin", pdir / "sprint_policy.bin")
            print(
                f"[it={it:4d} {steps/1e6:5.1f}M {(time.perf_counter()-t0)/60:4.1f}m FPS={fps:6,.0f}] "
                f"tr_surv={np.mean(hist_surv):.2f} tr_clr={np.mean(hist_clr):.2f}m tr_air={np.mean(hist_air):.0f}ms | "
                f"EVAL sc={ev['score']:6.1f} ok={ev['ok_cnt']}/3 clr={ev['avg_clear']:.3f}m air={ev['avg_air_ms']:.0f}ms | "
                + " ".join(f"{r['mode']}(c={r['clear_m']:.2f},a={r['air_ms']}ms,d={r['disp']:.1f}m,ok={int(r['ok'])})" for r in ev["modes"]),
                flush=True,
            )
            if ev["score"] > best_sc:
                best_sc = ev["score"]
                export_ampw(ac, obs_norm, out_dir / "jump_policy_best.bin")
                (out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")

    if not (out_dir / "jump_policy_best.bin").exists():
        export_ampw(ac, obs_norm, out_dir / "jump_policy_best.bin")
    print(f"DONE best_score={best_sc:.2f} -> {out_dir / 'jump_policy_best.bin'}", flush=True)


if __name__ == "__main__":
    main()
