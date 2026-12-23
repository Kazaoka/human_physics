"""Style-Conditioned Subdued & Diverse Human Get-Up Trainer (160D GETW, GPU Warp + Live CPU Gate).

Extends the proven 160D GpuHumanGetUpEnv WITHOUT changing the GETW binary format:
  - obs[155] = style_caution in [0.0, 1.0]:
      0.0 -> crisp everyday human get-up (compatible with unmodified MuJoCoSimulationCore.cpp)
      0.5 -> calm deliberate get-up
      1.0 -> very subdued, slow, small-motion, quasi-static careful get-up
  - obs[156] = style_side in [-1.0, +1.0]:
      0.0 -> free natural strategy choice
     -1.0 -> gentle preference for left-hand / left-knee lead while rising (pz < 0.72m)
     +1.0 -> gentle preference for right-hand / right-knee lead while rising (pz < 0.72m)

When warm-starting from an unconditioned GETW (obs_inv_std[155] < 1e-3, e.g. r90),
actor_fc0.weight[:, 155:157] and critic[0].weight[:, 155:157] are ZERO-initialized
before setting obs_mean[155:157] = 0.0, obs_inv_std[155:157] = 1.0. This guarantees
EXACT mathematical identity with r90 at step 0 while smoothly unlocking style control!

Key biomechanical fixes over r90:
  - Fixes LeftSide FAIL (endKn=+96.7d, split=63.6d, yawErr=95.3d) via oversampled LeftSide
    + stronger split/yaw/low-foot penalties.
  - Dual CMU AMP discriminators: calm clips (0..5: qv_med=0.54-0.73, vz_p95=0.51-0.68)
    drive style>=0.45 transitions, while all clips (0..8) drive style<0.45.
  - Smooth style-linked tempo, acceleration, vertical speed, arm velocity, torque-rate,
    and cubic fatigue governors so style=1.0 genuinely lowers motion energy!
  - Wider 8-pose reset distribution (incl. seated_back & kneel_fwd) + asymmetric limb jitter.
  - 100% pure physics (0.0N external force at eval & final training).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import warp as wp

from eval_getup_recovery import KEYPOINT_SITES, _euler_zyx_quat, _quat_to_mat, infer_getw, load_getw
from muscle_biomech import compute_muscle_penalties_torch
from train_amp import AmpDiscriminator, RunningNorm as AmpRunningNorm
from train_getup import RunningNorm
from train_getup_amp_gpu import (
    GETUP_AMP_DIM,
    EE_IDX,
    _quat_to_mat_np,
    build_getup_mirror_tables,
    extract_gpu_amp_feat,
)
from train_getup_goal_gpu import GoalGetUpActorCritic, OBS_DIM_GOAL
from train_getup_gpu import (
    ACT_DIM,
    ACT_SCALE_NP,
    MUSCLE_ALPHA,
    PHYSICS_SUBSTEPS,
    euler_zyx_to_quat_batch,
    quat_to_mat_batch,
)
from train_getup_human_gpu import GpuHumanGetUpEnv

MAGIC_GETW = b"GETW"

AUDIT_POSES = [
    ("SupineFaceUp",  -1.55,  0.05, 0.28),
    ("ProneFaceDown",  1.55,  0.05, 0.28),
    ("LeftSide",       0.10,  1.50, 0.28),
    ("RightSide",     -0.10, -1.50, 0.28),
    ("AllFours",       1.25,  0.00, 0.36),
    ("CrouchStumble",  0.55,  0.20, 0.48),
]


def load_getup_amp_subset(clips_bin: Path, clip_ids: list[int], n_per_bucket: int = 900) -> np.ndarray:
    """Load height-balanced 176D (s_t, s_{t+1}) transitions from selected CMU clips."""
    buf = clips_bin.read_bytes()
    assert buf[:4] == b"PHC1"
    n_clips, nq, nv, kd = struct.unpack_from("<IIII", buf, 4)
    off = 20
    all_pairs, all_pz = [], []
    clip_set = set(clip_ids)
    for ci in range(n_clips):
        nf, _dt = struct.unpack_from("<If", buf, off)
        off += 8
        qpos = np.frombuffer(buf, dtype="<f4", count=nf * nq, offset=off).reshape(nf, nq).astype(np.float64)
        off += nf * nq * 4
        qvel = np.frombuffer(buf, dtype="<f4", count=nf * nv, offset=off).reshape(nf, nv).astype(np.float64)
        off += nf * nv * 4
        kpts = np.frombuffer(buf, dtype="<f4", count=nf * kd, offset=off).reshape(nf, 10, 3).astype(np.float64)
        off += nf * kd * 4
        if ci not in clip_set or nf < 3:
            continue
        ppos = qpos[:, 0:3]
        R = _quat_to_mat_np(qpos[:, 3:7])
        pz = np.clip(ppos[:, 2:3], 0.0, 2.0)
        local_up = R[:, 2, :]
        local_lv = np.einsum("nji,nj->ni", R, qvel[:, 0:3])
        local_av = qvel[:, 3:6]
        jq = qpos[:, 7:40]
        jdq = qvel[:, 6:39] * 0.1
        ee_rel = kpts[:, EE_IDX, :] - ppos[:, None, :]
        ee_loc = np.einsum("nki,nij->nkj", ee_rel, R).reshape(nf, 12)
        feat = np.concatenate([pz, local_up, local_lv, local_av, jq, jdq, ee_loc], axis=-1).astype(np.float32)
        pairs = np.concatenate([feat[:-1], feat[1:]], axis=-1)
        all_pairs.append(pairs)
        all_pz.append(ppos[:-1, 2])
    P = np.concatenate(all_pairs, axis=0)
    Z = np.concatenate(all_pz, axis=0)
    rng = np.random.default_rng(42 + len(clip_ids))
    buckets = [P[Z < 0.32], P[(Z >= 0.32) & (Z < 0.72)], P[Z >= 0.72]]
    bal = []
    for b in buckets:
        idx = rng.choice(len(b), size=n_per_bucket, replace=(len(b) < n_per_bucket))
        bal.append(b[idx])
    return np.concatenate(bal, axis=0).astype(np.float32)


def export_style_getw(ac: GoalGetUpActorCritic, obs_norm: RunningNorm, out_path: Path) -> None:
    """Export 160D GETW preserving obs[155:157] (style_caution, style_side) normalization = (0.0, 1.0)."""
    mean = obs_norm.mean.detach().cpu().numpy().astype(np.float32).copy()
    var = obs_norm.var.detach().cpu().numpy().astype(np.float32).copy()
    # Keep 149:152 (untrained body schema) and 157:160 (unused pad) zeroed out;
    # keep 155:157 pinned to identity so style_caution in [0,1] & style_side in [-1,1] stay exact!
    mean[149:152] = 0.0
    var[149:152] = 1e12
    mean[155:157] = 0.0
    var[155:157] = 1.0
    mean[157:160] = 0.0
    var[157:160] = 1e12
    inv_std = (1.0 / np.sqrt(var + 1e-8)).astype(np.float32)
    inv_std[149:152] = 0.0
    inv_std[155:157] = 1.0
    inv_std[157:160] = 0.0

    w0 = ac.actor_fc0.weight.detach().cpu().numpy().astype(np.float32)
    b0 = ac.actor_fc0.bias.detach().cpu().numpy().astype(np.float32)
    w1 = ac.actor_fc1.weight.detach().cpu().numpy().astype(np.float32)
    b1 = ac.actor_fc1.bias.detach().cpu().numpy().astype(np.float32)
    w2 = ac.actor_out.weight.detach().cpu().numpy().astype(np.float32)
    b2 = ac.actor_out.bias.detach().cpu().numpy().astype(np.float32)
    h1, obs_d = w0.shape
    h2 = w1.shape[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(MAGIC_GETW)
        f.write(struct.pack("<IIII", obs_d, h1, h2, ACT_DIM))
        for arr in (mean, inv_std, w0, b0, w1, b1, w2, b2):
            f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())


def build_getup_style_obs_np(
    data: mujoco.MjData,
    site_ids: list[int],
    prev_act: np.ndarray,
    goal_yaw: float = 0.0,
    style_caution: float = 0.0,
    style_side: float = 0.0,
) -> np.ndarray:
    ppos = data.qpos[0:3]
    pquat = data.qpos[3:7]
    m = _quat_to_mat(pquat)
    pz = float(np.clip(ppos[2], 0.0, 2.0))
    local_up = np.array([m[2, 0], m[2, 1], m[2, 2]], dtype=np.float64)
    local_lv = m.T @ data.qvel[0:3]
    local_av = data.qvel[3:6].copy()
    kpts_loc = np.concatenate([m.T @ (data.site_xpos[sid] - ppos) for sid in site_ids])
    kpts_z = np.array([float(np.clip(data.site_xpos[sid][2], 0.0, 2.2)) for sid in site_ids], dtype=np.float64)
    g_loc = m.T @ np.array([np.cos(goal_yaw), np.sin(goal_yaw), 0.0], dtype=np.float64)
    pad5 = np.array([style_caution, style_side, 0.0, 0.0, 0.0], dtype=np.float64)
    return np.concatenate([
        np.array([pz]), local_up, local_lv, local_av,
        data.qpos[7:40], data.qvel[6:39] * 0.1,
        kpts_loc, kpts_z, prev_act,
        np.zeros(3, dtype=np.float64), g_loc, pad5,
    ]).astype(np.float32)


def eval_getup_style_cpu(
    mjm: mujoco.MjModel,
    mjd: mujoco.MjData,
    sids: list[int],
    pol: dict,
    style_caution: float = 0.0,
    style_side: float = 0.0,
    goal_yaw: float = 0.0,
    max_steps: int = 380,
) -> dict:
    """Evaluate 6 canonical poses on CPU MuJoCo 4.1.0 with explicit (style_caution, style_side)."""
    WARM = 15
    rows = []
    for name, pit, rol, z0 in AUDIT_POSES:
        mujoco.mj_resetData(mjm, mjd)
        mjd.qpos[2] = z0
        mjd.qpos[3:7] = _euler_zyx_quat(0.0, pit, rol)
        mujoco.mj_forward(mjm, mjd)
        for _ in range(25):
            mujoco.mj_step(mjm, mjd)
        pa = np.clip(mjd.qpos[7:40] / ACT_SCALE_NP, -1.0, 1.0)
        fa = pa.copy()

        qv_list, qa_list, vz_list, arm_list = [], [], [], []
        lift_kn, lift_comp, lift_fpxy = [], [], []
        end_rks, end_lks, end_splits, end_yaws = [], [], [], []
        max_low_fz = 0.0
        bridge_steps = 0
        both_load_f = 0
        stand_streak = 0
        t_stand = -1.0
        r_lead_cnt = 0
        l_lead_cnt = 0
        for st in range(max_steps):
            obs = build_getup_style_obs_np(mjd, sids, pa, goal_yaw, style_caution, style_side)
            act = np.clip(infer_getw(pol, obs), -1.0, 1.0)
            pa = act.copy()
            for _ in range(PHYSICS_SUBSTEPS):
                fa += MUSCLE_ALPHA * (act - fa)
                mjd.ctrl[:] = fa * ACT_SCALE_NP
                mujoco.mj_step(mjm, mjd)

            pz = float(mjd.qpos[2])
            sp = mjd.site_xpos[sids]
            rf, lf = sp[7], sp[9]
            rh, lh = sp[3], sp[5]
            rk_deg = float(np.rad2deg(mjd.qpos[7 + 22]))
            lk_deg = float(np.rad2deg(mjd.qpos[7 + 29]))
            R = _quat_to_mat(mjd.qpos[3:7])
            up_z, m6 = float(R[2, 2]), float(R[2, 0])
            cz, hz = float(sp[1, 2]), float(sp[0, 2])
            if pz > 0.78 and up_z > 0.85 and hz > 1.40:
                stand_streak += 1
                if t_stand < 0.0:
                    t_stand = st * 0.02
            else:
                stand_streak = 0
            if pz < 0.78 and st >= WARM:
                qv_list.append(float(np.sqrt(np.mean(mjd.qvel[6:39] ** 2))))
                qa_list.append(float(np.sqrt(np.mean(mjd.qacc[6:39] ** 2))))
                vz_list.append(float(mjd.qvel[2]))
                arm_list.append(float(np.mean(np.abs(mjd.qvel[[6+9, 6+10, 6+12, 6+14, 6+15, 6+17]]))))
                if min(float(rh[2]), float(lh[2])) < 0.14:
                    if float(rh[2]) < float(lh[2]) - 0.02:
                        r_lead_cnt += 1
                    elif float(lh[2]) < float(rh[2]) - 0.02:
                        l_lead_cnt += 1
                if m6 > 0.35 and pz > 0.28 and cz < pz + 0.12 and up_z < 0.75:
                    bridge_steps += 1
            if 0.35 <= pz <= 0.72:
                lift_kn.append(max(rk_deg, lk_deg))
                lift_comp.append(float(rk_deg < 45.0 and lk_deg < 45.0))
                d_rf = float(np.hypot(rf[0] - mjd.qpos[0], rf[1] - mjd.qpos[1]))
                d_lf = float(np.hypot(lf[0] - mjd.qpos[0], lf[1] - mjd.qpos[1]))
                lift_fpxy.append(min(d_rf, d_lf) * 100.0)
                d_mid = float(np.hypot(mjd.qpos[0] - 0.5 * (rf[0] + lf[0]), mjd.qpos[1] - 0.5 * (rf[1] + lf[1])))
                if pz >= 0.38 and rf[2] < 0.085 and lf[2] < 0.085 and d_mid < 0.35 and rk_deg > 25.0 and lk_deg > 25.0:
                    both_load_f += 1
            if pz < 0.55 and st >= 10:
                max_low_fz = max(max_low_fz, float(rf[2]), float(lf[2]))
            if st >= max_steps - 25:
                end_rks.append(rk_deg)
                end_lks.append(lk_deg)
                end_splits.append(abs(float(np.rad2deg(mjd.qpos[7 + 19] - mjd.qpos[7 + 26]))))
                end_yaws.append(abs(float(np.rad2deg(np.arctan2(R[1, 0], R[0, 0])))))

        passed = (stand_streak >= 20) and (float(mjd.qpos[2]) > 0.80)
        rows.append(dict(
            name=name,
            passed=passed,
            t_stand=t_stand if t_stand >= 0 else 8.0,
            qv_med=float(np.median(qv_list)) if qv_list else 3.0,
            qa_med=float(np.median(qa_list)) if qa_list else 150.0,
            qa_rise=float(np.mean(qa_list)) if qa_list else 150.0,
            vz95=float(np.percentile(vz_list, 95)) if vz_list else 2.0,
            arm95=float(np.percentile(arm_list, 95)) if arm_list else 5.0,
            lift_kn=float(np.mean(lift_kn)) if lift_kn else 0.0,
            comp=100.0 * float(np.mean(lift_comp)) if lift_comp else 100.0,
            fp_xy=float(np.mean(lift_fpxy)) if lift_fpxy else 99.9,
            low_fz=max_low_fz,
            end_kn_min=min(float(np.mean(end_rks)), float(np.mean(end_lks))),
            split=float(np.mean(end_splits)),
            yaw_err=float(np.mean(end_yaws)),
            both_ok=int(both_load_f >= 3),
            bridge=bridge_steps,
            side_bias=(r_lead_cnt - l_lead_cnt) / max(1, r_lead_cnt + l_lead_cnt),
        ))

    return dict(
        style=style_caution,
        side=style_side,
        passed=sum(int(r["passed"]) for r in rows),
        left_side_ok=int(next(r["passed"] for r in rows if r["name"] == "LeftSide")),
        t_stand=float(np.mean([r["t_stand"] for r in rows])),
        qv_med=float(np.mean([r["qv_med"] for r in rows])),
        qa_med=float(np.mean([r["qa_med"] for r in rows])),
        qa_rise=float(np.mean([r["qa_rise"] for r in rows])),
        vz95=float(np.mean([r["vz95"] for r in rows])),
        arm95=float(np.mean([r["arm95"] for r in rows])),
        lift_kn=float(np.mean([r["lift_kn"] for r in rows])),
        comp=float(np.mean([r["comp"] for r in rows])),
        fp_xy=float(np.mean([r["fp_xy"] for r in rows])),
        low_fz_max=float(max(r["low_fz"] for r in rows)),
        end_kn_min=float(min(r["end_kn_min"] for r in rows)),
        split_max=float(max(r["split"] for r in rows)),
        yaw_err=float(np.mean([r["yaw_err"] for r in rows])),
        yaw_err_max=float(max(r["yaw_err"] for r in rows)),
        both_load=sum(r["both_ok"] for r in rows),
        bridge=sum(r["bridge"] for r in rows),
        side_bias=float(np.mean([r["side_bias"] for r in rows])),
        rows=rows,
    )


class GpuStyleGetUpEnv(GpuHumanGetUpEnv):
    """Style- and strategy-conditioned 160D get-up environment."""

    def __init__(self, xml_path: Path, nworld: int, device: torch.device,
                 calm_scale: float = 1.0, leftside_boost: float = 1.0) -> None:
        self.style_caution = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.style_side = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.calm_scale = float(calm_scale)
        self.leftside_boost = float(leftside_boost)
        super().__init__(xml_path, nworld, device)
        self.pad5 = torch.zeros((self.N, 5), dtype=torch.float32, device=device)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return
        k = int(idx.numel())
        u = torch.rand(k, device=self.device)
        yaw = (torch.rand(k, device=self.device) * 2.0 - 1.0) * np.pi
        pitch = torch.zeros(k, device=self.device)
        roll = torch.zeros(k, device=self.device)
        z0 = torch.full((k,), 0.28, device=self.device)

        # Sample style_caution: 30% crisp (0.0), 25% medium (0.3-0.7), 45% subdued (0.8-1.0)
        us = torch.rand(k, device=self.device)
        sc = torch.where(
            us < 0.30,
            torch.zeros(k, device=self.device),
            torch.where(
                us < 0.55,
                0.30 + 0.40 * torch.rand(k, device=self.device),
                0.80 + 0.20 * torch.rand(k, device=self.device),
            ),
        )
        # Sample style_side: 40% free (0), 30% left-lead (-1), 30% right-lead (+1)
        usd = torch.rand(k, device=self.device)
        ss = torch.where(usd < 0.40, 0.0, torch.where(usd < 0.70, -1.0, 1.0))
        self.style_caution[idx] = sc
        self.style_side[idx] = ss

        # Diverse 8 fallen postures with slight LeftSide oversample (fixing r90 LeftSide FAIL!)
        m_sup = u < 0.18
        m_pro = (u >= 0.18) & (u < 0.34)
        m_lsd = (u >= 0.34) & (u < 0.51)
        m_rsd = (u >= 0.51) & (u < 0.64)
        m_af  = (u >= 0.64) & (u < 0.75)
        m_cr  = (u >= 0.75) & (u < 0.86)
        m_set = (u >= 0.86) & (u < 0.93)
        m_knl = u >= 0.93

        pitch[m_sup] = -1.70 + 0.35 * torch.rand(int(m_sup.sum()), device=self.device)
        roll[m_sup]  = -0.25 + 0.50 * torch.rand(int(m_sup.sum()), device=self.device)
        pitch[m_pro] =  1.35 + 0.35 * torch.rand(int(m_pro.sum()), device=self.device)
        roll[m_pro]  = -0.25 + 0.50 * torch.rand(int(m_pro.sum()), device=self.device)
        pitch[m_lsd] = -0.32 + 0.64 * torch.rand(int(m_lsd.sum()), device=self.device)
        roll[m_lsd]  =  1.25 + 0.45 * torch.rand(int(m_lsd.sum()), device=self.device)
        pitch[m_rsd] = -0.32 + 0.64 * torch.rand(int(m_rsd.sum()), device=self.device)
        roll[m_rsd]  = -1.70 + 0.45 * torch.rand(int(m_rsd.sum()), device=self.device)
        pitch[m_af]  =  1.05 + 0.35 * torch.rand(int(m_af.sum()), device=self.device)
        roll[m_af]   = -0.25 + 0.50 * torch.rand(int(m_af.sum()), device=self.device)
        z0[m_af]     =  0.34 + 0.05 * torch.rand(int(m_af.sum()), device=self.device)
        pitch[m_cr]  =  0.30 + 0.55 * torch.rand(int(m_cr.sum()), device=self.device)
        roll[m_cr]   = -0.30 + 0.60 * torch.rand(int(m_cr.sum()), device=self.device)
        z0[m_cr]     =  0.44 + 0.08 * torch.rand(int(m_cr.sum()), device=self.device)
        pitch[m_set] = -0.95 + 0.30 * torch.rand(int(m_set.sum()), device=self.device)
        roll[m_set]  = -0.20 + 0.40 * torch.rand(int(m_set.sum()), device=self.device)
        z0[m_set]    =  0.24 + 0.04 * torch.rand(int(m_set.sum()), device=self.device)
        pitch[m_knl] =  0.30 + 0.30 * torch.rand(int(m_knl.sum()), device=self.device)
        roll[m_knl]  = -0.18 + 0.36 * torch.rand(int(m_knl.sum()), device=self.device)
        z0[m_knl]    =  0.48 + 0.05 * torch.rand(int(m_knl.sum()), device=self.device)

        q = euler_zyx_to_quat_batch(yaw, pitch, roll)
        qpos_new = torch.zeros((k, 40), dtype=torch.float32, device=self.device)
        qpos_new[:, 2] = z0
        qpos_new[:, 3:7] = q
        # Wider limb jitter (+/-0.28 rad) to induce diverse subdued get-up strategies
        qpos_new[:, 7:40] = (torch.rand((k, 33), device=self.device) * 2.0 - 1.0) * 0.28
        if m_set.any():
            qpos_new[m_set, 7 + 19] = -1.15 + 0.25 * torch.rand(int(m_set.sum()), device=self.device)
            qpos_new[m_set, 7 + 26] = -1.15 + 0.25 * torch.rand(int(m_set.sum()), device=self.device)
        if m_knl.any():
            qpos_new[m_knl, 7 + 22] = 1.35 + 0.30 * torch.rand(int(m_knl.sum()), device=self.device)
            qpos_new[m_knl, 7 + 29] = 1.35 + 0.30 * torch.rand(int(m_knl.sum()), device=self.device)
        # On 40% of supine/side resets, pre-bend ONE random knee so asymmetric subdued rises emerge!
        m_asym = (m_sup | m_lsd | m_rsd) & (torch.rand(k, device=self.device) < 0.40)
        if m_asym.any():
            ai = torch.nonzero(m_asym, as_tuple=False).squeeze(-1)
            pick_r = torch.rand(int(ai.numel()), device=self.device) < 0.5
            bend = 0.45 + 0.85 * torch.rand(int(ai.numel()), device=self.device)
            qpos_new[ai, 7 + 22] = torch.where(pick_r, bend, qpos_new[ai, 7 + 22])
            qpos_new[ai, 7 + 29] = torch.where(~pick_r, bend, qpos_new[ai, 7 + 29])

        # Stage-2 + Both-Feet Squat RSI
        m_rsi = torch.zeros(k, dtype=torch.bool, device=self.device)
        if self.s2_qpos_bank is not None and self.s2_qpos_bank.shape[0] > 0 and self.rsi_frac > 0.0:
            m_rsi = torch.rand(k, device=self.device) < self.rsi_frac
            n_rsi = int(m_rsi.sum().item())
            if n_rsi > 0:
                pick = torch.randint(0, self.s2_qpos_bank.shape[0], (n_rsi,), device=self.device)
                q_rsi = self.s2_qpos_bank[pick].clone()
                q_rsi[:, 7:40] += (torch.rand((n_rsi, 33), device=self.device) * 2.0 - 1.0) * 0.10
                qpos_new[m_rsi] = q_rsi

        gy = (torch.rand(k, device=self.device) * 2.0 - 1.0) * np.pi
        self.goal_yaw[idx] = gy
        self.goal_dir_w[idx, 0] = torch.cos(gy)
        self.goal_dir_w[idx, 1] = torch.sin(gy)
        self.goal_dir_w[idx, 2] = 0.0

        self.qpos[idx] = qpos_new
        self.qvel[idx] = 0.0
        self.ctrl[idx] = qpos_new[:, 7:40]
        self.xfrc[idx] = 0.0
        a0 = torch.clamp(qpos_new[:, 7:40] / self.act_scale, -1.0, 1.0)
        self.prev_act[idx] = a0
        self.prev2_act[idx] = a0
        self.prev_qvel[idx] = 0.0
        self.prev_tau[idx] = 0.0
        self.qvel_lp[idx] = 0.0
        self.filt_act[idx] = a0
        self.ep_steps[idx] = 0
        self.stand_streak[idx] = 0
        self.bridge_streak[idx] = 0
        self.ep_rew[idx] = 0.0
        self.ep_qacc_rise_sum[idx] = 0.0
        self.ep_rise_cnt[idx] = 0
        self.ep_qvel_rise_max[idx] = 0.0

        if self.use_dr:
            self.str_scale[idx, 0] = 0.68 + 0.48 * torch.rand(k, device=self.device)
            self.extra_mass_n[idx] = torch.where(
                torch.rand(k, device=self.device) < 0.45,
                135.0 * torch.rand(k, device=self.device),
                torch.zeros(k, device=self.device),
            )
        else:
            self.str_scale[idx, 0] = 1.0
            self.extra_mass_n[idx] = 0.0

        wp.capture_launch(self.fwd_graph)
        if k == self.N:
            for _ in range(25):
                wp.capture_launch(self.step_graph)
        self.prev_rf[idx] = self.site_xpos[idx, self.rf_sid]
        self.prev_lf[idx] = self.site_xpos[idx, self.lf_sid]
        self.prev_r_down[idx] = self.site_xpos[idx, self.rf_sid, 2] < 0.08
        self.prev_l_down[idx] = self.site_xpos[idx, self.lf_sid, 2] < 0.08
        zs = torch.clamp(self.qpos[idx, 2], 0.10, 0.60)
        self.z_start[idx] = zs
        # Style-linked target rise time: 1.60s (crisp) -> 4.00s (ultra-subdued/slow)
        t_base = torch.clamp((0.91 - zs) / 0.36, 0.90, 2.10)
        self.t_rise[idx] = t_base * (1.0 + 1.15 * sc)
        self.stage2_steps[idx] = torch.where(m_rsi, torch.full((k,), 4, dtype=torch.int32, device=self.device), torch.zeros(k, dtype=torch.int32, device=self.device))
        self.stage2_done[idx] = m_rsi
        self.both_load_steps[idx] = 0
        self.both_load_done[idx] = False
        self.rolled_done[idx] = (~m_sup) | m_rsi

    @torch.no_grad()
    def get_obs(self) -> torch.Tensor:
        obs = super().get_obs()
        obs[:, 155] = self.style_caution
        obs[:, 156] = self.style_side
        return obs

    @torch.no_grad()
    def step(self, act_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        # Call base physics & reward, then layer style-caution tempo/energy/side/posture shaping
        # (guard with done_code == 0 so terminated/auto-reset envs never leak post-reset pose!)
        sc_pre = self.style_caution.clone()
        ss_pre = self.style_side.clone()
        obs, base_rew, done_code, info = super().step(act_in)
        alive = (done_code == 0).float()
        sc = sc_pre
        ss = ss_pre
        pz = self.qpos[:, 2]
        sp = self.site_xpos[:, self.site_ids, :]
        rf, lf = sp[:, 7, :], sp[:, 9, :]
        rh, lh = sp[:, 3, :], sp[:, 5, :]
        jqv = self.qvel[:, 6:39]
        qvel_rms = torch.sqrt((jqv ** 2).mean(dim=-1) + 1e-8)
        qacc_rms = torch.sqrt((self.qacc[:, 6:39] ** 2).mean(dim=-1) + 1e-8)
        vz_abs = self.qvel[:, 2].abs()
        arm_spd = jqv[:, 9:19].abs().mean(dim=-1)
        rising = (pz < 0.78).float() * alive

        # Style-linked governor knees (strictly tighter as style_caution -> 1.0!)
        qv_knee = 1.65 - 0.80 * sc       # 1.65 (crisp) -> 0.85 (subdued)
        qa_knee = 55.0 - 33.0 * sc       # 55.0 (crisp) -> 22.0 (subdued)
        vz_knee = 0.82 - 0.42 * sc       # 0.82 (crisp) -> 0.40 (subdued)
        arm_knee = 2.60 - 1.30 * sc      # 2.60 (crisp) -> 1.30 (subdued)

        qv_over = torch.clamp(qvel_rms - qv_knee, min=0.0)
        qa_over = torch.clamp(qacc_rms - qa_knee, min=0.0)
        vz_over = torch.clamp(vz_abs - vz_knee, min=0.0)
        arm_over = torch.clamp(arm_spd - arm_knee, min=0.0)

        # Gentle style multiplier: slashes reward when rushing during subdued mode!
        style_pen = self.calm_scale * rising * (0.25 + 1.35 * sc) * (
            1.40 * qv_over.pow(2)
            + 0.00055 * qa_over.pow(2)
            + 2.40 * vz_over.pow(2)
            + 0.65 * arm_over.pow(2)
        )
        # Explicit quiet-rising bonus when moving slowly and smoothly while style_caution is high
        r_calm_rise = rising * sc * 0.90 * torch.exp(-1.5 * qv_over.pow(2) - 0.001 * qa_over.pow(2) - 2.0 * vz_over.pow(2))

        # Side strategy bias (creates distinct Left-lead vs Right-lead subdued variations!)
        r_side = torch.zeros_like(pz)
        low_rise = (pz > 0.18) & (pz < 0.70) & (done_code == 0)
        if (ss != 0.0).any():
            r_hand_down = (rh[:, 2] < 0.16).float()
            l_hand_down = (lh[:, 2] < 0.16).float()
            r_knee_flex = self.qpos[:, 7 + 22]
            l_knee_flex = self.qpos[:, 7 + 29]
            lead_asym = 0.5 * (r_hand_down - l_hand_down) + 0.5 * torch.tanh(r_knee_flex - l_knee_flex)
            r_side = low_rise.float() * 0.65 * torch.clamp(ss * lead_asym, -1.0, 1.0)

        # Fix r90 defects: stricter standing hip-split & low-foot scorpion guard & yaw alignment
        hip_split = (self.qpos[:, 7 + 19] - self.qpos[:, 7 + 26]).abs()
        pen_split_extra = alive * (pz > 0.72).float() * 1.40 * torch.clamp(hip_split - 0.14, min=0.0)
        low_foot_over = alive * (pz < 0.55).float() * torch.clamp(torch.maximum(rf[:, 2], lf[:, 2]) - 0.26, min=0.0)
        pen_low_foot_extra = 2.60 * low_foot_over.pow(2)

        style_mult = torch.exp(-0.35 * torch.clamp(style_pen, max=5.0))
        rew = torch.where(
            done_code == 0,
            torch.clamp((base_rew + r_calm_rise + r_side) * style_mult - 0.45 * (pen_split_extra + pen_low_foot_extra), min=0.0),
            base_rew,
        )
        rew = torch.where(done_code == 1, torch.zeros_like(rew), rew)
        return obs, rew, done_code, info


def style_score(ev0: dict, ev1: dict, side_m1: float, side_p1: float) -> tuple:
    """Strict lexicographic promotion key favoring 6/6 style=0 + genuine calm/subdued style=1 + side diversity."""
    calm_gain = (ev0["qv_med"] - ev1["qv_med"]) + 0.8 * (ev0["vz95"] - ev1["vz95"])
    is_genuinely_calmer = int(ev1["qv_med"] <= ev0["qv_med"] * 0.90 and ev1["vz95"] <= ev0["vz95"] * 0.92)
    div_ok = int(abs(side_p1 - side_m1) >= 0.08)
    s0_good = int(ev0["passed"] == 6 and ev0["bridge"] <= 5 and ev0["split_max"] <= 20.0 and ev0["low_fz_max"] <= 0.46)
    s1_good = int(ev1["passed"] >= 5 and ev1["bridge"] <= 5)
    numeric = (
        -0.025 * ev0["qa_rise"]
        -0.030 * ev1["qa_med"]
        -1.50 * ev1["qv_med"]
        -1.80 * ev1["vz95"]
        -0.04 * ev0["split_max"]
        -3.50 * max(0.0, ev0["low_fz_max"] - 0.42)
        -0.02 * ev0["yaw_err"]
        +0.60 * min(1.0, max(-0.5, calm_gain))
        +0.25 * min(0.8, abs(side_p1 - side_m1))
        +0.20 * ev0["both_load"]
        +0.20 * ev1["both_load"]
    )
    return (
        int(ev0["passed"] >= 5),
        s0_good,
        int(ev0["passed"] == 6),
        s1_good,
        int(ev1["passed"] == 6),
        is_genuinely_calmer,
        div_ok,
        round(numeric, 4),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--timesteps", type=int, default=120_000_000)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--rollout-steps", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.4e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--std-start", type=float, default=0.18)
    ap.add_argument("--std-end", type=float, default=0.05)
    ap.add_argument("--amp-weight", type=float, default=0.45)
    ap.add_argument("--calm-amp-weight", type=float, default=0.62)
    ap.add_argument("--calm-scale", type=float, default=1.0)
    ap.add_argument("--l2c2-weight", type=float, default=0.20)
    ap.add_argument("--rsi-start", type=float, default=0.22)
    ap.add_argument("--rsi-end", type=float, default=0.08)
    ap.add_argument("--use-dr", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=120.0)
    ap.add_argument("--eval-every", type=int, default=80)
    ap.add_argument("--seed", type=int, default=701)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    root = Path(__file__).resolve().parents[1]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = root / "models" / "phc_humanoid.xml"
    clips_bin = root / "data" / "getup_clips.bin"

    env = GpuStyleGetUpEnv(xml_path, args.num_envs, device, calm_scale=args.calm_scale)
    env.use_dr = bool(args.use_dr)
    env.assist_n = 0.0
    env.rsi_frac = float(args.rsi_start)
    env.reset_mask(torch.ones(env.N, dtype=torch.bool, device=device))

    mjm_cpu = mujoco.MjModel.from_xml_path(str(xml_path))
    mjd_cpu = mujoco.MjData(mjm_cpu)
    sids_cpu = [mujoco.mj_name2id(mjm_cpu, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]

    ac = GoalGetUpActorCritic(OBS_DIM_GOAL, 512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM_GOAL).to(device)

    # Dual real-human CMU AMP pools: calm (clips 0..5) vs all (clips 0..8)
    _, _, _, _, amp_p, amp_s = build_getup_mirror_tables(device)
    def make_pool(cids):
        raw = torch.from_numpy(load_getup_amp_subset(clips_bin, cids, 900)).to(device)
        mir = torch.cat([raw[:, :GETUP_AMP_DIM][:, amp_p] * amp_s, raw[:, GETUP_AMP_DIM:][:, amp_p] * amp_s], dim=-1)
        return torch.cat([raw, mir], dim=0)

    real_all = make_pool(list(range(9)))
    real_calm = make_pool(list(range(6)))
    amp_norm = AmpRunningNorm(GETUP_AMP_DIM * 2, device)
    amp_norm.update(real_all)
    disc_all = AmpDiscriminator(GETUP_AMP_DIM * 2).to(device)
    disc_calm = AmpDiscriminator(GETUP_AMP_DIM * 2).to(device)
    opt_da = torch.optim.AdamW(disc_all.parameters(), lr=1.5e-5, weight_decay=1e-3, eps=1e-5)
    opt_dc = torch.optim.AdamW(disc_calm.parameters(), lr=1.5e-5, weight_decay=1e-3, eps=1e-5)

    # Load warm-start GETW policy (zero-init obs[155:157] columns if previously untrained!)
    bp = load_getw(args.init_bin)
    already_cond = bool(bp["obs_inv_std"][155] > 0.1)
    with torch.no_grad():
        mean_np = bp["obs_mean"].copy()
        inv_np = bp["obs_inv_std"].copy()
        var_np = (1.0 / np.maximum(inv_np, 1e-6)) ** 2
        mean_np[155:157] = 0.0
        var_np[155:157] = 1.0
        obs_norm.mean.copy_(torch.from_numpy(mean_np).to(device))
        obs_norm.var.copy_(torch.from_numpy(var_np).to(device))
        obs_norm.count.fill_(1e6)
        w0 = torch.from_numpy(bp["w0"]).to(device).clone()
        if not already_cond:
            w0[:, 155:157] = 0.0
            ac.critic[0].weight[:, 155:157].zero_()
            print("  [ZERO-INIT] Unconditioned GETW detected -> zero-initialized obs[155:157] input columns for exact identity at step 0!", flush=True)
        else:
            print("  [RESUME-COND] Conditioned style GETW detected -> preserving trained obs[155:157] weights!", flush=True)
        ac.actor_fc0.weight.copy_(w0)
        ac.actor_fc0.bias.copy_(torch.from_numpy(bp["b0"]).to(device))
        ac.actor_fc1.weight.copy_(torch.from_numpy(bp["w1"]).to(device))
        ac.actor_fc1.bias.copy_(torch.from_numpy(bp["b1"]).to(device))
        ac.actor_out.weight.copy_(torch.from_numpy(bp["w2"]).to(device))
        ac.actor_out.bias.copy_(torch.from_numpy(bp["b2"]).to(device))
        ac.log_std.fill_(float(np.log(args.std_start)))

    def eval_pair(bin_p: Path) -> tuple[dict, dict, float, float]:
        pol = load_getw(bin_p)
        e0 = eval_getup_style_cpu(mjm_cpu, mjd_cpu, sids_cpu, pol, style_caution=0.0, style_side=0.0)
        e1 = eval_getup_style_cpu(mjm_cpu, mjd_cpu, sids_cpu, pol, style_caution=1.0, style_side=0.0)
        em = eval_getup_style_cpu(mjm_cpu, mjd_cpu, sids_cpu, pol, style_caution=0.8, style_side=-1.0)
        ep = eval_getup_style_cpu(mjm_cpu, mjd_cpu, sids_cpu, pol, style_caution=0.8, style_side=+1.0)
        return e0, e1, em["side_bias"], ep["side_bias"]

    base0, base1, bs_m, bs_p = eval_pair(args.init_bin)
    best_key = style_score(base0, base1, bs_m, bs_p)
    best_info = {"e0": {k: v for k, v in base0.items() if k != "rows"}, "e1": {k: v for k, v in base1.items() if k != "rows"}, "side_m1": bs_m, "side_p1": bs_p, "key": list(best_key)}
    export_style_getw(ac, obs_norm, args.out_dir / "getup_policy_best.bin")
    (args.out_dir / "best_metrics.json").write_text(json.dumps(best_info, indent=2), encoding="utf-8")
    print(
        f"=== BASELINE ({args.init_bin.name}) | s0: {base0['passed']}/6 L={base0['left_side_ok']} qv={base0['qv_med']:.2f} vz={base0['vz95']:.2f} qa={base0['qa_rise']:.1f} split={base0['split_max']:.1f}d lfz={base0['low_fz_max']:.2f}m yaw={base0['yaw_err']:.1f}d br={base0['bridge']} "
        f"| s1: {base1['passed']}/6 qv={base1['qv_med']:.2f} vz={base1['vz95']:.2f} qa={base1['qa_med']:.1f} t={base1['t_stand']:.2f}s | side=({bs_m:+.2f},{bs_p:+.2f}) ===",
        flush=True,
    )

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)
    critic_warmup = 20 if not args.smoke else 1
    N, T = args.num_envs, args.rollout_steps
    batch_size = N * T
    n_iters = 3 if args.smoke else max(1, (args.timesteps + batch_size - 1) // batch_size)
    eval_every = 2 if args.smoke else args.eval_every

    raw_obs_b  = torch.empty((T, N, OBS_DIM_GOAL), dtype=torch.float32, device=device)
    norm_obs_b = torch.empty((T, N, OBS_DIM_GOAL), dtype=torch.float32, device=device)
    act_b      = torch.empty((T, N, ACT_DIM), dtype=torch.float32, device=device)
    logp_b     = torch.empty((T, N), dtype=torch.float32, device=device)
    rew_b      = torch.empty((T, N), dtype=torch.float32, device=device)
    done_b     = torch.empty((T, N), dtype=torch.uint8, device=device)
    amp_s_b    = torch.empty((T, N, GETUP_AMP_DIM), dtype=torch.float32, device=device)
    amp_sn_b   = torch.empty((T, N, GETUP_AMP_DIM), dtype=torch.float32, device=device)
    gate_b     = torch.empty((T, N), dtype=torch.float32, device=device)
    sc_b       = torch.empty((T, N), dtype=torch.float32, device=device)
    amp_s_cur  = extract_gpu_amp_feat(env)

    obs = env.get_obs()
    t0 = time.perf_counter()
    deadline = t0 + args.max_minutes * 60.0
    steps_done = 0
    tmp_bin = args.out_dir / "_probe_style.bin"
    rew_hist, ok_hist, qar_hist = [], [], []
    evals_since_best = 0

    for it in range(1, n_iters + 1):
        if time.perf_counter() >= deadline:
            print(f"  [TIME-CAP] Reached {args.max_minutes:.1f} min at it={it}/{n_iters}", flush=True)
            break
        frac = (it - 1) / max(n_iters - 1, 1)
        lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        std_now = args.std_end + 0.5 * (args.std_start - args.std_end) * (1.0 + np.cos(np.pi * frac))
        env.rsi_frac = float(args.rsi_start + (args.rsi_end - args.rsi_start) * frac)

        with torch.no_grad():
            ac.log_std.fill_(float(np.log(max(std_now, 0.04))))
            std_vec = torch.exp(torch.clamp(ac.log_std, -3.2, 0.3))
            logp_const = -ACT_DIM * 0.9189385332 - float(torch.clamp(ac.log_std, -3.2, 0.3).sum().item())
            for t in range(T):
                raw_obs_b[t].copy_(obs)
                nobs = obs_norm.normalize(obs)
                norm_obs_b[t].copy_(nobs)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    mu = ac.actor_mean(nobs).float()
                z = torch.randn_like(mu)
                act = mu + std_vec * z
                act_b[t].copy_(act)
                logp_b[t].copy_(logp_const - 0.5 * (z * z).sum(dim=-1))
                amp_s_b[t].copy_(amp_s_cur)
                sc_b[t].copy_(env.style_caution)
                obs, rew, done_c, info = env.step(act)
                amp_sn = extract_gpu_amp_feat(env)
                amp_sn_b[t].copy_(amp_sn)
                amp_s_cur = amp_sn
                gate_b[t].copy_(torch.clamp((env.qpos[:, 2] - 0.16) / 0.65, 0.10, 1.0) * env.last_tempo)
                rew_b[t].copy_(rew)
                done_b[t].copy_(done_c)
                if info:
                    rew_hist.append(info["rew"]); ok_hist.append(info["ok"]); qar_hist.append(info["qa_rise"])
                    rew_hist, ok_hist, qar_hist = rew_hist[-80:], ok_hist[-80:], qar_hist[-80:]

            steps_done += batch_size
            fake_all = torch.cat([amp_s_b.reshape(batch_size, GETUP_AMP_DIM), amp_sn_b.reshape(batch_size, GETUP_AMP_DIM)], dim=-1)
            fake_n = amp_norm.normalize(fake_all)
            d_all_f = disc_all(fake_n)
            d_calm_f = disc_calm(fake_n)
            r_all = torch.exp(-0.45 * torch.clamp(1.0 - d_all_f, min=0.0) ** 2).reshape(T, N)
            r_calm = torch.exp(-0.45 * torch.clamp(1.0 - d_calm_f, min=0.0) ** 2).reshape(T, N)
            # Blend calm CMU style discriminator smoothly with style_caution!
            r_amp = (1.0 - sc_b) * (args.amp_weight * r_all) + sc_b * (args.calm_amp_weight * r_calm)
            rew_b.add_(gate_b * r_amp)

            vals = ac.critic(norm_obs_b.reshape(-1, OBS_DIM_GOAL)).reshape(T, N)
            nxt_v = ac.critic(obs_norm.normalize(obs)).squeeze(-1)
            adv = torch.zeros_like(rew_b)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nv = nxt_v if t == T - 1 else vals[t + 1]
                not_crash = (done_b[t] != 1).float()
                not_done = (done_b[t] == 0).float()
                delta = rew_b[t] + 0.99 * nv * not_crash - vals[t]
                last_gae = delta + 0.99 * 0.95 * not_done * last_gae
                adv[t] = last_gae
            ret = adv + vals

        # Update dual AMP discriminators
        def update_disc(disc, opt_d, real_pool, fake_pool):
            if fake_pool.shape[0] < 64:
                return
            bs_d = min(1024, fake_pool.shape[0])
            ri = torch.randint(0, real_pool.shape[0], (bs_d,), device=device)
            fi = torch.randint(0, fake_pool.shape[0], (bs_d,), device=device)
            with torch.no_grad():
                gap = float(disc(amp_norm.normalize(real_pool[ri])).mean() - disc(fake_pool[fi]).mean())
            if gap < 0.85:
                xr = (amp_norm.normalize(real_pool[ri]) + 0.10 * torch.randn((bs_d, GETUP_AMP_DIM * 2), device=device)).requires_grad_(True)
                xf = fake_pool[fi] + 0.10 * torch.randn((bs_d, GETUP_AMP_DIM * 2), device=device)
                dr, df = disc(xr), disc(xf)
                gp = torch.autograd.grad(dr.sum(), xr, create_graph=True)[0].pow(2).sum(dim=-1).mean()
                dl = 0.5 * ((dr - 1.0) ** 2).mean() + 0.5 * ((df + 1.0) ** 2).mean() + 10.0 * gp + 0.10 * (dr.pow(2).mean() + df.pow(2).mean())
                opt_d.zero_grad(set_to_none=True); dl.backward(); opt_d.step()

        sc_flat = sc_b.reshape(batch_size)
        update_disc(disc_all, opt_da, real_all, fake_n)
        calm_mask = sc_flat >= 0.45
        if calm_mask.any():
            update_disc(disc_calm, opt_dc, real_calm, fake_n[calm_mask])

        b_obs = norm_obs_b.reshape(batch_size, OBS_DIM_GOAL)
        b_act = act_b.reshape(batch_size, ACT_DIM)
        b_olp = logp_b.reshape(batch_size)
        b_adv = (adv.reshape(batch_size) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(batch_size)

        mb = min(4096, batch_size)
        for _ in range(4):
            idx = torch.randperm(batch_size, device=device)
            for s0 in range(0, batch_size, mb):
                sl = idx[s0 : s0 + mb]
                ob_sl = b_obs[sl]
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    mu_bf = ac.actor_mean(ob_sl)
                    mu_pert_bf = ac.actor_mean(ob_sl + 0.03 * torch.randn_like(ob_sl)) if args.l2c2_weight > 0.0 else None
                    v_pred = ac.critic(ob_sl).squeeze(-1).float()
                mu = mu_bf.float()
                l2c2 = ((mu_pert_bf.float() - mu) ** 2).mean() if args.l2c2_weight > 0.0 else 0.0
                std = torch.exp(torch.clamp(ac.log_std, -3.2, 0.3))
                lp = -0.5 * (((b_act[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                ratio = torch.exp(torch.clamp(lp - b_olp[sl], -10.0, 10.0))
                p_loss = torch.max(-b_adv[sl] * ratio, -b_adv[sl] * torch.clamp(ratio, 0.8, 1.2)).mean()
                v_loss = 0.5 * ((v_pred - b_ret[sl]) ** 2).mean()
                loss = v_loss if it <= critic_warmup else (p_loss + 0.5 * v_loss + args.l2c2_weight * l2c2)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()

        # Keep obs_norm[155:157] pinned at (0.0, 1.0) so style inputs never drift!
        if it > critic_warmup:
            obs_norm.update(raw_obs_b)
            with torch.no_grad():
                obs_norm.mean[155:157] = 0.0
                obs_norm.var[155:157] = 1.0

        if it % 40 == 0 or it == n_iters:
            fps = steps_done / max(time.perf_counter() - t0, 1e-3)
            print(
                f"  [STYLE] it={it:4d}/{n_iters} ({steps_done/1e6:5.1f}M) fps={fps:,.0f} "
                f"rew={np.mean(rew_hist) if rew_hist else 0:.1f} ok={100*(np.mean(ok_hist) if ok_hist else 0):.1f}% "
                f"qa_r={np.mean(qar_hist) if qar_hist else 0:.1f}",
                flush=True,
            )

        if (args.smoke and it == n_iters) or (it > critic_warmup and (it % eval_every == 0 or it == n_iters)):
            export_style_getw(ac, obs_norm, tmp_bin)
            e0, e1, sm, sp_ = eval_pair(tmp_bin)
            key = style_score(e0, e1, sm, sp_)
            mark = ""
            if key > best_key:
                best_key = key
                evals_since_best = 0
                export_style_getw(ac, obs_norm, args.out_dir / "getup_policy_best.bin")
                best_info = {"e0": {k: v for k, v in e0.items() if k != "rows"}, "e1": {k: v for k, v in e1.items() if k != "rows"}, "side_m1": sm, "side_p1": sp_, "key": list(key), "step": steps_done}
                (args.out_dir / "best_metrics.json").write_text(json.dumps(best_info, indent=2), encoding="utf-8")
                mark = "  <-- NEW BEST!!"
            else:
                evals_since_best += 1
            print(
                f"  >> EVAL it={it:4d} | s0:{e0['passed']}/6(L={e0['left_side_ok']}) qv={e0['qv_med']:.2f} vz={e0['vz95']:.2f} qa={e0['qa_rise']:.1f} sp={e0['split_max']:.1f}d lfz={e0['low_fz_max']:.2f}m yaw={e0['yaw_err']:.1f}d bl={e0['both_load']}/6 br={e0['bridge']} "
                f"| s1:{e1['passed']}/6 qv={e1['qv_med']:.2f} vz={e1['vz95']:.2f} qa={e1['qa_med']:.1f} t={e1['t_stand']:.2f}s bl={e1['both_load']}/6 br={e1['bridge']} "
                f"| side=({sm:+.2f},{sp_:+.2f}){mark}",
                flush=True,
            )
            if not args.smoke and evals_since_best >= 12:
                print(f"  [EARLY-STOP] No improvement for {evals_since_best} evals.", flush=True)
                break

    if tmp_bin.exists():
        tmp_bin.unlink()
    export_style_getw(ac, obs_norm, args.out_dir / "getup_policy_last.bin")
    print(f"=== DONE | best={best_info} -> {args.out_dir / 'getup_policy_best.bin'} ===", flush=True)


if __name__ == "__main__":
    main()
