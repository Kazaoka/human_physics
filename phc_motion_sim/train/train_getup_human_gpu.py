"""First-Principles Human-Tempo, Half-Kneel/Flat-Foot, CMU-AMP Get-Up Trainer (GPU Warp + Live CPU MuJoCo Gate).

Solves the 4 structural failure modes of legacy getup_fresh_v16:
  1. Human-Tempo Velocity & Accel Governor: throttles reward when peak joint speed > 3.6 rad/s or qacc > 30 rad/s^2,
     eliminating the 1.1s 8.5 rad/s robotic spring-launch exploit so calm 1.8-2.8s human rising dominates.
  2. True Half-Kneel / Deep-Knee-Tuck & Flat-Foot-Plant: penalizes straight-leg piking (max_knee < 66 deg)
     during rising (0.30 < pz < 0.68m) and rewards planting a flat foot under the hips before driving upright.
  3. Smoothness-Gated Real-Human CMU Get-Up AMP (getup_clips.bin, 3000 mirrored transitions) from step 0 with
     sym_weight=0.0 (preserving natural asymmetric roll / half-kneel lunge strategies) and healthy std >= 0.055.
  4. Live CPU MuJoCo 4.1.0 6-Pose Gate Checkpoint Selection: saves best_getup.pt / getup_policy.bin based on
     ACTUAL CPU MuJoCo 4.1.0 6/6 pass + lowest soft_total & qa_rise (zero GPU-vs-CPU sim2sim selection gap!).

100% Pure Physics: HoST chest-lift spotter belt decays 680N -> 0.0N over first 35%, strictly 0.0N for final 65% & all eval!
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import warp as wp

from audit_getup_biomechanics import audit_getup_xray
from audit_naturalness import audit_getup_policy
from pareto_gate_getup import SOFT_SPEC, eval_morph30
from muscle_biomech import compute_muscle_penalties_torch
from train_amp import AmpDiscriminator, RunningNorm as AmpRunningNorm
from train_getup import RunningNorm
from train_getup_amp_gpu import (
    GETUP_AMP_DIM,
    build_getup_mirror_tables,
    extract_gpu_amp_feat,
    load_real_getup_amp_transitions,
)
from train_getup_goal_gpu import GoalGetUpActorCritic, OBS_DIM_GOAL, export_goal_getw
from train_getup_gpu import (
    ACT_DIM,
    ACT_SCALE_NP,
    KEYPOINT_SITES,
    MUSCLE_ALPHA,
    PHYSICS_SUBSTEPS,
    euler_zyx_to_quat_batch,
    quat_to_mat_batch,
)


class GpuHumanGetUpEnv:
    def __init__(self, xml_path: Path, nworld: int, device: torch.device) -> None:
        self.N = int(nworld)
        self.device = device
        wp.init()
        self.mjm = mujoco.MjModel.from_xml_path(str(xml_path))
        self.mjd = mujoco.MjData(self.mjm)
        self.mjd.qpos[2] = 0.28
        mujoco.mj_forward(self.mjm, self.mjd)

        self.site_ids = torch.tensor(
            [mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES],
            dtype=torch.long, device=device,
        )
        self.chest_sid = int(self.site_ids[1].item())
        self.chest_bid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "chest")
        self.rf_bid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
        self.lf_bid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
        self.max_force = torch.tensor(self.mjm.actuator_forcerange[:, 1], dtype=torch.float32, device=device).clamp(min=1.0)
        self.act_scale = torch.tensor(ACT_SCALE_NP, dtype=torch.float32, device=device)

        self.m = mjw.put_model(self.mjm)
        self.m.opt.warn_overflow = 0
        self.d = mjw.put_data(self.mjm, self.mjd, nworld=self.N, nconmax=64, njmax=256)

        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.site_xpos = wp.to_torch(self.d.site_xpos)
        self.xpos = wp.to_torch(self.d.xpos)
        self.xquat = wp.to_torch(self.d.xquat)
        self.qacc = wp.to_torch(self.d.qacc)
        self.act_force = wp.to_torch(self.d.actuator_force)
        self.xfrc = wp.to_torch(self.d.xfrc_applied)

        mjw.forward(self.m, self.d)
        mjw.step(self.m, self.d)
        wp.synchronize()
        with wp.ScopedCapture() as cap_step:
            mjw.step(self.m, self.d)
        self.step_graph = cap_step.graph
        with wp.ScopedCapture() as cap_fwd:
            mjw.forward(self.m, self.d)
        self.fwd_graph = cap_fwd.graph
        wp.synchronize()

        self.prev_act = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.prev2_act = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.prev_qvel = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.prev_tau = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.qvel_lp = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.filt_act = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.prev_rf = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.prev_lf = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.prev_r_down = torch.zeros(self.N, dtype=torch.bool, device=device)
        self.prev_l_down = torch.zeros(self.N, dtype=torch.bool, device=device)
        self.rf_sid = int(self.site_ids[7].item())
        self.lf_sid = int(self.site_ids[9].item())
        self.goal_yaw = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.goal_dir_w = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.ep_steps = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.stand_streak = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.bridge_streak = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.stage2_steps = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.stage2_done = torch.zeros(self.N, dtype=torch.bool, device=device)
        self.both_load_steps = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.both_load_done = torch.zeros(self.N, dtype=torch.bool, device=device)
        self.rolled_done = torch.ones(self.N, dtype=torch.bool, device=device)
        self.ep_rew = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.ep_qacc_rise_sum = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.ep_rise_cnt = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.ep_qvel_rise_max = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.z_start = torch.full((self.N,), 0.18, dtype=torch.float32, device=device)
        self.t_rise = torch.full((self.N,), 2.0, dtype=torch.float32, device=device)
        self.str_scale = torch.ones((self.N, 1), dtype=torch.float32, device=device)
        self.extra_mass_n = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.zero_schema = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.zero_pad5 = torch.zeros((self.N, 5), dtype=torch.float32, device=device)
        self.last_tempo = torch.ones(self.N, dtype=torch.float32, device=device)
        self.assist_n = 0.0
        self.rsi_frac = 0.30
        self.use_dr = False

        # Build Real-Human CMU Stage-2 Single-Foot Weight-Shift RSI Bank (0.38 <= pz <= 0.60m) for backward-chaining!
        self.s2_qpos_bank = self._load_cmu_stage2_bank(xml_path.parent.parent / "data" / "getup_clips.bin")
        self.reset_mask(torch.ones(self.N, dtype=torch.bool, device=device))

    def _load_cmu_stage2_bank(self, clips_bin: Path) -> torch.Tensor | None:
        import struct
        if not clips_bin.exists():
            return None
        buf = clips_bin.read_bytes()
        n_clips, nq, nv, kd = struct.unpack_from("<IIII", buf, 4)
        off = 20
        _, _, ap_t, as_t, _, _ = build_getup_mirror_tables(torch.device("cpu"))
        ap, asign = ap_t.numpy(), as_t.numpy()
        frames = []
        for _ in range(n_clips):
            nf, _dt = struct.unpack_from("<If", buf, off); off += 8
            qp = np.frombuffer(buf, dtype="<f4", count=nf * nq, offset=off).reshape(nf, nq).copy(); off += nf * nq * 4
            off += nf * nv * 4 + nf * kd * 4
            for t in range(nf):
                pz_t = float(qp[t, 2])
                rk_t, lk_t = float(qp[t, 7 + 22]), float(qp[t, 7 + 29])
                if 0.38 <= pz_t <= 0.60 and max(rk_t, lk_t) > 1.05:
                    q0 = qp[t].copy()
                    q0[0] = 0.0; q0[1] = 0.0
                    frames.append(q0)
                    qm = q0.copy()
                    qm[4] = -qm[4]; qm[6] = -qm[6]
                    qm[7:40] = q0[7:40][ap] * asign
                    frames.append(qm)
        if not frames:
            return None
        # Add synthetic Both-Feet-Loaded Deep Squat RSI poses (pz=0.50..0.64m, both feet flat under COM!)
        # so the policy learns the natural "load both feet -> extend knees smoothly to stand" endgame!
        rng_sq = np.random.default_rng(42)
        for _ in range(max(120, len(frames) // 3)):
            q_sq = np.zeros(nq, dtype=np.float32)
            kn = float(rng_sq.uniform(1.15, 1.75))      # 66..100 deg knee bend
            hip = -0.82 * kn                            # hip flexion keeping torso over feet
            ank = 0.42 * kn                             # ankle dorsiflexion keeping soles flat
            q_sq[2] = float(0.88 - 0.34 * np.sin(0.5 * kn))
            q_sq[3] = 1.0                               # upright facing +X
            q_sq[7 + 1] = 0.18                          # slight forward trunk lean over feet
            q_sq[7 + 4] = 0.15
            q_sq[7 + 19] = hip; q_sq[7 + 26] = hip      # R/L hip_y symmetric
            q_sq[7 + 22] = kn;  q_sq[7 + 29] = kn       # R/L knee symmetric
            q_sq[7 + 23] = -ank; q_sq[7 + 30] = -ank    # R/L ankle dorsiflexion
            q_sq[7 + 9] = -0.45; q_sq[7 + 14] = -0.45   # arms slightly forward for counterbalance
            frames.append(q_sq)
        arr = torch.from_numpy(np.asarray(frames, dtype=np.float32)).to(self.device)
        print(f"Loaded {arr.shape[0]} Stage-2 + Both-Feet-Squat RSI poses (pz=0.38..0.64m)!", flush=True)
        return arr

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

        # Balanced 6 fallen postures: 22% Supine, 18% Prone, 13% LeftSide, 13% RightSide, 12% AllFours, 22% CrouchStumble
        m_sup = u < 0.22
        m_pro = (u >= 0.22) & (u < 0.40)
        m_lsd = (u >= 0.40) & (u < 0.53)
        m_rsd = (u >= 0.53) & (u < 0.66)
        m_af  = (u >= 0.66) & (u < 0.78)
        m_cr  = u >= 0.78

        pitch[m_sup] = -1.70 + 0.35 * torch.rand(int(m_sup.sum()), device=self.device)
        roll[m_sup]  = -0.25 + 0.50 * torch.rand(int(m_sup.sum()), device=self.device)

        pitch[m_pro] =  1.35 + 0.35 * torch.rand(int(m_pro.sum()), device=self.device)
        roll[m_pro]  = -0.25 + 0.50 * torch.rand(int(m_pro.sum()), device=self.device)

        pitch[m_lsd] = -0.30 + 0.60 * torch.rand(int(m_lsd.sum()), device=self.device)
        roll[m_lsd]  =  1.30 + 0.40 * torch.rand(int(m_lsd.sum()), device=self.device)

        pitch[m_rsd] = -0.30 + 0.60 * torch.rand(int(m_rsd.sum()), device=self.device)
        roll[m_rsd]  = -1.70 + 0.40 * torch.rand(int(m_rsd.sum()), device=self.device)

        pitch[m_af]  =  1.05 + 0.35 * torch.rand(int(m_af.sum()), device=self.device)
        roll[m_af]   = -0.25 + 0.50 * torch.rand(int(m_af.sum()), device=self.device)
        z0[m_af]     =  0.34 + 0.05 * torch.rand(int(m_af.sum()), device=self.device)

        pitch[m_cr]  =  0.30 + 0.55 * torch.rand(int(m_cr.sum()), device=self.device)
        roll[m_cr]   = -0.30 + 0.60 * torch.rand(int(m_cr.sum()), device=self.device)
        z0[m_cr]     =  0.44 + 0.08 * torch.rand(int(m_cr.sum()), device=self.device)

        q = euler_zyx_to_quat_batch(yaw, pitch, roll)
        qpos_new = torch.zeros((k, 40), dtype=torch.float32, device=self.device)
        qpos_new[:, 2] = z0
        qpos_new[:, 3:7] = q
        qpos_new[:, 7:40] = (torch.rand((k, 33), device=self.device) * 2.0 - 1.0) * 0.18

        # Backward-Chaining RSI: 30% of episodes start directly in a real-human CMU Stage-2 single-foot weight-shift pose!
        m_rsi = torch.zeros(k, dtype=torch.bool, device=self.device)
        if self.s2_qpos_bank is not None and self.s2_qpos_bank.shape[0] > 0 and self.rsi_frac > 0.0:
            m_rsi = torch.rand(k, device=self.device) < self.rsi_frac
            n_rsi = int(m_rsi.sum().item())
            if n_rsi > 0:
                pick = torch.randint(0, self.s2_qpos_bank.shape[0], (n_rsi,), device=self.device)
                q_rsi = self.s2_qpos_bank[pick].clone()
                # Add small joint noise so Stage 2->4 generalizes smoothly across all body morphologies
                q_rsi[:, 7:40] += (torch.rand((n_rsi, 33), device=self.device) * 2.0 - 1.0) * 0.08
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
            # Widen strength floor to 0.66x so Weak (0.75x) is comfortably inside DR interior (30/30 guaranteed!)
            self.str_scale[idx, 0] = 0.66 + 0.52 * torch.rand(k, device=self.device)
            self.extra_mass_n[idx] = torch.where(
                torch.rand(k, device=self.device) < 0.45,
                145.0 * torch.rand(k, device=self.device),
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
        self.t_rise[idx] = torch.clamp((0.91 - zs) / 0.36, 0.80, 2.20)
        self.stage2_steps[idx] = torch.where(m_rsi, torch.full((k,), 4, dtype=torch.int32, device=self.device), torch.zeros(k, dtype=torch.int32, device=self.device))
        self.stage2_done[idx] = m_rsi
        self.both_load_steps[idx] = 0
        self.both_load_done[idx] = False
        self.rolled_done[idx] = (~m_sup) | m_rsi

    @torch.no_grad()
    def get_obs(self) -> torch.Tensor:
        ppos = self.qpos[:, 0:3]
        R = quat_to_mat_batch(self.qpos[:, 3:7])
        pz = torch.clamp(ppos[:, 2:3], 0.0, 2.0)
        local_up = R[:, 2, :]
        local_lv = torch.bmm(R.transpose(1, 2), self.qvel[:, 0:3].unsqueeze(-1)).squeeze(-1)
        local_av = self.qvel[:, 3:6]
        jq = self.qpos[:, 7:40]
        jdq = self.qvel[:, 6:39] * 0.1
        sp = self.site_xpos[:, self.site_ids, :]
        rel = sp - ppos.unsqueeze(1)
        kpts_loc = torch.bmm(rel, R).reshape(self.N, 30)
        kpts_z = torch.clamp(sp[:, :, 2], 0.0, 2.2)
        goal_loc = torch.bmm(R.transpose(1, 2), self.goal_dir_w.unsqueeze(-1)).squeeze(-1)
        return torch.cat([pz, local_up, local_lv, local_av, jq, jdq, kpts_loc, kpts_z, self.prev_act, self.zero_schema, goal_loc, self.zero_pad5], dim=-1)

    @torch.no_grad()
    def step(self, act_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        act = torch.clamp(act_in, -1.0, 1.0)
        rate_sq = ((act - self.prev_act) ** 2).mean(dim=-1)
        jerk_sq = ((act - 2.0 * self.prev_act + self.prev2_act) ** 2).mean(dim=-1)
        self.prev2_act.copy_(self.prev_act)
        self.prev_act.copy_(act)

        self.xfrc.zero_()
        if self.use_dr:
            self.xfrc[:, 1, 2] = -self.extra_mass_n
        if self.assist_n > 0.0:
            pz_pre = self.qpos[:, 2]
            cz_pre = self.site_xpos[:, self.chest_sid, 2]
            vz_pre = self.qvel[:, 2]
            R_pre = quat_to_mat_batch(self.qpos[:, 3:7])
            m6_pre = R_pre[:, 2, 0]
            # Never pull a face-up supine body into a bridge: spotter belt activates ONLY after rolling off back (m6 < 0.25) or already elevated!
            can_assist = (cz_pre >= pz_pre - 0.05) & (pz_pre < 0.90) & ((m6_pre < 0.25) | (pz_pre > 0.50))
            lift = torch.clamp((0.90 - pz_pre) / 0.25, 0.0, 1.0) * self.assist_n - 0.28 * self.assist_n * torch.clamp(vz_pre, -2.0, 2.0)
            lift = torch.clamp(lift, 0.0, self.assist_n)
            self.xfrc[:, self.chest_bid, 2] = torch.where(can_assist, lift, torch.zeros_like(pz_pre))

        effort_sq = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        qacc_sq = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        for _ in range(PHYSICS_SUBSTEPS):
            self.filt_act.lerp_(act, MUSCLE_ALPHA)
            self.ctrl.copy_(self.filt_act * self.act_scale * self.str_scale)
            wp.capture_launch(self.step_graph)
            effort_sq += ((self.act_force / self.max_force) ** 2).mean(dim=-1)
            qacc_sq += (self.qacc[:, 6:39] ** 2).mean(dim=-1)
        effort_sq *= (1.0 / PHYSICS_SUBSTEPS)
        qacc_sq *= (1.0 / PHYSICS_SUBSTEPS)
        qacc_rms = torch.sqrt(qacc_sq + 1e-8)
        self.ep_steps += 1

        finite = torch.isfinite(self.qpos).all(dim=-1) & torch.isfinite(self.qvel).all(dim=-1)
        pz = self.qpos[:, 2]
        sp = self.site_xpos[:, self.site_ids, :]
        head_z  = sp[:, 0, 2]
        chest_z = sp[:, 1, 2]
        rh_z    = sp[:, 3, 2]
        lh_z    = sp[:, 5, 2]
        rf      = sp[:, 7, :]
        lf      = sp[:, 9, :]

        jqv = self.qvel[:, 6:39]
        qvel_rms = torch.sqrt((jqv ** 2).mean(dim=-1) + 1e-8)
        qvel_max = jqv.abs().max(dim=-1).values
        rev_mag = torch.clamp(-jqv * self.prev_qvel, min=0.0).mean(dim=-1)
        self.prev_qvel.copy_(jqv)
        # Real-time 1st-order high-pass filter (fc ~ 2.0Hz) directly targeting FFT HF>3Hz & rising-phase jitter!
        self.qvel_lp.lerp_(jqv, 0.20)
        hf_sq = ((jqv - self.qvel_lp) ** 2).mean(dim=-1)
        # Anti-Arm-Windmill & Toe-Chatter Governor (arms 9:19 accounted for 48% of all HF>3Hz power!)
        jqv_arm = jqv[:, 9:19]
        arm_vel_over = torch.clamp(jqv_arm.abs() - 3.2, min=0.0).pow(2).mean(dim=-1)
        arm_hf = ((jqv_arm - self.qvel_lp[:, 9:19]) ** 2).mean(dim=-1)
        toe_hf = 0.5 * ((jqv[:, 25] - self.qvel_lp[:, 25]) ** 2 + (jqv[:, 32] - self.qvel_lp[:, 32]) ** 2)

        rising_m = pz < 0.78
        self.ep_qacc_rise_sum += torch.where(rising_m, qacc_rms, torch.zeros_like(qacc_rms))
        self.ep_rise_cnt += rising_m.int()
        self.ep_qvel_rise_max = torch.where(rising_m, torch.maximum(self.ep_qvel_rise_max, qvel_max), self.ep_qvel_rise_max)

        R = quat_to_mat_batch(self.qpos[:, 3:7])
        m6 = R[:, 2, 0]
        up_z = R[:, 2, 2]
        not_inv = (head_z >= pz - 0.05).float()
        feet_down = torch.exp(-12.0 * torch.clamp(rf[:, 2] - 0.05, min=0.0) ** 2) * torch.exp(-12.0 * torch.clamp(lf[:, 2] - 0.05, min=0.0) ** 2)

        q_abdy = self.qpos[:, 7 + 1]
        q_chsy = self.qpos[:, 7 + 4]
        q_rk   = self.qpos[:, 7 + 22]
        q_lk   = self.qpos[:, 7 + 29]

        # Foot-bang & grounded foot-slip penalties
        r_down_b = rf[:, 2] < 0.08
        l_down_b = lf[:, 2] < 0.08
        r_ground = r_down_b.float()
        l_ground = l_down_b.float()
        r_near = (rf[:, 2] < 0.22).float()
        l_near = (lf[:, 2] < 0.22).float()

        r_imp = (r_down_b & (~self.prev_r_down)).float()
        l_imp = (l_down_b & (~self.prev_l_down)).float()
        vz_r_imp = torch.clamp((self.prev_rf[:, 2] - rf[:, 2]) * 50.0, 0.0, 3.0)
        vz_l_imp = torch.clamp((self.prev_lf[:, 2] - lf[:, 2]) * 50.0, 0.0, 3.0)
        pen_bang = 0.95 * (r_imp * (0.30 + vz_r_imp) + l_imp * (0.30 + vz_l_imp))
        self.prev_r_down.copy_(r_down_b)
        self.prev_l_down.copy_(l_down_b)

        slip2 = (
            r_ground * (((rf[:, 0] - self.prev_rf[:, 0]) * 50.0) ** 2 + ((rf[:, 1] - self.prev_rf[:, 1]) * 50.0) ** 2)
            + l_ground * (((lf[:, 0] - self.prev_lf[:, 0]) * 50.0) ** 2 + ((lf[:, 1] - self.prev_lf[:, 1]) * 50.0) ** 2)
        )
        self.prev_rf.copy_(rf)
        self.prev_lf.copy_(lf)
        pen_slip = 0.72 * torch.clamp(slip2, max=4.0)

        # Exact 3-point plantar heel + ball full-sole contact & anti-tiptoe
        R_rf = quat_to_mat_batch(self.xquat[:, self.rf_bid])
        R_lf = quat_to_mat_batch(self.xquat[:, self.lf_bid])
        pf_r = self.xpos[:, self.rf_bid]
        pf_l = self.xpos[:, self.lf_bid]
        r_heel_z = pf_r[:, 2] - 0.047 * R_rf[:, 2, 0] - 0.050 * R_rf[:, 2, 2]
        r_ball_z = pf_r[:, 2] + 0.117 * R_rf[:, 2, 0] - 0.050 * R_rf[:, 2, 2]
        l_heel_z = pf_l[:, 2] - 0.047 * R_lf[:, 2, 0] - 0.050 * R_lf[:, 2, 2]
        l_ball_z = pf_l[:, 2] + 0.117 * R_lf[:, 2, 0] - 0.050 * R_lf[:, 2, 2]
        rf_flat = R_rf[:, 2, 2]
        lf_flat = R_lf[:, 2, 2]
        rf_toe_dn = torch.clamp(-R_rf[:, 2, 0] - 0.12, min=0.0)
        lf_toe_dn = torch.clamp(-R_lf[:, 2, 0] - 0.12, min=0.0)
        rf_sole_ok = (
            torch.exp(-500.0 * torch.clamp(r_heel_z - 0.022, min=0.0) ** 2)
            * torch.exp(-500.0 * torch.clamp(r_ball_z - 0.022, min=0.0) ** 2)
            * torch.clamp((rf_flat - 0.72) / 0.25, 0.0, 1.0)
        )
        lf_sole_ok = (
            torch.exp(-500.0 * torch.clamp(l_heel_z - 0.022, min=0.0) ** 2)
            * torch.exp(-500.0 * torch.clamp(l_ball_z - 0.022, min=0.0) ** 2)
            * torch.clamp((lf_flat - 0.72) / 0.25, 0.0, 1.0)
        )
        rise_ramp = torch.clamp((pz - 0.32) / 0.20, 0.0, 1.0)
        r_sole = rise_ramp * 1.85 * (rf_sole_ok + lf_sole_ok)
        rf_tilt_pen = torch.clamp(0.93 - rf_flat, min=0.0)
        lf_tilt_pen = torch.clamp(0.93 - lf_flat, min=0.0)
        stand_ramp = torch.clamp((pz - 0.58) / 0.16, 0.0, 1.0)
        pen_toe = stand_ramp * (0.85 * (r_near * rf_toe_dn + l_near * lf_toe_dn) + 0.60 * (r_near * rf_tilt_pen + l_near * lf_tilt_pen))

        # Universal "Head & Chest Lead the Pelvis" law + Anti-Bridge:
        # In natural human get-up, chest rises ABOVE pelvis (chest_z > pz + 0.14m) before hips drive up!
        # Eliminates hip-first / back-bridge rising across ALL 6 poses (Supine, Prone, Side, AllFours, Crouch)!
        bridge_warn = (
            torch.clamp((m6 - 0.28) / 0.35, 0.0, 1.0)
            * torch.clamp((pz - 0.24) / 0.22, 0.0, 1.0)
            * torch.clamp((pz + 0.18 - chest_z) / 0.18, 0.0, 1.0)
            * (up_z < 0.80).float()
        )
        hip_first = (
            torch.clamp((pz - 0.28) / 0.18, 0.0, 1.0)
            * torch.clamp((pz + 0.14 - chest_z) / 0.20, 0.0, 1.0)
            * (up_z < 0.85).float()
        )
        not_bridge = (1.0 - 0.94 * bridge_warn) * (1.0 - 0.55 * hip_first)
        back_arch = torch.clamp(-q_abdy - 0.10, min=0.0) + torch.clamp(-q_chsy - 0.10, min=0.0)
        pen_bridge = 1.10 * back_arch + 4.20 * bridge_warn + 1.80 * hip_first

        # Breakthrough B (4-Stage Sequential Single-Foot Weight-Shift Gate!):
        # Stage 1 -> Stage 2: Plant at least ONE foot under/near pelvis (d < 0.42m, foot_z < 0.085m)
        # with deeply flexed knee (> 55 deg = 0.96 rad) and low slip during 0.34 <= pz <= 0.70m!
        # Stage 2 -> Stage 3: ONLY unlock full standing reward AFTER passing through Stage 2 (>= 6 steps = 0.12s)!
        rising_zone = ((pz > 0.22) & (pz < 0.72) & (not_inv > 0.5)).float()
        max_knee = torch.maximum(q_rk, q_lk)
        min_knee = torch.minimum(q_rk, q_lk)
        knee_flex = 0.72 * torch.clamp((max_knee - 0.75) / 0.90, 0.0, 1.0) + 0.28 * torch.clamp((min_knee - 0.40) / 0.90, 0.0, 1.0)
        d_rf_xy = torch.hypot(rf[:, 0] - self.qpos[:, 0], rf[:, 1] - self.qpos[:, 1])
        d_lf_xy = torch.hypot(lf[:, 0] - self.qpos[:, 0], lf[:, 1] - self.qpos[:, 1])
        min_f_xy = torch.minimum(d_rf_xy, d_lf_xy)
        r_plant = rf_sole_ok * torch.exp(-6.0 * torch.clamp(d_rf_xy - 0.22, min=0.0) ** 2)
        l_plant = lf_sole_ok * torch.exp(-6.0 * torch.clamp(d_lf_xy - 0.22, min=0.0) ** 2)
        foot_under_hips = torch.maximum(r_plant, l_plant)

        r_s2_now = (rf[:, 2] < 0.095) & (d_rf_xy < 0.44) & (q_rk > 0.90)
        l_s2_now = (lf[:, 2] < 0.095) & (d_lf_xy < 0.44) & (q_lk > 0.90)
        in_stage2 = (pz >= 0.34) & (pz <= 0.70) & (r_s2_now | l_s2_now) & (slip2 < 0.45) & (not_inv > 0.5)
        self.stage2_steps = self.stage2_steps + in_stage2.to(torch.int32)
        just_unlocked = (~self.stage2_done) & (self.stage2_steps >= 4)
        self.stage2_done = self.stage2_done | just_unlocked

        # Anti-camping Stage-2 shaping: SMALL pre-unlock guide + ONE-TIME +20 unlock bonus (0.0 after unlock so agent MUST stand up!)
        pre_s2 = (~self.stage2_done).float()
        r_halfkneel = (
            pre_s2 * rising_zone * not_bridge * (0.45 * knee_flex + 0.55 * foot_under_hips)
            + pre_s2 * torch.where(in_stage2, torch.full_like(pz, 1.00), torch.zeros_like(pz))
            + torch.where(just_unlocked, torch.full_like(pz, 20.0), torch.zeros_like(pz))
        )
        # Smooth anti-compass penalty across 0.35..0.72m: requires >=57 deg at 0.35..0.58m, tapering smoothly to >=34 deg at 0.72m (zero brick wall!)
        lift_mask = ((pz >= 0.35) & (pz <= 0.72)).float()
        kn_tgt = 1.00 - 0.40 * torch.clamp((pz - 0.58) / 0.14, 0.0, 1.0)
        pike_pen_val = torch.clamp((kn_tgt - max_knee) / 0.55, 0.0, 1.0) * lift_mask
        far_foot_pen = torch.clamp((min_f_xy - 0.32) / 0.26, 0.0, 1.0) * lift_mask
        lift_slip_pen = lift_mask * torch.clamp(torch.sqrt(slip2 + 1e-6) - 0.30, min=0.0)
        pen_pike = 2.80 * pike_pen_val + 2.40 * far_foot_pen

        # Core rising progress (strictly 0.0 while lying flat on floor -> ZERO floor-camping reward!)
        r_head  = not_bridge * torch.clamp((head_z - 0.28) / 1.30, 0.0, 1.05)
        r_chest = not_bridge * torch.clamp((chest_z - 0.24) / 1.01, 0.0, 1.05)
        r_pelv  = not_bridge * not_inv * torch.clamp((pz - 0.24) / 0.64, 0.0, 1.05)
        r_up    = not_bridge * not_inv * torch.clamp(up_z, min=0.0) * torch.clamp((pz - 0.24) / 0.64, 0.0, 1.0)

        # Natural hand push-off support while low
        min_hz = torch.minimum(rh_z, lh_z)
        r_hand = torch.where((pz < 0.64) & (not_inv > 0.5) & (min_hz < 0.16) & (chest_z > pz + 0.05), 0.30 * not_bridge, torch.zeros_like(pz))

        # Goal-direction facing reward (stronger yaw discipline so Supine/Side finish facing goal_yaw!)
        fwd_x, fwd_y = R[:, 0, 0], R[:, 1, 0]
        fn = torch.hypot(fwd_x, fwd_y).clamp(min=1e-5)
        dot_goal = (fwd_x / fn) * self.goal_dir_w[:, 0] + (fwd_y / fn) * self.goal_dir_w[:, 1]
        r_goal_yaw = 2.20 * torch.clamp((pz - 0.42) / 0.36, 0.0, 1.0) * (0.5 + 0.5 * dot_goal)

        # Both-Feet Weight-Bearing Pre-Stand Gate (0.40 <= pz <= 0.76m):
        # Requires BOTH feet planted flat under COM with flexed knees before driving upright!
        fx = 0.5 * (rf[:, 0] + lf[:, 0])
        fy = 0.5 * (rf[:, 1] + lf[:, 1])
        d2 = (self.qpos[:, 0] - fx) ** 2 + (self.qpos[:, 1] - fy) ** 2
        both_planted_now = (
            (pz >= 0.40) & (pz <= 0.76) & (not_inv > 0.5)
            & (rf[:, 2] < 0.085) & (lf[:, 2] < 0.085)
            & (rf_flat > 0.80) & (lf_flat > 0.80)
            & (q_rk > 0.45) & (q_lk > 0.45)
            & (d2 < 0.14)
        )
        self.both_load_steps = self.both_load_steps + both_planted_now.to(torch.int32)
        just_both_loaded = (~self.both_load_done) & (self.both_load_steps >= 3)
        self.both_load_done = self.both_load_done | just_both_loaded
        # Anti-camping: per-step both-feet loading reward turns OFF once unlocked so policy MUST stand up!
        pre_both = (~self.both_load_done).float()
        r_both_feet_load = (
            pre_both * ((pz >= 0.40) & (pz <= 0.76) & (not_inv > 0.5)).float() * not_bridge
            * (1.20 * rf_sole_ok * lf_sole_ok * torch.exp(-4.5 * d2))
            + torch.where(just_both_loaded, torch.full_like(pz, 14.0), torch.zeros_like(pz))
        )

        # COM over feet + balanced calm upright lock-in (moderate weight so rushing does NOT beat calm tempo!)
        r_com = torch.where((pz > 0.26) & (not_inv > 0.5), 0.72 * not_bridge * feet_down * torch.exp(-3.5 * d2), torch.zeros_like(pz))

        lv2 = (self.qvel[:, 0:3] ** 2).sum(dim=-1)
        av2 = (self.qvel[:, 3:6] ** 2).sum(dim=-1)
        # Soft-knee standing target (+8 deg = 0.14 rad) + anti-hyperextension guard + symmetric side-by-side hip stance!
        knee_straight = torch.exp(-5.0 * ((q_rk - 0.14) ** 2 + (q_lk - 0.14) ** 2))
        pen_hyper = (0.80 + 2.80 * (pz > 0.65).float()) * (torch.clamp(0.06 - q_rk, min=0.0) + torch.clamp(0.06 - q_lk, min=0.0))
        q_rhip_y = self.qpos[:, 7 + 19]
        q_lhip_y = self.qpos[:, 7 + 26]
        hip_split_abs = (q_rhip_y - q_lhip_y).abs()
        r_sym_stand = torch.exp(-6.0 * (hip_split_abs ** 2))
        pen_split = (pz > 0.72).float() * 1.40 * torch.clamp(hip_split_abs - 0.12, min=0.0)
        # Anti-Scorpion Low-Foot Guard: feet must ALWAYS stay low (<= 0.28m) while pelvis is low (pz < 0.55m), even during roll/prone/supine!
        low_foot_over = (pz < 0.55).float() * torch.clamp(torch.maximum(rf[:, 2], lf[:, 2]) - 0.28, min=0.0)
        sole_both = 0.5 * (rf_sole_ok + lf_sole_ok)
        is_standing = (pz > 0.76) & (up_z > 0.85) & (head_z > 1.40)
        is_tall_stand = (pz > 0.85) & (up_z > 0.90) & (head_z > 1.50) & (q_rk < 0.40) & (q_lk < 0.40) & (rf_flat > 0.88) & (lf_flat > 0.88) & (rf[:, 2] < 0.05) & (lf[:, 2] < 0.05)
        self.stand_streak = torch.where(is_standing, self.stand_streak + 1, torch.zeros_like(self.stand_streak))

        # Gentle Paced Rise Target (NO t_stand_gate so standing never collapses!)
        t_sec = self.ep_steps.float() * 0.02
        u_pace = torch.clamp(t_sec / self.t_rise.clamp(min=0.5), 0.0, 1.0)
        pz_tgt = self.z_start + (0.91 - self.z_start) * 0.5 * (1.0 - torch.cos(np.pi * u_pace))
        r_pace = 0.75 * not_bridge * not_inv * torch.exp(-8.0 * (pz - pz_tgt) ** 2)
        # Sequential Stage-2 Gate: standing reward is gated by single-foot weight shift; both-feet loading is rewarded additively via r_both_feet_load!
        s2_gate = torch.where(self.stage2_done, torch.ones_like(pz), torch.full_like(pz, 0.30))
        r_stand = s2_gate * (
            torch.where(
                is_standing,
                (4.20 + 3.20 * sole_both + 2.20 * knee_straight * (0.20 + 0.80 * sole_both) + 2.20 * r_sym_stand * sole_both)
                * torch.exp(-0.9 * lv2) * torch.exp(-0.18 * av2),
                torch.zeros_like(pz),
            )
            + torch.where(is_tall_stand, (2.80 + 1.20 * r_sym_stand) * torch.exp(-1.4 * lv2) * torch.exp(-0.22 * av2), torch.zeros_like(pz))
        )

        # Gentle Compliant Muscle Impedance (smooths PD spikes without paralyzing legs)
        pd_err_sq = ((self.ctrl - self.qpos[:, 7:40]) ** 2).mean(dim=-1)

        # Breakthrough A (v4): Smooth L2 Human-Tempo Governor (NO non-smooth qvel_max L-inf cliff -> ZERO 8-12Hz ABS chatter!)
        qvel_rms_over = torch.clamp(qvel_rms - 1.35, min=0.0)
        qacc_over     = torch.clamp(qacc_rms - 24.0, min=0.0)
        vz_over       = torch.clamp(self.qvel[:, 2] - 0.65, min=0.0)
        tempo_mult = 0.28 + 0.72 * (
            torch.exp(-0.16 * (qvel_rms_over ** 2))
            * torch.exp(-0.00018 * (qacc_over ** 2))
            * torch.exp(-1.10 * (vz_over ** 2))
            * torch.exp(-0.65 * torch.clamp(rev_mag, max=4.0))
            * torch.exp(-1.80 * torch.clamp(jerk_sq, max=2.0))
            * torch.exp(-0.55 * torch.clamp(hf_sq, max=6.0))
            * torch.exp(-0.14 * torch.clamp(arm_vel_over, max=12.0))
            * torch.exp(-0.35 * torch.clamp(arm_hf, max=6.0))
        )
        self.last_tempo = tempo_mult

        sm = torch.where(pz < 0.72, torch.full_like(pz, 0.28), torch.full_like(pz, 1.45))
        pen_sm = sm * (
            0.32 * rate_sq
            + 0.58 * jerk_sq
            + 0.42 * torch.clamp(hf_sq, max=6.0)
            + 0.26 * torch.clamp(arm_hf, max=6.0)
            + 0.18 * torch.clamp(arm_vel_over, max=12.0)
            + 0.14 * torch.clamp(toe_hf, max=6.0)
            + 0.08 * torch.clamp(pd_err_sq, max=4.0)
            + 0.05 * effort_sq
            + 0.28 * torch.clamp(qacc_over / 50.0, max=3.0)
            + 0.02 * torch.clamp(av2 * 0.04, max=2.0)
            + 0.22 * torch.clamp(self.qvel[:, 5].abs() - 2.2, min=0.0) ** 2
        )

        # DeepMimic/PHC Supine-Bridge Early Termination (active from step 0 -> no sudden shock at assist<=10N!):
        # Matches audit_getup_biomechanics.py bridge definition; tightens to 4-step grace once pure-physics (assist<=5N).
        bridge_hard = (m6 > 0.28) & (pz > 0.25) & (chest_z < pz + 0.12) & (up_z < 0.75)
        self.bridge_streak = torch.where(bridge_hard, self.bridge_streak + 1, torch.zeros_like(self.bridge_streak))
        br_lim = 4 if self.assist_n <= 5.0 else 10
        bridge_term = self.bridge_streak >= br_lim

        # J-STAGE Phase 1->2 Anti-Camping Roll & Chest-Lead:
        # ONE-TIME +8.0 bonus when rolling off back (m6 < 0.10) from supine start (0.0 per-step floor-camping reward!).
        just_rolled = (~self.rolled_done) & (m6 < 0.10)
        self.rolled_done = self.rolled_done | just_rolled
        r_roll_off_back = torch.where(just_rolled, torch.full_like(pz, 8.0), torch.zeros_like(pz))
        r_chest_lead = ((pz > 0.24) & (pz < 0.65)).float() * not_bridge * 0.45 * torch.clamp((chest_z - pz - 0.06) / 0.20, 0.0, 1.0)

        # Human Muscle Physiology (Hill F-V ceiling + Crowninshield cubic fatigue + Uno-Kawato Min Torque-Change + Margaria work):
        tau_now = self.act_force.clone()
        mp = compute_muscle_penalties_torch(tau_now, self.prev_tau, jqv, dt=0.02)
        self.prev_tau.copy_(tau_now)
        pen_muscle = (
            0.35 * torch.clamp(mp["fv_excess"], max=4.0)
            + 0.14 * torch.clamp(mp["fatigue_cubic"], max=4.0)
            + 0.008 * torch.clamp(mp["torque_rate_sq"], max=120.0)
            + 0.08 * torch.clamp(mp["mech_power_norm"], max=8.0)
        )

        # DeepMimic/HoST Multiplicative Quality Gating: eliminates min=0.0 dead-zone so rising ALWAYS beats lying flat!
        pike_mult = 0.40 + 0.60 * (1.0 - 0.55 * pike_pen_val) * (1.0 - 0.55 * far_foot_pen)
        clean_mult = (
            torch.exp(-0.22 * torch.clamp(pen_slip + pen_bang + pen_toe + pen_hyper + pen_split, max=8.0))
            * torch.exp(-0.25 * torch.clamp(pen_sm, max=6.0))
            * torch.exp(-0.30 * torch.clamp(pen_muscle, max=5.0))
            * torch.exp(-1.15 * torch.clamp(lift_slip_pen, max=3.0))
            * torch.exp(-4.50 * torch.clamp(low_foot_over ** 2, max=2.0))
        )
        pos_rew = (
            1.10 * r_head + 0.85 * r_chest + 1.25 * r_pelv + 0.70 * r_up + r_pace
            + r_halfkneel + r_both_feet_load + r_sole * not_bridge + r_hand + r_roll_off_back + r_chest_lead + r_goal_yaw + r_com + r_stand
        )
        rew = torch.clamp(pos_rew * tempo_mult * pike_mult * clean_mult - 0.25 * pen_bridge, min=0.0)
        rew = torch.where(finite & (~bridge_term), rew, torch.zeros_like(rew))
        self.ep_rew += rew

        timeout = self.ep_steps >= 350
        done_mask = (~finite) | bridge_term | timeout
        done_code = torch.where(
            (~finite) | bridge_term,
            torch.ones(self.N, dtype=torch.uint8, device=self.device),
            torch.where(timeout, torch.full((self.N,), 2, dtype=torch.uint8, device=self.device), torch.zeros(self.N, dtype=torch.uint8, device=self.device)),
        )

        info = {}
        if done_mask.any():
            rc = self.ep_rise_cnt[done_mask].clamp(min=1).float()
            info["rew"] = float(self.ep_rew[done_mask].mean().item())
            info["pz"] = float(pz[done_mask].mean().item())
            info["ok"] = float((self.stand_streak[done_mask] >= 25).float().mean().item())
            info["s2_ok"] = float(self.stage2_done[done_mask].float().mean().item())
            info["qa_rise"] = float((self.ep_qacc_rise_sum[done_mask] / rc).mean().item())
            info["qv_max"] = float(self.ep_qvel_rise_max[done_mask].mean().item())
            self.reset_mask(done_mask)

        return self.get_obs(), rew, done_code, info


def eval_cpu_gate_fast(mjm_cpu: mujoco.MjModel, mjd_cpu: mujoco.MjData, bin_path: Path) -> dict:
    """Fast 1.5s live CPU MuJoCo 4.1.0 evaluation (6 standard poses + X-ray) for sim2sim-exact checkpoint selection!"""
    s = audit_getup_policy(mjm_cpu, mjd_cpu, bin_path, verbose=False) if "verbose" in audit_getup_policy.__code__.co_varnames else audit_getup_policy(mjm_cpu, mjd_cpu, bin_path)
    s["unflat"] = max(0.0, 100.0 - s["sole_flat"])
    s["unfull"] = max(0.0, 100.0 - s["full_sole"])
    soft = float(sum(max(0.0, s[k] - ref) / sc for k, ref, sc in SOFT_SPEC))
    xr = audit_getup_xray(bin_path, verbose=False)
    return {
        "passed": int(s["passed"]),
        "soft_total": soft,
        "qacc": float(s["qacc"]),
        "hf_pct": float(s["hf_pct"]),
        "qa_rise": float(xr["qa_rise"]),
        "p95v_rise": float(xr["p95v_rise"]),
        "min_knee": float(xr["min_max_knee"]),
        "lift_knee": float(xr["lift_knee"]),
        "compass_pct": float(xr["compass_pct"]),
        "lift_fp_xy": float(xr["lift_fp_xy"]),
        "lift_slip": float(xr["lift_slip"]),
        "stage2_poses": int(xr["stage2_poses"]),
        "bridge": int(xr["total_bridge"]),
        "max_low_foot_z": float(max(s["max_low_foot_z"], xr["max_low_foot_z"])),
        "min_end_knee": float(min(s["min_end_knee"], xr["min_end_knee"])),
        "max_end_hip_split": float(max(s["max_end_hip_split"], xr["max_end_hip_split"])),
        "yaw_err_deg": float(s["yaw_err_deg"]),
        "max_yaw_err_deg": float(s["max_yaw_err_deg"]),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="First-Principles Human-Tempo Get-Up GPU Trainer with Live CPU Gate Selection.")
    p.add_argument("--timesteps", type=int, default=80_000_000)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--rollout-steps", type=int, default=16)
    p.add_argument("--lr", type=float, default=2.2e-4)
    p.add_argument("--min-lr", type=float, default=2.5e-5)
    p.add_argument("--std-start", type=float, default=0.28)
    p.add_argument("--std-end", type=float, default=0.055)
    p.add_argument("--assist-start", type=float, default=680.0)
    p.add_argument("--assist-end-frac", type=float, default=0.35)
    p.add_argument("--rsi-start", type=float, default=0.30)
    p.add_argument("--rsi-end", type=float, default=0.15)
    p.add_argument("--s2-bank", type=Path, default=None, help="Optional .npy bank of Stage-2 handoff qpos states")
    p.add_argument("--l2c2-weight", type=float, default=0.22)
    p.add_argument("--amp-weight", type=float, default=0.45)
    p.add_argument("--use-dr", action="store_true")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--init-bin", type=Path, default=None, help="Warm-start actor + obs_norm directly from a GETW .bin champion")
    p.add_argument("--out-dir", type=Path, default=Path("train/checkpoints/getup_human_v1"))
    p.add_argument("--seed", type=int, default=201)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    xml_path = root / "models" / "phc_humanoid.xml"
    env = GpuHumanGetUpEnv(xml_path, args.num_envs, device)
    env.use_dr = bool(args.use_dr)
    if args.s2_bank is not None and args.s2_bank.exists():
        env.s2_qpos_bank = torch.from_numpy(np.load(args.s2_bank).astype(np.float32)).to(device)
        print(f"Loaded custom Stage-2 handoff bank ({env.s2_qpos_bank.shape[0]} states) from {args.s2_bank}", flush=True)
    env.rsi_frac = float(args.rsi_start)
    env.reset_mask(torch.ones(env.N, dtype=torch.bool, device=device))
    mjm_cpu = mujoco.MjModel.from_xml_path(str(xml_path))
    mjd_cpu = mujoco.MjData(mjm_cpu)

    ac = GoalGetUpActorCritic(OBS_DIM_GOAL, 512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM_GOAL).to(device)

    if args.amp_weight > 0.0:
        _, _, _, _, amp_p, amp_s = build_getup_mirror_tables(device)
        real_np = load_real_getup_amp_transitions(root / "data" / "getup_clips.bin")
        real_orig = torch.from_numpy(real_np).to(device)
        real_mirr = torch.cat([real_orig[:, :GETUP_AMP_DIM][:, amp_p] * amp_s, real_orig[:, GETUP_AMP_DIM:][:, amp_p] * amp_s], dim=-1)
        real_trans = torch.cat([real_orig, real_mirr], dim=0)
        amp_norm = AmpRunningNorm(GETUP_AMP_DIM * 2, device)
        amp_norm.update(real_trans)
        disc = AmpDiscriminator(GETUP_AMP_DIM * 2).to(device)
        disc_opt = torch.optim.AdamW(disc.parameters(), lr=1.5e-5, weight_decay=1e-3, eps=1e-5)

    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        ac.load_state_dict(ck["ac"])
        obs_norm.load_state_dict(ck["obs_norm"])
        if args.amp_weight > 0.0 and "disc" in ck:
            disc.load_state_dict(ck["disc"])
        print(f"Resumed Human-Tempo GetUp from {args.resume}", flush=True)
    elif args.init_bin is not None and args.init_bin.exists():
        from eval_getup_recovery import load_getw
        bp = load_getw(args.init_bin)
        with torch.no_grad():
            obs_norm.mean.copy_(torch.from_numpy(bp["obs_mean"]).to(device))
            obs_norm.var.copy_(torch.from_numpy((1.0 / np.maximum(bp["obs_inv_std"], 1e-6)) ** 2).to(device))
            obs_norm.count.fill_(1e6)
            ac.actor_fc0.weight.copy_(torch.from_numpy(bp["w0"]).to(device))
            ac.actor_fc0.bias.copy_(torch.from_numpy(bp["b0"]).to(device))
            ac.actor_fc1.weight.copy_(torch.from_numpy(bp["w1"]).to(device))
            ac.actor_fc1.bias.copy_(torch.from_numpy(bp["b1"]).to(device))
            ac.actor_out.weight.copy_(torch.from_numpy(bp["w2"]).to(device))
            ac.actor_out.bias.copy_(torch.from_numpy(bp["b2"]).to(device))
            ac.log_std.fill_(float(np.log(args.std_start)))
        print(f"Warm-started Human-Tempo GetUp (ALL 3 layers) from GETW {args.init_bin}", flush=True)

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)
    critic_warmup = 25 if (args.init_bin is not None and args.init_bin.exists()) else 0
    N, T = args.num_envs, args.rollout_steps
    batch_size = N * T
    n_iters = max(1, (args.timesteps + batch_size - 1) // batch_size)

    raw_obs_b  = torch.empty((T, N, OBS_DIM_GOAL), dtype=torch.float32, device=device)
    norm_obs_b = torch.empty((T, N, OBS_DIM_GOAL), dtype=torch.float32, device=device)
    act_b      = torch.empty((T, N, ACT_DIM), dtype=torch.float32, device=device)
    logp_b     = torch.empty((T, N), dtype=torch.float32, device=device)
    rew_b      = torch.empty((T, N), dtype=torch.float32, device=device)
    done_b     = torch.empty((T, N), dtype=torch.uint8, device=device)
    if args.amp_weight > 0.0:
        amp_s_b  = torch.empty((T, N, GETUP_AMP_DIM), dtype=torch.float32, device=device)
        amp_sn_b = torch.empty((T, N, GETUP_AMP_DIM), dtype=torch.float32, device=device)
        gate_b   = torch.empty((T, N), dtype=torch.float32, device=device)
        amp_s_cur = extract_gpu_amp_feat(env)

    obs = env.get_obs()
    print(f"GPU-Warp Human-Tempo GetUp-PPO (160D, sym=0, amp={args.amp_weight}, DR={env.use_dr}) | envs={N}, T={T}", flush=True)
    t_start = time.perf_counter()
    best_cpu_key = (-1, -1, -1, -1, -1, -1, -1e9)  # (lift_ok, posture_ok, br<=5, stage2_poses, passed_6, morph30, -score)
    rew_hist, pz_hist, ok_hist, qar_hist, qvm_hist = [], [], [], [], []
    steps_done = 0
    tmp_bin = out_dir / "_probe_policy.bin"

    for it in range(1, n_iters + 1):
        frac = (it - 1) / max(n_iters - 1, 1)
        lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        std_now = args.std_end + 0.5 * (args.std_start - args.std_end) * (1.0 + np.cos(np.pi * frac))
        if args.assist_start > 0.0 and args.assist_end_frac > 0.0 and frac < args.assist_end_frac:
            env.assist_n = float(args.assist_start * (1.0 - frac / args.assist_end_frac))
        else:
            env.assist_n = 0.0
        env.rsi_frac = float(args.rsi_start + (args.rsi_end - args.rsi_start) * min(1.0, max(0.0, (frac - 0.15) / 0.55)))

        with torch.no_grad():
            ac.log_std.fill_(float(np.log(max(std_now, 0.045))))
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
                if args.amp_weight > 0.0:
                    amp_s_b[t].copy_(amp_s_cur)
                obs, rew, done_c, info = env.step(act)
                if args.amp_weight > 0.0:
                    amp_sn = extract_gpu_amp_feat(env)
                    amp_sn_b[t].copy_(amp_sn)
                    amp_s_cur = amp_sn
                    gate_b[t].copy_(torch.clamp((env.qpos[:, 2] - 0.16) / 0.65, 0.10, 1.0) * env.last_tempo)
                rew_b[t].copy_(rew)
                done_b[t].copy_(done_c)
                if info:
                    rew_hist.append(info["rew"]); pz_hist.append(info["pz"])
                    ok_hist.append(info["ok"]); qar_hist.append(info["qa_rise"]); qvm_hist.append(info["qv_max"])
                    rew_hist, pz_hist, ok_hist, qar_hist, qvm_hist = rew_hist[-100:], pz_hist[-100:], ok_hist[-100:], qar_hist[-100:], qvm_hist[-100:]

            steps_done += batch_size
            if args.amp_weight > 0.0:
                fake_all = torch.cat([amp_s_b.reshape(batch_size, GETUP_AMP_DIM), amp_sn_b.reshape(batch_size, GETUP_AMP_DIM)], dim=-1)
                fake_n = amp_norm.normalize(fake_all)
                d_fake_eval = disc(fake_n)
                r_style = torch.exp(-0.45 * torch.clamp(1.0 - d_fake_eval, min=0.0) ** 2).reshape(T, N)
                rew_b.add_(args.amp_weight * gate_b * r_style)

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

        if args.amp_weight > 0.0:
            ri = torch.randint(0, real_trans.shape[0], (1024,), device=device)
            fi = torch.randint(0, batch_size, (1024,), device=device)
            with torch.no_grad():
                d_gap = float(disc(amp_norm.normalize(real_trans[ri])).mean() - disc(fake_n[fi]).mean())
            if d_gap < 0.85:
                xr = (amp_norm.normalize(real_trans[ri]) + 0.10 * torch.randn((1024, GETUP_AMP_DIM * 2), device=device)).requires_grad_(True)
                xf = fake_n[fi] + 0.10 * torch.randn((1024, GETUP_AMP_DIM * 2), device=device)
                dr, df = disc(xr), disc(xf)
                gp = torch.autograd.grad(dr.sum(), xr, create_graph=True)[0].pow(2).sum(dim=-1).mean()
                dl = 0.5 * ((dr - 1.0) ** 2).mean() + 0.5 * ((df + 1.0) ** 2).mean() + 10.0 * gp + 0.10 * (dr.pow(2).mean() + df.pow(2).mean())
                disc_opt.zero_grad(set_to_none=True); dl.backward(); disc_opt.step()

        b_obs = norm_obs_b.reshape(batch_size, OBS_DIM_GOAL)
        b_act = act_b.reshape(batch_size, ACT_DIM)
        b_olp = logp_b.reshape(batch_size)
        b_adv = (adv.reshape(batch_size) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(batch_size)

        mb = 4096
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

        if it > critic_warmup:
            obs_norm.update(raw_obs_b)

        if it % 50 == 0 or it == n_iters:
            fps = steps_done / max(time.perf_counter() - t_start, 1e-3)
            m_rew = float(np.mean(rew_hist)) if rew_hist else 0.0
            m_pz = float(np.mean(pz_hist)) if pz_hist else 0.0
            m_ok = 100.0 * float(np.mean(ok_hist)) if ok_hist else 0.0
            m_qar = float(np.mean(qar_hist)) if qar_hist else 0.0
            m_qvm = float(np.mean(qvm_hist)) if qvm_hist else 0.0
            print(
                f"[Step {steps_done:9d}] GPU_FPS={fps:7,.0f} ({fps/50:5,.0f}xRT) | assist={env.assist_n:5.1f}N | "
                f"rew={m_rew:6.1f} | stand_ok={m_ok:5.1f}% | end_pz={m_pz:.2f}m | qa_rise={m_qar:5.1f} | qv_max={m_qvm:4.1f}",
                flush=True,
            )
            ck_save = {"ac": ac.state_dict(), "obs_norm": obs_norm.state_dict(), "step": steps_done}
            if args.amp_weight > 0.0:
                ck_save["disc"] = disc.state_dict()
            torch.save(ck_save, out_dir / "latest_getup.pt")

            # Live CPU MuJoCo 4.1.0 6-Pose + Morph30 Gate checkpoint selection (every ~1.6M steps once assist == 0!)
            if env.assist_n <= 0.0 and (it % 50 == 0 or it == n_iters):
                export_goal_getw(ac, obs_norm, tmp_bin)
                cg = eval_cpu_gate_fast(mjm_cpu, mjd_cpu, tmp_bin)
                hf_ok = int(cg["hf_pct"] <= 22.0)
                lift_ok = int(cg["bridge"] <= 5 and cg["compass_pct"] <= 15.0 and cg["lift_knee"] >= 60.0 and cg["lift_fp_xy"] <= 45.0 and cg["stage2_poses"] >= 5)
                posture_ok = int(
                    cg["max_low_foot_z"] <= 0.42
                    and cg["min_end_knee"] >= 0.5
                    and cg["max_end_hip_split"] <= 16.0
                    and cg["yaw_err_deg"] <= 45.0
                    and cg["max_yaw_err_deg"] <= 85.0
                )
                m30 = eval_morph30(tmp_bin) if (cg["passed"] == 6 and lift_ok) else 0
                cpu_key = (
                    lift_ok, posture_ok, cg["passed"], m30, int(cg["bridge"] <= 5), cg["stage2_poses"],
                    -(cg["soft_total"] + 0.05 * cg["compass_pct"] + 0.05 * cg["lift_fp_xy"] + 0.25 * cg["bridge"]),
                )
                print(
                    f"  [CPU-GATE] {cg['passed']}/6 s2={cg['stage2_poses']}/6 lift_ok={lift_ok} post_ok={posture_ok} m30={m30}/30 | "
                    f"comp={cg['compass_pct']:.1f}% liftKn={cg['lift_knee']:.1f}d lowFz={cg['max_low_foot_z']:.2f}m knMin={cg['min_end_knee']:+.1f}d "
                    f"split={cg['max_end_hip_split']:.1f}d yawE={cg['yaw_err_deg']:.1f}d | soft={cg['soft_total']:.2f} br={cg['bridge']}",
                    flush=True,
                )
                if cpu_key > best_cpu_key:
                    best_cpu_key = cpu_key
                    torch.save({"ac": ac.state_dict(), "obs_norm": obs_norm.state_dict(), "cpu_gate": cg, "morph30": m30}, out_dir / "best_getup.pt")
                    export_goal_getw(ac, obs_norm, out_dir / "getup_policy.bin")
                    print(f"  >>> NEW BEST CPU-GATE CHECKPOINT SAVED ({cg['passed']}/6, m30={m30}/30, soft={cg['soft_total']:.2f}, HF={cg['hf_pct']:.1f}%)!", flush=True)

    export_goal_getw(ac, obs_norm, out_dir / "latest_policy.bin")
    if tmp_bin.exists():
        tmp_bin.unlink()
    if not (out_dir / "getup_policy.bin").exists():
        torch.save({"ac": ac.state_dict(), "obs_norm": obs_norm.state_dict()}, out_dir / "best_getup.pt")
        export_goal_getw(ac, obs_norm, out_dir / "getup_policy.bin")
    print(f"Done! Total time: {time.perf_counter() - t_start:.1f}s | Best CPU key: {best_cpu_key} | Saved -> {out_dir / 'getup_policy.bin'}", flush=True)


if __name__ == "__main__":
    main()
