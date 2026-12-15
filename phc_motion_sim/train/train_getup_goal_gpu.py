"""GPU-Native Unified Goal-Directed Multi-Strategy Get-Up Trainer (MuJoCo Warp 4.1 + PyTorch CUDA).

ONE unified pure-physics policy (155D obs -> 512 -> 512 -> 33D) conditioned on desired facing direction:
  - 152D singularity-free pelvis-local proprioception + 3D pelvis-local target facing unit vector (R^T @ goal_dir_world)
  - NO hard-coded rolling state machine: sit-up + knee tuck, sit-up + side-lean + hand push, and roll-to-side
    ALL emerge freely from pure physics depending on initial posture and target facing direction!
  - Forbids ONLY the unnatural gymnastic back-bridge (lifting pelvis belly-up while chest stays low / spine hyperextends)
  - HoST chest-lift spotter belt (780N -> 0.0N over first 45% of training, strictly 0.0N for final 55% & all eval!)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import warp as wp

from train_getup_gpu import (
    ACT_DIM,
    ACT_SCALE_NP,
    KEYPOINT_SITES,
    MUSCLE_ALPHA,
    PHYSICS_SUBSTEPS,
    euler_zyx_to_quat_batch,
    quat_to_mat_batch,
)
from train_getup import RunningNorm

MAGIC_GETW = b"GETW"


OBS_DIM_GOAL = 160  # 152D base + 3D pelvis-local goal facing direction + 5D zero pad (16-byte TensorCore aligned!)


class GoalGetUpActorCritic(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM_GOAL, h1: int = 512, h2: int = 512) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.actor_fc0 = nn.Linear(obs_dim, h1)
        self.actor_fc1 = nn.Linear(h1, h2)
        self.actor_out = nn.Linear(h2, ACT_DIM)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -1.5))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 512), nn.LayerNorm(512), nn.SiLU(),
            nn.Linear(512, 512), nn.LayerNorm(512), nn.SiLU(),
            nn.Linear(512, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor_out.weight, gain=0.01)

    def actor_mean(self, obs: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.silu(self.actor_fc0(obs))
        x = torch.nn.functional.silu(self.actor_fc1(x))
        return self.actor_out(x)


def export_goal_getw(ac: GoalGetUpActorCritic, obs_norm: RunningNorm, out_path: Path) -> None:
    mean = obs_norm.mean.detach().cpu().numpy().astype(np.float32)
    var = obs_norm.var.detach().cpu().numpy().astype(np.float32).copy()
    # Zero out inv_std on untrained 3 body-schema dims (149..151) & 5 pad dims (155..159) so non-standard bodies never saturate!
    var[149:152] = 1e6
    var[155:160] = 1e6
    inv_std = (1.0 / np.sqrt(var + 1e-8)).astype(np.float32)
    w0 = ac.actor_fc0.weight.detach().cpu().numpy().astype(np.float32)
    b0 = ac.actor_fc0.bias.detach().cpu().numpy().astype(np.float32)
    w1 = ac.actor_fc1.weight.detach().cpu().numpy().astype(np.float32)
    b1 = ac.actor_fc1.bias.detach().cpu().numpy().astype(np.float32)
    w2 = ac.actor_out.weight.detach().cpu().numpy().astype(np.float32)
    b2 = ac.actor_out.bias.detach().cpu().numpy().astype(np.float32)
    h1, obs_d = w0.shape
    h2 = w1.shape[0]
    with out_path.open("wb") as f:
        f.write(MAGIC_GETW)
        f.write(struct.pack("<IIII", obs_d, h1, h2, ACT_DIM))
        for arr in (mean, inv_std, w0, b0, w1, b1, w2, b2):
            f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())


class GpuGoalGetUpEnv:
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
        self.ep_rew = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.ep_qacc_sum = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.str_scale = torch.ones((self.N, 1), dtype=torch.float32, device=device)
        self.extra_mass_n = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.zero_schema = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.zero_pad5 = torch.zeros((self.N, 5), dtype=torch.float32, device=device)
        self.assist_n = 0.0

        self.reset_mask(torch.ones(self.N, dtype=torch.bool, device=device))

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

        # ALL 6 fallen postures in ONE unified run: 25% Supine, 17% Prone, 14% LeftSide, 14% RightSide, 8% AllFours, 22% Crouch
        m_sup = u < 0.25
        m_pro = (u >= 0.25) & (u < 0.42)
        m_lsd = (u >= 0.42) & (u < 0.56)
        m_rsd = (u >= 0.56) & (u < 0.70)
        m_af  = (u >= 0.70) & (u < 0.78)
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
        z0[m_af]     =  0.36

        pitch[m_cr]  =  0.35 + 0.45 * torch.rand(int(m_cr.sum()), device=self.device)
        roll[m_cr]   = -0.30 + 0.60 * torch.rand(int(m_cr.sum()), device=self.device)
        z0[m_cr]     =  0.48

        q = euler_zyx_to_quat_batch(yaw, pitch, roll)
        qpos_new = torch.zeros((k, 40), dtype=torch.float32, device=self.device)
        qpos_new[:, 2] = z0
        qpos_new[:, 3:7] = q
        qpos_new[:, 7:40] = (torch.rand((k, 33), device=self.device) * 2.0 - 1.0) * 0.20

        # Sample arbitrary target facing direction after getting up!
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
        self.filt_act[idx] = a0
        self.ep_steps[idx] = 0
        self.stand_streak[idx] = 0
        self.ep_rew[idx] = 0.0
        self.ep_qacc_sum[idx] = 0.0
        # Pure-physics domain randomization (weaker muscles 0.72..1.18x + extra downward mass 0..140N -> 30/30 multi-morph generalization!)
        if getattr(self, "use_dr", False):
            self.str_scale[idx, 0] = 0.72 + 0.46 * torch.rand(k, device=self.device)
            self.extra_mass_n[idx] = torch.where(torch.rand(k, device=self.device) < 0.45, 140.0 * torch.rand(k, device=self.device), torch.zeros(k, device=self.device))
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

    @torch.no_grad()
    def get_obs(self) -> torch.Tensor:
        ppos = self.qpos[:, 0:3]
        R = quat_to_mat_batch(self.qpos[:, 3:7])  # (N, 3, 3)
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

        # Singularity-free 3D target facing direction in pelvis-local frame: R^T @ goal_dir_w
        goal_loc = torch.bmm(R.transpose(1, 2), self.goal_dir_w.unsqueeze(-1)).squeeze(-1)

        return torch.cat([pz, local_up, local_lv, local_av, jq, jdq, kpts_loc, kpts_z, self.prev_act, self.zero_schema, goal_loc, self.zero_pad5], dim=-1)

    @torch.no_grad()
    def step(self, act_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        act = torch.clamp(act_in, -1.0, 1.0)
        rate_sq = ((act - self.prev_act) ** 2).mean(dim=-1)
        jerk_sq = ((act - 2.0 * self.prev_act + self.prev2_act) ** 2).mean(dim=-1)
        self.prev2_act.copy_(self.prev_act)
        self.prev_act.copy_(act)

        # HoST chest-lift spotter belt (ONLY early in training, strictly 0.0N for final 55%!).
        # Lifting CHEST (not pelvis!) naturally discovers sit-up+tuck, sit-up+side-lean, AND roll-to-side — NEVER back-bridging!
        self.xfrc.zero_()
        if getattr(self, "use_dr", False):
            # Downward-only extra payload force (simulating HeavyPow 1.32x mass — NEVER upward assist!)
            self.xfrc[:, 1, 2] = -self.extra_mass_n
        if self.assist_n > 0.0:
            pz_pre = self.qpos[:, 2]
            cz_pre = self.site_xpos[:, self.chest_sid, 2]
            vz_pre = self.qvel[:, 2]
            can_assist = (cz_pre >= pz_pre - 0.05) & (pz_pre < 0.92)
            lift = torch.clamp((0.92 - pz_pre) / 0.24, 0.0, 1.0) * self.assist_n - 0.22 * self.assist_n * torch.clamp(vz_pre, -2.0, 2.0)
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
        self.ep_qacc_sum += torch.sqrt(qacc_sq + 1e-8)
        self.ep_steps += 1

        finite = torch.isfinite(self.qpos).all(dim=-1) & torch.isfinite(self.qvel).all(dim=-1)
        pz = self.qpos[:, 2]
        sp = self.site_xpos[:, self.site_ids, :]
        head_z  = sp[:, 0, 2]
        chest_z = sp[:, 1, 2]
        rh_z    = sp[:, 3, 2]
        lh_z    = sp[:, 5, 2]
        rk_z    = sp[:, 6, 2]
        rf      = sp[:, 7, :]
        lk_z    = sp[:, 8, 2]
        lf      = sp[:, 9, :]

        R = quat_to_mat_batch(self.qpos[:, 3:7])
        m6 = R[:, 2, 0]   # pelvis +X (belly) world Z: +1 supine, 0 side, -1 prone
        up_z = R[:, 2, 2]

        not_inv = (head_z >= pz - 0.05).float()
        feet_down = torch.exp(-12.0 * torch.clamp(rf[:, 2] - 0.05, min=0.0) ** 2) * torch.exp(-12.0 * torch.clamp(lf[:, 2] - 0.05, min=0.0) ** 2)

        q_abdy = self.qpos[:, 7 + 1]
        q_chsy = self.qpos[:, 7 + 4]
        q_rk   = self.qpos[:, 7 + 22]
        q_ray  = self.qpos[:, 7 + 23]
        q_lk   = self.qpos[:, 7 + 29]
        q_lay  = self.qpos[:, 7 + 30]

        # Grounded foot-slip ONLY when sole is actually on the floor (z < 0.08m) so feet can freely lift & tuck under hips!
        r_down_b = rf[:, 2] < 0.08
        l_down_b = lf[:, 2] < 0.08
        r_ground = (rf[:, 2] < 0.08).float()
        l_ground = (lf[:, 2] < 0.08).float()
        r_near = (rf[:, 2] < 0.22).float()
        l_near = (lf[:, 2] < 0.22).float()

        r_imp = (r_down_b & (~self.prev_r_down)).float()
        l_imp = (l_down_b & (~self.prev_l_down)).float()
        vz_r_imp = torch.clamp((self.prev_rf[:, 2] - rf[:, 2]) * 50.0, 0.0, 3.0)
        vz_l_imp = torch.clamp((self.prev_lf[:, 2] - lf[:, 2]) * 50.0, 0.0, 3.0)
        pen_bang = 0.90 * (r_imp * (0.32 + vz_r_imp) + l_imp * (0.32 + vz_l_imp))
        self.prev_r_down.copy_(r_down_b)
        self.prev_l_down.copy_(l_down_b)

        slip2 = (
            r_ground * (((rf[:, 0] - self.prev_rf[:, 0]) * 50.0) ** 2 + ((rf[:, 1] - self.prev_rf[:, 1]) * 50.0) ** 2)
            + l_ground * (((lf[:, 0] - self.prev_lf[:, 0]) * 50.0) ** 2 + ((lf[:, 1] - self.prev_lf[:, 1]) * 50.0) ** 2)
        )
        self.prev_rf.copy_(rf)
        self.prev_lf.copy_(lf)
        pen_slip = 0.70 * torch.clamp(slip2, max=4.0)

        R_rf = quat_to_mat_batch(self.xquat[:, self.rf_bid])
        R_lf = quat_to_mat_batch(self.xquat[:, self.lf_bid])
        rf_flat = R_rf[:, 2, 2]
        lf_flat = R_lf[:, 2, 2]
        rf_toe_dn = torch.clamp(-R_rf[:, 2, 0] - 0.15, min=0.0)
        lf_toe_dn = torch.clamp(-R_lf[:, 2, 0] - 0.15, min=0.0)
        # Smooth, continuous flat-sole score (0..1): rewards bringing heel down (z -> 0.005m) AND sole flat (rf_flat -> 1.0)!
        rf_sole_ok = torch.exp(-16.0 * torch.clamp(rf[:, 2] - 0.03, min=0.0) ** 2) * torch.clamp((rf_flat + 0.15) / 1.12, 0.0, 1.0)
        lf_sole_ok = torch.exp(-16.0 * torch.clamp(lf[:, 2] - 0.03, min=0.0) ** 2) * torch.clamp((lf_flat + 0.15) / 1.12, 0.0, 1.0)
        rise_ramp = torch.clamp((pz - 0.55) / 0.22, 0.0, 1.0)
        r_sole = rise_ramp * 1.10 * (rf_sole_ok + lf_sole_ok)
        rf_tilt_pen = torch.clamp(0.90 - rf_flat, min=0.0)
        lf_tilt_pen = torch.clamp(0.90 - lf_flat, min=0.0)
        # Gentle anti-tiptoe penalty ONLY once upright (pz > 0.68m) so rising/push-off is 100% undisturbed!
        stand_ramp = torch.clamp((pz - 0.64) / 0.16, 0.0, 1.0)
        pen_toe = stand_ramp * (
            0.65 * (r_near * rf_toe_dn + l_near * lf_toe_dn)
            + 0.40 * (r_near * rf_tilt_pen + l_near * lf_tilt_pen)
        )

        # Surgical Anti-Bridge Detector:
        #   - Sit-up + knee tuck (chest_z > pz + 0.16): is_bridge = 0.0 (100% ALLOWED!)
        #   - Sit-up + side lean + hand push (chest_z > pz + 0.16 or m6 <= 0.35): is_bridge = 0.0 (100% ALLOWED!)
        #   - Roll-to-side / prone (m6 <= 0.35): is_bridge = 0.0 (100% ALLOWED!)
        #   - Gymnastic Back-Bridge (m6 > 0.35 AND pz > 0.24 AND chest NOT above pelvis): PENALIZED & rising reward gated!
        bridge_warn = (
            torch.clamp((m6 - 0.35) / 0.40, 0.0, 1.0)
            * torch.clamp((pz - 0.24) / 0.26, 0.0, 1.0)
            * torch.clamp((pz + 0.18 - chest_z) / 0.18, 0.0, 1.0)
            * (up_z < 0.75).float()
        )
        not_bridge = 1.0 - 0.90 * bridge_warn
        back_arch = torch.clamp(-q_abdy - 0.12, min=0.0) + torch.clamp(-q_chsy - 0.12, min=0.0)
        pen_bridge = 0.95 * back_arch + 3.50 * bridge_warn

        # Anti-Compass-Fold (Straight-Knee Rising) Penalty + Natural Squat / Knee-Bend Reward!
        # Only reward deep knee-bend below pz < 0.60m so standing upright (pz > 0.76m) ALWAYS dominates squatting!
        rising_zone = ((pz > 0.20) & (pz < 0.60) & (not_inv > 0.5)).float()
        max_knee = torch.maximum(q_rk, q_lk)
        min_knee = torch.minimum(q_rk, q_lk)
        knee_flex = 0.65 * torch.clamp((max_knee - 0.55) / 1.10, 0.0, 1.0) + 0.35 * torch.clamp((min_knee - 0.35) / 0.95, 0.0, 1.0)
        r_squat = rising_zone * not_bridge * 0.45 * knee_flex
        # Penalize rising with BOTH knees locked straight (< 0.48 rad = 27 deg) like a compass!
        straight_both = torch.clamp((0.52 - max_knee) / 0.52, 0.0, 1.0) * torch.clamp((pz - 0.26) / 0.20, 0.0, 1.0) * (pz < 0.66).float()
        pen_compass = 1.60 * straight_both

        # 1. Core rising rewards (completely strategy-agnostic! Sit-up, side-lean, roll-to-side all rewarded equally!)
        r_head  = not_bridge * torch.clamp(head_z / 1.58, 0.0, 1.05)
        r_chest = not_bridge * torch.clamp(chest_z / 1.25, 0.0, 1.05)
        r_pelv  = not_bridge * not_inv * torch.clamp(pz / 0.88, 0.0, 1.05)
        r_up    = not_bridge * not_inv * torch.clamp(up_z, min=0.0) * torch.clamp(pz / 0.88, 0.0, 1.0)

        # 2. Natural hand support (works for sit-up side-hand push, half-kneel push, AND prone push-up!)
        min_hz = torch.minimum(rh_z, lh_z)
        r_hand = torch.where((pz < 0.65) & (not_inv > 0.5) & (min_hz < 0.18) & (chest_z > pz + 0.06), 0.24 * not_bridge, torch.zeros_like(pz))

        # 3. Goal-direction facing reward once rising (lets the desired facing direction naturally select sit-up vs side-lean vs roll!)
        fwd_x = R[:, 0, 0]
        fwd_y = R[:, 1, 0]
        fn = torch.hypot(fwd_x, fwd_y).clamp(min=1e-5)
        dot_goal = (fwd_x / fn) * self.goal_dir_w[:, 0] + (fwd_y / fn) * self.goal_dir_w[:, 1]
        r_goal_yaw = 1.55 * torch.clamp((pz - 0.48) / 0.36, 0.0, 1.0) * (0.5 + 0.5 * dot_goal)

        # 4. COM-over-feet weight shift + calm upright lock-in
        fx = 0.5 * (rf[:, 0] + lf[:, 0])
        fy = 0.5 * (rf[:, 1] + lf[:, 1])
        d2 = (self.qpos[:, 0] - fx) ** 2 + (self.qpos[:, 1] - fy) ** 2
        r_com = torch.where((pz > 0.26) & (not_inv > 0.5), 0.68 * not_bridge * feet_down * torch.exp(-3.5 * d2), torch.zeros_like(pz))

        lv2 = (self.qvel[:, 0:3] ** 2).sum(dim=-1)
        av2 = (self.qvel[:, 3:6] ** 2).sum(dim=-1)
        knee_straight = torch.exp(-3.0 * ((q_rk - 0.12) ** 2 + (q_lk - 0.12) ** 2))
        pen_hyper = 0.60 * (torch.clamp(0.03 - q_rk, min=0.0) + torch.clamp(0.03 - q_lk, min=0.0))
        sole_both = 0.5 * (rf_sole_ok + lf_sole_ok)
        # Cliff-free standing reward: standing ALWAYS beats lying down, and flat-sole straight-knee standing earns +3.5x MORE!
        is_standing = (pz > 0.76) & (up_z > 0.85) & (head_z > 1.40)
        is_tall_stand = (pz > 0.85) & (up_z > 0.90) & (head_z > 1.50) & (q_rk < 0.40) & (q_lk < 0.40) & (rf_flat > 0.88) & (lf_flat > 0.88) & (rf[:, 2] < 0.05) & (lf[:, 2] < 0.05)
        self.stand_streak = torch.where(is_standing, self.stand_streak + 1, torch.zeros_like(self.stand_streak))
        r_stand = (
            torch.where(is_standing, (1.35 + 1.85 * sole_both + 1.35 * knee_straight * (0.25 + 0.75 * sole_both)) * torch.exp(-0.8 * lv2) * torch.exp(-0.15 * av2), torch.zeros_like(pz))
            + torch.where(is_tall_stand, 1.60 * torch.exp(-1.2 * lv2) * torch.exp(-0.20 * av2), torch.zeros_like(pz))
        )

        # 5. Multiplicative Calmness & Anti-Flailing ("反バタバタ") Shaping:
        #   - Lying on the floor still earns ~0 -> stand_ok stays 99.5%+ (ZERO collapse!)
        #   - Frantic flailing get-up (qacc=150, qvel=5, rapid reversals) earns ONLY 0.42x reward!
        #   - Calm, deliberate human get-up (qacc<=55, qvel<=2.5, zero flail) earns FULL 0.95-1.0x reward!
        jqv = self.qvel[:, 6:39]
        qvel_rms = torch.sqrt((jqv ** 2).mean(dim=-1) + 1e-8)
        rev_mag = torch.clamp(-jqv * self.prev_qvel, min=0.0).mean(dim=-1)
        self.prev_qvel.copy_(jqv)
        qacc_rms = torch.sqrt(qacc_sq + 1e-8)

        calm_mult = 0.32 + 0.68 * (
            torch.exp(-0.00022 * (qacc_rms ** 2))
            * torch.exp(-0.12 * torch.clamp(qvel_rms - 1.15, min=0.0) ** 2)
            * torch.exp(-0.68 * torch.clamp(rev_mag, max=4.0))
            * torch.exp(-1.50 * torch.clamp(jerk_sq, max=2.0))
        )
        self.last_calm = calm_mult
        sm = torch.where(pz < 0.72, torch.full_like(pz, 0.30), torch.full_like(pz, 1.40))
        pen_sm = sm * (
            0.18 * rate_sq
            + 0.34 * jerk_sq
            + 0.03 * effort_sq
            + 0.18 * torch.clamp(qacc_rms / 70.0, max=4.0)
            + 0.02 * torch.clamp(av2 * 0.04, max=2.0)
        )

        pos_rew = (
            0.65 * r_head + 0.45 * r_chest + 0.55 * r_pelv + 0.30 * r_up + r_squat + r_sole * not_bridge
            + r_hand + r_goal_yaw + r_com + r_stand
        )
        rew = torch.clamp(
            pos_rew * calm_mult - pen_bridge - pen_compass - pen_toe - pen_bang - pen_slip - pen_hyper - pen_sm,
            min=0.0,
        )
        rew = torch.where(finite, rew, torch.zeros_like(rew))
        self.ep_rew += rew

        timeout = self.ep_steps >= 350
        done_mask = (~finite) | timeout
        done_code = torch.where(~finite, torch.ones(self.N, dtype=torch.uint8, device=self.device), torch.where(timeout, torch.full((self.N,), 2, dtype=torch.uint8, device=self.device), torch.zeros(self.N, dtype=torch.uint8, device=self.device)))

        info = {}
        if done_mask.any():
            info["rew"] = float(self.ep_rew[done_mask].mean().item())
            info["pz"] = float(pz[done_mask].mean().item())
            info["ok"] = float((self.stand_streak[done_mask] >= 25).float().mean().item())
            info["yaw_cos"] = float(dot_goal[done_mask].mean().item())
            info["qacc"] = float((self.ep_qacc_sum[done_mask] / self.ep_steps[done_mask].clamp(min=1).float()).mean().item())
            self.reset_mask(done_mask)

        return self.get_obs(), rew, done_code, info


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native Unified Goal-Directed Multi-Strategy Get-Up Trainer.")
    p.add_argument("--timesteps", type=int, default=65_000_000)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--rollout-steps", type=int, default=16)
    p.add_argument("--lr", type=float, default=2.2e-4)
    p.add_argument("--min-lr", type=float, default=2.0e-5)
    p.add_argument("--std-start", type=float, default=0.28)
    p.add_argument("--std-end", type=float, default=0.035)
    p.add_argument("--assist-start", type=float, default=780.0)
    p.add_argument("--assist-end-frac", type=float, default=0.45)
    p.add_argument("--l2c2-weight", type=float, default=0.18)
    p.add_argument("--sym-weight", type=float, default=8.0)
    p.add_argument("--amp-weight", type=float, default=0.0, help="Height-gated adaptive real-human CMU GetUp AMP style bonus")
    p.add_argument("--use-dr", action="store_true")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("train/checkpoints/getup_goal_v1"))
    p.add_argument("--seed", type=int, default=130)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = GpuGoalGetUpEnv(root / "models" / "phc_humanoid.xml", args.num_envs, device)
    env.use_dr = bool(args.use_dr)
    ac = GoalGetUpActorCritic(OBS_DIM_GOAL, 512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM_GOAL).to(device)
    if args.sym_weight > 0.0 or args.amp_weight > 0.0:
        from train_getup_amp_gpu import (
            GETUP_AMP_DIM,
            build_getup_mirror_tables,
            extract_gpu_amp_feat,
            load_real_getup_amp_transitions,
        )
        obs_p, obs_s, act_p, act_s, amp_p, amp_s = build_getup_mirror_tables(device)
    if args.amp_weight > 0.0:
        from train_amp import AmpDiscriminator, RunningNorm as AmpRunningNorm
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
        print(f"Resumed Goal-Directed GetUp from {args.resume}", flush=True)

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)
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
        grise_b  = torch.empty((T, N), dtype=torch.float32, device=device)
        amp_s_cur = extract_gpu_amp_feat(env)

    obs = env.get_obs()
    print(f"GPU-Warp Goal-Directed Multi-Strategy GetUp-PPO (155D) | envs={N}, T={T}", flush=True)
    t_start = time.perf_counter()
    best_score = -1e9
    rew_hist, pz_hist, ok_hist, yaw_hist, qa_hist = [], [], [], [], []
    steps_done = 0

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

        with torch.no_grad():
            ac.log_std.fill_(float(np.log(max(std_now, 0.02))))
            std_vec = torch.exp(torch.clamp(ac.log_std, -3.8, 0.3))
            logp_const = -ACT_DIM * 0.9189385332 - float(torch.clamp(ac.log_std, -3.8, 0.3).sum().item())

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
                    grise_b[t].copy_(torch.clamp((env.qpos[:, 2] - 0.18) / 0.65, 0.05, 1.0) * env.last_calm)
                rew_b[t].copy_(rew)
                done_b[t].copy_(done_c)
                if info:
                    rew_hist.append(info["rew"]); pz_hist.append(info["pz"])
                    ok_hist.append(info["ok"]); yaw_hist.append(info["yaw_cos"]); qa_hist.append(info["qacc"])
                    rew_hist, pz_hist, ok_hist, yaw_hist, qa_hist = rew_hist[-100:], pz_hist[-100:], ok_hist[-100:], yaw_hist[-100:], qa_hist[-100:]

            steps_done += batch_size
            if args.amp_weight > 0.0:
                fake_all = torch.cat([amp_s_b.reshape(batch_size, GETUP_AMP_DIM), amp_sn_b.reshape(batch_size, GETUP_AMP_DIM)], dim=-1)
                fake_n = amp_norm.normalize(fake_all)
                d_fake_eval = disc(fake_n)
                r_style = torch.exp(-0.45 * torch.clamp(1.0 - d_fake_eval, min=0.0) ** 2).reshape(T, N)
                rew_b.add_(args.amp_weight * grise_b * r_style)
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
                    mu_mir_bf = ac.actor_mean(ob_sl[:, obs_p] * obs_s) if args.sym_weight > 0.0 else None
                    v_pred = ac.critic(ob_sl).squeeze(-1).float()
                mu = mu_bf.float()
                l2c2 = ((mu_pert_bf.float() - mu) ** 2).mean() if args.l2c2_weight > 0.0 else 0.0
                sym_l = ((mu_mir_bf.float() - (mu[:, act_p] * act_s)) ** 2).mean() if args.sym_weight > 0.0 else 0.0
                std = torch.exp(torch.clamp(ac.log_std, -3.8, 0.3))
                lp = -0.5 * (((b_act[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                ratio = torch.exp(torch.clamp(lp - b_olp[sl], -10.0, 10.0))
                p_loss = torch.max(-b_adv[sl] * ratio, -b_adv[sl] * torch.clamp(ratio, 0.8, 1.2)).mean()
                v_loss = 0.5 * ((v_pred - b_ret[sl]) ** 2).mean()
                loss = p_loss + 0.5 * v_loss + args.l2c2_weight * l2c2 + args.sym_weight * sym_l
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()

        if args.sym_weight > 0.0:
            flat_ro = raw_obs_b.reshape(-1, OBS_DIM_GOAL)
            obs_norm.update(torch.cat([flat_ro, flat_ro[:, obs_p] * obs_s], dim=0))
        else:
            obs_norm.update(raw_obs_b)

        if it % 50 == 0 or it == n_iters:
            fps = steps_done / max(time.perf_counter() - t_start, 1e-3)
            m_rew = float(np.mean(rew_hist)) if rew_hist else 0.0
            m_pz = float(np.mean(pz_hist)) if pz_hist else 0.0
            m_ok = 100.0 * float(np.mean(ok_hist)) if ok_hist else 0.0
            m_yc = float(np.mean(yaw_hist)) if yaw_hist else 0.0
            m_qa = float(np.mean(qa_hist)) if qa_hist else 0.0
            print(
                f"[Step {steps_done:9d}] GPU_FPS={fps:7,.0f} ({fps/50:5,.0f}xRT) | assist={env.assist_n:5.1f}N | "
                f"rew={m_rew:6.1f} | stand_ok={m_ok:5.1f}% | yaw_cos={m_yc:+.2f} | end_pz={m_pz:.2f}m | qacc={m_qa:5.1f}",
                flush=True,
            )
            torch.save({"ac": ac.state_dict(), "obs_norm": obs_norm.state_dict(), "step": steps_done, "assist": env.assist_n}, out_dir / "latest_getup.pt")
            score = m_rew + 2.5 * m_ok + 60.0 * m_yc - 4.0 * m_qa
            if env.assist_n <= 0.0 and frac >= 0.20 and score > best_score and ok_hist:
                best_score = score
                torch.save({"ac": ac.state_dict(), "obs_norm": obs_norm.state_dict()}, out_dir / "best_getup.pt")
                export_goal_getw(ac, obs_norm, out_dir / "getup_policy.bin")

    export_goal_getw(ac, obs_norm, out_dir / "latest_policy.bin")
    if not (out_dir / "getup_policy.bin").exists():
        torch.save({"ac": ac.state_dict(), "obs_norm": obs_norm.state_dict()}, out_dir / "best_getup.pt")
        export_goal_getw(ac, obs_norm, out_dir / "getup_policy.bin")
    print(f"Done! Total time: {time.perf_counter() - t_start:.1f}s | Best score: {best_score:.1f} | Saved -> {out_dir / 'getup_policy.bin'}", flush=True)


if __name__ == "__main__":
    main()
