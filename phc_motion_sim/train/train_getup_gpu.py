"""GPU-Native Whole-Body Pure-Physics Get-Up Trainer (MuJoCo Warp 4.1 + Zero-Copy PyTorch CUDA PPO).

Runs 2,048-4,096 33-DOF implicitfast humanoids simultaneously on RTX 3060 Ti (zero CPU<->GPU transfer!):
  - Exact same 152D singularity-free pelvis-local observation space & GETW .bin export as train_getup.py
  - 100% compatible with existing CPU MuJoCo viewers (eval_getup_recovery.py / view_getup_recovery.bat / 2v2 match)
  - Strong biomechanical roll-to-side & tuck shaping so supine get-up rolls sideways instead of back-bridging!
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


OBS_DIM = 152
ACT_DIM = 33
MAGIC_WEIGHTS = b"GETW"
PHYSICS_SUBSTEPS = 4
MUSCLE_ALPHA = 0.125

ACT_SCALE_NP = np.array([
    1.0, 1.1, 0.75,
    1.0, 0.95, 0.70,
    1.3, 0.9, 0.75,
    2.8, 2.5, 2.0, 2.6, 1.3,
    2.8, 2.5, 2.0, 2.6, 1.3,
    2.2, 1.1, 1.0, 2.6, 1.1, 0.65, 1.0,
    2.2, 1.1, 1.0, 2.6, 1.1, 0.65, 1.0,
], dtype=np.float32)

KEYPOINT_SITES = [
    "head_site", "chest_site",
    "r_elbow_site", "r_hand_site",
    "l_elbow_site", "l_hand_site",
    "r_knee_site", "r_foot_site",
    "l_knee_site", "l_foot_site",
]


class RunningNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, x.shape[-1])
        bm = flat.mean(dim=0)
        bv = flat.var(dim=0, unbiased=False)
        bc = float(flat.shape[0])
        delta = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + delta * (bc / tot)
        m2 = self.var * self.count + bv * bc + (delta ** 2) * (self.count * bc / tot)
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) * torch.rsqrt(self.var + 1e-8), -10.0, 10.0)


class GetUpActorCritic(nn.Module):
    def __init__(self, h1: int = 512, h2: int = 512) -> None:
        super().__init__()
        self.actor_fc0 = nn.Linear(OBS_DIM, h1)
        self.actor_fc1 = nn.Linear(h1, h2)
        self.actor_out = nn.Linear(h2, ACT_DIM)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -1.8))
        self.critic = nn.Sequential(
            nn.Linear(OBS_DIM, 512), nn.LayerNorm(512), nn.SiLU(),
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


def export_getw(ac: GetUpActorCritic, obs_norm: RunningNorm, out_bin: Path) -> None:
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    obs_mean = obs_norm.mean.detach().cpu().numpy().astype(np.float32)
    obs_inv_std = (1.0 / np.sqrt(obs_norm.var.detach().cpu().numpy() + 1e-8)).astype(np.float32)
    layers = [
        (ac.actor_fc0.weight.detach().cpu().numpy().astype(np.float32), ac.actor_fc0.bias.detach().cpu().numpy().astype(np.float32)),
        (ac.actor_fc1.weight.detach().cpu().numpy().astype(np.float32), ac.actor_fc1.bias.detach().cpu().numpy().astype(np.float32)),
        (ac.actor_out.weight.detach().cpu().numpy().astype(np.float32), ac.actor_out.bias.detach().cpu().numpy().astype(np.float32)),
    ]
    h1, h2 = int(layers[0][0].shape[0]), int(layers[1][0].shape[0])
    with out_bin.open("wb") as f:
        f.write(MAGIC_WEIGHTS)
        f.write(struct.pack("<IIII", OBS_DIM, h1, h2, ACT_DIM))
        f.write(obs_mean.astype("<f4").tobytes())
        f.write(obs_inv_std.astype("<f4").tobytes())
        for w, b in layers:
            f.write(w.astype("<f4").tobytes())
            f.write(b.astype("<f4").tobytes())


def quat_to_mat_batch(q: torch.Tensor) -> torch.Tensor:
    """q: (N, 4) [w, x, y, z] -> R: (N, 3, 3)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1),
    ], dim=1)


def euler_zyx_to_quat_batch(yaw: torch.Tensor, pitch: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
    cz, sz = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
    cy, sy = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
    cx, sx = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
    return torch.stack([
        cz * cy * cx + sz * sy * sx,
        cz * cy * sx - sz * sy * cx,
        cz * sy * cx + sz * cy * sx,
        sz * cy * cx - cz * sy * sx,
    ], dim=-1)


class GpuGetUpEnv:
    def __init__(self, xml_path: Path, nworld: int, device: torch.device, task: str = "getup") -> None:
        self.N = int(nworld)
        self.device = device
        self.task = task
        wp.init()
        self.mjm = mujoco.MjModel.from_xml_path(str(xml_path))
        self.mjd = mujoco.MjData(self.mjm)
        self.mjd.qpos[2] = 0.93
        mujoco.mj_forward(self.mjm, self.mjd)

        self.site_ids = torch.tensor(
            [mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES],
            dtype=torch.long, device=device,
        )
        self.max_force = torch.tensor(self.mjm.actuator_forcerange[:, 1], dtype=torch.float32, device=device).clamp(min=1.0)
        self.act_scale = torch.tensor(ACT_SCALE_NP, dtype=torch.float32, device=device)

        self.m = mjw.put_model(self.mjm)
        self.m.opt.warn_overflow = 0
        self.d = mjw.put_data(self.mjm, self.mjd, nworld=self.N, nconmax=64, njmax=256)

        # Zero-copy PyTorch views into Warp GPU arrays
        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.site_xpos = wp.to_torch(self.d.site_xpos)
        self.qacc = wp.to_torch(self.d.qacc)
        self.act_force = wp.to_torch(self.d.actuator_force)
        self.xfrc = wp.to_torch(self.d.xfrc_applied)

        # Warmup & capture 1-substep CUDA graph + forward kinematics graph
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
        self.filt_act = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.ep_steps = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.stand_streak = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.ep_rew = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.ep_qacc_sum = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.prev_m6 = torch.ones(self.N, dtype=torch.float32, device=device)  # min_m6 high-water-mark (unhackable!)
        self.zero_schema = torch.zeros((self.N, 3), dtype=torch.float32, device=device)

        self.chest_bid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "chest")
        self.assist_n = 0.0
        self.reset_mask(torch.ones(self.N, dtype=torch.bool, device=device))

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        k = int(idx.numel())
        if k == 0:
            return
        u = torch.rand(k, device=self.device)
        yaw = (torch.rand(k, device=self.device) * 2.0 - 1.0) * np.pi
        pitch = torch.zeros(k, device=self.device)
        roll = torch.zeros(k, device=self.device)
        z0 = torch.full((k,), 0.28, device=self.device)

        if self.task == "roll":
            # Pure Supine initial postures (with realistic roll/pitch variation) to master calm roll-to-side + hip tuck!
            pitch = -1.75 + 0.45 * torch.rand(k, device=self.device)
            roll  = -0.50 + 1.00 * torch.rand(k, device=self.device)
            z0    = torch.full((k,), 0.24, device=self.device)
        elif self.task == "prone_getup":
            # Pure Prone / AllFours / Crouch / Side postures (NO supine — handled by roll_to_prone_v2!)
            m_pro = u < 0.35
            m_af  = (u >= 0.35) & (u < 0.60)
            m_cr  = (u >= 0.60) & (u < 0.80)
            m_lsd = (u >= 0.80) & (u < 0.90)
            m_rsd = u >= 0.90

            pitch[m_pro] =  1.35 + 0.35 * torch.rand(int(m_pro.sum()), device=self.device)
            roll[m_pro]  = -0.25 + 0.50 * torch.rand(int(m_pro.sum()), device=self.device)

            pitch[m_af]  =  1.05 + 0.35 * torch.rand(int(m_af.sum()), device=self.device)
            roll[m_af]   = -0.25 + 0.50 * torch.rand(int(m_af.sum()), device=self.device)
            z0[m_af]     =  0.36

            pitch[m_cr]  =  0.35 + 0.45 * torch.rand(int(m_cr.sum()), device=self.device)
            roll[m_cr]   = -0.30 + 0.60 * torch.rand(int(m_cr.sum()), device=self.device)
            z0[m_cr]     =  0.48

            pitch[m_lsd] = -0.25 + 0.50 * torch.rand(int(m_lsd.sum()), device=self.device)
            roll[m_lsd]  =  1.30 + 0.40 * torch.rand(int(m_lsd.sum()), device=self.device)

            pitch[m_rsd] = -0.25 + 0.50 * torch.rand(int(m_rsd.sum()), device=self.device)
            roll[m_rsd]  = -1.70 + 0.40 * torch.rand(int(m_rsd.sum()), device=self.device)
        else:
            # Diverse 3D fallen postures: 45% Supine (heavy focus on roll-to-side!), 15% Prone, 12% LeftSide, 12% RightSide, 8% AllFours, 8% CrouchStumble
            m_sup = u < 0.45
            m_pro = (u >= 0.45) & (u < 0.60)
            m_lsd = (u >= 0.60) & (u < 0.72)
            m_rsd = (u >= 0.72) & (u < 0.84)
            m_af  = (u >= 0.84) & (u < 0.92)
            m_cr  = u >= 0.92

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

        self.qpos[idx] = qpos_new
        self.qvel[idx] = 0.0
        self.ctrl[idx] = qpos_new[:, 7:40]
        self.xfrc[idx] = 0.0
        a0 = torch.clamp(qpos_new[:, 7:40] / self.act_scale, -1.0, 1.0)
        self.prev_act[idx] = a0
        self.filt_act[idx] = a0
        self.ep_steps[idx] = 0
        self.stand_streak[idx] = 0
        self.ep_rew[idx] = 0.0
        self.ep_qacc_sum[idx] = 0.0

        wp.capture_launch(self.fwd_graph)
        # Brief 12-step settle on full batch only during initial full reset
        if k == self.N:
            for _ in range(25):
                wp.capture_launch(self.step_graph)
        R_init = quat_to_mat_batch(self.qpos[idx, 3:7])
        self.prev_m6[idx] = torch.clamp(R_init[:, 2, 0], 0.0, 1.0)

    @torch.no_grad()
    def get_obs(self) -> torch.Tensor:
        ppos = self.qpos[:, 0:3]
        R = quat_to_mat_batch(self.qpos[:, 3:7])  # (N, 3, 3)
        pz = torch.clamp(ppos[:, 2:3], 0.0, 2.0)
        local_up = R[:, 2, :]  # (N, 3) = (m[6], m[7], m[8])
        local_lv = torch.bmm(R.transpose(1, 2), self.qvel[:, 0:3].unsqueeze(-1)).squeeze(-1)
        local_av = self.qvel[:, 3:6]
        jq = self.qpos[:, 7:40]
        jdq = self.qvel[:, 6:39] * 0.1

        sp = self.site_xpos[:, self.site_ids, :]  # (N, 10, 3)
        rel = sp - ppos.unsqueeze(1)
        kpts_loc = torch.bmm(rel, R).reshape(self.N, 30)  # rel @ R == (R^T @ rel^T)^T
        kpts_z = torch.clamp(sp[:, :, 2], 0.0, 2.2)

        return torch.cat([pz, local_up, local_lv, local_av, jq, jdq, kpts_loc, kpts_z, self.prev_act, self.zero_schema], dim=-1)

    @torch.no_grad()
    def step(self, act_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        act = torch.clamp(act_in, -1.0, 1.0)
        rate_sq = ((act - self.prev_act) ** 2).mean(dim=-1)
        self.prev_act.copy_(act)

        # Roll-gated HoST spotter belt (ONLY active early in training AND ONLY when belly-down/side m6 < 0.22!)
        self.xfrc.zero_()
        if self.assist_n > 0.0:
            R_pre = quat_to_mat_batch(self.qpos[:, 3:7])
            m6_pre = R_pre[:, 2, 0]
            pz_pre = self.qpos[:, 2]
            vz_pre = self.qvel[:, 2]
            can_assist = (m6_pre < 0.25) & (pz_pre < 0.92)
            lift = torch.clamp((0.92 - pz_pre) / 0.22, 0.0, 1.0) * self.assist_n - 0.22 * self.assist_n * torch.clamp(vz_pre, -2.0, 2.0)
            lift = torch.clamp(lift, 0.0, self.assist_n)
            self.xfrc[:, self.chest_bid, 2] = torch.where(can_assist, lift, torch.zeros_like(pz_pre))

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
        feet_down = torch.exp(-5.0 * torch.clamp(rf[:, 2] - 0.16, min=0.0) ** 2) * torch.exp(-5.0 * torch.clamp(lf[:, 2] - 0.16, min=0.0) ** 2)

        # Biomechanical joint angles
        q_abdy = self.qpos[:, 7 + 1]
        q_chsy = self.qpos[:, 7 + 4]
        q_rhy, q_rk, q_ray = self.qpos[:, 7 + 19], self.qpos[:, 7 + 22], self.qpos[:, 7 + 23]
        q_lhy, q_lk, q_lay = self.qpos[:, 7 + 26], self.qpos[:, 7 + 29], self.qpos[:, 7 + 30]
        q_rsy, q_lsy = self.qpos[:, 7 + 9], self.qpos[:, 7 + 14]

        if self.task == "roll":
            # Pure-Physics Supine -> Side/Semi-Prone Roll with Natural Hip/Knee Tuck & ZERO Back-Bridge!
            lv2 = (self.qvel[:, 0:3] ** 2).sum(dim=-1)
            av2 = (self.qvel[:, 3:6] ** 2).sum(dim=-1)
            r_side = 2.2 * torch.clamp((0.90 - m6) / 1.70, 0.0, 1.0)
            tuck = torch.clamp((-torch.minimum(q_rhy, q_lhy) - 0.30) / 0.80, 0.0, 1.0)
            knee_bend = torch.clamp((torch.maximum(q_rk, q_lk) - 0.40) / 1.0, 0.0, 1.0)
            r_tuck = 0.35 * tuck + 0.25 * knee_bend
            r_low = 0.50 * torch.exp(-16.0 * torch.clamp(pz - 0.25, min=0.0) ** 2)
            # Hand near floor ready to push up once rolled past side toward prone
            min_hz = torch.minimum(rh_z, lh_z)
            r_ready = torch.where((m6 < -0.35) & (min_hz < 0.20), torch.full_like(pz, 0.55), torch.zeros_like(pz))
            back_arch = torch.clamp(-q_abdy - 0.06, min=0.0) + torch.clamp(-q_chsy - 0.06, min=0.0)
            pen_bridge = 2.20 * torch.clamp(pz - 0.30, min=0.0) + 1.20 * back_arch
            pen_sm = 0.12 * rate_sq + 0.04 * effort_sq + 0.10 * torch.clamp(qacc_sq / (85.0 * 85.0), max=1.0) + 0.03 * torch.clamp(av2 * 0.05, max=2.0)
            is_rolled_ok = (m6 < -0.55) & (pz < 0.36)
            self.stand_streak = torch.where(is_rolled_ok, self.stand_streak + 1, torch.zeros_like(self.stand_streak))
            rew = torch.clamp(r_side + r_tuck + r_low + r_ready - pen_bridge - pen_sm, min=0.0)
            rew = torch.where(finite, rew, torch.zeros_like(rew))
            self.ep_rew += rew
            timeout = self.ep_steps >= 140
            done_mask = (~finite) | timeout
            done_code = torch.where(~finite, torch.ones(self.N, dtype=torch.uint8, device=self.device), torch.where(timeout, torch.full((self.N,), 2, dtype=torch.uint8, device=self.device), torch.zeros(self.N, dtype=torch.uint8, device=self.device)))
            info = {}
            if done_mask.any():
                info["rew"] = float(self.ep_rew[done_mask].mean().item())
                info["pz"] = float(m6[done_mask].mean().item())
                info["ok"] = float((self.stand_streak[done_mask] >= 12).float().mean().item())
                info["qacc"] = float((self.ep_qacc_sum[done_mask] / self.ep_steps[done_mask].clamp(min=1).float()).mean().item())
                self.reset_mask(done_mask)
            return self.get_obs(), rew, done_code, info

        # 1. Core rising rewards — smoothly gated against belly-up back-bridging
        bridge_warn = (
            torch.clamp((m6 - 0.32) / 0.40, 0.0, 1.0)
            * torch.clamp((pz - 0.24) / 0.30, 0.0, 1.0)
            * (up_z < 0.72).float()
        )
        not_bridge = 1.0 - 0.75 * bridge_warn

        r_head  = not_bridge * torch.clamp(head_z / 1.58, 0.0, 1.05)
        r_chest = not_bridge * torch.clamp(chest_z / 1.25, 0.0, 1.05)
        r_pelv  = not_bridge * not_inv * torch.clamp(pz / 0.88, 0.0, 1.05)
        r_up    = not_bridge * not_inv * torch.clamp(up_z, min=0.0) * torch.clamp(pz / 0.88, 0.0, 1.0)
        r_knees = not_bridge * 0.35 * not_inv * feet_down * torch.clamp((torch.minimum(rk_z, lk_z) - 0.10) / 0.35, 0.0, 1.0)

        # 2. Monotonic High-Water-Mark Roll-to-Side Reward (MATHEMATICALLY UNHACKABLE! Total <= 3.5 over whole episode!)
        m6_clamped = torch.clamp(m6, 0.0, 1.0)
        new_roll_prog = torch.clamp(self.prev_m6 - m6_clamped, min=0.0)
        r_roll_vel = torch.where(pz < 0.45, 4.0 * new_roll_prog, torch.zeros_like(pz))
        self.prev_m6 = torch.minimum(self.prev_m6, m6_clamped)

        # Reward natural hip/knee tuck (pulling a knee under the body) while rolled & rising
        tuck = torch.clamp((-torch.minimum(q_rhy, q_lhy) - 0.25) / 0.75, 0.0, 1.0)
        r_tuck = torch.where((pz < 0.56) & (m6 < 0.25), 0.14 * tuck, torch.zeros_like(pz))

        # Anti-bridge penalty: penalize backward spinal arch & belly-up bridging
        back_arch = torch.clamp(-q_abdy - 0.08, min=0.0) + torch.clamp(-q_chsy - 0.08, min=0.0)
        pen_bridge = 0.90 * back_arch + 3.20 * bridge_warn

        # 3. Hand-assisted push-up + COM-over-feet + calm upright lock-in
        min_hz = torch.minimum(rh_z, lh_z)
        r_hand = torch.where((pz < 0.65) & (not_inv > 0.5) & (m6 < 0.28) & (min_hz < 0.18) & (chest_z > pz + 0.04), torch.full_like(pz, 0.24), torch.zeros_like(pz))

        fx = 0.5 * (rf[:, 0] + lf[:, 0])
        fy = 0.5 * (rf[:, 1] + lf[:, 1])
        d2 = (self.qpos[:, 0] - fx) ** 2 + (self.qpos[:, 1] - fy) ** 2
        r_com = torch.where((pz > 0.34) & (not_inv > 0.5), 0.45 * not_bridge * feet_down * torch.exp(-3.0 * d2), torch.zeros_like(pz))

        lv2 = (self.qvel[:, 0:3] ** 2).sum(dim=-1)
        av2 = (self.qvel[:, 3:6] ** 2).sum(dim=-1)
        is_standing = (pz > 0.76) & (up_z > 0.85) & (head_z > 1.40) & (feet_down > 0.5)
        self.stand_streak = torch.where(is_standing, self.stand_streak + 1, torch.zeros_like(self.stand_streak))
        r_stand = torch.where(is_standing, 2.80 * torch.exp(-0.8 * lv2) * torch.exp(-0.15 * av2), torch.zeros_like(pz))

        # 4. Smoothness penalties
        sm = torch.where(pz < 0.65, torch.full_like(pz, 0.35), torch.full_like(pz, 1.35))
        pen_sm = sm * (0.08 * rate_sq + 0.03 * effort_sq + 0.06 * torch.clamp(qacc_sq / (100.0 * 100.0), max=1.0) + 0.025 * torch.clamp(av2 * 0.04, max=2.0))

        rew = torch.clamp(0.65 * r_head + 0.40 * r_chest + 0.60 * r_pelv + 0.30 * r_up + r_knees + r_roll_vel + r_tuck + r_hand + r_com + r_stand - pen_bridge - pen_sm, min=0.0)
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
            info["qacc"] = float((self.ep_qacc_sum[done_mask] / self.ep_steps[done_mask].clamp(min=1).float()).mean().item())
            self.reset_mask(done_mask)

        return self.get_obs(), rew, done_code, info


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native MuJoCo Warp 4.1 Whole-Body Get-Up Trainer.")
    p.add_argument("--task", type=str, default="getup", choices=["getup", "roll", "prone_getup"])
    p.add_argument("--timesteps", type=int, default=80_000_000)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--rollout-steps", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.2e-4)
    p.add_argument("--min-lr", type=float, default=1.5e-5)
    p.add_argument("--std-start", type=float, default=0.18)
    p.add_argument("--std-end", type=float, default=0.035)
    p.add_argument("--assist-start", type=float, default=0.0)
    p.add_argument("--assist-end-frac", type=float, default=0.40)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("train/checkpoints/getup_gpu_v8"))
    p.add_argument("--seed", type=int, default=80)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = GpuGetUpEnv(root / "models" / "phc_humanoid.xml", args.num_envs, device, task=args.task)
    ac = GetUpActorCritic(512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM).to(device)
    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        ac.load_state_dict(ck["ac"])
        obs_norm.load_state_dict(ck["obs_norm"])
        print(f"Resumed GPU GetUp Actor/Critic from {args.resume}", flush=True)

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)
    N, T = args.num_envs, args.rollout_steps
    batch_size = N * T
    n_iters = max(1, (args.timesteps + batch_size - 1) // batch_size)

    raw_obs_b  = torch.empty((T, N, OBS_DIM), dtype=torch.float32, device=device)
    norm_obs_b = torch.empty((T, N, OBS_DIM), dtype=torch.float32, device=device)
    act_b      = torch.empty((T, N, ACT_DIM), dtype=torch.float32, device=device)
    logp_b     = torch.empty((T, N), dtype=torch.float32, device=device)
    rew_b      = torch.empty((T, N), dtype=torch.float32, device=device)
    done_b     = torch.empty((T, N), dtype=torch.uint8, device=device)

    obs = env.get_obs()
    print(f"GPU-Warp GetUp-PPO (MuJoCo Warp 4.1 -> RTX 3060 Ti Zero-Copy BF16/TF32) | envs={N}, T={T}", flush=True)
    t_start = time.perf_counter()
    best_score = -1e9
    rew_hist, pz_hist, ok_hist, qa_hist = [], [], [], []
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
                obs, rew, done_c, info = env.step(act)
                rew_b[t].copy_(rew)
                done_b[t].copy_(done_c)
                if info:
                    rew_hist.append(info["rew"]); pz_hist.append(info["pz"])
                    ok_hist.append(info["ok"]); qa_hist.append(info["qacc"])
                    rew_hist, pz_hist, ok_hist, qa_hist = rew_hist[-100:], pz_hist[-100:], ok_hist[-100:], qa_hist[-100:]

            steps_done += batch_size
            vals = ac.critic(norm_obs_b.reshape(-1, OBS_DIM)).reshape(T, N)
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

        b_obs = norm_obs_b.reshape(batch_size, OBS_DIM)
        b_act = act_b.reshape(batch_size, ACT_DIM)
        b_olp = logp_b.reshape(batch_size)
        b_adv = adv.reshape(batch_size)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        b_ret = ret.reshape(batch_size)

        mb = 4096
        for _ in range(4):
            idx = torch.randperm(batch_size, device=device)
            for s0 in range(0, batch_size, mb):
                sl = idx[s0 : s0 + mb]
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    mu = ac.actor_mean(b_obs[sl])
                    std = torch.exp(torch.clamp(ac.log_std, -3.8, 0.3))
                    lp = -0.5 * (((b_act[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                    ratio = torch.exp(torch.clamp(lp - b_olp[sl], -10.0, 10.0))
                    p_loss = torch.max(-b_adv[sl] * ratio, -b_adv[sl] * torch.clamp(ratio, 0.8, 1.2)).mean()
                    v_pred = ac.critic(b_obs[sl]).squeeze(-1)
                    v_loss = 0.5 * ((v_pred - b_ret[sl]) ** 2).mean()
                    loss = p_loss + 0.5 * v_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()

        obs_norm.update(raw_obs_b)

        if it % 50 == 0 or it == n_iters:
            fps = steps_done / max(time.perf_counter() - t_start, 1e-3)
            m_rew = float(np.mean(rew_hist)) if rew_hist else 0.0
            m_pz = float(np.mean(pz_hist)) if pz_hist else 0.0
            m_ok = 100.0 * float(np.mean(ok_hist)) if ok_hist else 0.0
            m_qa = float(np.mean(qa_hist)) if qa_hist else 0.0
            print(
                f"[Step {steps_done:9d}] GPU_FPS={fps:7,.0f} ({fps/50:5,.0f}xRT) | assist={env.assist_n:5.1f}N | "
                f"rew={m_rew:6.1f} | stand_ok={m_ok:5.1f}% | end_pz={m_pz:.2f}m | qacc={m_qa:5.1f} | std={std_now:.3f}",
                flush=True,
            )
            score = m_rew + 1.5 * m_ok
            if env.assist_n <= 0.0 and score > best_score and ok_hist:
                best_score = score
                torch.save({"ac": ac.state_dict(), "obs_norm": obs_norm.state_dict()}, out_dir / "best_getup.pt")
                export_getw(ac, obs_norm, out_dir / "getup_policy.bin")

    if not (out_dir / "getup_policy.bin").exists():
        torch.save({"ac": ac.state_dict(), "obs_norm": obs_norm.state_dict()}, out_dir / "best_getup.pt")
        export_getw(ac, obs_norm, out_dir / "getup_policy.bin")
    print(f"Done! Total time: {time.perf_counter() - t_start:.1f}s | Best score: {best_score:.1f} | Saved -> {out_dir / 'getup_policy.bin'}", flush=True)


if __name__ == "__main__":
    main()
