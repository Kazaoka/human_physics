"""Dedicated Stage-2 -> Stage-4 Stand-Up Specialist Trainer (100% Pure MuJoCo Physics, 0.0N Eval).

Starts every episode in a knee-tucked, single-foot-planted Stage-2 crouch/half-kneel state
(from Stage-1 policy handoffs + Real Human CMU Stage-2 states in stage2_handoff_bank.npy)
and learns a calm, rock-solid, zero-compass stand-up across all 5 body morphologies (DR).

Allows natural forward torso lean over the planted foot (no false hip_first penalty!) so the
humanoid shifts COM smoothly over the planted foot and extends the knee cleanly to upright stance.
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

from train_getup import RunningNorm
from train_getup_goal_gpu import GoalGetUpActorCritic, OBS_DIM_GOAL, export_goal_getw
from train_getup_gpu import (
    ACT_DIM,
    ACT_SCALE_NP,
    KEYPOINT_SITES,
    MUSCLE_ALPHA,
    PHYSICS_SUBSTEPS,
    quat_to_mat_batch,
)


class GpuStage2StandEnv:
    def __init__(self, xml_path: Path, bank_path: Path, nworld: int, device: torch.device) -> None:
        self.N = int(nworld)
        self.device = device
        wp.init()
        self.mjm = mujoco.MjModel.from_xml_path(str(xml_path))
        self.mjd = mujoco.MjData(self.mjm)
        self.mjd.qpos[2] = 0.55
        mujoco.mj_forward(self.mjm, self.mjd)

        self.site_ids = torch.tensor(
            [mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES],
            dtype=torch.long, device=device,
        )
        self.chest_bid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "chest")
        self.rf_bid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
        self.lf_bid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
        self.rf_sid = int(self.site_ids[7].item())
        self.lf_sid = int(self.site_ids[9].item())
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

        self.bank = torch.from_numpy(np.load(bank_path).astype(np.float32)).to(device)
        print(f"Loaded Stage-2 handoff bank: {self.bank.shape[0]} states from {bank_path}", flush=True)

        self.prev_act = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.prev2_act = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.filt_act = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.prev_rf = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.prev_lf = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.goal_dir_w = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.ep_steps = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.stand_streak = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.ep_rew = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.str_scale = torch.ones((self.N, 1), dtype=torch.float32, device=device)
        self.extra_mass_n = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.zero_schema = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.zero_pad5 = torch.zeros((self.N, 5), dtype=torch.float32, device=device)
        self.assist_n = 0.0
        self.use_dr = True

        self.reset_mask(torch.ones(self.N, dtype=torch.bool, device=device))

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return
        k = int(idx.numel())
        pick = torch.randint(0, self.bank.shape[0], (k,), device=self.device)
        q0 = self.bank[pick].clone()
        q0[:, 7:40] += (torch.rand((k, 33), device=self.device) * 2.0 - 1.0) * 0.08
        self.qpos[idx] = q0
        self.qvel[idx] = (torch.rand((k, 39), device=self.device) * 2.0 - 1.0) * 0.15
        self.ctrl[idx] = q0[:, 7:40]
        self.xfrc[idx] = 0.0
        a0 = torch.clamp(q0[:, 7:40] / self.act_scale, -1.0, 1.0)
        self.prev_act[idx] = a0
        self.prev2_act[idx] = a0
        self.filt_act[idx] = a0
        self.ep_steps[idx] = 0
        self.stand_streak[idx] = 0
        self.ep_rew[idx] = 0.0
        gy = (torch.rand(k, device=self.device) * 2.0 - 1.0) * np.pi
        self.goal_dir_w[idx, 0] = torch.cos(gy)
        self.goal_dir_w[idx, 1] = torch.sin(gy)
        self.goal_dir_w[idx, 2] = 0.0
        if self.use_dr:
            self.str_scale[idx, 0] = 0.68 + 0.50 * torch.rand(k, device=self.device)
            self.extra_mass_n[idx] = torch.where(
                torch.rand(k, device=self.device) < 0.45,
                135.0 * torch.rand(k, device=self.device),
                torch.zeros(k, device=self.device),
            )
        else:
            self.str_scale[idx, 0] = 1.0
            self.extra_mass_n[idx] = 0.0
        wp.capture_launch(self.fwd_graph)
        self.prev_rf[idx] = self.site_xpos[idx, self.rf_sid]
        self.prev_lf[idx] = self.site_xpos[idx, self.lf_sid]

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

        if self.assist_n > 0.0:
            pz_now = self.qpos[:, 2]
            ramp = torch.clamp((0.86 - pz_now) / 0.35, 0.0, 1.0)
            self.xfrc[:, self.chest_bid, 2] = self.assist_n * ramp
        else:
            self.xfrc[:, self.chest_bid, 2] = 0.0
        self.xfrc[:, 1, 2] = -self.extra_mass_n

        for _ in range(PHYSICS_SUBSTEPS):
            self.filt_act.add_(MUSCLE_ALPHA * (act - self.filt_act))
            self.ctrl.copy_(self.filt_act * self.act_scale * self.str_scale)
            wp.capture_launch(self.step_graph)

        self.ep_steps += 1
        pz = self.qpos[:, 2]
        finite = torch.isfinite(pz) & torch.isfinite(self.qvel).all(dim=-1)
        R = quat_to_mat_batch(self.qpos[:, 3:7])
        up_z = R[:, 2, 2]
        sp = self.site_xpos[:, self.site_ids, :]
        head_z = sp[:, 0, 2]
        rf, lf = sp[:, 7], sp[:, 9]
        q_rk, q_lk = self.qpos[:, 7 + 22], self.qpos[:, 7 + 29]
        max_knee = torch.maximum(q_rk, q_lk)

        # Plantar 3-point sole flatness
        R_rf = quat_to_mat_batch(self.xquat[:, self.rf_bid])
        R_lf = quat_to_mat_batch(self.xquat[:, self.lf_bid])
        rf_flat, lf_flat = R_rf[:, 2, 2], R_lf[:, 2, 2]
        r_down = (rf[:, 2] < 0.075).float()
        l_down = (lf[:, 2] < 0.075).float()
        sole_ok = 0.5 * (
            r_down * torch.clamp((rf_flat - 0.78) / 0.20, 0.0, 1.0)
            + l_down * torch.clamp((lf_flat - 0.78) / 0.20, 0.0, 1.0)
        )

        # Foot slip & COM over feet
        slip2 = (
            r_down * (((rf[:, 0] - self.prev_rf[:, 0]) * 50.0) ** 2 + ((rf[:, 1] - self.prev_rf[:, 1]) * 50.0) ** 2)
            + l_down * (((lf[:, 0] - self.prev_lf[:, 0]) * 50.0) ** 2 + ((lf[:, 1] - self.prev_lf[:, 1]) * 50.0) ** 2)
        )
        self.prev_rf.copy_(rf)
        self.prev_lf.copy_(lf)
        d_rf_xy = torch.hypot(rf[:, 0] - self.qpos[:, 0], rf[:, 1] - self.qpos[:, 1])
        d_lf_xy = torch.hypot(lf[:, 0] - self.qpos[:, 0], lf[:, 1] - self.qpos[:, 1])
        min_f_xy = torch.minimum(d_rf_xy, d_lf_xy)
        fx, fy = 0.5 * (rf[:, 0] + lf[:, 0]), 0.5 * (rf[:, 1] + lf[:, 1])
        com_d2 = (self.qpos[:, 0] - fx) ** 2 + (self.qpos[:, 1] - fy) ** 2

        lv2 = (self.qvel[:, 0:3] ** 2).sum(dim=-1)
        av2 = (self.qvel[:, 3:6] ** 2).sum(dim=-1)
        qacc_rms = torch.sqrt((self.qacc[:, 6:39] ** 2).mean(dim=-1) + 1e-6)

        is_standing = (pz > 0.78) & (up_z > 0.85) & (head_z > 1.42)
        is_tall = (pz > 0.84) & (up_z > 0.92) & (head_z > 1.50) & (rf_flat > 0.88) & (lf_flat > 0.88) & (rf[:, 2] < 0.055) & (lf[:, 2] < 0.055)
        self.stand_streak = torch.where(is_standing, self.stand_streak + 1, torch.zeros_like(self.stand_streak))

        # Clean, natural Stage 2 -> 4 reward (allows forward torso lean while pushing up!)
        r_pz = 2.2 * torch.clamp((pz - 0.35) / 0.55, 0.0, 1.05)
        r_up = 1.4 * torch.clamp(up_z, 0.0, 1.0) * torch.clamp((pz - 0.40) / 0.45, 0.0, 1.0)
        r_com = 1.2 * torch.exp(-4.0 * com_d2) * (0.5 * (r_down + l_down))
        r_sole = 1.6 * sole_ok
        r_stand = (
            torch.where(is_standing, 3.0 * torch.exp(-0.8 * lv2) * torch.exp(-0.2 * av2), torch.zeros_like(pz))
            + torch.where(is_tall, 2.5 * torch.exp(-1.2 * lv2) * torch.exp(-0.25 * av2), torch.zeros_like(pz))
        )

        # Anti-compass & anti-slip while rising (0.38..0.70m)
        lift_m = ((pz >= 0.38) & (pz <= 0.70)).float()
        pen_comp = lift_m * (
            1.8 * torch.clamp((0.78 - max_knee) / 0.50, 0.0, 1.0)
            + 2.0 * torch.clamp((min_f_xy - 0.40) / 0.25, 0.0, 1.0)
        )
        pen_slip = 1.2 * torch.clamp(slip2, max=4.0)
        pen_sm = 0.65 * rate_sq + 0.90 * jerk_sq + 0.25 * torch.clamp((qacc_rms - 30.0) / 60.0, 0.0, 3.0)

        rew = torch.clamp(r_pz + r_up + r_com + r_sole + r_stand - pen_comp - pen_slip - pen_sm, min=0.0)
        rew = torch.where(finite, rew, torch.zeros_like(rew))
        self.ep_rew += rew

        fell = (pz < 0.25) & (self.ep_steps > 10)
        timeout = self.ep_steps >= 220
        done_mask = (~finite) | fell | timeout
        done_code = torch.where(
            (~finite) | fell,
            torch.ones(self.N, dtype=torch.uint8, device=self.device),
            torch.where(timeout, torch.full((self.N,), 2, dtype=torch.uint8, device=self.device), torch.zeros(self.N, dtype=torch.uint8, device=self.device)),
        )
        info = {}
        if done_mask.any():
            info["rew"] = float(self.ep_rew[done_mask].mean().item())
            info["pz"] = float(pz[done_mask].mean().item())
            info["ok"] = float((self.stand_streak[done_mask] >= 20).float().mean().item())
            self.reset_mask(done_mask)
        return self.get_obs(), rew, done_code, info


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--timesteps", type=int, default=30_000_000)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--assist-start", type=float, default=550.0)
    p.add_argument("--assist-end-frac", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=1201)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = GpuStage2StandEnv(root / "models" / "phc_humanoid.xml", args.bank, args.num_envs, device)
    ac = GoalGetUpActorCritic(OBS_DIM_GOAL, 512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM_GOAL).to(device)
    opt = torch.optim.Adam(ac.parameters(), lr=2.5e-4, eps=1e-5, fused=True)

    N, T = args.num_envs, 16
    batch_size = N * T
    n_iters = max(1, (args.timesteps + batch_size - 1) // batch_size)
    raw_obs_b = torch.empty((T, N, OBS_DIM_GOAL), dtype=torch.float32, device=device)
    norm_obs_b = torch.empty((T, N, OBS_DIM_GOAL), dtype=torch.float32, device=device)
    act_b = torch.empty((T, N, ACT_DIM), dtype=torch.float32, device=device)
    logp_b = torch.empty((T, N), dtype=torch.float32, device=device)
    rew_b = torch.empty((T, N), dtype=torch.float32, device=device)
    done_b = torch.empty((T, N), dtype=torch.uint8, device=device)

    obs = env.get_obs()
    t0 = time.perf_counter()
    rew_h, pz_h, ok_h = [], [], []
    best_ok = -1.0
    steps_done = 0

    for it in range(1, n_iters + 1):
        frac = (it - 1) / max(n_iters - 1, 1)
        lr_now = 2.0e-5 + 0.5 * (2.5e-4 - 2.0e-5) * (1.0 + np.cos(np.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        std_now = 0.05 + 0.5 * (0.24 - 0.05) * (1.0 + np.cos(np.pi * frac))
        env.assist_n = float(args.assist_start * (1.0 - frac / args.assist_end_frac)) if frac < args.assist_end_frac else 0.0

        with torch.no_grad():
            ac.log_std.fill_(float(np.log(std_now)))
            std_vec = torch.exp(torch.clamp(ac.log_std, -3.2, 0.3))
            logp_const = -ACT_DIM * 0.9189385332 - float(torch.clamp(ac.log_std, -3.2, 0.3).sum().item())
            for t in range(T):
                raw_obs_b[t].copy_(obs)
                nobs = obs_norm.normalize(obs)
                norm_obs_b[t].copy_(nobs)
                mu = ac.actor_mean(nobs)
                eps = torch.randn_like(mu)
                act = mu + std_vec * eps
                act_b[t].copy_(act)
                logp_b[t].copy_(-0.5 * (eps ** 2).sum(dim=-1) + logp_const)
                obs, rew, done, info = env.step(act)
                rew_b[t].copy_(rew)
                done_b[t].copy_(done)
                if info:
                    rew_h.append(info["rew"]); pz_h.append(info["pz"]); ok_h.append(info["ok"])
                    if len(rew_h) > 40:
                        rew_h.pop(0); pz_h.pop(0); ok_h.pop(0)
            steps_done += batch_size
            vals = ac.critic(norm_obs_b.reshape(batch_size, OBS_DIM_GOAL)).reshape(T, N)
            next_v = ac.critic(obs_norm.normalize(obs)).squeeze(-1)
            adv = torch.empty((T, N), dtype=torch.float32, device=device)
            last_gae = torch.zeros(N, dtype=torch.float32, device=device)
            for t in reversed(range(T)):
                nv = next_v if t == T - 1 else vals[t + 1]
                not_crash = (done_b[t] != 1).float()
                not_done = (done_b[t] == 0).float()
                delta = rew_b[t] + 0.99 * nv * not_crash - vals[t]
                last_gae = delta + 0.99 * 0.95 * not_done * last_gae
                adv[t] = last_gae
            ret = adv + vals

        b_obs = norm_obs_b.reshape(batch_size, OBS_DIM_GOAL)
        b_act = act_b.reshape(batch_size, ACT_DIM)
        b_olp = logp_b.reshape(batch_size)
        b_adv = (adv.reshape(batch_size) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(batch_size)
        for _ in range(4):
            idx = torch.randperm(batch_size, device=device)
            for s0 in range(0, batch_size, 4096):
                sl = idx[s0 : s0 + 4096]
                ob_sl = b_obs[sl]
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    mu = ac.actor_mean(ob_sl).float()
                    mu_p = ac.actor_mean(ob_sl + 0.03 * torch.randn_like(ob_sl)).float()
                    vp = ac.critic(ob_sl).squeeze(-1).float()
                std = torch.exp(torch.clamp(ac.log_std, -3.2, 0.3))
                lp = -0.5 * (((b_act[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                ratio = torch.exp(torch.clamp(lp - b_olp[sl], -10.0, 10.0))
                p_loss = torch.max(-b_adv[sl] * ratio, -b_adv[sl] * torch.clamp(ratio, 0.8, 1.2)).mean()
                v_loss = 0.5 * ((vp - b_ret[sl]) ** 2).mean()
                l2c2 = ((mu_p - mu) ** 2).mean()
                loss = p_loss + 0.5 * v_loss + 0.25 * l2c2
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()
        obs_norm.update(raw_obs_b)

        if it % 50 == 0 or it == n_iters:
            fps = steps_done / max(time.perf_counter() - t0, 1e-3)
            m_ok = 100.0 * float(np.mean(ok_h)) if ok_h else 0.0
            m_pz = float(np.mean(pz_h)) if pz_h else 0.0
            m_rew = float(np.mean(rew_h)) if rew_h else 0.0
            print(f"[Step {steps_done:8d}] FPS={fps:6,.0f} | assist={env.assist_n:5.1f}N | rew={m_rew:6.1f} | stand_ok={m_ok:5.1f}% | end_pz={m_pz:.2f}m", flush=True)
            if env.assist_n <= 0.0 and m_ok >= best_ok:
                best_ok = m_ok
                export_goal_getw(ac, obs_norm, out_dir / "getup_policy.bin")
                torch.save({"ac": ac.state_dict(), "obs_norm": obs_norm.state_dict()}, out_dir / "best_stage2.pt")
    export_goal_getw(ac, obs_norm, out_dir / "latest_policy.bin")
    print(f"Done Stage-2 Stand Specialist! Time: {time.perf_counter()-t0:.1f}s | best_ok={best_ok:.1f}%", flush=True)


if __name__ == "__main__":
    main()
