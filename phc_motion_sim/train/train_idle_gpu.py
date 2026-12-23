"""GPU-Native IDLE_LOOK_AROUND & WANDER_SLOW Policy Trainer (MuJoCo Warp 4.1 + RTX 3060 Ti).

Warm-starts directly from the verified AMP champion (`amp_auto_r84_eq/amp_policy.bin`) and trains
the EXACT same 149D -> 512 -> 512 -> 33 AMPW architecture for:
  1. IDLE_LOOK_AROUND (60% of envs): Quiet standing (v_xy ~ 0), both feet firmly planted,
     tall upright relaxed posture, smooth neck gaze look-around following `goal_yaw` (+/- 70 deg)
     without stepping/shuffling!
  2. WANDER_SLOW (40% of envs): Relaxed slow stroll (0.60 - 0.90 m/s) with straight knees,
     relaxed elbows, and smooth gentle steering (SOCIAL_AVOIDANCE ready).

Exports a 100% standard AMPW binary compatible with both PC MuJoCo viewers and PHYSHUMAN Android.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch
import warp as wp

from eval_amp import load_ampw
from train_amp import ACT_DIM, OBS_DIM, AmpActorCritic, RunningNorm, export_ampw
from train_amp_gpu import GpuAmpEnv, PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch


class IdleGpuEnv(GpuAmpEnv):
    """Overrides goal sampling & step reward for IDLE_LOOK_AROUND + WANDER_SLOW."""

    @torch.no_grad()
    def _sample_goals(self, idx: torch.Tensor, initial: bool = False) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        cyaw = torch.atan2(sh, ch)
        # 60% IDLE_LOOK_AROUND (speed = 0, look left/right +/- 65 deg)
        # 40% WANDER_SLOW (speed = 0.60..0.90 m/s)
        u = torch.rand(k, device=self.device)
        is_idle = u < 0.60
        spd = torch.zeros(k, device=self.device)
        spd[~is_idle] = 0.60 + 0.30 * torch.rand(int((~is_idle).sum()), device=self.device)
        self.target_speed[idx] = spd

        yaw_off = torch.where(
            is_idle,
            (torch.rand(k, device=self.device) * 2.26 - 1.13),  # +/- 65 deg head gaze look-around
            (torch.rand(k, device=self.device) * 1.60 - 0.80),  # gentle slow-walk steering
        )
        self.target_yaw[idx] = cyaw + yaw_off
        self.steps_to_retarget[idx] = torch.randint(75, 160, (k,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return
        # Initialize IDLE_LOOK_AROUND envs near clean quiet standing (zero horizontal velocity!)
        is_idle = self.target_speed[idx] < 0.05
        i_idx = idx[is_idle]
        if i_idx.numel() > 0:
            self.qpos[i_idx, 2] = 0.94
            self.qpos[i_idx, 3] = 1.0
            self.qpos[i_idx, 4:7] = 0.0
            self.qpos[i_idx, 7:40] = 0.0
            self.qvel[i_idx] = 0.0
            self.prev_act[i_idx] = 0.0
            self.filt_act[i_idx] = 0.0
            self.ctrl[i_idx] = 0.0
            wp.capture_launch(self.fwd_graph)
            self.prev_rf[i_idx] = self.site_xpos[i_idx, self.site_ids[7]]
            self.prev_lf[i_idx] = self.site_xpos[i_idx, self.site_ids[9]]

    @torch.no_grad()
    def step_idle(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        act = torch.clamp(actions, -1.0, 1.0)
        self.prev_act = act.clone()

        for _ in range(PHYSICS_SUBSTEPS):
            self.filt_act = self.filt_act + 0.125 * (act - self.filt_act)
            self.ctrl = self.filt_act * self.act_scale
            wp.capture_launch(self.step_graph)

        ppos = self.qpos[:, 0:3]
        pquat = self.qpos[:, 3:7]
        R = quat_to_mat_batch(pquat)
        up_z = R[:, 2, 2]
        pz = ppos[:, 2]
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1])
        vz = self.qvel[:, 2]

        ch, sh = extract_heading_batch(pquat)
        cur_yaw = torch.atan2(sh, ch)
        dyaw = torch.atan2(torch.sin(self.target_yaw - cur_yaw), torch.cos(self.target_yaw - cur_yaw))

        sp = self.site_xpos[:, self.site_ids, :]
        rf = sp[:, 7, :]
        lf = sp[:, 9, :]
        foot_sep = torch.hypot(rf[:, 0] - lf[:, 0], rf[:, 1] - lf[:, 1])
        rf_spd = torch.hypot(rf[:, 0] - self.prev_rf[:, 0], rf[:, 1] - self.prev_rf[:, 1]) / 0.02
        lf_spd = torch.hypot(lf[:, 0] - self.prev_lf[:, 0], lf[:, 1] - self.prev_lf[:, 1]) / 0.02
        self.prev_rf = rf.clone()
        self.prev_lf = lf.clone()

        # Neck yaw joint is index 6 (abdomen 0..2, chest 3..5, neck_z=6, neck_y=7, neck_x=8)
        neck_z = self.qpos[:, 7 + 6]
        neck_y = self.qpos[:, 7 + 7]
        neck_x = self.qpos[:, 7 + 8]
        r_elbow = self.qpos[:, 7 + 12]
        l_elbow = self.qpos[:, 7 + 17]
        r_knee = self.qpos[:, 7 + 22]
        l_knee = self.qpos[:, 7 + 29]

        is_idle = self.target_speed < 0.05

        # Common upright & tall posture reward
        r_upright = torch.exp(-4.5 * torch.clamp(1.0 - up_z, min=0.0))
        r_height = torch.exp(-16.0 * (pz - 0.92).pow(2))
        r_calm_qacc = torch.exp(-0.0025 * self.qacc[:, 6:39].pow(2).mean(dim=-1))
        eff = (self.act_force.abs() / self.max_force.unsqueeze(0)).mean(dim=-1)
        r_effort = torch.exp(-3.0 * eff)

        # IDLE_LOOK_AROUND reward: multi-scale non-saturating gradients (never dead-zones!)
        r_still = (0.5 * torch.exp(-1.5 * vxy.pow(2)) + 0.5 * torch.exp(-14.0 * vxy.pow(2))) * torch.exp(-4.0 * vz.pow(2))
        r_planted = torch.exp(-1.8 * (rf_spd.pow(2) + lf_spd.pow(2))) * torch.exp(-8.0 * (rf[:, 2].clamp(min=0.0) + lf[:, 2].clamp(min=0.0)))
        r_stance = torch.exp(-12.0 * (foot_sep - 0.22).pow(2))
        gaze_err = neck_z - torch.clamp(dyaw, -1.05, 1.05)
        r_gaze = (0.5 * torch.exp(-1.2 * gaze_err.pow(2)) + 0.5 * torch.exp(-9.0 * gaze_err.pow(2))) * torch.exp(-4.0 * (neck_y.pow(2) + neck_x.pow(2)))
        r_idle = 0.30 * r_still + 0.22 * r_planted + 0.12 * r_stance + 0.24 * r_gaze + 0.12 * r_upright

        # WANDER_SLOW reward: smooth slow speed tracking + straight knees + relaxed elbows!
        spd_err = (vxy - self.target_speed).abs()
        r_spd = torch.exp(-6.0 * spd_err.pow(2))
        r_dir = torch.exp(-3.0 * dyaw.pow(2))
        r_elbow_rel = torch.exp(-2.5 * (r_elbow.abs() + l_elbow.abs() - 0.55).clamp(min=0.0).pow(2))
        r_knee_ext = torch.exp(-3.0 * torch.clamp(0.35 - torch.minimum(r_knee, l_knee), min=0.0).pow(2))
        r_walk = 0.36 * r_spd + 0.22 * r_dir + 0.18 * r_upright + 0.12 * r_elbow_rel + 0.12 * r_knee_ext

        rew = torch.where(is_idle, r_idle, r_walk) * 0.72 + 0.10 * r_height + 0.10 * r_calm_qacc + 0.08 * r_effort

        # Retarget look-around / slow-walk goals periodically
        self.steps_to_retarget -= 1
        rt_mask = self.steps_to_retarget <= 0
        if rt_mask.any():
            self._sample_goals(torch.nonzero(rt_mask, as_tuple=False).squeeze(-1), initial=False)

        self.ep_steps += 1
        fell = (up_z < 0.45) | (pz < 0.50) | (~torch.isfinite(pz))
        timeout = self.ep_steps >= 400
        done = fell | timeout

        stats = {
            "idle_vxy": float(vxy[is_idle].mean().item()) if is_idle.any() else 0.0,
            "idle_gaze_err": float(gaze_err[is_idle].abs().mean().item()) if is_idle.any() else 0.0,
            "walk_spd_err": float(spd_err[~is_idle].mean().item()) if (~is_idle).any() else 0.0,
            "fall_rate": float(fell.float().mean().item()),
        }
        return rew, done, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=2048)
    ap.add_argument("--total-steps", type=int, default=16_000_000)
    ap.add_argument("--rollout-steps", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"
    clips_bin = root / "data" / "phc_clips.bin"

    env = IdleGpuEnv(xml_path, clips_bin, args.nworld, device)
    model = AmpActorCritic().to(device)
    obs_norm = RunningNorm(OBS_DIM, device=device)

    # Warm-start from verified AMP champion
    pol = load_ampw(args.init_bin)
    with torch.no_grad():
        model.actor_fc0.weight.copy_(torch.from_numpy(pol["w0"]).to(device))
        model.actor_fc0.bias.copy_(torch.from_numpy(pol["b0"]).to(device))
        model.actor_fc1.weight.copy_(torch.from_numpy(pol["w1"]).to(device))
        model.actor_fc1.bias.copy_(torch.from_numpy(pol["b1"]).to(device))
        model.actor_out.weight.copy_(torch.from_numpy(pol["w2"]).to(device))
        model.actor_out.bias.copy_(torch.from_numpy(pol["b2"]).to(device))
        model.log_std.fill_(-1.6)
        obs_norm.mean.copy_(torch.from_numpy(pol["obs_mean"]).to(device))
        inv = torch.from_numpy(pol["obs_inv_std"]).to(device).clamp(min=1e-4)
        obs_norm.var.copy_((1.0 / inv).pow(2))
        obs_norm.count = 1e6

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    all_idx = torch.ones(args.nworld, dtype=torch.bool, device=device)
    env.reset_mask(all_idx)

    T = args.rollout_steps
    N = args.nworld
    total_iters = max(1, args.total_steps // (T * N))
    t0 = time.perf_counter()
    print(f"=== IDLE_LOOK_AROUND + WANDER_SLOW GPU Trainer ({args.total_steps/1e6:.1f}M steps, {total_iters} iters) ===", flush=True)

    for it in range(1, total_iters + 1):
        obs_buf = torch.zeros((T, N, OBS_DIM), device=device)
        act_buf = torch.zeros((T, N, ACT_DIM), device=device)
        logp_buf = torch.zeros((T, N), device=device)
        val_buf = torch.zeros((T, N), device=device)
        rew_buf = torch.zeros((T, N), device=device)
        done_buf = torch.zeros((T, N), device=device)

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

            rew, done, stats = env.step_idle(act)
            last_stats = stats
            obs_buf[t] = obs_n
            act_buf[t] = act
            logp_buf[t] = logp
            val_buf[t] = val
            rew_buf[t] = rew
            done_buf[t] = done.float()
            if done.any():
                env.reset_mask(done)

        with torch.no_grad():
            next_obs, _ = env.get_obs_and_amp()
            next_val = model.critic(obs_norm.normalize(next_obs)).squeeze(-1)
            adv = torch.zeros((T, N), device=device)
            gae = torch.zeros(N, device=device)
            gamma, lam = 0.99, 0.95
            for t in reversed(range(T)):
                nv = next_val if t == T - 1 else val_buf[t + 1]
                mask = 1.0 - done_buf[t]
                delta = rew_buf[t] + gamma * nv * mask - val_buf[t]
                gae = delta + gamma * lam * mask * gae
                adv[t] = gae
            ret = adv + val_buf
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        B = T * N
        fo, fa, fl, fadv, fret = (
            obs_buf.reshape(B, OBS_DIM), act_buf.reshape(B, ACT_DIM),
            logp_buf.reshape(B), adv.reshape(B), ret.reshape(B),
        )
        mb = B // 4
        perm = torch.randperm(B, device=device)
        for _ in range(4):
            for s in range(0, B, mb):
                idx = perm[s:s + mb]
                mean = model.actor_mean(fo[idx])
                std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                dist = torch.distributions.Normal(mean, std)
                new_lp = dist.log_prob(fa[idx]).sum(dim=-1)
                ratio = torch.exp(torch.clamp(new_lp - fl[idx], -5.0, 5.0))
                s1 = ratio * fadv[idx]
                s2 = torch.clamp(ratio, 0.8, 1.2) * fadv[idx]
                p_loss = -torch.minimum(s1, s2).mean()
                v_loss = (model.critic(fo[idx]).squeeze(-1) - fret[idx]).pow(2).mean()
                ent = dist.entropy().sum(dim=-1).mean()
                loss = p_loss + 0.5 * v_loss - 0.002 * ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

        if it % 20 == 0 or it == total_iters:
            steps_done = it * T * N
            el = time.perf_counter() - t0
            print(
                f"[IDLE {it:4d}/{total_iters}] {steps_done/1e6:5.1f}M ({el/60:4.1f}m) "
                f"rew={rew_buf.mean().item():.3f} idle_v={last_stats['idle_vxy']:.3f}m/s "
                f"gaze_err={np.degrees(last_stats['idle_gaze_err']):.1f}d "
                f"walk_err={last_stats['walk_spd_err']:.3f} fall={last_stats['fall_rate']*100:.2f}%",
                flush=True,
            )

    out_bin = args.out_dir / "idle_policy.bin"
    export_ampw(model, obs_norm, out_bin)
    print(f"=== EXPORTED IDLE_LOOK_AROUND POLICY -> {out_bin} ===", flush=True)


if __name__ == "__main__":
    main()
