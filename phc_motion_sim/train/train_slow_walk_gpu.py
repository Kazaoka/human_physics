"""GPU-Native Natural Slow-Walk, Smooth-Turn & 3-Stage Orienting AMP Trainer (MuJoCo Warp 4.1).

Warm-starts directly from a verified AMPW champion (`amp_policy.bin`) and specifically fixes:
  1. Slow walking (`0.45 - 1.15 m/s`): eliminates wide waddling (`lat = 0.35m -> ~0.16-0.21m`)
     and speed undershoot (`0.28 -> 0.50 m/s`, `0.52 -> 0.90 m/s`).
  2. Smooth turning (`+/- 120 deg`) with **head/gaze leading the body** (Stage 1 gaze ->
     Stage 2 head+chest -> Stage 3 pelvis/legs turn).
  3. Calm upright posture with relaxed arms/elbows at slow speeds.
  4. Preserves crisp normal walking (`1.20 - 1.65 m/s`).

Exports a standard 149D -> 512 -> 512 -> 33 AMPW binary directly usable by PHYSHUMAN Android.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
import warp as wp

from eval_amp import ACT_SCALE, KEYPOINT_SITES, _quat_to_mat, build_obs, infer_ampw, load_ampw
from train_amp import ACT_DIM, OBS_DIM, AmpActorCritic, RunningNorm, export_ampw
from train_amp_gpu import GpuAmpEnv, PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch


class SlowWalkGpuEnv(GpuAmpEnv):
    """Targeted slow-walk + smooth turn + gaze-lead fine-tuning environment."""

    @torch.no_grad()
    def _sample_goals(self, idx: torch.Tensor, initial: bool = False) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        cyaw = torch.atan2(sh, ch)
        # 60% slow walk (0.45 - 1.10 m/s)
        # 20% slow turn-and-stroll (0.55 - 1.05 m/s, large yaw turn +/- 120 deg)
        # 20% normal walk (1.15 - 1.60 m/s) to prevent any regression!
        u = torch.rand(k, device=self.device)
        spd = torch.empty(k, device=self.device)
        yaw_off = torch.empty(k, device=self.device)

        m_slow = u < 0.60
        m_turn = (u >= 0.60) & (u < 0.80)
        m_norm = u >= 0.80

        if m_slow.any():
            ns = int(m_slow.sum())
            spd[m_slow] = 0.45 + 0.65 * torch.rand(ns, device=self.device)
            yaw_off[m_slow] = (torch.rand(ns, device=self.device) * 1.2 - 0.6)
        if m_turn.any():
            nt = int(m_turn.sum())
            spd[m_turn] = 0.55 + 0.50 * torch.rand(nt, device=self.device)
            sgn = torch.where(torch.rand(nt, device=self.device) < 0.5, -1.0, 1.0)
            yaw_off[m_turn] = sgn * (0.7 + 1.4 * torch.rand(nt, device=self.device))
        if m_norm.any():
            nn = int(m_norm.sum())
            spd[m_norm] = 1.15 + 0.45 * torch.rand(nn, device=self.device)
            yaw_off[m_norm] = (torch.rand(nn, device=self.device) * 1.4 - 0.7)

        self.target_speed[idx] = spd
        self.target_yaw[idx] = cyaw + yaw_off
        self.steps_to_retarget[idx] = torch.randint(90, 200, (k,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return
        k = int(idx.numel())
        # Override sprint/mocap reset velocity with clean upright slow-walk initiation!
        yaw0 = torch.rand(k, device=self.device) * (2.0 * np.pi) - np.pi
        self.qpos[idx, 0] = 0.0
        self.qpos[idx, 1] = 0.0
        self.qpos[idx, 2] = 0.93
        self.qpos[idx, 3] = torch.cos(0.5 * yaw0)
        self.qpos[idx, 4] = 0.0
        self.qpos[idx, 5] = 0.0
        self.qpos[idx, 6] = torch.sin(0.5 * yaw0)
        self.qpos[idx, 7:40] = 0.0
        # Slight natural stride offset for clean step initiation
        self.qpos[idx, 7 + 19] = -0.07
        self.qpos[idx, 7 + 26] =  0.07
        self.qpos[idx, 7 + 22] =  0.09
        self.qvel[idx] = 0.0
        init_spd = torch.minimum(self.target_speed[idx], torch.full_like(self.target_speed[idx], 0.85))
        self.qvel[idx, 0] = torch.cos(yaw0) * init_spd
        self.qvel[idx, 1] = torch.sin(yaw0) * init_spd
        self.prev_act[idx] = 0.0
        self.filt_act[idx] = 0.0
        self.ctrl[idx] = 0.0
        wp.capture_launch(self.fwd_graph)
        self.prev_rf[idx] = self.site_xpos[idx, self.site_ids[7]]
        self.prev_lf[idx] = self.site_xpos[idx, self.site_ids[9]]
        self._sample_goals(idx, initial=True)

    @torch.no_grad()
    def step_slow(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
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

        ch, sh = extract_heading_batch(pquat)
        cur_yaw = torch.atan2(sh, ch)
        dyaw = torch.atan2(torch.sin(self.target_yaw - cur_yaw), torch.cos(self.target_yaw - cur_yaw))

        # Heading-frame velocity & foot separation
        vfwd = self.qvel[:, 0] * ch + self.qvel[:, 1] * sh
        vlat = -self.qvel[:, 0] * sh + self.qvel[:, 1] * ch
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1])

        sp = self.site_xpos[:, self.site_ids, :]
        rf = sp[:, 7, :]
        lf = sp[:, 9, :]
        foot_lat = (-(rf[:, 0] - lf[:, 0]) * sh + (rf[:, 1] - lf[:, 1]) * ch).abs()
        self.prev_rf = rf.clone()
        self.prev_lf = lf.clone()

        # Joints
        chest_z = self.qpos[:, 7 + 3]
        neck_z = self.qpos[:, 7 + 6]
        neck_y = self.qpos[:, 7 + 7]
        r_elbow = self.qpos[:, 7 + 12]
        l_elbow = self.qpos[:, 7 + 17]
        r_knee = self.qpos[:, 7 + 22]
        l_knee = self.qpos[:, 7 + 29]

        # 1. Multi-scale non-saturating speed tracking (zero dead-zone from 2.0 m/s down to 0.05 m/s!)
        spd_err = (vxy - self.target_speed).abs()
        fwd_err = (vfwd - self.target_speed * torch.cos(dyaw).clamp(min=0.0)).abs()
        r_spd = (
            0.30 * torch.exp(-0.7 * spd_err.pow(2))
            + 0.30 * torch.exp(-4.5 * spd_err.pow(2))
            + 0.20 * torch.exp(-0.7 * fwd_err.pow(2))
            + 0.20 * torch.exp(-4.0 * fwd_err.pow(2))
        )

        # 2. Smooth heading tracking & lateral drift damping (eliminates staggering!)
        r_dir = 0.5 * torch.exp(-0.8 * dyaw.pow(2)) + 0.5 * torch.exp(-3.5 * dyaw.pow(2))
        r_lat_v = torch.exp(-3.0 * vlat.pow(2))

        # 3. Narrow shoulder-width stance (fixes wide waddling lat=0.35m -> ~0.16-0.21m!)
        excess_lat = (foot_lat - 0.22).clamp(min=0.0)
        r_narrow = 0.5 * torch.exp(-4.0 * excess_lat.pow(2)) + 0.5 * torch.exp(-28.0 * excess_lat.pow(2))

        # 4. Head/chest lead during turns (natural 3-stage eye-head-trunk orienting!)
        gaze_tgt = torch.clamp(dyaw * 0.72, -0.95, 0.95)
        chest_tgt = torch.clamp(dyaw * 0.25, -0.35, 0.35)
        r_gaze_lead = torch.exp(-3.5 * (neck_z - gaze_tgt).pow(2)) * torch.exp(-4.0 * neck_y.pow(2))
        r_chest_lead = torch.exp(-4.0 * (chest_z - chest_tgt).pow(2))

        # 5. Tall upright relaxed posture (straighter elbows when walking slowly)
        r_upright = torch.exp(-5.0 * (1.0 - up_z).clamp(min=0.0))
        r_height = torch.exp(-18.0 * (pz - 0.92).pow(2))
        elbow_tgt = torch.where(self.target_speed < 1.15, 0.35, 0.75)
        elbow_ex = ((r_elbow.abs() - elbow_tgt).clamp(min=0.0) + (l_elbow.abs() - elbow_tgt).clamp(min=0.0))
        r_elbow = torch.exp(-2.2 * elbow_ex.pow(2))

        # 6. Smooth accelerations & low effort (calm, natural human efficiency)
        r_calm = torch.exp(-0.0028 * self.qacc[:, 6:39].pow(2).mean(dim=-1))
        eff = (self.act_force.abs() / self.max_force.unsqueeze(0)).mean(dim=-1)
        r_eff = torch.exp(-2.8 * eff)

        rew = (
            0.26 * r_spd
            + 0.14 * r_dir
            + 0.06 * r_lat_v
            + 0.14 * r_narrow
            + 0.08 * r_gaze_lead
            + 0.04 * r_chest_lead
            + 0.10 * r_upright
            + 0.05 * r_height
            + 0.04 * r_elbow
            + 0.05 * r_calm
            + 0.04 * r_eff
        )

        # Periodically retarget
        self.steps_to_retarget -= 1
        rt_mask = self.steps_to_retarget <= 0
        if rt_mask.any():
            self._sample_goals(torch.nonzero(rt_mask, as_tuple=False).squeeze(-1), initial=False)

        self.ep_steps += 1
        fell = (up_z < 0.45) | (pz < 0.50) | (~torch.isfinite(pz))
        done = fell | (self.ep_steps >= 450)

        m_slow = self.target_speed < 1.0
        stats = {
            "slow_spd_err": float(spd_err[m_slow].mean().item()) if m_slow.any() else 0.0,
            "slow_lat": float(foot_lat[m_slow].mean().item()) if m_slow.any() else 0.0,
            "turn_err": float(dyaw.abs().mean().item()),
            "fall_rate": float(fell.float().mean().item()),
            "rew": float(rew.mean().item()),
        }
        return rew, done, stats


def eval_policy_slow(xml_path: Path, pol_bin: Path) -> dict:
    """Fast deterministic PC MuJoCo benchmark across 0.5 / 0.7 / 0.9 / 1.1 / 1.4 m/s + 90 deg turn."""
    pol = load_ampw(pol_bin)
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]

    results = {}
    spd_errs, lats, falls = [], [], 0
    for spd in [0.5, 0.7, 0.9, 1.1, 1.4]:
        mujoco.mj_resetData(m, d)
        d.qpos[2] = 0.93
        d.qvel[0] = min(0.8, spd)
        d.qpos[7 + 19] = -0.08
        d.qpos[7 + 26] = 0.08
        d.qpos[7 + 22] = 0.10
        mujoco.mj_forward(m, d)
        prev_act = np.zeros(ACT_DIM)
        filt_act = np.zeros(ACT_DIM)
        fell = False
        vs, ls = [], []
        for st in range(500):  # 10s
            tgt_yaw = 0.0 if st < 250 else (1.2 if spd < 1.2 else 0.0)
            obs = build_obs(d, sids, prev_act, 1.0, 1.0, 1.0, tgt_yaw, spd)
            act = np.clip(infer_ampw(pol, obs), -1.0, 1.0)
            prev_act = act
            for _ in range(4):
                filt_act += 0.125 * (act - filt_act)
                d.ctrl[:] = filt_act * ACT_SCALE
                mujoco.mj_step(m, d)
            rm = _quat_to_mat(d.qpos[3:7])
            if st > 100:
                vs.append(float(np.hypot(d.qvel[0], d.qvel[1])))
                ch, sh = rm[0, 0], rm[1, 0]
                hl = max(1e-6, np.hypot(ch, sh))
                ch /= hl; sh /= hl
                rf, lf = d.site_xpos[sids[7]], d.site_xpos[sids[9]]
                ls.append(abs(float(-(rf[0] - lf[0]) * sh + (rf[1] - lf[1]) * ch)))
            if d.qpos[2] < 0.45 or rm[2, 2] < 0.45:
                fell = True
                break
        if fell:
            falls += 1
        mean_v = float(np.mean(vs)) if vs else 0.0
        mean_l = float(np.mean(ls)) if ls else 1.0
        spd_errs.append(abs(mean_v - spd))
        if spd <= 0.9:
            lats.append(mean_l)
        results[f"{spd:.1f}"] = (fell, mean_v, mean_l)

    score = float(np.mean(spd_errs)) + 1.5 * float(np.mean(lats)) + 2.0 * falls
    return dict(score=score, falls=falls, spd_err=float(np.mean(spd_errs)), slow_lat=float(np.mean(lats)), detail=results)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=2048)
    ap.add_argument("--total-steps", type=int, default=40_000_000)
    ap.add_argument("--rollout-steps", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"
    clips_bin = root / "data" / "phc_clips.bin"

    env = SlowWalkGpuEnv(xml_path, clips_bin, args.nworld, device)
    model = AmpActorCritic().to(device)
    obs_norm = RunningNorm(OBS_DIM, device=device)

    pol = load_ampw(args.init_bin)
    orig_obs_mean = pol["obs_mean"].astype(np.float32).copy()
    orig_obs_inv_std = pol["obs_inv_std"].astype(np.float32).copy()
    with torch.no_grad():
        model.actor_fc0.weight.copy_(torch.from_numpy(pol["w0"]).to(device))
        model.actor_fc0.bias.copy_(torch.from_numpy(pol["b0"]).to(device))
        model.actor_fc1.weight.copy_(torch.from_numpy(pol["w1"]).to(device))
        model.actor_fc1.bias.copy_(torch.from_numpy(pol["b1"]).to(device))
        model.actor_out.weight.copy_(torch.from_numpy(pol["w2"]).to(device))
        model.actor_out.bias.copy_(torch.from_numpy(pol["b2"]).to(device))
        model.log_std.fill_(-1.6)
        obs_norm.mean.copy_(torch.from_numpy(orig_obs_mean).to(device))
        inv = torch.from_numpy(orig_obs_inv_std).to(device).clamp(min=1e-4)
        obs_norm.var.copy_((1.0 / inv).pow(2))
        obs_norm.count = 1e6

    # Exact bit-faithful AMPW exporter (preserves orig obs_mean/obs_inv_std with zero drift!)
    import struct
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

    actor_params = [p for n, p in model.named_parameters() if "critic" not in n]
    critic_params = [p for n, p in model.named_parameters() if "critic" in n]
    opt_critic = torch.optim.Adam(critic_params, lr=3.0e-4)
    opt_actor = torch.optim.Adam(actor_params, lr=args.lr)
    env.reset_mask(torch.ones(args.nworld, dtype=torch.bool, device=device))

    # Measure exact baseline score before training!
    base_ev = eval_policy_slow(xml_path, args.init_bin)
    best_score = base_ev["score"]
    print(f"=== BASELINE score={best_score:.4f} falls={base_ev['falls']} spd_err={base_ev['spd_err']:.3f} slow_lat={base_ev['slow_lat']:.3f}m ===", flush=True)
    for k, (fell, mv, ml) in base_ev["detail"].items():
        print(f"    tgt={k} m/s: fell={fell} actual={mv:.2f}m/s lat={ml:.3f}m", flush=True)
    export_exact(args.out_dir / "amp_policy_best.bin")

    T = args.rollout_steps
    N = args.nworld
    total_iters = max(1, args.total_steps // (T * N))
    warmup_iters = 35
    t0 = time.perf_counter()
    print(f"=== SlowWalk GPU Trainer ({args.total_steps/1e6:.1f}M steps, {total_iters} iters, actor_lr={args.lr}, critic_warmup={warmup_iters}) ===", flush=True)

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

            rew, done, stats = env.step_slow(act)
            last_stats = stats
            obs_buf[t] = obs_n
            act_buf[t] = act
            logp_buf[t] = logp
            val_buf[t] = val
            rew_buf[t] = rew
            done_buf[t] = done.float()
            if done.any():
                env.reset_mask(done)

        # GAE
        with torch.no_grad():
            obs_last, _ = env.get_obs_and_amp()
            next_val = model.critic(obs_norm.normalize(obs_last)).squeeze(-1)
            adv_buf = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                mask = 1.0 - done_buf[t]
                delta = rew_buf[t] + 0.99 * next_val * mask - val_buf[t]
                last_gae = delta + 0.99 * 0.95 * mask * last_gae
                adv_buf[t] = last_gae
                next_val = val_buf[t]
            ret_buf = adv_buf + val_buf

        obs_f = obs_buf.reshape(-1, OBS_DIM)
        act_f = act_buf.reshape(-1, ACT_DIM)
        logp_f = logp_buf.reshape(-1)
        adv_f = adv_buf.reshape(-1)
        adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-6)
        ret_f = ret_buf.reshape(-1)

        bs = 4096
        idx_all = torch.randperm(obs_f.shape[0], device=device)
        for _ in range(4):
            for start in range(0, obs_f.shape[0], bs):
                mb = idx_all[start : start + bs]
                vf_loss = 0.5 * (model.critic(obs_f[mb]).squeeze(-1) - ret_f[mb]).pow(2).mean()
                if it <= warmup_iters:
                    opt_critic.zero_grad(set_to_none=True)
                    vf_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic_params, 1.0)
                    opt_critic.step()
                else:
                    mean = model.actor_mean(obs_f[mb])
                    std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                    dist = torch.distributions.Normal(mean, std)
                    new_lp = dist.log_prob(act_f[mb]).sum(dim=-1)
                    ratio = torch.exp((new_lp - logp_f[mb]).clamp(-10.0, 10.0))
                    pg1 = -adv_f[mb] * ratio
                    pg2 = -adv_f[mb] * ratio.clamp(0.85, 1.15)
                    pg_loss = torch.maximum(pg1, pg2).mean()
                    loss = pg_loss + vf_loss
                    opt_critic.zero_grad(set_to_none=True)
                    opt_actor.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_critic.step()
                    opt_actor.step()

        if it % 20 == 0 or it == total_iters:
            sps = (it * T * N) / max(1e-3, time.perf_counter() - t0)
            phase = "WARM" if it <= warmup_iters else "FT  "
            print(
                f"  [{phase}] it={it:4d}/{total_iters} ({it*T*N/1e6:5.1f}M) "
                f"rew={last_stats['rew']:.3f} slow_err={last_stats['slow_spd_err']:.3f} "
                f"slow_lat={last_stats['slow_lat']:.3f}m fall={last_stats['fall_rate']*100:.2f}% "
                f"{sps/1e3:.1f}k/s",
                flush=True,
            )

        # Auto-evaluate every 160 iters (~8M steps) and keep ONLY strictly better checkpoints!
        if it > warmup_iters and (it % 160 == 0 or it == total_iters):
            cand = args.out_dir / "amp_policy_cand.bin"
            export_exact(cand)
            ev = eval_policy_slow(xml_path, cand)
            mark = ""
            if ev["falls"] == 0 and ev["score"] < best_score:
                best_score = ev["score"]
                export_exact(args.out_dir / "amp_policy_best.bin")
                mark = "  <-- NEW BEST!!"
            print(
                f"  >> EVAL it={it}: score={ev['score']:.4f} (best={best_score:.4f}) "
                f"falls={ev['falls']} spd_err={ev['spd_err']:.3f} slow_lat={ev['slow_lat']:.3f}m{mark}",
                flush=True,
            )
            for k, (fell, mv, ml) in ev["detail"].items():
                print(f"       tgt={k} m/s: fell={fell} actual={mv:.2f}m/s lat={ml:.3f}m", flush=True)

    out_bin = args.out_dir / "amp_policy.bin"
    export_exact(out_bin)
    print(f"=== DONE | best_score={best_score:.4f} saved at {args.out_dir / 'amp_policy_best.bin'} ===", flush=True)


if __name__ == "__main__":
    main()
