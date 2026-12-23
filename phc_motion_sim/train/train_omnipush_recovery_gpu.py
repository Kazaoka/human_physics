"""GPU-Native 360-deg Omnidirectional Push-Recovery Trainer (MuJoCo Warp 4.1 + RTX 3060 Ti).

Warm-starts directly from v1.5.2 (natural_walk_r2/amp_policy_best.bin) and specifically fixes
the measured directional blind spots:
  - STANDING push survival: 19/32 (59.4%) -> BACK/b-L/b-R was 0/12 (0.0%!)
  - WALKING push survival:  29/32 (90.6%) -> RIGHT side was 9/12 (75.0%!)

Uses:
  1. 50% Standing pushes (60% BACK/diagonal, 30% lateral, 10% front) @ 140-400 N
  2. 50% Walking pushes (360 deg, 160-440 N)
  3. Exact L/R sagittal mirror-equivariance loss (eliminates L/R vulnerability!)
  4. Real CMU walking AMP Discriminator (keeps recovery steps naturally human!)
  5. Full 64-test (32 standing + 32 walking) 360-deg benchmark every 120 iters.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import struct
import time

import mujoco
import numpy as np
import torch
import warp as wp

from eval_amp import ACT_SCALE, KEYPOINT_SITES, _quat_to_mat, build_obs, infer_ampw, load_ampw
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, build_real_amp_transitions
from train_amp_gpu import GpuAmpEnv, PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps


class OmniPushEnv(GpuAmpEnv):
    def __init__(self, xml_path: Path, clips_bin: Path, nworld: int, device: torch.device) -> None:
        super().__init__(xml_path, clips_bin, nworld, device)
        self.ref_qpos, self.ref_qvel = self._load_rsi_pool(clips_bin, 6, 8, device)
        self.is_stand_env = torch.zeros(self.N, dtype=torch.bool, device=device)
        self.push_timer = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.push_active = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.push_vec = torch.zeros((self.N, 2), dtype=torch.float32, device=device)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0 or not hasattr(self, "is_stand_env"):
            return
        k = int(idx.numel())
        stand_m = torch.rand(k, device=self.device) < 0.55
        self.is_stand_env[idx] = stand_m

        yaw0 = torch.rand(k, device=self.device) * (2.0 * math.pi) - math.pi
        self.qpos[idx, 0] = 0.0
        self.qpos[idx, 1] = 0.0
        self.qpos[idx, 2] = torch.where(stand_m, 0.92, 0.93)
        self.qpos[idx, 3] = torch.cos(0.5 * yaw0)
        self.qpos[idx, 4] = 0.0
        self.qpos[idx, 5] = 0.0
        self.qpos[idx, 6] = torch.sin(0.5 * yaw0)
        self.qpos[idx, 7:40] = 0.0
        self.qvel[idx] = 0.0

        s_idx = idx[stand_m]
        w_idx = idx[~stand_m]
        if w_idx.numel() > 0:
            self.qpos[w_idx, 7 + 19] = -0.08
            self.qpos[w_idx, 7 + 26] =  0.08
            self.qpos[w_idx, 7 + 22] =  0.10
            w_spd = 0.90 + 0.50 * torch.rand(int(w_idx.numel()), device=self.device)
            w_yaw = yaw0[~stand_m]
            self.qvel[w_idx, 0] = torch.cos(w_yaw) * w_spd
            self.qvel[w_idx, 1] = torch.sin(w_yaw) * w_spd
            self.target_speed[w_idx] = w_spd
            self.target_yaw[w_idx] = w_yaw
        if s_idx.numel() > 0:
            self.target_speed[s_idx] = 0.0
            self.target_yaw[s_idx] = yaw0[stand_m]

        self.prev_act[idx] = 0.0
        self.filt_act[idx] = 0.0
        self.ctrl[idx] = 0.0
        self.xfrc[idx] = 0.0
        self.push_timer[idx] = torch.randint(10, 65, (k,), dtype=torch.int32, device=self.device)
        self.push_active[idx] = 0
        wp.capture_launch(self.fwd_graph)

    @torch.no_grad()
    def _trigger_push(self, idx: torch.Tensor) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        cyaw = torch.atan2(sh, ch)
        # Relative push direction (0=forward shove, pi=backward shove!)
        u = torch.rand(k, device=self.device)
        # Oversample backward (pi +/- 65 deg) to crush the 0/12 standing blind spot!
        rel_ang = torch.where(
            u < 0.52,
            math.pi + (torch.rand(k, device=self.device) * 2.2 - 1.1),
            torch.rand(k, device=self.device) * (2.0 * math.pi) - math.pi,
        )
        ang = cyaw + rel_ang
        force = torch.where(
            self.is_stand_env[idx],
            140.0 + 250.0 * torch.rand(k, device=self.device),
            180.0 + 270.0 * torch.rand(k, device=self.device),
        )
        self.push_vec[idx, 0] = force * torch.cos(ang)
        self.push_vec[idx, 1] = force * torch.sin(ang)
        self.push_active[idx] = torch.randint(5, 9, (k,), dtype=torch.int32, device=self.device)  # 0.10-0.16s impulse
        self.push_timer[idx] = torch.randint(75, 160, (k,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def step_push(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        act = torch.clamp(actions, -1.0, 1.0)
        self.prev_act = act.clone()

        # Schedule & apply 360-deg pushes directly to pelvis (body 1) via in-place xfrc!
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
        cur_yaw = torch.atan2(sh, ch)
        dyaw = torch.atan2(torch.sin(self.target_yaw - cur_yaw), torch.cos(self.target_yaw - cur_yaw))
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1])

        # Core survival & balance recovery reward (huge focus on staying upright & tall!)
        r_upright = torch.exp(-5.0 * (1.0 - up_z).clamp(min=0.0))
        r_height = torch.exp(-14.0 * (pz - 0.90).clamp(max=0.0).pow(2))
        spd_err = (vxy - self.target_speed).abs()
        r_spd = 0.5 * torch.exp(-0.8 * spd_err.pow(2)) + 0.5 * torch.exp(-4.0 * spd_err.pow(2))
        r_dir = torch.exp(-2.2 * dyaw.pow(2))
        eff = (self.act_force.abs() / self.max_force.unsqueeze(0)).mean(dim=-1)
        r_eff = torch.exp(-2.0 * eff)
        r_calm = torch.exp(-0.0025 * self.qacc[:, 6:39].pow(2).mean(dim=-1))

        # Standing envs: reward staying upright + quickly damping velocity after a push
        # Walking envs: reward staying upright + preserving speed/heading
        r_stand = 0.42 * r_upright + 0.24 * r_height + 0.20 * r_spd + 0.08 * r_eff + 0.06 * r_calm
        r_walk = 0.30 * r_upright + 0.14 * r_height + 0.28 * r_spd + 0.14 * r_dir + 0.08 * r_eff + 0.06 * r_calm
        r_task = torch.where(self.is_stand_env, r_stand, r_walk)

        self.ep_steps += 1
        fell = (up_z < 0.45) | (pz < 0.48) | (~torch.isfinite(pz))
        r_task = r_task - 2.0 * fell.float()
        done = fell | (self.ep_steps >= 350)

        _, amp_feat = self.get_obs_and_amp()
        stats = {
            "fall": float(fell.float().mean().item()),
            "stand_fall": float(fell[self.is_stand_env].float().mean().item()) if self.is_stand_env.any() else 0.0,
            "walk_fall": float(fell[~self.is_stand_env].float().mean().item()) if (~self.is_stand_env).any() else 0.0,
            "rew": float(r_task.mean().item()),
        }
        return amp_feat, r_task, done, stats


def eval_64_pushes(xml_path: Path, pol_bin: Path) -> dict:
    pol = load_ampw(pol_bin)
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    dirs = [0, 45, 90, 135, 180, -135, -90, -45]

    walk_ok = 0
    for ang_deg in dirs:
        ang = math.radians(ang_deg)
        for force in [180, 260, 340, 420]:
            mujoco.mj_resetData(m, d)
            d.qpos[2] = 0.93; d.qvel[0] = 1.0
            d.qpos[7 + 19] = -0.08; d.qpos[7 + 26] = 0.08; d.qpos[7 + 22] = 0.10
            mujoco.mj_forward(m, d)
            pa = np.zeros(33); fa = np.zeros(33); fell = False
            for st in range(250):
                if 75 <= st < 82:
                    d.xfrc_applied[1, 0] = force * math.cos(ang)
                    d.xfrc_applied[1, 1] = force * math.sin(ang)
                else:
                    d.xfrc_applied[1, 0] = 0.0; d.xfrc_applied[1, 1] = 0.0
                obs = build_obs(d, sids, pa, 1.0, 1.0, 1.0, 0.0, 1.3)
                act = np.clip(infer_ampw(pol, obs), -1.0, 1.0); pa = act
                for _ in range(4):
                    fa += 0.125 * (act - fa); d.ctrl[:] = fa * ACT_SCALE; mujoco.mj_step(m, d)
                if d.qpos[2] < 0.48 or _quat_to_mat(d.qpos[3:7])[2, 2] < 0.45:
                    fell = True; break
            if not fell:
                walk_ok += 1

    stand_ok = 0
    back_ok = 0
    for ang_deg in dirs:
        ang = math.radians(ang_deg)
        for force in [160, 220, 280, 340]:
            mujoco.mj_resetData(m, d)
            d.qpos[2] = 0.918; d.qpos[3] = 1.0
            mujoco.mj_forward(m, d)
            pa = np.zeros(33); fa = np.zeros(33); fell = False
            for st in range(200):
                if 5 <= st < 12:
                    d.xfrc_applied[1, 0] = force * math.cos(ang)
                    d.xfrc_applied[1, 1] = force * math.sin(ang)
                else:
                    d.xfrc_applied[1, 0] = 0.0; d.xfrc_applied[1, 1] = 0.0
                obs = build_obs(d, sids, pa, 1.0, 1.0, 1.0, 0.0, 0.0)
                act = np.clip(infer_ampw(pol, obs), -1.0, 1.0); pa = act
                for _ in range(4):
                    fa += 0.125 * (act - fa); d.ctrl[:] = fa * ACT_SCALE; mujoco.mj_step(m, d)
                if d.qpos[2] < 0.48 or _quat_to_mat(d.qpos[3:7])[2, 2] < 0.45:
                    fell = True; break
            if not fell:
                stand_ok += 1
                if abs(ang_deg) >= 135:
                    back_ok += 1

    return dict(total_ok=walk_ok + stand_ok, walk_ok=walk_ok, stand_ok=stand_ok, back_ok=back_ok)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=2048)
    ap.add_argument("--total-steps", type=int, default=45_000_000)
    ap.add_argument("--rollout-steps", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--amp-w", type=float, default=0.22)
    ap.add_argument("--sym-w", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=1505)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"
    clips_bin = root / "data" / "phc_clips.bin"

    obs_p, obs_s = build_obs_mirror_maps(device)
    act_p, act_s = build_act_mirror_maps(device)
    real_trans = torch.from_numpy(build_real_amp_transitions(clips_bin, 6, 8, clean=True)).to(device)

    env = OmniPushEnv(xml_path, clips_bin, args.nworld, device)
    model = AmpActorCritic().to(device)
    disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device)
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
        model.log_std.fill_(-1.55)
        obs_norm.mean.copy_(torch.from_numpy(orig_obs_mean).to(device))
        inv = torch.from_numpy(orig_obs_inv_std).to(device).clamp(min=1e-4)
        obs_norm.var.copy_((1.0 / inv).pow(2))
        obs_norm.count = 1e6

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
    opt_disc = torch.optim.Adam(disc.parameters(), lr=1.5e-4)

    env.reset_mask(torch.ones(args.nworld, dtype=torch.bool, device=device))
    _, prev_amp = env.get_obs_and_amp()

    base_ev = eval_64_pushes(xml_path, args.init_bin)
    best_ok = base_ev["total_ok"]
    export_exact(args.out_dir / "amp_policy_best.bin")
    print(
        f"=== BASELINE 64-push: TOTAL={best_ok}/64 (walk={base_ev['walk_ok']}/32, stand={base_ev['stand_ok']}/32, back={base_ev['back_ok']}/12) ===",
        flush=True,
    )

    T = args.rollout_steps
    N = args.nworld
    total_iters = max(1, args.total_steps // (T * N))
    warmup_iters = 35
    t0 = time.perf_counter()

    for it in range(1, total_iters + 1):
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

            cur_amp, r_task, done, stats = env.step_push(act)
            pol_tr = torch.cat([prev_amp, cur_amp], dim=-1)
            pol_trans_list.append(pol_tr)
            with torch.no_grad():
                d_score = disc(pol_tr).squeeze(-1)
                r_amp = torch.clamp(1.0 - 0.25 * (d_score - 1.0).pow(2), min=0.0)
            rew = (1.0 - args.amp_w) * r_task + args.amp_w * r_amp

            last_stats = stats
            obs_buf[t] = obs_n
            act_buf[t] = act
            logp_buf[t] = logp
            val_buf[t] = val
            rew_buf[t] = rew
            done_buf[t] = done.float()
            prev_amp = cur_amp.detach()
            if done.any():
                env.reset_mask(done)
                _, reset_amp = env.get_obs_and_amp()
                prev_amp[done] = reset_amp[done]

        # AMP Discriminator update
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
                ob = obs_f[mb]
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
                    loss = pg_loss + vf_loss + args.sym_w * sym_loss
                    opt_critic.zero_grad(set_to_none=True); opt_actor.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_critic.step(); opt_actor.step()

        if it % 20 == 0 or it == total_iters:
            sps = (it * T * N) / max(1e-3, time.perf_counter() - t0)
            ph = "WARM" if it <= warmup_iters else "PUSH"
            print(
                f"  [{ph}] it={it:4d}/{total_iters} ({it*T*N/1e6:5.1f}M) "
                f"rew={last_stats['rew']:.3f} fall={last_stats['fall']*100:.2f}% "
                f"(stand={last_stats['stand_fall']*100:.2f}%, walk={last_stats['walk_fall']*100:.2f}%) {sps/1e3:.1f}k/s",
                flush=True,
            )

        if it > warmup_iters and (it % 120 == 0 or it == total_iters):
            cand = args.out_dir / "amp_policy_cand.bin"
            export_exact(cand)
            ev = eval_64_pushes(xml_path, cand)
            mark = ""
            if ev["total_ok"] > best_ok:
                best_ok = ev["total_ok"]
                export_exact(args.out_dir / "amp_policy_best.bin")
                mark = "  <-- NEW BEST!!"
            print(
                f"  >> EVAL it={it}: TOTAL={ev['total_ok']}/64 (best={best_ok}/64) "
                f"[walk={ev['walk_ok']}/32, stand={ev['stand_ok']}/32, back={ev['back_ok']}/12]{mark}",
                flush=True,
            )

    export_exact(args.out_dir / "amp_policy.bin")
    print(f"=== DONE | best={best_ok}/64 -> {args.out_dir / 'amp_policy_best.bin'} ===", flush=True)


if __name__ == "__main__":
    main()
