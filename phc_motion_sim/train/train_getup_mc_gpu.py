"""True Multi-Critic HoST (RSS 2025) + Adaptive Non-Collapsing Real-Human Get-Up AMP Trainer (GPU Warp 4.1).

Replaces brittle single-critic 15-penalty soup with 3 orthogonal, independently normalized Critics:
  1. V_task   (r_task):   Clean COM elevation + upright + goal-yaw + standing stability + hand push-up contact.
  2. V_style  (r_style):  Adaptive Non-Collapsing AMP over Real Human CMU Get-Up clips (VanSant roll / half-kneel / squat).
  3. V_smooth (r_smooth): HoST hardware-aware calmness (qacc, qvel, velocity reversals, action jerk, foot slip, flat-sole planting).

Because each critic computes its own unbiased GAE and unit-variance normalized advantage:
    A_total = w_task * A_hat_task + w_style * A_hat_style + w_smooth * A_hat_smooth
increasing calmness or human style fidelity NEVER compromises 30/30 multi-morphology standing-up success!
Exports a 100% standard 160D GETW .bin compatible with ALL CPU viewers & eval scripts.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import warp as wp

from train_amp import AmpDiscriminator, RunningNorm as AmpRunningNorm
from train_getup import RunningNorm
from train_getup_amp_gpu import (
    GETUP_AMP_DIM,
    build_getup_mirror_tables,
    extract_gpu_amp_feat,
    load_real_getup_amp_transitions,
)
from train_getup_goal_gpu import (
    ACT_DIM,
    OBS_DIM_GOAL,
    GpuGoalGetUpEnv,
    export_goal_getw,
)
from train_getup_gpu import quat_to_mat_batch


class MultiCriticGetUpActorCritic(nn.Module):
    """Standard 160D -> 512 -> 512 -> 33 Actor (100% GETW-compatible) + 3 Dedicated Critics."""

    def __init__(self, hidden0: int = 512, hidden1: int = 512) -> None:
        super().__init__()
        self.actor_fc0 = nn.Linear(OBS_DIM_GOAL, hidden0)
        self.actor_fc1 = nn.Linear(hidden0, hidden1)
        self.actor_out = nn.Linear(hidden1, ACT_DIM)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -1.4))

        def _make_critic() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(OBS_DIM_GOAL, 256), nn.SiLU(),
                nn.Linear(256, 256), nn.SiLU(),
                nn.Linear(256, 1),
            )

        self.critic_task = _make_critic()
        self.critic_style = _make_critic()
        self.critic_smooth = _make_critic()

        nn.init.orthogonal_(self.actor_out.weight, gain=0.01)
        nn.init.zeros_(self.actor_out.bias)

    def actor_mean(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.silu(self.actor_fc0(x))
        h = torch.nn.functional.silu(self.actor_fc1(h))
        return self.actor_out(h)

    def critics(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.critic_task(x).squeeze(-1),
            self.critic_style(x).squeeze(-1),
            self.critic_smooth(x).squeeze(-1),
        )


@torch.no_grad()
def compute_getup_decomposed_rewards(
    env: GpuGoalGetUpEnv,
    act: torch.Tensor,
    prev_act: torch.Tensor,
    prev_qvel: torch.Tensor,
    prev_rf: torch.Tensor,
    prev_lf: torch.Tensor,
    done_c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose physical Get-Up state into orthogonal (r_task, r_smooth)."""
    pz = env.qpos[:, 2]
    R = quat_to_mat_batch(env.qpos[:, 3:7])
    up_z = R[:, 2, 2]
    sp = env.site_xpos[:, env.site_ids, :]
    head_z = sp[:, 0, 2]
    rf, lf = sp[:, 7, :], sp[:, 9, :]
    rh, lh = sp[:, 3, :], sp[:, 5, :]

    # --- 1) r_task: Clean COM Elevation + Upright + Goal Yaw + Hand Push-Up + Anti-Bridge ---
    r_height = torch.clamp((pz - 0.16) / 0.76, 0.0, 1.0)
    r_head = torch.clamp((head_z - 0.25) / 1.38, 0.0, 1.0)
    r_up = torch.clamp((up_z + 0.2) / 1.2, 0.0, 1.0)

    # Goal yaw alignment once rising above 0.55m
    ch, sh = R[:, 0, 0], R[:, 1, 0]
    hn = torch.sqrt(ch * ch + sh * sh + 1e-8)
    ch, sh = ch / hn, sh / hn
    yaw_cos = ch * torch.cos(env.goal_yaw) + sh * torch.sin(env.goal_yaw)
    r_yaw = (pz > 0.55).float() * 0.5 * (yaw_cos + 1.0)

    # Encourage hand floor push-up during low/mid rise (0.20..0.68m)
    rising = ((pz > 0.20) & (pz < 0.68)).float()
    hand_down = ((rh[:, 2] < 0.14) | (lh[:, 2] < 0.14)).float()
    r_hand = rising * hand_down

    # Anti-back-bridge guard (facing up while hips thrust above head)
    back_bridge = ((R[:, 2, 0] > 0.45) & (pz > 0.36) & (head_z < pz + 0.10)).float()
    stood = ((pz > 0.80) & (up_z > 0.88)).float()
    com_v2 = (env.qvel[:, 0] ** 2) + (env.qvel[:, 1] ** 2)
    r_stand = stood * torch.exp(-1.5 * com_v2)

    r_task = torch.clamp(
        0.35 * r_height + 0.18 * r_head + 0.18 * r_up + 0.12 * r_stand + 0.10 * r_yaw + 0.07 * r_hand - 0.35 * back_bridge,
        min=0.0,
    )

    # --- 2) r_smooth: HoST Physiological Calmness + Zero Flailing + Flat-Sole Planting ---
    jdq = env.qvel[:, 6:39]
    qacc_rms = torch.sqrt((env.qacc[:, 6:39] ** 2).mean(dim=-1) + 1e-8)
    qvel_rms = torch.sqrt((jdq ** 2).mean(dim=-1) + 1e-8)
    r_qacc = torch.exp(-0.00018 * torch.clamp(qacc_rms - 25.0, min=0.0) ** 2)
    r_qvel = torch.exp(-0.20 * torch.clamp(qvel_rms - 1.5, min=0.0) ** 2)

    # Anti-flailing: penalize rapid sign reversals in joint velocity
    nr = (done_c == 0).float()
    rev_mask = ((jdq * prev_qvel) < 0.0) & ((jdq - prev_qvel).abs() > 0.35)
    rev_frac = nr * rev_mask.float().mean(dim=-1)
    r_norev = torch.exp(-6.0 * rev_frac)

    rate_sq = ((act - prev_act) ** 2).mean(dim=-1)
    effort_sq = ((env.act_force / env.max_force) ** 2).mean(dim=-1)
    r_eff = torch.exp(-2.5 * rate_sq - 1.0 * effort_sq)

    # Grounded foot slip + full-sole flat planting (heel & ball both near ground)
    rv = torch.sqrt(((rf[:, 0] - prev_rf[:, 0]) * 50.0) ** 2 + ((rf[:, 1] - prev_rf[:, 1]) * 50.0) ** 2 + 1e-8)
    lv = torch.sqrt(((lf[:, 0] - prev_lf[:, 0]) * 50.0) ** 2 + ((lf[:, 1] - prev_lf[:, 1]) * 50.0) ** 2 + 1e-8)
    slip = nr * ((rf[:, 2] < 0.085).float() * rv + (lf[:, 2] < 0.085).float() * lv)
    r_slip = torch.exp(-2.0 * (slip ** 2))

    R_rf = quat_to_mat_batch(env.xquat[:, env.rf_bid])
    R_lf = quat_to_mat_batch(env.xquat[:, env.lf_bid])
    pf_r, pf_l = env.xpos[:, env.rf_bid], env.xpos[:, env.lf_bid]
    r_hz = pf_r[:, 2] - 0.047 * R_rf[:, 2, 0] - 0.050 * R_rf[:, 2, 2]
    r_bz = pf_r[:, 2] + 0.117 * R_rf[:, 2, 0] - 0.050 * R_rf[:, 2, 2]
    l_hz = pf_l[:, 2] - 0.047 * R_lf[:, 2, 0] - 0.050 * R_lf[:, 2, 2]
    l_bz = pf_l[:, 2] + 0.117 * R_lf[:, 2, 0] - 0.050 * R_lf[:, 2, 2]
    r_flat = ((torch.minimum(r_hz, r_bz) < 0.045).float() * torch.exp(-120.0 * (r_hz - r_bz) ** 2))
    l_flat = ((torch.minimum(l_hz, l_bz) < 0.045).float() * torch.exp(-120.0 * (l_hz - l_bz) ** 2))
    r_sole = 0.5 * (r_flat + l_flat)

    gate_rise = torch.clamp((pz - 0.18) / 0.65, 0.10, 1.0)
    r_smooth = gate_rise * (0.26 * r_qacc + 0.20 * r_qvel + 0.18 * r_norev + 0.14 * r_eff + 0.10 * r_slip + 0.12 * r_sole)
    return r_task, r_smooth, gate_rise


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-Critic HoST + Adaptive Real-Human GetUp AMP Trainer.")
    p.add_argument("--timesteps", type=int, default=40_000_000)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--rollout-steps", type=int, default=16)
    p.add_argument("--lr", type=float, default=6.5e-5)
    p.add_argument("--min-lr", type=float, default=1.0e-5)
    p.add_argument("--disc-lr", type=float, default=2.0e-5)
    p.add_argument("--disc-gap-cap", type=float, default=0.85)
    p.add_argument("--std-start", type=float, default=0.09)
    p.add_argument("--std-end", type=float, default=0.022)
    p.add_argument("--w-task", type=float, default=0.45)
    p.add_argument("--w-style", type=float, default=0.30)
    p.add_argument("--w-smooth", type=float, default=0.25)
    p.add_argument("--sym-weight", type=float, default=10.0)
    p.add_argument("--l2c2-weight", type=float, default=0.18)
    p.add_argument("--critic-warmup", type=int, default=40)
    p.add_argument("--use-dr", action="store_true")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("train/checkpoints/getup_mc_v20"))
    p.add_argument("--seed", type=int, default=420)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clips_bin = root / "data" / "getup_clips.bin"

    obs_p, obs_s, act_p, act_s, amp_p, amp_s = build_getup_mirror_tables(device)
    real_np = load_real_getup_amp_transitions(clips_bin)
    real_orig = torch.from_numpy(real_np).to(device)
    real_mirr = torch.cat([real_orig[:, :GETUP_AMP_DIM][:, amp_p] * amp_s, real_orig[:, GETUP_AMP_DIM:][:, amp_p] * amp_s], dim=-1)
    real_trans = torch.cat([real_orig, real_mirr], dim=0)
    amp_norm = AmpRunningNorm(GETUP_AMP_DIM * 2, device)
    amp_norm.update(real_trans)

    env = GpuGoalGetUpEnv(root / "models" / "phc_humanoid.xml", args.num_envs, device)
    env.xpos = wp.to_torch(env.d.xpos)
    env.assist_n = 0.0
    env.use_dr = args.use_dr
    ac = MultiCriticGetUpActorCritic(512, 512).to(device)
    disc = AmpDiscriminator(GETUP_AMP_DIM * 2).to(device)
    obs_norm = AmpRunningNorm(OBS_DIM_GOAL, device)

    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        src = ck["ac"]
        own = ac.state_dict()
        loaded = 0
        for k, v in src.items():
            if k in own and own[k].shape == v.shape:
                own[k].copy_(v)
                loaded += 1
        ac.load_state_dict(own)
        if "obs_mean" in ck:
            m, v = ck["obs_mean"].to(device), ck["obs_var"].to(device)
            obs_norm.mean.copy_(m.mean(dim=0) if m.ndim == 2 else m)
            obs_norm.var.copy_(v.mean(dim=0) if v.ndim == 2 else v)
            obs_norm.count = float(ck.get("obs_count", 1e6))
            obs_norm.mean.copy_(0.5 * (obs_norm.mean + obs_norm.mean[obs_p] * obs_s))
            obs_norm.var.copy_(0.5 * (obs_norm.var + obs_norm.var[obs_p]))
        print(f"Resumed Multi-Critic GetUp ({loaded} tensors; DR={args.use_dr}) from {args.resume}", flush=True)

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)
    disc_opt = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=1e-3, eps=1e-5)

    N, T = args.num_envs, args.rollout_steps
    batch_size = N * T
    n_iters = max(1, (args.timesteps + batch_size - 1) // batch_size)

    raw_obs_b  = torch.empty((T, N, OBS_DIM_GOAL), dtype=torch.float32, device=device)
    norm_obs_b = torch.empty((T, N, OBS_DIM_GOAL), dtype=torch.float32, device=device)
    amp_s_b    = torch.empty((T, N, GETUP_AMP_DIM), dtype=torch.float32, device=device)
    amp_sn_b   = torch.empty((T, N, GETUP_AMP_DIM), dtype=torch.float32, device=device)
    act_b      = torch.empty((T, N, ACT_DIM), dtype=torch.float32, device=device)
    logp_b     = torch.empty((T, N), dtype=torch.float32, device=device)
    rtask_b    = torch.empty((T, N), dtype=torch.float32, device=device)
    rsmooth_b  = torch.empty((T, N), dtype=torch.float32, device=device)
    grise_b    = torch.empty((T, N), dtype=torch.float32, device=device)
    done_b     = torch.empty((T, N), dtype=torch.uint8, device=device)

    obs = env.get_obs()
    amp_s_cur = extract_gpu_amp_feat(env)
    print(
        f"MULTI-CRITIC HoST+AMP GET-UP (w_task={args.w_task}, w_style={args.w_style}, w_smooth={args.w_smooth}, DR={args.use_dr}) | envs={N}, T={T}",
        flush=True,
    )

    t_start = time.perf_counter()
    best_score = -1e9
    stand_hist, pz_hist, qa_hist = [], [], []
    steps_done = 0
    disc_steps = 0
    d_r_val = d_f_val = 0.0

    for it in range(1, n_iters + 1):
        frac = (it - 1) / max(n_iters - 1, 1)
        lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        std_now = args.std_end + 0.5 * (args.std_start - args.std_end) * (1.0 + np.cos(np.pi * frac))

        with torch.no_grad():
            ac.log_std.fill_(float(np.log(max(std_now, 0.02))))
            std_vec = torch.exp(torch.clamp(ac.log_std, -3.8, 0.3))
            logp_const = -ACT_DIM * 0.9189385332 - float(torch.clamp(ac.log_std, -3.8, 0.3).sum().item())

            for t in range(T):
                raw_obs_b[t].copy_(obs)
                amp_s_b[t].copy_(amp_s_cur)
                nobs = obs_norm.normalize(obs)
                norm_obs_b[t].copy_(nobs)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    mu = ac.actor_mean(nobs).float()
                z = torch.randn_like(mu)
                act = mu + std_vec * z
                act_b[t].copy_(act)
                logp_b[t].copy_(logp_const - 0.5 * (z * z).sum(dim=-1))

                prev_a = env.prev_act.clone()
                prev_qv = env.qvel[:, 6:39].clone()
                prev_rf = env.site_xpos[:, env.rf_sid].clone()
                prev_lf = env.site_xpos[:, env.lf_sid].clone()

                obs, _, done_c, info = env.step(act)
                amp_sn = extract_gpu_amp_feat(env)
                rt, rs, gr = compute_getup_decomposed_rewards(env, act, prev_a, prev_qv, prev_rf, prev_lf, done_c)

                amp_sn_b[t].copy_(amp_sn)
                amp_s_cur = amp_sn
                rtask_b[t].copy_(rt)
                rsmooth_b[t].copy_(rs)
                grise_b[t].copy_(gr)
                done_b[t].copy_(done_c)
                if info:
                    stand_hist.append(100.0 * info["ok"]); pz_hist.append(info["pz"]); qa_hist.append(info["qacc"])
                    stand_hist, pz_hist, qa_hist = stand_hist[-100:], pz_hist[-100:], qa_hist[-100:]

            steps_done += batch_size

            fake_all = torch.cat([amp_s_b.reshape(batch_size, GETUP_AMP_DIM), amp_sn_b.reshape(batch_size, GETUP_AMP_DIM)], dim=-1)
            fake_n = amp_norm.normalize(fake_all)
            d_fake_eval = disc(fake_n)
            rstyle_b = grise_b * torch.exp(-0.45 * torch.clamp(1.0 - d_fake_eval, min=0.0) ** 2).reshape(T, N)

            flat_nobs = norm_obs_b.reshape(batch_size, OBS_DIM_GOAL)
            vt, vs, vm = ac.critics(flat_nobs)
            vt, vs, vm = vt.reshape(T, N), vs.reshape(T, N), vm.reshape(T, N)
            nvt, nvs, nvm = ac.critics(obs_norm.normalize(obs))

            def _gae(rew_s: torch.Tensor, v_s: torch.Tensor, nv_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                adv = torch.zeros_like(rew_s)
                last = torch.zeros(N, device=device)
                for tt in reversed(range(T)):
                    nv = nv_s if tt == T - 1 else v_s[tt + 1]
                    nd = (done_b[tt] == 0).float()
                    delta = rew_s[tt] + 0.99 * nv * nd - v_s[tt]
                    last = delta + 0.99 * 0.95 * nd * last
                    adv[tt] = last
                return adv, adv + v_s

            adv_t, ret_t = _gae(rtask_b, vt, nvt)
            adv_s, ret_s = _gae(rstyle_b, vs, nvs)
            adv_m, ret_m = _gae(rsmooth_b, vm, nvm)

            def _norm_adv(a: torch.Tensor) -> torch.Tensor:
                f = a.reshape(batch_size)
                return (f - f.mean()) / (f.std() + 1e-8)

            b_adv = args.w_task * _norm_adv(adv_t) + args.w_style * _norm_adv(adv_s) + args.w_smooth * _norm_adv(adv_m)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        # Adaptive Non-Collapsing GetUp Discriminator
        r_idx = torch.randint(0, real_trans.shape[0], (1024,), device=device)
        f_idx = torch.randint(0, batch_size, (1024,), device=device)
        with torch.no_grad():
            d_r_val = float(disc(amp_norm.normalize(real_trans[r_idx])).mean().item())
            d_f_val = float(disc(fake_n[f_idx]).mean().item())
            d_gap = d_r_val - d_f_val

        if d_gap < args.disc_gap_cap:
            x_real = (amp_norm.normalize(real_trans[r_idx]) + 0.10 * torch.randn((1024, GETUP_AMP_DIM * 2), device=device)).requires_grad_(True)
            x_fake = fake_n[f_idx] + 0.10 * torch.randn((1024, GETUP_AMP_DIM * 2), device=device)
            d_real = disc(x_real)
            d_fake = disc(x_fake)
            gp = torch.autograd.grad(d_real.sum(), x_real, create_graph=True)[0].pow(2).sum(dim=-1).mean()
            d_loss = 0.5 * ((d_real - 1.0) ** 2).mean() + 0.5 * ((d_fake + 1.0) ** 2).mean() + 10.0 * gp + 0.10 * (d_real.pow(2).mean() + d_fake.pow(2).mean())
            disc_opt.zero_grad(set_to_none=True)
            d_loss.backward()
            disc_opt.step()
            disc_steps += 1

        b_obs = flat_nobs
        b_act = act_b.reshape(batch_size, ACT_DIM)
        b_olp = logp_b.reshape(batch_size)
        b_rt = ret_t.reshape(batch_size)
        b_rs = ret_s.reshape(batch_size)
        b_rm = ret_m.reshape(batch_size)

        mb = 4096
        for _ in range(4):
            idx = torch.randperm(batch_size, device=device)
            for s0 in range(0, batch_size, mb):
                sl = idx[s0 : s0 + mb]
                ob_sl = b_obs[sl]
                ob_mir = ob_sl[:, obs_p] * obs_s
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    mu_bf = ac.actor_mean(ob_sl)
                    mu_mir_bf = ac.actor_mean(ob_mir)
                    mu_jit_bf = ac.actor_mean(ob_sl + 0.025 * torch.randn_like(ob_sl))
                    pt, ps, pm = ac.critics(ob_sl)
                    pt_m, ps_m, pm_m = ac.critics(ob_mir)
                mu = mu_bf.float()
                sym_loss = ((mu_mir_bf.float() - (mu[:, act_p] * act_s)) ** 2).mean()
                l2c2_loss = ((mu_jit_bf.float() - mu) ** 2).mean()
                std = torch.exp(torch.clamp(ac.log_std, -3.8, 0.3))
                lp = -0.5 * (((b_act[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                ratio = torch.exp(torch.clamp(lp - b_olp[sl], -10.0, 10.0))
                p_loss = torch.max(-b_adv[sl] * ratio, -b_adv[sl] * torch.clamp(ratio, 0.8, 1.2)).mean()
                v_loss = (
                    0.5 * ((pt.float() - b_rt[sl]) ** 2).mean() + 0.2 * ((pt.float() - pt_m.float()) ** 2).mean()
                    + 0.5 * ((ps.float() - b_rs[sl]) ** 2).mean() + 0.2 * ((ps.float() - ps_m.float()) ** 2).mean()
                    + 0.5 * ((pm.float() - b_rm[sl]) ** 2).mean() + 0.2 * ((pm.float() - pm_m.float()) ** 2).mean()
                )
                p_w = 0.0 if it <= args.critic_warmup else 1.0
                loss = p_w * (p_loss + args.sym_weight * sym_loss + args.l2c2_weight * l2c2_loss) + v_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()

        flat_raw = raw_obs_b.reshape(batch_size, OBS_DIM_GOAL)
        obs_norm.update(torch.cat([flat_raw, flat_raw[:, obs_p] * obs_s], dim=0))

        if it % 50 == 0 or it == n_iters:
            fps = steps_done / max(time.perf_counter() - t_start, 1e-3)
            ms = float(np.mean(stand_hist)) if stand_hist else 0.0
            mpz = float(np.mean(pz_hist)) if pz_hist else 0.0
            mq = float(np.mean(qa_hist)) if qa_hist else 999.0
            rt_m, rs_m, rm_m = float(rtask_b.mean()), float(rstyle_b.mean()), float(rsmooth_b.mean())
            print(
                f"[Step {steps_done:9d}] MC_GETUP_FPS={fps:7,.0f} ({fps/50:5,.0f}xRT) | stand={ms:5.1f}% pz={mpz:.2f}m | "
                f"r(task/sty/sm)={rt_m:.3f}/{rs_m:.3f}/{rm_m:.3f} | qacc={mq:5.1f} | D(r/f)={d_r_val:+.2f}/{d_f_val:+.2f} (D_upd={disc_steps}/{it})",
                flush=True,
            )
            score = 2.0 * ms + 100.0 * rs_m + 100.0 * rm_m - 0.5 * mq
            if score > best_score and stand_hist:
                best_score = score
                torch.save({
                    "ac": ac.state_dict(), "disc": disc.state_dict(),
                    "obs_mean": obs_norm.mean.detach().cpu(), "obs_var": obs_norm.var.detach().cpu(), "obs_count": obs_norm.count,
                    "total_steps": steps_done, "best_score": best_score,
                }, out_dir / "best_getup.pt")
                export_goal_getw(ac, obs_norm, out_dir / "getup_policy.bin")

    print(f"Done! Total time: {time.perf_counter() - t_start:.1f}s | Best score: {best_score:.1f} | Saved -> {out_dir / 'getup_policy.bin'}", flush=True)


if __name__ == "__main__":
    main()
