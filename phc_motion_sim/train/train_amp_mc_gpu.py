"""True Multi-Critic PPO (HoST RSS 2025) + Adaptive Non-Collapsing AMP Trainer (GPU MuJoCo Warp 4.1).

Eliminates reward-engineering whack-a-mole via TWO architectural upgrades:
  1. 3-Head Multi-Critic Value Function (V_task, V_style, V_smooth):
     - Each objective group computes its OWN GAE and independently normalizes its advantage to zero-mean unit-variance:
         A_total = w_task * A_hat_task + w_style * A_hat_style + w_smooth * A_hat_smooth
     - Increasing smoothness or human-style fidelity NEVER distorts the task/push-recovery critic!
  2. Adaptive Non-Collapsing AMP Discriminator:
     - Tracks d_gap = E[D(real)] - E[D(fake)] and pauses D updates whenever d_gap > 0.85,
       keeping D(r/f) permanently in the informative [+0.25..+0.50] / [-0.50..-0.25] band.
     - Uses smooth non-saturating r_style = exp(-0.45 * clamp(1 - D(fake), 0)^2) so ALL 33 joints + 4 end-effectors
       (shoulders, elbows, spine twist, step width, swing clearance, foot rocker) receive continuous human-prior gradients!
  3. Universal Biological Gaze Stabilization (VOR/VCR) inside r_task:
     - Rewards keeping head yaw aligned with travel heading and head roll level on the horizon.

Exports a 100% standard AMPW .bin (identical 512x512 actor) compatible with ALL CPU viewers & eval scripts.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
import torch.nn as nn

from eval_amp import KEYPOINT_SITES, load_ampw
from audit_biomechanics import rollout_amp
from pareto_gate import morph_suite
from train_amp import (
    ACT_DIM,
    AMP_DIM,
    OBS_DIM,
    AmpDiscriminator,
    RunningNorm,
    build_real_amp_transitions,
    export_ampw,
)
from train_amp_gpu import GpuAmpEnv, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_amp_mirror_maps, build_obs_mirror_maps
from muscle_biomech import compute_muscle_penalties_torch


class MultiCriticAmpActorCritic(nn.Module):
    """Standard 512x512 Actor (100% AMPW-compatible) + 4 Dedicated 256x256 Critics (Task, Posture, Style, Smooth)."""

    def __init__(self, hidden0: int = 512, hidden1: int = 512) -> None:
        super().__init__()
        self.actor_fc0 = nn.Linear(OBS_DIM, hidden0)
        self.actor_fc1 = nn.Linear(hidden0, hidden1)
        self.actor_out = nn.Linear(hidden1, ACT_DIM)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -1.8))

        def _make_critic() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(OBS_DIM, 256), nn.SiLU(),
                nn.Linear(256, 256), nn.SiLU(),
                nn.Linear(256, 1),
            )

        self.critic_task = _make_critic()
        self.critic_posture = _make_critic()
        self.critic_style = _make_critic()
        self.critic_smooth = _make_critic()

        nn.init.orthogonal_(self.actor_out.weight, gain=0.01)
        nn.init.zeros_(self.actor_out.bias)

    def actor_mean(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.silu(self.actor_fc0(x))
        h = torch.nn.functional.silu(self.actor_fc1(h))
        return self.actor_out(h)

    def critics(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.critic_task(x).squeeze(-1),
            self.critic_posture(x).squeeze(-1),
            self.critic_style(x).squeeze(-1),
            self.critic_smooth(x).squeeze(-1),
        )


def compute_decomposed_rewards(
    env: GpuAmpEnv,
    head_bid: int,
    act: torch.Tensor,
    prev_act_step: torch.Tensor,
    rf_cur: torch.Tensor,
    lf_cur: torch.Tensor,
    prev_rf: torch.Tensor,
    prev_lf: torch.Tensor,
    done_c: torch.Tensor,
    tgt_yaw_pre: torch.Tensor,
    tgt_spd_pre: torch.Tensor,
    qacc_target: float,
    prev_tau: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 3 orthogonal rewards (r_task, r_posture, r_smooth) + velocity gate so auxiliary critics NEVER reward slowing down!"""
    # --- 1) r_task: Pure Velocity + Heading Tracking ---
    tvx = tgt_spd_pre * torch.cos(tgt_yaw_pre)
    tvy = tgt_spd_pre * torch.sin(tgt_yaw_pre)
    v_err2 = (env.qvel[:, 0] - tvx) ** 2 + (env.qvel[:, 1] - tvy) ** 2
    v_err = torch.sqrt(v_err2 + 1e-8)
    r_vel = 0.45 * torch.clamp(1.0 - 0.22 * v_err, min=0.0) + 0.55 * torch.exp(-2.5 * v_err2)

    Rp = quat_to_mat_batch(env.qpos[:, 3:7])
    ch = Rp[:, 0, 0]
    sh = Rp[:, 1, 0]
    hn = torch.sqrt(ch * ch + sh * sh + 1e-8)
    ch, sh = ch / hn, sh / hn
    ty_cos, ty_sin = torch.cos(tgt_yaw_pre), torch.sin(tgt_yaw_pre)
    yaw_err = torch.acos(torch.clamp(ch * ty_cos + sh * ty_sin, -1.0, 1.0))
    r_yaw = 0.35 * torch.clamp(1.0 - yaw_err / np.pi, min=0.0) + 0.65 * torch.exp(-4.5 * yaw_err * yaw_err)
    # Zero lateral crab-drift penalty in desired heading frame
    v_lat = -ty_sin * env.qvel[:, 0] + ty_cos * env.qvel[:, 1]
    r_lat = torch.exp(-4.5 * (v_lat ** 2))
    r_task = 0.62 * r_vel + 0.24 * r_yaw + 0.14 * r_lat
    gate_vel = 0.20 + 0.80 * r_vel  # Prevents posture/style/smooth critics from cheating by slowing down!

    # --- 2) r_posture: VOR/VCR Gaze Lock + CMU ChestPitch + 3-Point Plantar Rocker ---
    Rh = quat_to_mat_batch(env.xquat[:, head_bid])
    hf_x, hf_y = Rh[:, 0, 0], Rh[:, 1, 0]
    hfn = torch.sqrt(hf_x * hf_x + hf_y * hf_y + 1e-8)
    hf_x, hf_y = hf_x / hfn, hf_y / hfn
    head_yaw_err = torch.acos(torch.clamp(hf_x * ty_cos + hf_y * ty_sin, -1.0, 1.0))
    head_roll = Rh[:, 2, 1]
    head_pitch = -Rh[:, 2, 0]
    r_gaze = torch.exp(-16.0 * head_yaw_err * head_yaw_err) * torch.exp(-12.0 * head_roll * head_roll) * torch.exp(-4.0 * head_pitch * head_pitch)

    cv = env.site_xpos[:, env.chest_sid] - env.qpos[:, 0:3]
    cvx = ch * cv[:, 0] + sh * cv[:, 1]
    chest_pitch = torch.atan2(cvx, cv[:, 2].clamp(min=0.15))
    tgt_pitch = 0.035 + 0.185 * torch.clamp((tgt_spd_pre - 1.40) / 2.0, 0.0, 1.0)
    up_z = Rp[:, 2, 2]
    r_chest = torch.exp(-18.0 * (chest_pitch - tgt_pitch) ** 2) * torch.exp(-3.0 * torch.clamp(0.95 - up_z, min=0.0))

    R_rf = quat_to_mat_batch(env.xquat[:, env.rf_bid])
    R_lf = quat_to_mat_batch(env.xquat[:, env.lf_bid])
    pf_r, pf_l = env.xpos[:, env.rf_bid], env.xpos[:, env.lf_bid]
    r_hz = pf_r[:, 2] - 0.047 * R_rf[:, 2, 0] - 0.050 * R_rf[:, 2, 2]
    r_bz = pf_r[:, 2] + 0.117 * R_rf[:, 2, 0] - 0.050 * R_rf[:, 2, 2]
    l_hz = pf_l[:, 2] - 0.047 * R_lf[:, 2, 0] - 0.050 * R_lf[:, 2, 2]
    l_bz = pf_l[:, 2] + 0.117 * R_lf[:, 2, 0] - 0.050 * R_lf[:, 2, 2]
    r_st = (torch.minimum(r_hz, r_bz) < 0.040).float()
    l_st = (torch.minimum(l_hz, l_bz) < 0.040).float()
    r_bok = torch.exp(-600.0 * torch.clamp(r_bz - 0.018, min=0.0) ** 2)
    l_bok = torch.exp(-600.0 * torch.clamp(l_bz - 0.018, min=0.0) ** 2)
    r_ho = ((r_hz < 0.035) & (r_bz > 0.042)).float() * torch.clamp((r_bz - 0.035) / 0.05, 0.0, 2.0)
    l_ho = ((l_hz < 0.035) & (l_bz > 0.042)).float() * torch.clamp((l_bz - 0.035) / 0.05, 0.0, 2.0)
    r_plantar = torch.clamp(0.5 * (r_st * r_bok + l_st * l_bok) + 0.5 * torch.exp(-2.0 * (r_ho + l_ho)), 0.0, 1.0)

    # Straight-knee stance economy (inverted-pendulum biomechanics: Walk ~8deg, Jog ~12deg, Run ~16deg; no crouch & no hyperextension!)
    q_rk = env.qpos[:, 7 + 22]
    q_lk = env.qpos[:, 7 + 29]
    kn_tgt = 0.14 + 0.14 * torch.clamp((tgt_spd_pre - 1.40) / 2.0, 0.0, 1.0)
    r_kn_r = torch.exp(-10.0 * (q_rk - kn_tgt) ** 2) * torch.exp(-25.0 * torch.clamp(0.03 - q_rk, min=0.0) ** 2)
    r_kn_l = torch.exp(-10.0 * (q_lk - kn_tgt) ** 2) * torch.exp(-25.0 * torch.clamp(0.03 - q_lk, min=0.0) ** 2)
    st_sum = r_st + l_st
    r_straight_knee = torch.where(
        st_sum > 0.5,
        (r_st * r_kn_r + l_st * r_kn_l) / st_sum.clamp(min=1.0),
        0.5 * (r_kn_r + r_kn_l),
    )

    r_posture = gate_vel * (0.34 * r_gaze + 0.24 * r_chest + 0.22 * r_plantar + 0.20 * r_straight_knee)

    # --- 3) r_smooth: Physiological Smoothness + Muscle Physiology (Hill F-V, Fatigue^3, Min Torque-Change, CoT) + Slip ---
    qacc_rms = torch.sqrt((env.qacc[:, 6:39] ** 2).mean(dim=-1) + 1e-8)
    qacc_tgt = qacc_target + 16.0 * tgt_spd_pre
    qacc_over = torch.clamp(qacc_rms - qacc_tgt, min=0.0)
    r_qacc = torch.exp(-0.00018 * (qacc_over ** 2))

    rate_sq = ((act - prev_act_step) ** 2).mean(dim=-1)
    effort_sq = ((env.act_force / env.max_force) ** 2).mean(dim=-1)
    neck_vel2 = (env.qvel[:, 12:15] ** 2).mean(dim=-1)
    if prev_tau is not None:
        mp = compute_muscle_penalties_torch(env.act_force, prev_tau, env.qvel[:, 6:39], dt=0.02)
        prev_tau.copy_(env.act_force)
        prev_tau[done_c != 0] = 0.0
        muscle_cost = (
            1.4 * torch.clamp(mp["fv_excess"], max=3.0)
            + 0.45 * torch.clamp(mp["fatigue_cubic"], max=3.0)
            + 0.012 * torch.clamp(mp["torque_rate_sq"], max=100.0)
            + 0.22 * torch.clamp(mp["mech_power_norm"], max=6.0)
        )
    else:
        muscle_cost = 0.0
    r_eff = torch.exp(-2.2 * rate_sq - 0.8 * effort_sq - 0.55 * neck_vel2 - muscle_cost)

    nr = (done_c == 0).float()
    rv = torch.sqrt(((rf_cur[:, 0] - prev_rf[:, 0]) * 50.0) ** 2 + ((rf_cur[:, 1] - prev_rf[:, 1]) * 50.0) ** 2 + 1e-8)
    lv = torch.sqrt(((lf_cur[:, 0] - prev_lf[:, 0]) * 50.0) ** 2 + ((lf_cur[:, 1] - prev_lf[:, 1]) * 50.0) ** 2 + 1e-8)
    slip_val = nr * ((rf_cur[:, 2] < 0.085).float() * rv + (lf_cur[:, 2] < 0.085).float() * lv)
    r_slip = torch.exp(-2.2 * (slip_val ** 2))

    r_smooth = gate_vel * (0.42 * r_qacc + 0.30 * r_eff + 0.28 * r_slip)
    return r_task, r_posture, r_smooth, gate_vel


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-Critic PPO + Adaptive Non-Collapsing AMP Trainer (GPU Warp 4.1).")
    p.add_argument("--timesteps", type=int, default=45_000_000)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--rollout-steps", type=int, default=16)
    p.add_argument("--lr", type=float, default=6.0e-5)
    p.add_argument("--min-lr", type=float, default=1.0e-5)
    p.add_argument("--disc-lr", type=float, default=2.0e-5)
    p.add_argument("--disc-gap-cap", type=float, default=0.85)
    p.add_argument("--std-start", type=float, default=0.09)
    p.add_argument("--std-end", type=float, default=0.022)
    p.add_argument("--w-task", type=float, default=0.35)
    p.add_argument("--w-posture", type=float, default=0.25)
    p.add_argument("--w-style", type=float, default=0.25)
    p.add_argument("--w-smooth", type=float, default=0.15)
    p.add_argument("--critic-warmup", type=int, default=40)
    p.add_argument("--sym-weight", type=float, default=25.0)
    p.add_argument("--l2c2-weight", type=float, default=0.14)
    p.add_argument("--qacc-target", type=float, default=35.0)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--init-bin", type=Path, default=None, help="Warm-start actor + RunningNorm directly from an AMPW .bin (e.g., amp_v45_eq)")
    p.add_argument("--out-dir", type=Path, default=Path("train/checkpoints/amp_mc_v33"))
    p.add_argument("--seed", type=int, default=330)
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
    clips_bin = root / "data" / "phc_clips.bin"

    act_p, act_s = build_act_mirror_maps(device)
    obs_p, obs_s = build_obs_mirror_maps(device)
    amp_p, amp_s = build_amp_mirror_maps(device)

    real_np = build_real_amp_transitions(clips_bin, 6, 12, clean=True)  # Pure straight-line Walk/Jog/Run (exclude turns!)
    real_orig = torch.from_numpy(real_np).to(device)
    real_mirr = torch.cat([real_orig[:, :AMP_DIM][:, amp_p] * amp_s, real_orig[:, AMP_DIM:][:, amp_p] * amp_s], dim=-1)
    real_trans = torch.cat([real_orig, real_mirr], dim=0)
    amp_norm = RunningNorm(AMP_DIM * 2, device)
    amp_norm.update(real_trans)

    env = GpuAmpEnv(root / "models" / "phc_humanoid.xml", clips_bin, args.num_envs, device)
    head_bid = mujoco.mj_name2id(env.mjm, mujoco.mjtObj.mjOBJ_BODY, "head")

    ac = MultiCriticAmpActorCritic(512, 512).to(device)
    disc = AmpDiscriminator(AMP_DIM * 2).to(device)
    obs_norm = RunningNorm(OBS_DIM, device)

    if args.init_bin is not None and args.init_bin.exists():
        pol_b = load_ampw(args.init_bin)
        with torch.no_grad():
            ac.actor_fc0.weight.copy_(torch.from_numpy(pol_b["w0"]).to(device))
            ac.actor_fc0.bias.copy_(torch.from_numpy(pol_b["b0"]).to(device))
            ac.actor_fc1.weight.copy_(torch.from_numpy(pol_b["w1"]).to(device))
            ac.actor_fc1.bias.copy_(torch.from_numpy(pol_b["b1"]).to(device))
            ac.actor_out.weight.copy_(torch.from_numpy(pol_b["w2"]).to(device))
            ac.actor_out.bias.copy_(torch.from_numpy(pol_b["b2"]).to(device))
            obs_norm.mean.copy_(torch.from_numpy(pol_b["obs_mean"]).to(device))
            inv_s = np.maximum(pol_b["obs_inv_std"].astype(np.float64), 1e-6)
            var_b = np.maximum((1.0 / inv_s) ** 2 - 1e-8, 1e-8).astype(np.float32)
            obs_norm.var.copy_(torch.from_numpy(var_b).to(device))
            obs_norm.count = 1e6
            obs_norm.mean.copy_(0.5 * (obs_norm.mean + obs_norm.mean[obs_p] * obs_s))
            obs_norm.var.copy_(0.5 * (obs_norm.var + obs_norm.var[obs_p]))
        print(f"Warm-started Multi-Critic AMP directly from AMPW .bin: {args.init_bin}", flush=True)
    elif args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        # Load actor weights cleanly from either single-critic or multi-critic checkpoint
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
        print(f"Resumed Multi-Critic AMP ({loaded} tensors; fresh adaptive Discriminator!) from {args.resume}", flush=True)

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)
    disc_opt = torch.optim.AdamW(disc.parameters(), lr=args.disc_lr, weight_decay=1e-3, eps=1e-5)

    N, T = args.num_envs, args.rollout_steps
    batch_size = N * T
    n_iters = max(1, (args.timesteps + batch_size - 1) // batch_size)

    raw_obs_b  = torch.empty((T, N, OBS_DIM), dtype=torch.float32, device=device)
    norm_obs_b = torch.empty((T, N, OBS_DIM), dtype=torch.float32, device=device)
    amp_s_b    = torch.empty((T, N, AMP_DIM), dtype=torch.float32, device=device)
    amp_sn_b   = torch.empty((T, N, AMP_DIM), dtype=torch.float32, device=device)
    act_b      = torch.empty((T, N, ACT_DIM), dtype=torch.float32, device=device)
    logp_b     = torch.empty((T, N), dtype=torch.float32, device=device)
    rtask_b    = torch.empty((T, N), dtype=torch.float32, device=device)
    rpost_b    = torch.empty((T, N), dtype=torch.float32, device=device)
    rsmooth_b  = torch.empty((T, N), dtype=torch.float32, device=device)
    gvel_b     = torch.empty((T, N), dtype=torch.float32, device=device)
    done_b     = torch.empty((T, N), dtype=torch.uint8, device=device)

    obs, amp_s_cur = env.get_obs_and_amp()
    print(
        f"4-CRITIC AMP-PPO (w_task={args.w_task}, w_post={args.w_posture}, w_style={args.w_style}, w_smooth={args.w_smooth}, "
        f"disc_gap_cap={args.disc_gap_cap}) | envs={N}, T={T}",
        flush=True,
    )

    t_start = time.perf_counter()
    prev_tau = torch.zeros((N, ACT_DIM), dtype=torch.float32, device=device)
    cpu_mjm = mujoco.MjModel.from_xml_path(str(root / "models" / "phc_humanoid.xml"))
    cpu_mjd = mujoco.MjData(cpu_mjm)
    cpu_sids = [mujoco.mj_name2id(cpu_mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    best_cpu_score = -1e9
    best_score = -1e9
    surv_hist, verr_hist, qa_hist = [], [], []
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

                rf_prev = env.site_xpos[:, env.rf_sid].clone()
                lf_prev = env.site_xpos[:, env.lf_sid].clone()
                prev_a = env.prev_act.clone()
                ty_pre = env.target_yaw.clone()
                ts_pre = env.target_speed.clone()
                obs, amp_s_cur, amp_sn, _, done_c, info = env.step(act)
                rf_cur = env.site_xpos[:, env.rf_sid]
                lf_cur = env.site_xpos[:, env.lf_sid]

                rt, rp, rs, gv = compute_decomposed_rewards(
                    env, head_bid, act, prev_a, rf_cur, lf_cur, rf_prev, lf_prev, done_c, ty_pre, ts_pre, args.qacc_target, prev_tau
                )
                amp_sn_b[t].copy_(amp_sn)
                rtask_b[t].copy_(rt)
                rpost_b[t].copy_(rp)
                rsmooth_b[t].copy_(rs)
                gvel_b[t].copy_(gv)
                done_b[t].copy_(done_c)
                if info:
                    surv_hist.append(info["surv"]); verr_hist.append(info["v_err"]); qa_hist.append(info["qacc"])
                    surv_hist, verr_hist, qa_hist = surv_hist[-100:], verr_hist[-100:], qa_hist[-100:]

            steps_done += batch_size

            # Non-saturating Adaptive AMP Style Reward
            fake_all = torch.cat([amp_s_b.reshape(batch_size, AMP_DIM), amp_sn_b.reshape(batch_size, AMP_DIM)], dim=-1)
            fake_n = amp_norm.normalize(fake_all)
            d_fake_eval = disc(fake_n)
            rstyle_b = gvel_b * torch.exp(-0.45 * torch.clamp(1.0 - d_fake_eval, min=0.0) ** 2).reshape(T, N)

            # 4 Independent GAEs (Zero Critic Interference!)
            flat_nobs = norm_obs_b.reshape(batch_size, OBS_DIM)
            vt, vp, vs, vm = ac.critics(flat_nobs)
            vt, vp, vs, vm = vt.reshape(T, N), vp.reshape(T, N), vs.reshape(T, N), vm.reshape(T, N)
            nvt, nvp, nvs, nvm = ac.critics(obs_norm.normalize(obs))

            def _gae(rew_s: torch.Tensor, v_s: torch.Tensor, nv_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                adv = torch.zeros_like(rew_s)
                last = torch.zeros(N, device=device)
                for tt in reversed(range(T)):
                    nv = nv_s if tt == T - 1 else v_s[tt + 1]
                    nf = (done_b[tt] != 1).float()
                    nd = (done_b[tt] == 0).float()
                    delta = rew_s[tt] + 0.99 * nv * nf - v_s[tt]
                    last = delta + 0.99 * 0.95 * nd * last
                    adv[tt] = last
                return adv, adv + v_s

            adv_t, ret_t = _gae(rtask_b, vt, nvt)
            adv_p, ret_p = _gae(rpost_b, vp, nvp)
            adv_s, ret_s = _gae(rstyle_b, vs, nvs)
            adv_m, ret_m = _gae(rsmooth_b, vm, nvm)

            def _norm_adv(a: torch.Tensor) -> torch.Tensor:
                f = a.reshape(batch_size)
                return (f - f.mean()) / (f.std() + 1e-8)

            b_adv = (
                args.w_task * _norm_adv(adv_t)
                + args.w_posture * _norm_adv(adv_p)
                + args.w_style * _norm_adv(adv_s)
                + args.w_smooth * _norm_adv(adv_m)
            )
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        # Adaptive Non-Collapsing Discriminator Update (pauses whenever d_gap > disc_gap_cap!)
        r_idx = torch.randint(0, real_trans.shape[0], (1024,), device=device)
        f_idx = torch.randint(0, batch_size, (1024,), device=device)
        with torch.no_grad():
            xr_chk = amp_norm.normalize(real_trans[r_idx])
            xf_chk = fake_n[f_idx]
            d_r_val = float(disc(xr_chk).mean().item())
            d_f_val = float(disc(xf_chk).mean().item())
            d_gap = d_r_val - d_f_val

        if d_gap < args.disc_gap_cap:
            x_real = (amp_norm.normalize(real_trans[r_idx]) + 0.10 * torch.randn((1024, AMP_DIM * 2), device=device)).requires_grad_(True)
            x_fake = fake_n[f_idx] + 0.10 * torch.randn((1024, AMP_DIM * 2), device=device)
            d_real = disc(x_real)
            d_fake = disc(x_fake)
            gp = torch.autograd.grad(d_real.sum(), x_real, create_graph=True)[0].pow(2).sum(dim=-1).mean()
            d_loss = 0.5 * ((d_real - 1.0) ** 2).mean() + 0.5 * ((d_fake + 1.0) ** 2).mean() + 10.0 * gp + 0.10 * (d_real.pow(2).mean() + d_fake.pow(2).mean())
            disc_opt.zero_grad(set_to_none=True)
            d_loss.backward()
            disc_opt.step()
            disc_steps += 1

        # Multi-Critic BF16/TF32 PPO Update
        b_obs = flat_nobs
        b_act = act_b.reshape(batch_size, ACT_DIM)
        b_olp = logp_b.reshape(batch_size)
        b_rt = ret_t.reshape(batch_size)
        b_rp = ret_p.reshape(batch_size)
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
                    pt, pp, ps, pm = ac.critics(ob_sl)
                    pt_m, pp_m, ps_m, pm_m = ac.critics(ob_mir)
                mu = mu_bf.float()
                sym_loss = ((mu_mir_bf.float() - (mu[:, act_p] * act_s)) ** 2).mean()
                l2c2_loss = ((mu_jit_bf.float() - mu) ** 2).mean()
                std = torch.exp(torch.clamp(ac.log_std, -3.8, 0.3))
                lp = -0.5 * (((b_act[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                ratio = torch.exp(torch.clamp(lp - b_olp[sl], -10.0, 10.0))
                p_loss = torch.max(-b_adv[sl] * ratio, -b_adv[sl] * torch.clamp(ratio, 0.8, 1.2)).mean()
                v_loss = (
                    0.5 * ((pt.float() - b_rt[sl]) ** 2).mean() + 0.2 * ((pt.float() - pt_m.float()) ** 2).mean()
                    + 0.5 * ((pp.float() - b_rp[sl]) ** 2).mean() + 0.2 * ((pp.float() - pp_m.float()) ** 2).mean()
                    + 0.5 * ((ps.float() - b_rs[sl]) ** 2).mean() + 0.2 * ((ps.float() - ps_m.float()) ** 2).mean()
                    + 0.5 * ((pm.float() - b_rm[sl]) ** 2).mean() + 0.2 * ((pm.float() - pm_m.float()) ** 2).mean()
                )
                p_w = 0.0 if it <= args.critic_warmup else 1.0
                loss = p_w * (p_loss + args.sym_weight * sym_loss + args.l2c2_weight * l2c2_loss) + v_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()

        flat_raw = raw_obs_b.reshape(batch_size, OBS_DIM)
        obs_norm.update(torch.cat([flat_raw, flat_raw[:, obs_p] * obs_s], dim=0))

        if it % 50 == 0 or it == n_iters:
            fps = steps_done / max(time.perf_counter() - t_start, 1e-3)
            ms = float(np.mean(surv_hist)) if surv_hist else 0.0
            mv = float(np.mean(verr_hist)) if verr_hist else 9.9
            mq = float(np.mean(qa_hist)) if qa_hist else 999.0
            rt_m, rp_m, rs_m, rm_m = float(rtask_b.mean()), float(rpost_b.mean()), float(rstyle_b.mean()), float(rsmooth_b.mean())
            print(
                f"[Step {steps_done:9d}] MC4_FPS={fps:7,.0f} ({fps/50:5,.0f}xRT) | surv={ms:5.2f}s | "
                f"r(t/p/st/sm)={rt_m:.2f}/{rp_m:.2f}/{rs_m:.2f}/{rm_m:.2f} | v_err={mv:.2f} | qacc={mq:5.1f} | "
                f"D(r/f)={d_r_val:+.2f}/{d_f_val:+.2f} (D_upd={disc_steps}/{it})",
                flush=True,
            )
            score = 10.0 * ms + 35.0 * rt_m + 35.0 * rp_m + 25.0 * rs_m + 15.0 * rm_m - 12.0 * mv
            if (it % 250 == 0 or it == n_iters) and it > args.critic_warmup:
                tmp_bin = out_dir / "_eval_tmp.bin"
                export_ampw(ac, obs_norm, tmp_bin)
                pol_ev = load_ampw(tmp_bin)
                cpu_falls, cpu_eq, cpu_leg, cpu_kn, cpu_qa, cpu_sp_ok = 0, 0.0, 0.0, 0.0, 0.0, True
                for _lbl, _spd, _vmin in (("Walk", 1.4, 1.15), ("Jog", 2.4, 2.00), ("Run", 3.4, 2.85)):
                    _fell, _m = rollout_amp(cpu_mjm, cpu_mjd, cpu_sids, pol_ev, _spd)
                    if _fell or not _m:
                        cpu_falls += 1
                    else:
                        cpu_eq = max(cpu_eq, float(_m.get("eq_rmse", 1.0)))
                        cpu_leg = max(cpu_leg, float(_m.get("leg_cyc_rmse", 99.0)))
                        cpu_kn += float(_m.get("ic_knee_mean", 50.0)) / 3.0
                        cpu_qa += float(_m.get("qacc", 200.0)) / 3.0
                        if float(_m.get("actual_speed", 0.0)) < _vmin or float(_m.get("lat_drift_ms", 1.0)) > 0.06:
                            cpu_sp_ok = False
                cpu_m7 = morph_suite(pol_ev) if (cpu_falls == 0 and cpu_sp_ok) else 0
                cpu_score = (
                    (200.0 if cpu_falls == 0 else -100.0 * cpu_falls)
                    + 50.0 * cpu_m7
                    + (40.0 if cpu_sp_ok else -20.0)
                    - 800.0 * cpu_eq
                    - 4.0 * cpu_leg
                    - 1.8 * max(0.0, cpu_kn - 15.0)
                    - 0.35 * max(0.0, cpu_qa - 65.0)
                )
                print(
                    f"    [CPU-VAL it={it}] falls={cpu_falls} morph={cpu_m7}/7 spOK={cpu_sp_ok} eq={cpu_eq:.4f} legCyc={cpu_leg:.1f}d "
                    f"icKn={cpu_kn:.1f}d qacc={cpu_qa:.1f} | cpuScore={cpu_score:.1f}",
                    flush=True,
                )
                if cpu_score > best_cpu_score:
                    best_cpu_score = cpu_score
                    torch.save({
                        "ac": ac.state_dict(), "disc": disc.state_dict(),
                        "obs_mean": obs_norm.mean.detach().cpu(), "obs_var": obs_norm.var.detach().cpu(), "obs_count": obs_norm.count,
                        "total_steps": steps_done, "best_score": cpu_score,
                    }, out_dir / "best_amp.pt")
                    export_ampw(ac, obs_norm, out_dir / "amp_policy.bin")
                    print(f"    >>> NEW BEST CPU-VALIDATED GPU AMP SAVED -> {out_dir / 'amp_policy.bin'}", flush=True)
                if tmp_bin.exists():
                    tmp_bin.unlink(missing_ok=True)
            elif best_cpu_score < -1e8 and score > best_score and surv_hist:
                best_score = score
                torch.save({
                    "ac": ac.state_dict(), "disc": disc.state_dict(),
                    "obs_mean": obs_norm.mean.detach().cpu(), "obs_var": obs_norm.var.detach().cpu(), "obs_count": obs_norm.count,
                    "total_steps": steps_done, "best_score": best_score,
                }, out_dir / "best_amp.pt")
                export_ampw(ac, obs_norm, out_dir / "amp_policy.bin")

    print(f"Done! Total time: {time.perf_counter() - t_start:.1f}s | Best score: {best_score:.1f} | Saved -> {out_dir / 'amp_policy.bin'}", flush=True)


if __name__ == "__main__":
    main()
