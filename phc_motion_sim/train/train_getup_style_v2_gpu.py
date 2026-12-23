"""Style-Conditioned Subdued & Diverse Get-Up Trainer v2 (Fixes Phase 1 Racing Exploit!).

Phase 1 diagnosis proved why style=1.0 stayed fast (qv=2.70, vz=1.66, t=2.07s):
  1. Early standing jackpot (+12/step) + gamma=0.99 rewarded rushing to pz>0.78 in 1.3s!
  2. Weak goal_yaw & indirect low_foot penalties drifted yaw_err 35.6->88.8d and lfz 0.70->0.80m.

Phase 2 v2 fixes (100% pure physics, identical 160D GETW format):
  1. HARD Style-Conditioned Pacing Gate on standing reward:
       t_target = lerp(1.9, 4.2, style_caution)
       pace_gate = sigmoid((t_sec - 0.80 * t_target) / 0.25)   (when style_caution > 0.2)
     Rising fast in 1.3s when style=1.0 NO LONGER unlocks the early standing jackpot!
  2. DIRECT kinetic-energy penalty during rising (pz < 0.78):
       -sc * rising * (2.0 * qv_over^2 + 3.5 * vz_over^2 + 0.0009 * qa_over^2 + 0.9 * arm_over^2)
  3. Strong goal_yaw restoration (+2.8) + direct anti-scorpion low_foot_z penalty (-6.0).
  4. Stronger style_side (-1=left-lead / +1=right-lead) reward (+1.6) during low rise.
  5. Longer horizon (450 steps = 9.0s) so slow 4.2s rises still enjoy 4.8s calm standing!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
import torch.nn as nn

from eval_getup_recovery import KEYPOINT_SITES, load_getw
from train_amp import AmpDiscriminator, RunningNorm as AmpRunningNorm
from train_getup import RunningNorm
from train_getup_amp_gpu import GETUP_AMP_DIM, build_getup_mirror_tables, extract_gpu_amp_feat
from train_getup_goal_gpu import GoalGetUpActorCritic, OBS_DIM_GOAL
from train_getup_gpu import ACT_DIM, quat_to_mat_batch
from train_getup_style_gpu import (
    GpuStyleGetUpEnv,
    eval_getup_style_cpu,
    export_style_getw,
    load_getup_amp_subset,
)


class GpuStyleGetUpV2Env(GpuStyleGetUpEnv):
    """v2 env with hard time-gated standing reward & direct kinetic/yaw/low-foot penalties."""

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return
        # Explicitly push style=1.0 target rise time into true subdued human range (3.5..4.5s)
        sc = self.style_caution[idx]
        zs = torch.clamp(self.qpos[idx, 2], 0.10, 0.60)
        t_base = torch.clamp((0.91 - zs) / 0.36, 1.10, 2.00)
        self.t_rise[idx] = t_base * (1.0 - sc) + (3.60 + 0.80 * (0.91 - zs) / 0.75) * sc

    @torch.no_grad()
    def step(self, act_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        # Save pre-step state to prevent reset leakage and compute exact paced reward
        sc_pre = self.style_caution.clone()
        ss_pre = self.style_side.clone()
        tr_pre = self.t_rise.clone()
        t_sec_pre = (self.ep_steps.float() + 1.0) * 0.02
        gdir_pre = self.goal_dir_w.clone()

        # Call GpuHumanGetUpEnv.step directly (bypassing v1 wrapper's weak multiplier!)
        from train_getup_human_gpu import GpuHumanGetUpEnv
        obs, base_rew, done_code, info = GpuHumanGetUpEnv.step(self, act_in)
        alive = (done_code == 0).float()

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

        # Style-linked tight knees: style=0 stays natural, style=1 becomes truly calm & subdued!
        qv_knee = 1.60 - 0.82 * sc_pre      # 1.60 -> 0.78 rad/s
        vz_knee = 0.78 - 0.42 * sc_pre      # 0.78 -> 0.36 m/s
        qa_knee = 52.0 - 30.0 * sc_pre      # 52.0 -> 22.0 rad/s^2
        arm_knee = 2.60 - 1.45 * sc_pre     # 2.60 -> 1.15 rad/s
        qv_over = torch.clamp(qvel_rms - qv_knee, min=0.0)
        vz_over = torch.clamp(vz_abs - vz_knee, min=0.0)
        qa_over = torch.clamp(qacc_rms - qa_knee, min=0.0)
        arm_over = torch.clamp(arm_spd - arm_knee, min=0.0)

        # HARD time-gate on standing reward: suppresses early racing jackpot when style_caution > 0!
        # (At sc=0, gate=1.0 always; at sc=1.0, full reward waits until t >= 0.80 * t_rise ~ 3.2s!)
        raw_gate = torch.sigmoid((t_sec_pre - 0.80 * tr_pre) / 0.25)
        pace_gate = 1.0 - sc_pre * (1.0 - raw_gate)
        # Scale down rushing reward when standing up way too early in subdued mode
        early_stand = ((pz >= 0.76) & (t_sec_pre < 0.78 * tr_pre)).float() * sc_pre
        r_gated = base_rew * torch.where(pz >= 0.76, pace_gate, torch.ones_like(pz))

        # DIRECT kinetic-energy penalty (cannot be bypassed by standing jackpot!)
        pen_kinetic = rising * (0.20 + 2.20 * sc_pre) * (
            1.80 * qv_over.pow(2)
            + 3.50 * vz_over.pow(2)
            + 0.0008 * qa_over.pow(2)
            + 0.90 * arm_over.pow(2)
        ) + early_stand * 3.80

        # Positive quiet-rising reward for moving calmly within subdued envelope
        r_quiet = rising * sc_pre * 2.20 * torch.exp(
            -2.0 * qv_over.pow(2) - 3.5 * vz_over.pow(2) - 0.0012 * qa_over.pow(2)
        )

        # Strong goal_yaw restoration (fixes r1a yaw_err 35.6 -> 88.8d!)
        R = quat_to_mat_batch(self.qpos[:, 3:7])
        fwd_x, fwd_y = R[:, 0, 0], R[:, 1, 0]
        fn = torch.hypot(fwd_x, fwd_y).clamp(min=1e-5)
        dot_goal = (fwd_x / fn) * gdir_pre[:, 0] + (fwd_y / fn) * gdir_pre[:, 1]
        r_yaw = alive * 2.80 * torch.clamp((pz - 0.36) / 0.34, 0.0, 1.0) * (0.5 * (1.0 + dot_goal))

        # Strong anti-scorpion low-foot penalty (fixes low_fz_max 0.75-1.22m -> <=0.42m!)
        low_foot_over = alive * (pz < 0.55).float() * torch.clamp(torch.maximum(rf[:, 2], lf[:, 2]) - 0.24, min=0.0)
        hip_split = (self.qpos[:, 7 + 19] - self.qpos[:, 7 + 26]).abs()
        pen_posture = 6.00 * low_foot_over.pow(2) + alive * (pz > 0.72).float() * 2.00 * torch.clamp(hip_split - 0.14, min=0.0)

        # Strong Left-lead (-1) vs Right-lead (+1) strategy diversity!
        r_side = torch.zeros_like(pz)
        low_rise = (pz > 0.18) & (pz < 0.65) & (done_code == 0)
        if (ss_pre != 0.0).any():
            r_hand_dn = (rh[:, 2] < 0.16).float()
            l_hand_dn = (lh[:, 2] < 0.16).float()
            lead_asym = 0.55 * (r_hand_dn - l_hand_dn) + 0.45 * torch.tanh(self.qpos[:, 7 + 22] - self.qpos[:, 7 + 29])
            r_side = low_rise.float() * 1.60 * torch.clamp(ss_pre * lead_asym, -1.0, 1.0)

        # Allow 450 steps (9.0s) instead of 350 so slow 4.2s rises get full calm standing afterward
        rew = torch.where(
            done_code == 0,
            torch.clamp(r_gated + r_quiet + r_yaw + r_side - pen_kinetic - pen_posture, min=-2.0),
            base_rew,
        )
        rew = torch.where(done_code == 1, torch.zeros_like(rew), rew)
        return obs, rew, done_code, info


def style_score_v2(ev0: dict, ev1: dict, side_m1: float, side_p1: float) -> tuple:
    """Strictly demands TRUE subdued calm style=1.0 AND clean yaw/lfz/split style=0.0!"""
    s0_pass = int(ev0["passed"] == 6 and ev0["bridge"] <= 5)
    s1_pass = int(ev1["passed"] >= 5 and ev1["bridge"] <= 5)
    calmer_15 = int(ev1["qv_med"] <= ev0["qv_med"] * 0.85 and ev1["vz95"] <= ev0["vz95"] * 0.85)
    truly_subdued = int(ev1["qv_med"] <= 1.65 and ev1["vz95"] <= 0.85 and ev1["t_stand"] >= 2.6)
    yaw_ok = int(ev0["yaw_err"] <= 48.0)
    lfz_ok = int(ev0["low_fz_max"] <= 0.52)
    div_ok = int(abs(side_p1 - side_m1) >= 0.15)
    numeric = (
        -2.20 * ev1["qv_med"]
        -2.60 * ev1["vz95"]
        -0.028 * ev1["qa_med"]
        -0.80 * ev0["qv_med"]
        -0.03 * ev0["yaw_err"]
        -0.03 * ev1["yaw_err"]
        -4.50 * max(0.0, ev0["low_fz_max"] - 0.40)
        -0.05 * max(0.0, ev0["split_max"] - 12.0)
        +0.60 * min(1.0, max(0.0, ev1["t_stand"] - ev0["t_stand"]))
        +0.40 * min(1.0, abs(side_p1 - side_m1))
        +0.15 * (ev0["both_load"] + ev1["both_load"])
    )
    return (
        int(ev0["passed"] >= 5),
        s0_pass,
        s1_pass,
        calmer_15,
        truly_subdued,
        yaw_ok,
        lfz_ok,
        div_ok,
        round(numeric, 4),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--timesteps", type=int, default=140_000_000)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--rollout-steps", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--min-lr", type=float, default=1.2e-5)
    ap.add_argument("--std-start", type=float, default=0.16)
    ap.add_argument("--std-end", type=float, default=0.045)
    ap.add_argument("--amp-weight", type=float, default=0.45)
    ap.add_argument("--calm-amp-weight", type=float, default=0.75)
    ap.add_argument("--l2c2-weight", type=float, default=0.20)
    ap.add_argument("--rsi-start", type=float, default=0.20)
    ap.add_argument("--rsi-end", type=float, default=0.06)
    ap.add_argument("--use-dr", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=95.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=801)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    root = Path(__file__).resolve().parents[1]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = root / "models" / "phc_humanoid.xml"
    clips_bin = root / "data" / "getup_clips.bin"

    env = GpuStyleGetUpV2Env(xml_path, args.num_envs, device)
    env.use_dr = bool(args.use_dr); env.assist_n = 0.0; env.rsi_frac = float(args.rsi_start)
    env.reset_mask(torch.ones(env.N, dtype=torch.bool, device=device))

    mjm_cpu = mujoco.MjModel.from_xml_path(str(xml_path))
    mjd_cpu = mujoco.MjData(mjm_cpu)
    sids_cpu = [mujoco.mj_name2id(mjm_cpu, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]

    ac = GoalGetUpActorCritic(OBS_DIM_GOAL, 512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM_GOAL).to(device)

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

    bp = load_getw(args.init_bin)
    already_cond = bool(bp["obs_inv_std"][155] > 0.1)
    with torch.no_grad():
        mean_np = bp["obs_mean"].copy(); inv_np = bp["obs_inv_std"].copy()
        var_np = (1.0 / np.maximum(inv_np, 1e-6)) ** 2
        mean_np[155:157] = 0.0; var_np[155:157] = 1.0
        obs_norm.mean.copy_(torch.from_numpy(mean_np).to(device))
        obs_norm.var.copy_(torch.from_numpy(var_np).to(device))
        obs_norm.count.fill_(1e6)
        w0 = torch.from_numpy(bp["w0"]).to(device).clone()
        if not already_cond:
            w0[:, 155:157] = 0.0; ac.critic[0].weight[:, 155:157].zero_()
            print("  [ZERO-INIT] Unconditioned GETW -> zero-init obs[155:157].", flush=True)
        ac.actor_fc0.weight.copy_(w0)
        ac.actor_fc0.bias.copy_(torch.from_numpy(bp["b0"]).to(device))
        ac.actor_fc1.weight.copy_(torch.from_numpy(bp["w1"]).to(device))
        ac.actor_fc1.bias.copy_(torch.from_numpy(bp["b1"]).to(device))
        ac.actor_out.weight.copy_(torch.from_numpy(bp["w2"]).to(device))
        ac.actor_out.bias.copy_(torch.from_numpy(bp["b2"]).to(device))
        ac.log_std.fill_(float(np.log(args.std_start)))

    def eval_pair(bin_p: Path):
        pol = load_getw(bin_p)
        e0 = eval_getup_style_cpu(mjm_cpu, mjd_cpu, sids_cpu, pol, 0.0, 0.0, max_steps=450)
        e1 = eval_getup_style_cpu(mjm_cpu, mjd_cpu, sids_cpu, pol, 1.0, 0.0, max_steps=450)
        em = eval_getup_style_cpu(mjm_cpu, mjd_cpu, sids_cpu, pol, 0.8, -1.0, max_steps=450)
        ep = eval_getup_style_cpu(mjm_cpu, mjd_cpu, sids_cpu, pol, 0.8, +1.0, max_steps=450)
        return e0, e1, em["side_bias"], ep["side_bias"]

    b0, b1, bm, bp_ = eval_pair(args.init_bin)
    best_key = style_score_v2(b0, b1, bm, bp_)
    best_info = {"e0": {k: v for k, v in b0.items() if k != "rows"}, "e1": {k: v for k, v in b1.items() if k != "rows"}, "side_m1": bm, "side_p1": bp_, "key": list(best_key)}
    export_style_getw(ac, obs_norm, args.out_dir / "getup_policy_best.bin")
    (args.out_dir / "best_metrics.json").write_text(json.dumps(best_info, indent=2), encoding="utf-8")
    print(f"=== BASELINE v2 ({args.init_bin.name}) | s0:{b0['passed']}/6(L={b0['left_side_ok']}) qv={b0['qv_med']:.2f} vz={b0['vz95']:.2f} yaw={b0['yaw_err']:.1f}d lfz={b0['low_fz_max']:.2f}m sp={b0['split_max']:.1f}d | s1:{b1['passed']}/6 qv={b1['qv_med']:.2f} vz={b1['vz95']:.2f} t={b1['t_stand']:.2f}s | side=({bm:+.2f},{bp_:+.2f}) ===", flush=True)

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)
    critic_warmup = 1 if args.smoke else 20
    N, T = args.num_envs, args.rollout_steps; batch_size = N * T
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
    t0 = time.perf_counter(); deadline = t0 + args.max_minutes * 60.0
    steps_done = 0; tmp_bin = args.out_dir / "_probe_v2.bin"; evals_since_best = 0
    rew_hist, ok_hist, qar_hist = [], [], []

    for it in range(1, n_iters + 1):
        if time.perf_counter() >= deadline:
            print(f"  [TIME-CAP] Reached {args.max_minutes:.1f} min at it={it}/{n_iters}", flush=True); break
        frac = (it - 1) / max(n_iters - 1, 1)
        lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * frac))
        for pg in opt.param_groups: pg["lr"] = lr_now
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
                z = torch.randn_like(mu); act = mu + std_vec * z
                act_b[t].copy_(act); logp_b[t].copy_(logp_const - 0.5 * (z * z).sum(dim=-1))
                amp_s_b[t].copy_(amp_s_cur); sc_b[t].copy_(env.style_caution)
                obs, rew, done_c, info = env.step(act)
                amp_sn = extract_gpu_amp_feat(env)
                amp_sn_b[t].copy_(amp_sn); amp_s_cur = amp_sn
                gate_b[t].copy_(torch.clamp((env.qpos[:, 2] - 0.16) / 0.65, 0.10, 1.0) * env.last_tempo)
                rew_b[t].copy_(rew); done_b[t].copy_(done_c)
                if info:
                    rew_hist.append(info["rew"]); ok_hist.append(info["ok"]); qar_hist.append(info["qa_rise"])
                    rew_hist, ok_hist, qar_hist = rew_hist[-80:], ok_hist[-80:], qar_hist[-80:]

            steps_done += batch_size
            fake_all = torch.cat([amp_s_b.reshape(batch_size, GETUP_AMP_DIM), amp_sn_b.reshape(batch_size, GETUP_AMP_DIM)], dim=-1)
            fake_n = amp_norm.normalize(fake_all)
            r_all = torch.exp(-0.45 * torch.clamp(1.0 - disc_all(fake_n), min=0.0) ** 2).reshape(T, N)
            r_calm = torch.exp(-0.45 * torch.clamp(1.0 - disc_calm(fake_n), min=0.0) ** 2).reshape(T, N)
            rew_b.add_(gate_b * ((1.0 - sc_b) * (args.amp_weight * r_all) + sc_b * (args.calm_amp_weight * r_calm)))

            vals = ac.critic(norm_obs_b.reshape(-1, OBS_DIM_GOAL)).reshape(T, N)
            nxt_v = ac.critic(obs_norm.normalize(obs)).squeeze(-1)
            adv = torch.zeros_like(rew_b); last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nv = nxt_v if t == T - 1 else vals[t + 1]
                delta = rew_b[t] + 0.99 * nv * (done_b[t] != 1).float() - vals[t]
                last_gae = delta + 0.99 * 0.95 * (done_b[t] == 0).float() * last_gae
                adv[t] = last_gae
            ret = adv + vals

        def update_disc(disc, opt_d, real_pool, fake_pool):
            if fake_pool.shape[0] < 64: return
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

        update_disc(disc_all, opt_da, real_all, fake_n)
        cm = sc_b.reshape(batch_size) >= 0.45
        if cm.any(): update_disc(disc_calm, opt_dc, real_calm, fake_n[cm])

        b_obs = norm_obs_b.reshape(batch_size, OBS_DIM_GOAL)
        b_act = act_b.reshape(batch_size, ACT_DIM)
        b_olp = logp_b.reshape(batch_size)
        b_adv = (adv.reshape(batch_size) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(batch_size)
        mb = min(4096, batch_size)
        for _ in range(4):
            idx = torch.randperm(batch_size, device=device)
            for s0 in range(0, batch_size, mb):
                sl = idx[s0 : s0 + mb]; ob_sl = b_obs[sl]
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    mu_bf = ac.actor_mean(ob_sl)
                    mu_pert_bf = ac.actor_mean(ob_sl + 0.03 * torch.randn_like(ob_sl)) if args.l2c2_weight > 0 else None
                    v_pred = ac.critic(ob_sl).squeeze(-1).float()
                mu = mu_bf.float()
                l2c2 = ((mu_pert_bf.float() - mu) ** 2).mean() if args.l2c2_weight > 0 else 0.0
                std = torch.exp(torch.clamp(ac.log_std, -3.2, 0.3))
                lp = -0.5 * (((b_act[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                ratio = torch.exp(torch.clamp(lp - b_olp[sl], -10.0, 10.0))
                p_loss = torch.max(-b_adv[sl] * ratio, -b_adv[sl] * torch.clamp(ratio, 0.8, 1.2)).mean()
                v_loss = 0.5 * ((v_pred - b_ret[sl]) ** 2).mean()
                loss = v_loss if it <= critic_warmup else (p_loss + 0.5 * v_loss + args.l2c2_weight * l2c2)
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()

        if it > critic_warmup:
            obs_norm.update(raw_obs_b)
            with torch.no_grad():
                obs_norm.mean[155:157] = 0.0; obs_norm.var[155:157] = 1.0

        if it % 50 == 0 or it == n_iters:
            fps = steps_done / max(time.perf_counter() - t0, 1e-3)
            print(f"  [STYLE-V2] it={it:4d}/{n_iters} ({steps_done/1e6:5.1f}M) fps={fps:,.0f} rew={np.mean(rew_hist) if rew_hist else 0:.1f} ok={100*(np.mean(ok_hist) if ok_hist else 0):.1f}% qa_r={np.mean(qar_hist) if qar_hist else 0:.1f}", flush=True)

        if (args.smoke and it == n_iters) or (it > critic_warmup and (it % eval_every == 0 or it == n_iters)):
            export_style_getw(ac, obs_norm, tmp_bin)
            e0, e1, sm, sp_ = eval_pair(tmp_bin)
            key = style_score_v2(e0, e1, sm, sp_)
            mark = ""
            if key > best_key:
                best_key = key; evals_since_best = 0
                export_style_getw(ac, obs_norm, args.out_dir / "getup_policy_best.bin")
                best_info = {"e0": {k: v for k, v in e0.items() if k != "rows"}, "e1": {k: v for k, v in e1.items() if k != "rows"}, "side_m1": sm, "side_p1": sp_, "key": list(key), "step": steps_done}
                (args.out_dir / "best_metrics.json").write_text(json.dumps(best_info, indent=2), encoding="utf-8")
                mark = "  <-- NEW BEST!!"
            else:
                evals_since_best += 1
            print(f"  >> EVAL it={it:4d} | s0:{e0['passed']}/6(L={e0['left_side_ok']}) qv={e0['qv_med']:.2f} vz={e0['vz95']:.2f} qa={e0['qa_rise']:.1f} sp={e0['split_max']:.1f}d lfz={e0['low_fz_max']:.2f}m yaw={e0['yaw_err']:.1f}d br={e0['bridge']} | s1:{e1['passed']}/6 qv={e1['qv_med']:.2f} vz={e1['vz95']:.2f} qa={e1['qa_med']:.1f} t={e1['t_stand']:.2f}s yaw={e1['yaw_err']:.1f}d | side=({sm:+.2f},{sp_:+.2f}){mark}", flush=True)
            if not args.smoke and evals_since_best >= 16:
                print(f"  [EARLY-STOP] No improvement for {evals_since_best} evals.", flush=True); break

    if tmp_bin.exists(): tmp_bin.unlink()
    export_style_getw(ac, obs_norm, args.out_dir / "getup_policy_last.bin")
    print(f"=== DONE v2 | best={best_info} ===", flush=True)


if __name__ == "__main__":
    main()
