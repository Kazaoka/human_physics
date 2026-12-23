"""Style-Conditioned Get-Up v3 & Subdued Specialist Trainer (160D GETW).

Fixes the EXACT root causes discovered in Phase 2 (getup_v2a/v2b):
  1. In v2, obs_inv_std[155]=1.0 was too weak AND l2c2 noise blurred obs[155:157],
     so s0 and s1 slowed down together (qv=0.48, qa=8.7, t=4.25s!) instead of separating!
     -> v3 pins obs_inv_std[155]=4.0 (so style 0->0, 1->+4.0 inside layer 0!) and
        obs_inv_std[156]=3.0 (side -1/0/+1 -> -3/0/+3!), AND zeroes l2c2 noise on [155:157]!
  2. In v2, pen_kinetic was active even at sc=0 and too harsh at sc=1 (freezing at 4/6).
     -> v3 keeps sc=0 COMPLETELY crisp (0 extra penalty, t_rise=1.5..2.0s) and uses
        calibrated subdued constraints at sc=1 (t_rise=2.9..3.6s, qv_knee=0.88, vz_knee=0.48,
        qa_knee=26.0, moderate penalty=1.05, hard split<=16d & bridge guard!).
  3. Also supports --subdued-only mode (trains a pure subdued/small-motion 160D specialist
     getup_subdued_policy.bin using ONLY calm CMU clips 0..5, 0.0 backward-compat!).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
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
from train_getup_human_gpu import GpuHumanGetUpEnv
from train_getup_style_gpu import GpuStyleGetUpEnv, eval_getup_style_cpu, load_getup_amp_subset

MAGIC_GETW = b"GETW"


def export_style_v3_getw(ac: GoalGetUpActorCritic, obs_norm: RunningNorm, out_path: Path,
                         cond_gains: tuple[float, float] = (4.0, 3.0)) -> None:
    """Export 160D GETW with crisp conditioning gain (inv_std[155]=4.0, [156]=3.0)."""
    mean = obs_norm.mean.detach().cpu().numpy().astype(np.float32).copy()
    var = obs_norm.var.detach().cpu().numpy().astype(np.float32).copy()
    mean[149:152] = 0.0; var[149:152] = 1e12
    mean[155:157] = 0.0
    mean[157:160] = 0.0; var[157:160] = 1e12
    inv_std = (1.0 / np.sqrt(var + 1e-8)).astype(np.float32)
    inv_std[149:152] = 0.0
    inv_std[155] = float(cond_gains[0])
    inv_std[156] = float(cond_gains[1])
    inv_std[157:160] = 0.0
    w0 = ac.actor_fc0.weight.detach().cpu().numpy().astype(np.float32)
    b0 = ac.actor_fc0.bias.detach().cpu().numpy().astype(np.float32)
    w1 = ac.actor_fc1.weight.detach().cpu().numpy().astype(np.float32)
    b1 = ac.actor_fc1.bias.detach().cpu().numpy().astype(np.float32)
    w2 = ac.actor_out.weight.detach().cpu().numpy().astype(np.float32)
    b2 = ac.actor_out.bias.detach().cpu().numpy().astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(MAGIC_GETW)
        f.write(struct.pack("<IIII", w0.shape[1], w0.shape[0], w1.shape[0], ACT_DIM))
        for arr in (mean, inv_std, w0, b0, w1, b1, w2, b2):
            f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())


class GpuStyleGetUpV3Env(GpuStyleGetUpEnv):
    def __init__(self, xml_path: Path, nworld: int, device: torch.device, subdued_only: bool = False) -> None:
        self.subdued_only = bool(subdued_only)
        super().__init__(xml_path, nworld, device, calm_scale=1.0)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return
        k = int(idx.numel())
        if self.subdued_only:
            # Pure subdued specialist (always calm regardless of obs[155])
            sc = torch.ones(k, device=self.device)
            ss = torch.where(torch.rand(k, device=self.device) < 0.5, -1.0, 1.0)
        else:
            # Crisp 45% (0.0) vs Subdued 55% (0.75..1.0) bimodal split for sharp conditioning!
            u = torch.rand(k, device=self.device)
            sc = torch.where(u < 0.45, torch.zeros(k, device=self.device), 0.75 + 0.25 * torch.rand(k, device=self.device))
            us = torch.rand(k, device=self.device)
            ss = torch.where(us < 0.30, 0.0, torch.where(us < 0.65, -1.0, 1.0))
        self.style_caution[idx] = sc
        self.style_side[idx] = ss
        zs = torch.clamp(self.qpos[idx, 2], 0.10, 0.60)
        t_fast = torch.clamp((0.91 - zs) / 0.40, 1.10, 1.90)
        t_slow = 2.85 + 0.75 * (0.91 - zs) / 0.75   # 2.85..3.60s (completes 6/6 cleanly!)
        self.t_rise[idx] = t_fast * (1.0 - sc) + t_slow * sc

    @torch.no_grad()
    def step(self, act_in: torch.Tensor):
        sc_pre = self.style_caution.clone()
        ss_pre = self.style_side.clone()
        tr_pre = self.t_rise.clone()
        t_sec_pre = (self.ep_steps.float() + 1.0) * 0.02
        gdir_pre = self.goal_dir_w.clone()
        obs, base_rew, done_code, info = GpuHumanGetUpEnv.step(self, act_in)
        alive = (done_code == 0).float()

        pz = self.qpos[:, 2]; sp = self.site_xpos[:, self.site_ids, :]
        rf, lf = sp[:, 7, :], sp[:, 9, :]; rh, lh = sp[:, 3, :], sp[:, 5, :]
        jqv = self.qvel[:, 6:39]
        qvel_rms = torch.sqrt((jqv ** 2).mean(dim=-1) + 1e-8)
        qacc_rms = torch.sqrt((self.qacc[:, 6:39] ** 2).mean(dim=-1) + 1e-8)
        vz_abs = self.qvel[:, 2].abs()
        arm_spd = jqv[:, 9:19].abs().mean(dim=-1)
        rising = (pz < 0.78).float() * alive

        # ZERO kinetic penalty at sc=0 -> keeps s0 crisp 6/6! Calibrated subdued governor at sc=1!
        qv_over = torch.clamp(qvel_rms - 0.88, min=0.0)
        vz_over = torch.clamp(vz_abs - 0.48, min=0.0)
        qa_over = torch.clamp(qacc_rms - 26.0, min=0.0)
        arm_over = torch.clamp(arm_spd - 1.35, min=0.0)

        pace_gate = 1.0 - sc_pre * (1.0 - torch.sigmoid((t_sec_pre - 0.78 * tr_pre) / 0.25))
        r_gated = base_rew * torch.where(pz >= 0.76, pace_gate, torch.ones_like(pz))

        pen_kinetic = sc_pre * rising * (
            1.05 * qv_over.pow(2)
            + 2.00 * vz_over.pow(2)
            + 0.00045 * qa_over.pow(2)
            + 0.55 * arm_over.pow(2)
        ) + ((pz >= 0.76) & (t_sec_pre < 0.72 * tr_pre)).float() * sc_pre * 2.20

        r_quiet = sc_pre * rising * 1.45 * torch.exp(-1.5 * qv_over.pow(2) - 2.2 * vz_over.pow(2) - 0.0008 * qa_over.pow(2))

        # Preserve goal_yaw, tight standing split, and low feet across BOTH styles!
        R = quat_to_mat_batch(self.qpos[:, 3:7])
        fwd_x, fwd_y = R[:, 0, 0], R[:, 1, 0]
        fn = torch.hypot(fwd_x, fwd_y).clamp(min=1e-5)
        dot_goal = (fwd_x / fn) * gdir_pre[:, 0] + (fwd_y / fn) * gdir_pre[:, 1]
        r_yaw = alive * 2.40 * torch.clamp((pz - 0.36) / 0.34, 0.0, 1.0) * (0.5 * (1.0 + dot_goal))

        low_foot_over = alive * (pz < 0.55).float() * torch.clamp(torch.maximum(rf[:, 2], lf[:, 2]) - 0.25, min=0.0)
        hip_split = (self.qpos[:, 7 + 19] - self.qpos[:, 7 + 26]).abs()
        pen_posture = 5.00 * low_foot_over.pow(2) + alive * (pz > 0.72).float() * 2.60 * torch.clamp(hip_split - 0.13, min=0.0)

        r_side = torch.zeros_like(pz)
        low_rise = (pz > 0.18) & (pz < 0.65) & (done_code == 0)
        if (ss_pre != 0.0).any():
            r_hand_dn = (rh[:, 2] < 0.16).float(); l_hand_dn = (lh[:, 2] < 0.16).float()
            lead_asym = 0.55 * (r_hand_dn - l_hand_dn) + 0.45 * torch.tanh(self.qpos[:, 7 + 22] - self.qpos[:, 7 + 29])
            r_side = low_rise.float() * 1.40 * torch.clamp(ss_pre * lead_asym, -1.0, 1.0)

        rew = torch.where(
            done_code == 0,
            torch.clamp(r_gated + r_quiet + r_yaw + r_side - pen_kinetic - pen_posture, min=-1.5),
            base_rew,
        )
        rew = torch.where(done_code == 1, torch.zeros_like(rew), rew)
        return obs, rew, done_code, info


def score_v3(e0: dict, e1: dict, sm: float, sp_: float, subdued_only: bool) -> tuple:
    if subdued_only:
        ok6 = int(e1["passed"] == 6 and e1["bridge"] <= 5)
        ok5 = int(e1["passed"] >= 5 and e1["bridge"] <= 6)
        calmer = int(e1["qv_med"] <= 1.50 and e1["vz95"] <= 0.85)
        yaw_ok = int(e1["yaw_err"] <= 50.0)
        num = (-2.4*e1["qv_med"] - 2.6*e1["vz95"] - 0.03*e1["qa_med"] - 0.025*e1["yaw_err"]
               - 0.04*max(0.0, e1["split_max"]-14.0) - 3.0*max(0.0, e1["low_fz_max"]-0.46)
               + 0.35*min(1.0, abs(sp_-sm)) + 0.15*e1["both_load"])
        return (ok5, ok6, calmer, yaw_ok, round(num, 4))
    else:
        s0_ok = int(e0["passed"] == 6 and e0["bridge"] <= 5)
        s1_ok = int(e1["passed"] == 6 and e1["bridge"] <= 5)
        sep = int(e1["qv_med"] <= e0["qv_med"] * 0.82 and e1["vz95"] <= e0["vz95"] * 0.85)
        calm_ok = int(e1["qv_med"] <= 1.55 and e1["vz95"] <= 0.88)
        div_ok = int(abs(sp_ - sm) >= 0.15)
        num = (-2.2*e1["qv_med"] - 2.4*e1["vz95"] - 0.025*e1["qa_med"] - 0.025*e0["yaw_err"]
               - 3.5*max(0.0, e0["low_fz_max"]-0.45) - 0.04*max(0.0, e0["split_max"]-14.0)
               + 0.5*min(1.0, max(0.0, e0["qv_med"]-e1["qv_med"])) + 0.35*min(1.0, abs(sp_-sm)))
        return (s0_ok, int(e1["passed"] >= 5), s1_ok, sep, calm_ok, div_ok, round(num, 4))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--subdued-only", action="store_true")
    ap.add_argument("--timesteps", type=int, default=140_000_000)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--std-start", type=float, default=0.16)
    ap.add_argument("--std-end", type=float, default=0.045)
    ap.add_argument("--max-minutes", type=float, default=90.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=901)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda"); root = Path(__file__).resolve().parents[1]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = root / "models" / "phc_humanoid.xml"; clips_bin = root / "data" / "getup_clips.bin"

    env = GpuStyleGetUpV3Env(xml_path, args.num_envs, device, subdued_only=args.subdued_only)
    env.assist_n = 0.0; env.rsi_frac = 0.18
    env.reset_mask(torch.ones(env.N, dtype=torch.bool, device=device))

    mjm_cpu = mujoco.MjModel.from_xml_path(str(xml_path))
    mjd_cpu = mujoco.MjData(mjm_cpu)
    sids_cpu = [mujoco.mj_name2id(mjm_cpu, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]

    ac = GoalGetUpActorCritic(OBS_DIM_GOAL, 512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM_GOAL).to(device)
    gains = (1.0, 3.0) if args.subdued_only else (4.0, 3.0)

    _, _, _, _, amp_p, amp_s = build_getup_mirror_tables(device)
    def make_pool(cids):
        raw = torch.from_numpy(load_getup_amp_subset(clips_bin, cids, 900)).to(device)
        mir = torch.cat([raw[:, :GETUP_AMP_DIM][:, amp_p] * amp_s, raw[:, GETUP_AMP_DIM:][:, amp_p] * amp_s], dim=-1)
        return torch.cat([raw, mir], dim=0)

    real_all = make_pool(list(range(9)))
    real_calm = make_pool(list(range(6)))
    amp_norm = AmpRunningNorm(GETUP_AMP_DIM * 2, device); amp_norm.update(real_all)
    disc_all = AmpDiscriminator(GETUP_AMP_DIM * 2).to(device)
    disc_calm = AmpDiscriminator(GETUP_AMP_DIM * 2).to(device)
    opt_da = torch.optim.AdamW(disc_all.parameters(), lr=1.5e-5, weight_decay=1e-3, eps=1e-5)
    opt_dc = torch.optim.AdamW(disc_calm.parameters(), lr=1.5e-5, weight_decay=1e-3, eps=1e-5)

    bp = load_getw(args.init_bin)
    already_cond = bool(bp["obs_inv_std"][155] > 0.5)
    with torch.no_grad():
        mean_np = bp["obs_mean"].copy(); inv_np = bp["obs_inv_std"].copy()
        var_np = (1.0 / np.maximum(inv_np, 1e-6)) ** 2
        mean_np[155:157] = 0.0
        var_np[155] = 1.0 / (gains[0] ** 2)
        var_np[156] = 1.0 / (gains[1] ** 2)
        obs_norm.mean.copy_(torch.from_numpy(mean_np).to(device))
        obs_norm.var.copy_(torch.from_numpy(var_np).to(device))
        obs_norm.count.fill_(1e6)
        w0 = torch.from_numpy(bp["w0"]).to(device).clone()
        if not already_cond:
            w0[:, 155:157] = 0.0; ac.critic[0].weight[:, 155:157].zero_()
            print(f"  [ZERO-INIT] gains={gains} subdued_only={args.subdued_only}", flush=True)
        ac.actor_fc0.weight.copy_(w0)
        ac.actor_fc0.bias.copy_(torch.from_numpy(bp["b0"]).to(device))
        ac.actor_fc1.weight.copy_(torch.from_numpy(bp["w1"]).to(device))
        ac.actor_fc1.bias.copy_(torch.from_numpy(bp["b1"]).to(device))
        ac.actor_out.weight.copy_(torch.from_numpy(bp["w2"]).to(device))
        ac.actor_out.bias.copy_(torch.from_numpy(bp["b2"]).to(device))
        ac.log_std.fill_(float(np.log(args.std_start)))

    def eval_pair(p: Path):
        pol = load_getw(p)
        e0 = eval_getup_style_cpu(mjm_cpu, mjd_cpu, sids_cpu, pol, 0.0, 0.0, max_steps=450)
        e1 = eval_getup_style_cpu(mjm_cpu, mjd_cpu, sids_cpu, pol, 1.0, 0.0, max_steps=450)
        em = eval_getup_style_cpu(mjm_cpu, mjd_cpu, sids_cpu, pol, 1.0, -1.0, max_steps=450)
        ep = eval_getup_style_cpu(mjm_cpu, mjd_cpu, sids_cpu, pol, 1.0, +1.0, max_steps=450)
        return e0, e1, em["side_bias"], ep["side_bias"]

    b0, b1, bm, bp_ = eval_pair(args.init_bin)
    best_key = score_v3(b0, b1, bm, bp_, args.subdued_only)
    best_info = {"e0": {k: v for k, v in b0.items() if k != "rows"}, "e1": {k: v for k, v in b1.items() if k != "rows"}, "side_m1": bm, "side_p1": bp_, "key": list(best_key)}
    export_style_v3_getw(ac, obs_norm, args.out_dir / "getup_policy_best.bin", gains)
    (args.out_dir / "best_metrics.json").write_text(json.dumps(best_info, indent=2), encoding="utf-8")
    tag = "SUBDUED" if args.subdued_only else "STYLE-V3"
    print(f"=== BASE [{tag}] ({args.init_bin.name}) | s0:{b0['passed']}/6 qv={b0['qv_med']:.2f} vz={b0['vz95']:.2f} yaw={b0['yaw_err']:.1f}d | s1:{b1['passed']}/6 qv={b1['qv_med']:.2f} vz={b1['vz95']:.2f} t={b1['t_stand']:.2f}s | side=({bm:+.2f},{bp_:+.2f}) ===", flush=True)

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)
    critic_warmup = 1 if args.smoke else 20
    N, T = args.num_envs, 16; batch_size = N * T
    n_iters = 3 if args.smoke else max(1, (args.timesteps + batch_size - 1) // batch_size)
    eval_every = 2 if args.smoke else args.eval_every

    raw_obs_b = torch.empty((T, N, OBS_DIM_GOAL), device=device)
    norm_obs_b = torch.empty((T, N, OBS_DIM_GOAL), device=device)
    act_b = torch.empty((T, N, ACT_DIM), device=device)
    logp_b = torch.empty((T, N), device=device)
    rew_b = torch.empty((T, N), device=device)
    done_b = torch.empty((T, N), dtype=torch.uint8, device=device)
    amp_s_b = torch.empty((T, N, GETUP_AMP_DIM), device=device)
    amp_sn_b = torch.empty((T, N, GETUP_AMP_DIM), device=device)
    gate_b = torch.empty((T, N), device=device)
    sc_b = torch.empty((T, N), device=device)
    amp_s_cur = extract_gpu_amp_feat(env); obs = env.get_obs()
    t0 = time.perf_counter(); deadline = t0 + args.max_minutes * 60.0
    steps_done = 0; tmp_bin = args.out_dir / "_probe_v3.bin"; evals_since_best = 0
    ok_hist, qar_hist = [], []

    for it in range(1, n_iters + 1):
        if time.perf_counter() >= deadline:
            print(f"  [TIME-CAP] {args.max_minutes:.1f} min", flush=True); break
        frac = (it - 1) / max(n_iters - 1, 1)
        for pg in opt.param_groups: pg["lr"] = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * frac))
        std_now = args.std_end + 0.5 * (args.std_start - args.std_end) * (1.0 + np.cos(np.pi * frac))
        env.rsi_frac = float(0.18 + (0.06 - 0.18) * frac)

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
                    ok_hist.append(info["ok"]); qar_hist.append(info["qa_rise"])
                    ok_hist, qar_hist = ok_hist[-80:], qar_hist[-80:]

            steps_done += batch_size
            fake_n = amp_norm.normalize(torch.cat([amp_s_b.reshape(batch_size, GETUP_AMP_DIM), amp_sn_b.reshape(batch_size, GETUP_AMP_DIM)], dim=-1))
            r_all = torch.exp(-0.45 * torch.clamp(1.0 - disc_all(fake_n), min=0.0) ** 2).reshape(T, N)
            r_calm = torch.exp(-0.45 * torch.clamp(1.0 - disc_calm(fake_n), min=0.0) ** 2).reshape(T, N)
            rew_b.add_(gate_b * ((1.0 - sc_b) * (0.45 * r_all) + sc_b * (0.78 * r_calm)))

            vals = ac.critic(norm_obs_b.reshape(-1, OBS_DIM_GOAL)).reshape(T, N)
            nxt_v = ac.critic(obs_norm.normalize(obs)).squeeze(-1)
            adv = torch.zeros_like(rew_b); lg = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nv = nxt_v if t == T - 1 else vals[t + 1]
                lg = (rew_b[t] + 0.99 * nv * (done_b[t] != 1).float() - vals[t]) + 0.99 * 0.95 * (done_b[t] == 0).float() * lg
                adv[t] = lg
            ret = adv + vals

        def upd_d(disc, opt_d, rp, fp):
            if fp.shape[0] < 64: return
            bs_d = min(1024, fp.shape[0])
            ri = torch.randint(0, rp.shape[0], (bs_d,), device=device); fi = torch.randint(0, fp.shape[0], (bs_d,), device=device)
            with torch.no_grad():
                gap = float(disc(amp_norm.normalize(rp[ri])).mean() - disc(fp[fi]).mean())
            if gap < 0.85:
                xr = (amp_norm.normalize(rp[ri]) + 0.10 * torch.randn((bs_d, GETUP_AMP_DIM * 2), device=device)).requires_grad_(True)
                xf = fp[fi] + 0.10 * torch.randn((bs_d, GETUP_AMP_DIM * 2), device=device)
                dr, df = disc(xr), disc(xf)
                gp = torch.autograd.grad(dr.sum(), xr, create_graph=True)[0].pow(2).sum(dim=-1).mean()
                opt_d.zero_grad(set_to_none=True)
                (0.5*((dr-1.0)**2).mean()+0.5*((df+1.0)**2).mean()+10.0*gp+0.10*(dr.pow(2).mean()+df.pow(2).mean())).backward()
                opt_d.step()

        if not args.subdued_only:
            upd_d(disc_all, opt_da, real_all, fake_n)
        cm = sc_b.reshape(batch_size) >= 0.45
        if cm.any(): upd_d(disc_calm, opt_dc, real_calm, fake_n[cm])

        b_obs = norm_obs_b.reshape(batch_size, OBS_DIM_GOAL); b_act = act_b.reshape(batch_size, ACT_DIM)
        b_olp = logp_b.reshape(batch_size); b_adv = (adv.reshape(batch_size) - adv.mean()) / (adv.std() + 1e-8); b_ret = ret.reshape(batch_size)
        mb = min(4096, batch_size)
        for _ in range(4):
            idx = torch.randperm(batch_size, device=device)
            for s0 in range(0, batch_size, mb):
                sl = idx[s0:s0+mb]; ob_sl = b_obs[sl]
                # ZERO l2c2 noise on obs[155:157] so smoothness loss NEVER blurs style conditioning!
                pert = 0.03 * torch.randn_like(ob_sl); pert[:, 155:157] = 0.0
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    mu_bf = ac.actor_mean(ob_sl); mu_p_bf = ac.actor_mean(ob_sl + pert)
                    v_pred = ac.critic(ob_sl).squeeze(-1).float()
                mu = mu_bf.float(); l2c2 = ((mu_p_bf.float() - mu) ** 2).mean()
                std = torch.exp(torch.clamp(ac.log_std, -3.2, 0.3))
                lp = -0.5 * (((b_act[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                ratio = torch.exp(torch.clamp(lp - b_olp[sl], -10.0, 10.0))
                p_loss = torch.max(-b_adv[sl] * ratio, -b_adv[sl] * torch.clamp(ratio, 0.8, 1.2)).mean()
                v_loss = 0.5 * ((v_pred - b_ret[sl]) ** 2).mean()
                loss = v_loss if it <= critic_warmup else (p_loss + 0.5 * v_loss + 0.18 * l2c2)
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()

        if it > critic_warmup:
            obs_norm.update(raw_obs_b)
            with torch.no_grad():
                obs_norm.mean[155:157] = 0.0
                obs_norm.var[155] = 1.0 / (gains[0] ** 2)
                obs_norm.var[156] = 1.0 / (gains[1] ** 2)

        if it % 50 == 0 or it == n_iters:
            fps = steps_done / max(time.perf_counter() - t0, 1e-3)
            print(f"  [{tag}] it={it:4d}/{n_iters} ({steps_done/1e6:5.1f}M) fps={fps:,.0f} ok={100*(np.mean(ok_hist) if ok_hist else 0):.1f}% qa_r={np.mean(qar_hist) if qar_hist else 0:.1f}", flush=True)

        if (args.smoke and it == n_iters) or (it > critic_warmup and (it % eval_every == 0 or it == n_iters)):
            export_style_v3_getw(ac, obs_norm, tmp_bin, gains)
            e0, e1, sm, sp_ = eval_pair(tmp_bin)
            key = score_v3(e0, e1, sm, sp_, args.subdued_only); mark = ""
            if key > best_key:
                best_key = key; evals_since_best = 0
                export_style_v3_getw(ac, obs_norm, args.out_dir / "getup_policy_best.bin", gains)
                best_info = {"e0": {k: v for k, v in e0.items() if k != "rows"}, "e1": {k: v for k, v in e1.items() if k != "rows"}, "side_m1": sm, "side_p1": sp_, "key": list(key), "step": steps_done}
                (args.out_dir / "best_metrics.json").write_text(json.dumps(best_info, indent=2), encoding="utf-8")
                mark = "  <-- NEW BEST!!"
            else:
                evals_since_best += 1
            print(f"  >> EVAL it={it:4d} | s0:{e0['passed']}/6 qv={e0['qv_med']:.2f} vz={e0['vz95']:.2f} qa={e0['qa_rise']:.1f} sp={e0['split_max']:.1f}d lfz={e0['low_fz_max']:.2f}m yaw={e0['yaw_err']:.1f}d br={e0['bridge']} | s1:{e1['passed']}/6 qv={e1['qv_med']:.2f} vz={e1['vz95']:.2f} qa={e1['qa_med']:.1f} t={e1['t_stand']:.2f}s sp={e1['split_max']:.1f}d br={e1['bridge']} | side=({sm:+.2f},{sp_:+.2f}){mark}", flush=True)
            if not args.smoke and evals_since_best >= 16:
                print(f"  [EARLY-STOP] {evals_since_best} evals", flush=True); break

    if tmp_bin.exists(): tmp_bin.unlink()
    export_style_v3_getw(ac, obs_norm, args.out_dir / "getup_policy_last.bin", gains)
    print(f"=== DONE [{tag}] | best={best_info} ===", flush=True)


if __name__ == "__main__":
    main()
