"""CPU + GPU Hybrid Parallel Autonomous AMP Trainer (16-Thread C++17 AVX2 + RTX 3060 Ti MuJoCo Warp 4.1).

Saturates BOTH CPU (16 threads, ~85-95%) AND GPU (RTX 3060 Ti, ~90-98%) simultaneously:
  - GPU Stream (MuJoCo Warp 4.1, N_gpu=1024..2048): Ultra-high-throughput zero-copy flat-ground + heavy 360-deg shoves/trips
  - CPU Stream (C++17 AVX2 amp_vec_env.dll, N_cpu=384..512, 16 threads): Full 5-body morphology randomization + uneven bumps
    + +/-4 deg slopes + slippery turf randomization, running concurrently via GIL-releasing ctypes on a worker thread!
  - Both streams finish each rollout in lockstep (~130 ms), merge into ONE unified LSGAN-AMP + BF16/TF32 PPO update,
    and export a 100% CPU-viewer-compatible AMPW .bin policy.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn

from train_amp import (
    ACT_DIM,
    AMP_DIM,
    OBS_DIM,
    AmpActorCritic,
    AmpDiscriminator,
    AmpSlot,
    AmpVecEnv,
    RunningNorm,
    build_real_amp_transitions,
    export_ampw,
)
from train_amp_gpu import GpuAmpEnv
from train_amp_sym_gpu import build_act_mirror_maps, build_amp_mirror_maps, build_obs_mirror_maps


def pack_cpu_weights(ac: AmpActorCritic, obs_norm: RunningNorm) -> dict[str, np.ndarray]:
    om = obs_norm.mean.detach().cpu().numpy().astype(np.float32, copy=True)
    ois = (1.0 / np.sqrt(obs_norm.var.detach().cpu().numpy() + 1e-8)).astype(np.float32, copy=True)
    return {
        "obs_mean": np.ascontiguousarray(om),
        "obs_inv_std": np.ascontiguousarray(ois),
        "aw0": np.ascontiguousarray(ac.actor_fc0.weight.detach().cpu().numpy().astype(np.float32)),
        "ab0": np.ascontiguousarray(ac.actor_fc0.bias.detach().cpu().numpy().astype(np.float32)),
        "aw1": np.ascontiguousarray(ac.actor_fc1.weight.detach().cpu().numpy().astype(np.float32)),
        "ab1": np.ascontiguousarray(ac.actor_fc1.bias.detach().cpu().numpy().astype(np.float32)),
        "aw2": np.ascontiguousarray(ac.actor_out.weight.detach().cpu().numpy().astype(np.float32)),
        "ab2": np.ascontiguousarray(ac.actor_out.bias.detach().cpu().numpy().astype(np.float32)),
        "log_std": np.ascontiguousarray(ac.log_std.detach().cpu().numpy().astype(np.float32)),
    }


@torch.no_grad()
def apply_upright_shaping_to_cpu_rew(cpu_raw_obs: torch.Tensor, cpu_trew: torch.Tensor) -> torch.Tensor:
    """Apply the same CMU-calibrated speed-proportional chest-pitch & tall-walk shaping on GPU to CPU rollout transitions.
    Obs layout (149D):
      [0]     = h_rel (pz_n)
      [1..6]  = r6 (c0, c2 -> c2[2] = up_z at idx 6)
      [13..45]= jq (33D): ab_y=14, ab_x=15, sp_y=17, sp_x=18
      [79..81]= head_kpt in heading frame (hx, hy, hz)
      [82..84]= chest_kpt in heading frame (cx, cy, cz)
      [147]   = target_speed
    """
    h_rel = cpu_raw_obs[..., 0]
    up_z = cpu_raw_obs[..., 6]
    ab_y = cpu_raw_obs[..., 14]
    ab_x = cpu_raw_obs[..., 15]
    sp_y = cpu_raw_obs[..., 17]
    sp_x = cpu_raw_obs[..., 18]
    hy = cpu_raw_obs[..., 80]
    cx = cpu_raw_obs[..., 82]
    cz = cpu_raw_obs[..., 84]
    tgt_spd = cpu_raw_obs[..., 147]

    chest_pitch = torch.atan2(cx, cz.clamp(min=0.15))
    tgt_pitch = 0.035 + 0.185 * torch.clamp((tgt_spd - 1.40) / 2.0, 0.0, 1.0)  # 2.0deg walk -> 9.5deg jog -> 12.6deg run
    lean2 = (chest_pitch - tgt_pitch) ** 2 + 1.8 * (hy ** 2)
    walk_mask = (tgt_spd < 1.85).float()
    spine_lat2 = 1.5 * (ab_x ** 2 + sp_x ** 2)
    spine_sag2 = walk_mask * (ab_y ** 2 + sp_y ** 2)
    crouch2 = walk_mask * torch.clamp(0.905 - h_rel, min=0.0) ** 2
    r_up = torch.exp(-16.0 * lean2) * torch.exp(-2.5 * torch.clamp(0.95 - up_z, min=0.0))
    pen = 2.00 * torch.clamp(lean2, max=0.5) + 0.35 * torch.clamp(spine_lat2 + spine_sag2, max=1.0) + 1.20 * crouch2
    return torch.clamp(0.80 * cpu_trew + 0.22 * r_up - pen, min=0.0)


def main() -> None:
    p = argparse.ArgumentParser(description="CPU + GPU Hybrid Parallel Autonomous AMP-PPO Trainer.")
    p.add_argument("--timesteps", type=int, default=40_000_000)
    p.add_argument("--gpu-envs", type=int, default=1024)
    p.add_argument("--cpu-envs", type=int, default=384)
    p.add_argument("--cpu-threads", type=int, default=16)
    p.add_argument("--rollout-steps", type=int, default=16)
    p.add_argument("--lr", type=float, default=7.0e-5)
    p.add_argument("--min-lr", type=float, default=1.0e-5)
    p.add_argument("--disc-lr", type=float, default=2.0e-5)
    p.add_argument("--std-start", type=float, default=0.085)
    p.add_argument("--std-end", type=float, default=0.035)
    p.add_argument("--style-weight", type=float, default=0.42)
    p.add_argument("--sym-weight", type=float, default=16.0)
    p.add_argument("--l2c2-weight", type=float, default=0.10)
    p.add_argument("--slip-weight", type=float, default=0.18)
    p.add_argument("--qacc-target", type=float, default=65.0)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--clean-ref", action="store_true", help="Use straightaway-filtered locomotion-only CMU refs (no baseball/turns) + fresh discriminator")
    p.add_argument("--keep-disc", action="store_true", help="Reload converged discriminator from --resume even when --clean-ref is set")
    p.add_argument("--out-dir", type=Path, default=Path("train/checkpoints/amp_hybrid_v17"))
    p.add_argument("--seed", type=int, default=160)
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
    xml_path = root / "models" / "phc_humanoid.xml"
    clips_bin = root / "data" / "phc_clips.bin"
    dll_path = root / "runtime_cpp" / "amp_vec_env.dll"

    act_p, act_s = build_act_mirror_maps(device)
    obs_p, obs_s = build_obs_mirror_maps(device)
    amp_p, amp_s_tbl = build_amp_mirror_maps(device)

    # Mirror-augmented real human mocap transitions on GPU
    real_np = build_real_amp_transitions(clips_bin, 6, 13, clean=args.clean_ref)
    real_orig = torch.from_numpy(real_np).to(device)
    real_mirr = torch.cat([real_orig[:, :AMP_DIM][:, amp_p] * amp_s_tbl, real_orig[:, AMP_DIM:][:, amp_p] * amp_s_tbl], dim=-1)
    real_trans = torch.cat([real_orig, real_mirr], dim=0)
    amp_norm = RunningNorm(AMP_DIM * 2, device)
    amp_norm.update(real_trans)

    # Launch BOTH GPU MuJoCo Warp env AND 16-Thread C++17 AVX2 CPU env!
    gpu_env = GpuAmpEnv(xml_path, clips_bin, args.gpu_envs, device)
    cpu_env = AmpVecEnv(
        xml_path, clips_bin, dll_path,
        num_envs=args.cpu_envs, num_threads=args.cpu_threads,
        clip_lo=6, clip_hi=13, use_morph_rand=True, seed=args.seed + 777,
    )
    cpu_env.reset()

    ac = AmpActorCritic(512, 512).to(device)
    disc = AmpDiscriminator(AMP_DIM * 2).to(device)
    obs_norm = RunningNorm(OBS_DIM, device)
    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        ac.load_state_dict(ck["ac"])
        if "disc" in ck and (not args.clean_ref or args.keep_disc):
            disc.load_state_dict(ck["disc"])
        if "obs_mean" in ck:
            m = ck["obs_mean"].to(device)
            v = ck["obs_var"].to(device)
            obs_norm.mean.copy_(m.mean(dim=0) if m.ndim == 2 else m)
            obs_norm.var.copy_(v.mean(dim=0) if v.ndim == 2 else v)
            obs_norm.count = float(ck.get("obs_count", 1e6))
            obs_norm.mean.copy_(0.5 * (obs_norm.mean + obs_norm.mean[obs_p] * obs_s))
            obs_norm.var.copy_(0.5 * (obs_norm.var + obs_norm.var[obs_p]))
        print(f"Resumed & symmetrized Hybrid CPU+GPU AMP from {args.resume}", flush=True)

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)
    disc_opt = torch.optim.Adam(disc.parameters(), lr=args.disc_lr, eps=1e-5, fused=True)

    Ng, Nc, T = args.gpu_envs, args.cpu_envs, args.rollout_steps
    Ntot = Ng + Nc
    batch_g = Ng * T
    batch_c = Nc * T
    batch_tot = Ntot * T
    n_iters = max(1, (args.timesteps + batch_tot - 1) // batch_tot)

    # Pre-allocated GPU rollout buffers + CPU pinned-memory slot
    g_raw_obs  = torch.empty((T, Ng, OBS_DIM), dtype=torch.float32, device=device)
    g_norm_obs = torch.empty((T, Ng, OBS_DIM), dtype=torch.float32, device=device)
    g_amp_s    = torch.empty((T, Ng, AMP_DIM), dtype=torch.float32, device=device)
    g_amp_sn   = torch.empty((T, Ng, AMP_DIM), dtype=torch.float32, device=device)
    g_act      = torch.empty((T, Ng, ACT_DIM), dtype=torch.float32, device=device)
    g_logp     = torch.empty((T, Ng), dtype=torch.float32, device=device)
    g_trew     = torch.empty((T, Ng), dtype=torch.float32, device=device)
    g_done     = torch.empty((T, Ng), dtype=torch.uint8, device=device)
    cpu_slot   = AmpSlot(T, Nc)

    obs_g, amp_s_g = gpu_env.get_obs_and_amp()
    # Pre-calibrate fresh discriminator on resumed policy before actor updates (eliminates style-reward shock!)
    if args.clean_ref and args.resume is not None and not args.keep_disc:
        with torch.no_grad():
            pre_s, pre_sn = [], []
            og_p, as_p = obs_g.clone(), amp_s_g.clone()
            for _ in range(16):
                n_p = obs_norm.normalize(og_p)
                mu_p = ac.actor_mean(n_p)
                pre_s.append(as_p)
                og_p, as_p, asn_p, _, _, _ = gpu_env.step(mu_p)
                pre_sn.append(asn_p)
            pre_fake = amp_norm.normalize(torch.cat([torch.cat(pre_s, 0), torch.cat(pre_sn, 0)], dim=-1))
        for _ in range(120):
            ri = torch.randint(0, real_trans.shape[0], (1024,), device=device)
            fi = torch.randint(0, pre_fake.shape[0], (1024,), device=device)
            with torch.no_grad():
                gap = float(disc(amp_norm.normalize(real_trans[ri])).mean() - disc(pre_fake[fi]).mean())
            if gap >= 0.75:
                break
            xr = (amp_norm.normalize(real_trans[ri]) + 0.08 * torch.randn((1024, AMP_DIM * 2), device=device)).requires_grad_(True)
            xf = pre_fake[fi] + 0.08 * torch.randn((1024, AMP_DIM * 2), device=device)
            dr, df = disc(xr), disc(xf)
            gp = torch.autograd.grad(dr.sum(), xr, create_graph=True)[0].pow(2).sum(dim=-1).mean()
            dl = 0.5 * ((dr - 1.0) ** 2).mean() + 0.5 * ((df + 1.0) ** 2).mean() + 8.0 * gp + 0.08 * (dr.pow(2).mean() + df.pow(2).mean())
            disc_opt.zero_grad(set_to_none=True); dl.backward(); disc_opt.step()
        gpu_env.reset_mask(torch.ones(Ng, dtype=torch.bool, device=device))
        obs_g, amp_s_g = gpu_env.get_obs_and_amp()
        print(f"Pre-calibrated fresh clean-ref discriminator (d_gap={gap:+.2f})", flush=True)
    pool = ThreadPoolExecutor(max_workers=1)
    print(
        f"HYBRID CPU+GPU AMP-PPO | GPU(Warp)={Ng} envs + CPU(AVX2 {args.cpu_threads}T morph+terrain)={Nc} envs "
        f"| Total={Ntot} envs, T={T} ({batch_tot:,} steps/iter)",
        flush=True,
    )

    t_start = time.perf_counter()
    best_score = -1e9
    surv_hist, verr_hist, qa_hist = [], [], []
    steps_done = 0

    try:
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

                # 1) Launch 16-thread C++ AVX2 CPU rollout asynchronously (releases GIL!)
                w_cpu = pack_cpu_weights(ac, obs_norm)
                cpu_fut = pool.submit(cpu_env.collect_rollout, w_cpu, T, cpu_slot)

                # 2) Concurrently execute GPU MuJoCo Warp rollout on RTX 3060 Ti!
                for t in range(T):
                    g_raw_obs[t].copy_(obs_g)
                    g_amp_s[t].copy_(amp_s_g)
                    nobs_g = obs_norm.normalize(obs_g)
                    g_norm_obs[t].copy_(nobs_g)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        mu = ac.actor_mean(nobs_g).float()
                    z = torch.randn_like(mu)
                    act = mu + std_vec * z
                    g_act[t].copy_(act)
                    g_logp[t].copy_(logp_const - 0.5 * (z * z).sum(dim=-1))
                    obs_g, amp_s_g, amp_sn_g, trew_g, done_g, info_g = gpu_env.step(act)
                    qacc_rms_g = torch.sqrt((gpu_env.qacc[:, 6:39] ** 2).mean(dim=-1) + 1e-8)
                    qacc_tgt_g = args.qacc_target + 14.0 * gpu_env.target_speed
                    qacc_over_g = torch.clamp(qacc_rms_g - qacc_tgt_g, min=0.0)
                    pen_qa_g = 0.28 * torch.clamp(qacc_over_g / 100.0, 0.0, 3.0)
                    smooth_mult_g = 0.72 + 0.28 * torch.exp(-0.00018 * (qacc_over_g ** 2))
                    rf_g = gpu_env.site_xpos[:, int(gpu_env.site_ids[7].item()), :]
                    lf_g = gpu_env.site_xpos[:, int(gpu_env.site_ids[9].item()), :]
                    if t == 0:
                        prev_rf_g, prev_lf_g = rf_g.clone(), lf_g.clone()
                        pen_sl_g = torch.zeros_like(pen_qa_g)
                    else:
                        rv = torch.sqrt(((rf_g[:, 0] - prev_rf_g[:, 0]) * 50.0) ** 2 + ((rf_g[:, 1] - prev_rf_g[:, 1]) * 50.0) ** 2 + 1e-8)
                        lv = torch.sqrt(((lf_g[:, 0] - prev_lf_g[:, 0]) * 50.0) ** 2 + ((lf_g[:, 1] - prev_lf_g[:, 1]) * 50.0) ** 2 + 1e-8)
                        nr = (done_g == 0).float()
                        pen_sl_g = args.slip_weight * nr * ((rf_g[:, 2] < 0.085).float() * torch.clamp(rv - 0.15, 0.0, 2.0) + (lf_g[:, 2] < 0.085).float() * torch.clamp(lv - 0.15, 0.0, 2.0))
                        prev_rf_g, prev_lf_g = rf_g.clone(), lf_g.clone()
                    trew_g = torch.clamp((trew_g - pen_qa_g - pen_sl_g) * smooth_mult_g, min=0.0)
                    g_amp_sn[t].copy_(amp_sn_g)
                    g_trew[t].copy_(trew_g)
                    g_done[t].copy_(done_g)
                    if info_g:
                        surv_hist.append(info_g["surv"]); verr_hist.append(info_g["v_err"]); qa_hist.append(info_g["qacc"])
                        surv_hist, verr_hist, qa_hist = surv_hist[-100:], verr_hist[-100:], qa_hist[-100:]

                # 3) Join CPU rollout & transfer pinned buffers to GPU (non-blocking)
                cpu_fut.result()
                c_raw_obs  = cpu_slot.raw_obs_t.to(device, non_blocking=True)
                c_norm_obs = cpu_slot.norm_obs_t.to(device, non_blocking=True)
                c_amp_s    = cpu_slot.amp_s_t.to(device, non_blocking=True)
                c_amp_sn   = cpu_slot.amp_sn_t.to(device, non_blocking=True)
                c_act      = cpu_slot.act_t.to(device, non_blocking=True)
                c_logp     = cpu_slot.logp_t.to(device, non_blocking=True)
                c_trew_raw = cpu_slot.task_rew_t.to(device, non_blocking=True)
                c_done     = cpu_slot.done_t.to(device, non_blocking=True)
                c_next_obs = cpu_slot.next_raw_obs_t.to(device, non_blocking=True)
                c_trew     = apply_upright_shaping_to_cpu_rew(c_raw_obs, c_trew_raw)

                steps_done += batch_tot

                # 4) Unified LSGAN Style Reward across BOTH GPU & CPU transitions
                fake_g = torch.cat([g_amp_s.reshape(batch_g, AMP_DIM), g_amp_sn.reshape(batch_g, AMP_DIM)], dim=-1)
                fake_c = torch.cat([c_amp_s.reshape(batch_c, AMP_DIM), c_amp_sn.reshape(batch_c, AMP_DIM)], dim=-1)
                fake_all = torch.cat([fake_g, fake_c], dim=0)
                fake_n = amp_norm.normalize(fake_all)
                d_fake_eval = disc(fake_n)
                r_style_all = torch.clamp(1.0 - 0.25 * (d_fake_eval - 1.0) ** 2, 0.0, 1.0)
                r_style_g = r_style_all[:batch_g].reshape(T, Ng)
                r_style_c = r_style_all[batch_g:].reshape(T, Nc)

                rew_g = args.style_weight * r_style_g + (1.0 - args.style_weight) * g_trew
                rew_c = args.style_weight * r_style_c + (1.0 - args.style_weight) * c_trew

                # 5) Separate GAE on GPU & CPU env streams, then concatenate into ONE unified PPO batch!
                def compute_gae(norm_obs_s, next_obs_raw, rew_s, done_s):
                    Ts, Ns = rew_s.shape
                    vals = ac.critic(norm_obs_s.reshape(-1, OBS_DIM)).reshape(Ts, Ns)
                    nxt_v = ac.critic(obs_norm.normalize(next_obs_raw)).squeeze(-1)
                    adv = torch.zeros_like(rew_s)
                    last_gae = torch.zeros(Ns, device=device)
                    for tt in reversed(range(Ts)):
                        nv = nxt_v if tt == Ts - 1 else vals[tt + 1]
                        not_fall = (done_s[tt] != 1).float()
                        not_done = (done_s[tt] == 0).float()
                        delta = rew_s[tt] + 0.99 * nv * not_fall - vals[tt]
                        last_gae = delta + 0.99 * 0.95 * not_done * last_gae
                        adv[tt] = last_gae
                    return adv, adv + vals

                adv_g, ret_g = compute_gae(g_norm_obs, obs_g, rew_g, g_done)
                adv_c, ret_c = compute_gae(c_norm_obs, c_next_obs, rew_c, c_done)

            # 6) Adaptive Non-Collapsing LSGAN Discriminator update (pauses whenever d_gap > 0.85!)
            r_idx = torch.randint(0, real_trans.shape[0], (1024,), device=device)
            f_idx = torch.randint(0, batch_tot, (1024,), device=device)
            with torch.no_grad():
                d_real = disc(amp_norm.normalize(real_trans[r_idx]))
                d_fake = disc(fake_n[f_idx])
                d_gap = float(d_real.mean().item() - d_fake.mean().item())
            if d_gap < 0.85:
                x_real = (amp_norm.normalize(real_trans[r_idx]) + 0.08 * torch.randn((1024, AMP_DIM * 2), device=device)).requires_grad_(True)
                x_fake = fake_n[f_idx] + 0.08 * torch.randn((1024, AMP_DIM * 2), device=device)
                d_real = disc(x_real)
                d_fake = disc(x_fake)
                gp = torch.autograd.grad(d_real.sum(), x_real, create_graph=True)[0].pow(2).sum(dim=-1).mean()
                d_loss = 0.5 * ((d_real - 1.0) ** 2).mean() + 0.5 * ((d_fake + 1.0) ** 2).mean() + 8.0 * gp + 0.08 * (d_real.pow(2).mean() + d_fake.pow(2).mean())
                disc_opt.zero_grad(set_to_none=True)
                d_loss.backward()
                disc_opt.step()

            # 7) Unified BF16/TF32 PPO update on combined (GPU + CPU) batch
            b_obs = torch.cat([g_norm_obs.reshape(batch_g, OBS_DIM), c_norm_obs.reshape(batch_c, OBS_DIM)], dim=0)
            b_act = torch.cat([g_act.reshape(batch_g, ACT_DIM), c_act.reshape(batch_c, ACT_DIM)], dim=0)
            b_olp = torch.cat([g_logp.reshape(batch_g), c_logp.reshape(batch_c)], dim=0)
            b_adv = torch.cat([adv_g.reshape(batch_g), adv_c.reshape(batch_c)], dim=0)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
            b_ret = torch.cat([ret_g.reshape(batch_g), ret_c.reshape(batch_c)], dim=0)

            mb = 4096
            sym_val = 0.0
            for _ in range(4):
                idx = torch.randperm(batch_tot, device=device)
                for s0 in range(0, batch_tot, mb):
                    sl = idx[s0 : s0 + mb]
                    ob_sl = b_obs[sl]
                    ob_mir = ob_sl[:, obs_p] * obs_s
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        mu_bf = ac.actor_mean(ob_sl)
                        mu_mir_bf = ac.actor_mean(ob_mir)
                        mu_jit_bf = ac.actor_mean(ob_sl + 0.025 * torch.randn_like(ob_sl))
                        v_pred = ac.critic(ob_sl).squeeze(-1).float()
                        v_pred_m = ac.critic(ob_mir).squeeze(-1).float()
                    mu = mu_bf.float()
                    sym_loss = ((mu_mir_bf.float() - (mu[:, act_p] * act_s)) ** 2).mean()
                    l2c2_loss = ((mu_jit_bf.float() - mu) ** 2).mean()
                    std = torch.exp(torch.clamp(ac.log_std, -3.8, 0.3))
                    lp = -0.5 * (((b_act[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                    ratio = torch.exp(torch.clamp(lp - b_olp[sl], -10.0, 10.0))
                    p_loss = torch.max(-b_adv[sl] * ratio, -b_adv[sl] * torch.clamp(ratio, 0.8, 1.2)).mean()
                    v_loss = 0.5 * ((v_pred - b_ret[sl]) ** 2).mean() + 0.25 * ((v_pred - v_pred_m) ** 2).mean()
                    loss = p_loss + v_loss + args.sym_weight * sym_loss + args.l2c2_weight * l2c2_loss
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                    opt.step()
                    sym_val = float(sym_loss.detach().item())

            flat_raw = torch.cat([g_raw_obs.reshape(batch_g, OBS_DIM), c_raw_obs.reshape(batch_c, OBS_DIM)], dim=0)
            obs_norm.update(torch.cat([flat_raw, flat_raw[:, obs_p] * obs_s], dim=0))

            if it % 50 == 0 or it == n_iters:
                fps = steps_done / max(time.perf_counter() - t_start, 1e-3)
                ms = float(np.mean(surv_hist)) if surv_hist else 0.0
                mv = float(np.mean(verr_hist)) if verr_hist else 9.9
                mq = float(np.mean(qa_hist)) if qa_hist else 999.0
                print(
                    f"[Step {steps_done:9d}] HYBRID_FPS={fps:7,.0f} ({fps/50:5,.0f}xRT) | surv={ms:5.2f}s | "
                    f"r_style={float(r_style_all.mean()):.3f} r_task={float(0.5*(g_trew.mean()+c_trew.mean())):.3f} | "
                    f"v_err={mv:.2f}m/s | qacc={mq:5.1f} | D(r/f)={float(d_real.detach().mean()):+.2f}/{float(d_fake.detach().mean()):+.2f}",
                    flush=True,
                )
                score = 10.0 * ms + 50.0 * float(0.5 * (g_trew.mean() + c_trew.mean())) - 10.0 * mv
                if score > best_score and surv_hist:
                    best_score = score
                    torch.save({
                        "ac": ac.state_dict(), "disc": disc.state_dict(),
                        "obs_mean": obs_norm.mean.detach().cpu(), "obs_var": obs_norm.var.detach().cpu(), "obs_count": obs_norm.count,
                        "total_steps": steps_done, "best_score": best_score,
                    }, out_dir / "best_amp.pt")
                    export_ampw(ac, obs_norm, out_dir / "amp_policy.bin")
    finally:
        pool.shutdown(wait=True)
        cpu_env.close()

    if not (out_dir / "amp_policy.bin").exists():
        torch.save({
            "ac": ac.state_dict(), "disc": disc.state_dict(),
            "obs_mean": obs_norm.mean.detach().cpu(), "obs_var": obs_norm.var.detach().cpu(), "obs_count": obs_norm.count,
            "total_steps": steps_done, "best_score": best_score,
        }, out_dir / "best_amp.pt")
        export_ampw(ac, obs_norm, out_dir / "amp_policy.bin")
    print(f"Done! Total time: {time.perf_counter() - t_start:.1f}s | Best score: {best_score:.1f} | Saved -> {out_dir / 'amp_policy.bin'}", flush=True)


if __name__ == "__main__":
    main()
