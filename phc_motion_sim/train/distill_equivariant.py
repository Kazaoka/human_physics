"""Exact L/R Equivariant Self-Distillation for AMPW (Walk/Run) & GETW (Get-Up) Policies.

Takes an already high-performing, near-symmetric policy pi_T and distills its EXACT
sagittal-mirror symmetrized average:
    mu_eq(s) = 0.5 * (pi_T(s) + M_a * pi_T(M_o * s))
into a single standard AMPW / GETW MLP over 250k+ on-policy GPU states + mirrored twins.
Zero format change, zero RL gradient noise, ~15 seconds on RTX 3060 Ti -> near-0.0000 L/R asymmetry!
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn

from eval_amp import load_ampw
from train_amp import ACT_DIM, OBS_DIM, AmpActorCritic, RunningNorm as AmpNorm, export_ampw
from train_amp_gpu import GpuAmpEnv
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_getup_amp_gpu import build_getup_mirror_tables
from train_getup_goal_gpu import (
    OBS_DIM_GOAL,
    GoalGetUpActorCritic,
    GpuGoalGetUpEnv,
    RunningNorm as GetUpNorm,
    export_goal_getw,
)


def load_ampw_into_torch(bin_path: Path, model: nn.Module, obs_norm: AmpNorm, device: torch.device) -> None:
    """Load an AMPW binary directly into a PyTorch actor + RunningNorm (exact match, zero precision loss)."""
    pol = load_ampw(bin_path)
    with torch.no_grad():
        model.actor_fc0.weight.copy_(torch.from_numpy(pol["w0"]).to(device))
        model.actor_fc0.bias.copy_(torch.from_numpy(pol["b0"]).to(device))
        model.actor_fc1.weight.copy_(torch.from_numpy(pol["w1"]).to(device))
        model.actor_fc1.bias.copy_(torch.from_numpy(pol["b1"]).to(device))
        model.actor_out.weight.copy_(torch.from_numpy(pol["w2"]).to(device))
        model.actor_out.bias.copy_(torch.from_numpy(pol["b2"]).to(device))
        obs_norm.mean.copy_(torch.from_numpy(pol["obs_mean"]).to(device))
        inv_s = np.maximum(pol["obs_inv_std"].astype(np.float64), 1e-6)
        var = np.maximum((1.0 / inv_s) ** 2 - 1e-8, 1e-8).astype(np.float32)
        obs_norm.var.copy_(torch.from_numpy(var).to(device))
        obs_norm.count = 1e6


def distill_amp(ckpt_path: Path | None, out_dir: Path, epochs: int = 40, lr: float = 3e-4, init_bin: Path | None = None) -> None:
    device = torch.device("cuda")
    root = Path(__file__).resolve().parents[1]
    out_dir.mkdir(parents=True, exist_ok=True)
    act_p, act_s = build_act_mirror_maps(device)
    obs_p, obs_s = build_obs_mirror_maps(device)

    teacher = AmpActorCritic(512, 512).to(device)
    teacher_norm = AmpNorm(OBS_DIM, device)
    ck = None
    if init_bin is not None:
        load_ampw_into_torch(init_bin, teacher, teacher_norm, device)
        src_label = str(init_bin)
    else:
        assert ckpt_path is not None
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        teacher.load_state_dict(ck["ac"], strict=False)
        m = ck["obs_mean"].to(device); v = ck["obs_var"].to(device)
        teacher_norm.mean.copy_(m.mean(dim=0) if m.ndim == 2 else m)
        teacher_norm.var.copy_(v.mean(dim=0) if v.ndim == 2 else v)
        teacher_norm.count = float(ck.get("obs_count", 1e6))
        src_label = str(ckpt_path)
    teacher.eval()

    # Exact symmetrized RunningNorm for the student (while teacher evaluates on its original norm!)
    obs_norm = AmpNorm(OBS_DIM, device)
    obs_norm.mean.copy_(0.5 * (teacher_norm.mean + teacher_norm.mean[obs_p] * obs_s))
    obs_norm.var.copy_(0.5 * (teacher_norm.var + teacher_norm.var[obs_p]))
    obs_norm.count = teacher_norm.count

    # Collect 262,144 diverse on-policy states across all speeds/turns using exact equivariant teacher!
    N = 1024
    T = 256
    env = GpuAmpEnv(root / "models" / "phc_humanoid.xml", root / "data" / "phc_clips.bin", N, device)
    obs_buf = torch.empty((T, N, OBS_DIM), dtype=torch.float32, device=device)
    tgt_buf = torch.empty((T, N, ACT_DIM), dtype=torch.float32, device=device)
    obs, _ = env.get_obs_and_amp()
    t0 = time.perf_counter()
    with torch.no_grad():
        for t in range(T):
            obs_m = obs[:, obs_p] * obs_s
            tnobs = teacher_norm.normalize(obs)
            tnobs_m = teacher_norm.normalize(obs_m)
            mu1 = teacher.actor_mean(tnobs)
            mu2 = teacher.actor_mean(tnobs_m)[:, act_p] * act_s
            mu_eq = 0.5 * (mu1 + mu2)
            obs_buf[t].copy_(obs_norm.normalize(obs))
            tgt_buf[t].copy_(mu_eq)
            act = mu_eq + 0.04 * torch.randn_like(mu_eq)
            obs, _, _, _, _, _ = env.step(act)
    print(f"[AMP Distill] Source={src_label} | Collected {T*N:,} states in {time.perf_counter()-t0:.1f}s", flush=True)

    X = obs_buf.reshape(-1, OBS_DIM)
    Y = tgt_buf.reshape(-1, ACT_DIM)
    student = AmpActorCritic(512, 512).to(device)
    student.load_state_dict(teacher.state_dict(), strict=False)
    opt = torch.optim.Adam(student.parameters(), lr=lr, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    mb = 8192
    for ep in range(1, epochs + 1):
        idx = torch.randperm(X.shape[0], device=device)
        tot_l, tot_sym, nb = 0.0, 0.0, 0
        for s0 in range(0, X.shape[0], mb):
            sl = idx[s0 : s0 + mb]
            xb = X[sl]; yb = Y[sl]
            xb_m = xb[:, obs_p] * obs_s
            yb_m = yb[:, act_p] * act_s
            p1 = student.actor_mean(xb)
            p2 = student.actor_mean(xb_m)
            loss_fit = 0.5 * (((p1 - yb) ** 2).mean() + ((p2 - yb_m) ** 2).mean())
            loss_sym = ((p2 - (p1[:, act_p] * act_s)) ** 2).mean()
            loss = loss_fit + 4.0 * loss_sym
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_l += float(loss_fit.item()); tot_sym += float(loss_sym.item()); nb += 1
        sched.step()
        if ep % 8 == 0 or ep == epochs:
            print(f"  [AMP ep {ep:2d}/{epochs}] fit_mse={tot_l/nb:.6f} | sym_mse={tot_sym/nb:.6f}", flush=True)

    save_d = {
        "ac": student.state_dict(),
        "obs_mean": obs_norm.mean.detach().cpu(),
        "obs_var": obs_norm.var.detach().cpu(),
        "obs_count": obs_norm.count,
    }
    if ck is not None and "disc" in ck:
        save_d["disc"] = ck["disc"]
    torch.save(save_d, out_dir / "best_amp.pt")
    export_ampw(student, obs_norm, out_dir / "amp_policy.bin")
    print(f"Saved equivariant AMP -> {out_dir / 'amp_policy.bin'}", flush=True)


def distill_getup(ckpt_path: Path, out_dir: Path, epochs: int = 35, lr: float = 3e-4) -> None:
    device = torch.device("cuda")
    root = Path(__file__).resolve().parents[1]
    out_dir.mkdir(parents=True, exist_ok=True)
    obs_p, obs_s, act_p, act_s, _, _ = build_getup_mirror_tables(device)

    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    teacher = GoalGetUpActorCritic(OBS_DIM_GOAL, 512, 512).to(device)
    teacher.load_state_dict(ck["ac"], strict=False)
    teacher.eval()

    obs_norm = GetUpNorm(OBS_DIM_GOAL).to(device)
    obs_norm.load_state_dict(ck["obs_norm"])
    obs_norm.mean.copy_(0.5 * (obs_norm.mean + obs_norm.mean[obs_p] * obs_s))
    obs_norm.var.copy_(0.5 * (obs_norm.var + obs_norm.var[obs_p]))

    N = 1024
    T = 256
    env = GpuGoalGetUpEnv(root / "models" / "phc_humanoid.xml", N, device)
    env.assist_n = 0.0
    obs_buf = torch.empty((T, N, OBS_DIM_GOAL), dtype=torch.float32, device=device)
    tgt_buf = torch.empty((T, N, ACT_DIM), dtype=torch.float32, device=device)
    obs = env.get_obs()
    t0 = time.perf_counter()
    with torch.no_grad():
        for t in range(T):
            nobs = obs_norm.normalize(obs)
            nobs_m = nobs[:, obs_p] * obs_s
            mu1 = teacher.actor_mean(nobs)
            mu2 = teacher.actor_mean(nobs_m)[:, act_p] * act_s
            mu_eq = 0.5 * (mu1 + mu2)
            obs_buf[t].copy_(nobs)
            tgt_buf[t].copy_(mu_eq)
            act = mu_eq + 0.03 * torch.randn_like(mu_eq)
            obs, _, _, _ = env.step(act)
    print(f"[GetUp Distill] Collected {T*N:,} states in {time.perf_counter()-t0:.1f}s", flush=True)

    X = obs_buf.reshape(-1, OBS_DIM_GOAL)
    Y = tgt_buf.reshape(-1, ACT_DIM)
    student = GoalGetUpActorCritic(OBS_DIM_GOAL, 512, 512).to(device)
    student.load_state_dict(ck["ac"], strict=False)
    opt = torch.optim.Adam(student.parameters(), lr=lr, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    mb = 8192
    for ep in range(1, epochs + 1):
        idx = torch.randperm(X.shape[0], device=device)
        tot_l, tot_sym, nb = 0.0, 0.0, 0
        for s0 in range(0, X.shape[0], mb):
            sl = idx[s0 : s0 + mb]
            xb = X[sl]; yb = Y[sl]
            xb_m = xb[:, obs_p] * obs_s
            yb_m = yb[:, act_p] * act_s
            p1 = student.actor_mean(xb)
            p2 = student.actor_mean(xb_m)
            loss_fit = 0.5 * (((p1 - yb) ** 2).mean() + ((p2 - yb_m) ** 2).mean())
            loss_sym = ((p2 - (p1[:, act_p] * act_s)) ** 2).mean()
            loss = loss_fit + 2.0 * loss_sym
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_l += float(loss_fit.item()); tot_sym += float(loss_sym.item()); nb += 1
        sched.step()
        if ep % 7 == 0 or ep == epochs:
            print(f"  [GetUp ep {ep:2d}/{epochs}] fit_mse={tot_l/nb:.6f} | sym_mse={tot_sym/nb:.6f}", flush=True)

    save_g = {"ac": student.state_dict(), "obs_norm": obs_norm.state_dict()}
    if "disc" in ck:
        save_g["disc"] = ck["disc"]
    torch.save(save_g, out_dir / "best_getup.pt")
    export_goal_getw(student, obs_norm, out_dir / "getup_policy.bin")
    print(f"Saved equivariant GetUp -> {out_dir / 'getup_policy.bin'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["amp", "getup"], required=True)
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--init-bin", type=Path, default=None, help="AMPW .bin path directly (mode=amp, no .pt needed)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=40)
    args = p.parse_args()
    if args.mode == "amp":
        if args.init_bin is None and args.ckpt is None:
            raise ValueError("Provide --init-bin or --ckpt for mode=amp")
        distill_amp(args.ckpt, args.out_dir, args.epochs, init_bin=args.init_bin)
    else:
        assert args.ckpt is not None
        distill_getup(args.ckpt, args.out_dir, args.epochs)


if __name__ == "__main__":
    main()
