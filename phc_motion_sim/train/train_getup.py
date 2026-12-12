"""Whole-Body Pure-Physics Get-Up Trainer (16-thread C++ AVX2 getup_vec_env.dll -> GPU BF16/TF32 Fused PPO).

Trains a singularity-free 152D -> 512x512 -> 33D policy to roll, plant hands/knees/feet, push up,
shift weight over feet, and stand upright calmly from ANY 3D fallen posture (prone, supine, left/right
side, crumpled) across diverse human body sizes, masses, muscle strengths, and floor frictions.
"""

from __future__ import annotations

import argparse
import ctypes
from pathlib import Path
import struct
import time

import mujoco
import numpy as np
import torch
import torch.nn as nn


OBS_DIM = 152
ACT_DIM = 33
MAGIC_WEIGHTS = b"GETW"


class RolloutWeightsC(ctypes.Structure):
    _fields_ = [
        ("h1", ctypes.c_int), ("h2", ctypes.c_int),
        ("obs_mean", ctypes.c_void_p), ("obs_inv_std", ctypes.c_void_p),
        ("aw0", ctypes.c_void_p), ("ab0", ctypes.c_void_p),
        ("aw1", ctypes.c_void_p), ("ab1", ctypes.c_void_p),
        ("aw2", ctypes.c_void_p), ("ab2", ctypes.c_void_p),
        ("log_std", ctypes.c_void_p),
    ]


class GetUpVecEnv:
    def __init__(self, dll_path: Path, xml_path: Path, num_envs: int, num_threads: int, stage: int, morph_rand: bool, pull_force: float, seed: int) -> None:
        self.lib = ctypes.CDLL(str(dll_path))
        self.lib.getup_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_uint32,
        ]
        self.lib.getup_create.restype = ctypes.c_void_p
        self.lib.getup_reset_all.argtypes = [ctypes.c_void_p]
        self.lib.getup_collect_rollout.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(RolloutWeightsC), ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        self.lib.getup_set_pull_force.argtypes = [ctypes.c_void_p, ctypes.c_float]
        self.lib.getup_destroy.argtypes = [ctypes.c_void_p]

        mj_dll = Path(mujoco.__file__).resolve().parent / "mujoco.dll"
        self.handle = self.lib.getup_create(
            str(mj_dll).encode(), str(xml_path).encode(),
            int(num_envs), int(num_threads), int(stage), 1 if morph_rand else 0, float(pull_force), int(seed),
        )
        if not self.handle:
            raise RuntimeError("getup_create failed")
        self.lib.getup_reset_all(self.handle)

    def collect(self, w: RolloutWeightsC, T: int, raw_obs, norm_obs, act, logp, rew, done, next_raw, info4) -> None:
        self.lib.getup_collect_rollout(
            self.handle, ctypes.byref(w), int(T),
            raw_obs.data_ptr(), norm_obs.data_ptr(),
            act.data_ptr(), logp.data_ptr(),
            rew.data_ptr(), done.data_ptr(),
            next_raw.data_ptr(), info4.data_ptr(),
        )

    def set_pull_force(self, pull_force: float) -> None:
        self.lib.getup_set_pull_force(self.handle, float(pull_force))

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.getup_destroy(self.handle)
            self.handle = None


class RunningNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(dim, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.reshape(-1, x.shape[-1])
        bm = flat.mean(dim=0)
        bv = flat.var(dim=0, unbiased=False)
        bc = float(flat.shape[0])
        delta = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + delta * (bc / tot)
        m2 = self.var * self.count + bv * bc + (delta ** 2) * (self.count * bc / tot)
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) * torch.rsqrt(self.var + 1e-8), -10.0, 10.0)


class GetUpActorCritic(nn.Module):
    def __init__(self, h1: int = 512, h2: int = 512) -> None:
        super().__init__()
        self.actor_fc0 = nn.Linear(OBS_DIM, h1)
        self.actor_fc1 = nn.Linear(h1, h2)
        self.actor_out = nn.Linear(h2, ACT_DIM)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -1.6))
        self.critic = nn.Sequential(
            nn.Linear(OBS_DIM, 512), nn.LayerNorm(512), nn.SiLU(),
            nn.Linear(512, 512), nn.LayerNorm(512), nn.SiLU(),
            nn.Linear(512, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor_out.weight, gain=0.01)

    def actor_mean(self, obs: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.silu(self.actor_fc0(obs))
        x = torch.nn.functional.silu(self.actor_fc1(x))
        return self.actor_out(x)


def export_getw(ac: GetUpActorCritic, obs_norm: RunningNorm, out_bin: Path) -> None:
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    obs_mean = obs_norm.mean.detach().cpu().numpy().astype(np.float32)
    obs_inv_std = (1.0 / np.sqrt(obs_norm.var.detach().cpu().numpy() + 1e-8)).astype(np.float32)
    layers = [
        (ac.actor_fc0.weight.detach().cpu().numpy().astype(np.float32), ac.actor_fc0.bias.detach().cpu().numpy().astype(np.float32)),
        (ac.actor_fc1.weight.detach().cpu().numpy().astype(np.float32), ac.actor_fc1.bias.detach().cpu().numpy().astype(np.float32)),
        (ac.actor_out.weight.detach().cpu().numpy().astype(np.float32), ac.actor_out.bias.detach().cpu().numpy().astype(np.float32)),
    ]
    h1, h2 = int(layers[0][0].shape[0]), int(layers[1][0].shape[0])
    with out_bin.open("wb") as f:
        f.write(MAGIC_WEIGHTS)
        f.write(struct.pack("<IIII", OBS_DIM, h1, h2, ACT_DIM))
        f.write(obs_mean.astype("<f4").tobytes())
        f.write(obs_inv_std.astype("<f4").tobytes())
        for w, b in layers:
            f.write(w.astype("<f4").tobytes())
            f.write(b.astype("<f4").tobytes())


def main() -> None:
    p = argparse.ArgumentParser(description="Whole-Body Pure-Physics Get-Up Trainer (GPU PPO).")
    p.add_argument("--timesteps", type=int, default=35_000_000)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--num-threads", type=int, default=16)
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--stage", type=int, default=0, choices=[0, 1, 2])
    p.add_argument("--morph-rand", type=int, default=1)
    p.add_argument("--pull-force", type=float, default=0.0, help="HoST training-only chest spotter-belt start force (0.0 = pure physics)")
    p.add_argument("--pull-end", type=float, default=-1.0, help="Final pull force at end of run (-1 = same as --pull-force)")
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--min-lr", type=float, default=2.5e-5)
    p.add_argument("--std-start", type=float, default=0.32)
    p.add_argument("--std-end", type=float, default=0.06)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("train/checkpoints/getup_v1"))
    p.add_argument("--seed", type=int, default=60)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = GetUpVecEnv(
        root / "runtime_cpp" / "getup_vec_env.dll",
        root / "models" / "phc_humanoid.xml",
        args.num_envs, args.num_threads, args.stage, bool(args.morph_rand), args.pull_force, args.seed,
    )

    ac = GetUpActorCritic(512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM).to(device)
    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        ac.load_state_dict(ck["ac"])
        obs_norm.load_state_dict(ck["obs_norm"])
        print(f"Resumed GetUp Actor/Critic from {args.resume}", flush=True)

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=(device.type == "cuda"))

    N, T = args.num_envs, args.rollout_steps
    batch_size = N * T
    n_iters = max(1, (args.timesteps + batch_size - 1) // batch_size)
    pin = (device.type == "cuda")

    raw_obs_h  = torch.empty((T, N, OBS_DIM), dtype=torch.float32, pin_memory=pin)
    norm_obs_h = torch.empty((T, N, OBS_DIM), dtype=torch.float32, pin_memory=pin)
    act_h      = torch.empty((T, N, ACT_DIM), dtype=torch.float32, pin_memory=pin)
    logp_h     = torch.empty((T, N), dtype=torch.float32, pin_memory=pin)
    rew_h      = torch.empty((T, N), dtype=torch.float32, pin_memory=pin)
    done_h     = torch.empty((T, N), dtype=torch.uint8, pin_memory=pin)
    next_raw_h = torch.empty((N, OBS_DIM), dtype=torch.float32, pin_memory=pin)
    info4_h    = torch.empty((T, N, 4), dtype=torch.float32, pin_memory=pin)

    pull_end = args.pull_force if args.pull_end < 0.0 else args.pull_end
    print(f"GetUp-PPO [stage={args.stage}, morph={args.morph_rand}, pull={args.pull_force:.0f}N->{pull_end:.0f}N] (16-thr C++ AVX2 -> {device} BF16/TF32) | envs={N}, T={T}", flush=True)
    t_start = time.perf_counter()
    best_score = -1e9
    ep_rew_hist, ep_pz_hist, ep_ok_hist, ep_qacc_hist = [], [], [], []
    steps_done = 0

    try:
        for it in range(1, n_iters + 1):
            frac = (it - 1) / max(n_iters - 1, 1)
            # Smoothly anneal HoST spotter force to pull_end (0.0 N = 100% pure physics!) over the first 75% of training,
            # leaving the final 25% strictly at pull_end (0.0 N)!
            p_frac = min(1.0, frac / 0.75)
            pull_now = args.pull_force + (pull_end - args.pull_force) * p_frac
            env.set_pull_force(pull_now)
            lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            std_now = args.std_end + 0.5 * (args.std_start - args.std_end) * (1.0 + np.cos(np.pi * frac))
            with torch.no_grad():
                ac.log_std.fill_(float(np.log(max(std_now, 0.02))))

            # Snapshot actor weights to contiguous CPU float32 arrays for AVX2 rollout
            om_c  = obs_norm.mean.detach().cpu().contiguous()
            ois_c = torch.rsqrt(obs_norm.var.detach().cpu() + 1e-8).contiguous()
            aw0_c = ac.actor_fc0.weight.detach().cpu().contiguous()
            ab0_c = ac.actor_fc0.bias.detach().cpu().contiguous()
            aw1_c = ac.actor_fc1.weight.detach().cpu().contiguous()
            ab1_c = ac.actor_fc1.bias.detach().cpu().contiguous()
            aw2_c = ac.actor_out.weight.detach().cpu().contiguous()
            ab2_c = ac.actor_out.bias.detach().cpu().contiguous()
            ls_c  = ac.log_std.detach().cpu().contiguous()

            wc = RolloutWeightsC(
                512, 512,
                om_c.data_ptr(), ois_c.data_ptr(),
                aw0_c.data_ptr(), ab0_c.data_ptr(),
                aw1_c.data_ptr(), ab1_c.data_ptr(),
                aw2_c.data_ptr(), ab2_c.data_ptr(),
                ls_c.data_ptr(),
            )
            env.collect(wc, T, raw_obs_h, norm_obs_h, act_h, logp_h, rew_h, done_h, next_raw_h, info4_h)
            steps_done += batch_size

            # Track episode stats
            d_np = done_h.numpy()
            if np.any(d_np > 0):
                inf = info4_h.numpy()[d_np > 0]
                ep_rew_hist.extend(inf[:, 0].tolist())
                ep_pz_hist.extend(inf[:, 1].tolist())
                ep_ok_hist.extend(inf[:, 2].tolist())
                ep_qacc_hist.extend(inf[:, 3].tolist())
                ep_rew_hist = ep_rew_hist[-400:]
                ep_pz_hist = ep_pz_hist[-400:]
                ep_ok_hist = ep_ok_hist[-400:]
                ep_qacc_hist = ep_qacc_hist[-400:]

            # Move batch to GPU
            raw_g  = raw_obs_h.to(device, non_blocking=True)
            obs_g  = norm_obs_h.to(device, non_blocking=True)
            act_g  = act_h.to(device, non_blocking=True)
            old_lp = logp_h.to(device, non_blocking=True)
            rew_g  = rew_h.to(device, non_blocking=True)
            done_g = done_h.to(device, non_blocking=True)
            nxt_g  = obs_norm.normalize(next_raw_h.to(device, non_blocking=True))

            with torch.no_grad():
                vals = ac.critic(obs_g.reshape(-1, OBS_DIM)).reshape(T, N)
                nxt_v = ac.critic(nxt_g).squeeze(-1)
                adv = torch.zeros_like(rew_g)
                last_gae = torch.zeros(N, device=device)
                gamma, lam = 0.99, 0.95
                for t in reversed(range(T)):
                    nv = nxt_v if t == T - 1 else vals[t + 1]
                    # Only zero bootstrap on true NaN crash (done==1); timeout (done==2) bootstraps!
                    not_crash = (done_g[t] != 1).float()
                    not_done = (done_g[t] == 0).float()
                    delta = rew_g[t] + gamma * nv * not_crash - vals[t]
                    last_gae = delta + gamma * lam * not_done * last_gae
                    adv[t] = last_gae
                ret = adv + vals

            b_obs = obs_g.reshape(batch_size, OBS_DIM)
            b_act = act_g.reshape(batch_size, ACT_DIM)
            b_olp = old_lp.reshape(batch_size)
            b_adv = adv.reshape(batch_size)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
            b_ret = ret.reshape(batch_size)

            mb = 4096
            for _ in range(4):
                idx = torch.randperm(batch_size, device=device)
                for s0 in range(0, batch_size, mb):
                    sl = idx[s0 : s0 + mb]
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        mu = ac.actor_mean(b_obs[sl])
                        std = torch.exp(torch.clamp(ac.log_std, -3.8, 0.3))
                        lp = -0.5 * (((b_act[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                        ratio = torch.exp(torch.clamp(lp - b_olp[sl], -10.0, 10.0))
                        pg1 = -b_adv[sl] * ratio
                        pg2 = -b_adv[sl] * torch.clamp(ratio, 0.8, 1.2)
                        p_loss = torch.max(pg1, pg2).mean()
                        v_pred = ac.critic(b_obs[sl]).squeeze(-1)
                        v_loss = 0.5 * ((v_pred - b_ret[sl]) ** 2).mean()
                        loss = p_loss + 0.5 * v_loss
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                    opt.step()

            obs_norm.update(raw_g)

            if it % 40 == 0 or it == n_iters:
                fps = steps_done / max(time.perf_counter() - t_start, 1e-3)
                m_rew = float(np.mean(ep_rew_hist)) if ep_rew_hist else 0.0
                m_pz = float(np.mean(ep_pz_hist)) if ep_pz_hist else 0.0
                m_ok = 100.0 * float(np.mean(ep_ok_hist)) if ep_ok_hist else 0.0
                m_qa = float(np.mean(ep_qacc_hist)) if ep_qacc_hist else 0.0
                print(
                    f"[Step {steps_done:9d}] fps={fps:6.0f} ({fps/50:6.0f}xRT) | pull={pull_now:4.0f}N | lr={lr_now:.1e} | "
                    f"rew={m_rew:6.1f} | stand_ok={m_ok:5.1f}% | end_pz={m_pz:.2f}m | qacc={m_qa:5.1f} | std={std_now:.3f}",
                    flush=True,
                )
                # Only save best checkpoint once pull_now has reached pull_end (so saved model is 100% pure physics at 0N!)
                score = m_rew + 1.5 * m_ok
                if pull_now <= pull_end + 1.0 and score > best_score and ep_ok_hist:
                    best_score = score
                    torch.save({"ac": ac.state_dict(), "obs_norm": obs_norm.state_dict(), "stage": args.stage}, out_dir / "best_getup.pt")
                    export_getw(ac, obs_norm, out_dir / "getup_policy.bin")

        if not (out_dir / "getup_policy.bin").exists():
            torch.save({"ac": ac.state_dict(), "obs_norm": obs_norm.state_dict(), "stage": args.stage}, out_dir / "best_getup.pt")
            export_getw(ac, obs_norm, out_dir / "getup_policy.bin")
        print(f"Done! Total time: {time.perf_counter() - t_start:.1f}s | Best score: {best_score:.1f} | Saved -> {out_dir / 'getup_policy.bin'}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
