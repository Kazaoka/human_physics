"""Async Double-Buffered GPU PPO Trainer for Pure-Physics DeepMimic / PHC Motion Imitation.

Architecture:
  - Native C++17 AVX2 16-thread MuJoCo engine (phc_vec_env.dll) running 128 parallel envs @ 50 Hz
  - Double-buffered CPU/GPU overlap: 16 CPU threads collect next rollout while RTX 3060 Ti updates PPO
  - 512x512 SiLU Actor (304-Obs -> 33-Act pure physical torques)
  - 512x512 LayerNorm+SiLU Asymmetric Privileged Critic (304+36=340 -> 1, GPU-only)
  - Tracks academic DeepMimic/PHC metrics: MPJPE (mm) & Full-Clip Completion (%)
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ctypes
from pathlib import Path
import struct
import time

import mujoco
import numpy as np
import torch
import torch.nn as nn


OBS_DIM = 307
PRIV_DIM = 36
ACT_DIM = 33
HALF_LOG_2PI = 0.9189385332046727
MAGIC_WEIGHTS = b"PHCW"


class RolloutWeightsC(ctypes.Structure):
    _fields_ = [
        ("h1", ctypes.c_int),
        ("h2", ctypes.c_int),
        ("obs_mean", ctypes.POINTER(ctypes.c_float)),
        ("obs_inv_std", ctypes.POINTER(ctypes.c_float)),
        ("aw0", ctypes.POINTER(ctypes.c_float)),
        ("ab0", ctypes.POINTER(ctypes.c_float)),
        ("aw1", ctypes.POINTER(ctypes.c_float)),
        ("ab1", ctypes.POINTER(ctypes.c_float)),
        ("aw2", ctypes.POINTER(ctypes.c_float)),
        ("ab2", ctypes.POINTER(ctypes.c_float)),
        ("log_std", ctypes.POINTER(ctypes.c_float)),
    ]


class PhcVecEnv:
    def __init__(
        self,
        xml_path: Path,
        clips_bin: Path,
        dll_path: Path,
        num_envs: int = 128,
        num_threads: int = 16,
        clip_lo: int = 0,
        clip_hi: int = -1,
        use_rsi: bool = True,
        use_morph_rand: bool = True,
        seed: int = 42,
    ) -> None:
        self._lib = ctypes.CDLL(str(dll_path))
        c_f = ctypes.POINTER(ctypes.c_float)
        c_u8 = ctypes.POINTER(ctypes.c_uint8)

        self._lib.phc_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32,
        ]
        self._lib.phc_create.restype = ctypes.c_void_p

        self._lib.phc_reset_all.argtypes = [ctypes.c_void_p, c_f]
        self._lib.phc_reset_all.restype = None

        self._lib.phc_collect_rollout.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(RolloutWeightsC), ctypes.c_int,
            c_f, c_f, c_f, c_f, c_f, c_f, c_u8, c_f, c_f, c_f,
        ]
        self._lib.phc_collect_rollout.restype = None

        self._lib.phc_destroy.argtypes = [ctypes.c_void_p]
        self._lib.phc_destroy.restype = None

        mj_dll = Path(mujoco.__file__).resolve().parent / "mujoco.dll"
        self._handle = self._lib.phc_create(
            str(mj_dll).encode("utf-8"),
            str(xml_path).encode("utf-8"),
            str(clips_bin).encode("utf-8"),
            num_envs, num_threads, clip_lo, clip_hi, 1 if use_rsi else 0, 1 if use_morph_rand else 0, seed,
        )
        if not self._handle:
            raise RuntimeError("phc_create failed")

    def reset(self) -> None:
        self._lib.phc_reset_all(self._handle, None)

    def collect_rollout(self, w_dict: dict[str, np.ndarray], T: int, slot: "RolloutSlot") -> None:
        c_f = ctypes.POINTER(ctypes.c_float)
        c_u8 = ctypes.POINTER(ctypes.c_uint8)
        w = RolloutWeightsC(
            h1=int(w_dict["aw0"].shape[0]),
            h2=int(w_dict["aw1"].shape[0]),
            obs_mean=w_dict["obs_mean"].ctypes.data_as(c_f),
            obs_inv_std=w_dict["obs_inv_std"].ctypes.data_as(c_f),
            aw0=w_dict["aw0"].ctypes.data_as(c_f),
            ab0=w_dict["ab0"].ctypes.data_as(c_f),
            aw1=w_dict["aw1"].ctypes.data_as(c_f),
            ab1=w_dict["ab1"].ctypes.data_as(c_f),
            aw2=w_dict["aw2"].ctypes.data_as(c_f),
            ab2=w_dict["ab2"].ctypes.data_as(c_f),
            log_std=w_dict["log_std"].ctypes.data_as(c_f),
        )
        self._lib.phc_collect_rollout(
            self._handle, ctypes.byref(w), T,
            slot.raw_obs.ctypes.data_as(c_f),
            slot.norm_obs.ctypes.data_as(c_f),
            slot.priv_obs.ctypes.data_as(c_f),
            slot.act.ctypes.data_as(c_f),
            slot.logp.ctypes.data_as(c_f),
            slot.rew.ctypes.data_as(c_f),
            slot.done.ctypes.data_as(c_u8),
            slot.next_raw_obs.ctypes.data_as(c_f),
            slot.next_priv_obs.ctypes.data_as(c_f),
            slot.info4.ctypes.data_as(c_f),
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.phc_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class RolloutSlot:
    def __init__(self, T: int, N: int, pin: bool = True) -> None:
        def alloc(shape, dtype):
            if pin and torch.cuda.is_available():
                t = torch.empty(shape, dtype=dtype, pin_memory=True)
                return t, t.numpy()
            t = torch.empty(shape, dtype=dtype)
            return t, t.numpy()

        self.raw_obs_t, self.raw_obs = alloc((T, N, OBS_DIM), torch.float32)
        self.norm_obs_t, self.norm_obs = alloc((T, N, OBS_DIM), torch.float32)
        self.priv_obs_t, self.priv_obs = alloc((T, N, PRIV_DIM), torch.float32)
        self.act_t, self.act = alloc((T, N, ACT_DIM), torch.float32)
        self.logp_t, self.logp = alloc((T, N), torch.float32)
        self.rew_t, self.rew = alloc((T, N), torch.float32)
        self.done_t, self.done = alloc((T, N), torch.uint8)
        self.next_raw_obs_t, self.next_raw_obs = alloc((N, OBS_DIM), torch.float32)
        self.next_priv_obs_t, self.next_priv_obs = alloc((N, PRIV_DIM), torch.float32)
        self.info4 = np.zeros((T, N, 4), dtype=np.float32)


class RunningNorm:
    def __init__(self, dim: int, device: torch.device) -> None:
        self.mean = torch.zeros(dim, dtype=torch.float32, device=device)
        self.var = torch.ones(dim, dtype=torch.float32, device=device)
        self.count = 1e-4

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        bm = x.mean(dim=0)
        bv = x.var(dim=0, unbiased=False)
        bc = x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + delta * (bc / tot)
        m2 = self.var * self.count + bv * bc + (delta ** 2) * (self.count * bc / tot)
        self.var = m2 / tot
        self.count = tot


class PhcActorCritic(nn.Module):
    def __init__(self, h1: int = 512, h2: int = 512) -> None:
        super().__init__()
        self.actor_fc0 = nn.Linear(OBS_DIM, h1)
        self.actor_fc1 = nn.Linear(h1, h2)
        self.actor_out = nn.Linear(h2, ACT_DIM)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -1.85))

        self.critic = nn.Sequential(
            nn.Linear(OBS_DIM + PRIV_DIM, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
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


def export_phcw(ac: PhcActorCritic, obs_norm: RunningNorm, out_bin: Path) -> None:
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    obs_mean = obs_norm.mean.detach().cpu().numpy().astype(np.float32)
    obs_inv_std = (1.0 / np.sqrt(obs_norm.var.detach().cpu().numpy() + 1e-8)).astype(np.float32)
    layers = [
        (ac.actor_fc0.weight.detach().cpu().numpy().astype(np.float32),
         ac.actor_fc0.bias.detach().cpu().numpy().astype(np.float32)),
        (ac.actor_fc1.weight.detach().cpu().numpy().astype(np.float32),
         ac.actor_fc1.bias.detach().cpu().numpy().astype(np.float32)),
        (ac.actor_out.weight.detach().cpu().numpy().astype(np.float32),
         ac.actor_out.bias.detach().cpu().numpy().astype(np.float32)),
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
    p = argparse.ArgumentParser(description="Async Double-Buffered GPU PPO for Pure-Physics PHC Motion Imitation")
    p.add_argument("--timesteps", type=int, default=80_000_000)
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--num-threads", type=int, default=16)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--hidden1", type=int, default=512)
    p.add_argument("--hidden2", type=int, default=512)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--min-lr", type=float, default=2.0e-5)
    p.add_argument("--std-start", type=float, default=0.14)
    p.add_argument("--std-end", type=float, default=0.025)
    p.add_argument("--clip-lo", type=int, default=0)
    p.add_argument("--clip-hi", type=int, default=-1)
    p.add_argument("--morph-rand", type=int, default=1, help="1 = randomize height/mass/strength/friction per episode")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    root = Path(__file__).resolve().parent.parent
    out_dir = args.out_dir or (root / "train" / "checkpoints" / "phc_all21")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_bin = out_dir / "phc_policy.bin"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    env = PhcVecEnv(
        xml_path=root / "models" / "phc_humanoid.xml",
        clips_bin=root / "data" / "phc_clips.bin",
        dll_path=root / "runtime_cpp" / "phc_vec_env.dll",
        num_envs=args.num_envs,
        num_threads=args.num_threads,
        clip_lo=args.clip_lo,
        clip_hi=args.clip_hi,
        use_rsi=True,
        use_morph_rand=(args.morph_rand != 0),
        seed=args.seed,
    )

    ac = PhcActorCritic(args.hidden1, args.hidden2).to(device)
    obs_norm = RunningNorm(OBS_DIM, device)
    priv_norm = RunningNorm(PRIV_DIM, device)
    optimizer = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=(device.type == "cuda"))

    start_steps = 0
    best_score = -1e9
    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        sd = ck["ac"]
        old_obs = int(sd["actor_fc0.weight"].shape[1])
        if old_obs < OBS_DIM:
            # Function-preserving zero-padding for new body-schema inputs (304 -> 307)
            pad = OBS_DIM - old_obs
            sd["actor_fc0.weight"] = torch.cat([sd["actor_fc0.weight"], torch.zeros(sd["actor_fc0.weight"].shape[0], pad, device=device)], dim=1)
            cw = sd["critic.0.weight"]
            sd["critic.0.weight"] = torch.cat([cw[:, :old_obs], torch.zeros(cw.shape[0], pad, device=device), cw[:, old_obs:]], dim=1)
            om = ck["obs_mean"].to(device)
            ov = ck["obs_var"].to(device)
            obs_norm.mean = torch.cat([om, torch.zeros(pad, device=device)])
            obs_norm.var = torch.cat([ov, torch.full((pad,), 0.01, device=device)])
            print(f"Upgraded checkpoint obs dim {old_obs} -> {OBS_DIM} (zero-padded body schema)")
        else:
            obs_norm.mean = ck["obs_mean"].to(device)
            obs_norm.var = ck["obs_var"].to(device)
        ac.load_state_dict(sd)
        obs_norm.count = float(ck["obs_count"])
        priv_norm.mean = ck["priv_mean"].to(device)
        priv_norm.var = ck["priv_var"].to(device)
        priv_norm.count = float(ck["priv_count"])
        start_steps = int(ck.get("total_steps", 0))
        best_score = -1e9  # Reset best_score on resume so improved polish weights always export!
        print(f"Resumed from {args.resume} at step {start_steps}")

    N, T = args.num_envs, args.rollout_steps
    batch_size = N * T
    minibatch_size = batch_size // 4
    slot = RolloutSlot(T, N)
    env.reset()

    recent_lens: deque[float] = deque(maxlen=400)
    recent_rews: deque[float] = deque(maxlen=400)
    recent_mpjpe: deque[float] = deque(maxlen=400)
    recent_done: deque[float] = deque(maxlen=400)

    def pack_weights() -> dict[str, np.ndarray]:
        return {
            "obs_mean": np.ascontiguousarray(obs_norm.mean.detach().cpu().numpy(), dtype=np.float32),
            "obs_inv_std": np.ascontiguousarray((1.0 / torch.sqrt(obs_norm.var + 1e-8)).detach().cpu().numpy(), dtype=np.float32),
            "aw0": np.ascontiguousarray(ac.actor_fc0.weight.detach().cpu().numpy(), dtype=np.float32),
            "ab0": np.ascontiguousarray(ac.actor_fc0.bias.detach().cpu().numpy(), dtype=np.float32),
            "aw1": np.ascontiguousarray(ac.actor_fc1.weight.detach().cpu().numpy(), dtype=np.float32),
            "ab1": np.ascontiguousarray(ac.actor_fc1.bias.detach().cpu().numpy(), dtype=np.float32),
            "aw2": np.ascontiguousarray(ac.actor_out.weight.detach().cpu().numpy(), dtype=np.float32),
            "ab2": np.ascontiguousarray(ac.actor_out.bias.detach().cpu().numpy(), dtype=np.float32),
            "log_std": np.ascontiguousarray(ac.log_std.detach().cpu().numpy(), dtype=np.float32),
        }

    print(
        f"SyncOnPolicyPHC-v5 [clips {args.clip_lo}..{args.clip_hi}, morph={args.morph_rand}] "
        f"(16-thr C++ AVX2-4row -> {device} BF16/TF32 Fused PPO) | envs={N}, T={T}, actor={args.hidden1}x{args.hidden2}",
        flush=True,
    )
    total_steps = start_steps
    target_steps = start_steps + args.timesteps
    total_iters = max(1, (args.timesteps + batch_size - 1) // batch_size)
    use_bf16 = (device.type == "cuda")
    t0 = time.perf_counter()

    iteration = 0
    while total_steps < target_steps:
        iteration += 1
        prog = min(1.0, (iteration - 1) / total_iters)
        cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        # Set exploration std BEFORE rollout so C++ rollout and GPU PPO are 100% exact on-policy!
        cur_std = args.std_end + 0.5 * (args.std_start - args.std_end) * (1.0 + np.cos(np.pi * prog))
        ac.log_std.data.fill_(float(np.log(cur_std)))

        env.collect_rollout(pack_weights(), T, slot)
        cur_slot = slot

        # Record finished episodes
        dts, dns = np.nonzero(cur_slot.done)
        for ti, ni in zip(dts, dns):
            recent_lens.append(float(cur_slot.info4[ti, ni, 0]))
            recent_rews.append(float(cur_slot.info4[ti, ni, 1]))
            recent_mpjpe.append(float(cur_slot.info4[ti, ni, 2]) * 1000.0)  # mm
            recent_done.append(float(cur_slot.info4[ti, ni, 3]))

        # Async pinned H2D + GPU RunningNorm (zero CPU norm overhead!)
        raw_obs_g = cur_slot.raw_obs_t.reshape(-1, OBS_DIM).to(device, non_blocking=True)
        raw_priv_g = cur_slot.priv_obs_t.reshape(-1, PRIV_DIM).to(device, non_blocking=True)
        obs_norm.update(raw_obs_g)
        priv_norm.update(raw_priv_g)

        rew_t = cur_slot.rew_t.to(device, non_blocking=True)
        done_t = cur_slot.done_t.to(device, non_blocking=True).to(torch.float32)
        b_obs = cur_slot.norm_obs_t.reshape(-1, OBS_DIM).to(device, non_blocking=True)

        pm_g = priv_norm.mean
        ps_g = torch.rsqrt(priv_norm.var + 1e-8)
        om_g = obs_norm.mean
        os_g = torch.rsqrt(obs_norm.var + 1e-8)

        b_priv = torch.clamp((raw_priv_g - pm_g) * ps_g, -10.0, 10.0)
        b_crit_in = torch.cat([b_obs, b_priv], dim=-1)
        next_o = torch.clamp((cur_slot.next_raw_obs_t.to(device, non_blocking=True) - om_g) * os_g, -10.0, 10.0)
        next_p = torch.clamp((cur_slot.next_priv_obs_t.to(device, non_blocking=True) - pm_g) * ps_g, -10.0, 10.0)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            val_t = ac.critic(b_crit_in).squeeze(-1).float().reshape(T, N)
            next_val_t = ac.critic(torch.cat([next_o, next_p], dim=-1)).squeeze(-1).float()
        with torch.no_grad():
            adv_t = torch.zeros_like(rew_t)
            last_gae = torch.zeros(N, dtype=torch.float32, device=device)
            gamma, lam = 0.99, 0.95
            for t in reversed(range(T)):
                nt = 1.0 - done_t[t]
                nv = next_val_t if t == T - 1 else val_t[t + 1]
                delta = rew_t[t] + gamma * nv * nt - val_t[t]
                last_gae = delta + gamma * lam * nt * last_gae
                adv_t[t] = last_gae
            ret_t = adv_t + val_t

        b_act = cur_slot.act_t.reshape(-1, ACT_DIM).to(device, non_blocking=True)
        b_logp = cur_slot.logp_t.reshape(-1).to(device, non_blocking=True)
        b_adv = adv_t.reshape(-1)
        b_ret = ret_t.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        for _ in range(4):
            perm = torch.randperm(batch_size, device=device)
            kl_sum = torch.zeros((), device=device)
            for start in range(0, batch_size, minibatch_size):
                mb = perm[start : start + minibatch_size]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    mean = ac.actor_mean(b_obs[mb]).float()
                    new_val = ac.critic(b_crit_in[mb]).squeeze(-1).float()
                log_std = torch.clamp(ac.log_std, -3.8, 0.3)
                z = (b_act[mb] - mean) * torch.exp(-log_std)
                new_logp = (-0.5 * (z * z) - log_std - HALF_LOG_2PI).sum(dim=-1)

                log_ratio = torch.clamp(new_logp - b_logp[mb], -10.0, 10.0)
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    kl_sum += ((ratio - 1.0) - log_ratio).mean()

                pg_loss = torch.max(-b_adv[mb] * ratio, -b_adv[mb] * torch.clamp(ratio, 0.8, 1.2)).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                loss = pg_loss + 0.5 * v_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                optimizer.step()
            if (kl_sum / 4.0).item() > 0.04:
                break

        total_steps += batch_size

        if iteration % 40 == 0 or total_steps >= target_steps:
            el = time.perf_counter() - t0
            fps = (total_steps - start_steps) / max(el, 1e-6)
            m_rew = float(np.mean(recent_rews)) if recent_rews else 0.0
            m_sec = (float(np.mean(recent_lens)) * 0.02) if recent_lens else 0.0
            m_mpjpe = float(np.mean(recent_mpjpe)) if recent_mpjpe else 999.0
            m_done = (100.0 * float(np.mean(recent_done))) if recent_done else 0.0
            std_v = float(torch.exp(ac.log_std).mean().item())
            print(
                f"[Step {total_steps:>8d}] fps={fps:6.0f} ({fps*0.02:6.0f}xRT) | lr={cur_lr:.1e} | "
                f"rew={m_rew:6.1f} | surv={m_sec:4.2f}s | done={m_done:5.1f}% | "
                f"MPJPE={m_mpjpe:5.1f}mm | std={std_v:.3f}",
                flush=True,
            )
            score = m_done * 2.0 - m_mpjpe * 0.5 + m_rew * 0.1
            if len(recent_rews) >= 50 and score > best_score:
                best_score = score
                torch.save(
                    {
                        "ac": ac.state_dict(),
                        "obs_mean": obs_norm.mean.cpu(),
                        "obs_var": obs_norm.var.cpu(),
                        "obs_count": obs_norm.count,
                        "priv_mean": priv_norm.mean.cpu(),
                        "priv_var": priv_norm.var.cpu(),
                        "priv_count": priv_norm.count,
                        "total_steps": total_steps,
                        "best_score": best_score,
                    },
                    out_dir / "best_phc.pt",
                )
                export_phcw(ac, obs_norm, out_bin)

    env.close()
    print(f"Done! Total time: {time.perf_counter() - t0:.1f}s | Best score: {best_score:.1f} | Saved -> {out_bin}")


if __name__ == "__main__":
    main()
