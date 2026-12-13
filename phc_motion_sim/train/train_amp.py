"""Phase 2: GPU AMP (Adversarial Motion Priors) + 16-Thread C++17 AVX2 Engine.

Trains an autonomous, zero-tremor, multi-body-generalized human locomotion controller that:
  - NEVER receives future mocap frames or traces a fixed reference trajectory!
  - Moves freely toward any commanded (target_heading, target_speed) across 1.1..4.3 m/s + sharp turns
  - Learns natural, relaxed human biomechanics from a GPU LSGAN Style Discriminator trained on CMU mocap transitions
  - Runs on MuJoCo implicitfast <position> actuators + 35ms physiological muscle filter (zero tremor, ~0% saturation)
"""

from __future__ import annotations

import argparse
from collections import deque
import ctypes
from pathlib import Path
import struct
import time

import mujoco
import numpy as np
import torch
import torch.nn as nn


OBS_DIM = 149
AMP_DIM = 91
ACT_DIM = 33
HALF_LOG_2PI = 0.9189385332046727
MAGIC_WEIGHTS = b"AMPW"
EE_IDX = (3, 5, 7, 9)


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


class AmpVecEnv:
    def __init__(
        self,
        xml_path: Path,
        clips_bin: Path,
        dll_path: Path,
        num_envs: int = 256,
        num_threads: int = 16,
        clip_lo: int = 6,
        clip_hi: int = 13,
        use_morph_rand: bool = True,
        seed: int = 42,
    ) -> None:
        self._lib = ctypes.CDLL(str(dll_path))
        c_f = ctypes.POINTER(ctypes.c_float)
        c_u8 = ctypes.POINTER(ctypes.c_uint8)

        self._lib.amp_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32,
        ]
        self._lib.amp_create.restype = ctypes.c_void_p
        self._lib.amp_reset_all.argtypes = [ctypes.c_void_p]
        self._lib.amp_reset_all.restype = None
        self._lib.amp_collect_rollout.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(RolloutWeightsC), ctypes.c_int,
            c_f, c_f, c_f, c_f, c_f, c_f, c_f, c_u8, c_f, c_f,
        ]
        self._lib.amp_collect_rollout.restype = None
        self._lib.amp_destroy.argtypes = [ctypes.c_void_p]
        self._lib.amp_destroy.restype = None

        mj_dll = Path(mujoco.__file__).resolve().parent / "mujoco.dll"
        self._handle = self._lib.amp_create(
            str(mj_dll).encode("utf-8"), str(xml_path).encode("utf-8"), str(clips_bin).encode("utf-8"),
            num_envs, num_threads, clip_lo, clip_hi, 1 if use_morph_rand else 0, seed,
        )
        if not self._handle:
            raise RuntimeError("amp_create failed")

    def reset(self) -> None:
        self._lib.amp_reset_all(self._handle)

    def collect_rollout(self, w_dict: dict[str, np.ndarray], T: int, slot: "AmpSlot") -> None:
        c_f = ctypes.POINTER(ctypes.c_float)
        c_u8 = ctypes.POINTER(ctypes.c_uint8)
        w = RolloutWeightsC(
            h1=int(w_dict["aw0"].shape[0]), h2=int(w_dict["aw1"].shape[0]),
            obs_mean=w_dict["obs_mean"].ctypes.data_as(c_f),
            obs_inv_std=w_dict["obs_inv_std"].ctypes.data_as(c_f),
            aw0=w_dict["aw0"].ctypes.data_as(c_f), ab0=w_dict["ab0"].ctypes.data_as(c_f),
            aw1=w_dict["aw1"].ctypes.data_as(c_f), ab1=w_dict["ab1"].ctypes.data_as(c_f),
            aw2=w_dict["aw2"].ctypes.data_as(c_f), ab2=w_dict["ab2"].ctypes.data_as(c_f),
            log_std=w_dict["log_std"].ctypes.data_as(c_f),
        )
        self._lib.amp_collect_rollout(
            self._handle, ctypes.byref(w), T,
            slot.raw_obs.ctypes.data_as(c_f), slot.norm_obs.ctypes.data_as(c_f),
            slot.amp_s.ctypes.data_as(c_f), slot.amp_sn.ctypes.data_as(c_f),
            slot.act.ctypes.data_as(c_f), slot.logp.ctypes.data_as(c_f),
            slot.task_rew.ctypes.data_as(c_f), slot.done.ctypes.data_as(c_u8),
            slot.next_raw_obs.ctypes.data_as(c_f), slot.info4.ctypes.data_as(c_f),
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.amp_destroy(self._handle)
            self._handle = None


class AmpSlot:
    def __init__(self, T: int, N: int) -> None:
        pin = torch.cuda.is_available()
        def alloc(shape, dtype):
            t = torch.empty(shape, dtype=dtype, pin_memory=pin)
            return t, t.numpy()
        self.raw_obs_t, self.raw_obs = alloc((T, N, OBS_DIM), torch.float32)
        self.norm_obs_t, self.norm_obs = alloc((T, N, OBS_DIM), torch.float32)
        self.amp_s_t, self.amp_s = alloc((T, N, AMP_DIM), torch.float32)
        self.amp_sn_t, self.amp_sn = alloc((T, N, AMP_DIM), torch.float32)
        self.act_t, self.act = alloc((T, N, ACT_DIM), torch.float32)
        self.logp_t, self.logp = alloc((T, N), torch.float32)
        self.task_rew_t, self.task_rew = alloc((T, N), torch.float32)
        self.done_t, self.done = alloc((T, N), torch.uint8)
        self.next_raw_obs_t, self.next_raw_obs = alloc((N, OBS_DIM), torch.float32)
        self.info4 = np.zeros((T, N, 4), dtype=np.float32)


def _quat_to_mat_batch(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    m = np.empty((len(q), 3, 3), dtype=np.float64)
    m[:, 0, 0] = 1 - 2*(y*y + z*z); m[:, 0, 1] = 2*(x*y - w*z);     m[:, 0, 2] = 2*(x*z + w*y)
    m[:, 1, 0] = 2*(x*y + w*z);     m[:, 1, 1] = 1 - 2*(x*x + z*z); m[:, 1, 2] = 2*(y*z - w*x)
    m[:, 2, 0] = 2*(x*z - w*y);     m[:, 2, 1] = 2*(y*z + w*x);     m[:, 2, 2] = 1 - 2*(x*x + y*y)
    return m


def _quat_rotate_batch(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = q[:, 0:1]
    qv = q[:, 1:4]
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def build_real_amp_transitions(clips_bin: Path, clip_lo: int, clip_hi: int, clean: bool = False, max_yaw_rate: float = 0.6) -> np.ndarray:
    """clean=True: (1) drop baseball set-stance idle frames (clips 14-18) whose glove/arm posture contaminates
    locomotion arm style, (2) keep only straightaway frames (|yaw rate| < max_yaw_rate) so turning head/lean
    is not learned as straight-line style, (3) random-subsample each speed bucket instead of truncating."""
    """Extract exact 182D (s_t, s_{t+1}) real human mocap transitions matching amp_vec_env.cpp."""
    buf = clips_bin.read_bytes()
    assert buf[:4] == b"PHC1"
    n_clips, nq, nv, kd = struct.unpack_from("<IIII", buf, 4)
    off = 20
    pairs = []
    hi = (n_clips - 1) if clip_hi < 0 else min(clip_hi, n_clips - 1)
    for cid in range(n_clips):
        nf, _dt = struct.unpack_from("<If", buf, off)
        off += 8
        qpos = np.frombuffer(buf, dtype="<f4", count=nf * nq, offset=off).reshape(nf, nq).astype(np.float64)
        off += nf * nq * 4
        qvel = np.frombuffer(buf, dtype="<f4", count=nf * nv, offset=off).reshape(nf, nv).astype(np.float64)
        off += nf * nv * 4
        kpts = np.frombuffer(buf, dtype="<f4", count=nf * kd, offset=off).reshape(nf, 10, 3).astype(np.float64)
        off += nf * kd * 4
        if not (clip_lo <= cid <= hi or ((not clean) and 14 <= cid <= 18)) or nf < 3:
            continue

        ppos = qpos[:, 0:3]
        pquat = qpos[:, 3:7]
        m = _quat_to_mat_batch(pquat)
        fx, fy = m[:, 0, 0], m[:, 1, 0]
        hn = np.hypot(fx, fy)
        ch = np.where(hn > 1e-6, fx / np.maximum(hn, 1e-6), 1.0)
        sh = np.where(hn > 1e-6, fy / np.maximum(hn, 1e-6), 0.0)

        def w2h(v: np.ndarray) -> np.ndarray:
            return np.stack([ch * v[:, 0] + sh * v[:, 1], -sh * v[:, 0] + ch * v[:, 1], v[:, 2]], axis=-1)

        c0 = w2h(m[:, :, 0])
        c2 = w2h(m[:, :, 2])
        lv = w2h(qvel[:, 0:3])
        av = w2h(_quat_rotate_batch(pquat, qvel[:, 3:6]))
        ees = np.concatenate([w2h(kpts[:, ki] - ppos) for ki in EE_IDX], axis=-1)
        min_fz = np.minimum(kpts[:, 7, 2:3], kpts[:, 9, 2:3])
        pz_rel = np.clip(ppos[:, 2:3] - min_fz, 0.0, 1.8)

        feats = np.concatenate([
            pz_rel, c0, c2, lv, av, qpos[:, 7:40], qvel[:, 6:39] * 0.1, ees
        ], axis=-1).astype(np.float32)
        assert feats.shape[1] == AMP_DIM
        clip_pairs = np.concatenate([feats[:-1], feats[1:]], axis=-1)
        spds = np.hypot(qvel[:-1, 0], qvel[:-1, 1])
        if 14 <= cid <= 18:
            # Only keep quiet athletic standing-ready frames (<0.25 m/s) from sports clips for Bucket 0!
            mask = spds < 0.25
            if np.any(mask):
                pairs.append((clip_pairs[mask], spds[mask]))
        elif clean:
            # Turning rate of the SMOOTHED travel direction (0.5 s window): keeps natural pelvis/torso
            # rotation of straight gait, removes genuine curved-path turning frames.
            nfp = qvel.shape[0]
            win = max(3, int(round(0.5 / max(_dt, 1e-3))))
            ker = np.ones(win) / win
            vxs = np.convolve(qvel[:, 0], ker, mode="same")
            vys = np.convolve(qvel[:, 1], ker, mode="same")
            ang = np.unwrap(np.arctan2(vys, vxs))
            turn = np.abs(np.gradient(ang) / max(_dt, 1e-3))
            moving = np.hypot(vxs, vys) > 0.3
            straight = (turn[: nfp - 1] < max_yaw_rate) | (~moving[: nfp - 1])
            if np.any(straight):
                pairs.append((clip_pairs[straight], spds[straight]))
        else:
            pairs.append((clip_pairs, spds))

    # 4-Bucket Speed-Balanced AMP dataset: Stand (0-0.5), Walk (0.5-1.9), Run (1.9-3.5), Sprint (3.5+)
    all_p = np.concatenate([p for p, _ in pairs], axis=0)
    all_s = np.concatenate([s for _, s in pairs], axis=0)
    buckets = [
        all_p[all_s < 0.55],
        all_p[(all_s >= 0.55) & (all_s < 1.95)],
        all_p[(all_s >= 1.95) & (all_s < 3.50)],
        all_p[all_s >= 3.50],
    ]
    balanced = []
    target_per_bucket = 600
    for bi, b in enumerate(buckets):
        if len(b) == 0:
            continue
        if clean:
            rng = np.random.default_rng(1234 + bi)
            balanced.append(b[rng.choice(len(b), size=target_per_bucket, replace=len(b) < target_per_bucket)])
        else:
            reps = max(1, int(np.ceil(target_per_bucket / len(b))))
            balanced.append(np.tile(b, (reps, 1))[:target_per_bucket])
        print(f"  AMP speed bucket {bi}: {len(b)} raw -> {target_per_bucket} balanced transitions", flush=True)

    all_pairs = np.concatenate(balanced, axis=0)
    print(f"Loaded {len(all_pairs)} speed-balanced real human AMP transitions ({all_pairs.shape[1]}D) from clips {clip_lo}..{hi}", flush=True)
    return all_pairs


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

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) * torch.rsqrt(self.var + 1e-8), -10.0, 10.0)


class AmpActorCritic(nn.Module):
    def __init__(self, h1: int = 512, h2: int = 512) -> None:
        super().__init__()
        self.actor_fc0 = nn.Linear(OBS_DIM, h1)
        self.actor_fc1 = nn.Linear(h1, h2)
        self.actor_out = nn.Linear(h2, ACT_DIM)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -2.0))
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


class AmpDiscriminator(nn.Module):
    def __init__(self, in_dim: int = AMP_DIM * 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.SiLU(),
            nn.Linear(256, 256), nn.SiLU(),
            nn.Linear(256, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
        nn.init.uniform_(self.net[-1].weight, -0.02, 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def export_ampw(ac: AmpActorCritic, obs_norm: RunningNorm, out_bin: Path) -> None:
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
    p = argparse.ArgumentParser(description="Phase 2: GPU AMP Autonomous Style-Driven Human Locomotion")
    p.add_argument("--timesteps", type=int, default=60_000_000)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--num-threads", type=int, default=16)
    p.add_argument("--rollout-steps", type=int, default=64)
    p.add_argument("--lr", type=float, default=2.0e-4)
    p.add_argument("--min-lr", type=float, default=2.0e-5)
    p.add_argument("--disc-lr", type=float, default=4.0e-5)
    p.add_argument("--std-start", type=float, default=0.12)
    p.add_argument("--std-end", type=float, default=0.03)
    p.add_argument("--style-weight", type=float, default=0.65)
    p.add_argument("--clip-lo", type=int, default=6)
    p.add_argument("--clip-hi", type=int, default=13)
    p.add_argument("--morph-rand", type=int, default=1)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    root = Path(__file__).resolve().parent.parent
    out_dir = args.out_dir or (root / "train" / "checkpoints" / "amp_locomotion_v1")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_bin = out_dir / "amp_policy.bin"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    real_np = build_real_amp_transitions(root / "data" / "phc_clips.bin", args.clip_lo, args.clip_hi)
    real_gpu = torch.from_numpy(real_np).to(device)

    env = AmpVecEnv(
        xml_path=root / "models" / "phc_humanoid.xml",
        clips_bin=root / "data" / "phc_clips.bin",
        dll_path=root / "runtime_cpp" / "amp_vec_env.dll",
        num_envs=args.num_envs, num_threads=args.num_threads,
        clip_lo=args.clip_lo, clip_hi=args.clip_hi,
        use_morph_rand=(args.morph_rand != 0), seed=args.seed,
    )

    ac = AmpActorCritic(512, 512).to(device)
    disc = AmpDiscriminator(AMP_DIM * 2).to(device)
    obs_norm = RunningNorm(OBS_DIM, device)
    amp_norm = RunningNorm(AMP_DIM * 2, device)
    amp_norm.update(real_gpu)

    opt_ac = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=(device.type == "cuda"))
    opt_disc = torch.optim.Adam(disc.parameters(), lr=args.disc_lr, weight_decay=1e-4, fused=(device.type == "cuda"))

    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        ac.load_state_dict(ck["ac"])
        obs_norm.mean = ck["obs_mean"].to(device)
        obs_norm.var = ck["obs_var"].to(device)
        obs_norm.count = float(ck["obs_count"])
        print(f"Resumed AMP Actor/Critic from {args.resume} (fresh Discriminator for clean style gradient)", flush=True)

    N, T = args.num_envs, args.rollout_steps
    batch_size = N * T
    minibatch_size = batch_size // 4
    slot = AmpSlot(T, N)
    env.reset()

    # Policy AMP replay buffer (200k transitions on GPU) so discriminator doesn't overfit to latest batch
    buf_cap = 200_000
    pol_buf = torch.zeros((buf_cap, AMP_DIM * 2), dtype=torch.float32, device=device)
    pol_buf_sz = 0
    pol_buf_ptr = 0

    recent_lens: deque[float] = deque(maxlen=400)
    recent_task: deque[float] = deque(maxlen=400)
    recent_spde: deque[float] = deque(maxlen=400)
    recent_qacc: deque[float] = deque(maxlen=400)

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
        f"Phase2-AMP [clips {args.clip_lo}..{args.clip_hi}, morph={args.morph_rand}, w_style={args.style_weight:.2f}] "
        f"(16-thr C++ AVX2 -> {device} LSGAN-AMP + PPO) | envs={N}, T={T}",
        flush=True,
    )
    total_steps = 0
    total_iters = max(1, (args.timesteps + batch_size - 1) // batch_size)
    use_bf16 = (device.type == "cuda")
    best_score = -1e9
    t0 = time.perf_counter()

    iteration = 0
    while total_steps < args.timesteps:
        iteration += 1
        prog = min(1.0, (iteration - 1) / total_iters)
        cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * prog))
        for pg in opt_ac.param_groups:
            pg["lr"] = cur_lr
        cur_std = args.std_end + 0.5 * (args.std_start - args.std_end) * (1.0 + np.cos(np.pi * prog))
        ac.log_std.data.fill_(float(np.log(cur_std)))

        env.collect_rollout(pack_weights(), T, slot)

        dts, dns = np.nonzero(slot.done)
        for ti, ni in zip(dts, dns):
            recent_lens.append(float(slot.info4[ti, ni, 0]))
            recent_task.append(float(slot.info4[ti, ni, 1]))
            recent_spde.append(float(slot.info4[ti, ni, 2]))
            recent_qacc.append(float(slot.info4[ti, ni, 3]))

        raw_obs_g = slot.raw_obs_t.reshape(-1, OBS_DIM).to(device, non_blocking=True)
        obs_norm.update(raw_obs_g)
        b_obs = slot.norm_obs_t.reshape(-1, OBS_DIM).to(device, non_blocking=True)
        next_o = obs_norm.normalize(slot.next_raw_obs_t.to(device, non_blocking=True))

        amp_pair = torch.cat([
            slot.amp_s_t.reshape(-1, AMP_DIM).to(device, non_blocking=True),
            slot.amp_sn_t.reshape(-1, AMP_DIM).to(device, non_blocking=True),
        ], dim=-1)
        amp_norm.update(amp_pair)

        # Insert into circular policy AMP buffer
        end_p = pol_buf_ptr + batch_size
        if end_p <= buf_cap:
            pol_buf[pol_buf_ptr:end_p] = amp_pair
        else:
            k1 = buf_cap - pol_buf_ptr
            pol_buf[pol_buf_ptr:] = amp_pair[:k1]
            pol_buf[: batch_size - k1] = amp_pair[k1:]
        pol_buf_ptr = end_p % buf_cap
        pol_buf_sz = min(buf_cap, pol_buf_sz + batch_size)

        # 1. Compute AMP Style Reward from current Discriminator
        with torch.no_grad():
            d_pol = disc(amp_norm.normalize(amp_pair))
            r_style = torch.clamp(1.0 - 0.25 * (d_pol - 1.0) ** 2, min=0.0).reshape(T, N)
            r_task = slot.task_rew_t.to(device, non_blocking=True)
            rew_t = args.style_weight * r_style + (1.0 - args.style_weight) * r_task

        # 2. Update AMP LSGAN Discriminator (1 step/iter + instance noise + logit_reg + R1 GP = zero memorization!)
        r_idx = torch.randint(0, len(real_gpu), (2048,), device=device)
        p_idx = torch.randint(0, pol_buf_sz, (2048,), device=device)
        x_real = (amp_norm.normalize(real_gpu[r_idx]) + 0.06 * torch.randn(2048, AMP_DIM * 2, device=device)).requires_grad_(True)
        x_fake = amp_norm.normalize(pol_buf[p_idx]) + 0.06 * torch.randn(2048, AMP_DIM * 2, device=device)

        out_real = disc(x_real)
        out_fake = disc(x_fake)
        loss_real = 0.5 * ((out_real - 1.0) ** 2).mean()
        loss_fake = 0.5 * ((out_fake + 1.0) ** 2).mean()

        grad_real = torch.autograd.grad(out_real.sum(), x_real, create_graph=True)[0]
        gp = 10.0 * 0.5 * (grad_real.pow(2).sum(dim=-1)).mean()
        logit_reg = 0.05 * (disc.net[-1].weight.pow(2).sum())
        d_loss = loss_real + loss_fake + gp + logit_reg

        opt_disc.zero_grad(set_to_none=True)
        d_loss.backward()
        opt_disc.step()
        d_real_m = float(out_real.mean().item())
        d_fake_m = float(out_fake.mean().item())

        # 3. GAE (done==1 fallen -> zero bootstrap; done==2 timeout -> bootstrap!)
        done_u8 = slot.done_t.to(device, non_blocking=True)
        is_done = (done_u8 > 0).to(torch.float32)
        is_term = (done_u8 == 1).to(torch.float32)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            val_t = ac.critic(b_obs).squeeze(-1).float().reshape(T, N)
            next_val_t = ac.critic(next_o).squeeze(-1).float()
        with torch.no_grad():
            adv_t = torch.zeros_like(rew_t)
            last_gae = torch.zeros(N, dtype=torch.float32, device=device)
            gamma, lam = 0.99, 0.95
            for t in reversed(range(T)):
                nt_boot = 1.0 - is_term[t]
                nt_gae = 1.0 - is_done[t]
                nv = next_val_t if t == T - 1 else val_t[t + 1]
                delta = rew_t[t] + gamma * nv * nt_boot - val_t[t]
                last_gae = delta + gamma * lam * nt_gae * last_gae
                adv_t[t] = last_gae
            ret_t = adv_t + val_t

        b_act = slot.act_t.reshape(-1, ACT_DIM).to(device, non_blocking=True)
        b_logp = slot.logp_t.reshape(-1).to(device, non_blocking=True)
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
                    new_val = ac.critic(b_obs[mb]).squeeze(-1).float()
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

                opt_ac.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt_ac.step()
            if (kl_sum / 4.0).item() > 0.04:
                break

        total_steps += batch_size

        if iteration % 80 == 0 or total_steps >= args.timesteps:
            el = time.perf_counter() - t0
            fps = total_steps / max(el, 1e-6)
            m_sec = (float(np.mean(recent_lens)) * 0.02) if recent_lens else 0.0
            m_task = float(np.mean(recent_task)) if recent_task else 0.0
            m_spde = float(np.mean(recent_spde)) if recent_spde else 9.9
            m_qacc = float(np.mean(recent_qacc)) if recent_qacc else 999.0
            m_sty = float(r_style.mean().item())
            print(
                f"[Step {total_steps:>8d}] fps={fps:6.0f} ({fps*0.02:6.0f}xRT) | surv={m_sec:5.2f}s | "
                f"r_style={m_sty:.3f} r_task={m_task:.3f} | v_err={m_spde:.2f}m/s | qacc={m_qacc:5.1f} | "
                f"D(r/f)={d_real_m:+.2f}/{d_fake_m:+.2f}",
                flush=True,
            )
            score = m_sec * 10.0 + m_sty * 40.0 + m_task * 40.0 - m_spde * 15.0
            if len(recent_lens) >= 30 and score > best_score:
                best_score = score
                torch.save({
                    "ac": ac.state_dict(), "disc": disc.state_dict(),
                    "obs_mean": obs_norm.mean.cpu(), "obs_var": obs_norm.var.cpu(), "obs_count": obs_norm.count,
                    "total_steps": total_steps, "best_score": best_score,
                }, out_dir / "best_amp.pt")
                export_ampw(ac, obs_norm, out_bin)

    env.close()
    print(f"Done! Total time: {time.perf_counter() - t0:.1f}s | Best score: {best_score:.1f} | Saved -> {out_bin}")


if __name__ == "__main__":
    main()
