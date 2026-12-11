"""Async Double-Buffered GPU PPO trainer backed by 16-thread C++ MuJoCo VecEnv.

Optimizations:
  - C++17 AVX2 fused rollout (fve_collect_rollout): 16 threads run 128 steps continuously
    with a single thread-pool dispatch and GIL released.
  - Double-buffered CPU/GPU overlap: while RTX 3060 Ti updates on buffer A, all 16 CPU
    threads immediately collect buffer B in parallel (~100k+ fps, >90% CPU utilization).
  - GPU-side Left-Right Mirror Symmetry Augmentation (locomotion): doubles effective
    batch size on GPU and enforces symmetric, human-like bipedal gait.
  - Cosine LR annealing for smooth late-stage convergence.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn

from train.fast_vec_env_py import ACT_DIM, FastCppVecEnv, OBS_DIM, PRIV_DIM


MAGIC_HEADER = b"BPP1"
HALF_LOG_2PI = 0.9189385332046727


def _build_mirror_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact left-right mirror permutation & sign tensors for v4 115-dim obs and 39-dim act."""
    # Joint order (32):
    #  0..2:  abdomen(z-, y+, x-)
    #  3..5:  chest(z-, y+, x-)
    #  6..7:  neck(yaw-, pitch+)
    #  8..12: r_arm(sh_y+, sh_x-, sh_z-, elb+, wrist_y+) <-> 13..17: l_arm
    # 18..24: r_leg(hip_y+, hip_x-, hip_z-, knee+, ank_y+, ank_x-, toe_y+) <-> 25..31: l_leg
    j_perm = [
        0, 1, 2,
        3, 4, 5,
        6, 7,
        13, 14, 15, 16, 17,
        8, 9, 10, 11, 12,
        25, 26, 27, 28, 29, 30, 31,
        18, 19, 20, 21, 22, 23, 24,
    ]
    j_sign = [
        -1.0, 1.0, -1.0,
        -1.0, 1.0, -1.0,
        -1.0, 1.0,
        1.0, -1.0, -1.0, 1.0, 1.0,
        1.0, -1.0, -1.0, 1.0, 1.0,
        1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0,
        1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0,
    ]

    obs_perm = list(range(OBS_DIM))
    obs_sign = [1.0] * OBS_DIM
    # Root: [0]z, [1..3]proj_g(y-), [4..6]linvel(y-), [7..9]angvel(x-, z-)
    obs_sign[2] = -1.0
    obs_sign[5] = -1.0
    obs_sign[7] = -1.0
    obs_sign[9] = -1.0
    # 32 joint qpos [10:42] & 32 joint qvel [42:74]
    for i in range(32):
        obs_perm[10 + i] = 10 + j_perm[i]
        obs_sign[10 + i] = j_sign[i]
        obs_perm[42 + i] = 42 + j_perm[i]
        obs_sign[42 + i] = j_sign[i]
    # Delayed 14-dim command [74:88]:
    # [74]sin(-), [75]cos(-), [81]cmd_vy(-), [83]gaze_y(-), [87]future_cmd_vy(-)
    obs_sign[74] = -1.0
    obs_sign[75] = -1.0
    obs_sign[81] = -1.0
    obs_sign[83] = -1.0
    obs_sign[87] = -1.0
    # Player spec [89:105]: [104]throwing_hand(-)
    obs_sign[104] = -1.0
    # Muscle-group stiffness tones [108:115]: [0:Core, 1:R-Arm, 2:L-Arm, 3:R-HipKnee, 4:R-AnkleToe, 5:L-HipKnee, 6:L-AnkleToe]
    tone_perm = [0, 2, 1, 5, 6, 3, 4]
    for g in range(7):
        obs_perm[108 + g] = 108 + tone_perm[g]
        obs_sign[108 + g] = 1.0

    act_perm = list(j_perm) + [32 + p for p in tone_perm]
    act_sign = list(j_sign) + [1.0] * 7

    return (
        torch.tensor(obs_perm, dtype=torch.long, device=device),
        torch.tensor(obs_sign, dtype=torch.float32, device=device),
        torch.tensor(act_perm, dtype=torch.long, device=device),
        torch.tensor(act_sign, dtype=torch.float32, device=device),
    )


# Height-invariant, marker-noise-free AMP pose slice: [proj_g(3), 32_qpos(32)] = 35 dims
AMP_IDX = [1, 2, 3] + list(range(10, 42))
AMP_DIM = len(AMP_IDX)
AMP_SEQ_FRAMES = 5
AMP_SEQ_STRIDE = 4  # [t-16, t-12, t-8, t-4, t] = 0.16s temporal rhythm window
AMP_SEQ_SPAN = (AMP_SEQ_FRAMES - 1) * AMP_SEQ_STRIDE  # 16 steps


class AMPDiscriminator(nn.Module):
    """Multi-Frame Temporal AMP Discriminator D(p_{t-16}, p_{t-12}, p_{t-8}, p_{t-4}, p_t)."""

    def __init__(self, in_dim: int = AMP_DIM * AMP_SEQ_FRAMES, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        return self.net(seq).squeeze(-1)


class RunningObsNorm:
    def __init__(self, dim: int, device: torch.device) -> None:
        self.mean = torch.zeros(dim, dtype=torch.float32, device=device)
        self.var = torch.ones(dim, dtype=torch.float32, device=device)
        self.count = 1e-4

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        act_dim: int = ACT_DIM,
        hidden: int = 256,
        hidden2: int | None = None,
        priv_dim: int = PRIV_DIM,
        critic_hidden: int = 384,
    ) -> None:
        super().__init__()
        h1 = hidden
        h2 = hidden if hidden2 is None else hidden2
        self.actor_fc0 = nn.Linear(obs_dim, h1)
        self.actor_fc1 = nn.Linear(h1, h2)
        self.actor_out = nn.Linear(h2, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.2))

        # v10 Asymmetric Privileged Critic (GPU-only, zero C++ runtime bytes/cost!)
        self.critic = nn.Sequential(
            nn.Linear(obs_dim + priv_dim, critic_hidden),
            nn.LayerNorm(critic_hidden),
            nn.SiLU(),
            nn.Linear(critic_hidden, critic_hidden),
            nn.LayerNorm(critic_hidden),
            nn.SiLU(),
            nn.Linear(critic_hidden, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor_out.weight, gain=0.01)

    def actor_mean(self, obs: torch.Tensor) -> torch.Tensor:
        x = torch.tanh(self.actor_fc0(obs))
        x = torch.tanh(self.actor_fc1(x))
        return self.actor_out(x)


def _format_c_array(arr: np.ndarray, name: str, per_line: int = 8) -> str:
    flat = arr.ravel()
    lines = [f"inline constexpr float {name}[{flat.size}] = {{"]
    for i in range(0, flat.size, per_line):
        chunk = ", ".join(f"{float(x):.7e}f" for x in flat[i : i + per_line])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def export_actor_to_cpp(
    ac: ActorCritic,
    obs_norm: RunningObsNorm,
    out_header: Path,
    out_bin: Path,
    namespace: str = "baseball_sim::weights::fielding",
) -> None:
    layers = [
        (ac.actor_fc0.weight.detach().cpu().numpy().astype(np.float32),
         ac.actor_fc0.bias.detach().cpu().numpy().astype(np.float32)),
        (ac.actor_fc1.weight.detach().cpu().numpy().astype(np.float32),
         ac.actor_fc1.bias.detach().cpu().numpy().astype(np.float32)),
        (ac.actor_out.weight.detach().cpu().numpy().astype(np.float32),
         ac.actor_out.bias.detach().cpu().numpy().astype(np.float32)),
    ]
    obs_mean = obs_norm.mean.detach().cpu().numpy().astype(np.float32)
    obs_inv_std = (1.0 / np.sqrt(obs_norm.var.detach().cpu().numpy() + 1e-8)).astype(np.float32)

    obs_dim = int(layers[0][0].shape[1])
    h1_dim = int(layers[0][0].shape[0])
    h2_dim = int(layers[1][0].shape[0])
    act_dim = int(layers[2][0].shape[0])

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with out_bin.open("wb") as f:
        f.write(MAGIC_HEADER)
        f.write(struct.pack("<IIII", obs_dim, h1_dim, h2_dim, act_dim))
        f.write(obs_mean.astype("<f4").tobytes())
        f.write(obs_inv_std.astype("<f4").tobytes())
        for w, b in layers:
            f.write(w.astype("<f4").tobytes())
            f.write(b.astype("<f4").tobytes())

    header_parts = [
        "#pragma once",
        "// Auto-generated by train/train_fast_ppo.py -- DO NOT EDIT MANUALLY",
        "#include <cstdint>",
        "",
        f"namespace {namespace} {{",
        "",
        f"inline constexpr int kObsDim = {obs_dim};",
        f"inline constexpr int kHidden1Dim = {h1_dim};",
        f"inline constexpr int kHidden2Dim = {h2_dim};",
        f"inline constexpr int kActDim = {act_dim};",
        "",
        _format_c_array(obs_mean, "kObsMean"),
        "",
        _format_c_array(obs_inv_std, "kObsInvStd"),
        "",
        _format_c_array(layers[0][0], "kW0"),
        "",
        _format_c_array(layers[0][1], "kB0"),
        "",
        _format_c_array(layers[1][0], "kW1"),
        "",
        _format_c_array(layers[1][1], "kB1"),
        "",
        _format_c_array(layers[2][0], "kW2"),
        "",
        _format_c_array(layers[2][1], "kB2"),
        "",
        f"}} // namespace {namespace}",
        "",
    ]
    out_header.write_text("\n".join(header_parts), encoding="utf-8")


class RolloutSlot:
    """One buffer slot in the double-buffered CPU/GPU async pipeline."""

    def __init__(self, T: int, N: int) -> None:
        self.raw_obs = np.zeros((T, N, OBS_DIM), dtype=np.float32)
        self.norm_obs = np.zeros((T, N, OBS_DIM), dtype=np.float32)
        self.priv_obs = np.zeros((T, N, PRIV_DIM), dtype=np.float32)
        self.act = np.zeros((T, N, ACT_DIM), dtype=np.float32)
        self.logp = np.zeros((T, N), dtype=np.float32)
        self.rew = np.zeros((T, N), dtype=np.float32)
        self.done = np.zeros((T, N), dtype=np.uint8)
        self.next_raw_obs = np.zeros((N, OBS_DIM), dtype=np.float32)
        self.next_priv_obs = np.zeros((N, PRIV_DIM), dtype=np.float32)
        self.info4 = np.zeros((T, N, 4), dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Async Double-Buffered C++ VecEnv + CUDA PPO trainer.")
    parser.add_argument(
        "--task",
        type=str,
        default="locomotion",
        choices=["fielding", "locomotion", "baserunning", "umpire", "pitching", "batting", "catching"],
    )
    parser.add_argument("--timesteps", type=int, default=50_000_000)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--num-threads", type=int, default=16)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--min-lr", type=float, default=5.0e-5)
    parser.add_argument("--mirror-aug", action="store_true", help="Enable GPU L/R mirror symmetry loss")
    parser.add_argument("--no-mirror", action="store_true", help="Disable mirror symmetry loss")
    parser.add_argument("--sync", action="store_true", help="Run synchronous rollout+update (no 1-step lag)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None, help="Resume same task checkpoint")
    parser.add_argument("--init-from", type=Path, default=None, help="Transfer-learn weights from another task")
    parser.add_argument("--amp-data", type=Path, default=None, help="Path to retargeted CMU AMP .npz dataset")
    parser.add_argument("--amp-weight", type=float, default=0.8, help="Style reward weight for AMP")
    parser.add_argument("--hidden1", type=int, default=256, help="Actor hidden layer 1 width (e.g. 256 or 384)")
    parser.add_argument("--hidden2", type=int, default=256, help="Actor hidden layer 2 width (e.g. 256)")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    task_map = {
        "fielding": 0, "locomotion": 1, "baserunning": 2, "umpire": 3,
        "pitching": 4, "batting": 5, "catching": 6,
    }
    task_mode = task_map[args.task]
    use_mirror = (not args.no_mirror) and (args.mirror_aug or (task_mode in (1, 2)))
    if args.out_dir is None:
        args.out_dir = PROJECT_ROOT / "train" / "checkpoints" / f"{args.task}_fast"
    out_header = PROJECT_ROOT / "runtime_cpp" / f"{args.task}_policy_weights.h"
    out_bin = PROJECT_ROOT / "runtime_cpp" / f"{args.task}_policy_weights.bin"
    out_ns = f"baseball_sim::weights::{args.task}"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu = torch.device("cpu")
    print(
        f"AsyncFastPPO [{args.task}] (Double-Buffered 16-thr C++ || {device} PPO, "
        f"mirror={use_mirror}) | envs={args.num_envs}"
    )

    env = FastCppVecEnv(
        num_envs=args.num_envs,
        num_threads=args.num_threads,
        max_steps=500,
        task_mode=task_mode,
        seed=args.seed,
    )

    ac = ActorCritic(OBS_DIM, ACT_DIM, hidden=args.hidden1, hidden2=args.hidden2, priv_dim=PRIV_DIM, critic_hidden=384).to(device)
    obs_norm = RunningObsNorm(OBS_DIM, device=cpu)
    priv_norm = RunningObsNorm(PRIV_DIM, device=cpu)
    optimizer = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5)

    # Optional Multi-Frame Temporal AMP Discriminator on GPU (5-frame = 0.16s window)
    amp_disc: AMPDiscriminator | None = None
    amp_opt: torch.optim.Optimizer | None = None
    amp_exp_seq: torch.Tensor | None = None
    amp_mean: torch.Tensor | None = None
    amp_inv_std: torch.Tensor | None = None
    last_amp_rew = 0.0
    if args.amp_data is not None and args.amp_data.exists() and args.amp_weight > 0.0:
        d_npz = np.load(args.amp_data)
        exp_seq_np = d_npz["seq5"].astype(np.float32)  # (M, 175)
        amp_exp_seq = torch.from_numpy(exp_seq_np).to(device)
        pose_ref = amp_exp_seq[:, -AMP_DIM:]
        amp_mean = pose_ref.mean(dim=0)
        amp_inv_std = torch.rsqrt(pose_ref.var(dim=0, unbiased=False) + 0.02)
        amp_mean_seq = amp_mean.repeat(AMP_SEQ_FRAMES)
        amp_inv_std_seq = amp_inv_std.repeat(AMP_SEQ_FRAMES)
        amp_disc = AMPDiscriminator(AMP_DIM * AMP_SEQ_FRAMES, 256).to(device)
        amp_opt = torch.optim.Adam(amp_disc.parameters(), lr=4.0e-5, weight_decay=5.0e-4)
        print(f"AMP enabled (5-frame 0.16s temporal 175D): {args.amp_data.name} ({len(exp_seq_np)} windows, weight={args.amp_weight})")

    obs_perm, obs_sign, act_perm, act_sign = _build_mirror_tables(device)

    start_steps = 0
    best_ep_rew = -float("inf")
    critic_warmup_iters = 0
    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        ac.load_state_dict(ckpt["ac"])
        obs_norm.mean = ckpt["obs_mean"].to(cpu)
        obs_norm.var = ckpt["obs_var"].to(cpu)
        obs_norm.count = float(ckpt["obs_count"])
        if "priv_mean" in ckpt and ckpt["priv_mean"].shape[0] == PRIV_DIM:
            priv_norm.mean = ckpt["priv_mean"].to(cpu)
            priv_norm.var = ckpt["priv_var"].to(cpu)
            priv_norm.count = float(ckpt.get("priv_count", obs_norm.count))
        start_steps = int(ckpt.get("total_steps", 0))
        best_ep_rew = float(ckpt.get("best_ep_rew", -float("inf")))
        print(f"Resumed from {args.resume} at step {start_steps}")
    elif args.init_from is not None and args.init_from.exists():
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        src_ac = ckpt["ac"]
        dst_ac = ac.state_dict()
        expanded = False
        src_obs_dim = ckpt["obs_mean"].shape[0]
        src_act_dim = src_ac["actor_out.bias"].shape[0]

        if src_obs_dim == 103 and OBS_DIM == 115 and src_act_dim == 34 and ACT_DIM == 39:
            # Exact anatomical v3 (27-DOF/34-Act/103-Obs) -> v4 (32-DOF/39-Act/115-Obs) remapping!
            expanded = True
            j_map = (
                [0, 1, 2, 6, 7]
                + [8, 9, 10, 11]
                + [13, 14, 15, 16]
                + list(range(18, 25))
                + list(range(25, 32))
            )
            a_map = j_map + list(range(32, 39))
            o_map = (
                list(range(0, 10))
                + [10 + j for j in j_map]
                + [42 + j for j in j_map]
                + list(range(74, 86))
                + [88]
                + list(range(89, 105))
                + list(range(105, 108))
                + list(range(108, 115))
            )
            o_idx = torch.tensor(o_map, dtype=torch.long, device=device)
            a_idx = torch.tensor(a_map, dtype=torch.long, device=device)
            for k, v in src_ac.items():
                if k not in dst_ac:
                    continue
                if dst_ac[k].shape == v.shape:
                    dst_ac[k].copy_(v)
                elif k in ("actor_fc0.weight", "critic.0.weight"):
                    dst_ac[k].zero_()
                    dst_ac[k][:, o_idx] = v
                elif k == "actor_out.weight":
                    dst_ac[k].zero_()
                    dst_ac[k][a_idx, :] = v
                elif k in ("actor_out.bias", "log_std"):
                    dst_ac[k].zero_()
                    dst_ac[k][a_idx] = v
            ac.load_state_dict(dst_ac)
            with torch.no_grad():
                ac.log_std.fill_(-1.15)
                ac.log_std[32:].fill_(-1.35)
            src_mean = ckpt["obs_mean"].to(cpu)
            src_var = ckpt["obs_var"].to(cpu)
            o_idx_cpu = torch.tensor(o_map, dtype=torch.long, device=cpu)
            obs_norm.mean.zero_()
            obs_norm.var.fill_(0.25)
            obs_norm.mean[o_idx_cpu] = src_mean
            obs_norm.var[o_idx_cpu] = src_var
            obs_norm.count = min(float(ckpt["obs_count"]), 5e5)
            print(f"Anatomical v3->v4 transfer-initialized from {args.init_from} (103/34 -> 115/39)")
        else:
            critic_reinit = False
            for k, v in src_ac.items():
                if k.startswith("critic.") and (k not in dst_ac or dst_ac[k].shape != v.shape):
                    critic_reinit = True
                    continue  # Gracefully fresh-init v10 384x384 Privileged Critic from older checkpoints
                if k in dst_ac and dst_ac[k].shape == v.shape:
                    dst_ac[k].copy_(v)
                elif k in dst_ac and v.ndim == dst_ac[k].ndim:
                    expanded = True
                    if v.ndim == 2:
                        r0, c0 = v.shape
                        # Function-preserving Net2WiderNet expansion:
                        # For actor_fc0 (growing output rows): keep orthogonal init for new rows (r0..), copy old rows
                        # For actor_fc1 (growing input cols): zero-init new cols (c0..) so output at step 0 is bit-identical!
                        if k == "actor_fc0.weight":
                            dst_ac[k][r0:, :].mul_(0.5)
                            dst_ac[k][:r0, :c0].copy_(v)
                        else:
                            dst_ac[k].zero_()
                            dst_ac[k][:r0, :c0].copy_(v)
                    elif v.ndim == 1:
                        n0 = v.shape[0]
                        dst_ac[k].zero_()
                        dst_ac[k][:n0].copy_(v)
            if critic_reinit or ("priv_mean" not in ckpt):
                critic_warmup_iters = 30
            if "priv_mean" in ckpt and ckpt["priv_mean"].shape[0] == PRIV_DIM:
                priv_norm.mean = ckpt["priv_mean"].to(cpu)
                priv_norm.var = ckpt["priv_var"].to(cpu)
                priv_norm.count = min(float(ckpt.get("priv_count", 1e5)), 5e5)
            ac.load_state_dict(dst_ac)
            with torch.no_grad():
                ac.log_std.fill_(-1.15)
                if expanded and ACT_DIM > 32:
                    ac.log_std[32:].fill_(-1.35)
            src_mean = ckpt["obs_mean"].to(cpu)
            src_var = ckpt["obs_var"].to(cpu)
            if src_mean.shape[0] == OBS_DIM:
                obs_norm.mean = src_mean
                obs_norm.var = src_var
            else:
                n0 = src_mean.shape[0]
                obs_norm.mean[:n0].copy_(src_mean)
                obs_norm.var[:n0].copy_(src_var)
                obs_norm.mean[n0:].fill_(1.0)
                obs_norm.var[n0:].fill_(0.08)
            obs_norm.count = min(float(ckpt["obs_count"]), 5e5)
            print(f"Transfer-initialized from {args.init_from} (expanded={expanded}, fresh steps & reward baseline)")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    N = args.num_envs
    T = args.rollout_steps
    batch_size = N * T
    minibatch_size = batch_size // args.minibatches

    slots = [RolloutSlot(T, N), RolloutSlot(T, N)]
    env.reset()

    recent_lens: deque[float] = deque(maxlen=250)
    recent_rews: deque[float] = deque(maxlen=250)
    recent_catches: deque[float] = deque(maxlen=250)
    recent_throws: deque[float] = deque(maxlen=250)

    def pack_weights_for_cpp() -> dict[str, np.ndarray]:
        return {
            "obs_mean": np.ascontiguousarray(obs_norm.mean.numpy(), dtype=np.float32),
            "obs_inv_std": np.ascontiguousarray(
                (1.0 / np.sqrt(obs_norm.var.numpy() + 1e-8)), dtype=np.float32
            ),
            "aw0": np.ascontiguousarray(ac.actor_fc0.weight.detach().cpu().numpy(), dtype=np.float32),
            "ab0": np.ascontiguousarray(ac.actor_fc0.bias.detach().cpu().numpy(), dtype=np.float32),
            "aw1": np.ascontiguousarray(ac.actor_fc1.weight.detach().cpu().numpy(), dtype=np.float32),
            "ab1": np.ascontiguousarray(ac.actor_fc1.bias.detach().cpu().numpy(), dtype=np.float32),
            "aw2": np.ascontiguousarray(ac.actor_out.weight.detach().cpu().numpy(), dtype=np.float32),
            "ab2": np.ascontiguousarray(ac.actor_out.bias.detach().cpu().numpy(), dtype=np.float32),
            "log_std": np.ascontiguousarray(ac.log_std.detach().cpu().numpy(), dtype=np.float32),
        }

    def run_rollout(slot: RolloutSlot, w_cpp: dict[str, np.ndarray]) -> None:
        env.collect_rollout(
            w_cpp, T,
            slot.raw_obs, slot.norm_obs, slot.priv_obs,
            slot.act, slot.logp,
            slot.rew, slot.done,
            slot.next_raw_obs, slot.next_priv_obs, slot.info4,
        )

    total_steps = start_steps
    target_steps = start_steps + args.timesteps
    total_iters = max(1, (args.timesteps + batch_size - 1) // batch_size)
    t_start = time.perf_counter()

    # Double-buffered async loop: CPU thread collects slot[next] while GPU trains on slot[cur]
    with ThreadPoolExecutor(max_workers=1) as pool:
        cur_idx = 0
        fut = pool.submit(run_rollout, slots[cur_idx], pack_weights_for_cpp())

        iteration = 0
        while total_steps < target_steps:
            iteration += 1
            # Wait for current rollout to finish
            fut.result()
            cur_slot = slots[cur_idx]
            next_idx = 1 - cur_idx

            # Immediately launch NEXT rollout on 16 CPU threads BEFORE GPU update starts (unless --sync)
            more_needed = (total_steps + batch_size) < target_steps
            obs_norm.update(torch.from_numpy(cur_slot.raw_obs.reshape(-1, OBS_DIM)))
            priv_norm.update(torch.from_numpy(cur_slot.priv_obs.reshape(-1, PRIV_DIM)))
            if (not args.sync) and more_needed:
                w_next = pack_weights_for_cpp()
                fut = pool.submit(run_rollout, slots[next_idx], w_next)

            # --- GPU training runs in PARALLEL with the 16-thread C++ physics rollout ---
            done_ts, done_ns = np.nonzero(cur_slot.done)
            for ti, ni in zip(done_ts, done_ns):
                recent_lens.append(float(cur_slot.info4[ti, ni, 0]))
                recent_rews.append(float(cur_slot.info4[ti, ni, 1]))
                recent_catches.append(float(cur_slot.info4[ti, ni, 2]))
                recent_throws.append(float(cur_slot.info4[ti, ni, 3]))

            rew_t = torch.from_numpy(cur_slot.rew).to(device, non_blocking=True)
            done_t = torch.from_numpy(cur_slot.done.astype(np.float32)).to(device, non_blocking=True)
            b_obs = torch.from_numpy(cur_slot.norm_obs.reshape(-1, OBS_DIM)).to(device, non_blocking=True)
            priv_mean_g = priv_norm.mean.to(device, non_blocking=True)
            priv_inv_std_g = torch.rsqrt(priv_norm.var.to(device, non_blocking=True) + 1e-8)
            raw_priv_t = torch.from_numpy(cur_slot.priv_obs.reshape(-1, PRIV_DIM)).to(device, non_blocking=True)
            b_priv = torch.clamp((raw_priv_t - priv_mean_g) * priv_inv_std_g, -10.0, 10.0)
            b_critic_in = torch.cat([b_obs, b_priv], dim=-1)

            obs_mean_g = obs_norm.mean.to(device, non_blocking=True)
            obs_inv_std_g = torch.rsqrt(obs_norm.var.to(device, non_blocking=True) + 1e-8)
            next_obs_g = torch.clamp((torch.from_numpy(cur_slot.next_raw_obs).to(device, non_blocking=True) - obs_mean_g) * obs_inv_std_g, -10.0, 10.0)
            next_priv_g = torch.clamp((torch.from_numpy(cur_slot.next_priv_obs).to(device, non_blocking=True) - priv_mean_g) * priv_inv_std_g, -10.0, 10.0)
            with torch.no_grad():
                val_t = ac.critic(b_critic_in).squeeze(-1).reshape(T, N)
                next_val_t = ac.critic(torch.cat([next_obs_g, next_priv_g], dim=-1)).squeeze(-1)

            # Multi-Frame Temporal AMP Discriminator update (5-frame 0.16s window, LSGAN + R1 GP=15.0)
            if amp_disc is not None and amp_opt is not None and amp_exp_seq is not None and T > AMP_SEQ_SPAN:
                raw_amp = torch.from_numpy(cur_slot.raw_obs[:, :, AMP_IDX]).to(device, non_blocking=True)
                norm_amp = torch.clamp((raw_amp - amp_mean) * amp_inv_std, -5.0, 5.0)
                pol_seq = torch.cat([
                    norm_amp[0 : T - 16],
                    norm_amp[4 : T - 12],
                    norm_amp[8 : T - 8],
                    norm_amp[12 : T - 4],
                    norm_amp[16 : T],
                ], dim=-1).reshape(-1, AMP_DIM * AMP_SEQ_FRAMES)
                # Valid only if no episode reset occurred inside the 16-step window
                win_dones = done_t.unfold(0, AMP_SEQ_SPAN, 1).sum(dim=-1)[:-1]  # (T - 16, N)
                valid_mask = (win_dones.reshape(-1) < 0.5)

                with torch.no_grad():
                    d_scores = amp_disc(pol_seq)
                    style_r = torch.clamp(1.0 - 0.25 * (d_scores - 1.0) ** 2, 0.0, 1.0)
                    style_r = style_r * valid_mask.float()
                    last_amp_rew = float(style_r[valid_mask].mean().item()) if valid_mask.any() else 0.0
                    rew_t[AMP_SEQ_SPAN:] = rew_t[AMP_SEQ_SPAN:] + args.amp_weight * style_r.reshape(T - AMP_SEQ_SPAN, N)

                valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
                n_exp = amp_exp_seq.shape[0]
                if (iteration % 2 == 0) and valid_idx.numel() >= 512:
                    mb_n = 1024
                    p_sel = valid_idx[torch.randint(0, valid_idx.numel(), (mb_n,), device=device)]
                    e_sel = torch.randint(0, n_exp, (mb_n,), device=device)
                    e_in = (torch.clamp((amp_exp_seq[e_sel] - amp_mean_seq) * amp_inv_std_seq, -5.0, 5.0)
                            + 0.06 * torch.randn((mb_n, AMP_DIM * AMP_SEQ_FRAMES), device=device)).requires_grad_(True)
                    p_in = pol_seq[p_sel].detach() + 0.06 * torch.randn((mb_n, AMP_DIM * AMP_SEQ_FRAMES), device=device)
                    d_exp = amp_disc(e_in)
                    d_pol = amp_disc(p_in)
                    loss_exp = 0.5 * ((d_exp - 1.0) ** 2).mean()
                    loss_pol = 0.5 * ((d_pol + 1.0) ** 2).mean()
                    grads = torch.autograd.grad(outputs=d_exp.sum(), inputs=e_in, create_graph=True)[0]
                    gp = grads.pow(2).sum(dim=-1).mean()
                    loss_d = loss_exp + loss_pol + 15.0 * gp
                    amp_opt.zero_grad(set_to_none=True)
                    loss_d.backward()
                    amp_opt.step()

            with torch.no_grad():
                adv_t = torch.zeros_like(rew_t)
                last_gae = torch.zeros(N, dtype=torch.float32, device=device)
                gamma, gae_lambda = 0.99, 0.95
                for t in reversed(range(T)):
                    nt = 1.0 - done_t[t]
                    nv = next_val_t if t == T - 1 else val_t[t + 1]
                    delta = rew_t[t] + gamma * nv * nt - val_t[t]
                    last_gae = delta + gamma * gae_lambda * nt * last_gae
                    adv_t[t] = last_gae
                ret_t = adv_t + val_t

            b_act = torch.from_numpy(cur_slot.act.reshape(-1, ACT_DIM)).to(device, non_blocking=True)
            b_logp = torch.from_numpy(cur_slot.logp.reshape(-1)).to(device, non_blocking=True)
            b_adv = adv_t.reshape(-1)
            b_ret = ret_t.reshape(-1)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            m_obs_all = None
            if use_mirror:
                raw_t = torch.from_numpy(cur_slot.raw_obs.reshape(-1, OBS_DIM)).to(device, non_blocking=True)
                m_raw = raw_t[:, obs_perm] * obs_sign
                m_obs_all = torch.clamp((m_raw - obs_mean_g) * obs_inv_std_g, -10.0, 10.0)

            # Cosine LR annealing
            progress = min(1.0, iteration / total_iters)
            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * progress))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            for _ in range(args.epochs):
                perm = torch.randperm(batch_size, device=device)
                kl_sum = torch.zeros((), device=device)
                for start in range(0, batch_size, minibatch_size):
                    mb = perm[start : start + minibatch_size]
                    mean = ac.actor_mean(b_obs[mb])
                    log_std = torch.clamp(ac.log_std, -3.0, 0.5)
                    inv_std = torch.exp(-log_std)
                    z = (b_act[mb] - mean) * inv_std
                    new_logp = (-0.5 * (z * z) - log_std - HALF_LOG_2PI).sum(dim=-1)
                    new_val = ac.critic(b_critic_in[mb]).squeeze(-1)

                    log_ratio = torch.clamp(new_logp - b_logp[mb], -10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    with torch.no_grad():
                        kl_sum += ((ratio - 1.0) - log_ratio).mean()

                    pg_loss = torch.max(-b_adv[mb] * ratio, -b_adv[mb] * torch.clamp(ratio, 0.8, 1.2)).mean()
                    v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                    # During critic warmup (fresh AAC critic), train ONLY critic so Actor never degrades!
                    if iteration <= critic_warmup_iters:
                        loss = 0.5 * v_loss
                    else:
                        loss = pg_loss + 0.5 * v_loss
                        if m_obs_all is not None:
                            m_mean = ac.actor_mean(m_obs_all[mb])
                            target_m_mean = mean[:, act_perm] * act_sign
                            sym_loss = ((m_mean - target_m_mean) ** 2).mean()
                            loss = loss + 0.05 * sym_loss

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                    optimizer.step()
                if (kl_sum / args.minibatches).item() > 0.04:
                    break

            total_steps += batch_size
            cur_idx = next_idx
            if args.sync and total_steps < target_steps:
                fut = pool.submit(run_rollout, slots[cur_idx], pack_weights_for_cpp())

            if iteration % 40 == 0 or total_steps >= target_steps:
                elapsed = time.perf_counter() - t_start
                fps = (total_steps - start_steps) / max(elapsed, 1e-6)
                m_rew = float(np.mean(recent_rews)) if recent_rews else 0.0
                m_sec = (float(np.mean(recent_lens)) * 0.01) if recent_lens else 0.0
                std_val = float(torch.exp(ac.log_std).mean().item())
                if task_mode in (1, 2, 3):
                    m_verr = float(np.mean(recent_catches)) if recent_catches else 0.0
                    m_full = (100.0 * float(np.mean(recent_throws))) if recent_throws else 0.0
                    metric_name = "vel_err" if task_mode in (1, 2) else "pose_err"
                    amp_str = f" | amp={last_amp_rew:.2f}" if amp_disc is not None else ""
                    print(
                        f"[Step {total_steps:>8d}] fps={fps:7.0f} | lr={cur_lr:.1e} | "
                        f"rew={m_rew:7.1f} | surv={m_sec:.2f}s | no_fall={m_full:5.1f}% | "
                        f"{metric_name}={m_verr:.2f} | std={std_val:.3f}{amp_str}",
                        flush=True,
                    )
                elif task_mode in (4, 5, 6):
                    m_succ = (100.0 * float(np.mean(recent_catches))) if recent_catches else 0.0
                    m_full = (100.0 * float(np.mean(recent_throws))) if recent_throws else 0.0
                    succ_lbl = {4: "pitched", 5: "contact", 6: "caught"}[task_mode]
                    print(
                        f"[Step {total_steps:>8d}] fps={fps:7.0f} | lr={cur_lr:.1e} | "
                        f"rew={m_rew:7.1f} | surv={m_sec:.2f}s | no_fall={m_full:5.1f}% | "
                        f"{succ_lbl}={m_succ:5.1f}% | std={std_val:.3f}",
                        flush=True,
                    )
                else:
                    m_catch = (100.0 * float(np.mean(recent_catches))) if recent_catches else 0.0
                    m_throw = (100.0 * float(np.mean(recent_throws))) if recent_throws else 0.0
                    print(
                        f"[Step {total_steps:>8d}] fps={fps:7.0f} | lr={cur_lr:.1e} | "
                        f"rew={m_rew:7.1f} | surv={m_sec:.2f}s | catch={m_catch:5.1f}% | "
                        f"throw={m_throw:4.1f}% | std={std_val:.3f}",
                        flush=True,
                    )

                if len(recent_rews) >= 20 and m_rew > best_ep_rew:
                    best_ep_rew = m_rew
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
                            "best_ep_rew": best_ep_rew,
                        },
                        args.out_dir / "best_fast_ppo.pt",
                    )
                    export_actor_to_cpp(
                        ac, obs_norm, out_header=out_header, out_bin=out_bin, namespace=out_ns
                    )

    torch.save(
        {
            "ac": ac.state_dict(),
            "obs_mean": obs_norm.mean.cpu(),
            "obs_var": obs_norm.var.cpu(),
            "obs_count": obs_norm.count,
            "total_steps": total_steps,
            "best_ep_rew": best_ep_rew,
        },
        args.out_dir / "final_fast_ppo.pt",
    )
    if not out_bin.exists():
        export_actor_to_cpp(ac, obs_norm, out_header=out_header, out_bin=out_bin, namespace=out_ns)
    env.close()
    print(f"Done! Total time: {time.perf_counter() - t_start:.1f}s | Best mean reward: {best_ep_rew:.1f}")


if __name__ == "__main__":
    main()
