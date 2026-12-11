"""Headless deterministic benchmark for all 7 trained 27-DOF BPP1 .bin policy modules.

Loads each runtime_cpp/<module>_policy_weights.bin directly and evaluates it across
64 diverse synthetic players in FastCppVecEnv (deterministic actor mean, zero noise).
"""

from __future__ import annotations

import struct
from pathlib import Path
import numpy as np

from train.fast_vec_env_py import ACT_DIM, OBS_DIM, FastCppVecEnv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODULES = [
    ("locomotion",  1, 500, "vel_err", "no_fall"),
    ("baserunning", 2, 500, "vel_err", "no_fall"),
    ("fielding",    0, 500, "catch%",  "throw%"),
    ("pitching",    4, 240, "pitch%",  "no_fall"),
    ("batting",     5, 220, "hit%",    "no_fall"),
    ("catching",    6, 240, "catch%",  "no_fall"),
    ("umpire",      3, 500, "pose_err", "no_fall"),
]


def load_bpp1(path: Path) -> dict[str, np.ndarray]:
    data = path.read_bytes()
    assert data[:4] == b"BPP1", f"Invalid magic in {path}"
    obs_dim, h1, h2, act_dim = struct.unpack_from("<IIII", data, 4)
    assert obs_dim == OBS_DIM and act_dim == ACT_DIM, (
        f"Dimension mismatch in {path}: got ({obs_dim},{act_dim}), expected ({OBS_DIM},{ACT_DIM})"
    )
    arr = np.frombuffer(data, dtype="<f4", offset=20)
    idx = 0

    def take(n: int) -> np.ndarray:
        nonlocal idx
        out = arr[idx : idx + n].copy()
        idx += n
        return out

    obs_mean = take(obs_dim)
    obs_inv_std = take(obs_dim)
    w0 = take(h1 * obs_dim).reshape(h1, obs_dim)
    b0 = take(h1)
    w1 = take(h2 * h1).reshape(h2, h1)
    b1 = take(h2)
    w2 = take(act_dim * h2).reshape(act_dim, h2)
    b2 = take(act_dim)
    return dict(obs_mean=obs_mean, obs_inv_std=obs_inv_std, w0=w0, b0=b0, w1=w1, b1=b1, w2=w2, b2=b2)


def infer_batch(pol: dict[str, np.ndarray], obs: np.ndarray) -> np.ndarray:
    x = np.clip((obs - pol["obs_mean"]) * pol["obs_inv_std"], -10.0, 10.0)
    h1 = np.tanh(x @ pol["w0"].T + pol["b0"])
    h2 = np.tanh(h1 @ pol["w1"].T + pol["b1"])
    return (h2 @ pol["w2"].T + pol["b2"]).astype(np.float32)


def eval_module(name: str, task_mode: int, max_steps: int, m1_lbl: str, m2_lbl: str, num_envs: int = 64) -> None:
    bin_path = PROJECT_ROOT / "runtime_cpp" / f"{name}_policy_weights.bin"
    pol = load_bpp1(bin_path)
    size_kb = bin_path.stat().st_size / 1024.0
    env = FastCppVecEnv(num_envs=num_envs, num_threads=16, max_steps=max_steps, task_mode=task_mode, seed=777 + task_mode)
    obs = env.reset()

    ep_lens, ep_rews, ep_m1, ep_m2 = [], [], [], []
    # Run enough steps so every env finishes at least 2 full episodes
    total_steps = max_steps * 2 + 20
    for _ in range(total_steps):
        act = infer_batch(pol, obs)
        obs, _, done, info4 = env.step(act)
        if np.any(done):
            idxs = np.nonzero(done)[0]
            for i in idxs:
                ep_lens.append(float(info4[i, 0]) * 0.01)
                ep_rews.append(float(info4[i, 1]))
                ep_m1.append(float(info4[i, 2]))
                ep_m2.append(float(info4[i, 3]))
    env.close()

    m_len = float(np.mean(ep_lens))
    m_rew = float(np.mean(ep_rews))
    v1 = float(np.mean(ep_m1))
    v2 = float(np.mean(ep_m2))
    m1_str = f"{v1 * 100.0:5.1f}%" if m1_lbl.endswith("%") else f"{v1:5.2f}"
    m2_str = f"{v2 * 100.0:5.1f}%"
    print(
        f"  {name:<12s} | {size_kb:6.1f} KB | eps={len(ep_lens):3d} | "
        f"surv={m_len:4.2f}s/{max_steps * 0.01:4.2f}s | rew={m_rew:7.1f} | "
        f"{m1_lbl}={m1_str} | {m2_lbl}={m2_str}"
    )


def main() -> None:
    print(f"=== v9 Full-Play AMP+APA+Biarticular ({OBS_DIM}-Obs / {ACT_DIM}-Act) Deterministic Benchmark (64 diverse players per module, zero noise) ===")
    total_bytes = 0
    for name, mode, max_s, l1, l2 in MODULES:
        bin_path = PROJECT_ROOT / "runtime_cpp" / f"{name}_policy_weights.bin"
        total_bytes += bin_path.stat().st_size
        eval_module(name, mode, max_s, l1, l2, num_envs=64)
    print(f"Total 7-module BPP1 size: {total_bytes / (1024.0 * 1024.0):.3f} MB ({total_bytes / 1024.0:.1f} KB)")


if __name__ == "__main__":
    main()
