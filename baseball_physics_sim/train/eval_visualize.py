"""Evaluate a trained PPO fielding policy quantitatively or replay it in MuJoCo 3D viewer.

Examples:
  # Headless quantitative evaluation (20 episodes, fresh vs fatigued)
  python train/eval_visualize.py --model train/checkpoints/fielding/ppo_fielding_final.zip

  # Interactive 3D visualization in MuJoCo viewer
  python train/eval_visualize.py --model train/checkpoints/fielding/ppo_fielding_final.zip --viewer
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle
import struct
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

from train.env_fielding_transition import CONTROL_DT, FieldingTransitionEnv


class BinPolicyRunner:
    """Pure NumPy runner for BPP1 .bin policy files (identical to runtime_cpp/policy_inference.h)."""

    def __init__(self, bin_path: Path) -> None:
        raw = bin_path.read_bytes()
        assert raw[:4] == b"BPP1", f"Invalid BPP1 magic in {bin_path}"
        obs_dim, h1, h2, act_dim = struct.unpack("<IIII", raw[4:20])
        floats = np.frombuffer(raw[20:], dtype="<f4")
        p = 0
        self.obs_mean = floats[p : p + obs_dim]; p += obs_dim
        self.obs_inv_std = floats[p : p + obs_dim]; p += obs_dim
        self.w0 = floats[p : p + h1 * obs_dim].reshape(h1, obs_dim); p += h1 * obs_dim
        self.b0 = floats[p : p + h1]; p += h1
        self.w1 = floats[p : p + h2 * h1].reshape(h2, h1); p += h2 * h1
        self.b1 = floats[p : p + h2]; p += h2
        self.w2 = floats[p : p + act_dim * h2].reshape(act_dim, h2); p += act_dim * h2
        self.b2 = floats[p : p + act_dim]

    def predict(self, obs: np.ndarray, deterministic: bool = True):
        x = np.clip((obs.astype(np.float32) - self.obs_mean) * self.obs_inv_std, -10.0, 10.0)
        x = np.tanh(self.w0 @ x + self.b0)
        x = np.tanh(self.w1 @ x + self.b1)
        return np.clip(self.w2 @ x + self.b2, -1.0, 1.0), None


class ObsNormalizer:
    def __init__(self, vecnorm_pkl: Path | None) -> None:
        self.mean = None
        self.inv_std = None
        self.clip = 10.0
        if vecnorm_pkl is not None and vecnorm_pkl.exists():
            with vecnorm_pkl.open("rb") as f:
                vn = pickle.load(f)
            self.mean = np.asarray(vn.obs_rms.mean, dtype=np.float32)
            var = np.asarray(vn.obs_rms.var, dtype=np.float32)
            eps = float(getattr(vn, "epsilon", 1e-8))
            self.inv_std = (1.0 / np.sqrt(var + eps)).astype(np.float32)

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        if self.mean is None:
            return obs
        return np.clip((obs - self.mean) * self.inv_std, -self.clip, self.clip).astype(np.float32)


def run_eval(
    env: FieldingTransitionEnv,
    model: PPO | None,
    normalizer: ObsNormalizer,
    episodes: int,
    fatigue_override: float | None = None,
    viewer_mode: bool = False,
    slowmo: float = 1.0,
    loop_forever: bool = False,
) -> dict[str, float]:
    rewards = []
    lengths = []
    catches = 0
    throws = 0

    if viewer_mode:
        # Keep a single viewer window open across episodes (using pool_index=0)
        init_opts = {"pool_index": 0}
        if fatigue_override is not None:
            init_opts["fatigue"] = fatigue_override
        obs, info = env.reset(options=init_opts)

        with mujoco.viewer.launch_passive(env.model, env.data) as v:
            v.cam.azimuth = 135.0
            v.cam.elevation = -18.0
            v.cam.distance = 4.5
            v.cam.lookat[:] = [1.0, 0.0, 0.9]

            ep = 0
            while v.is_running() and (loop_forever or ep < episodes):
                if ep > 0:
                    obs, info = env.reset(options=init_opts)
                ep_label = f"{ep + 1}" if loop_forever else f"{ep + 1}/{episodes}"
                print(
                    f"[Episode {ep_label}] player_id={info['player_id']} "
                    f"init_fatigue={info['fatigue']:.2f}"
                )
                ep_reward = 0.0
                ep_len = 0
                caught = False
                thrown = False
                step_dt = CONTROL_DT / max(slowmo, 0.1)

                while v.is_running():
                    t0 = time.perf_counter()
                    if model is None:
                        action = env.action_space.sample()
                    else:
                        action, _ = model.predict(normalizer.normalize(obs), deterministic=True)
                    obs, r, term, trunc, info = env.step(action)
                    ep_reward += r
                    ep_len += 1
                    caught = caught or bool(info["has_ball"])
                    thrown = thrown or bool(info["ball_thrown"])
                    v.sync()
                    if term or trunc:
                        print(
                            f"  -> survived={ep_len * CONTROL_DT:.2f}s | reward={ep_reward:.1f} | "
                            f"caught={caught} | thrown={thrown}"
                        )
                        pause_end = time.perf_counter() + 0.6
                        while v.is_running() and time.perf_counter() < pause_end:
                            v.sync()
                            time.sleep(0.02)
                        break
                    dt = time.perf_counter() - t0
                    if dt < step_dt:
                        time.sleep(step_dt - dt)

                rewards.append(ep_reward)
                lengths.append(ep_len)
                catches += int(caught)
                throws += int(thrown)
                ep += 1
    else:
        for ep in range(episodes):
            opts = {"pool_index": ep}
            if fatigue_override is not None:
                opts["fatigue"] = fatigue_override
            obs, info = env.reset(options=opts)

            ep_reward = 0.0
            ep_len = 0
            caught = False
            thrown = False

            while True:
                if model is None:
                    action = env.action_space.sample()
                else:
                    action, _ = model.predict(normalizer.normalize(obs), deterministic=True)
                obs, r, term, trunc, info = env.step(action)
                ep_reward += r
                ep_len += 1
                caught = caught or bool(info["has_ball"])
                thrown = thrown or bool(info["ball_thrown"])
                if term or trunc:
                    break

            rewards.append(ep_reward)
            lengths.append(ep_len)
            catches += int(caught)
            throws += int(thrown)

    return {
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "mean_steps": float(np.mean(lengths)) if lengths else 0.0,
        "mean_seconds": float(np.mean(lengths) * CONTROL_DT) if lengths else 0.0,
        "catch_rate": catches / max(len(rewards), 1),
        "throw_rate": throws / max(len(rewards), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate or visualize fielding policy.")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--vecnorm", type=Path, default=None)
    parser.add_argument("--bin", type=Path, default=None, help="Load BPP1 .bin weights directly")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--pool-size", type=int, default=16)
    parser.add_argument("--fatigue", type=float, default=None, help="Fix initial fatigue [0..1]")
    parser.add_argument("--random", action="store_true", help="Evaluate random baseline")
    parser.add_argument("--viewer", action="store_true", help="Launch interactive MuJoCo 3D viewer")
    parser.add_argument("--loop", action="store_true", help="Loop episodes until viewer window is closed")
    parser.add_argument("--slowmo", type=float, default=1.0, help="Playback speed (e.g. 0.5 = half speed)")
    args = parser.parse_args()

    model = None
    vecnorm_path = args.vecnorm
    if args.bin is None and args.model is None and not args.random:
        default_bin = PROJECT_ROOT / "runtime_cpp" / "fielding_policy_weights.bin"
        if default_bin.exists():
            args.bin = default_bin
    if args.bin is not None:
        model = BinPolicyRunner(args.bin)
        vecnorm_path = None  # normalization is already embedded in BPP1
    elif not args.random:
        if args.model is None:
            args.model = PROJECT_ROOT / "train" / "checkpoints" / "fielding" / "ppo_fielding_final.zip"
        if vecnorm_path is None:
            vecnorm_path = args.model.parent / "vecnormalize.pkl"
        model = PPO.load(args.model, device="cpu")

    normalizer = ObsNormalizer(vecnorm_path)
    env = FieldingTransitionEnv(pool_size=args.pool_size, seed=123)

    if args.viewer:
        stats = run_eval(
            env,
            model,
            normalizer,
            args.episodes,
            args.fatigue,
            viewer_mode=True,
            slowmo=args.slowmo,
            loop_forever=args.loop,
        )
        print(f"Viewer summary: {stats}")
        return

    if args.fatigue is not None:
        stats = run_eval(env, model, normalizer, args.episodes, args.fatigue, viewer_mode=False)
        print(f"Eval (fatigue={args.fatigue:.2f}): {stats}")
    else:
        fresh = run_eval(env, model, normalizer, args.episodes, fatigue_override=0.0)
        tired = run_eval(env, model, normalizer, args.episodes, fatigue_override=0.8)
        label = "RANDOM" if args.random else (str(args.bin.name) if args.bin else str(args.model.name))
        print(f"=== Evaluation [{label}] ({args.episodes} episodes each) ===")
        print(
            f"  Fresh   (fatigue=0.0): reward={fresh['mean_reward']:7.2f} | "
            f"survival={fresh['mean_seconds']:.2f}s ({fresh['mean_steps']:.1f} steps) | "
            f"catch={fresh['catch_rate']*100:.1f}% | throw={fresh['throw_rate']*100:.1f}%"
        )
        print(
            f"  Fatigued(fatigue=0.8): reward={tired['mean_reward']:7.2f} | "
            f"survival={tired['mean_seconds']:.2f}s ({tired['mean_steps']:.1f} steps) | "
            f"catch={tired['catch_rate']*100:.1f}% | throw={tired['throw_rate']*100:.1f}%"
        )


if __name__ == "__main__":
    main()
