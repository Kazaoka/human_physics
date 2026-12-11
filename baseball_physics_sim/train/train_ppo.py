"""PPO training script for the Contextual RL baseball fielding module.

Features:
  - Multi-core CPU parallel environments (SubprocVecEnv)
  - Periodic deterministic evaluation logging (survival seconds, reward, catch/throw rate)
  - Automatic best-model & VecNormalize saving (+ optional live C++ weight export)
  - --resume support for multi-hour / overnight training sessions
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from train.env_fielding_transition import CONTROL_DT, FieldingTransitionEnv
from train.export_weights import export_ppo_to_cpp


def make_env(rank: int, seed: int, pool_size: int):
    def _init():
        return FieldingTransitionEnv(pool_size=pool_size, seed=seed + rank)
    return _init


class FieldingEvalCallback(BaseCallback):
    """Periodically evaluates the policy on a held-out env pool and saves the best model."""

    def __init__(
        self,
        eval_freq_steps: int,
        n_eval_episodes: int,
        out_dir: Path,
        export_cpp: bool,
        seed: int = 999,
    ) -> None:
        super().__init__(verbose=1)
        self.eval_freq_steps = eval_freq_steps
        self.n_eval_episodes = n_eval_episodes
        self.out_dir = out_dir
        self.export_cpp = export_cpp
        self.eval_env = FieldingTransitionEnv(pool_size=min(16, n_eval_episodes), seed=seed)
        self.best_mean_reward = -float("inf")
        self._next_eval_step = eval_freq_steps

    def _on_step(self) -> bool:
        if self.num_timesteps < self._next_eval_step:
            return True
        self._next_eval_step += self.eval_freq_steps

        vec_env = self.model.get_vec_normalize_env()
        obs_mean = np.asarray(vec_env.obs_rms.mean, dtype=np.float32) if vec_env else None
        obs_inv_std = (
            (1.0 / np.sqrt(np.asarray(vec_env.obs_rms.var, dtype=np.float32) + vec_env.epsilon)).astype(np.float32)
            if vec_env
            else None
        )

        rewards = []
        steps_list = []
        catches = 0
        throws = 0
        for ep in range(self.n_eval_episodes):
            obs, _ = self.eval_env.reset(options={"pool_index": ep, "fatigue": 0.15})
            ep_r = 0.0
            ep_steps = 0
            caught = False
            thrown = False
            while True:
                if obs_mean is not None:
                    norm_obs = np.clip((obs - obs_mean) * obs_inv_std, -10.0, 10.0)
                else:
                    norm_obs = obs
                act, _ = self.model.predict(norm_obs, deterministic=True)
                obs, r, term, trunc, info = self.eval_env.step(act)
                ep_r += r
                ep_steps += 1
                caught = caught or bool(info["has_ball"])
                thrown = thrown or bool(info["ball_thrown"])
                if term or trunc:
                    break
            rewards.append(ep_r)
            steps_list.append(ep_steps)
            catches += int(caught)
            throws += int(thrown)

        mean_r = float(np.mean(rewards))
        mean_s = float(np.mean(steps_list) * CONTROL_DT)
        catch_pct = 100.0 * catches / max(self.n_eval_episodes, 1)
        throw_pct = 100.0 * throws / max(self.n_eval_episodes, 1)
        print(
            f"[EVAL @ {self.num_timesteps:>8d} steps] "
            f"reward={mean_r:7.2f} | survival={mean_s:.2f}s | "
            f"catch={catch_pct:5.1f}% | throw={throw_pct:5.1f}%",
            flush=True,
        )

        if mean_r > self.best_mean_reward:
            self.best_mean_reward = mean_r
            best_model = self.out_dir / "best_model.zip"
            best_vn = self.out_dir / "best_vecnormalize.pkl"
            self.model.save(best_model)
            if vec_env is not None:
                vec_env.save(str(best_vn))
            print(f"  -> New BEST model saved ({mean_r:.2f})!", flush=True)
            if self.export_cpp:
                export_ppo_to_cpp(
                    model_zip=best_model,
                    vecnorm_pkl=best_vn if best_vn.exists() else None,
                    out_header=PROJECT_ROOT / "runtime_cpp" / "fielding_policy_weights.h",
                    out_bin=PROJECT_ROOT / "runtime_cpp" / "fielding_policy_weights.bin",
                    namespace="baseball_sim::weights::fielding",
                )
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO fielding transition policy.")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--pool-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--use-dummy-vec", action="store_true", help="Use single-process DummyVecEnv")
    parser.add_argument("--eval-freq", type=int, default=250_000)
    parser.add_argument("--eval-episodes", type=int, default=16)
    parser.add_argument("--resume", action="store_true", help="Resume from existing final/best checkpoint")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "train" / "checkpoints" / "fielding",
    )
    parser.add_argument("--export-cpp", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    env_fns = [make_env(i, args.seed, args.pool_size) for i in range(args.n_envs)]
    vec_cls = DummyVecEnv if (args.use_dummy_vec or args.n_envs == 1) else SubprocVecEnv
    base_vec_env = vec_cls(env_fns)

    model_path = args.out_dir / "ppo_fielding_final.zip"
    vecnorm_path = args.out_dir / "vecnormalize.pkl"

    if args.resume and model_path.exists() and vecnorm_path.exists():
        print(f"Resuming training from {model_path} ...")
        vec_env = VecNormalize.load(str(vecnorm_path), base_vec_env)
        vec_env.training = True
        vec_env.norm_reward = True
        model = PPO.load(model_path, env=vec_env, device=args.device)
        reset_num_timesteps = False
    else:
        vec_env = VecNormalize(base_vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
        # 88 -> 256 -> 256 -> 23 with Tanh activation (~95k actor params, ~372 KB FP32)
        policy_kwargs = dict(
            activation_fn=torch.nn.Tanh,
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
            log_std_init=-1.2,
        )
        n_steps = max(256, 4096 // args.n_envs)
        batch_size = min(512, n_steps * args.n_envs)
        model = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=1.5e-4,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.0,
            target_kl=0.03,
            policy_kwargs=policy_kwargs,
            device=args.device,
            verbose=1,
            seed=args.seed,
        )
        reset_num_timesteps = True

    ckpt_cb = CheckpointCallback(
        save_freq=max(500_000 // args.n_envs, 1),
        save_path=str(args.out_dir),
        name_prefix="ppo_fielding",
    )
    eval_cb = FieldingEvalCallback(
        eval_freq_steps=args.eval_freq,
        n_eval_episodes=args.eval_episodes,
        out_dir=args.out_dir,
        export_cpp=args.export_cpp,
    )

    model.learn(
        total_timesteps=args.timesteps,
        callback=CallbackList([ckpt_cb, eval_cb]),
        reset_num_timesteps=reset_num_timesteps,
        progress_bar=False,
    )

    model.save(model_path)
    vec_env.save(str(vecnorm_path))
    print(f"Saved final model -> {model_path}")
    print(f"Saved final VecNormalize -> {vecnorm_path}")

    if args.export_cpp:
        best_model = args.out_dir / "best_model.zip"
        best_vn = args.out_dir / "best_vecnormalize.pkl"
        src_model = best_model if best_model.exists() else model_path
        src_vn = best_vn if best_vn.exists() else vecnorm_path
        export_ppo_to_cpp(
            model_zip=src_model,
            vecnorm_pkl=src_vn,
            out_header=PROJECT_ROOT / "runtime_cpp" / "fielding_policy_weights.h",
            out_bin=PROJECT_ROOT / "runtime_cpp" / "fielding_policy_weights.bin",
            namespace="baseball_sim::weights::fielding",
        )

    vec_env.close()


if __name__ == "__main__":
    main()
