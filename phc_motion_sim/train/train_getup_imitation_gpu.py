"""Stage 2A: Real-Human CMU Get-Up Imitation Pre-Training (DeepMimic/PHC RSI -> Pure Markovian 160D GETW).

Trains a 100% pure-physics (0.0N external force!), purely Markovian 160D GoalGetUpActorCritic policy
(NO phase/clock input in obs!) to track all 9 real human CMU get-up clips (+ L/R mirrored = 18 clips)
from getup_clips.bin (real human qacc=21.7, p95v=2.15 rad/s, HF=17.8%, calm 2.5-3.5s human tempo).

After 60M-step imitation pre-training (~14 min at 75k FPS), Stage 2B resumes train_getup_human_gpu.py
from best_mimic.pt with 6-pose DR + live CPU MuJoCo 4.1.0 gate to generalize to 6/6 & 30/30 while
preserving the calm real-human motor basin!
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import warp as wp

from train_getup import RunningNorm
from train_getup_amp_gpu import build_getup_mirror_tables
from train_getup_goal_gpu import GoalGetUpActorCritic, OBS_DIM_GOAL, export_goal_getw
from train_getup_gpu import (
    ACT_DIM,
    ACT_SCALE_NP,
    KEYPOINT_SITES,
    MUSCLE_ALPHA,
    PHYSICS_SUBSTEPS,
    quat_to_mat_batch,
)


def _quat_mul_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1)


def _mirror_clip(qp: np.ndarray, qv: np.ndarray, act_p: np.ndarray, act_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Y-plane mirror of a (T, 40) qpos and (T, 39) qvel trajectory."""
    mqp = qp.copy()
    mqv = qv.copy()
    mqp[:, 1] = -mqp[:, 1]
    mqp[:, 4] = -mqp[:, 4]
    mqp[:, 6] = -mqp[:, 6]
    mqv[:, 1] = -mqv[:, 1]
    mqv[:, 3] = -mqv[:, 3]
    mqv[:, 5] = -mqv[:, 5]
    mqp[:, 7:40] = qp[:, 7:40][:, act_p] * act_s
    mqv[:, 6:39] = qv[:, 6:39][:, act_p] * act_s
    return mqp, mqv


def load_getup_ref_bank(clips_bin: Path, xml_path: Path, device: torch.device) -> dict:
    """Load all 9 CMU get-up clips + L/R mirrors (= 18 clips) and precompute pelvis-local keypoints & local_up."""
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    _, _, ap_t, as_t, _, _ = build_getup_mirror_tables(torch.device("cpu"))
    act_p, act_s = ap_t.numpy(), as_t.numpy()

    buf = clips_bin.read_bytes()
    n_clips, nq, nv, kd = struct.unpack_from("<IIII", buf, 4)
    off = 20
    raw_clips = []
    for _ in range(n_clips):
        nf, dt = struct.unpack_from("<If", buf, off); off += 8
        qp = np.frombuffer(buf, "<f4", nf * nq, off).reshape(nf, nq).copy(); off += nf * nq * 4
        qv = np.frombuffer(buf, "<f4", nf * nv, off).reshape(nf, nv).copy(); off += nf * nv * 4
        off += nf * kd * 4
        raw_clips.append((qp, qv))
        raw_clips.append(_mirror_clip(qp, qv, act_p, act_s))

    max_len = max(c[0].shape[0] for c in raw_clips)
    nc = len(raw_clips)
    qpos_all = np.zeros((nc, max_len, 40), dtype=np.float32)
    qvel_all = np.zeros((nc, max_len, 39), dtype=np.float32)
    kpts_all = np.zeros((nc, max_len, 30), dtype=np.float32)
    up_all   = np.zeros((nc, max_len, 3), dtype=np.float32)
    goal_xy  = np.zeros((nc, 2), dtype=np.float32)
    lengths  = np.zeros(nc, dtype=np.int32)

    for ci, (qp, qv) in enumerate(raw_clips):
        nf = qp.shape[0]
        lengths[ci] = nf
        qpos_all[ci, :nf] = qp
        qvel_all[ci, :nf] = qv
        # Pad tail with final standing frame
        qpos_all[ci, nf:] = qp[-1]
        qvel_all[ci, nf:] = 0.0
        for t in range(nf):
            d.qpos[:] = qp[t]
            mujoco.mj_forward(m, d)
            R = d.xmat[1].reshape(3, 3)
            up_all[ci, t] = R[2, :]
            rel = d.site_xpos[sids] - d.qpos[0:3]
            kpts_all[ci, t] = (rel @ R).reshape(30)
        up_all[ci, nf:] = up_all[ci, nf - 1]
        kpts_all[ci, nf:] = kpts_all[ci, nf - 1]
        # Final standing facing direction
        d.qpos[:] = qp[-1]; mujoco.mj_forward(m, d)
        R_end = d.xmat[1].reshape(3, 3)
        fx, fy = float(R_end[0, 0]), float(R_end[1, 0])
        fn = max(np.hypot(fx, fy), 1e-5)
        goal_xy[ci] = [fx / fn, fy / fn]

    print(f"Loaded {nc} real human CMU get-up reference trajectories (9 orig + 9 mirrored, max_len={max_len})", flush=True)
    return {
        "nc": nc,
        "qpos": torch.from_numpy(qpos_all).to(device),
        "qvel": torch.from_numpy(qvel_all).to(device),
        "kpts": torch.from_numpy(kpts_all).to(device),
        "up": torch.from_numpy(up_all).to(device),
        "goal_xy": torch.from_numpy(goal_xy).to(device),
        "lengths": torch.from_numpy(lengths).to(device),
    }


class GpuGetUpImitationEnv:
    def __init__(self, xml_path: Path, clips_bin: Path, nworld: int, device: torch.device) -> None:
        self.N = int(nworld)
        self.device = device
        wp.init()
        self.mjm = mujoco.MjModel.from_xml_path(str(xml_path))
        self.mjd = mujoco.MjData(self.mjm)
        self.mjd.qpos[2] = 0.28
        mujoco.mj_forward(self.mjm, self.mjd)

        self.site_ids = torch.tensor(
            [mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES],
            dtype=torch.long, device=device,
        )
        self.max_force = torch.tensor(self.mjm.actuator_forcerange[:, 1], dtype=torch.float32, device=device).clamp(min=1.0)
        self.act_scale = torch.tensor(ACT_SCALE_NP, dtype=torch.float32, device=device)

        self.bank = load_getup_ref_bank(clips_bin, xml_path, device)
        self.m = mjw.put_model(self.mjm)
        self.m.opt.warn_overflow = 0
        self.d = mjw.put_data(self.mjm, self.mjd, nworld=self.N, nconmax=64, njmax=256)

        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.site_xpos = wp.to_torch(self.d.site_xpos)
        self.qacc = wp.to_torch(self.d.qacc)
        self.act_force = wp.to_torch(self.d.actuator_force)
        self.xfrc = wp.to_torch(self.d.xfrc_applied)

        mjw.forward(self.m, self.d)
        mjw.step(self.m, self.d)
        wp.synchronize()
        with wp.ScopedCapture() as cap_step:
            mjw.step(self.m, self.d)
        self.step_graph = cap_step.graph
        with wp.ScopedCapture() as cap_fwd:
            mjw.forward(self.m, self.d)
        self.fwd_graph = cap_fwd.graph
        wp.synchronize()

        self.clip_id = torch.zeros(self.N, dtype=torch.long, device=device)
        self.frame_id = torch.zeros(self.N, dtype=torch.long, device=device)
        self.ep_steps = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.ep_rew = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.ep_qacc_sum = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.goal_dir_w = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.prev_act = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.prev2_act = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.filt_act = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.str_scale = torch.ones((self.N, 1), dtype=torch.float32, device=device)
        self.zero_schema = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.zero_pad5 = torch.zeros((self.N, 5), dtype=torch.float32, device=device)
        self.use_dr = True

        self.reset_mask(torch.ones(self.N, dtype=torch.bool, device=device))

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return
        k = int(idx.numel())
        cid = torch.randint(0, self.bank["nc"], (k,), device=self.device)
        clen = self.bank["lengths"][cid]
        # 45% start near beginning (floor), 55% RSI mid-rise for instant credit assignment!
        from_start = torch.rand(k, device=self.device) < 0.45
        f_start = torch.randint(0, 25, (k,), device=self.device)
        f_rsi = (torch.rand(k, device=self.device) * (clen - 45).clamp(min=1).float()).long()
        fid = torch.where(from_start, f_start, f_rsi)

        self.clip_id[idx] = cid
        self.frame_id[idx] = fid
        qp = self.bank["qpos"][cid, fid].clone()
        qv = self.bank["qvel"][cid, fid].clone()
        # Small pose noise for robustness
        qp[:, 7:40] += (torch.rand((k, 33), device=self.device) * 2.0 - 1.0) * 0.04
        qp[:, 2] = torch.clamp(qp[:, 2] + 0.02, min=0.14)

        self.qpos[idx] = qp
        self.qvel[idx] = qv
        self.ctrl[idx] = qp[:, 7:40]
        self.xfrc[idx] = 0.0
        a0 = torch.clamp(qp[:, 7:40] / self.act_scale, -1.0, 1.0)
        self.prev_act[idx] = a0
        self.prev2_act[idx] = a0
        self.filt_act[idx] = a0
        self.ep_steps[idx] = 0
        self.ep_rew[idx] = 0.0
        self.ep_qacc_sum[idx] = 0.0
        self.goal_dir_w[idx, 0] = self.bank["goal_xy"][cid, 0]
        self.goal_dir_w[idx, 1] = self.bank["goal_xy"][cid, 1]
        self.goal_dir_w[idx, 2] = 0.0
        if self.use_dr:
            self.str_scale[idx, 0] = 0.80 + 0.35 * torch.rand(k, device=self.device)
        else:
            self.str_scale[idx, 0] = 1.0
        wp.capture_launch(self.fwd_graph)

    @torch.no_grad()
    def get_obs(self) -> torch.Tensor:
        ppos = self.qpos[:, 0:3]
        R = quat_to_mat_batch(self.qpos[:, 3:7])
        pz = torch.clamp(ppos[:, 2:3], 0.0, 2.0)
        local_up = R[:, 2, :]
        local_lv = torch.bmm(R.transpose(1, 2), self.qvel[:, 0:3].unsqueeze(-1)).squeeze(-1)
        local_av = self.qvel[:, 3:6]
        jq = self.qpos[:, 7:40]
        jdq = self.qvel[:, 6:39] * 0.1
        sp = self.site_xpos[:, self.site_ids, :]
        rel = sp - ppos.unsqueeze(1)
        kpts_loc = torch.bmm(rel, R).reshape(self.N, 30)
        kpts_z = torch.clamp(sp[:, :, 2], 0.0, 2.2)
        goal_loc = torch.bmm(R.transpose(1, 2), self.goal_dir_w.unsqueeze(-1)).squeeze(-1)
        return torch.cat([pz, local_up, local_lv, local_av, jq, jdq, kpts_loc, kpts_z, self.prev_act, self.zero_schema, goal_loc, self.zero_pad5], dim=-1)

    @torch.no_grad()
    def step(self, act_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        act = torch.clamp(act_in, -1.0, 1.0)
        rate_sq = ((act - self.prev_act) ** 2).mean(dim=-1)
        jerk_sq = ((act - 2.0 * self.prev_act + self.prev2_act) ** 2).mean(dim=-1)
        self.prev2_act.copy_(self.prev_act)
        self.prev_act.copy_(act)

        self.xfrc.zero_()
        effort_sq = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        qacc_sq = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        for _ in range(PHYSICS_SUBSTEPS):
            self.filt_act.lerp_(act, MUSCLE_ALPHA)
            self.ctrl.copy_(self.filt_act * self.act_scale * self.str_scale)
            wp.capture_launch(self.step_graph)
            effort_sq += ((self.act_force / self.max_force) ** 2).mean(dim=-1)
            qacc_sq += (self.qacc[:, 6:39] ** 2).mean(dim=-1)
        effort_sq *= (1.0 / PHYSICS_SUBSTEPS)
        qacc_sq *= (1.0 / PHYSICS_SUBSTEPS)
        qacc_rms = torch.sqrt(qacc_sq + 1e-8)
        self.ep_qacc_sum += qacc_rms
        self.ep_steps += 1

        max_f = self.bank["lengths"][self.clip_id] - 1
        self.frame_id = torch.minimum(self.frame_id + 1, max_f)

        ref_qp = self.bank["qpos"][self.clip_id, self.frame_id]
        ref_qv = self.bank["qvel"][self.clip_id, self.frame_id]
        ref_kp = self.bank["kpts"][self.clip_id, self.frame_id]
        ref_up = self.bank["up"][self.clip_id, self.frame_id]

        finite = torch.isfinite(self.qpos).all(dim=-1) & torch.isfinite(self.qvel).all(dim=-1)
        R = quat_to_mat_batch(self.qpos[:, 3:7])
        local_up = R[:, 2, :]
        sp = self.site_xpos[:, self.site_ids, :]
        kpts_loc = torch.bmm(sp - self.qpos[:, 0:3].unsqueeze(1), R).reshape(self.N, 30)

        jpos_err = ((self.qpos[:, 7:40] - ref_qp[:, 7:40]) ** 2).mean(dim=-1)
        jvel_err = ((self.qvel[:, 6:39] - ref_qv[:, 6:39]) ** 2).mean(dim=-1)
        pz_err   = (self.qpos[:, 2] - ref_qp[:, 2]) ** 2
        up_err   = ((local_up - ref_up) ** 2).sum(dim=-1)
        kp_err   = ((kpts_loc - ref_kp) ** 2).mean(dim=-1)

        r_jpos = torch.exp(-3.5 * jpos_err)
        r_jvel = torch.exp(-0.22 * jvel_err)
        r_root = torch.exp(-14.0 * pz_err) * torch.exp(-2.5 * up_err)
        r_kpts = torch.exp(-15.0 * kp_err)
        pen_sm = 0.10 * rate_sq + 0.22 * jerk_sq + 0.03 * effort_sq + 0.06 * torch.clamp((qacc_rms - 35.0) / 50.0, 0.0, 3.0)

        # Extra completion reward when tracking the upper rising / standing half of the human clip (ref_pz > 0.45m)!
        upper_mult = 1.0 + 1.2 * torch.clamp((ref_qp[:, 2] - 0.35) / 0.45, 0.0, 1.0)
        rew = torch.clamp(upper_mult * (0.32 * r_jpos + 0.14 * r_jvel + 0.30 * r_root + 0.24 * r_kpts) - pen_sm, min=0.0)
        rew = torch.where(finite, rew, torch.zeros_like(rew))
        self.ep_rew += rew

        far = (self.ep_steps > 20) & (torch.abs(self.qpos[:, 2] - ref_qp[:, 2]) > 0.45)
        timeout = (self.frame_id >= max_f) | (self.ep_steps >= 260)
        fail = (~finite) | far
        done_mask = fail | timeout
        done_code = torch.where(
            fail,
            torch.ones(self.N, dtype=torch.uint8, device=self.device),
            torch.where(timeout, torch.full((self.N,), 2, dtype=torch.uint8, device=self.device), torch.zeros(self.N, dtype=torch.uint8, device=self.device)),
        )

        info = {}
        if done_mask.any():
            info["rew"] = float(self.ep_rew[done_mask].mean().item())
            info["len"] = float(self.ep_steps[done_mask].float().mean().item())
            info["pz"] = float(self.qpos[done_mask, 2].mean().item())
            info["qacc"] = float((self.ep_qacc_sum[done_mask] / self.ep_steps[done_mask].clamp(min=1).float()).mean().item())
            self.reset_mask(done_mask)

        return self.get_obs(), rew, done_code, info


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 2A: Real-Human CMU Get-Up Imitation Pre-Training (160D Markovian GETW).")
    p.add_argument("--timesteps", type=int, default=60_000_000)
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--rollout-steps", type=int, default=16)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--min-lr", type=float, default=2.5e-5)
    p.add_argument("--std-start", type=float, default=0.22)
    p.add_argument("--std-end", type=float, default=0.055)
    p.add_argument("--l2c2-weight", type=float, default=0.25)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("train/checkpoints/getup_mimic_v9"))
    p.add_argument("--seed", type=int, default=301)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = GpuGetUpImitationEnv(root / "models" / "phc_humanoid.xml", root / "data" / "getup_clips.bin", args.num_envs, device)
    ac = GoalGetUpActorCritic(OBS_DIM_GOAL, 512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM_GOAL).to(device)
    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        ac.load_state_dict(ck["ac"])
        obs_norm.load_state_dict(ck["obs_norm"])
        print(f"Resumed CMU GetUp Imitation from {args.resume}", flush=True)
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)

    N, T = args.num_envs, args.rollout_steps
    batch_size = N * T
    n_iters = max(1, (args.timesteps + batch_size - 1) // batch_size)

    raw_obs_b  = torch.empty((T, N, OBS_DIM_GOAL), dtype=torch.float32, device=device)
    norm_obs_b = torch.empty((T, N, OBS_DIM_GOAL), dtype=torch.float32, device=device)
    act_b      = torch.empty((T, N, ACT_DIM), dtype=torch.float32, device=device)
    logp_b     = torch.empty((T, N), dtype=torch.float32, device=device)
    rew_b      = torch.empty((T, N), dtype=torch.float32, device=device)
    done_b     = torch.empty((T, N), dtype=torch.uint8, device=device)

    obs = env.get_obs()
    print(f"GPU-Warp Real-Human CMU GetUp Imitation (0.0N pure physics, 160D Markovian) | envs={N}, T={T}", flush=True)
    t_start = time.perf_counter()
    best_rew = -1e9
    rew_hist, len_hist, pz_hist, qa_hist = [], [], [], []
    steps_done = 0

    for it in range(1, n_iters + 1):
        frac = (it - 1) / max(n_iters - 1, 1)
        lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        std_now = args.std_end + 0.5 * (args.std_start - args.std_end) * (1.0 + np.cos(np.pi * frac))

        with torch.no_grad():
            ac.log_std.fill_(float(np.log(max(std_now, 0.045))))
            std_vec = torch.exp(torch.clamp(ac.log_std, -3.2, 0.3))
            logp_const = -ACT_DIM * 0.9189385332 - float(torch.clamp(ac.log_std, -3.2, 0.3).sum().item())
            for t in range(T):
                raw_obs_b[t].copy_(obs)
                nobs = obs_norm.normalize(obs)
                norm_obs_b[t].copy_(nobs)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    mu = ac.actor_mean(nobs).float()
                z = torch.randn_like(mu)
                act = mu + std_vec * z
                act_b[t].copy_(act)
                logp_b[t].copy_(logp_const - 0.5 * (z * z).sum(dim=-1))
                obs, rew, done_c, info = env.step(act)
                rew_b[t].copy_(rew)
                done_b[t].copy_(done_c)
                if info:
                    rew_hist.append(info["rew"]); len_hist.append(info["len"])
                    pz_hist.append(info["pz"]); qa_hist.append(info["qacc"])
                    rew_hist, len_hist, pz_hist, qa_hist = rew_hist[-100:], len_hist[-100:], pz_hist[-100:], qa_hist[-100:]
            steps_done += batch_size
            vals = ac.critic(norm_obs_b.reshape(-1, OBS_DIM_GOAL)).reshape(T, N)
            nxt_v = ac.critic(obs_norm.normalize(obs)).squeeze(-1)
            adv = torch.zeros_like(rew_b)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nv = nxt_v if t == T - 1 else vals[t + 1]
                not_fail = (done_b[t] != 1).float()
                not_done = (done_b[t] == 0).float()
                delta = rew_b[t] + 0.99 * nv * not_fail - vals[t]
                last_gae = delta + 0.99 * 0.95 * not_done * last_gae
                adv[t] = last_gae
            ret = adv + vals

        b_obs = norm_obs_b.reshape(batch_size, OBS_DIM_GOAL)
        b_act = act_b.reshape(batch_size, ACT_DIM)
        b_olp = logp_b.reshape(batch_size)
        b_adv = (adv.reshape(batch_size) - adv.mean()) / (adv.std() + 1e-8)
        b_ret = ret.reshape(batch_size)

        mb = 4096
        for _ in range(4):
            idx = torch.randperm(batch_size, device=device)
            for s0 in range(0, batch_size, mb):
                sl = idx[s0 : s0 + mb]
                ob_sl = b_obs[sl]
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    mu_bf = ac.actor_mean(ob_sl)
                    mu_pert_bf = ac.actor_mean(ob_sl + 0.03 * torch.randn_like(ob_sl)) if args.l2c2_weight > 0.0 else None
                    v_pred = ac.critic(ob_sl).squeeze(-1).float()
                mu = mu_bf.float()
                l2c2 = ((mu_pert_bf.float() - mu) ** 2).mean() if args.l2c2_weight > 0.0 else 0.0
                std = torch.exp(torch.clamp(ac.log_std, -3.2, 0.3))
                lp = -0.5 * (((b_act[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                ratio = torch.exp(torch.clamp(lp - b_olp[sl], -10.0, 10.0))
                p_loss = torch.max(-b_adv[sl] * ratio, -b_adv[sl] * torch.clamp(ratio, 0.8, 1.2)).mean()
                v_loss = 0.5 * ((v_pred - b_ret[sl]) ** 2).mean()
                loss = p_loss + 0.5 * v_loss + args.l2c2_weight * l2c2
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()

        obs_norm.update(raw_obs_b)

        if it % 50 == 0 or it == n_iters:
            fps = steps_done / max(time.perf_counter() - t_start, 1e-3)
            mr = float(np.mean(rew_hist)) if rew_hist else 0.0
            ml = float(np.mean(len_hist)) if len_hist else 0.0
            mpz = float(np.mean(pz_hist)) if pz_hist else 0.0
            mqa = float(np.mean(qa_hist)) if qa_hist else 0.0
            print(
                f"[Step {steps_done:9d}] GPU_FPS={fps:7,.0f} ({fps/50:5,.0f}xRT) | rew={mr:6.1f} | len={ml:5.1f} | end_pz={mpz:.2f}m | qacc={mqa:5.1f}",
                flush=True,
            )
            if mr > best_rew and rew_hist:
                best_rew = mr
                torch.save({"ac": ac.state_dict(), "obs_norm": obs_norm.state_dict(), "step": steps_done}, out_dir / "best_getup.pt")
                export_goal_getw(ac, obs_norm, out_dir / "getup_policy.bin")

    print(f"Done! Total time: {time.perf_counter() - t_start:.1f}s | Best rew: {best_rew:.1f} | Saved -> {out_dir / 'getup_policy.bin'}", flush=True)


if __name__ == "__main__":
    main()
