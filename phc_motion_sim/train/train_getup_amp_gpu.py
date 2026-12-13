"""AMP-HoST Goal-Directed Human Get-Up Trainer (MuJoCo Warp 4.1 + Real Human CMU #140/#77 Style Prior + L2C2).

Combines three scientifically proven foundations into ONE unified 100% pure-physics policy (160D -> 512 -> 512 -> 33D):
  1. Real Human Floor-to-Stand Style Prior (AMP LSGAN Discriminator):
     Trained on 9 real human CMU mocap get-up clips (Subject #140 Prone/Side/Supine + Subject #77 Careful Get-Up, 3,256 frames)
     using singularity-free 88D pelvis-local features (176D s_t -> s_{t+1} transitions, height-bucket balanced).
     Zero animation playback & zero reference tracing at eval — pure physics only!
  2. HoST (RSS 2025) Smoothness Regularization:
     Locally Lipschitz Continuous Constraint (L2C2) + grounded foot-slip suppression + natural knee-bend / weight-shift shaping.
  3. Goal-Direction Conditioning (160D GETW):
     Adapts strategy freely (VanSant's sit-up+squat, asymmetrical half-kneel, push-and-reach, roll-to-side) to face any goal_yaw.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import time

import numpy as np
import torch
import torch.nn as nn

from train_amp import AmpDiscriminator, RunningNorm as AmpRunningNorm
from train_amp_sym_gpu import build_act_mirror_maps
from train_getup import RunningNorm
from train_getup_goal_gpu import (
    ACT_DIM,
    OBS_DIM_GOAL,
    GoalGetUpActorCritic,
    GpuGoalGetUpEnv,
    export_goal_getw,
)
from train_getup_gpu import quat_to_mat_batch


GETUP_AMP_DIM = 88  # pz(1) + local_up(3) + local_lv(3) + local_av(3) + jq(33) + jdq*0.1(33) + 4 EEs pelvis-local(12)
EE_IDX = [3, 5, 7, 9]  # r_hand, l_hand, r_foot, l_foot


def _quat_to_mat_np(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    m = np.empty((len(q), 3, 3), dtype=np.float64)
    m[:, 0, 0] = 1 - 2 * (y * y + z * z); m[:, 0, 1] = 2 * (x * y - w * z);     m[:, 0, 2] = 2 * (x * z + w * y)
    m[:, 1, 0] = 2 * (x * y + w * z);     m[:, 1, 1] = 1 - 2 * (x * x + z * z); m[:, 1, 2] = 2 * (y * z - w * x)
    m[:, 2, 0] = 2 * (x * z - w * y);     m[:, 2, 1] = 2 * (y * z + w * x);     m[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def load_real_getup_amp_transitions(clips_bin: Path) -> np.ndarray:
    """Extract height-balanced 176D (s_t, s_{t+1}) singularity-free pelvis-local transitions from real human get-up mocap."""
    buf = clips_bin.read_bytes()
    assert buf[:4] == b"PHC1"
    n_clips, nq, nv, kd = struct.unpack_from("<IIII", buf, 4)
    off = 20
    all_pairs, all_pz = [], []
    for _ in range(n_clips):
        nf, _dt = struct.unpack_from("<If", buf, off)
        off += 8
        qpos = np.frombuffer(buf, dtype="<f4", count=nf * nq, offset=off).reshape(nf, nq).astype(np.float64)
        off += nf * nq * 4
        qvel = np.frombuffer(buf, dtype="<f4", count=nf * nv, offset=off).reshape(nf, nv).astype(np.float64)
        off += nf * nv * 4
        kpts = np.frombuffer(buf, dtype="<f4", count=nf * kd, offset=off).reshape(nf, 10, 3).astype(np.float64)
        off += nf * kd * 4
        if nf < 3:
            continue

        ppos = qpos[:, 0:3]
        R = _quat_to_mat_np(qpos[:, 3:7])  # (nf, 3, 3)
        pz = np.clip(ppos[:, 2:3], 0.0, 2.0)
        local_up = R[:, 2, :]  # (nf, 3)
        local_lv = np.einsum("nji,nj->ni", R, qvel[:, 0:3])
        local_av = qvel[:, 3:6]
        jq = qpos[:, 7:40]
        jdq = qvel[:, 6:39] * 0.1
        ee_rel = kpts[:, EE_IDX, :] - ppos[:, None, :]  # (nf, 4, 3)
        ee_loc = np.einsum("nki,nij->nkj", ee_rel, R).reshape(nf, 12)

        feat = np.concatenate([pz, local_up, local_lv, local_av, jq, jdq, ee_loc], axis=-1).astype(np.float32)
        assert feat.shape[1] == GETUP_AMP_DIM
        pairs = np.concatenate([feat[:-1], feat[1:]], axis=-1)
        all_pairs.append(pairs)
        all_pz.append(ppos[:-1, 2])

    P = np.concatenate(all_pairs, axis=0)
    Z = np.concatenate(all_pz, axis=0)
    # Balance across 3 biomechanical phases: Floor (<0.32m), Mid-Rise/Kneel/Squat (0.32..0.72m), Standing (>=0.72m)
    rng = np.random.default_rng(42)
    buckets = [P[Z < 0.32], P[(Z >= 0.32) & (Z < 0.72)], P[Z >= 0.72]]
    bal = []
    for bi, b in enumerate(buckets):
        print(f"  GetUp AMP phase bucket {bi}: {len(b)} raw -> 1000 balanced transitions", flush=True)
        idx = rng.choice(len(b), size=1000, replace=(len(b) < 1000))
        bal.append(b[idx])
    out = np.concatenate(bal, axis=0).astype(np.float32)
    print(f"Loaded {len(out)} real human get-up AMP transitions ({out.shape[1]}D) from {clips_bin.name}", flush=True)
    return out


@torch.no_grad()
def extract_gpu_amp_feat(env: GpuGoalGetUpEnv) -> torch.Tensor:
    """Compute exact 88D singularity-free pelvis-local AMP feature on GPU (zero-copy)."""
    ppos = env.qpos[:, 0:3]
    R = quat_to_mat_batch(env.qpos[:, 3:7])
    pz = torch.clamp(ppos[:, 2:3], 0.0, 2.0)
    local_up = R[:, 2, :]
    local_lv = torch.bmm(R.transpose(1, 2), env.qvel[:, 0:3].unsqueeze(-1)).squeeze(-1)
    local_av = env.qvel[:, 3:6]
    jq = env.qpos[:, 7:40]
    jdq = env.qvel[:, 6:39] * 0.1
    sp = env.site_xpos[:, env.site_ids, :]
    ee_rel = sp[:, EE_IDX, :] - ppos.unsqueeze(1)
    ee_loc = torch.bmm(ee_rel, R).reshape(env.N, 12)
    return torch.cat([pz, local_up, local_lv, local_av, jq, jdq, ee_loc], dim=-1)


def build_getup_mirror_tables(device: torch.device):
    """Exact L/R sagittal mirror tables for 160D GETW obs, 33D action, and 88D GetUp AMP feature."""
    act_p, act_s = build_act_mirror_maps(device)
    jp = act_p.cpu().tolist()
    js = act_s.cpu().tolist()

    op = list(range(OBS_DIM_GOAL))
    os_ = [1.0] * OBS_DIM_GOAL
    # [0] pz, [1:4] local_up (x,-y,z), [4:7] local_lv (x,-y,z), [7:10] local_av (-x,y,-z)
    os_[2] = -1.0; os_[5] = -1.0; os_[7] = -1.0; os_[9] = -1.0
    for i in range(33):
        op[10 + i] = 10 + jp[i]; os_[10 + i] = js[i]
        op[43 + i] = 43 + jp[i]; os_[43 + i] = js[i]
        op[116 + i] = 116 + jp[i]; os_[116 + i] = js[i]
    site_swap = [0, 1, 4, 5, 2, 3, 8, 9, 6, 7]
    for si in range(10):
        sj = site_swap[si]
        for k in range(3):
            op[76 + si * 3 + k] = 76 + sj * 3 + k
            os_[76 + si * 3 + k] = -1.0 if k == 1 else 1.0
        op[106 + si] = 106 + sj
    # [152:155] goal_loc (x, -y, z)
    os_[153] = -1.0

    # 88D GetUp AMP feature: [0] pz, [1:4] up, [4:7] lv, [7:10] av, [10:43] jq, [43:76] jdq, [76:88] 4 EE (rh,lh,rf,lf)
    ap = list(range(GETUP_AMP_DIM))
    as_ = [1.0] * GETUP_AMP_DIM
    as_[2] = -1.0; as_[5] = -1.0; as_[7] = -1.0; as_[9] = -1.0
    for i in range(33):
        ap[10 + i] = 10 + jp[i]; as_[10 + i] = js[i]
        ap[43 + i] = 43 + jp[i]; as_[43 + i] = js[i]
    ee_swap = [1, 0, 3, 2]
    for ei in range(4):
        ej = ee_swap[ei]
        for k in range(3):
            ap[76 + ei * 3 + k] = 76 + ej * 3 + k
            as_[76 + ei * 3 + k] = -1.0 if k == 1 else 1.0

    return (
        torch.tensor(op, dtype=torch.long, device=device),
        torch.tensor(os_, dtype=torch.float32, device=device),
        act_p, act_s,
        torch.tensor(ap, dtype=torch.long, device=device),
        torch.tensor(as_, dtype=torch.float32, device=device),
    )


def main() -> None:
    p = argparse.ArgumentParser(description="AMP-HoST Real-Human-Style Goal-Directed Get-Up Trainer (GPU).")
    p.add_argument("--timesteps", type=int, default=45_000_000)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--rollout-steps", type=int, default=16)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--min-lr", type=float, default=1.5e-5)
    p.add_argument("--disc-lr", type=float, default=2.5e-5)
    p.add_argument("--std-start", type=float, default=0.14)
    p.add_argument("--std-end", type=float, default=0.035)
    p.add_argument("--style-weight", type=float, default=0.42)
    p.add_argument("--l2c2-weight", type=float, default=0.08)
    p.add_argument("--sym-weight", type=float, default=0.0)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("train/checkpoints/getup_amp_v1"))
    p.add_argument("--seed", type=int, default=170)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    obs_p, obs_s, act_p, act_s, amp_p, amp_s_tbl = build_getup_mirror_tables(device)
    real_np = load_real_getup_amp_transitions(root / "data" / "getup_clips.bin")
    real_orig = torch.from_numpy(real_np).to(device)
    real_mirr = torch.cat([real_orig[:, :GETUP_AMP_DIM][:, amp_p] * amp_s_tbl, real_orig[:, GETUP_AMP_DIM:][:, amp_p] * amp_s_tbl], dim=-1)
    real_trans = torch.cat([real_orig, real_mirr], dim=0)
    amp_norm = AmpRunningNorm(GETUP_AMP_DIM * 2, device)
    amp_norm.update(real_trans)

    env = GpuGoalGetUpEnv(root / "models" / "phc_humanoid.xml", args.num_envs, device)
    env.assist_n = 0.0  # Strictly 0.0N pure physics!

    ac = GoalGetUpActorCritic(OBS_DIM_GOAL, 512, 512).to(device)
    disc = AmpDiscriminator(GETUP_AMP_DIM * 2).to(device)
    obs_norm = RunningNorm(OBS_DIM_GOAL).to(device)
    if args.resume is not None and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        ac.load_state_dict(ck["ac"])
        obs_norm.load_state_dict(ck["obs_norm"])
        if args.sym_weight > 0.0:
            obs_norm.mean.copy_(0.5 * (obs_norm.mean + obs_norm.mean[obs_p] * obs_s))
            obs_norm.var.copy_(0.5 * (obs_norm.var + obs_norm.var[obs_p]))
        if "disc" in ck:
            disc.load_state_dict(ck["disc"])
        print(f"Resumed AMP-HoST GetUp from {args.resume}", flush=True)

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)
    disc_opt = torch.optim.Adam(disc.parameters(), lr=args.disc_lr, eps=1e-5, fused=True)

    N, T = args.num_envs, args.rollout_steps
    batch_size = N * T
    n_iters = max(1, (args.timesteps + batch_size - 1) // batch_size)

    raw_obs_b  = torch.empty((T, N, OBS_DIM_GOAL), dtype=torch.float32, device=device)
    norm_obs_b = torch.empty((T, N, OBS_DIM_GOAL), dtype=torch.float32, device=device)
    amp_s_b    = torch.empty((T, N, GETUP_AMP_DIM), dtype=torch.float32, device=device)
    amp_sn_b   = torch.empty((T, N, GETUP_AMP_DIM), dtype=torch.float32, device=device)
    act_b      = torch.empty((T, N, ACT_DIM), dtype=torch.float32, device=device)
    logp_b     = torch.empty((T, N), dtype=torch.float32, device=device)
    trew_b     = torch.empty((T, N), dtype=torch.float32, device=device)
    done_b     = torch.empty((T, N), dtype=torch.uint8, device=device)

    obs = env.get_obs()
    amp_s = extract_gpu_amp_feat(env)
    print(f"AMP-HoST GPU GetUp-PPO (CMU #140/#77 Real Human Style + L2C2={args.l2c2_weight}) | envs={N}, T={T}", flush=True)
    t_start = time.perf_counter()
    best_score = -1e9
    rew_hist, pz_hist, ok_hist, yaw_hist, qa_hist = [], [], [], [], []
    steps_done = 0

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

            for t in range(T):
                raw_obs_b[t].copy_(obs)
                amp_s_b[t].copy_(amp_s)
                nobs = obs_norm.normalize(obs)
                norm_obs_b[t].copy_(nobs)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    mu = ac.actor_mean(nobs).float()
                z = torch.randn_like(mu)
                act = mu + std_vec * z
                act_b[t].copy_(act)
                logp_b[t].copy_(logp_const - 0.5 * (z * z).sum(dim=-1))
                obs, trew, done_c, info = env.step(act)
                amp_sn = extract_gpu_amp_feat(env)
                # For reset envs, use previous amp_s as amp_sn to avoid teleport spike
                reset_m = done_c != 0
                amp_sn_b[t].copy_(torch.where(reset_m.unsqueeze(-1), amp_s, amp_sn))
                amp_s = amp_sn
                trew_b[t].copy_(trew)
                done_b[t].copy_(done_c)
                if info:
                    rew_hist.append(info["rew"]); pz_hist.append(info["pz"])
                    ok_hist.append(info["ok"]); yaw_hist.append(info["yaw_cos"]); qa_hist.append(info["qacc"])
                    rew_hist, pz_hist, ok_hist, yaw_hist, qa_hist = rew_hist[-100:], pz_hist[-100:], ok_hist[-100:], yaw_hist[-100:], qa_hist[-100:]

            steps_done += batch_size
            fake_trans = torch.cat([amp_s_b.reshape(batch_size, GETUP_AMP_DIM), amp_sn_b.reshape(batch_size, GETUP_AMP_DIM)], dim=-1)
            fake_n = amp_norm.normalize(fake_trans)
            d_fake_eval = disc(fake_n)
            r_style = torch.clamp(1.0 - 0.25 * (d_fake_eval - 1.0) ** 2, 0.0, 1.0).reshape(T, N)
            # Blend task reward (scale ~0..5) with AMP human-style reward (scale 0..4.5) so real human style genuinely sculpts motion!
            rew_b = (1.0 - args.style_weight) * trew_b + args.style_weight * (4.2 * r_style)

            vals = ac.critic(norm_obs_b.reshape(-1, OBS_DIM_GOAL)).reshape(T, N)
            nxt_v = ac.critic(obs_norm.normalize(obs)).squeeze(-1)
            adv = torch.zeros_like(rew_b)
            last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nv = nxt_v if t == T - 1 else vals[t + 1]
                not_crash = (done_b[t] != 1).float()
                not_done = (done_b[t] == 0).float()
                delta = rew_b[t] + 0.99 * nv * not_crash - vals[t]
                last_gae = delta + 0.99 * 0.95 * not_done * last_gae
                adv[t] = last_gae
            ret = adv + vals

        # Non-saturating LSGAN Real-Human Get-Up Discriminator Update (every 4th iter + 0.15 noise + 15.0 GP so r_style stays informative!)
        if it == 1 or it % 4 == 0:
            r_idx = torch.randint(0, real_trans.shape[0], (1024,), device=device)
            f_idx = torch.randint(0, batch_size, (1024,), device=device)
            x_real = (amp_norm.normalize(real_trans[r_idx]) + 0.15 * torch.randn((1024, GETUP_AMP_DIM * 2), device=device)).requires_grad_(True)
            x_fake = fake_n[f_idx] + 0.15 * torch.randn((1024, GETUP_AMP_DIM * 2), device=device)
            d_real = disc(x_real)
            d_fake = disc(x_fake)
            gp = torch.autograd.grad(d_real.sum(), x_real, create_graph=True)[0].pow(2).sum(dim=-1).mean()
            d_loss = 0.5 * ((d_real - 1.0) ** 2).mean() + 0.5 * ((d_fake + 1.0) ** 2).mean() + 15.0 * gp + 0.15 * (d_real.pow(2).mean() + d_fake.pow(2).mean())
            disc_opt.zero_grad(set_to_none=True)
            d_loss.backward()
            disc_opt.step()

        # BF16/TF32 PPO + HoST L2C2 Locally Lipschitz Smoothness Update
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
                    mu_pert_bf = ac.actor_mean(ob_sl + 0.03 * torch.randn_like(ob_sl))
                    v_pred = ac.critic(ob_sl).squeeze(-1).float()
                    mu_mir_bf = ac.actor_mean(ob_sl[:, obs_p] * obs_s) if args.sym_weight > 0.0 else None
                mu = mu_bf.float()
                l2c2 = ((mu_pert_bf.float() - mu) ** 2).mean()
                sym_l = ((mu_mir_bf.float() - (mu[:, act_p] * act_s)) ** 2).mean() if args.sym_weight > 0.0 else 0.0
                std = torch.exp(torch.clamp(ac.log_std, -3.8, 0.3))
                lp = -0.5 * (((b_act[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                ratio = torch.exp(torch.clamp(lp - b_olp[sl], -10.0, 10.0))
                p_loss = torch.max(-b_adv[sl] * ratio, -b_adv[sl] * torch.clamp(ratio, 0.8, 1.2)).mean()
                v_loss = 0.5 * ((v_pred - b_ret[sl]) ** 2).mean()
                loss = p_loss + 0.5 * v_loss + args.l2c2_weight * l2c2 + args.sym_weight * sym_l
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()

        if args.sym_weight > 0.0:
            flat_ro = raw_obs_b.reshape(-1, OBS_DIM_GOAL)
            obs_norm.update(torch.cat([flat_ro, flat_ro[:, obs_p] * obs_s], dim=0))
        else:
            obs_norm.update(raw_obs_b)

        if it % 50 == 0 or it == n_iters:
            fps = steps_done / max(time.perf_counter() - t_start, 1e-3)
            m_ok = 100.0 * float(np.mean(ok_hist)) if ok_hist else 0.0
            m_pz = float(np.mean(pz_hist)) if pz_hist else 0.0
            m_yc = float(np.mean(yaw_hist)) if yaw_hist else 0.0
            m_qa = float(np.mean(qa_hist)) if qa_hist else 999.0
            m_st = float(r_style.mean().item())
            print(
                f"[Step {steps_done:9d}] GPU_FPS={fps:7,.0f} ({fps/50:5,.0f}xRT) | stand_ok={m_ok:5.1f}% | "
                f"r_style={m_st:.3f} | yaw_cos={m_yc:+.2f} | end_pz={m_pz:.2f}m | qacc={m_qa:5.1f} | "
                f"D(r/f)={float(d_real.detach().mean()):+.2f}/{float(d_fake.detach().mean()):+.2f}",
                flush=True,
            )
            score = 2.0 * m_ok + 120.0 * m_st + 60.0 * m_yc - 0.4 * m_qa
            if score > best_score and ok_hist:
                best_score = score
                torch.save({"ac": ac.state_dict(), "disc": disc.state_dict(), "obs_norm": obs_norm.state_dict()}, out_dir / "best_getup.pt")
                export_goal_getw(ac, obs_norm, out_dir / "getup_policy.bin")

    if not (out_dir / "getup_policy.bin").exists():
        torch.save({"ac": ac.state_dict(), "disc": disc.state_dict(), "obs_norm": obs_norm.state_dict()}, out_dir / "best_getup.pt")
        export_goal_getw(ac, obs_norm, out_dir / "getup_policy.bin")
    print(f"Done! Total time: {time.perf_counter() - t_start:.1f}s | Best score: {best_score:.1f} | Saved -> {out_dir / 'getup_policy.bin'}", flush=True)


if __name__ == "__main__":
    main()
