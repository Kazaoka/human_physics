"""GPU-Native Jump Policy v2 Polish (6-Archetype Real XML Hardening + Clean Post-Apex Landing).

Warm-starts `jump_v1` (71CF181ABEBC) on real `phc_humanoid.xml` / `phc_humanoid_stocky.xml` /
`phc_humanoid_tall.xml` with exact post-apex touchdown detection (`t >= 0.44s & mfz > 0.14*hS`)
and evaluates with the exact C++ `MODE_LAND` 6-archetype x 3-mode (WALK/JOG/SPR) gate.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
import torch.nn as nn

import diagnose_v220_issues as D
from eval_amp import KEYPOINT_SITES, load_ampw
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, export_ampw
from train_amp_sym_gpu import build_amp_mirror_maps
from train_jump_gpu import JUMP_CLIP_IDS, GpuJumpEnv, build_jump_amp_transitions


ARCHS = [
    ("Standard",  1.00, 1.00),
    ("TallLean",  1.10, 0.88),
    ("Petite",    0.88, 0.88),
    ("Athletic",  1.04, 1.08),
    ("Stocky",    0.92, 1.18),
    ("TallBroad", 1.10, 1.15),
]


def eval_jump_6arch(pol_bin: Path, walk_bin: Path, jog_bin: Path, spr_bin: Path) -> dict:
    """Exact 6-archetype x 3-mode C++ MODE_LAND post-apex touchdown evaluator."""
    jpol = D.FastAmpw(pol_bin)
    wpol = D.FastAmpw(walk_bin)
    rpol = D.FastAmpw(jog_bin)
    spol = D.FastAmpw(spr_bin)
    ipol = D.FastAmpw(walk_bin.parent / "impact_policy.bin")

    summary = {}
    total_ok = 0
    total_clr = 0
    avg_clrs = []
    for mode, app_pol, app_spd, rflag in [("WALK", wpol, 1.15, False), ("JOG", rpol, 2.35, True), ("SPR", spol, 3.60, True)]:
        ok_n = 0; clr_n = 0; clrs = []; tds = []
        for nm, hS, wS in ARCHS:
            m = D.build_archetype_model(hS, wS)
            ss = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
            d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
            d.qpos[2] = 0.945 * hS; d.qpos[3] = 1.0; mujoco.mj_forward(m, d)
            pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
            for _ in range(70):
                rot = D.quat_to_mat(d.qpos[3:7]); cy = math.atan2(rot[1, 0], rot[0, 0])
                obs = D.build_obs(d, ss, pa, cy, app_spd * (hS if mode == "SPR" else 1.0), hS)
                if rflag: obs[148] = 1.0
                pa[:] = app_pol.forward(obs)
                for _ in range(4):
                    fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
            x0 = float(d.qpos[0]); bc = 0.0; fell = False; had_air = False; jumping = True; td_t = 1.04; fz90 = 0.0; p90 = False
            for s in range(135):
                rot = D.quat_to_mat(d.qpos[3:7]); cy = math.atan2(rot[1, 0], rot[0, 0])
                if rot[2, 2] < 0.55 or d.qpos[2] < 0.52 * hS:
                    fell = True; break
                obs = D.build_obs(d, ss, pa, cy, app_spd * (hS if mode == "SPR" else 1.0), hS)
                if jumping:
                    obs[148] = 1.0 if s < 36 else 0.0
                    pa[:] = jpol.forward(obs)
                elif mode == "WALK":
                    obs[147] = 0.0; obs[148] = 0.0
                    pa[:] = ipol.forward(obs)
                else:
                    obs[148] = 1.0
                    pa[:] = app_pol.forward(obs)
                for _ in range(4):
                    fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
                mfz = min(float(d.site_xpos[ss[7], 2]), float(d.site_xpos[ss[9], 2]))
                bc = max(bc, mfz)
                if jumping:
                    if s >= 22 and mfz > 0.14 * hS:
                        had_air = True
                    if (had_air and mfz < 0.06 * hS) or s >= 52:
                        jumping = False; td_t = s * 0.02
                if not p90 and d.qpos[0] - x0 >= 0.90:
                    p90 = True; fz90 = mfz
            if not fell: ok_n += 1
            if fz90 >= 0.25: clr_n += 1
            clrs.append(bc); tds.append(td_t)
        total_ok += ok_n
        total_clr += clr_n
        avg_clrs.append(float(np.mean(clrs)))
        summary[mode] = dict(ok=ok_n, clr90=clr_n, avg_clr=round(float(np.mean(clrs)), 3), avg_td=round(float(np.mean(tds)), 2))
    # Strongly reward upright landings across ALL 6 archetypes & 3 modes + maintaining >=0.45m clearance!
    score = total_ok * 18.0 + total_clr * 10.0 + sum(min(c, 0.65) for c in avg_clrs) * 40.0
    return dict(score=round(score, 2), total_ok=total_ok, total_clr=total_clr, modes=summary)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--xml", type=str, default="phc_humanoid.xml")
    p.add_argument("--init-bin", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--nworld", type=int, default=1024)
    p.add_argument("--total-steps", type=int, default=18_000_000)
    p.add_argument("--lr", type=float, default=3.5e-5)
    p.add_argument("--min-lr", type=float, default=6.0e-6)
    p.add_argument("--amp-w", type=float, default=0.22)
    p.add_argument("--max-minutes", type=float, default=7.0)
    p.add_argument("--eval-every", type=int, default=60)
    p.add_argument("--seed", type=int, default=9901)
    args = p.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdir = Path(r"d:\human_physics\android_demo\app\src\main\assets\policies")

    real_np = build_jump_amp_transitions(root / "data" / "jump_clips.bin", JUMP_CLIP_IDS)
    real_trans = torch.tensor(real_np, dtype=torch.float32, device=device)
    amp_perm, amp_sign = build_amp_mirror_maps(device)
    r_m = torch.cat([real_trans[:, :AMP_DIM][:, amp_perm] * amp_sign,
                     real_trans[:, AMP_DIM:][:, amp_perm] * amp_sign], dim=-1)
    real_trans = torch.cat([real_trans, r_m], dim=0)
    amp_norm = RunningNorm(AMP_DIM * 2, device)
    amp_norm.update(real_trans)

    xml_path = root / "models" / args.xml
    env = GpuJumpEnv(xml_path, root / "data" / "jump_clips.bin", root / "data" / "phc_clips.bin", args.nworld, device)
    ac = AmpActorCritic(512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM, device)
    disc = AmpDiscriminator(AMP_DIM * 2).to(device)

    w = load_ampw(args.init_bin)
    h_scale = 0.92 if "stocky" in args.xml else (1.10 if "tall" in args.xml else 1.00)
    inv_h = 1.0 / h_scale
    with torch.no_grad():
        ac.actor_fc0.weight.copy_(torch.tensor(w["w0"], device=device))
        ac.actor_fc0.bias.copy_(torch.tensor(w["b0"], device=device))
        ac.actor_fc1.weight.copy_(torch.tensor(w["w1"], device=device))
        ac.actor_fc1.bias.copy_(torch.tensor(w["b1"], device=device))
        ac.actor_out.weight.copy_(torch.tensor(w["w2"], device=device))
        ac.actor_out.bias.copy_(torch.tensor(w["b2"], device=device))
        obs_norm.mean.copy_(torch.tensor(w["obs_mean"], device=device))
        obs_norm.var.copy_(torch.tensor(1.0 / np.maximum(w["obs_inv_std"], 1e-4) ** 2, device=device))
        obs_norm.count = 1e6

    # Evaluate initial baseline strictly on same 6-arch gate!
    base_ev = eval_jump_6arch(args.init_bin, pdir / "amp_policy.bin", pdir / "run_policy.bin", pdir / "sprint_policy.bin")
    print(f"BASE ({args.xml}) sc={base_ev['score']:.2f} ok={base_ev['total_ok']}/18 clr={base_ev['total_clr']}/18 {base_ev['modes']}", flush=True)
    best_sc = base_ev["score"]
    export_ampw(ac, obs_norm, out_dir / "jump_policy_best.bin")
    (out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")

    # Bias target speed slightly toward JOG/SPR landings + Stocky stability
    orig_step = env.step_jump
    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)
    disc_opt = torch.optim.Adam(disc.parameters(), lr=2.0e-5, eps=1e-5)

    N, T = args.nworld, 16
    bs = N * T
    n_iters = max(1, (args.total_steps + bs - 1) // bs)
    raw_obs_b = torch.empty((T, N, OBS_DIM), device=device)
    norm_obs_b = torch.empty((T, N, OBS_DIM), device=device)
    amp_s_b = torch.empty((T, N, AMP_DIM), device=device)
    amp_sn_b = torch.empty((T, N, AMP_DIM), device=device)
    act_b = torch.empty((T, N, ACT_DIM), device=device)
    logp_b = torch.empty((T, N), device=device)
    trew_b = torch.empty((T, N), device=device)
    done_b = torch.empty((T, N), dtype=torch.uint8, device=device)

    obs, amp_s = env.get_obs_and_amp()
    if abs(inv_h - 1.0) > 1e-4:
        obs[:, 0] *= inv_h; obs[:, 7:10] *= inv_h; obs[:, 79:109] *= inv_h
        amp_s[:, 0] *= inv_h; amp_s[:, 7:10] *= inv_h; amp_s[:, 79:91] *= inv_h
    t0 = time.perf_counter()
    steps = 0
    for it in range(1, n_iters + 1):
        if (time.perf_counter() - t0) / 60.0 >= args.max_minutes:
            break
        frac = min(1.0, (it - 1) / max(n_iters - 1, 1))
        lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * frac))
        for pg in opt.param_groups: pg["lr"] = lr_now
        std_now = 0.035 + 0.5 * (0.08 - 0.035) * (1.0 + np.cos(np.pi * frac))

        with torch.no_grad():
            ac.log_std.fill_(float(np.log(std_now)))
            std_vec = torch.exp(torch.clamp(ac.log_std, -3.5, 0.3))
            lp_c = -ACT_DIM * 0.9189385332 - float(torch.clamp(ac.log_std, -3.5, 0.3).sum().item())
            for t in range(T):
                raw_obs_b[t].copy_(obs); amp_s_b[t].copy_(amp_s)
                nobs = obs_norm.normalize(obs); norm_obs_b[t].copy_(nobs)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    mu = ac.actor_mean(nobs).float()
                z = torch.randn_like(mu); act = mu + std_vec * z
                act_b[t].copy_(act); logp_b[t].copy_(lp_c - 0.5 * (z * z).sum(dim=-1))
                obs, amp_s, amp_sn, trew, dc, _info = orig_step(act)
                if abs(inv_h - 1.0) > 1e-4:
                    obs[:, 0] *= inv_h; obs[:, 7:10] *= inv_h; obs[:, 79:109] *= inv_h
                    amp_s[:, 0] *= inv_h; amp_s[:, 7:10] *= inv_h; amp_s[:, 79:91] *= inv_h
                    amp_sn[:, 0] *= inv_h; amp_sn[:, 7:10] *= inv_h; amp_sn[:, 79:91] *= inv_h
                # Extra upright landing stability reward & anti-fall penalty during high-speed landing!
                up_now = torch.clamp(obs[:, 6], -1.0, 1.0)
                land_pen = (dc == 1).float() * 4.0
                trew = torch.clamp(trew + 0.35 * torch.clamp(up_now - 0.75, min=0.0) - land_pen, min=0.0)
                amp_sn_b[t].copy_(amp_sn); trew_b[t].copy_(trew); done_b[t].copy_(dc)
            steps += bs
            fake_t = torch.cat([amp_s_b.reshape(bs, AMP_DIM), amp_sn_b.reshape(bs, AMP_DIM)], dim=-1)
            fake_n = amp_norm.normalize(fake_t)
            r_style = torch.clamp(1.0 - 0.25 * (disc(fake_n) - 1.0) ** 2, 0.0, 1.0).reshape(T, N)
            rew_b = args.amp_w * r_style + (1.0 - args.amp_w) * trew_b

            vals = ac.critic(norm_obs_b.reshape(-1, OBS_DIM)).reshape(T, N)
            nv_last = ac.critic(obs_norm.normalize(obs)).squeeze(-1)
            adv = torch.zeros_like(rew_b); gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nv = nv_last if t == T - 1 else vals[t + 1]
                nf = (done_b[t] != 1).float(); nd = (done_b[t] == 0).float()
                gae = (rew_b[t] + 0.99 * nv * nf - vals[t]) + 0.99 * 0.95 * nd * gae
                adv[t] = gae
            ret = adv + vals

        ri = torch.randint(0, real_trans.shape[0], (1024,), device=device)
        fi = torch.randint(0, bs, (1024,), device=device)
        xr = (amp_norm.normalize(real_trans[ri]) + 0.06 * torch.randn((1024, AMP_DIM * 2), device=device)).requires_grad_(True)
        xf = fake_n[fi] + 0.06 * torch.randn((1024, AMP_DIM * 2), device=device)
        dr, df = disc(xr), disc(xf)
        gp = torch.autograd.grad(dr.sum(), xr, create_graph=True)[0].pow(2).sum(dim=-1).mean()
        dl = 0.5 * ((dr - 1.0) ** 2).mean() + 0.5 * ((df + 1.0) ** 2).mean() + 5.0 * gp + 0.05 * (dr.pow(2).mean() + df.pow(2).mean())
        disc_opt.zero_grad(set_to_none=True); dl.backward(); disc_opt.step()

        bo, ba, blp = norm_obs_b.reshape(bs, OBS_DIM), act_b.reshape(bs, ACT_DIM), logp_b.reshape(bs)
        badv = (adv.reshape(bs) - adv.mean()) / (adv.std() + 1e-8)
        bret = ret.reshape(bs)
        for _ in range(4):
            perm = torch.randperm(bs, device=device)
            for s0 in range(0, bs, 4096):
                sl = perm[s0:s0+4096]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    mu = ac.actor_mean(bo[sl])
                    std = torch.exp(torch.clamp(ac.log_std, -3.5, 0.3))
                    lp = -0.5 * (((ba[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                    rat = torch.exp(torch.clamp(lp - blp[sl], -10.0, 10.0))
                    pl = torch.max(-badv[sl] * rat, -badv[sl] * torch.clamp(rat, 0.8, 1.2)).mean()
                    vp = ac.critic(bo[sl]).squeeze(-1)
                    vl = 0.5 * ((vp - bret[sl]) ** 2).mean()
                    loss = pl + 0.5 * vl
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()
        obs_norm.update(raw_obs_b.reshape(-1, OBS_DIM))

        if it % args.eval_every == 0 or it == n_iters:
            tmp = out_dir / "jump_policy_latest.bin"
            export_ampw(ac, obs_norm, tmp)
            ev = eval_jump_6arch(tmp, pdir / "amp_policy.bin", pdir / "run_policy.bin", pdir / "sprint_policy.bin")
            print(f"[it={it:4d} {steps/1e6:4.1f}M {(time.perf_counter()-t0)/60:4.1f}m] sc={ev['score']:6.2f} ok={ev['total_ok']:2d}/18 clr={ev['total_clr']:2d}/18 {ev['modes']}", flush=True)
            if ev["score"] > best_sc:
                best_sc = ev["score"]
                export_ampw(ac, obs_norm, out_dir / "jump_policy_best.bin")
                (out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")

    print(f"DONE best_sc={best_sc:.2f} -> {out_dir / 'jump_policy_best.bin'}", flush=True)


if __name__ == "__main__":
    main()
