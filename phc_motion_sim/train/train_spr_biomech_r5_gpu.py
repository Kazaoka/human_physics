"""Biomechanics-Grounded SPR Refiner r5 (149D AMPW, MuJoCo Warp + RTX 3060 Ti).

Fixes EVERY arm/spine defect measured on spr_tall (8745C58DA791) vs real CMU clips c9..c11:
  1. Frozen rigid elbows (-80d, ROM 6.8d vs CMU c9..c11 -119..-69d, ROM 38-46d!)
  2. Massive corkscrew spine twist (abdZ=66-73d + chZ=34-39d = 107d vs CMU 16+4 = 20d!)
  3. Zero backswing behind hip (RH_x=+0.03..+0.57m vs CMU -0.15..+0.22m!)
  4. Cold critic/discriminator protection: 40-iter actor-frozen warmup before PPO unfreeze!
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch

from eval_amp import load_ampw
from eval_jog_spr_arms_and_sym import eval_policy
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, build_real_amp_transitions, export_ampw
from train_amp_gpu import extract_heading_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_sprint_steady_r3_gpu import SprintSteadyR3Env


def build_spr_biomech_transitions(clips_bin: Path) -> np.ndarray:
    """Pure running/sprint CMU clips 9..11 ONLY (excludes walk/stop bucket-0 frames in c12..c13!)."""
    arr = build_real_amp_transitions(clips_bin, 9, 11, clean=True, max_yaw_rate=1.8).copy()
    for base in (0, AMP_DIM):
        arr[:, base + 13 + 11] *= 0.25
        arr[:, base + 13 + 16] *= 0.25
        arr[:, base + 46 + 11] *= 0.28
        arr[:, base + 46 + 16] *= 0.28
        # Preserve authentic sprint elbow dynamic pumping (-123..-69d) & subtle shZ
        arr[:, base + 13 + 12] = np.clip(arr[:, base + 13 + 12], -2.15, -1.05)
        arr[:, base + 13 + 17] = np.clip(arr[:, base + 13 + 17], -2.15, -1.05)
        arr[:, base + 13 + 10] = np.minimum(arr[:, base + 13 + 10], -0.06)
        arr[:, base + 13 + 15] = np.maximum(arr[:, base + 13 + 15],  0.06)
    return arr


class SprBiomechR5Env(SprintSteadyR3Env):
    @torch.no_grad()
    def _sample_goals(self, idx: torch.Tensor, initial: bool = False) -> None:
        super()._sample_goals(idx, initial=initial)
        k = int(idx.numel())
        if k > 0:
            # 70% full athletic sprint [3.40..4.55*hS]; 30% sharp startup pivots [1.55..2.50*hS, +-65..140 deg] (fixes t6 120/180 deg!)
            self.target_speed[idx] = torch.clamp(self.target_speed[idx], min=3.40 * self.h_scale, max=4.55 * self.h_scale)
            is_piv = torch.rand(k, device=self.device) < 0.30
            if is_piv.any():
                pi = idx[is_piv]
                kp = int(pi.numel())
                ch, sh = extract_heading_batch(self.qpos[pi, 3:7])
                cy = torch.atan2(sh, ch)
                sgn = torch.where(torch.rand(kp, device=self.device) < 0.5, -1.0, 1.0)
                self.target_speed[pi] = (1.55 + 0.95 * torch.rand(kp, device=self.device)) * self.h_scale
                self.target_yaw[pi] = cy + sgn * (1.10 + 1.35 * torch.rand(kp, device=self.device))
                self.turn_rate[pi] = 0.0

    @torch.no_grad()
    def step_spr_r5(self, actions: torch.Tensor):
        prev_spd = self.target_speed.clone()
        was_max = (self.ep_steps >= 419)
        amp_feat, r_base, done, info = super().step_sprint_r3(actions)
        jq = self.qpos[:, 7:40]
        ppos = self.qpos[:, 0:3]; pquat = self.qpos[:, 3:7]
        ch, sh = extract_heading_batch(pquat)
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1])
        sp = self.site_xpos[:, self.site_ids, :]
        abd_z, ch_z = jq[:, 0], jq[:, 3]
        rsy, rsx, rsz, rel = jq[:, 9], jq[:, 10], jq[:, 11], jq[:, 12]
        lsy, lsx, lsz, lel = jq[:, 14], jq[:, 15], jq[:, 16], jq[:, 17]
        r_hip_y, l_hip_y = jq[:, 19], jq[:, 26]

        # Cancel parent SprintR2Env's stale static-elbow / zero-shZ / shallow-swing terms exactly to 0!
        u_spr = ((prev_spd - 2.40) / 2.40).clamp(0.0, 1.0)
        old_el_tgt = -1.12 - 0.44 * u_spr
        old_r_el = torch.exp(-7.0 * ((rel - old_el_tgt).pow(2) + (lel - old_el_tgt).pow(2)))
        old_pen_el = 0.40 * (
            torch.clamp((old_el_tgt - 0.34) - rel, min=0.0) + torch.clamp(rel - (old_el_tgt + 0.34), min=0.0)
            + torch.clamp((old_el_tgt - 0.34) - lel, min=0.0) + torch.clamp(lel - (old_el_tgt + 0.34), min=0.0)
        )
        old_r_sz = torch.exp(-16.0 * (rsz.pow(2) + lsz.pow(2)))
        old_pen_sz = 0.60 * (torch.clamp(rsz.abs() - 0.20, min=0.0) + torch.clamp(lsz.abs() - 0.20, min=0.0))
        old_r_sy = (0.85 * l_hip_y + 0.04).clamp(-1.08, 0.88)
        old_l_sy = (0.85 * r_hip_y + 0.04).clamp(-1.08, 0.88)
        old_r_as = torch.exp(-4.5 * ((rsy - old_r_sy).pow(2) + (lsy - old_l_sy).pow(2)))
        cancel_old = (old_pen_el - 0.10 * old_r_el - 0.09 * old_r_sz - 0.14 * old_r_as)

        # Balanced sprint speed keeper + soft speed gate (preserves v>=4.0 m/s without drowning spine/arm gradients!)
        spd_ratio = (vxy / prev_spd.clamp(min=1.0)).clamp(0.0, 1.05)
        r_spd_big = 1.15 * torch.exp(-1.8 * (vxy - prev_spd).pow(2)) + 0.45 * spd_ratio
        spd_gate = torch.clamp((vxy - 0.65 * prev_spd) / (0.25 * prev_spd).clamp(min=0.4), min=0.30, max=1.0)

        # 1) Authentic dynamic sprinter elbow pump ("cheek to hip pocket") with WIDE gradient basin:
        el_tgt_r = (-1.62 + 0.46 * (rsy - 0.18)).clamp(-2.04, -1.22)
        el_tgt_l = (-1.62 + 0.46 * (lsy - 0.18)).clamp(-2.04, -1.22)
        el_err2 = (rel - el_tgt_r).pow(2) + (lel - el_tgt_l).pow(2)
        r_el_dyn = 0.72 * torch.exp(-2.8 * el_err2)
        pen_el_dyn = 0.25 * (
            torch.clamp(rel - (-1.18), min=0.0) + torch.clamp((-2.10) - rel, min=0.0)
            + torch.clamp(lel - (-1.18), min=0.0) + torch.clamp((-2.10) - lel, min=0.0)
        )

        # 2) Full sagittal shoulder drive with real backswing behind hip
        r_sy_tgt = (0.95 * l_hip_y + 0.30).clamp(-0.62, 0.98)
        l_sy_tgt = (0.95 * r_hip_y + 0.30).clamp(-0.62, 0.98)
        r_sh_drive = 0.42 * torch.exp(-2.8 * ((rsy - r_sy_tgt).pow(2) + (lsy - l_sy_tgt).pow(2)))
        r_sz_nat = 0.28 * torch.exp(-14.0 * ((rsz - 0.14).pow(2) + (lsz + 0.14).pow(2)))
        cc = sp[:, 1, :]; rh_w = sp[:, 3, :]; lh_w = sp[:, 5, :]
        rh_y_c = -(rh_w[:, 0] - cc[:, 0]) * sh + (rh_w[:, 1] - cc[:, 1]) * ch
        lh_y_c = -(lh_w[:, 0] - cc[:, 0]) * sh + (lh_w[:, 1] - cc[:, 1]) * ch
        pen_cross_ex = 1.60 * (
            torch.clamp(rh_y_c + 0.05, min=0.0)
            + torch.clamp(0.05 - lh_y_c, min=0.0)
            + torch.clamp(0.30 * self.h_scale - torch.norm(rh_w - lh_w, dim=-1), min=0.0)
        )
        # Strong steering & heading recovery so t6 snaps back to 6/6 and laps to 6/6!
        cur_yaw_s = torch.atan2(sh, ch)
        dyaw_s = torch.atan2(torch.sin(self.target_yaw - cur_yaw_s), torch.cos(self.target_yaw - cur_yaw_s))
        wz_s = self.qvel[:, 5]
        wz_tgt_s = (dyaw_s * 1.15).clamp(-1.45, 1.45)
        r_steer_keep = 0.55 * torch.exp(-2.0 * dyaw_s.pow(2)) + 0.35 * torch.exp(-2.0 * (wz_s - wz_tgt_s).pow(2))

        # Hand backswing reward: real sprinter hands sweep BEHIND hip (-0.08..-0.18m)!
        rh_rel = sp[:, 3, :] - ppos; lh_rel = sp[:, 5, :] - ppos
        rh_x = (rh_rel[:, 0] * ch + rh_rel[:, 1] * sh) * self.inv_h
        lh_x = (lh_rel[:, 0] * ch + lh_rel[:, 1] * sh) * self.inv_h
        r_back_hand = 0.26 * torch.exp(-5.0 * torch.clamp(torch.minimum(rh_x, lh_x) - (-0.08), min=0.0).pow(2))

        # 3) Quiet counter-rotating spine (soft-gated + gentle ungated guardrail against corkscrew twist!)
        abd_ex = torch.clamp(abd_z.abs() - 0.22, min=0.0)
        chz_ex = torch.clamp(ch_z.abs() - 0.10, min=0.0)
        r_quiet_spine = (
            0.65 * torch.exp(-3.5 * abd_ex)
            + 0.55 * torch.exp(-6.0 * chz_ex)
            + 0.10 * torch.exp(-0.08 * (self.qvel[:, 6].pow(2) + self.qvel[:, 9].pow(2)))
        )
        pen_twist = 0.30 * (torch.clamp(abd_z.abs() - 0.36, min=0.0) + torch.clamp(ch_z.abs() - 0.20, min=0.0))

        alive = (~done)
        info["v"] = float(vxy.mean().item())
        info["el"] = float(np.degrees(0.5 * (rel + lel).mean().item()))
        info["abd"] = float(np.degrees(abd_z.abs().mean().item()))
        info["chz"] = float(np.degrees(ch_z.abs().mean().item()))
        biomech = spd_gate * (r_el_dyn + r_sh_drive + r_sz_nat + r_back_hand + r_quiet_spine)
        delta = (cancel_old + r_spd_big + r_steer_keep + biomech - pen_el_dyn - pen_twist - pen_cross_ex)
        fell = done & (~was_max)
        r_alive = torch.clamp(r_base + delta, min=0.05)
        r_total = torch.where(fell, torch.full_like(r_base, -4.0), r_alive)
        return amp_feat, r_total, done, info


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--xml", type=str, default="phc_humanoid.xml")
    p.add_argument("--init-bin", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--nworld", type=int, default=1024)
    p.add_argument("--total-steps", type=int, default=26_000_000)
    p.add_argument("--warmup-iters", type=int, default=40)
    p.add_argument("--lr", type=float, default=3.5e-5)
    p.add_argument("--min-lr", type=float, default=8.0e-6)
    p.add_argument("--amp-w", type=float, default=0.22)
    p.add_argument("--sym-w", type=float, default=4.5)
    p.add_argument("--max-minutes", type=float, default=10.0)
    p.add_argument("--eval-every", type=int, default=120)
    p.add_argument("--seed", type=int, default=5201)
    args = p.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (Path(__file__).resolve().parent / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h_scale = 0.92 if "stocky" in args.xml else (1.10 if "tall" in args.xml else 1.00)

    real_np = build_spr_biomech_transitions(root / "data" / "phc_clips.bin")
    real_trans = torch.tensor(real_np, dtype=torch.float32, device=device)
    amp_norm = RunningNorm(AMP_DIM * 2, device); amp_norm.update(real_trans)

    env = SprBiomechR5Env(root / "models" / args.xml, root / "data" / "phc_clips.bin", args.nworld, device, h_scale=h_scale)
    ac = AmpActorCritic(512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM, device)
    disc = AmpDiscriminator(AMP_DIM * 2).to(device)
    obs_perm, obs_sign = build_obs_mirror_maps(device)
    act_perm, act_sign = build_act_mirror_maps(device)

    w = load_ampw(args.init_bin)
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

    base_ev = eval_policy(args.init_bin, "spr")
    print(f"BASE ({args.xml}) {json.dumps(base_ev)}", flush=True)
    best_sc = base_ev["score"]
    export_ampw(ac, obs_norm, out_dir / "sprint_policy_best.bin")
    (out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")

    actor_params = [p for n, p in ac.named_parameters() if "actor" in n or "log_std" in n]
    critic_params = [p for n, p in ac.named_parameters() if "critic" in n]
    opt_a = torch.optim.Adam(actor_params, lr=args.lr, eps=1e-5, fused=True)
    opt_c = torch.optim.Adam(critic_params, lr=args.lr * 4.0, eps=1e-5, fused=True)
    disc_opt = torch.optim.Adam(disc.parameters(), lr=2.5e-5, eps=1e-5)

    N, T = args.nworld, 16; bs = N * T
    n_iters = max(1, (args.total_steps + bs - 1) // bs)
    raw_obs_b = torch.empty((T, N, OBS_DIM), device=device)
    norm_obs_b = torch.empty((T, N, OBS_DIM), device=device)
    amp_s_b = torch.empty((T, N, AMP_DIM), device=device)
    amp_sn_b = torch.empty((T, N, AMP_DIM), device=device)
    act_b = torch.empty((T, N, ACT_DIM), device=device)
    logp_b = torch.empty((T, N), device=device)
    trew_b = torch.empty((T, N), device=device)
    done_b = torch.empty((T, N), dtype=torch.uint8, device=device)

    env.reset_mask(torch.ones(N, dtype=torch.bool, device=device))
    obs, amp_s = env.get_obs_and_amp()
    t0 = time.perf_counter(); steps = 0
    for it in range(1, n_iters + 1):
        if (time.perf_counter() - t0) / 60.0 >= args.max_minutes:
            break
        warming = (it <= args.warmup_iters)
        frac = min(1.0, max(0, it - args.warmup_iters) / max(n_iters - args.warmup_iters, 1))
        lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * frac))
        for pg in opt_a.param_groups: pg["lr"] = lr_now
        for pg in opt_c.param_groups: pg["lr"] = (args.lr * 6.0) if warming else (lr_now * 2.5)
        std_now = 0.035 if warming else (0.048 + 0.5 * (0.072 - 0.048) * (1.0 + math.cos(math.pi * frac)))

        with torch.no_grad():
            ac.log_std.fill_(float(np.log(std_now)))
            std_vec = torch.exp(torch.clamp(ac.log_std, -3.5, 0.3))
            lp_c = -ACT_DIM * 0.9189385332 - float(torch.clamp(ac.log_std, -3.5, 0.3).sum().item())
            for t in range(T):
                raw_obs_b[t].copy_(obs); amp_s_b[t].copy_(amp_s)
                nobs = obs_norm.normalize(obs); norm_obs_b[t].copy_(nobs)
                mu = ac.actor_mean(nobs)
                z = torch.randn_like(mu); act = mu + std_vec * z
                act_b[t].copy_(act); logp_b[t].copy_(lp_c - 0.5 * (z * z).sum(dim=-1))
                amp_sn, trew, done, info = env.step_spr_r5(act)
                amp_sn_b[t].copy_(amp_sn); trew_b[t].copy_(trew); done_b[t].copy_(done.to(torch.uint8))
                if done.any():
                    env.reset_mask(done)
                obs, amp_s = env.get_obs_and_amp()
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
                nd = (done_b[t] == 0).float()
                gae = (rew_b[t] + 0.99 * nv * nd - vals[t]) + 0.99 * 0.95 * nd * gae
                adv[t] = gae
            ret = adv + vals

        ri = torch.randint(0, real_trans.shape[0], (1024,), device=device)
        fi = torch.randint(0, bs, (1024,), device=device)
        xr = (amp_norm.normalize(real_trans[ri]) + 0.05 * torch.randn((1024, AMP_DIM * 2), device=device)).requires_grad_(True)
        xf = fake_n[fi] + 0.05 * torch.randn((1024, AMP_DIM * 2), device=device)
        dr, df = disc(xr), disc(xf)
        gp = torch.autograd.grad(dr.sum(), xr, create_graph=True)[0].pow(2).sum(dim=-1).mean()
        dl = 0.5 * ((dr - 1.0) ** 2).mean() + 0.5 * ((df + 1.0) ** 2).mean() + 5.0 * gp + 0.05 * (dr.pow(2).mean() + df.pow(2).mean())
        disc_opt.zero_grad(set_to_none=True); dl.backward(); disc_opt.step()

        bo, ba, blp = norm_obs_b.reshape(bs, OBS_DIM), act_b.reshape(bs, ACT_DIM), logp_b.reshape(bs)
        bro = raw_obs_b.reshape(bs, OBS_DIM)
        badv = (adv.reshape(bs) - adv.mean()) / (adv.std() + 1e-8)
        bret = ret.reshape(bs)
        for _ in range(4):
            perm = torch.randperm(bs, device=device)
            for s0 in range(0, bs, 4096):
                sl = perm[s0:s0 + 4096]
                vl = 0.5 * (ac.critic(bo[sl]).squeeze(-1) - bret[sl]).pow(2).mean()
                opt_c.zero_grad(set_to_none=True); vl.backward()
                torch.nn.utils.clip_grad_norm_(critic_params, 1.0); opt_c.step()
                if not warming:
                    mu = ac.actor_mean(bo[sl])
                    std = torch.exp(torch.clamp(ac.log_std, -3.5, 0.3))
                    lp = -0.5 * (((ba[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + np.log(2.0 * np.pi)).sum(dim=-1)
                    rat = torch.exp(torch.clamp(lp - blp[sl], -10.0, 10.0))
                    pl = torch.max(-badv[sl] * rat, -badv[sl] * torch.clamp(rat, 0.8, 1.2)).mean()
                    m_obs = obs_norm.normalize(bro[sl][:, obs_perm] * obs_sign)
                    mu_m = ac.actor_mean(m_obs)
                    sym_l = (mu - (mu_m[:, act_perm] * act_sign)).pow(2).mean()
                    loss_a = pl + args.sym_w * sym_l
                    opt_a.zero_grad(set_to_none=True); loss_a.backward()
                    torch.nn.utils.clip_grad_norm_(actor_params, 0.8); opt_a.step()

        if it % args.eval_every == 0 or it == n_iters:
            tmp = out_dir / "tmp_eval.bin"
            export_ampw(ac, obs_norm, tmp)
            ev = eval_policy(tmp, "spr")
            mins = (time.perf_counter() - t0) / 60.0
            tag = ""
            if ev["score"] < best_sc:
                best_sc = ev["score"]
                export_ampw(ac, obs_norm, out_dir / "sprint_policy_best.bin")
                (out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                tag = " *BEST*"
            print(f"[it={it:4d} {steps/1e6:4.1f}M {mins:4.1f}m tv={info['v']:.2f} el={info['el']:+5.1f} abd={info['abd']:4.1f} chz={info['chz']:4.1f}] "
                  f"sc={ev['score']:6.2f} falls={ev['falls']} v={ev['std_v']:.2f} t6={ev['t6']} laps={ev['laps']} "
                  f"abdZ={ev['max_abdZ']:.1f} chZ={ev['max_chZ']:.1f} elM={ev['el_mean']:+.1f}(r{ev['el_rom']:.1f}) "
                  f"f/b={ev['el_fwd']:+.0f}/{ev['el_bak']:+.0f} rhX={ev['rh_x_min']:+.2f} x={ev['max_cross']:.1f}%{tag}", flush=True)
    export_ampw(ac, obs_norm, out_dir / "sprint_policy_last.bin")
    print(f"DONE best_sc={best_sc:.2f} -> {out_dir / 'sprint_policy_best.bin'}", flush=True)


if __name__ == "__main__":
    main()
