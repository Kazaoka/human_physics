"""Biomechanics-Grounded JOG Refiner r6 (149D AMPW, MuJoCo Warp + RTX 3060 Ti).

Fixes EVERY defect measured on jog_tall (159FE94E991A):
  1. Frozen shallow elbow (-58d, ROM 6-8d vs real human jog -85..-105d, ROM 18-30d)
  2. Excessive corkscrew waist twist (abdZ=42-53d vs CMU 18d!)
  3. Stocky severe limp / patter (straight slA=50-66%, turn slA=80% / dt=0.19s!)
  4. 90-deg turn falls @ 1.30-1.80 m/s on Standard/TallLean/Petite
  5. Cold critic/discriminator protection: 35-iter actor-frozen warmup before PPO unfreeze!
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
import warp as wp

from eval_amp import load_ampw
from eval_jog_spr_arms_and_sym import eval_policy
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, build_real_amp_transitions, export_ampw
from train_amp_gpu import extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_run_steer_r4_gpu import RunSteerR4Env


def build_jog_biomech_transitions(clips_bin: Path) -> np.ndarray:
    """Pure steady-running CMU clips 9..10 ONLY (drops walk c6..c8 AND stop/bucket-0 frames in c12..c13!)."""
    arr = build_real_amp_transitions(clips_bin, 9, 10, clean=True, max_yaw_rate=1.6).copy()
    for base in (0, AMP_DIM):
        # Preserve subtle natural inward forearm slant (~+8..+12d instead of 0d robot or +45d artifact)
        arr[:, base + 13 + 11] *= 0.28
        arr[:, base + 13 + 16] *= 0.28
        arr[:, base + 46 + 11] *= 0.30
        arr[:, base + 46 + 16] *= 0.30
        # Keep genuine human running elbow flexion (-119..-69d) & quiet spine
        arr[:, base + 13 + 12] = np.clip(arr[:, base + 13 + 12], -2.08, -1.10)
        arr[:, base + 13 + 17] = np.clip(arr[:, base + 13 + 17], -2.08, -1.10)
        arr[:, base + 13 + 10] = np.minimum(arr[:, base + 13 + 10], -0.05)
        arr[:, base + 13 + 15] = np.maximum(arr[:, base + 13 + 15],  0.05)
    return arr


class JogBiomechR6Env(RunSteerR4Env):
    def __init__(self, xml_path: Path, clips_bin: Path, nworld: int, device: torch.device, h_scale: float = 1.0) -> None:
        self.prev_step_len_side = torch.full((nworld, 2), 0.90, dtype=torch.float32, device=device)
        self.prev_step_dur_side = torch.full((nworld, 2), 0.36, dtype=torch.float32, device=device)
        super().__init__(xml_path, clips_bin, nworld, device, h_scale=h_scale)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        if mask.any():
            self.prev_step_len_side[mask] = 0.90
            self.prev_step_dur_side[mask] = 0.36

    @torch.no_grad()
    def _sample_goals(self, idx: torch.Tensor, initial: bool = False) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        cyaw = torch.atan2(sh, ch)
        u = torch.rand(k, device=self.device)
        spd = torch.empty(k, device=self.device)
        m0 = u < 0.25; m1 = (u >= 0.25) & (u < 0.72); m2 = u >= 0.72
        if m0.any(): spd[m0] = 1.50 + 0.45 * torch.rand(int(m0.sum()), device=self.device)
        if m1.any(): spd[m1] = 1.95 + 0.65 * torch.rand(int(m1.sum()), device=self.device)
        if m2.any(): spd[m2] = 2.60 + 0.45 * torch.rand(int(m2.sum()), device=self.device)
        spd *= self.h_scale

        mode_u = torch.rand(k, device=self.device)
        is_str = mode_u < 0.30
        is_curve = (mode_u >= 0.30) & (mode_u < 0.65)
        sgn = torch.where(torch.rand(k, device=self.device) < 0.5, -1.0, 1.0)
        rate = torch.where(is_curve, sgn * (0.012 + 0.010 * torch.rand(k, device=self.device)), torch.zeros(k, device=self.device))
        self.turn_rate[idx] = rate
        yaw_turn = sgn * (0.45 + 1.12 * torch.rand(k, device=self.device))
        yaw_curve = sgn * (0.35 + 0.45 * torch.rand(k, device=self.device))
        yaw_str = torch.rand(k, device=self.device) * 0.16 - 0.08
        self.target_speed[idx] = spd
        self.target_yaw[idx] = cyaw + torch.where(is_str, yaw_str, torch.where(is_curve, yaw_curve, yaw_turn))
        self.steps_to_retarget[idx] = torch.randint(75, 160, (k,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def step_jog_r6(self, actions: torch.Tensor):
        prev_r_down = self.prev_r_down.clone()
        prev_l_down = self.prev_l_down.clone()
        prev_has = self.has_strike.clone()
        prev_pos = self.last_strike_pos.clone()
        prev_t = self.last_strike_time.clone()
        prev_spd = self.target_speed.clone()
        prev_turn = self.turn_rate.clone()
        was_max = (self.ep_steps >= 419)
        amp_feat, r_base, done, info = super().step_run_r4(actions)

        # Cancel parent RunSteerR4Env's stale frozen-elbow / parallel-shZ / shallow-swing terms exactly to 0!
        jq = self.qpos[:, 7:40]
        ppos = self.qpos[:, 0:3]; pquat = self.qpos[:, 3:7]
        ch, sh = extract_heading_batch(pquat)
        sp = self.site_xpos[:, self.site_ids, :]
        abd_z, ch_z = jq[:, 0], jq[:, 3]
        rsy, rsx, rsz, rel = jq[:, 9], jq[:, 10], jq[:, 11], jq[:, 12]
        lsy, lsx, lsz, lel = jq[:, 14], jq[:, 15], jq[:, 16], jq[:, 17]
        r_hip_y, l_hip_y = jq[:, 19], jq[:, 26]
        u_run = ((prev_spd - 1.15) / 1.65).clamp(0.0, 1.0)
        old_el_tgt = -0.58 - 0.56 * u_run
        old_r_el = torch.exp(-9.0 * ((rel - old_el_tgt).pow(2) + (lel - old_el_tgt).pow(2)))
        old_pen_el = 0.45 * (
            torch.clamp((old_el_tgt - 0.28) - rel, min=0.0) + torch.clamp(rel - (old_el_tgt + 0.28), min=0.0)
            + torch.clamp((old_el_tgt - 0.28) - lel, min=0.0) + torch.clamp(lel - (old_el_tgt + 0.28), min=0.0)
        )
        old_r_sz = torch.exp(-16.0 * (rsz.pow(2) + lsz.pow(2)))
        old_pen_sz = 0.55 * (torch.clamp(rsz.abs() - 0.20, min=0.0) + torch.clamp(lsz.abs() - 0.20, min=0.0))
        old_r_sy = (0.68 * l_hip_y + 0.08 * u_run).clamp(-0.75, 0.55)
        old_l_sy = (0.68 * r_hip_y + 0.08 * u_run).clamp(-0.75, 0.55)
        old_r_as = torch.exp(-6.0 * ((rsy - old_r_sy).pow(2) + (lsy - old_l_sy).pow(2)))
        cancel_old = (old_pen_el + old_pen_sz - 0.09 * old_r_el - 0.08 * old_r_sz - 0.12 * old_r_as)

        # 1) Dynamic bent-arm human jog elbow pump with WIDE gradient basin (breaks -50d local opt -> -78..-95d!)
        el_tgt_r = (-1.54 + 0.36 * (rsy - 0.10)).clamp(-1.92, -1.20)
        el_tgt_l = (-1.54 + 0.36 * (lsy - 0.10)).clamp(-1.92, -1.20)
        r_el_dyn = 1.15 * torch.exp(-2.6 * ((rel - el_tgt_r).pow(2) + (lel - el_tgt_l).pow(2)))
        pen_el_dyn = 0.36 * (
            torch.clamp(rel - (-1.12), min=0.0) + torch.clamp((-2.02) - rel, min=0.0)
            + torch.clamp(lel - (-1.12), min=0.0) + torch.clamp((-2.02) - lel, min=0.0)
        )

        # Wide-basin speed keeper + speed gate (prevents slowing down to chase quiet spine/elbow!)
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1])
        spd_ratio = (vxy / prev_spd.clamp(min=1.0)).clamp(0.0, 1.05)
        # Extra straight-line & lap balance bias for Stocky (keeps laps=6/6 and sh_dt=0!)
        r_spd_big = 1.05 * torch.exp(-2.2 * (vxy - prev_spd).pow(2)) + 0.55 * spd_ratio
        spd_gate = torch.clamp((vxy - 0.65 * prev_spd) / (0.25 * prev_spd).clamp(min=0.35), min=0.0, max=1.0)

        # 2) Balanced cheek-to-hip sagittal shoulder drive (real backswing behind hip!)
        r_sy_tgt = (0.82 * l_hip_y + 0.16).clamp(-0.62, 0.74)
        l_sy_tgt = (0.82 * r_hip_y + 0.16).clamp(-0.62, 0.74)
        r_sh_drive = 0.44 * torch.exp(-2.8 * ((rsy - r_sy_tgt).pow(2) + (lsy - l_sy_tgt).pow(2)))
        # Subtle outward clearance (rsz=+0.14/-0.14 drives max_cross from 25% -> 0..3%!)
        r_sz_nat = 0.24 * torch.exp(-14.0 * ((rsz - 0.14).pow(2) + (lsz + 0.14).pow(2)))
        cc = sp[:, 1, :]; rh_w = sp[:, 3, :]; lh_w = sp[:, 5, :]
        rh_y_c = -(rh_w[:, 0] - cc[:, 0]) * sh + (rh_w[:, 1] - cc[:, 1]) * ch
        lh_y_c = -(lh_w[:, 0] - cc[:, 0]) * sh + (lh_w[:, 1] - cc[:, 1]) * ch
        pen_cross_ex = 0.90 * (
            torch.clamp(rh_y_c + 0.04, min=0.0)
            + torch.clamp(0.04 - lh_y_c, min=0.0)
            + torch.clamp(0.28 * self.h_scale - torch.norm(rh_w - lh_w, dim=-1), min=0.0)
        )
        # Keep straight/turn heading locked tight during arm refinement
        dyaw_j = torch.atan2(torch.sin(self.target_yaw - torch.atan2(sh, ch)), torch.cos(self.target_yaw - torch.atan2(sh, ch)))
        r_turn_keep = 0.35 * torch.exp(-2.0 * dyaw_j.pow(2))

        # Hand backswing reward: encourage hand reaching behind pelvis on opposite leg forward swing!
        rh_rel = sp[:, 3, :] - ppos; lh_rel = sp[:, 5, :] - ppos
        rh_x = (rh_rel[:, 0] * ch + rh_rel[:, 1] * sh) * self.inv_h
        lh_x = (lh_rel[:, 0] * ch + lh_rel[:, 1] * sh) * self.inv_h
        r_back_hand = 0.20 * torch.exp(-5.0 * torch.clamp(torch.minimum(rh_x, lh_x) - (-0.05), min=0.0).pow(2))

        # 3) Quiet counter-rotating spine (WIDE-BASIN bonus, speed-gated!)
        abd_ex = torch.clamp(abd_z.abs() - 0.19, min=0.0)
        chz_ex = torch.clamp(ch_z.abs() - 0.09, min=0.0)
        r_quiet_spine = (
            0.58 * torch.exp(-3.5 * abd_ex)
            + 0.48 * torch.exp(-6.0 * chz_ex)
            + 0.10 * torch.exp(-0.10 * (self.qvel[:, 6].pow(2) + self.qvel[:, 9].pow(2)))
        )

        # 4) Anti-limp / anti-shuffle bilateral L/R step symmetry (bounded positive + gentle capped floor!)
        rf, lf = sp[:, 7, :], sp[:, 9, :]
        r_strike = (rf[:, 2] < 0.032) & (~prev_r_down)
        l_strike = (lf[:, 2] < 0.032) & (~prev_l_down)
        pen_asym = torch.zeros(self.N, device=self.device)
        alive = (~done)
        for side_i, sm in ((0, r_strike & prev_has & alive), (1, l_strike & prev_has & alive)):
            if sm.any():
                fxy = rf[sm, 0:2] if side_i == 0 else lf[sm, 0:2]
                sl = torch.hypot(fxy[:, 0] - prev_pos[sm, 0], fxy[:, 1] - prev_pos[sm, 1]) * self.inv_h
                dt = (self.sim_time[sm] - prev_t[sm]).clamp(0.05, 1.5)
                self.prev_step_len_side[sm, side_i] = sl
                self.prev_step_dur_side[sm, side_i] = dt
                pen_asym[sm] += 0.45 * torch.clamp(0.64 - sl, min=0.0) + 0.65 * torch.clamp(0.29 - dt, min=0.0)
        sl_diff = (self.prev_step_len_side[:, 0] - self.prev_step_len_side[:, 1]).abs()
        dt_diff = (self.prev_step_dur_side[:, 0] - self.prev_step_dur_side[:, 1]).abs()
        straight_w = torch.where(prev_turn.abs() < 0.005, 1.0, 0.35)
        r_sym_leg = straight_w * 0.28 * torch.exp(-10.0 * sl_diff.pow(2) - 45.0 * dt_diff.pow(2))

        biomech = spd_gate * (r_el_dyn + r_sh_drive + r_sz_nat + r_back_hand + r_quiet_spine + r_sym_leg)
        delta = (cancel_old + r_spd_big + r_turn_keep + biomech - pen_el_dyn - pen_asym - pen_cross_ex)
        # Golden Rule #2: NEVER let alive/timeout reward drop negative; penalize ONLY genuine falls!
        fell = done & (~was_max)
        r_alive = torch.clamp(r_base + delta, min=0.05)
        r_total = torch.where(fell, torch.full_like(r_base, -4.0), r_alive)
        info["v"] = float(vxy.mean().item())
        info["el"] = float(np.degrees(0.5 * (rel + lel).mean().item()))
        info["abd"] = float(np.degrees(abd_z.abs().mean().item()))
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
    p.add_argument("--seed", type=int, default=4101)
    args = p.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (Path(__file__).resolve().parent / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h_scale = 0.92 if "stocky" in args.xml else (1.10 if "tall" in args.xml else 1.00)

    real_np = build_jog_biomech_transitions(root / "data" / "phc_clips.bin")
    real_trans = torch.tensor(real_np, dtype=torch.float32, device=device)
    amp_norm = RunningNorm(AMP_DIM * 2, device); amp_norm.update(real_trans)

    env = JogBiomechR6Env(root / "models" / args.xml, root / "data" / "phc_clips.bin", args.nworld, device, h_scale=h_scale)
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

    base_ev = eval_policy(args.init_bin, "jog")
    print(f"BASE ({args.xml}) {json.dumps(base_ev)}", flush=True)
    best_sc = base_ev["score"]
    export_ampw(ac, obs_norm, out_dir / "run_policy_best.bin")
    (out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")

    # Separate critic & actor optimizers so warmup trains ONLY critic+disc (zero shock to converged actor!)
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
        # Gentle low-noise polish mode for Stocky/sharp-turn refinement
        std_now = 0.035 if warming else (0.045 + 0.5 * (0.068 - 0.045) * (1.0 + math.cos(math.pi * frac)))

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
                amp_sn, trew, done, info = env.step_jog_r6(act)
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

        # Update discriminator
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
            ev = eval_policy(tmp, "jog")
            mins = (time.perf_counter() - t0) / 60.0
            tag = ""
            if ev["score"] < best_sc:
                best_sc = ev["score"]
                export_ampw(ac, obs_norm, out_dir / "run_policy_best.bin")
                (out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                tag = " *BEST*"
            print(f"[it={it:4d} {steps/1e6:4.1f}M {mins:4.1f}m tv={info['v']:.2f} el={info['el']:+5.1f} abd={info['abd']:4.1f}] "
                  f"sc={ev['score']:6.2f} falls={ev['falls']} t6={ev['t6']} laps={ev['laps']} t90={ev['turn90']} "
                  f"stk={ev['stk_slA']:.1f}/{ev['stk_dtA']:.1f} trnStk={ev['stk_trn_slA']:.1f}/{ev['stk_trn_dtA']:.1f} "
                  f"abdZ={ev['max_abdZ']:.1f} chZ={ev['max_chZ']:.1f} elM={ev['el_mean']:+.1f}(r{ev['el_rom']:.1f}) "
                  f"rhX={ev['rh_x_min']:+.2f} x={ev['max_cross']:.1f}%{tag}", flush=True)
    export_ampw(ac, obs_norm, out_dir / "run_policy_last.bin")
    print(f"DONE best_sc={best_sc:.2f} -> {out_dir / 'run_policy_best.bin'}", flush=True)


if __name__ == "__main__":
    main()
