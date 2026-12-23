"""Calibrated Calm & Subdued Human Get-Up Trainer v5 (160D GETW, GPU Warp).

Built directly on the 4 measured data points from Phases 1-4:
  - Phase 1/4 weak gate (0.14 floor):   6/6, qv=2.7-3.0, vz=1.2-1.5, t=1.5s  (too fast!)
  - Phase 2 v2a strong direct penalty:  4/6, qv=0.48-0.59, vz=0.53-0.66, qa=8.7, t=4.2s (killed too early at 26M!)
  - Phase 3 additive r_quiet:           0/6, qv=0.02 (floor camping!)

v5 sits EXACTLY in the mathematical sweet spot:
  1. ZERO additive floor-camping reward.
  2. Calibrated DIRECT kinetic excess penalty (between v4 too-weak and v2a too-harsh):
       pen_vel = rising * pen_scale * (qv_over^2 + 1.9*vz_over^2 + 0.00038*qa_over^2 + 0.45*arm_over^2)
  3. Direct action-rate smoothness penalty (-act_rate_w * ||a_t - a_{t-1}||^2) — physically
     discourages jerky/flashy launches even at full strength!
  4. Calibrated standing time-gate (t_gate = 2.5-2.9s, NOT 4.2s!) removing the early-race jackpot.
  5. Optional fatigue/elderly strength curriculum (train_str_scale < 1.0, eval ALWAYS 1.0x pure physics!).
  6. Calm CMU AMP clips 0..5 ONLY + no premature early-stop before 50M steps!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
import torch.nn as nn

from eval_getup_recovery import KEYPOINT_SITES, load_getw
from train_amp import AmpDiscriminator, RunningNorm as AmpRunningNorm
from train_getup import RunningNorm
from train_getup_amp_gpu import GETUP_AMP_DIM, build_getup_mirror_tables, extract_gpu_amp_feat
from train_getup_goal_gpu import GoalGetUpActorCritic, OBS_DIM_GOAL
from train_getup_gpu import ACT_DIM, quat_to_mat_batch
from train_getup_human_gpu import GpuHumanGetUpEnv
from train_getup_style_gpu import GpuStyleGetUpEnv, eval_getup_style_cpu, load_getup_amp_subset
from train_getup_style_v3_gpu import export_style_v3_getw


class GpuGetUpCalmV5Env(GpuStyleGetUpEnv):
    def __init__(self, xml_path: Path, nworld: int, device: torch.device,
                 qv_knee: float = 1.05, vz_knee: float = 0.55, qa_knee: float = 32.0,
                 pen_scale: float = 0.95, act_rate_w: float = 3.5, t_gate: float = 2.60,
                 train_str: float = 1.0, side_bias: float = 0.0) -> None:
        self.qv_knee = float(qv_knee)
        self.vz_knee = float(vz_knee)
        self.qa_knee = float(qa_knee)
        self.pen_scale = float(pen_scale)
        self.act_rate_w = float(act_rate_w)
        self.t_gate = float(t_gate)
        self.train_str = float(train_str)
        self.side_bias = float(side_bias)
        self.prev_a_v5 = torch.zeros((nworld, ACT_DIM), dtype=torch.float32, device=device)
        super().__init__(xml_path, nworld, device, calm_scale=1.0)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return
        k = int(idx.numel())
        self.style_caution[idx] = 1.0
        if self.side_bias != 0.0:
            self.style_side[idx] = self.side_bias
        else:
            self.style_side[idx] = torch.where(torch.rand(k, device=self.device) < 0.5, -1.0, 1.0)
        self.str_scale[idx, 0] = self.train_str
        self.t_rise[idx] = self.t_gate + 0.35 * torch.rand(k, device=self.device)
        self.prev_a_v5[idx] = torch.clamp(self.qpos[idx, 7:40] / self.act_scale, -1.0, 1.0)

    @torch.no_grad()
    def step(self, act_in: torch.Tensor):
        act_c = torch.clamp(act_in, -1.0, 1.0)
        da_sq = (act_c - self.prev_a_v5).pow(2).mean(dim=-1)
        self.prev_a_v5.copy_(act_c)
        t_sec = (self.ep_steps.float() + 1.0) * 0.02
        gdir = self.goal_dir_w.clone()
        ss = self.style_side.clone()
        tr = self.t_rise.clone()

        obs, base_rew, done_code, info = GpuHumanGetUpEnv.step(self, act_in)
        alive = (done_code == 0).float()

        pz = self.qpos[:, 2]; sp = self.site_xpos[:, self.site_ids, :]
        rf, lf = sp[:, 7, :], sp[:, 9, :]; rh, lh = sp[:, 3, :], sp[:, 5, :]
        jqv = self.qvel[:, 6:39]
        qvel_rms = torch.sqrt((jqv ** 2).mean(dim=-1) + 1e-8)
        qacc_rms = torch.sqrt((self.qacc[:, 6:39] ** 2).mean(dim=-1) + 1e-8)
        vz_abs = self.qvel[:, 2].abs()
        arm_spd = jqv[:, 9:19].abs().mean(dim=-1)
        rising = (pz < 0.78).float() * alive

        # Standing time-gate removes the t=1.4s spring-launch jackpot WITHOUT freezing!
        p_gate = torch.sigmoid((t_sec - tr) / 0.28)
        r_gated = base_rew * torch.where(pz >= 0.76, 0.12 + 0.88 * p_gate, torch.ones_like(pz))

        # Calibrated direct kinetic excess + action-rate smoothness penalty
        qv_ov = torch.clamp(qvel_rms - self.qv_knee, min=0.0)
        vz_ov = torch.clamp(vz_abs - self.vz_knee, min=0.0)
        qa_ov = torch.clamp(qacc_rms - self.qa_knee, min=0.0)
        arm_ov = torch.clamp(arm_spd - 1.35, min=0.0)
        pen_vel = rising * self.pen_scale * (
            qv_ov.pow(2) + 1.90 * vz_ov.pow(2) + 0.00038 * qa_ov.pow(2) + 0.45 * arm_ov.pow(2)
        ) + alive * self.act_rate_w * da_sq

        R = quat_to_mat_batch(self.qpos[:, 3:7])
        fx, fy = R[:, 0, 0], R[:, 1, 0]; fn = torch.hypot(fx, fy).clamp(min=1e-5)
        dot_g = (fx / fn) * gdir[:, 0] + (fy / fn) * gdir[:, 1]
        r_yaw = alive * 1.90 * torch.clamp((pz - 0.36) / 0.34, 0.0, 1.0) * (0.5 * (1.0 + dot_g))

        lf_ov = alive * (pz < 0.55).float() * torch.clamp(torch.maximum(rf[:, 2], lf[:, 2]) - 0.25, min=0.0)
        split = (self.qpos[:, 7 + 19] - self.qpos[:, 7 + 26]).abs()
        pen_post = 4.20 * lf_ov.pow(2) + alive * (pz > 0.72).float() * 2.40 * torch.clamp(split - 0.13, min=0.0)

        r_side = torch.zeros_like(pz)
        if (ss != 0.0).any():
            lead = 0.55 * ((rh[:, 2] < 0.16).float() - (lh[:, 2] < 0.16).float()) + 0.45 * torch.tanh(self.qpos[:, 7+22] - self.qpos[:, 7+29])
            r_side = ((pz > 0.24) & (pz < 0.68) & (done_code == 0)).float() * 0.90 * torch.clamp((pz - 0.20)/0.30, 0.0, 1.0) * torch.clamp(ss * lead, -1.0, 1.0)

        rew = torch.where(done_code == 0, torch.clamp(r_gated + r_yaw + r_side - pen_vel - pen_post, min=0.0), base_rew)
        rew = torch.where(done_code == 1, torch.zeros_like(rew), rew)
        return obs, rew, done_code, info


def score_v5(e: dict) -> tuple:
    # Target: 6/6 (or 5/6) with GENUINE human calm tempo (qv <= 1.50, vz <= 0.85, qa <= 55, t >= 2.2s)!
    ok5 = int(e["passed"] >= 5 and e["bridge"] <= 6)
    ok6 = int(e["passed"] == 6 and e["bridge"] <= 6)
    calm1 = int(e["qv_med"] <= 1.75 and e["vz95"] <= 0.98)
    calm2 = int(e["qv_med"] <= 1.35 and e["vz95"] <= 0.78)
    num = (-2.6*e["qv_med"] - 2.8*e["vz95"] - 0.03*e["qa_med"] - 0.015*e["yaw_err"]
           - 0.04*max(0.0, e["split_max"]-14.0) - 2.5*max(0.0, e["low_fz_max"]-0.50)
           + 0.20*e["both_load"])
    return (ok5, ok6, calm1, calm2, round(num, 4))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--timesteps", type=int, default=95_000_000)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--qv-knee", type=float, default=1.05)
    ap.add_argument("--vz-knee", type=float, default=0.55)
    ap.add_argument("--qa-knee", type=float, default=32.0)
    ap.add_argument("--pen-scale", type=float, default=0.95)
    ap.add_argument("--act-rate-w", type=float, default=3.5)
    ap.add_argument("--t-gate", type=float, default=2.60)
    ap.add_argument("--train-str", type=float, default=1.0)
    ap.add_argument("--side-bias", type=float, default=0.0)
    ap.add_argument("--max-minutes", type=float, default=60.0)
    ap.add_argument("--eval-every", type=int, default=120)
    ap.add_argument("--seed", type=int, default=2001)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda"); root = Path(__file__).resolve().parents[1]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = root / "models" / "phc_humanoid.xml"; clips_bin = root / "data" / "getup_clips.bin"

    env = GpuGetUpCalmV5Env(xml_path, args.num_envs, device,
                            qv_knee=args.qv_knee, vz_knee=args.vz_knee, qa_knee=args.qa_knee,
                            pen_scale=args.pen_scale, act_rate_w=args.act_rate_w, t_gate=args.t_gate,
                            train_str=args.train_str, side_bias=args.side_bias)
    env.assist_n = 0.0; env.rsi_frac = 0.16
    env.reset_mask(torch.ones(env.N, dtype=torch.bool, device=device))

    mjm = mujoco.MjModel.from_xml_path(str(xml_path)); mjd = mujoco.MjData(mjm)
    sids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    ac = GoalGetUpActorCritic(OBS_DIM_GOAL, 512, 512).to(device); obs_norm = RunningNorm(OBS_DIM_GOAL).to(device)
    gains = (1.0, 2.0)

    _, _, _, _, amp_p, amp_s = build_getup_mirror_tables(device)
    raw = torch.from_numpy(load_getup_amp_subset(clips_bin, list(range(6)), 1000)).to(device)
    mir = torch.cat([raw[:, :GETUP_AMP_DIM][:, amp_p]*amp_s, raw[:, GETUP_AMP_DIM:][:, amp_p]*amp_s], dim=-1)
    real_calm = torch.cat([raw, mir], dim=0)
    amp_norm = AmpRunningNorm(GETUP_AMP_DIM * 2, device); amp_norm.update(real_calm)
    disc = AmpDiscriminator(GETUP_AMP_DIM * 2).to(device)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=1.5e-5, weight_decay=1e-3, eps=1e-5)

    bp = load_getw(args.init_bin)
    with torch.no_grad():
        mn = bp["obs_mean"].copy(); iv = bp["obs_inv_std"].copy(); vr = (1.0 / np.maximum(iv, 1e-6)) ** 2
        mn[155:157] = 0.0; vr[155] = 1.0; vr[156] = 0.25
        obs_norm.mean.copy_(torch.from_numpy(mn).to(device)); obs_norm.var.copy_(torch.from_numpy(vr).to(device)); obs_norm.count.fill_(1e6)
        w0 = torch.from_numpy(bp["w0"]).to(device).clone(); w0[:, 155:157] = 0.0; ac.critic[0].weight[:, 155:157].zero_()
        ac.actor_fc0.weight.copy_(w0); ac.actor_fc0.bias.copy_(torch.from_numpy(bp["b0"]).to(device))
        ac.actor_fc1.weight.copy_(torch.from_numpy(bp["w1"]).to(device)); ac.actor_fc1.bias.copy_(torch.from_numpy(bp["b1"]).to(device))
        ac.actor_out.weight.copy_(torch.from_numpy(bp["w2"]).to(device)); ac.actor_out.bias.copy_(torch.from_numpy(bp["b2"]).to(device))
        ac.log_std.fill_(float(np.log(0.16)))

    def eval_now(p: Path):
        pol = load_getw(p)
        return eval_getup_style_cpu(mjm, mjd, sids, pol, 1.0, args.side_bias, max_steps=450)

    b = eval_now(args.init_bin); best_key = score_v5(b)
    best_info = {k: v for k, v in b.items() if k != "rows"}; best_info["key"] = list(best_key)
    export_style_v3_getw(ac, obs_norm, args.out_dir / "getup_policy_best.bin", gains)
    (args.out_dir / "best_metrics.json").write_text(json.dumps(best_info, indent=2), encoding="utf-8")
    print(f"=== BASE V5 | {b['passed']}/6 qv={b['qv_med']:.2f} vz={b['vz95']:.2f} qa={b['qa_med']:.1f} t={b['t_stand']:.2f}s sp={b['split_max']:.1f}d br={b['bridge']} ===", flush=True)

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)
    warmup = 1 if args.smoke else 20; N, T = args.num_envs, 16; bs = N * T
    n_iters = 3 if args.smoke else max(1, (args.timesteps + bs - 1) // bs)
    eval_every = 2 if args.smoke else args.eval_every
    raw_b = torch.empty((T, N, OBS_DIM_GOAL), device=device); nrm_b = torch.empty((T, N, OBS_DIM_GOAL), device=device)
    act_b = torch.empty((T, N, ACT_DIM), device=device); lp_b = torch.empty((T, N), device=device)
    rw_b = torch.empty((T, N), device=device); dn_b = torch.empty((T, N), dtype=torch.uint8, device=device)
    as_b = torch.empty((T, N, GETUP_AMP_DIM), device=device); asn_b = torch.empty((T, N, GETUP_AMP_DIM), device=device)
    gt_b = torch.empty((T, N), device=device)
    asc = extract_gpu_amp_feat(env); obs = env.get_obs()
    t0 = time.perf_counter(); deadline = t0 + args.max_minutes * 60.0; steps_done = 0
    tmp = args.out_dir / "_probe_v5.bin"; ok_h, qa_h = [], []

    for it in range(1, n_iters + 1):
        if time.perf_counter() >= deadline: print("  [TIME-CAP]", flush=True); break
        frac = (it - 1) / max(n_iters - 1, 1)
        for pg in opt.param_groups: pg["lr"] = 1.5e-5 + 0.5*(args.lr-1.5e-5)*(1.0+np.cos(np.pi*frac))
        std_now = 0.045 + 0.5*(0.16-0.045)*(1.0+np.cos(np.pi*frac))
        env.rsi_frac = float(0.16 + (0.05 - 0.16) * frac)
        with torch.no_grad():
            ac.log_std.fill_(float(np.log(std_now)))
            sv = torch.exp(torch.clamp(ac.log_std, -3.2, 0.3))
            lpc = -ACT_DIM * 0.9189385332 - float(torch.clamp(ac.log_std, -3.2, 0.3).sum().item())
            for t in range(T):
                raw_b[t].copy_(obs); no = obs_norm.normalize(obs); nrm_b[t].copy_(no)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16): mu = ac.actor_mean(no).float()
                z = torch.randn_like(mu); a = mu + sv * z
                act_b[t].copy_(a); lp_b[t].copy_(lpc - 0.5*(z*z).sum(dim=-1))
                as_b[t].copy_(asc); obs, r, dc, inf = env.step(a)
                asn = extract_gpu_amp_feat(env); asn_b[t].copy_(asn); asc = asn
                gt_b[t].copy_(torch.clamp((env.qpos[:, 2] - 0.18)/0.62, 0.0, 1.0) * env.last_tempo)
                rw_b[t].copy_(r); dn_b[t].copy_(dc)
                if inf: ok_h.append(inf["ok"]); qa_h.append(inf["qa_rise"]); ok_h, qa_h = ok_h[-80:], qa_h[-80:]
            steps_done += bs
            fn = amp_norm.normalize(torch.cat([as_b.reshape(bs, GETUP_AMP_DIM), asn_b.reshape(bs, GETUP_AMP_DIM)], dim=-1))
            rw_b.add_(gt_b * 0.78 * torch.exp(-0.45 * torch.clamp(1.0 - disc(fn), min=0.0)**2).reshape(T, N))
            vals = ac.critic(nrm_b.reshape(-1, OBS_DIM_GOAL)).reshape(T, N); nv = ac.critic(obs_norm.normalize(obs)).squeeze(-1)
            adv = torch.zeros_like(rw_b); lg = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nvt = nv if t == T - 1 else vals[t+1]
                lg = (rw_b[t] + 0.99*nvt*(dn_b[t]!=1).float() - vals[t]) + 0.99*0.95*(dn_b[t]==0).float()*lg; adv[t] = lg
            ret = adv + vals

        bd = 1024; ri = torch.randint(0, real_calm.shape[0], (bd,), device=device); fi = torch.randint(0, bs, (bd,), device=device)
        with torch.no_grad(): gap = float(disc(amp_norm.normalize(real_calm[ri])).mean() - disc(fn[fi]).mean())
        if gap < 0.85:
            xr = (amp_norm.normalize(real_calm[ri]) + 0.1*torch.randn((bd, GETUP_AMP_DIM*2), device=device)).requires_grad_(True)
            xf = fn[fi] + 0.1*torch.randn((bd, GETUP_AMP_DIM*2), device=device)
            dr, df = disc(xr), disc(xf); gp = torch.autograd.grad(dr.sum(), xr, create_graph=True)[0].pow(2).sum(dim=-1).mean()
            opt_d.zero_grad(set_to_none=True); (0.5*((dr-1.0)**2).mean()+0.5*((df+1.0)**2).mean()+10.0*gp+0.1*(dr.pow(2).mean()+df.pow(2).mean())).backward(); opt_d.step()

        bo = nrm_b.reshape(bs, OBS_DIM_GOAL); ba = act_b.reshape(bs, ACT_DIM); bolp = lp_b.reshape(bs)
        badv = (adv.reshape(bs)-adv.mean())/(adv.std()+1e-8); bret = ret.reshape(bs); mb = min(4096, bs)
        for _ in range(4):
            idx = torch.randperm(bs, device=device)
            for s0 in range(0, bs, mb):
                sl = idx[s0:s0+mb]; os_ = bo[sl]
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    mu = ac.actor_mean(os_).float(); vp = ac.critic(os_).squeeze(-1).float()
                std = torch.exp(torch.clamp(ac.log_std, -3.2, 0.3))
                lp = -0.5*(((ba[sl]-mu)/std)**2 + 2.0*torch.log(std) + np.log(2.0*np.pi)).sum(dim=-1)
                rat = torch.exp(torch.clamp(lp-bolp[sl], -10.0, 10.0))
                loss = (0.5*((vp-bret[sl])**2).mean()) if it <= warmup else (torch.max(-badv[sl]*rat, -badv[sl]*torch.clamp(rat, 0.8, 1.2)).mean() + 0.5*((vp-bret[sl])**2).mean())
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()

        if it > warmup:
            obs_norm.update(raw_b)
            with torch.no_grad():
                obs_norm.mean[155:157] = 0.0; obs_norm.var[155] = 1.0; obs_norm.var[156] = 0.25

        if it % 60 == 0 or it == n_iters:
            print(f"  [V5] it={it:4d}/{n_iters} ({steps_done/1e6:5.1f}M) fps={steps_done/max(time.perf_counter()-t0,1e-3):,.0f} ok={100*(np.mean(ok_h) if ok_h else 0):.1f}% qa_r={np.mean(qa_h) if qa_h else 0:.1f}", flush=True)
        if (args.smoke and it == n_iters) or (it > warmup and (it % eval_every == 0 or it == n_iters)):
            export_style_v3_getw(ac, obs_norm, tmp, gains)
            e = eval_now(tmp); key = score_v5(e); mk = ""
            if key > best_key:
                best_key = key; export_style_v3_getw(ac, obs_norm, args.out_dir / "getup_policy_best.bin", gains)
                best_info = {k: v for k, v in e.items() if k != "rows"}; best_info["key"] = list(key); best_info["step"] = steps_done
                (args.out_dir / "best_metrics.json").write_text(json.dumps(best_info, indent=2), encoding="utf-8"); mk = "  <-- NEW BEST!!"
            print(f"  >> EVAL it={it:4d} | {e['passed']}/6 qv={e['qv_med']:.2f} vz={e['vz95']:.2f} qa={e['qa_med']:.1f} t={e['t_stand']:.2f}s sp={e['split_max']:.1f}d yaw={e['yaw_err']:.1f}d lfz={e['low_fz_max']:.2f}m br={e['bridge']} sb={e['side_bias']:+.2f}{mk}", flush=True)

    if tmp.exists(): tmp.unlink()
    export_style_v3_getw(ac, obs_norm, args.out_dir / "getup_policy_last.bin", gains)
    print(f"=== DONE V5 | best={best_info} ===", flush=True)


if __name__ == "__main__":
    main()
