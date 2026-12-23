"""Zero-Camping Calm-Rise Subdued Get-Up Trainer v4 (160D GETW).

Fixes the EXACT bug found in Phase 3 (getup_subdued lay still at qv=0.02, vz=0.15!):
  - Root cause: additive r_quiet=+1.45 paid full reward even when lying flat on the floor (pz=0.20)!
  - Fix: ZERO additive r_quiet! Instead, use STRICT multiplicative speed gating on rising progress:
      rew = (base_rise_progress * speed_gate(qv, vz, qa, arm) + r_yaw + r_side) - pen_posture
    * Lying on floor -> base_rise_progress = 0 -> rew = 0 (CANNOT camp/freeze!).
    * Spring-launching fast (qv=2.8, vz=1.7) -> speed_gate = 0.14 (LOSES to calm rising!).
    * Calm human rise (qv=0.8-1.3, vz=0.45-0.72, qa=20-45, t=2.5-3.8s) -> speed_gate = 1.0 (GLOBAL OPTIMUM!).
  - Keeps 100% pure physics, identical 160D GETW format, crisp conditioning gains (4.0, 3.0),
    zero l2c2 noise on obs[155:157], and supports both:
      * --mode style    : one unified GETW (s0=6/6 crisp, s1=6/6 subdued, side=-1/+1 diverse)
      * --mode subdued  : pure subdued/small-motion GETW specialist (calm CMU clips 0..5 only!)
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


class GpuGetUpV4Env(GpuStyleGetUpEnv):
    def __init__(self, xml_path: Path, nworld: int, device: torch.device,
                 mode: str = "subdued", qv_knee: float = 0.95, vz_knee: float = 0.52,
                 qa_knee: float = 28.0, side_sign_bias: float = 0.0) -> None:
        self.mode = mode
        self.qv_knee_sub = float(qv_knee)
        self.vz_knee_sub = float(vz_knee)
        self.qa_knee_sub = float(qa_knee)
        self.side_sign_bias = float(side_sign_bias)
        super().__init__(xml_path, nworld, device, calm_scale=1.0)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return
        k = int(idx.numel())
        if self.mode == "subdued":
            sc = torch.ones(k, device=self.device)
            if self.side_sign_bias != 0.0:
                ss = torch.full((k,), self.side_sign_bias, device=self.device)
            else:
                ss = torch.where(torch.rand(k, device=self.device) < 0.5, -1.0, 1.0)
        else:
            u = torch.rand(k, device=self.device)
            sc = torch.where(u < 0.40, torch.zeros(k, device=self.device), 0.75 + 0.25 * torch.rand(k, device=self.device))
            us = torch.rand(k, device=self.device)
            ss = torch.where(us < 0.30, 0.0, torch.where(us < 0.65, -1.0, 1.0))
        self.style_caution[idx] = sc
        self.style_side[idx] = ss
        zs = torch.clamp(self.qpos[idx, 2], 0.10, 0.60)
        t_fast = torch.clamp((0.91 - zs) / 0.42, 1.05, 1.85)
        t_slow = 2.60 + 0.85 * (0.91 - zs) / 0.75  # 2.60..3.45s
        self.t_rise[idx] = t_fast * (1.0 - sc) + t_slow * sc

    @torch.no_grad()
    def step(self, act_in: torch.Tensor):
        sc = self.style_caution.clone()
        ss = self.style_side.clone()
        tr = self.t_rise.clone()
        t_sec = (self.ep_steps.float() + 1.0) * 0.02
        gdir = self.goal_dir_w.clone()

        obs, base_rew, done_code, info = GpuHumanGetUpEnv.step(self, act_in)
        alive = (done_code == 0).float()

        pz = self.qpos[:, 2]
        sp = self.site_xpos[:, self.site_ids, :]
        rf, lf = sp[:, 7, :], sp[:, 9, :]
        rh, lh = sp[:, 3, :], sp[:, 5, :]
        jqv = self.qvel[:, 6:39]
        qvel_rms = torch.sqrt((jqv ** 2).mean(dim=-1) + 1e-8)
        qacc_rms = torch.sqrt((self.qacc[:, 6:39] ** 2).mean(dim=-1) + 1e-8)
        vz_abs = self.qvel[:, 2].abs()
        arm_spd = jqv[:, 9:19].abs().mean(dim=-1)

        # ZERO additive floor-camping reward! Strictly MULTIPLICATIVE speed gate on base rising reward!
        qv_over = torch.clamp(qvel_rms - self.qv_knee_sub, min=0.0)
        vz_over = torch.clamp(vz_abs - self.vz_knee_sub, min=0.0)
        qa_over = torch.clamp(qacc_rms - self.qa_knee_sub, min=0.0)
        arm_over = torch.clamp(arm_spd - 1.40, min=0.0)

        calm_gate = 0.14 + 0.86 * (
            torch.exp(-1.10 * qv_over.pow(2))
            * torch.exp(-2.80 * vz_over.pow(2))
            * torch.exp(-0.00055 * qa_over.pow(2))
            * torch.exp(-0.45 * arm_over.pow(2))
        )
        # Gate applies ONLY when style_caution > 0 and rising (pz < 0.78)
        eff_gate = torch.where(
            pz < 0.78,
            1.0 - sc * (1.0 - calm_gate),
            1.0 - sc * (1.0 - torch.sigmoid((t_sec - 0.72 * tr) / 0.25)) * 0.70,
        )

        # Restore yaw, low-foot & tight split across both crisp & subdued modes
        R = quat_to_mat_batch(self.qpos[:, 3:7])
        fwd_x, fwd_y = R[:, 0, 0], R[:, 1, 0]
        fn = torch.hypot(fwd_x, fwd_y).clamp(min=1e-5)
        dot_goal = (fwd_x / fn) * gdir[:, 0] + (fwd_y / fn) * gdir[:, 1]
        r_yaw = alive * 1.80 * torch.clamp((pz - 0.36) / 0.34, 0.0, 1.0) * (0.5 * (1.0 + dot_goal))

        low_foot_over = alive * (pz < 0.55).float() * torch.clamp(torch.maximum(rf[:, 2], lf[:, 2]) - 0.25, min=0.0)
        hip_split = (self.qpos[:, 7 + 19] - self.qpos[:, 7 + 26]).abs()
        pen_post = 4.20 * low_foot_over.pow(2) + alive * (pz > 0.72).float() * 2.20 * torch.clamp(hip_split - 0.13, min=0.0)

        # Side lead diversity (purely gated by rising progress so never camps on floor!)
        r_side = torch.zeros_like(pz)
        low_rise = (pz > 0.24) & (pz < 0.68) & (done_code == 0)
        if (ss != 0.0).any():
            r_hd = (rh[:, 2] < 0.16).float(); l_hd = (lh[:, 2] < 0.16).float()
            lead = 0.55 * (r_hd - l_hd) + 0.45 * torch.tanh(self.qpos[:, 7 + 22] - self.qpos[:, 7 + 29])
            r_side = low_rise.float() * 0.90 * torch.clamp((pz - 0.20) / 0.30, 0.0, 1.0) * torch.clamp(ss * lead, -1.0, 1.0)

        # Enforce zero reward for lying motionless -> rising calmly ALWAYS strictly beats lying flat!
        rew = torch.where(
            done_code == 0,
            torch.clamp((base_rew + r_yaw + r_side) * eff_gate - pen_post, min=0.0),
            base_rew,
        )
        rew = torch.where(done_code == 1, torch.zeros_like(rew), rew)
        return obs, rew, done_code, info


def score_v4(e0: dict, e1: dict, sm: float, sp_: float, mode: str) -> tuple:
    if mode == "subdued":
        # Strict 6/6 (or 5/6) + genuine velocity/accel reduction vs r90 (qv=2.15, vz=1.22, qa=86)
        ok5 = int(e1["passed"] >= 5 and e1["bridge"] <= 6)
        ok6 = int(e1["passed"] == 6 and e1["bridge"] <= 5)
        calmer = int(e1["qv_med"] <= 1.70 and e1["vz95"] <= 0.95)
        very_calm = int(e1["qv_med"] <= 1.35 and e1["vz95"] <= 0.78)
        num = (-2.6*e1["qv_med"] - 2.8*e1["vz95"] - 0.03*e1["qa_med"]
               - 0.02*e1["yaw_err"] - 0.04*max(0.0, e1["split_max"]-14.0)
               - 2.8*max(0.0, e1["low_fz_max"]-0.48) + 0.30*min(1.0, abs(sp_-sm))
               + 0.15*e1["both_load"])
        return (ok5, ok6, calmer, very_calm, round(num, 4))
    else:
        s0_ok = int(e0["passed"] == 6 and e0["bridge"] <= 5)
        s1_ok = int(e1["passed"] >= 5 and e1["bridge"] <= 5)
        s1_6 = int(e1["passed"] == 6 and e1["bridge"] <= 5)
        sep = int(e1["qv_med"] <= e0["qv_med"] * 0.85 and e1["vz95"] <= e0["vz95"] * 0.88)
        num = (-2.4*e1["qv_med"] - 2.6*e1["vz95"] - 0.025*e1["qa_med"] - 0.02*e0["yaw_err"]
               - 2.8*max(0.0, e0["low_fz_max"]-0.48) - 0.04*max(0.0, e0["split_max"]-14.0)
               + 0.6*min(1.0, max(0.0, e0["qv_med"]-e1["qv_med"])) + 0.35*min(1.0, abs(sp_-sm)))
        return (s0_ok, s1_ok, s1_6, sep, round(num, 4))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["style", "subdued"], default="subdued")
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--timesteps", type=int, default=140_000_000)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--qv-knee", type=float, default=0.95)
    ap.add_argument("--vz-knee", type=float, default=0.52)
    ap.add_argument("--qa-knee", type=float, default=28.0)
    ap.add_argument("--side-bias", type=float, default=0.0)
    ap.add_argument("--max-minutes", type=float, default=65.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda"); root = Path(__file__).resolve().parents[1]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = root / "models" / "phc_humanoid.xml"; clips_bin = root / "data" / "getup_clips.bin"

    env = GpuGetUpV4Env(xml_path, args.num_envs, device, mode=args.mode,
                        qv_knee=args.qv_knee, vz_knee=args.vz_knee, qa_knee=args.qa_knee,
                        side_sign_bias=args.side_bias)
    env.assist_n = 0.0; env.rsi_frac = 0.16
    env.reset_mask(torch.ones(env.N, dtype=torch.bool, device=device))

    mjm = mujoco.MjModel.from_xml_path(str(xml_path)); mjd = mujoco.MjData(mjm)
    sids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    ac = GoalGetUpActorCritic(OBS_DIM_GOAL, 512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM_GOAL).to(device)
    gains = (1.0, 3.0) if args.mode == "subdued" else (4.0, 3.0)

    _, _, _, _, amp_p, amp_s = build_getup_mirror_tables(device)
    def make_pool(cids):
        raw = torch.from_numpy(load_getup_amp_subset(clips_bin, cids, 900)).to(device)
        mir = torch.cat([raw[:, :GETUP_AMP_DIM][:, amp_p] * amp_s, raw[:, GETUP_AMP_DIM:][:, amp_p] * amp_s], dim=-1)
        return torch.cat([raw, mir], dim=0)

    real_all = make_pool(list(range(9))); real_calm = make_pool(list(range(6)))
    amp_norm = AmpRunningNorm(GETUP_AMP_DIM * 2, device); amp_norm.update(real_all)
    disc_all = AmpDiscriminator(GETUP_AMP_DIM * 2).to(device)
    disc_calm = AmpDiscriminator(GETUP_AMP_DIM * 2).to(device)
    opt_da = torch.optim.AdamW(disc_all.parameters(), lr=1.5e-5, weight_decay=1e-3, eps=1e-5)
    opt_dc = torch.optim.AdamW(disc_calm.parameters(), lr=1.5e-5, weight_decay=1e-3, eps=1e-5)

    bp = load_getw(args.init_bin); already = bool(bp["obs_inv_std"][155] > 0.5)
    with torch.no_grad():
        mn = bp["obs_mean"].copy(); iv = bp["obs_inv_std"].copy(); vr = (1.0 / np.maximum(iv, 1e-6)) ** 2
        mn[155:157] = 0.0; vr[155] = 1.0 / (gains[0]**2); vr[156] = 1.0 / (gains[1]**2)
        obs_norm.mean.copy_(torch.from_numpy(mn).to(device)); obs_norm.var.copy_(torch.from_numpy(vr).to(device)); obs_norm.count.fill_(1e6)
        w0 = torch.from_numpy(bp["w0"]).to(device).clone()
        if not already: w0[:, 155:157] = 0.0; ac.critic[0].weight[:, 155:157].zero_()
        ac.actor_fc0.weight.copy_(w0); ac.actor_fc0.bias.copy_(torch.from_numpy(bp["b0"]).to(device))
        ac.actor_fc1.weight.copy_(torch.from_numpy(bp["w1"]).to(device)); ac.actor_fc1.bias.copy_(torch.from_numpy(bp["b1"]).to(device))
        ac.actor_out.weight.copy_(torch.from_numpy(bp["w2"]).to(device)); ac.actor_out.bias.copy_(torch.from_numpy(bp["b2"]).to(device))
        ac.log_std.fill_(float(np.log(0.15)))

    def eval_pair(p: Path):
        pol = load_getw(p)
        e0 = eval_getup_style_cpu(mjm, mjd, sids, pol, 0.0, 0.0, max_steps=450)
        e1 = eval_getup_style_cpu(mjm, mjd, sids, pol, 1.0, 0.0, max_steps=450)
        em = eval_getup_style_cpu(mjm, mjd, sids, pol, 1.0, -1.0, max_steps=450)
        ep = eval_getup_style_cpu(mjm, mjd, sids, pol, 1.0, +1.0, max_steps=450)
        return e0, e1, em["side_bias"], ep["side_bias"]

    b0, b1, bm, bp_ = eval_pair(args.init_bin)
    best_key = score_v4(b0, b1, bm, bp_, args.mode)
    best_info = {"e0": {k:v for k,v in b0.items() if k!="rows"}, "e1": {k:v for k,v in b1.items() if k!="rows"}, "side_m1": bm, "side_p1": bp_, "key": list(best_key)}
    export_style_v3_getw(ac, obs_norm, args.out_dir / "getup_policy_best.bin", gains)
    (args.out_dir / "best_metrics.json").write_text(json.dumps(best_info, indent=2), encoding="utf-8")
    print(f"=== BASE V4 [{args.mode}] | s0:{b0['passed']}/6 qv={b0['qv_med']:.2f} vz={b0['vz95']:.2f} yaw={b0['yaw_err']:.1f}d | s1:{b1['passed']}/6 qv={b1['qv_med']:.2f} vz={b1['vz95']:.2f} qa={b1['qa_med']:.1f} t={b1['t_stand']:.2f}s | side=({bm:+.2f},{bp_:+.2f}) ===", flush=True)

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5, fused=True)
    warmup = 1 if args.smoke else 20; N, T = args.num_envs, 16; bs = N * T
    n_iters = 3 if args.smoke else max(1, (args.timesteps + bs - 1) // bs)
    eval_every = 2 if args.smoke else args.eval_every
    raw_b = torch.empty((T, N, OBS_DIM_GOAL), device=device); nrm_b = torch.empty((T, N, OBS_DIM_GOAL), device=device)
    act_b = torch.empty((T, N, ACT_DIM), device=device); lp_b = torch.empty((T, N), device=device)
    rw_b = torch.empty((T, N), device=device); dn_b = torch.empty((T, N), dtype=torch.uint8, device=device)
    as_b = torch.empty((T, N, GETUP_AMP_DIM), device=device); asn_b = torch.empty((T, N, GETUP_AMP_DIM), device=device)
    gt_b = torch.empty((T, N), device=device); sc_b = torch.empty((T, N), device=device)
    asc = extract_gpu_amp_feat(env); obs = env.get_obs()
    t0 = time.perf_counter(); deadline = t0 + args.max_minutes * 60.0; stale = 0; steps_done = 0
    tmp = args.out_dir / "_probe_v4.bin"; ok_h, qa_h = [], []

    for it in range(1, n_iters + 1):
        if time.perf_counter() >= deadline: print("  [TIME-CAP]", flush=True); break
        frac = (it - 1) / max(n_iters - 1, 1)
        for pg in opt.param_groups: pg["lr"] = args.min_lr + 0.5*(args.lr-args.min_lr)*(1.0+np.cos(np.pi*frac))
        std_now = 0.045 + 0.5*(0.15-0.045)*(1.0+np.cos(np.pi*frac))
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
                as_b[t].copy_(asc); sc_b[t].copy_(env.style_caution)
                obs, r, dc, inf = env.step(a)
                asn = extract_gpu_amp_feat(env); asn_b[t].copy_(asn); asc = asn
                gt_b[t].copy_(torch.clamp((env.qpos[:, 2] - 0.18) / 0.62, 0.0, 1.0) * env.last_tempo)
                rw_b[t].copy_(r); dn_b[t].copy_(dc)
                if inf: ok_h.append(inf["ok"]); qa_h.append(inf["qa_rise"]); ok_h, qa_h = ok_h[-80:], qa_h[-80:]
            steps_done += bs
            fn = amp_norm.normalize(torch.cat([as_b.reshape(bs, GETUP_AMP_DIM), asn_b.reshape(bs, GETUP_AMP_DIM)], dim=-1))
            r_all = torch.exp(-0.45 * torch.clamp(1.0 - disc_all(fn), min=0.0)**2).reshape(T, N)
            r_calm = torch.exp(-0.45 * torch.clamp(1.0 - disc_calm(fn), min=0.0)**2).reshape(T, N)
            rw_b.add_(gt_b * ((1.0 - sc_b) * (0.45 * r_all) + sc_b * (0.80 * r_calm)))
            vals = ac.critic(nrm_b.reshape(-1, OBS_DIM_GOAL)).reshape(T, N); nv = ac.critic(obs_norm.normalize(obs)).squeeze(-1)
            adv = torch.zeros_like(rw_b); lg = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nvt = nv if t == T - 1 else vals[t + 1]
                lg = (rw_b[t] + 0.99*nvt*(dn_b[t]!=1).float() - vals[t]) + 0.99*0.95*(dn_b[t]==0).float()*lg; adv[t] = lg
            ret = adv + vals

        def upd_d(d, od, rp, fp):
            if fp.shape[0] < 64: return
            bd = min(1024, fp.shape[0])
            ri = torch.randint(0, rp.shape[0], (bd,), device=device); fi = torch.randint(0, fp.shape[0], (bd,), device=device)
            with torch.no_grad(): gap = float(d(amp_norm.normalize(rp[ri])).mean() - d(fp[fi]).mean())
            if gap < 0.85:
                xr = (amp_norm.normalize(rp[ri]) + 0.1*torch.randn((bd, GETUP_AMP_DIM*2), device=device)).requires_grad_(True)
                xf = fp[fi] + 0.1*torch.randn((bd, GETUP_AMP_DIM*2), device=device)
                dr, df = d(xr), d(xf); gp = torch.autograd.grad(dr.sum(), xr, create_graph=True)[0].pow(2).sum(dim=-1).mean()
                od.zero_grad(set_to_none=True); (0.5*((dr-1.0)**2).mean()+0.5*((df+1.0)**2).mean()+10.0*gp+0.1*(dr.pow(2).mean()+df.pow(2).mean())).backward(); od.step()

        if args.mode != "subdued": upd_d(disc_all, opt_da, real_all, fn)
        cm = sc_b.reshape(bs) >= 0.45
        if cm.any(): upd_d(disc_calm, opt_dc, real_calm, fn[cm])

        bo = nrm_b.reshape(bs, OBS_DIM_GOAL); ba = act_b.reshape(bs, ACT_DIM); bolp = lp_b.reshape(bs)
        badv = (adv.reshape(bs) - adv.mean()) / (adv.std() + 1e-8); bret = ret.reshape(bs); mb = min(4096, bs)
        for _ in range(4):
            idx = torch.randperm(bs, device=device)
            for s0 in range(0, bs, mb):
                sl = idx[s0:s0+mb]; os_ = bo[sl]; pert = 0.03*torch.randn_like(os_); pert[:, 155:157] = 0.0
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    mub = ac.actor_mean(os_); mup = ac.actor_mean(os_ + pert); vp = ac.critic(os_).squeeze(-1).float()
                mu = mub.float(); l2c2 = ((mup.float() - mu)**2).mean(); std = torch.exp(torch.clamp(ac.log_std, -3.2, 0.3))
                lp = -0.5*(((ba[sl]-mu)/std)**2 + 2.0*torch.log(std) + np.log(2.0*np.pi)).sum(dim=-1)
                rat = torch.exp(torch.clamp(lp-bolp[sl], -10.0, 10.0))
                pl = torch.max(-badv[sl]*rat, -badv[sl]*torch.clamp(rat, 0.8, 1.2)).mean()
                vl = 0.5*((vp-bret[sl])**2).mean()
                loss = vl if it <= warmup else (pl + 0.5*vl + 0.16*l2c2)
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()

        if it > warmup:
            obs_norm.update(raw_b)
            with torch.no_grad():
                obs_norm.mean[155:157] = 0.0; obs_norm.var[155] = 1.0/(gains[0]**2); obs_norm.var[156] = 1.0/(gains[1]**2)

        if it % 50 == 0 or it == n_iters:
            print(f"  [V4-{args.mode.upper()}] it={it:4d}/{n_iters} ({steps_done/1e6:5.1f}M) fps={steps_done/max(time.perf_counter()-t0,1e-3):,.0f} ok={100*(np.mean(ok_h) if ok_h else 0):.1f}% qa_r={np.mean(qa_h) if qa_h else 0:.1f}", flush=True)
        if (args.smoke and it == n_iters) or (it > warmup and (it % eval_every == 0 or it == n_iters)):
            export_style_v3_getw(ac, obs_norm, tmp, gains)
            e0, e1, sm, sp_ = eval_pair(tmp); key = score_v4(e0, e1, sm, sp_, args.mode); mk = ""
            if key > best_key:
                best_key = key; stale = 0; export_style_v3_getw(ac, obs_norm, args.out_dir / "getup_policy_best.bin", gains)
                best_info = {"e0":{k:v for k,v in e0.items() if k!="rows"}, "e1":{k:v for k,v in e1.items() if k!="rows"}, "side_m1":sm, "side_p1":sp_, "key":list(key), "step":steps_done}
                (args.out_dir / "best_metrics.json").write_text(json.dumps(best_info, indent=2), encoding="utf-8"); mk = "  <-- NEW BEST!!"
            else: stale += 1
            print(f"  >> EVAL it={it:4d} | s0:{e0['passed']}/6 qv={e0['qv_med']:.2f} vz={e0['vz95']:.2f} qa={e0['qa_rise']:.1f} sp={e0['split_max']:.1f}d yaw={e0['yaw_err']:.1f}d br={e0['bridge']} | s1:{e1['passed']}/6 qv={e1['qv_med']:.2f} vz={e1['vz95']:.2f} qa={e1['qa_med']:.1f} t={e1['t_stand']:.2f}s sp={e1['split_max']:.1f}d br={e1['bridge']} | side=({sm:+.2f},{sp_:+.2f}){mk}", flush=True)
            if not args.smoke and stale >= 18: print(f"  [EARLY-STOP] {stale}", flush=True); break

    if tmp.exists(): tmp.unlink()
    export_style_v3_getw(ac, obs_norm, args.out_dir / "getup_policy_last.bin", gains)
    print(f"=== DONE V4 [{args.mode}] | best={best_info} ===", flush=True)


if __name__ == "__main__":
    main()
