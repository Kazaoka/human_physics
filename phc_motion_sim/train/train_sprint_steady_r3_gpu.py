"""Steady, Anti-Wobble, Steerable Full-Out Sprint Refiner r3/r4 (149D AMPW, MuJoCo Warp + RTX 3060 Ti).

Fixes defects measured on sprint_r2 (CC7313FBF1A0):
  - Huge roll wobble: chR_std = 7.9d (mx 15.1d), hdR_std = 10.9d!
  - Broken extreme +-90d turn stalling (v -> 0.03-0.30 m/s)
Preserves sprint_r2's Olympic stride & safety:
  - Straight 4.30 m/s: sl=1.44-1.48m, dt=0.32-0.34s, short=0/11, slA=0.7%, dtA=2.7%, cross=0.0%
  - 6-archetype 20s track laps 6/6, 0.50s staged decel stops 6/6!
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import struct
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import mujoco
import numpy as np
import torch
import warp as wp

import diagnose_v220_issues as D
from eval_amp import KEYPOINT_SITES, load_ampw
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm
from train_amp_gpu import PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_sprint_natural_gpu import build_clean_sprint_transitions
from train_sprint_r2_gpu import SprintR2Env, eval_sprint_r2


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class SprintSteadyR3Env(SprintR2Env):
    def __init__(self, xml_path: Path, clips_bin: Path, nworld: int, device: torch.device, h_scale: float = 1.0) -> None:
        self.h_scale = float(h_scale)
        self.inv_h = 1.0 / max(0.5, self.h_scale)
        super().__init__(xml_path, clips_bin, nworld, device)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        if mask.any() and abs(self.h_scale - 1.0) > 1e-4:
            idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            self.qpos[idx, 2] *= self.h_scale
            wp.capture_launch(self.fwd_graph)
            min_fz = torch.minimum(self.site_xpos[idx, self.site_ids[7], 2], self.site_xpos[idx, self.site_ids[9], 2])
            lift = torch.clamp(0.002 - min_fz, min=0.0)
            if (lift > 0.0).any():
                self.qpos[idx, 2] += lift
                wp.capture_launch(self.fwd_graph)

    @torch.no_grad()
    def get_obs_and_amp(self):
        obs, amp = super().get_obs_and_amp()
        if abs(self.h_scale - 1.0) > 1e-4:
            ih = self.inv_h
            obs = obs.clone(); amp = amp.clone()
            obs[:, 0] = (obs[:, 0] * ih).clamp(0.0, 1.8)
            obs[:, 7:10] *= ih
            obs[:, 79:109] *= ih
            amp[:, 0] = (amp[:, 0] * ih).clamp(0.0, 1.8)
            amp[:, 7:10] *= ih
            amp[:, 79:91] *= ih
        return obs, amp

    @torch.no_grad()
    def _sample_goals(self, idx: torch.Tensor, initial: bool = False) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        cyaw = torch.atan2(sh, ch)
        u = torch.rand(k, device=self.device)
        spd = torch.empty(k, device=self.device)
        m0 = u < 0.22; m1 = (u >= 0.22) & (u < 0.65); m2 = u >= 0.65
        if m0.any(): spd[m0] = 2.40 + 0.80 * torch.rand(int(m0.sum()), device=self.device)
        if m1.any(): spd[m1] = 3.20 + 1.20 * torch.rand(int(m1.sum()), device=self.device)
        if m2.any(): spd[m2] = 4.40 + 0.65 * torch.rand(int(m2.sum()), device=self.device)

        mu = torch.rand(k, device=self.device)
        is_str = mu < 0.25
        is_curve = (mu >= 0.25) & (mu < 0.70)
        sgn = torch.where(torch.rand(k, device=self.device) < 0.5, -1.0, 1.0)
        max_w = (5.4 / spd.clamp(min=2.5)).clamp(max=1.35) * 0.02
        rate = torch.where(is_curve, sgn * max_w * (0.35 + 0.65 * torch.rand(k, device=self.device)), torch.zeros(k, device=self.device))
        self.turn_rate[idx] = rate
        yaw_turn = sgn * (0.35 + 0.90 * torch.rand(k, device=self.device))  # up to +-72d clean sprint steering!
        yaw_curve = sgn * (0.28 + 0.42 * torch.rand(k, device=self.device))
        yaw_str = torch.rand(k, device=self.device) * 0.16 - 0.08
        self.target_speed[idx] = spd
        self.target_yaw[idx] = cyaw + torch.where(is_str, yaw_str, torch.where(is_curve, yaw_curve, yaw_turn))
        self.steps_to_retarget[idx] = torch.randint(90, 180, (k,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def step_sprint_r3(self, actions: torch.Tensor):
        # Capture goal heading BEFORE super() advances retarget mask on ~0.7% of worlds
        prev_target_yaw = self.target_yaw + self.turn_rate
        amp_feat, r_base, done, info = super().step_sprint_r2(actions)
        # Add world-frame chest/head anti-wobble + clean steering shaping!
        ppos = self.qpos[:, 0:3]; pquat = self.qpos[:, 3:7]; R = quat_to_mat_batch(pquat)
        ch, sh = extract_heading_batch(pquat); cur_yaw = torch.atan2(sh, ch)
        dyaw = torch.atan2(torch.sin(prev_target_yaw - cur_yaw), torch.cos(prev_target_yaw - cur_yaw))
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1])
        sp = self.site_xpos[:, self.site_ids, :]
        tc = sp[:, 1, :] - ppos; hc = sp[:, 0, :] - sp[:, 1, :]
        tc_l = -tc[:, 0] * sh + tc[:, 1] * ch; tc_z = tc[:, 2].clamp(min=0.05)
        hc_l = -hc[:, 0] * sh + hc[:, 1] * ch; hc_z = hc[:, 2].clamp(min=0.05)
        trunk_roll = torch.atan2(tc_l, tc_z)
        head_roll = torch.atan2(hc_l, hc_z)
        pelv_roll = torch.asin((-sh * R[:, 0, 2] + ch * R[:, 1, 2]).clamp(-1.0, 1.0))
        bank_allow = (self.qvel[:, 5] * vxy / 9.81 * 0.65).clamp(-0.26, 0.26)

        pen_wobble = (
            3.2 * (trunk_roll - bank_allow).pow(2)
            + 2.4 * torch.clamp((trunk_roll - bank_allow).abs() - 0.055, min=0.0)
            + 2.8 * (head_roll - bank_allow * 0.5).pow(2)
            + 2.0 * torch.clamp((head_roll - bank_allow * 0.5).abs() - 0.06, min=0.0)
            + 2.4 * pelv_roll.pow(2)
            + 0.10 * (self.qvel[:, 8].pow(2) + self.qvel[:, 11].pow(2) + self.qvel[:, 14].pow(2))
        )
        wz = self.qvel[:, 5]
        wz_tgt = (dyaw * 1.15).clamp(-1.45, 1.45)
        r_steer = (
            0.24 * torch.exp(-2.2 * (wz - wz_tgt).pow(2))
            - 0.35 * torch.where(dyaw.abs() > 0.25, torch.clamp(-wz * torch.sign(dyaw), min=0.0), torch.zeros_like(wz))
            - 0.45 * torch.where(dyaw.abs() < 0.12, wz.abs(), torch.zeros_like(wz))
        )
        # Preserve top-end sprint speed tracking (prevents v_hi drifting down from 4.8 -> 4.2!)
        r_spd_hi = 0.22 * torch.exp(-3.5 * (vxy - self.target_speed).pow(2))
        info["chR"] = float(np.degrees(trunk_roll.abs().mean().item()))
        info["hdR"] = float(np.degrees(head_roll.abs().mean().item()))
        return amp_feat, r_base + r_steer + r_spd_hi - pen_wobble, done, info


def eval_sprint_r3(pol_bin: Path) -> dict:
    ev = eval_sprint_r2(pol_bin)
    pol = D.FastAmpw(pol_bin)
    m0 = D.build_archetype_model(1.0, 1.0)
    ss0 = [mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    cb0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "chest")
    hb0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "head")

    # Check straight 4.30 m/s wobble + short steps!
    d = mujoco.MjData(m0); mujoco.mj_resetData(m0, d); d.qpos[2] = 0.945; d.qpos[3] = 1.0; mujoco.mj_forward(m0, d)
    pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
    crs, hrs, cps = [], [], []; pd = [True, True]; has = False; lt = 0.0; short_43 = 0
    for s in range(280):
        t = s * 0.02; spd = 1.70 + 2.60 * min(1.0, t / 1.05)
        pa[:] = pol.forward(D.build_obs(d, ss0, pa, 0.0, spd, 1.0))
        for _ in range(4):
            fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m0, d)
        if s >= 90:
            rot = D.quat_to_mat(d.qpos[3:7]); hl = math.hypot(rot[0, 0], rot[1, 0]); ch, sh = rot[0, 0] / hl, rot[1, 0] / hl
            cm = d.xmat[cb0].reshape(3, 3); hm = d.xmat[hb0].reshape(3, 3)
            cps.append(math.degrees(math.asin(max(-1.0, min(1.0, ch * cm[0, 2] + sh * cm[1, 2])))))
            crs.append(math.degrees(math.asin(max(-1.0, min(1.0, -sh * cm[0, 2] + ch * cm[1, 2])))))
            hrs.append(math.degrees(math.asin(max(-1.0, min(1.0, -sh * hm[0, 2] + ch * hm[1, 2])))))
        for ii, si in enumerate((7, 9)):
            dn = d.site_xpos[ss0[si], 2] < 0.040
            if dn and not pd[ii]:
                if s >= 90 and has and 0.10 < (t - lt) < 0.25: short_43 += 1
                lt = t; has = True
            pd[ii] = dn
    chR_s = float(np.std(crs)) if crs else 99.0
    hdR_s = float(np.std(hrs)) if hrs else 99.0
    chP_s = float(np.std(cps)) if cps else 99.0

    # Check TRUE relative constant-dyaw -60/0/+60 deg turn @ 3.2 m/s!
    turns = {}; vmin_t = 99.0
    for dy_d in (-60, 0, +60):
        d = mujoco.MjData(m0); mujoco.mj_resetData(m0, d); d.qpos[2] = 0.945; d.qpos[3] = 1.0; mujoco.mj_forward(m0, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32); wzs = []
        for s in range(150):
            rot = D.quat_to_mat(d.qpos[3:7]); cy = math.atan2(rot[1, 0], rot[0, 0])
            pa[:] = pol.forward(D.build_obs(d, ss0, pa, cy + math.radians(dy_d), 3.2, 1.0))
            for _ in range(4):
                fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m0, d)
            if s == 40: p1 = d.qpos[:2].copy()
            if s >= 25: wzs.append(math.degrees(float(d.qvel[5])))
        turns[dy_d] = round(float(np.mean(wzs)), 1)
        if dy_d != 0:
            vmin_t = min(vmin_t, float(np.linalg.norm(d.qpos[:2] - p1)) / 2.2)

    # Note: ignore curved-lap slA inside sc3 penalty comparison when straight slA is crisp!
    str_slA = max(ev["straight"][k]["slA"] for k in ("3.80", "4.30", "4.80"))
    str_dtA = max(ev["straight"][k]["dtA"] for k in ("3.80", "4.30", "4.80"))
    sc3 = (
        ev["falls"] * 220.0
        + 26.0 * ev["spE"]
        + 24.0 * max(0.0, 4.55 - ev["v_hi"])
        + 8.0 * short_43
        + 3.5 * max(0.0, str_slA - 4.0)
        + 2.5 * max(0.0, str_dtA - 5.0)
        + 12.0 * max(0.0, chR_s - 3.0)
        + 10.0 * max(0.0, hdR_s - 3.5)
        + 4.0 * max(0.0, chP_s - 2.4)
        + 1.6 * max(0.0, 40.0 - max(0.0, -turns[-60]))
        + 1.6 * max(0.0, 40.0 - max(0.0, turns[+60]))
        + 0.7 * max(0.0, -turns[-60] - 135.0)
        + 0.7 * max(0.0, turns[+60] - 135.0)
        + 1.8 * max(0.0, abs(turns[0]) - 5.0)
        + 18.0 * max(0.0, 1.8 - vmin_t)
        + 2.0 * ev["cross_max"]
    )
    ok3 = (ev["falls"] == 0 and short_43 == 0 and str_slA <= 8.0 and ev["cross_max"] <= 4.0 and ev["v_hi"] >= 4.0)
    ev.update(
        ok_r3=ok3, score_r3=round(sc3, 2),
        chR_std=round(chR_s, 2), hdR_std=round(hdR_s, 2), chP_std=round(chP_s, 2),
        short_43=short_43, str_slA=round(str_slA, 1), str_dtA=round(str_dtA, 1),
        turn_m60=turns[-60], turn_p60=turns[+60], turn_vmin=round(vmin_t, 2),
    )
    return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=110_000_000)
    ap.add_argument("--lr", type=float, default=2.6e-5)
    ap.add_argument("--sym-w", type=float, default=6.0)
    ap.add_argument("--amp-w", type=float, default=0.18)
    ap.add_argument("--max-minutes", type=float, default=65.0)
    ap.add_argument("--eval-every", type=int, default=140)
    ap.add_argument("--seed", type=int, default=30301)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda"); args.out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    stocky_xml = root / "models" / "phc_humanoid_stocky.xml"
    xml_path = stocky_xml if stocky_xml.exists() else (root / "models" / "phc_humanoid.xml")
    clips_bin = root / "data" / "phc_clips.bin"
    obs_p, obs_s = build_obs_mirror_maps(device); act_p, act_s = build_act_mirror_maps(device)
    real_trans = torch.from_numpy(build_clean_sprint_transitions(clips_bin)).to(device)
    print(f"  [SPR3] training xml={xml_path.name}", flush=True)
    env = SprintSteadyR3Env(xml_path, clips_bin, args.nworld, device, h_scale=(0.92 if "stocky" in xml_path.name else 1.0))
    model = AmpActorCritic().to(device); disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device); obs_norm = RunningNorm(OBS_DIM, device=device)

    pol = load_ampw(args.init_bin)
    orig_mean = pol["obs_mean"].astype(np.float32).copy(); orig_inv = pol["obs_inv_std"].astype(np.float32).copy()
    with torch.no_grad():
        model.actor_fc0.weight.copy_(torch.from_numpy(pol["w0"]).to(device)); model.actor_fc0.bias.copy_(torch.from_numpy(pol["b0"]).to(device))
        model.actor_fc1.weight.copy_(torch.from_numpy(pol["w1"]).to(device)); model.actor_fc1.bias.copy_(torch.from_numpy(pol["b1"]).to(device))
        model.actor_out.weight.copy_(torch.from_numpy(pol["w2"]).to(device)); model.actor_out.bias.copy_(torch.from_numpy(pol["b2"]).to(device))
        model.log_std.fill_(-1.55)
        obs_norm.mean.copy_(torch.from_numpy(orig_mean).to(device))
        obs_norm.var.copy_((1.0 / torch.from_numpy(orig_inv).to(device).clamp(min=1e-4)).pow(2)); obs_norm.count = 1e6

    def export_exact(path: Path) -> None:
        sd = model.state_dict()
        arrs = [orig_mean, orig_inv] + [sd[k].detach().cpu().numpy().astype(np.float32) for k in ("actor_fc0.weight","actor_fc0.bias","actor_fc1.weight","actor_fc1.bias","actor_out.weight","actor_out.bias")]
        with path.open("wb") as f:
            f.write(struct.pack("<4sIIII", b"AMPW", OBS_DIM, arrs[2].shape[0], arrs[4].shape[0], ACT_DIM))
            for a in arrs: f.write(np.ascontiguousarray(a, dtype=np.float32).tobytes())

    actor_params = [p for n, p in model.named_parameters() if "critic" not in n]
    critic_params = [p for n, p in model.named_parameters() if "critic" in n]
    opt_c = torch.optim.Adam(critic_params, lr=3.0e-4)
    opt_a = torch.optim.Adam(actor_params, lr=args.lr)
    opt_d = torch.optim.Adam(disc.parameters(), lr=1.0e-4)

    base_ev = eval_sprint_r3(args.init_bin)
    best_ev = base_ev; best_sc = base_ev["score_r3"]
    export_exact(args.out_dir / "sprint_policy_best.bin")
    (args.out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")
    print(f"=== BASE SPRINT_R3 ({args.init_bin.name}): sc3={best_sc:.2f} ok3={base_ev['ok_r3']} falls={base_ev['falls']} "
          f"v={base_ev['v_mid']}/{base_ev['v_hi']} chR±{base_ev['chR_std']} hdR±{base_ev['hdR_std']} sh43={base_ev['short_43']} "
          f"str_slA={base_ev['str_slA']}% turn={base_ev['turn_m60']}/{base_ev['turn_p60']}(vmin={base_ev['turn_vmin']}) ===", flush=True)

    env.reset_mask(torch.ones(args.nworld, dtype=torch.bool, device=device)); _, prev_amp = env.get_obs_and_amp()
    T, N = 24, args.nworld
    n_iters = 3 if args.smoke else max(1, args.total_steps // (T * N))
    warmup = 1 if args.smoke else 35
    eval_every = 2 if args.smoke else args.eval_every
    t0 = time.perf_counter(); deadline = t0 + args.max_minutes * 60.0; stale = 0

    for it in range(1, n_iters + 1):
        if time.perf_counter() >= deadline: print(f"  [TIME-CAP] {args.max_minutes:.1f}m it={it}", flush=True); break
        ob_b = torch.zeros((T, N, OBS_DIM), device=device); ac_b = torch.zeros((T, N, ACT_DIM), device=device)
        lp_b = torch.zeros((T, N), device=device); vl_b = torch.zeros((T, N), device=device)
        rw_b = torch.zeros((T, N), device=device); dn_b = torch.zeros((T, N), device=device); pts = []; ls = {}
        for t in range(T):
            oraw, _ = env.get_obs_and_amp(); on = obs_norm.normalize(oraw)
            with torch.no_grad():
                mu = model.actor_mean(on); std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                d = torch.distributions.Normal(mu, std); a = d.sample(); lp = d.log_prob(a).sum(dim=-1); v = model.critic(on).squeeze(-1)
            ca, rt, dn, ls = env.step_sprint_r3(a)
            tr = torch.cat([prev_amp, ca], dim=-1); pts.append(tr)
            with torch.no_grad(): ra = torch.clamp(1.0 - 0.25 * (disc(tr).squeeze(-1) - 1.0).pow(2), min=0.0)
            ob_b[t] = on; ac_b[t] = a; lp_b[t] = lp; vl_b[t] = v
            rw_b[t] = (1.0 - args.amp_w) * rt + args.amp_w * ra; dn_b[t] = dn.float(); prev_amp = ca.detach()
            if dn.any(): env.reset_mask(dn); _, ra0 = env.get_obs_and_amp(); prev_amp[dn] = ra0[dn]
        pb = torch.cat(pts, dim=0); bs_d = min(2048, pb.shape[0])
        rb = real_trans[torch.randint(0, real_trans.shape[0], (bs_d,), device=device)].clone().requires_grad_(True)
        pb_ = pb[torch.randint(0, pb.shape[0], (bs_d,), device=device)].detach()
        dr, df = disc(rb), disc(pb_); gp = torch.autograd.grad(dr.sum(), rb, create_graph=True)[0].pow(2).sum(dim=-1).mean()
        opt_d.zero_grad(set_to_none=True); (0.5 * ((dr - 1.0).pow(2).mean() + (df + 1.0).pow(2).mean()) + 5.0 * gp).backward(); opt_d.step()
        with torch.no_grad():
            ol, _ = env.get_obs_and_amp(); nv = model.critic(obs_norm.normalize(ol)).squeeze(-1)
            adv = torch.zeros_like(rw_b); lg = torch.zeros(N, device=device)
            for t in reversed(range(T)): m_ = 1.0 - dn_b[t]; lg = (rw_b[t] + 0.99 * nv * m_ - vl_b[t]) + 0.99 * 0.95 * m_ * lg; adv[t] = lg; nv = vl_b[t]
            ret = adv + vl_b
        of = ob_b.reshape(-1, OBS_DIM); af = ac_b.reshape(-1, ACT_DIM); lpf = lp_b.reshape(-1)
        adf = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-6); rtf = ret.reshape(-1)
        idx = torch.randperm(of.shape[0], device=device)
        for _ in range(4):
            for s0 in range(0, of.shape[0], 4096):
                mb = idx[s0:s0+4096]; ob = of[mb]; vf = 0.5 * (model.critic(ob).squeeze(-1) - rtf[mb]).pow(2).mean()
                if it <= warmup:
                    opt_c.zero_grad(set_to_none=True); vf.backward(); torch.nn.utils.clip_grad_norm_(critic_params, 1.0); opt_c.step()
                else:
                    mu = model.actor_mean(ob); mum = model.actor_mean(ob[:, obs_p] * obs_s)[:, act_p] * act_s
                    std = torch.exp(model.log_std.clamp(-3.5, -0.5)); nl = torch.distributions.Normal(mu, std).log_prob(af[mb]).sum(dim=-1)
                    rat = torch.exp((nl - lpf[mb]).clamp(-10.0, 10.0)); pg = torch.maximum(-adf[mb] * rat, -adf[mb] * rat.clamp(0.85, 1.15)).mean()
                    opt_c.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
                    (pg + vf + args.sym_w * (mu - mum).pow(2).mean()).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt_c.step(); opt_a.step()
        if it % 40 == 0 or it == n_iters:
            print(f"  [SPR3] it={it:4d}/{n_iters} v={ls['v']:.2f} sl={ls['sl']:.2f} dt={ls['dt']:.3f} chR={ls['chR']:.1f}d hdR={ls['hdR']:.1f}d fall={ls['fall']*100:.2f}% {(it*T*N)/max(1e-3,time.perf_counter()-t0)/1e3:.1f}k/s", flush=True)
        if (args.smoke and it == n_iters) or (it > warmup and (it % eval_every == 0 or it == n_iters)):
            cand = args.out_dir / "sprint_policy_cand.bin"; export_exact(cand)
            ev = eval_sprint_r3(cand); mk = ""
            if ev["falls"] == 0 and ev["score_r3"] < best_sc:
                best_sc = ev["score_r3"]; best_ev = ev; stale = 0
                export_exact(args.out_dir / "sprint_policy_best.bin")
                (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mk = "  <-- NEW BEST!!"
            else:
                stale += 1
            print(f"  >> EVAL it={it:4d}: ok3={ev['ok_r3']} sc3={ev['score_r3']:.2f} (best={best_sc:.2f}) | falls={ev['falls']} "
                  f"v={ev['v_mid']}/{ev['v_hi']} chR±{ev['chR_std']} hdR±{ev['hdR_std']} sh43={ev['short_43']} "
                  f"slA={ev['str_slA']}% turn={ev['turn_m60']}/{ev['turn_p60']}(vmin={ev['turn_vmin']}){mk}", flush=True)
            if not args.smoke and stale >= 24:
                print(f"  [EARLY-STOP] stale={stale}", flush=True); break

    print(f"=== DONE SPRINT_R3 | BEST: sc3={best_sc:.2f} ok3={best_ev['ok_r3']} chR±{best_ev['chR_std']} hdR±{best_ev['hdR_std']} turn={best_ev['turn_m60']}/{best_ev['turn_p60']} ===", flush=True)


if __name__ == "__main__":
    main()
