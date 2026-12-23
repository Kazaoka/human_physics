"""Symmetric, Accurate-Speed, Energy-Efficient Human Walking Trainer r3 (149D AMPW, GPU Warp).

Warm-starts from natural_walk_r2 (amp_policy.bin) and targets its EXACT measured defects:
  - HeelStrikeKn(R/L) = 10.4d / 31.1d (diff = 20.7d!) -> target < 10d
  - StepLenAsym       = 19.9%                         -> target < 8%
  - StepTimeAsym      = 26.4%                         -> target < 8%
  - EqRMSE            = 0.0562                        -> target < 0.028
  - qacc              = 114.6 (CMU 33.4)              -> lower via RFD/jerk & calm reward
  - CoT               = 16.02 (human 3.5-5.5)         -> lower via mechanical power economy
  - Speed tracking: cmd=0.0->0.88, 0.90->1.31, 1.40->1.67 m/s -> full 0.0..1.65 m/s band!

Uses:
  1. Strong exact L/R sagittal mirror-equivariance loss inside PPO (sym_w = 2.5 .. 4.0)
  2. Real CMU walking AMP Discriminator (clips 6, 7, 8 + mirrors)
  3. Grieve/Inman stride law + bilateral heel-strike extended knee (<12 deg)
  4. Speed-adaptive relaxed elbows + VOR/VCR head stabilization + metabolic CoT economy
  5. Live CPU audit gate (audit_biomechanics Walk 1.4 + PHYSHUMAN speed sweep 0.0..1.8 m/s)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import time

import mujoco
import numpy as np
import torch
import warp as wp

from audit_biomechanics import rollout_amp
from eval_amp import ACT_SCALE, KEYPOINT_SITES, _quat_to_mat, build_obs, infer_ampw, load_ampw
from train_amp import (
    ACT_DIM,
    AMP_DIM,
    OBS_DIM,
    AmpActorCritic,
    AmpDiscriminator,
    RunningNorm,
    build_real_amp_transitions,
)
from train_amp_gpu import PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_natural_walk_amp_gpu import NaturalWalkAmpEnv


class WalkSymR3Env(NaturalWalkAmpEnv):
    """Full-band symmetric human walking env (0.0..1.65 m/s + calm slow walking + turns)."""

    def __init__(self, xml_path: Path, clips_bin: Path, nworld: int, device: torch.device) -> None:
        super().__init__(xml_path, clips_bin, nworld, device)
        mr = mujoco.MjModel.from_xml_path(str(xml_path))
        self.prev_tau = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.mass_tot = float(np.sum(mr.body_mass[1:]))

    @torch.no_grad()
    def _sample_goals(self, idx: torch.Tensor, initial: bool = False) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        cyaw = torch.atan2(sh, ch)
        u = torch.rand(k, device=self.device)
        spd = torch.empty(k, device=self.device)
        # 12% slow-decel/pause (0.0-0.55), 38% calm stroll (0.55-0.95), 35% normal walk (0.95-1.45), 15% brisk (1.45-1.85)
        m0 = u < 0.12
        m1 = (u >= 0.12) & (u < 0.50)
        m2 = (u >= 0.50) & (u < 0.85)
        m3 = u >= 0.85
        if m0.any():
            spd[m0] = 0.0 + 0.55 * torch.rand(int(m0.sum()), device=self.device)
        if m1.any():
            spd[m1] = 0.55 + 0.40 * torch.rand(int(m1.sum()), device=self.device)
        if m2.any():
            spd[m2] = 0.95 + 0.50 * torch.rand(int(m2.sum()), device=self.device)
        if m3.any():
            spd[m3] = 1.45 + 0.40 * torch.rand(int(m3.sum()), device=self.device)

        yaw_off = torch.where(
            torch.rand(k, device=self.device) < 0.78,
            torch.rand(k, device=self.device) * 0.50 - 0.25,
            torch.rand(k, device=self.device) * 2.10 - 1.05,
        )
        self.target_speed[idx] = spd
        self.target_yaw[idx] = cyaw + yaw_off
        self.steps_to_retarget[idx] = torch.randint(120, 240, (k,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() > 0 and hasattr(self, "prev_tau"):
            self.prev_tau[idx] = 0.0

    @torch.no_grad()
    def step_r3(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        act = torch.clamp(actions, -1.0, 1.0)
        act_rate_sq = (act - self.prev_act).pow(2).mean(dim=-1)
        self.prev_act = act.clone()
        self.sim_time += 0.02

        pwr_acc = torch.zeros(self.N, device=self.device)
        tau_rate_acc = torch.zeros(self.N, device=self.device)
        for _ in range(PHYSICS_SUBSTEPS):
            self.filt_act.add_(0.125 * (act - self.filt_act))
            self.ctrl.copy_(self.filt_act * self.act_scale)
            wp.capture_launch(self.step_graph)
            tau = self.act_force
            pwr_acc += (tau * self.qvel[:, 6:39]).abs().sum(dim=-1)
            tau_rate_acc += ((tau - self.prev_tau) / self.max_force.unsqueeze(0)).pow(2).mean(dim=-1)
            self.prev_tau.copy_(tau)
        pwr_mean = pwr_acc * (1.0 / PHYSICS_SUBSTEPS)
        tau_rate_mean = tau_rate_acc * (1.0 / PHYSICS_SUBSTEPS)

        ppos = self.qpos[:, 0:3]
        pquat = self.qpos[:, 3:7]
        R = quat_to_mat_batch(pquat)
        up_z = R[:, 2, 2]
        pz = ppos[:, 2]

        ch, sh = extract_heading_batch(pquat)
        cur_yaw = torch.atan2(sh, ch)
        dyaw = torch.atan2(torch.sin(self.target_yaw - cur_yaw), torch.cos(self.target_yaw - cur_yaw))
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1])

        sp = self.site_xpos[:, self.site_ids, :]
        rf, lf = sp[:, 7, :], sp[:, 9, :]
        r_down = rf[:, 2] < 0.030
        l_down = lf[:, 2] < 0.030
        r_strike = r_down & (~self.prev_r_down)
        l_strike = l_down & (~self.prev_l_down)
        self.prev_r_down = r_down
        self.prev_l_down = l_down

        r_knee = self.qpos[:, 7 + 22]
        l_knee = self.qpos[:, 7 + 29]
        strike_mask = r_strike | l_strike
        step_bonus = torch.zeros(self.N, device=self.device)
        walking_m = self.target_speed > 0.35
        if strike_mask.any():
            foot_xy = torch.where(r_strike.unsqueeze(-1), rf[:, 0:2], lf[:, 0:2])
            kn_at_hs = torch.where(r_strike, r_knee, l_knee)
            valid = strike_mask & self.has_strike & walking_m
            if valid.any():
                s_len = torch.hypot(
                    foot_xy[valid, 0] - self.last_strike_pos[valid, 0],
                    foot_xy[valid, 1] - self.last_strike_pos[valid, 1],
                )
                s_dur = (self.sim_time[valid] - self.last_strike_time[valid]).clamp(min=0.05, max=2.0)
                self.last_step_len[valid] = s_len
                self.last_step_dur[valid] = s_dur
                self.last_hs_knee[valid] = kn_at_hs[valid]

                v_v = self.target_speed[valid].clamp(min=0.40)
                l_tgt = 0.32 + 0.29 * v_v
                t_tgt = l_tgt / v_v
                r_slen = torch.exp(-16.0 * (s_len - l_tgt).pow(2))
                r_sdur = torch.exp(-10.0 * (s_dur - t_tgt).pow(2))
                # Bilateral extended-knee heel strike (target 6-12 deg!)
                r_hs = torch.exp(-20.0 * (kn_at_hs[valid] - 0.10).clamp(min=0.0).pow(2))
                step_bonus[valid] = 0.40 * r_slen + 0.30 * r_sdur + 0.30 * r_hs

            self.last_strike_pos[strike_mask] = foot_xy[strike_mask]
            self.last_strike_time[strike_mask] = self.sim_time[strike_mask]
            self.has_strike[strike_mask] = True

        v_c = self.target_speed.clamp(min=0.40)
        l_tgt_all = 0.32 + 0.29 * v_c
        t_tgt_all = l_tgt_all / v_c
        r_stride_cont = torch.where(
            walking_m,
            0.45 * torch.exp(-10.0 * (self.last_step_len - l_tgt_all).pow(2))
            + 0.30 * torch.exp(-6.0 * (self.last_step_dur - t_tgt_all).pow(2))
            + 0.25 * torch.exp(-16.0 * (self.last_hs_knee - 0.10).clamp(min=0.0).pow(2)),
            torch.ones_like(vxy),
        )

        # Tight speed tracking (fixes cmd=0.0->0.88 & cmd=0.90->1.31!)
        spd_err = (vxy - self.target_speed).abs()
        r_spd = 0.40 * torch.exp(-1.5 * spd_err.pow(2)) + 0.60 * torch.exp(-8.0 * spd_err.pow(2))
        r_dir = 0.50 * torch.exp(-1.2 * dyaw.pow(2)) + 0.50 * torch.exp(-4.5 * dyaw.pow(2))
        r_upright = torch.exp(-6.0 * (1.0 - up_z).clamp(min=0.0))

        # Energy efficiency (CoT + cubic fatigue + RFD smoothness -> fixes CoT=16.0 & qacc=114.6!)
        cot_inst = pwr_mean / (self.mass_tot * 9.81 * torch.clamp(vxy, min=0.25))
        r_cot = torch.exp(-0.18 * torch.clamp(cot_inst, max=25.0))
        qacc_rms = self.qacc[:, 6:39].pow(2).mean(dim=-1)
        r_calm = torch.exp(-0.00018 * qacc_rms - 6.0 * tau_rate_mean - 1.5 * act_rate_sq)

        # Head/gaze VOR/VCR calm + speed-adaptive elbow bend (~15 deg slow, flexing smoothly at higher speed)
        neck_y, neck_x = self.qpos[:, 7 + 7], self.qpos[:, 7 + 8]
        neck_vel = self.qvel[:, 6 + 6:6 + 9].pow(2).mean(dim=-1)
        r_head = torch.exp(-8.0 * (neck_y.pow(2) + neck_x.pow(2)) - 0.5 * neck_vel)
        elb_tgt = -(0.22 + 0.35 * torch.clamp((self.target_speed - 0.6) / 1.4, 0.0, 1.0))
        r_elb = torch.exp(-6.0 * ((self.qpos[:, 7 + 12] - elb_tgt).pow(2) + (self.qpos[:, 7 + 17] - elb_tgt).pow(2)))

        r_task = (
            0.34 * r_spd
            + 0.12 * r_dir
            + 0.20 * r_stride_cont
            + 0.08 * r_upright
            + 0.10 * r_cot
            + 0.08 * r_calm
            + 0.05 * r_head
            + 0.03 * r_elb
            + 0.70 * step_bonus
        )

        self.steps_to_retarget -= 1
        rt_mask = self.steps_to_retarget <= 0
        if rt_mask.any():
            self._sample_goals(torch.nonzero(rt_mask, as_tuple=False).squeeze(-1), initial=False)

        self.ep_steps += 1
        fell = (up_z < 0.45) | (pz < 0.50) | (~torch.isfinite(pz))
        r_task = r_task - 1.8 * fell.float()
        done = fell | (self.ep_steps >= 450)
        _, amp_feat = self.get_obs_and_amp()
        return amp_feat, r_task, done, dict(
            step_len=float(self.last_step_len.mean().item()),
            hs_kn_deg=float(np.degrees(self.last_hs_knee.mean().item())),
            spd_err=float(spd_err.mean().item()),
            cot=float(cot_inst.clamp(max=30.0).mean().item()),
            fall=float(fell.float().mean().item()),
        )


def eval_walk_full(mjm: mujoco.MjModel, mjd: mujoco.MjData, sids: list[int], pol_bin: Path) -> dict:
    pol = load_ampw(pol_bin)
    fell_14, m14 = rollout_amp(mjm, mjd, sids, pol, 1.4)
    # App speed sweep matching PHYSHUMAN speeds (0.0, 0.55, 0.75, 0.90, 1.20, 1.50, 1.80)
    spd_errs = []
    sweep_falls = 0
    sweep = {}
    for cmd in (0.0, 0.55, 0.75, 0.90, 1.20, 1.50, 1.80):
        mujoco.mj_resetData(mjm, mjd)
        mjd.qpos[2] = 0.925
        mjd.qpos[3] = 1.0
        mjd.qvel[0] = min(0.7, cmd)
        mujoco.mj_forward(mjm, mjd)
        pa = np.zeros(ACT_DIM, dtype=np.float32)
        fa = np.zeros(ACT_DIM, dtype=np.float32)
        vs = []
        fell = False
        for st in range(300):
            obs = build_obs(mjd, sids, pa, 1.0, 1.0, 1.0, 0.0, cmd)
            pa[:] = np.clip(infer_ampw(pol, obs), -1.0, 1.0)
            for _ in range(4):
                fa += 0.125 * (pa - fa)
                mjd.ctrl[:] = fa * ACT_SCALE
                mujoco.mj_step(mjm, mjd)
            if mjd.qpos[2] < 0.48 or _quat_to_mat(mjd.qpos[3:7])[2, 2] < 0.45:
                fell = True
                break
            if st >= 100:
                vs.append(float(np.hypot(mjd.qvel[0], mjd.qvel[1])))
        if fell:
            sweep_falls += 1
        mv = float(np.mean(vs)) if vs else 9.9
        sweep[f"{cmd:.2f}"] = round(mv, 2)
        spd_errs.append(abs(mv - cmd))

    if fell_14:
        return dict(ok=False, fell_14=True, sweep_falls=sweep_falls, score=999.0, sweep=sweep)

    sl_asym = float(m14["step_len_asym"])
    st_asym = float(m14["step_time_asym"])
    hs_diff = float(m14["ic_knee_diff"])
    eq_rmse = float(m14.get("eq_rmse", 0.05))
    qacc = float(m14["qacc"])
    cot = float(m14.get("cot", 16.0))
    spd_err = float(np.mean(spd_errs))
    score = (
        0.18 * sl_asym
        + 0.16 * st_asym
        + 0.20 * hs_diff
        + 120.0 * eq_rmse
        + 0.04 * qacc
        + 0.35 * cot
        + 5.0 * spd_err
        + 25.0 * sweep_falls
    )
    return dict(
        ok=(not fell_14 and sweep_falls == 0),
        fell_14=False,
        sweep_falls=sweep_falls,
        sl_asym=round(sl_asym, 1),
        st_asym=round(st_asym, 1),
        hs_r=round(float(m14["ic_knee_r"]), 1),
        hs_l=round(float(m14["ic_knee_l"]), 1),
        hs_diff=round(hs_diff, 1),
        eq_rmse=round(eq_rmse, 4),
        qacc=round(qacc, 1),
        cot=round(cot, 2),
        spd_err=round(spd_err, 3),
        sweep=sweep,
        score=round(score, 3),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=80_000_000)
    ap.add_argument("--rollout-steps", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3.2e-5)
    ap.add_argument("--amp-w", type=float, default=0.30)
    ap.add_argument("--sym-w", type=float, default=2.8)
    ap.add_argument("--max-minutes", type=float, default=105.0)
    ap.add_argument("--eval-every", type=int, default=140)
    ap.add_argument("--seed", type=int, default=1203)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"
    clips_bin = root / "data" / "phc_clips.bin"

    obs_p, obs_s = build_obs_mirror_maps(device)
    act_p, act_s = build_act_mirror_maps(device)
    real_trans = torch.from_numpy(build_real_amp_transitions(clips_bin, 6, 8, clean=True)).to(device)

    env = WalkSymR3Env(xml_path, clips_bin, args.nworld, device)
    model = AmpActorCritic().to(device)
    disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device)
    obs_norm = RunningNorm(OBS_DIM, device=device)

    pol = load_ampw(args.init_bin)
    orig_mean = pol["obs_mean"].astype(np.float32).copy()
    orig_inv = pol["obs_inv_std"].astype(np.float32).copy()
    with torch.no_grad():
        model.actor_fc0.weight.copy_(torch.from_numpy(pol["w0"]).to(device))
        model.actor_fc0.bias.copy_(torch.from_numpy(pol["b0"]).to(device))
        model.actor_fc1.weight.copy_(torch.from_numpy(pol["w1"]).to(device))
        model.actor_fc1.bias.copy_(torch.from_numpy(pol["b1"]).to(device))
        model.actor_out.weight.copy_(torch.from_numpy(pol["w2"]).to(device))
        model.actor_out.bias.copy_(torch.from_numpy(pol["b2"]).to(device))
        model.log_std.fill_(-1.65)
        obs_norm.mean.copy_(torch.from_numpy(orig_mean).to(device))
        inv = torch.from_numpy(orig_inv).to(device).clamp(min=1e-4)
        obs_norm.var.copy_((1.0 / inv).pow(2))
        obs_norm.count = 1e6

    def export_exact(path: Path) -> None:
        sd = model.state_dict()
        w0 = sd["actor_fc0.weight"].detach().cpu().numpy().astype(np.float32)
        b0 = sd["actor_fc0.bias"].detach().cpu().numpy().astype(np.float32)
        w1 = sd["actor_fc1.weight"].detach().cpu().numpy().astype(np.float32)
        b1 = sd["actor_fc1.bias"].detach().cpu().numpy().astype(np.float32)
        w2 = sd["actor_out.weight"].detach().cpu().numpy().astype(np.float32)
        b2 = sd["actor_out.bias"].detach().cpu().numpy().astype(np.float32)
        header = struct.pack("<4sIIII", b"AMPW", OBS_DIM, w0.shape[0], w1.shape[0], ACT_DIM)
        with path.open("wb") as f:
            f.write(header)
            for arr in (orig_mean, orig_inv, w0, b0, w1, b1, w2, b2):
                f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    actor_params = [p for n, p in model.named_parameters() if "critic" not in n]
    critic_params = [p for n, p in model.named_parameters() if "critic" in n]
    opt_critic = torch.optim.Adam(critic_params, lr=3.0e-4)
    opt_actor = torch.optim.Adam(actor_params, lr=args.lr)
    opt_disc = torch.optim.Adam(disc.parameters(), lr=1.2e-4)

    mjm_cpu = mujoco.MjModel.from_xml_path(str(xml_path))
    mjd_cpu = mujoco.MjData(mjm_cpu)
    sids_cpu = [mujoco.mj_name2id(mjm_cpu, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]

    base_ev = eval_walk_full(mjm_cpu, mjd_cpu, sids_cpu, args.init_bin)
    best_ev = base_ev
    best_score = base_ev["score"]
    export_exact(args.out_dir / "amp_policy_best.bin")
    (args.out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")
    print(f"=== BASELINE ({args.init_bin.name}): {base_ev} ===", flush=True)

    env.reset_mask(torch.ones(args.nworld, dtype=torch.bool, device=device))
    _, prev_amp = env.get_obs_and_amp()
    T, N = args.rollout_steps, args.nworld
    total_iters = 3 if args.smoke else max(1, args.total_steps // (T * N))
    warmup_iters = 1 if args.smoke else 35
    eval_every = 2 if args.smoke else args.eval_every
    t0 = time.perf_counter()
    deadline = t0 + args.max_minutes * 60.0
    evals_since_best = 0

    for it in range(1, total_iters + 1):
        if time.perf_counter() >= deadline:
            print(f"  [TIME-CAP] Reached {args.max_minutes:.1f} min at it={it}/{total_iters}", flush=True)
            break
        obs_buf = torch.zeros((T, N, OBS_DIM), device=device)
        act_buf = torch.zeros((T, N, ACT_DIM), device=device)
        logp_buf = torch.zeros((T, N), device=device)
        val_buf = torch.zeros((T, N), device=device)
        rew_buf = torch.zeros((T, N), device=device)
        done_buf = torch.zeros((T, N), device=device)
        pol_trans_list = []
        last_stats = {}

        for t in range(T):
            obs_raw, _ = env.get_obs_and_amp()
            obs_n = obs_norm.normalize(obs_raw)
            with torch.no_grad():
                mean = model.actor_mean(obs_n)
                std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                dist = torch.distributions.Normal(mean, std)
                act = dist.sample()
                logp = dist.log_prob(act).sum(dim=-1)
                val = model.critic(obs_n).squeeze(-1)

            cur_amp, r_task, done, stats = env.step_r3(act)
            pol_tr = torch.cat([prev_amp, cur_amp], dim=-1)
            pol_trans_list.append(pol_tr)
            with torch.no_grad():
                d_score = disc(pol_tr).squeeze(-1)
                r_amp = torch.clamp(1.0 - 0.25 * (d_score - 1.0).pow(2), min=0.0)
            rew = (1.0 - args.amp_w) * r_task + args.amp_w * r_amp
            last_stats = stats
            obs_buf[t] = obs_n; act_buf[t] = act; logp_buf[t] = logp
            val_buf[t] = val; rew_buf[t] = rew; done_buf[t] = done.float()
            prev_amp = cur_amp.detach()
            if done.any():
                env.reset_mask(done)
                _, reset_amp = env.get_obs_and_amp()
                prev_amp[done] = reset_amp[done]

        pol_batch = torch.cat(pol_trans_list, dim=0)
        bs_d = min(2048, pol_batch.shape[0])
        idx_d = torch.randint(0, pol_batch.shape[0], (bs_d,), device=device)
        idx_r = torch.randint(0, real_trans.shape[0], (bs_d,), device=device)
        r_b = real_trans[idx_r].clone().requires_grad_(True)
        p_b = pol_batch[idx_d].detach()
        d_real = disc(r_b); d_fake = disc(p_b)
        grad_r = torch.autograd.grad(d_real.sum(), r_b, create_graph=True)[0]
        d_loss = 0.5 * ((d_real - 1.0).pow(2).mean() + (d_fake + 1.0).pow(2).mean()) + 5.0 * grad_r.pow(2).sum(dim=-1).mean()
        opt_disc.zero_grad(set_to_none=True); d_loss.backward(); opt_disc.step()

        with torch.no_grad():
            obs_last, _ = env.get_obs_and_amp()
            next_val = model.critic(obs_norm.normalize(obs_last)).squeeze(-1)
            adv_buf = torch.zeros_like(rew_buf); last_gae = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                mask = 1.0 - done_buf[t]
                delta = rew_buf[t] + 0.99 * next_val * mask - val_buf[t]
                last_gae = delta + 0.99 * 0.95 * mask * last_gae
                adv_buf[t] = last_gae; next_val = val_buf[t]
            ret_buf = adv_buf + val_buf

        obs_f = obs_buf.reshape(-1, OBS_DIM); act_f = act_buf.reshape(-1, ACT_DIM)
        logp_f = logp_buf.reshape(-1); adv_f = adv_buf.reshape(-1)
        adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-6); ret_f = ret_buf.reshape(-1)
        idx_all = torch.randperm(obs_f.shape[0], device=device)
        for _ in range(4):
            for start in range(0, obs_f.shape[0], 4096):
                mb = idx_all[start : start + 4096]; ob = obs_f[mb]
                vf_loss = 0.5 * (model.critic(ob).squeeze(-1) - ret_f[mb]).pow(2).mean()
                if it <= warmup_iters:
                    opt_critic.zero_grad(set_to_none=True); vf_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic_params, 1.0); opt_critic.step()
                else:
                    mu = model.actor_mean(ob)
                    mu_m = model.actor_mean(ob[:, obs_p] * obs_s)[:, act_p] * act_s
                    sym_loss = (mu - mu_m).pow(2).mean()
                    std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                    dist = torch.distributions.Normal(mu, std)
                    new_lp = dist.log_prob(act_f[mb]).sum(dim=-1)
                    ratio = torch.exp((new_lp - logp_f[mb]).clamp(-10.0, 10.0))
                    pg_loss = torch.maximum(-adv_f[mb] * ratio, -adv_f[mb] * ratio.clamp(0.85, 1.15)).mean()
                    loss = pg_loss + vf_loss + args.sym_w * sym_loss
                    opt_critic.zero_grad(set_to_none=True); opt_actor.zero_grad(set_to_none=True)
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_critic.step(); opt_actor.step()

        if it % 40 == 0 or it == total_iters:
            sps = (it * T * N) / max(1e-3, time.perf_counter() - t0)
            print(f"  [WALK-R3] it={it:4d}/{total_iters} ({it*T*N/1e6:5.1f}M) err={last_stats['spd_err']:.2f} HS={last_stats['hs_kn_deg']:.1f}d cot={last_stats['cot']:.1f} fall={last_stats['fall']*100:.2f}% {sps/1e3:.1f}k/s", flush=True)

        if (args.smoke and it == total_iters) or (it > warmup_iters and (it % eval_every == 0 or it == total_iters)):
            cand = args.out_dir / "amp_policy_cand.bin"
            export_exact(cand)
            ev = eval_walk_full(mjm_cpu, mjd_cpu, sids_cpu, cand)
            mark = ""
            if ev["ok"] and ev["score"] < best_score:
                best_score = ev["score"]
                best_ev = ev
                evals_since_best = 0
                export_exact(args.out_dir / "amp_policy_best.bin")
                (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mark = "  <-- NEW BEST!!"
            else:
                evals_since_best += 1
            print(f"  >> EVAL it={it:4d}: ok={ev['ok']} score={ev['score']:.3f} (best={best_score:.3f}) | slA={ev.get('sl_asym')}% stA={ev.get('st_asym')}% HS={ev.get('hs_r')}/{ev.get('hs_l')}({ev.get('hs_diff')}d) eq={ev.get('eq_rmse')} qa={ev.get('qacc')} cot={ev.get('cot')} spErr={ev.get('spd_err')}{mark}", flush=True)
            if not args.smoke and evals_since_best >= 10:
                print(f"  [EARLY-STOP] No improvement for {evals_since_best} evals.", flush=True)
                break

    print(f"=== DONE | BEST: {best_ev} -> {args.out_dir / 'amp_policy_best.bin'} ===", flush=True)


if __name__ == "__main__":
    main()
