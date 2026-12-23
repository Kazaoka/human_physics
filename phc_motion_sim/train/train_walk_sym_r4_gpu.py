"""Symmetric Extended-Knee Natural Walking Trainer r4 (Fixes Phase 1 Crouch-Walk 44d!).

Phase 1 (walk_r3b, C92916E813DA) achieved breakthroughs in symmetry & speed tracking:
  slA: 19.9% -> 5.5% | stA: 26.4% -> 4.1% | eq_rmse: 0.0562 -> 0.0261 | spd_err: 0.424 -> 0.236
BUT introduced crouch-walking (HeelStrikeKn 10.4/31.1 -> 44.1/43.2 deg!).

r4 warm-starts from walk_r3b and adds:
  1. Tall upright posture reward (pz >= 0.90m) — kills crouch-walking!
  2. Strong bilateral extended-knee heel-strike reward & direct penalty above 14 deg!
  3. Late-swing knee extension reward when swing foot reaches forward (>0.16m ahead of pelvis).
  4. Updated selection score penalizing +0.45 * max(0, hs_mean - 14.0) so ONLY tall natural gait wins!
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import time

import mujoco
import numpy as np
import torch
import warp as wp

from audit_biomechanics import rollout_amp
from eval_amp import ACT_SCALE, KEYPOINT_SITES, _quat_to_mat, build_obs, infer_ampw, load_ampw
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, build_real_amp_transitions
from train_amp_gpu import PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_walk_sym_r3_gpu import WalkSymR3Env


class WalkSymR4Env(WalkSymR3Env):
    @torch.no_grad()
    def step_r4(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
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

        ppos = self.qpos[:, 0:3]; pquat = self.qpos[:, 3:7]
        R = quat_to_mat_batch(pquat)
        up_z = R[:, 2, 2]; pz = ppos[:, 2]
        ch, sh = extract_heading_batch(pquat)
        cur_yaw = torch.atan2(sh, ch)
        dyaw = torch.atan2(torch.sin(self.target_yaw - cur_yaw), torch.cos(self.target_yaw - cur_yaw))
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1])

        sp = self.site_xpos[:, self.site_ids, :]
        rf, lf = sp[:, 7, :], sp[:, 9, :]
        r_down = rf[:, 2] < 0.030; l_down = lf[:, 2] < 0.030
        r_strike = r_down & (~self.prev_r_down); l_strike = l_down & (~self.prev_l_down)
        self.prev_r_down = r_down; self.prev_l_down = l_down
        r_knee = self.qpos[:, 7 + 22]; l_knee = self.qpos[:, 7 + 29]

        strike_mask = r_strike | l_strike
        step_bonus = torch.zeros(self.N, device=self.device)
        hs_pen = torch.zeros(self.N, device=self.device)
        walking_m = self.target_speed > 0.35
        if strike_mask.any():
            foot_xy = torch.where(r_strike.unsqueeze(-1), rf[:, 0:2], lf[:, 0:2])
            kn_at_hs = torch.where(r_strike, r_knee, l_knee)
            valid = strike_mask & self.has_strike & walking_m
            if valid.any():
                s_len = torch.hypot(foot_xy[valid, 0] - self.last_strike_pos[valid, 0], foot_xy[valid, 1] - self.last_strike_pos[valid, 1])
                s_dur = (self.sim_time[valid] - self.last_strike_time[valid]).clamp(min=0.05, max=2.0)
                self.last_step_len[valid] = s_len; self.last_step_dur[valid] = s_dur; self.last_hs_knee[valid] = kn_at_hs[valid]
                v_v = self.target_speed[valid].clamp(min=0.40)
                l_tgt = 0.32 + 0.29 * v_v; t_tgt = l_tgt / v_v
                r_slen = torch.exp(-16.0 * (s_len - l_tgt).pow(2))
                r_sdur = torch.exp(-10.0 * (s_dur - t_tgt).pow(2))
                # Hard extended-knee heel strike (target 6-12 deg, strong penalty > 14 deg!)
                r_hs = torch.exp(-32.0 * (kn_at_hs[valid] - 0.10).clamp(min=0.0).pow(2))
                step_bonus[valid] = 0.35 * r_slen + 0.25 * r_sdur + 0.65 * r_hs
                hs_pen[valid] = 0.90 * torch.clamp(kn_at_hs[valid] - 0.22, min=0.0)
            self.last_strike_pos[strike_mask] = foot_xy[strike_mask]
            self.last_strike_time[strike_mask] = self.sim_time[strike_mask]
            self.has_strike[strike_mask] = True

        # Continuous late-swing & initial-contact extended-knee guidance (dense gradient!)
        rf_fwd = (rf[:, 0] - ppos[:, 0]) * ch + (rf[:, 1] - ppos[:, 1]) * sh
        lf_fwd = (lf[:, 0] - ppos[:, 0]) * ch + (lf[:, 1] - ppos[:, 1]) * sh
        r_lead = ((rf_fwd > 0.16) & (rf[:, 2] < 0.16)).float()
        l_lead = ((lf_fwd > 0.16) & (lf[:, 2] < 0.16)).float()
        r_reach_ext = (
            r_lead * torch.exp(-26.0 * (r_knee - 0.10).clamp(min=0.0).pow(2))
            + l_lead * torch.exp(-26.0 * (l_knee - 0.10).clamp(min=0.0).pow(2))
        ) / (r_lead + l_lead + 1.0)
        pen_crouch_lead = 0.35 * (r_lead * torch.clamp(r_knee - 0.24, min=0.0) + l_lead * torch.clamp(l_knee - 0.24, min=0.0))

        # Tall upright posture (kills 44d crouch walk!)
        r_tall = torch.exp(-90.0 * torch.clamp(0.91 - pz, min=0.0).pow(2))
        r_upright = torch.exp(-7.0 * (1.0 - up_z).clamp(min=0.0))

        v_c = self.target_speed.clamp(min=0.40)
        l_tgt_all = 0.32 + 0.29 * v_c; t_tgt_all = l_tgt_all / v_c
        r_stride_cont = torch.where(
            walking_m,
            0.35 * torch.exp(-10.0 * (self.last_step_len - l_tgt_all).pow(2))
            + 0.25 * torch.exp(-6.0 * (self.last_step_dur - t_tgt_all).pow(2))
            + 0.40 * torch.exp(-22.0 * (self.last_hs_knee - 0.10).clamp(min=0.0).pow(2)),
            torch.ones_like(vxy),
        )

        spd_err = (vxy - self.target_speed).abs()
        r_spd = 0.40 * torch.exp(-1.5 * spd_err.pow(2)) + 0.60 * torch.exp(-8.0 * spd_err.pow(2))
        r_dir = 0.50 * torch.exp(-1.2 * dyaw.pow(2)) + 0.50 * torch.exp(-4.5 * dyaw.pow(2))
        cot_inst = pwr_mean / (self.mass_tot * 9.81 * torch.clamp(vxy, min=0.25))
        r_cot = torch.exp(-0.20 * torch.clamp(cot_inst, max=25.0))
        qacc_rms = self.qacc[:, 6:39].pow(2).mean(dim=-1)
        r_calm = torch.exp(-0.00022 * qacc_rms - 6.5 * tau_rate_mean - 1.5 * act_rate_sq)
        neck_y, neck_x = self.qpos[:, 7 + 7], self.qpos[:, 7 + 8]
        r_head = torch.exp(-8.0 * (neck_y.pow(2) + neck_x.pow(2)) - 0.5 * self.qvel[:, 6 + 6:6 + 9].pow(2).mean(dim=-1))
        elb_tgt = -(0.22 + 0.35 * torch.clamp((self.target_speed - 0.6) / 1.4, 0.0, 1.0))
        r_elb = torch.exp(-6.0 * ((self.qpos[:, 7 + 12] - elb_tgt).pow(2) + (self.qpos[:, 7 + 17] - elb_tgt).pow(2)))

        r_task = (
            0.28 * r_spd
            + 0.10 * r_dir
            + 0.22 * r_stride_cont
            + 0.18 * r_tall
            + 0.16 * r_reach_ext
            + 0.08 * r_upright
            + 0.10 * r_cot
            + 0.08 * r_calm
            + 0.05 * r_head
            + 0.03 * r_elb
            + 0.80 * step_bonus
            - hs_pen
            - pen_crouch_lead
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
            pz=float(pz.mean().item()),
            spd_err=float(spd_err.mean().item()),
            cot=float(cot_inst.clamp(max=30.0).mean().item()),
            fall=float(fell.float().mean().item()),
        )


def eval_walk_r4(mjm, mjd, sids, pol_bin: Path) -> dict:
    from train_walk_sym_r3_gpu import eval_walk_full
    ev = eval_walk_full(mjm, mjd, sids, pol_bin)
    if ev.get("ok"):
        hs_mean = 0.5 * (ev["hs_r"] + ev["hs_l"])
        ev["hs_mean"] = round(hs_mean, 1)
        # Heavily penalize crouch-walk (44d -> 0.45 * 30 = +13.5 penalty!)
        ev["score_r4"] = round(ev["score"] + 0.45 * max(0.0, hs_mean - 14.0), 3)
    else:
        ev["hs_mean"] = 99.0; ev["score_r4"] = 999.0
    return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=100_000_000)
    ap.add_argument("--lr", type=float, default=2.8e-5)
    ap.add_argument("--amp-w", type=float, default=0.34)
    ap.add_argument("--sym-w", type=float, default=3.0)
    ap.add_argument("--max-minutes", type=float, default=80.0)
    ap.add_argument("--eval-every", type=int, default=140)
    ap.add_argument("--seed", type=int, default=1401)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda"); args.out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"; clips_bin = root / "data" / "phc_clips.bin"

    obs_p, obs_s = build_obs_mirror_maps(device); act_p, act_s = build_act_mirror_maps(device)
    real_trans = torch.from_numpy(build_real_amp_transitions(clips_bin, 6, 8, clean=True)).to(device)
    env = WalkSymR4Env(xml_path, clips_bin, args.nworld, device)
    model = AmpActorCritic().to(device); disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device)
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
        model.log_std.fill_(-1.60)
        obs_norm.mean.copy_(torch.from_numpy(orig_mean).to(device))
        obs_norm.var.copy_((1.0 / torch.from_numpy(orig_inv).to(device).clamp(min=1e-4)).pow(2))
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

    base_ev = eval_walk_r4(mjm_cpu, mjd_cpu, sids_cpu, args.init_bin)
    best_ev = base_ev; best_score = base_ev["score_r4"]
    export_exact(args.out_dir / "amp_policy_best.bin")
    (args.out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")
    print(f"=== BASELINE R4 ({args.init_bin.name}): score_r4={best_score:.3f} HS={base_ev.get('hs_r')}/{base_ev.get('hs_l')} (mean={base_ev.get('hs_mean')}d) slA={base_ev.get('sl_asym')}% stA={base_ev.get('st_asym')}% eq={base_ev.get('eq_rmse')} ===", flush=True)

    env.reset_mask(torch.ones(args.nworld, dtype=torch.bool, device=device))
    _, prev_amp = env.get_obs_and_amp()
    T, N = 24, args.nworld
    total_iters = 3 if args.smoke else max(1, args.total_steps // (T * N))
    warmup_iters = 1 if args.smoke else 30
    eval_every = 2 if args.smoke else args.eval_every
    t0 = time.perf_counter(); deadline = t0 + args.max_minutes * 60.0; evals_since_best = 0

    for it in range(1, total_iters + 1):
        if time.perf_counter() >= deadline:
            print(f"  [TIME-CAP] Reached {args.max_minutes:.1f} min at it={it}/{total_iters}", flush=True); break
        obs_buf = torch.zeros((T, N, OBS_DIM), device=device); act_buf = torch.zeros((T, N, ACT_DIM), device=device)
        logp_buf = torch.zeros((T, N), device=device); val_buf = torch.zeros((T, N), device=device)
        rew_buf = torch.zeros((T, N), device=device); done_buf = torch.zeros((T, N), device=device)
        pol_trans_list = []; last_stats = {}
        for t in range(T):
            obs_raw, _ = env.get_obs_and_amp(); obs_n = obs_norm.normalize(obs_raw)
            with torch.no_grad():
                mean = model.actor_mean(obs_n); std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                dist = torch.distributions.Normal(mean, std)
                act = dist.sample(); logp = dist.log_prob(act).sum(dim=-1); val = model.critic(obs_n).squeeze(-1)
            cur_amp, r_task, done, stats = env.step_r4(act)
            pol_tr = torch.cat([prev_amp, cur_amp], dim=-1); pol_trans_list.append(pol_tr)
            with torch.no_grad():
                r_amp = torch.clamp(1.0 - 0.25 * (disc(pol_tr).squeeze(-1) - 1.0).pow(2), min=0.0)
            obs_buf[t]=obs_n; act_buf[t]=act; logp_buf[t]=logp; val_buf[t]=val
            rew_buf[t]=(1.0-args.amp_w)*r_task + args.amp_w*r_amp; done_buf[t]=done.float()
            last_stats = stats; prev_amp = cur_amp.detach()
            if done.any():
                env.reset_mask(done); _, ra = env.get_obs_and_amp(); prev_amp[done] = ra[done]

        pb = torch.cat(pol_trans_list, dim=0); bs_d = min(2048, pb.shape[0])
        r_b = real_trans[torch.randint(0, real_trans.shape[0], (bs_d,), device=device)].clone().requires_grad_(True)
        p_b = pb[torch.randint(0, pb.shape[0], (bs_d,), device=device)].detach()
        dr, df = disc(r_b), disc(p_b)
        gp = torch.autograd.grad(dr.sum(), r_b, create_graph=True)[0].pow(2).sum(dim=-1).mean()
        opt_disc.zero_grad(set_to_none=True); (0.5*((dr-1.0).pow(2).mean()+(df+1.0).pow(2).mean())+5.0*gp).backward(); opt_disc.step()

        with torch.no_grad():
            ol, _ = env.get_obs_and_amp(); nv = model.critic(obs_norm.normalize(ol)).squeeze(-1)
            adv_buf = torch.zeros_like(rew_buf); lg = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                m_ = 1.0 - done_buf[t]; lg = (rew_buf[t] + 0.99*nv*m_ - val_buf[t]) + 0.99*0.95*m_*lg
                adv_buf[t] = lg; nv = val_buf[t]
            ret_buf = adv_buf + val_buf

        obs_f = obs_buf.reshape(-1, OBS_DIM); act_f = act_buf.reshape(-1, ACT_DIM)
        logp_f = logp_buf.reshape(-1); adv_f = (adv_buf.reshape(-1) - adv_buf.mean()) / (adv_buf.std() + 1e-6); ret_f = ret_buf.reshape(-1)
        idx_all = torch.randperm(obs_f.shape[0], device=device)
        for _ in range(4):
            for s0 in range(0, obs_f.shape[0], 4096):
                mb = idx_all[s0:s0+4096]; ob = obs_f[mb]
                vf = 0.5 * (model.critic(ob).squeeze(-1) - ret_f[mb]).pow(2).mean()
                if it <= warmup_iters:
                    opt_critic.zero_grad(set_to_none=True); vf.backward(); torch.nn.utils.clip_grad_norm_(critic_params, 1.0); opt_critic.step()
                else:
                    mu = model.actor_mean(ob); mu_m = model.actor_mean(ob[:, obs_p] * obs_s)[:, act_p] * act_s
                    std = torch.exp(model.log_std.clamp(-3.5, -0.5)); nl = torch.distributions.Normal(mu, std).log_prob(act_f[mb]).sum(dim=-1)
                    ratio = torch.exp((nl - logp_f[mb]).clamp(-10.0, 10.0))
                    pg = torch.maximum(-adv_f[mb]*ratio, -adv_f[mb]*ratio.clamp(0.85, 1.15)).mean()
                    opt_critic.zero_grad(set_to_none=True); opt_actor.zero_grad(set_to_none=True)
                    (pg + vf + args.sym_w * (mu - mu_m).pow(2).mean()).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt_critic.step(); opt_actor.step()

        if it % 40 == 0 or it == total_iters:
            sps = (it * T * N) / max(1e-3, time.perf_counter() - t0)
            print(f"  [WALK-R4] it={it:4d}/{total_iters} ({it*T*N/1e6:5.1f}M) pz={last_stats['pz']:.3f} HS={last_stats['hs_kn_deg']:.1f}d err={last_stats['spd_err']:.2f} cot={last_stats['cot']:.1f} {sps/1e3:.1f}k/s", flush=True)

        if (args.smoke and it == total_iters) or (it > warmup_iters and (it % eval_every == 0 or it == total_iters)):
            cand = args.out_dir / "amp_policy_cand.bin"; export_exact(cand)
            ev = eval_walk_r4(mjm_cpu, mjd_cpu, sids_cpu, cand); mark = ""
            if ev["ok"] and ev["score_r4"] < best_score:
                best_score = ev["score_r4"]; best_ev = ev; evals_since_best = 0
                export_exact(args.out_dir / "amp_policy_best.bin")
                (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mark = "  <-- NEW BEST!!"
            else:
                evals_since_best += 1
            print(f"  >> EVAL it={it:4d}: ok={ev['ok']} scR4={ev['score_r4']:.3f} (best={best_score:.3f}) | HS={ev.get('hs_r')}/{ev.get('hs_l')}(m={ev.get('hs_mean')}d) slA={ev.get('sl_asym')}% stA={ev.get('st_asym')}% eq={ev.get('eq_rmse')} qa={ev.get('qacc')} cot={ev.get('cot')} spE={ev.get('spd_err')}{mark}", flush=True)
            if not args.smoke and evals_since_best >= 14:
                print(f"  [EARLY-STOP] No improvement for {evals_since_best} evals.", flush=True); break

    print(f"=== DONE R4 | BEST: {best_ev} ===", flush=True)


if __name__ == "__main__":
    main()
