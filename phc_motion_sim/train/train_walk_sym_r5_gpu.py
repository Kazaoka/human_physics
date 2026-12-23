"""Symmetric Soft-Knee (5-13d) Speed-Accurate Walking Polish r5 (Warm-starts walk_r4!).

Fixes the two remaining items on walk_r4b (6F8A67DE44F6):
  - HeelStrikeKn = -1.6 / -3.5 deg (hyperextended past 0!) -> target +5..+12 deg!
  - spd_err = 0.41 (cmd=0.0->0.68, 0.55->1.12, 0.90->1.36) -> target <= 0.25!
Keeps:
  - slA ~ 3-5%, stA ~ 3-5%, eq_rmse <= 0.025, qacc < 90, CoT < 12!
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

from eval_amp import KEYPOINT_SITES, load_ampw
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, build_real_amp_transitions
from train_amp_gpu import PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_walk_sym_r3_gpu import WalkSymR3Env, eval_walk_full


class WalkSymR5Env(WalkSymR3Env):
    @torch.no_grad()
    def step_r5(self, actions: torch.Tensor):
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
        pwr_mean = pwr_acc * (1.0 / PHYSICS_SUBSTEPS); tau_rate_mean = tau_rate_acc * (1.0 / PHYSICS_SUBSTEPS)
        ppos = self.qpos[:, 0:3]; pquat = self.qpos[:, 3:7]; R = quat_to_mat_batch(pquat)
        up_z = R[:, 2, 2]; pz = ppos[:, 2]
        ch, sh = extract_heading_batch(pquat); cur_yaw = torch.atan2(sh, ch)
        dyaw = torch.atan2(torch.sin(self.target_yaw - cur_yaw), torch.cos(self.target_yaw - cur_yaw))
        vxy = torch.hypot(self.qvel[:, 0], self.qvel[:, 1])

        sp = self.site_xpos[:, self.site_ids, :]; rf, lf = sp[:, 7, :], sp[:, 9, :]
        r_down = rf[:, 2] < 0.030; l_down = lf[:, 2] < 0.030
        r_strike = r_down & (~self.prev_r_down); l_strike = l_down & (~self.prev_l_down)
        self.prev_r_down = r_down; self.prev_l_down = l_down
        r_knee = self.qpos[:, 7 + 22]; l_knee = self.qpos[:, 7 + 29]

        # Anti-hyperextension band: target soft-extended knee at heel strike = +0.14 rad (+8 deg)!
        strike_mask = r_strike | l_strike; step_bonus = torch.zeros(self.N, device=self.device); hs_pen = torch.zeros(self.N, device=self.device)
        walking_m = self.target_speed > 0.35
        if strike_mask.any():
            foot_xy = torch.where(r_strike.unsqueeze(-1), rf[:, 0:2], lf[:, 0:2])
            kn_hs = torch.where(r_strike, r_knee, l_knee)
            valid = strike_mask & self.has_strike & walking_m
            if valid.any():
                s_len = torch.hypot(foot_xy[valid, 0] - self.last_strike_pos[valid, 0], foot_xy[valid, 1] - self.last_strike_pos[valid, 1])
                s_dur = (self.sim_time[valid] - self.last_strike_time[valid]).clamp(min=0.05, max=2.0)
                self.last_step_len[valid] = s_len; self.last_step_dur[valid] = s_dur; self.last_hs_knee[valid] = kn_hs[valid]
                vv = self.target_speed[valid].clamp(min=0.40); lt = 0.32 + 0.29 * vv; tt = lt / vv
                # Symmetric band around +8 deg (0.14 rad): penalizes BOTH hyperextension (<+3d) AND crouch (>+15d)!
                r_hs = torch.exp(-45.0 * (kn_hs[valid] - 0.14).pow(2))
                step_bonus[valid] = 0.35 * torch.exp(-16.0 * (s_len - lt).pow(2)) + 0.25 * torch.exp(-10.0 * (s_dur - tt).pow(2)) + 0.65 * r_hs
                hs_pen[valid] = 0.85 * (torch.clamp(0.06 - kn_hs[valid], min=0.0) + torch.clamp(kn_hs[valid] - 0.24, min=0.0))
            self.last_strike_pos[strike_mask] = foot_xy[strike_mask]; self.last_strike_time[strike_mask] = self.sim_time[strike_mask]; self.has_strike[strike_mask] = True

        # Continuous soft-extended guard (keeps knees in [0.06..0.24] during late swing, zero hyperextension!)
        rf_fwd = (rf[:, 0] - ppos[:, 0]) * ch + (rf[:, 1] - ppos[:, 1]) * sh
        lf_fwd = (lf[:, 0] - ppos[:, 0]) * ch + (lf[:, 1] - ppos[:, 1]) * sh
        r_lead = ((rf_fwd > 0.16) & (rf[:, 2] < 0.16)).float(); l_lead = ((lf_fwd > 0.16) & (lf[:, 2] < 0.16)).float()
        r_reach = (r_lead * torch.exp(-32.0 * (r_knee - 0.14).pow(2)) + l_lead * torch.exp(-32.0 * (l_knee - 0.14).pow(2))) / (r_lead + l_lead + 1.0)
        pen_hyper_all = 0.60 * (torch.clamp(0.04 - r_knee, min=0.0) + torch.clamp(0.04 - l_knee, min=0.0))
        r_tall = torch.exp(-90.0 * torch.clamp(0.905 - pz, min=0.0).pow(2))
        r_upright = torch.exp(-7.0 * (1.0 - up_z).clamp(min=0.0))

        v_c = self.target_speed.clamp(min=0.40); lt_a = 0.32 + 0.29 * v_c; tt_a = lt_a / v_c
        r_sc = torch.where(walking_m, 0.35*torch.exp(-10.0*(self.last_step_len-lt_a).pow(2))+0.25*torch.exp(-6.0*(self.last_step_dur-tt_a).pow(2))+0.40*torch.exp(-32.0*(self.last_hs_knee-0.14).pow(2)), torch.ones_like(vxy))

        # Tight speed tracking across 0.0..1.85 m/s (fixes spd_err 0.41 -> <=0.22!)
        spd_err = (vxy - self.target_speed).abs()
        r_spd = 0.35 * torch.exp(-2.0 * spd_err.pow(2)) + 0.65 * torch.exp(-10.0 * spd_err.pow(2))
        r_dir = 0.50 * torch.exp(-1.2 * dyaw.pow(2)) + 0.50 * torch.exp(-4.5 * dyaw.pow(2))
        cot_inst = pwr_mean / (self.mass_tot * 9.81 * torch.clamp(vxy, min=0.25))
        r_cot = torch.exp(-0.22 * torch.clamp(cot_inst, max=25.0))
        r_calm = torch.exp(-0.00025 * self.qacc[:, 6:39].pow(2).mean(dim=-1) - 7.0 * tau_rate_mean - 1.5 * act_rate_sq)
        r_head = torch.exp(-8.0 * (self.qpos[:, 7+7].pow(2) + self.qpos[:, 7+8].pow(2)) - 0.5 * self.qvel[:, 12:15].pow(2).mean(dim=-1))

        r_task = (0.42*r_spd + 0.10*r_dir + 0.20*r_sc + 0.14*r_tall + 0.14*r_reach + 0.08*r_upright
                  + 0.10*r_cot + 0.10*r_calm + 0.05*r_head + 0.80*step_bonus - hs_pen - pen_hyper_all)

        self.steps_to_retarget -= 1
        rt_mask = self.steps_to_retarget <= 0
        if rt_mask.any(): self._sample_goals(torch.nonzero(rt_mask, as_tuple=False).squeeze(-1), initial=False)
        self.ep_steps += 1
        fell = (up_z < 0.45) | (pz < 0.50) | (~torch.isfinite(pz))
        done = fell | (self.ep_steps >= 450)
        _, amp_feat = self.get_obs_and_amp()
        return amp_feat, r_task - 1.8 * fell.float(), done, dict(hs=float(np.degrees(self.last_hs_knee.mean().item())), err=float(spd_err.mean().item()), cot=float(cot_inst.clamp(max=30.0).mean().item()))


def eval_walk_r5(mjm, mjd, sids, pol_bin: Path) -> dict:
    ev = eval_walk_full(mjm, mjd, sids, pol_bin)
    if ev.get("ok"):
        hs_r, hs_l = ev["hs_r"], ev["hs_l"]
        hs_pen = max(0.0, 4.0 - hs_r) + max(0.0, 4.0 - hs_l) + max(0.0, hs_r - 15.0) + max(0.0, hs_l - 15.0)
        ev["score_r5"] = round(ev["score"] + 0.35 * hs_pen, 3)
    else:
        ev["score_r5"] = 999.0
    return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=100_000_000)
    ap.add_argument("--lr", type=float, default=2.4e-5)
    ap.add_argument("--sym-w", type=float, default=3.2)
    ap.add_argument("--amp-w", type=float, default=0.32)
    ap.add_argument("--max-minutes", type=float, default=65.0)
    ap.add_argument("--eval-every", type=int, default=140)
    ap.add_argument("--seed", type=int, default=1501)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda"); args.out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"; clips_bin = root / "data" / "phc_clips.bin"
    obs_p, obs_s = build_obs_mirror_maps(device); act_p, act_s = build_act_mirror_maps(device)
    real_trans = torch.from_numpy(build_real_amp_transitions(clips_bin, 6, 8, clean=True)).to(device)
    env = WalkSymR5Env(xml_path, clips_bin, args.nworld, device)
    model = AmpActorCritic().to(device); disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device); obs_norm = RunningNorm(OBS_DIM, device=device)

    pol = load_ampw(args.init_bin); orig_mean = pol["obs_mean"].astype(np.float32).copy(); orig_inv = pol["obs_inv_std"].astype(np.float32).copy()
    with torch.no_grad():
        model.actor_fc0.weight.copy_(torch.from_numpy(pol["w0"]).to(device)); model.actor_fc0.bias.copy_(torch.from_numpy(pol["b0"]).to(device))
        model.actor_fc1.weight.copy_(torch.from_numpy(pol["w1"]).to(device)); model.actor_fc1.bias.copy_(torch.from_numpy(pol["b1"]).to(device))
        model.actor_out.weight.copy_(torch.from_numpy(pol["w2"]).to(device)); model.actor_out.bias.copy_(torch.from_numpy(pol["b2"]).to(device))
        model.log_std.fill_(-1.60)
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
    opt_c = torch.optim.Adam(critic_params, lr=3.0e-4); opt_a = torch.optim.Adam(actor_params, lr=args.lr); opt_d = torch.optim.Adam(disc.parameters(), lr=1.2e-4)
    mjm = mujoco.MjModel.from_xml_path(str(xml_path)); mjd = mujoco.MjData(mjm)
    sids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]

    base_ev = eval_walk_r5(mjm, mjd, sids, args.init_bin); best_ev = base_ev; best_sc = base_ev["score_r5"]
    export_exact(args.out_dir / "amp_policy_best.bin"); (args.out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")
    print(f"=== BASE R5 ({args.init_bin.name}): scR5={best_sc:.3f} HS={base_ev.get('hs_r')}/{base_ev.get('hs_l')}d slA={base_ev.get('sl_asym')}% stA={base_ev.get('st_asym')}% eq={base_ev.get('eq_rmse')} spE={base_ev.get('spd_err')} ===", flush=True)

    env.reset_mask(torch.ones(args.nworld, dtype=torch.bool, device=device)); _, prev_amp = env.get_obs_and_amp()
    T, N = 24, args.nworld; n_iters = 3 if args.smoke else max(1, args.total_steps // (T * N))
    warmup = 1 if args.smoke else 30; eval_every = 2 if args.smoke else args.eval_every
    t0 = time.perf_counter(); deadline = t0 + args.max_minutes * 60.0; stale = 0

    for it in range(1, n_iters + 1):
        if time.perf_counter() >= deadline: print("  [TIME-CAP]", flush=True); break
        ob_b = torch.zeros((T, N, OBS_DIM), device=device); ac_b = torch.zeros((T, N, ACT_DIM), device=device)
        lp_b = torch.zeros((T, N), device=device); vl_b = torch.zeros((T, N), device=device)
        rw_b = torch.zeros((T, N), device=device); dn_b = torch.zeros((T, N), device=device); pts = []; ls = {}
        for t in range(T):
            oraw, _ = env.get_obs_and_amp(); on = obs_norm.normalize(oraw)
            with torch.no_grad():
                mu = model.actor_mean(on); std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                d = torch.distributions.Normal(mu, std); a = d.sample(); lp = d.log_prob(a).sum(dim=-1); v = model.critic(on).squeeze(-1)
            ca, rt, dn, ls = env.step_r5(a); tr = torch.cat([prev_amp, ca], dim=-1); pts.append(tr)
            with torch.no_grad(): ra = torch.clamp(1.0 - 0.25 * (disc(tr).squeeze(-1) - 1.0).pow(2), min=0.0)
            ob_b[t]=on; ac_b[t]=a; lp_b[t]=lp; vl_b[t]=v; rw_b[t]=(1.0-args.amp_w)*rt+args.amp_w*ra; dn_b[t]=dn.float(); prev_amp=ca.detach()
            if dn.any(): env.reset_mask(dn); _, ra0 = env.get_obs_and_amp(); prev_amp[dn]=ra0[dn]
        pb = torch.cat(pts, dim=0); bs_d = min(2048, pb.shape[0])
        rb = real_trans[torch.randint(0, real_trans.shape[0], (bs_d,), device=device)].clone().requires_grad_(True)
        pb_ = pb[torch.randint(0, pb.shape[0], (bs_d,), device=device)].detach()
        dr, df = disc(rb), disc(pb_); gp = torch.autograd.grad(dr.sum(), rb, create_graph=True)[0].pow(2).sum(dim=-1).mean()
        opt_d.zero_grad(set_to_none=True); (0.5*((dr-1.0).pow(2).mean()+(df+1.0).pow(2).mean())+5.0*gp).backward(); opt_d.step()
        with torch.no_grad():
            ol, _ = env.get_obs_and_amp(); nv = model.critic(obs_norm.normalize(ol)).squeeze(-1)
            adv = torch.zeros_like(rw_b); lg = torch.zeros(N, device=device)
            for t in reversed(range(T)): m_ = 1.0 - dn_b[t]; lg = (rw_b[t] + 0.99*nv*m_ - vl_b[t]) + 0.99*0.95*m_*lg; adv[t]=lg; nv=vl_b[t]
            ret = adv + vl_b
        of = ob_b.reshape(-1, OBS_DIM); af = ac_b.reshape(-1, ACT_DIM); lpf = lp_b.reshape(-1); adf = (adv.reshape(-1)-adv.mean())/(adv.std()+1e-6); rtf = ret.reshape(-1)
        idx = torch.randperm(of.shape[0], device=device)
        for _ in range(4):
            for s0 in range(0, of.shape[0], 4096):
                mb = idx[s0:s0+4096]; ob = of[mb]; vf = 0.5*(model.critic(ob).squeeze(-1)-rtf[mb]).pow(2).mean()
                if it <= warmup: opt_c.zero_grad(set_to_none=True); vf.backward(); torch.nn.utils.clip_grad_norm_(critic_params, 1.0); opt_c.step()
                else:
                    mu = model.actor_mean(ob); mum = model.actor_mean(ob[:, obs_p]*obs_s)[:, act_p]*act_s
                    std = torch.exp(model.log_std.clamp(-3.5, -0.5)); nl = torch.distributions.Normal(mu, std).log_prob(af[mb]).sum(dim=-1)
                    rat = torch.exp((nl-lpf[mb]).clamp(-10.0, 10.0)); pg = torch.maximum(-adf[mb]*rat, -adf[mb]*rat.clamp(0.85, 1.15)).mean()
                    opt_c.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
                    (pg + vf + args.sym_w*(mu-mum).pow(2).mean()).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt_c.step(); opt_a.step()
        if it % 40 == 0 or it == n_iters:
            print(f"  [WALK-R5] it={it:4d}/{n_iters} HS={ls['hs']:.1f}d err={ls['err']:.2f} cot={ls['cot']:.1f} {(it*T*N)/max(1e-3,time.perf_counter()-t0)/1e3:.1f}k/s", flush=True)
        if (args.smoke and it == n_iters) or (it > warmup and (it % eval_every == 0 or it == n_iters)):
            cand = args.out_dir / "amp_policy_cand.bin"; export_exact(cand); ev = eval_walk_r5(mjm, mjd, sids, cand); mk = ""
            if ev["ok"] and ev["score_r5"] < best_sc:
                best_sc = ev["score_r5"]; best_ev = ev; stale = 0
                export_exact(args.out_dir / "amp_policy_best.bin"); (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8"); mk = "  <-- NEW BEST!!"
            else: stale += 1
            print(f"  >> EVAL it={it:4d}: ok={ev['ok']} scR5={ev['score_r5']:.3f} (best={best_sc:.3f}) | HS={ev.get('hs_r')}/{ev.get('hs_l')}d slA={ev.get('sl_asym')}% stA={ev.get('st_asym')}% eq={ev.get('eq_rmse')} qa={ev.get('qacc')} cot={ev.get('cot')} spE={ev.get('spd_err')}{mk}", flush=True)
            if not args.smoke and stale >= 14: print(f"  [EARLY-STOP] {stale}", flush=True); break
    print(f"=== DONE R5 | BEST: {best_ev} ===", flush=True)


if __name__ == "__main__":
    main()
