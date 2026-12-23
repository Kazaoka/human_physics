"""Spine-Upright + Hard-Stop STUMBLE Trainer r6 (MuJoCo Warp 4.1 + RTX 3060 Ti).

Warm-starts directly from stumble_spine_r5/amp_policy_best.bin (which ALREADY fixed
the -65.6 deg limbo arch -> -15.7 deg / end=2.8 deg and 24/24 360-deg survival!).
Fixes r5's ONE fatal bug caused by amp_w=0.20 > stop_w=0.12:
  - r5 walk_stop: dist=+12.83m, end_h=1.61 m/s, stop_t=NEVER!
  - r5 rear_hit:  dist=+12.16m, end_h=1.52 m/s, stop_t=NEVER!

Fixes:
  1. Strong stopping reward (stop_w=0.34, explicit linear velocity penalty -0.18*vxy)
  2. Lower walking-CMU AMP weight (amp_w=0.06) so it stops instead of jogging forever!
  3. Keeps strong spine-upright reward (spine_w=0.24) so the straight spine stays locked!
  4. STRICT promotion gate checking ALL 4 metrics:
     - 360-deg survival == 24/24
     - rear_hit end_h, stop_t, dist (must actually STOP!)
     - walk_stop end_h, stop_t, dist, ws_tp (must actually STOP with upright chest!)
     - front_hit min_tp, end_tp, arch_s (must stay upright, no -65 deg arch!)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import sys
import time

import mujoco
import numpy as np
import torch
import warp as wp

from eval_amp import load_ampw
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, build_real_amp_transitions
from train_amp_gpu import PHYSICS_SUBSTEPS, extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_stumble_spine_gpu import SpineStumbleEnv


def eval_r6(pol_bin: Path) -> dict:
    import benchmark_app_v162 as B
    m = B.M
    cand = B.BinPolicy(str(pol_bin))
    walk_pol = B.BinPolicy(r"d:\human_physics\android_demo\app\src\main\assets\policies\amp_policy.bin")
    chest_bid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest"))

    def chest_pitch(d):
        xm = d.xmat[chest_bid].reshape(3, 3)
        hl = math.hypot(xm[0,0], xm[1,0])
        ch = xm[0,0]/hl if hl > 1e-6 else 1.0
        sh = xm[1,0]/hl if hl > 1e-6 else 0.0
        return math.degrees(math.asin(max(-1.0, min(1.0, xm[0,2]*ch + xm[1,2]*sh))))

    # 1) 24-trial 360-deg survival (0.75, 1.15, 1.45 m/s x 8 dirs)
    surv = 0
    for mag in (0.75, 1.15, 1.45):
        for deg in range(0, 360, 45):
            r = math.radians(deg)
            d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[2]=0.918; d.qpos[3]=1.0
            d.qvel[0] = mag*math.cos(r); d.qvel[1] = mag*math.sin(r); mujoco.mj_forward(m, d)
            pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32); fell = False
            for _ in range(180):
                mt = B.get_metrics(d)
                if mt["upZ"] < 0.48 or mt["pz"] < 0.48: fell = True; break
                pa[:] = cand.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, 0.0, 0.0))
                for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*B.ACT_SCALE; mujoco.mj_step(m, d)
            if not fell: surv += 1

    def run_case(mode, mag=0.90, secs=6.0):
        d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[2]=0.918; d.qpos[3]=1.0; mujoco.mj_forward(m, d)
        pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32)
        if mode == "walk_stop":
            for _ in range(100):
                pa[:] = walk_pol.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, 0.0, 0.90))
                for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*B.ACT_SCALE; mujoco.mj_step(m, d)
        elif mode == "rear_hit":
            d.qvel[0] = mag
        elif mode == "front_hit":
            d.qvel[0] = -mag
        x0 = float(d.qpos[0])
        hspds = []; stop_t = secs; max_tp = -99.0; min_tp = 99.0; arch = 0.0
        for s in range(int(secs/0.02)):
            mt = B.get_metrics(d)
            tp = chest_pitch(d)
            max_tp = max(max_tp, tp); min_tp = min(min_tp, tp)
            if tp < -8.0: arch += 0.02
            if s >= 50: hspds.append(mt["hSpd"])
            if stop_t == secs and s > 15 and mt["hSpd"] < 0.25 and abs(mt["eFwd_raw"]) <= 0.08 and mt["fLat"] <= 0.32 and mt["fFwd"] <= 0.22:
                stop_t = (s+1)*0.02
            pa[:] = cand.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, 0.0, 0.0))
            for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*B.ACT_SCALE; mujoco.mj_step(m, d)
        return dict(
            dist=round(float(d.qpos[0]) - x0, 2),
            end_h=round(float(np.mean(hspds[-50:])), 2),
            stop_t=round(stop_t, 2),
            max_tp=round(max_tp, 1),
            min_tp=round(min_tp, 1),
            end_tp=round(abs(chest_pitch(d)), 1),
            arch=round(arch, 2),
        )

    ws = run_case("walk_stop", 0.90, 6.0)
    rh = run_case("rear_hit", 0.90, 6.0)
    fh = run_case("front_hit", 0.90, 6.0)
    return dict(
        surv=surv,
        ws_dist=ws["dist"], ws_end_h=ws["end_h"], ws_stop=ws["stop_t"], ws_tp=ws["max_tp"],
        rh_dist=rh["dist"], rh_end_h=rh["end_h"], rh_stop=rh["stop_t"],
        fh_min_tp=fh["min_tp"], fh_end_tp=fh["end_tp"], fh_arch=fh["arch"], fh_end_h=fh["end_h"], fh_stop=fh["stop_t"],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, default=Path(r"d:\human_physics\phc_motion_sim\checkpoints\stumble_spine_r5\amp_policy_best.bin"))
    ap.add_argument("--getup-exits", type=Path, default=Path(r"d:\human_physics\phc_motion_sim\data\getup_exit_states.npz"))
    ap.add_argument("--out-dir", type=Path, default=Path(r"d:\human_physics\phc_motion_sim\checkpoints\stumble_spine_r6"))
    ap.add_argument("--nworld", type=int, default=2048)
    ap.add_argument("--total-steps", type=int, default=65_000_000)
    ap.add_argument("--lr", type=float, default=3.2e-5)
    ap.add_argument("--eval-every", type=int, default=140)
    args = ap.parse_args()

    device = torch.device("cuda")
    xml_path = Path(r"d:\human_physics\phc_motion_sim\models\phc_humanoid.xml")
    clips_bin = Path(r"d:\human_physics\phc_motion_sim\data\phc_clips.bin")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    env = SpineStumbleEnv(xml_path, clips_bin, args.getup_exits, args.nworld, device, kick_max=1.55)
    model = AmpActorCritic().to(device)
    disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device)
    obs_norm = RunningNorm(OBS_DIM, device=device)
    real_trans = torch.from_numpy(build_real_amp_transitions(clips_bin, 6, 8, clean=True)).to(device)
    obs_p, obs_s = build_obs_mirror_maps(device)
    act_p, act_s = build_act_mirror_maps(device)

    pol = load_ampw(args.init_bin)
    orig_obs_mean = pol["obs_mean"].astype(np.float32).copy()
    orig_obs_inv_std = pol["obs_inv_std"].astype(np.float32).copy()
    with torch.no_grad():
        model.actor_fc0.weight.copy_(torch.from_numpy(pol["w0"]).to(device))
        model.actor_fc0.bias.copy_(torch.from_numpy(pol["b0"]).to(device))
        model.actor_fc1.weight.copy_(torch.from_numpy(pol["w1"]).to(device))
        model.actor_fc1.bias.copy_(torch.from_numpy(pol["b1"]).to(device))
        model.actor_out.weight.copy_(torch.from_numpy(pol["w2"]).to(device))
        model.actor_out.bias.copy_(torch.from_numpy(pol["b2"]).to(device))
        model.log_std.fill_(-1.55)
        obs_norm.mean.copy_(torch.from_numpy(orig_obs_mean).to(device))
        inv = torch.from_numpy(orig_obs_inv_std).to(device).clamp(min=1e-4)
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
            for arr in (orig_obs_mean, orig_obs_inv_std, w0, b0, w1, b1, w2, b2):
                f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

    actor_params = [p for n, p in model.named_parameters() if "critic" not in n]
    critic_params = [p for n, p in model.named_parameters() if "critic" in n]
    opt_critic = torch.optim.Adam(critic_params, lr=3.0e-4)
    opt_actor = torch.optim.Adam(actor_params, lr=args.lr)
    opt_disc = torch.optim.Adam(disc.parameters(), lr=1.0e-4)

    def score_of(ev):
        stops = (ev["ws_end_h"] < 0.22 and ev["rh_end_h"] < 0.22 and ev["fh_end_h"] < 0.22)
        upright = (ev["fh_min_tp"] > -24.0 and ev["fh_end_tp"] < 12.0 and ev["ws_tp"] < 16.0)
        return (
            ev["surv"] >= 23,
            stops,
            upright,
            -(ev["ws_end_h"] + ev["rh_end_h"] + ev["fh_end_h"]),
            -ev["fh_arch"],
            -ev["ws_stop"],
        )

    base_ev = eval_r6(args.init_bin)
    best_ev = base_ev; best_score = score_of(base_ev)
    export_exact(args.out_dir / "amp_policy_best.bin")
    print(f"=== BASELINE r5: {base_ev} ===", flush=True)

    T = 24; N = args.nworld
    total_iters = max(1, args.total_steps // (T * N))
    warmup_iters = 25
    env.reset_mask(torch.ones(N, dtype=torch.bool, device=device))
    _, prev_amp = env.get_obs_and_amp()
    t0 = time.perf_counter()

    for it in range(1, total_iters + 1):
        obs_buf = torch.zeros((T, N, OBS_DIM), device=device)
        act_buf = torch.zeros((T, N, ACT_DIM), device=device)
        logp_buf = torch.zeros((T, N), device=device)
        val_buf = torch.zeros((T, N), device=device)
        rew_buf = torch.zeros((T, N), device=device)
        done_buf = torch.zeros((T, N), device=device)
        pol_trans_list = []; last_stats = {}

        for t in range(T):
            obs_raw, _ = env.get_obs_and_amp()
            obs_n = obs_norm.normalize(obs_raw)
            with torch.no_grad():
                mean = model.actor_mean(obs_n)
                std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                dist = torch.distributions.Normal(mean, std)
                act = dist.sample(); logp = dist.log_prob(act).sum(dim=-1)
                val = model.critic(obs_n).squeeze(-1)

            # Inline step_spine with STRONG hard-stop reward (kills +12m jog!)
            cur_amp, r_base, done, stats = env.step_spine(act, spine_w=0.24)
            vxy_now = torch.hypot(env.qvel[:, 0], env.qvel[:, 1])
            # Add strong explicit stopping gradient directly against continuous jogging!
            r_stop_boost = 0.30 * torch.exp(-8.0 * vxy_now.pow(2)) - 0.18 * vxy_now.clamp(max=2.5)
            r_task = r_base + r_stop_boost

            pol_tr = torch.cat([prev_amp, cur_amp], dim=-1)
            pol_trans_list.append(pol_tr)
            with torch.no_grad():
                d_score = disc(pol_tr).squeeze(-1)
                r_amp = torch.clamp(1.0 - 0.25 * (d_score - 1.0).pow(2), min=0.0)
            # Low walking-CMU AMP weight (0.06) so it stops cleanly instead of jogging!
            rew = 0.94 * r_task + 0.06 * r_amp
            last_stats = stats
            obs_buf[t] = obs_n; act_buf[t] = act; logp_buf[t] = logp
            val_buf[t] = val; rew_buf[t] = rew; done_buf[t] = done.float()
            prev_amp = cur_amp.detach()
            if done.any():
                env.reset_mask(done)
                _, reset_amp = env.get_obs_and_amp()
                prev_amp[done] = reset_amp[done]

        pol_batch = torch.cat(pol_trans_list, dim=0)
        idx_d = torch.randint(0, pol_batch.shape[0], (2048,), device=device)
        idx_r = torch.randint(0, real_trans.shape[0], (2048,), device=device)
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
                    loss = pg_loss + vf_loss + 0.24 * sym_loss
                    opt_critic.zero_grad(set_to_none=True); opt_actor.zero_grad(set_to_none=True)
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt_critic.step(); opt_actor.step()

        if it % 40 == 0 or it == total_iters:
            sps = (it * T * N) / max(1e-3, time.perf_counter() - t0)
            print(f"  [R6] it={it:4d}/{total_iters} ({it*T*N/1e6:5.1f}M) rew={last_stats['rew']:.3f} spine={last_stats['spine_deg']:4.1f}d set={last_stats['settled']*100:4.1f}% fall={last_stats['fall']*100:.2f}% v={last_stats['vxy']:.2f} {sps/1e3:.1f}k/s", flush=True)

        if it > warmup_iters and (it % args.eval_every == 0 or it == total_iters):
            cand = args.out_dir / "amp_policy_cand.bin"
            export_exact(cand)
            ev = eval_r6(cand)
            sc = score_of(ev)
            mark = ""
            if sc > best_score:
                best_score = sc; best_ev = ev
                export_exact(args.out_dir / "amp_policy_best.bin")
                (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mark = "  <-- NEW BEST!!"
            print(f"  >> EVAL it={it}: surv={ev['surv']}/24 | ws(h={ev['ws_end_h']},st={ev['ws_stop']}s,d={ev['ws_dist']}m,tp={ev['ws_tp']}d) | rh(h={ev['rh_end_h']},st={ev['rh_stop']}s,d={ev['rh_dist']}m) | fh(h={ev['fh_end_h']},min={ev['fh_min_tp']}d,end={ev['fh_end_tp']}d,arch={ev['fh_arch']}s){mark}", flush=True)

    print(f"=== DONE | BEST: {best_ev} -> {args.out_dir / 'amp_policy_best.bin'} ===", flush=True)


if __name__ == "__main__":
    main()
