"""Relaxed-Arm, Zero-Crossing Specialist Trainer for recovery_policy.bin & impact_policy.bin (149D AMPW, GPU Warp).

Fixes measured PHYSHUMAN v2.2.0 defects:
  - recovery_r3 (getup exits): shY=-24.5/-31.3d, shX=+22.5/-29.4d (add=100%!), el=-78.2/-94.8d (bent85=100%!), cross=100%!, minHD=0.10!
  - recovery_r3 (360-deg kicks): cross=50.5%, bent55=49.6%, add=50.8%, minHD=0.08!
  - impact_r8   (0.95 m/s hits): shZ=+26.1/-26.6d, el=-44.9/-30.2d!

Adds two-sided anatomical relaxed-arm & midline-clearance rewards ONLY scaled smoothly as torso approaches upright
(so mid-fall reflexive arm counterbalance stays 100% intact, while standing/settling arms drop cleanly to sides!).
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
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, build_real_amp_transitions
from train_amp_gpu import extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_specialists_16h_gpu import SpecialistEnv, eval_impact, eval_recovery


def eval_recovery_v230(pol_bin: Path, exits_npz: Path) -> dict:
    base = eval_recovery(pol_bin, exits_npz)
    m = D.build_archetype_model(1.0, 1.0)
    sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
    mf = np.abs(m.actuator_forcerange[:, 1]).astype(np.float32)
    pol = D.FastAmpw(pol_bin)
    ex = np.load(str(exits_npz))
    qps, qvs = ex["qpos"], ex["qvel"]
    h_ex = []
    for idx in np.linspace(0, len(qps) - 1, min(24, len(qps)), dtype=int):
        d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
        d.qpos[:] = qps[idx]; d.qvel[:] = qvs[idx]; mujoco.mj_forward(m, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
        yaw = D.get_metrics(m, d, sids, cb, 1.0, 1.0)["yaw"]
        for s in range(200):
            mt = D.get_metrics(m, d, sids, cb, 1.0, 1.0)
            if mt["upZ"] < 0.48 or mt["pzN"] < 0.48: break
            pa[:] = pol.forward(D.build_obs(d, sids, pa, yaw, 0.0, 1.0))
            for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*D.ACT_SCALE; mujoco.mj_step(m, d)
            if s >= 50: h_ex.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=np.abs(d.actuator_force)/np.maximum(mf,1), mt=mt))
    h_kk = []
    for mag in (0.75, 1.15):
        for deg in range(0, 360, 45):
            r = math.radians(deg)
            d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[2]=0.922; d.qpos[3]=1.0
            d.qvel[0]=mag*math.cos(r); d.qvel[1]=mag*math.sin(r); mujoco.mj_forward(m, d)
            pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
            for s in range(180):
                mt = D.get_metrics(m, d, sids, cb, 1.0, 1.0)
                if mt["upZ"] < 0.48 or mt["pzN"] < 0.48: break
                pa[:] = pol.forward(D.build_obs(d, sids, pa, 0.0, 0.0, 1.0))
                for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*D.ACT_SCALE; mujoco.mj_step(m, d)
                if s >= 75: h_kk.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=np.abs(d.actuator_force)/np.maximum(mf,1), mt=mt))
    ae = D.arm_stats(h_ex); ak = D.arm_stats(h_kk)
    base.update(
        cross_ex=ae.get("cross", 100.0), bent55_ex=ae.get("bent55", 100.0),
        add_ex=ae.get("sh_add", 100.0), min_hd_ex=ae.get("min_hd", 0.0),
        cross_kk=ak.get("cross", 100.0), bent55_kk=ak.get("bent55", 100.0),
    )
    return base


def eval_impact_v230(pol_bin: Path) -> dict:
    base = eval_impact(pol_bin)
    m = D.build_archetype_model(1.0, 1.0)
    sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
    mf = np.abs(m.actuator_forcerange[:, 1]).astype(np.float32)
    pol = D.FastAmpw(pol_bin)
    h = []
    for mag in (0.75, 0.95, 1.15):
        for deg in range(0, 360, 45):
            r = math.radians(deg)
            d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[2]=0.922; d.qpos[3]=1.0
            d.qvel[0]=mag*math.cos(r); d.qvel[1]=mag*math.sin(r); mujoco.mj_forward(m, d)
            pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
            for s in range(200):
                mt = D.get_metrics(m, d, sids, cb, 1.0, 1.0)
                if mt["upZ"] < 0.48 or mt["pzN"] < 0.48: break
                pa[:] = pol.forward(D.build_obs(d, sids, pa, 0.0, 0.0, 1.0))
                for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*D.ACT_SCALE; mujoco.mj_step(m, d)
                if s >= 75: h.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=np.abs(d.actuator_force)/np.maximum(mf,1), mt=mt))
    ai = D.arm_stats(h)
    shz_abs = max(abs(float(ai.get("rsz", "0"))), abs(float(ai.get("lsz", "0")))) if h else 90.0
    base.update(cross_im=ai.get("cross", 100.0), bent55_im=ai.get("bent55", 100.0),
                add_im=ai.get("sh_add", 100.0), shz_abs=round(shz_abs, 1), min_hd_im=ai.get("min_hd", 0.0))
    return base


def score_v230(mode: str, ev: dict) -> tuple:
    if mode == "recovery":
        arm_clean = int(ev["cross_ex"] <= 8.0 and ev["bent55_ex"] <= 15.0 and ev["add_ex"] <= 15.0 and ev["cross_kk"] <= 12.0)
        arm_cost = (ev["cross_ex"] + 0.7 * ev["bent55_ex"] + 0.6 * ev["add_ex"]
                    + 0.7 * ev["cross_kk"] + 0.5 * ev["bent55_kk"])
        return (int(ev["ex_surv"] >= ev["ex_n"]), int(ev["kick_surv"] >= 30), arm_clean,
                int(ev["settle_med"] <= 0.8), round(-arm_cost, 1), ev["kick_surv"], -ev["end_ch"], -ev["settle_med"])
    else:
        stops = int(ev["ws_end_h"] < 0.16 and ev["rh_end_h"] < 0.16 and ev["fh_end_h"] < 0.16)
        upright = int(ev["fh_min_tp"] > -20.0 and ev["fh_end_tp"] < 10.0 and ev["ws_tp"] < 14.5)
        arm_cost = ev["cross_im"] + 0.6 * ev["bent55_im"] + 0.6 * ev["add_im"] + 0.5 * max(0.0, ev["shz_abs"] - 8.0)
        return (int(ev["surv"] >= 24), stops, upright, round(-arm_cost, 1), -ev["fh_arch"], -ev["ws_stop"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["recovery", "impact"], required=True)
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--getup-exits", type=Path, default=Path(r"d:\human_physics\phc_motion_sim\data\getup_exit_states.npz"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=75_000_000)
    ap.add_argument("--lr", type=float, default=2.8e-5)
    ap.add_argument("--spine-w", type=float, default=0.30)
    ap.add_argument("--stop-w", type=float, default=0.34)
    ap.add_argument("--arm-w", type=float, default=0.38)
    ap.add_argument("--sym-w", type=float, default=0.80)
    ap.add_argument("--amp-w", type=float, default=0.04)
    ap.add_argument("--exit-frac", type=float, default=0.58)
    ap.add_argument("--max-minutes", type=float, default=75.0)
    ap.add_argument("--eval-every", type=int, default=120)
    ap.add_argument("--seed", type=int, default=8101)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda"); args.out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"; clips_bin = root / "data" / "phc_clips.bin"

    env = SpecialistEnv(args.mode, xml_path, clips_bin, args.getup_exits, args.nworld, device, kick_max=1.60, exit_frac=args.exit_frac)
    mr = mujoco.MjModel.from_xml_path(str(xml_path))
    def qa(n): return int(mr.jnt_qposadr[mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_JOINT, n)])
    arm_qa = [qa(n) for n in ("r_shoulder_y","r_shoulder_x","r_shoulder_z","r_elbow",
                              "l_shoulder_y","l_shoulder_x","l_shoulder_z","l_elbow")]
    cs_sid = int(env.site_ids[1].item()); rh_sid = int(env.site_ids[3].item()); lh_sid = int(env.site_ids[5].item())

    model = AmpActorCritic().to(device); disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device); obs_norm = RunningNorm(OBS_DIM, device=device)
    real_trans = torch.from_numpy(build_real_amp_transitions(clips_bin, 6, 8, clean=True)).to(device)
    obs_p, obs_s = build_obs_mirror_maps(device); act_p, act_s = build_act_mirror_maps(device)

    pol = load_ampw(args.init_bin)
    orig_mean = pol["obs_mean"].astype(np.float32).copy(); orig_inv = pol["obs_inv_std"].astype(np.float32).copy()
    with torch.no_grad():
        model.actor_fc0.weight.copy_(torch.from_numpy(pol["w0"]).to(device)); model.actor_fc0.bias.copy_(torch.from_numpy(pol["b0"]).to(device))
        model.actor_fc1.weight.copy_(torch.from_numpy(pol["w1"]).to(device)); model.actor_fc1.bias.copy_(torch.from_numpy(pol["b1"]).to(device))
        model.actor_out.weight.copy_(torch.from_numpy(pol["w2"]).to(device)); model.actor_out.bias.copy_(torch.from_numpy(pol["b2"]).to(device))
        model.log_std.fill_(-1.48)
        obs_norm.mean.copy_(torch.from_numpy(orig_mean).to(device))
        obs_norm.var.copy_((1.0 / torch.from_numpy(orig_inv).to(device).clamp(min=1e-4)).pow(2)); obs_norm.count = 1e6

    def export_exact(path: Path) -> None:
        sd = model.state_dict()
        arrs = [orig_mean, orig_inv] + [sd[k].detach().cpu().numpy().astype(np.float32) for k in ("actor_fc0.weight","actor_fc0.bias","actor_fc1.weight","actor_fc1.bias","actor_out.weight","actor_out.bias")]
        with path.open("wb") as f:
            f.write(struct.pack("<4sIIII", b"AMPW", OBS_DIM, arrs[2].shape[0], arrs[4].shape[0], ACT_DIM))
            for a in arrs: f.write(np.ascontiguousarray(a, dtype=np.float32).tobytes())

    def do_eval(p: Path) -> dict:
        return eval_recovery_v230(p, args.getup_exits) if args.mode == "recovery" else eval_impact_v230(p)

    actor_params = [p for n, p in model.named_parameters() if "critic" not in n]
    critic_params = [p for n, p in model.named_parameters() if "critic" in n]
    opt_c = torch.optim.Adam(critic_params, lr=3.0e-4); opt_a = torch.optim.Adam(actor_params, lr=args.lr); opt_d = torch.optim.Adam(disc.parameters(), lr=1.0e-4)

    base_ev = do_eval(args.init_bin); best_ev = base_ev; best_sc = score_v230(args.mode, base_ev)
    export_exact(args.out_dir / "amp_policy_best.bin")
    (args.out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")
    print(f"=== BASE [{args.mode}-ARMS] ({args.init_bin.name}): {base_ev} ===", flush=True)

    T, N = 24, args.nworld
    n_iters = 3 if args.smoke else max(1, args.total_steps // (T * N))
    warmup = 1 if args.smoke else 25
    eval_every = 2 if args.smoke else args.eval_every
    env.reset_mask(torch.ones(N, dtype=torch.bool, device=device)); _, prev_amp = env.get_obs_and_amp()
    t0 = time.perf_counter(); deadline = t0 + args.max_minutes * 60.0; stale = 0

    for it in range(1, n_iters + 1):
        if time.perf_counter() >= deadline:
            print(f"  [TIME-CAP] {args.max_minutes:.1f}m", flush=True); break
        ob_b = torch.zeros((T, N, OBS_DIM), device=device); ac_b = torch.zeros((T, N, ACT_DIM), device=device)
        lp_b = torch.zeros((T, N), device=device); vl_b = torch.zeros((T, N), device=device)
        rw_b = torch.zeros((T, N), device=device); dn_b = torch.zeros((T, N), device=device); pts = []; ls = {}
        for t in range(T):
            oraw, _ = env.get_obs_and_amp(); on = obs_norm.normalize(oraw)
            with torch.no_grad():
                mu = model.actor_mean(on); std = torch.exp(model.log_std.clamp(-3.5, -0.5))
                d = torch.distributions.Normal(mu, std); a = d.sample(); lp = d.log_prob(a).sum(dim=-1); v = model.critic(on).squeeze(-1)
            ca, r_base, dn, ls = env.step_spine(a, spine_w=args.spine_w)
            R = quat_to_mat_batch(env.qpos[:, 3:7]); up_z = R[:, 2, 2]
            ch, sh = extract_heading_batch(env.qpos[:, 3:7])
            vxy = torch.hypot(env.qvel[:, 0], env.qvel[:, 1])
            ab_y = env.qpos[:, env.ab_y_qa]; ch_y = env.qpos[:, env.ch_y_qa]
            arch_pen = 0.45 * torch.clamp(-(ab_y + ch_y) - 0.14, min=0.0).pow(2)

            # Gate relaxed-arm posture reward by uprightness so falling reflexes stay free!
            upright_g = torch.clamp((up_z - 0.72) / 0.20, 0.0, 1.0)
            rsy, rsx, rsz, rel, lsy, lsx, lsz, lel = [env.qpos[:, q] for q in arm_qa]
            r_arm_pos = (
                0.28 * torch.exp(-6.0 * ((rsy - 0.04).pow(2) + (lsy - 0.04).pow(2)))
                + 0.24 * torch.exp(-10.0 * ((rsx + 0.12).pow(2) + (lsx - 0.12).pow(2)))
                + 0.24 * torch.exp(-15.0 * (rsz.pow(2) + lsz.pow(2)))
                + 0.24 * torch.exp(-8.0 * ((rel + 0.20).pow(2) + (lel + 0.20).pow(2)))
            )
            cc = env.site_xpos[:, cs_sid, :]; rh = env.site_xpos[:, rh_sid, :]; lh = env.site_xpos[:, lh_sid, :]
            hd = torch.norm(rh - lh, dim=-1)
            rh_y = -(rh[:, 0] - cc[:, 0]) * sh + (rh[:, 1] - cc[:, 1]) * ch
            lh_y = -(lh[:, 0] - cc[:, 0]) * sh + (lh[:, 1] - cc[:, 1]) * ch
            pen_arm = (
                torch.clamp(0.32 - hd, min=0.0) * 1.4
                + (torch.clamp(rh_y + 0.06, min=0.0) + torch.clamp(0.06 - lh_y, min=0.0)) * 1.2
                + (torch.clamp(rsx + 0.02, min=0.0) + torch.clamp(0.02 - lsx, min=0.0)) * 0.9
                + (torch.clamp(rsz.abs() - 0.18, min=0.0) + torch.clamp(lsz.abs() - 0.18, min=0.0)) * 0.7
                + (torch.clamp(-rel - 0.55, min=0.0) + torch.clamp(-lel - 0.55, min=0.0)) * 0.8
            )
            r_arms_total = upright_g * (args.arm_w * r_arm_pos - 0.55 * pen_arm)

            r_stop_boost = args.stop_w * torch.exp(-9.0 * vxy.pow(2)) - 0.16 * vxy.clamp(max=2.5)
            r_task = r_base + r_stop_boost + r_arms_total - arch_pen

            tr = torch.cat([prev_amp, ca], dim=-1); pts.append(tr)
            with torch.no_grad(): ra = torch.clamp(1.0 - 0.25 * (disc(tr).squeeze(-1) - 1.0).pow(2), min=0.0)
            ob_b[t] = on; ac_b[t] = a; lp_b[t] = lp; vl_b[t] = v
            rw_b[t] = (1.0 - args.amp_w) * r_task + args.amp_w * ra; dn_b[t] = dn.float(); prev_amp = ca.detach()
            if dn.any(): env.reset_mask(dn); _, ra0 = env.get_obs_and_amp(); prev_amp[dn] = ra0[dn]
        pb = torch.cat(pts, dim=0); bs_d = min(2048, pb.shape[0])
        rb = real_trans[torch.randint(0, real_trans.shape[0], (bs_d,), device=device)].clone().requires_grad_(True)
        pb_ = pb[torch.randint(0, pb.shape[0], (bs_d,), device=device)].detach()
        dr, df = disc(rb), disc(pb_)
        gp = torch.autograd.grad(dr.sum(), rb, create_graph=True)[0].pow(2).sum(dim=-1).mean()
        opt_d.zero_grad(set_to_none=True); (0.5*((dr-1.0).pow(2).mean()+(df+1.0).pow(2).mean())+5.0*gp).backward(); opt_d.step()
        with torch.no_grad():
            ol, _ = env.get_obs_and_amp(); nv = model.critic(obs_norm.normalize(ol)).squeeze(-1)
            adv = torch.zeros_like(rw_b); lg = torch.zeros(N, device=device)
            for t in reversed(range(T)): m_ = 1.0 - dn_b[t]; lg = (rw_b[t]+0.99*nv*m_-vl_b[t])+0.99*0.95*m_*lg; adv[t]=lg; nv=vl_b[t]
            ret = adv + vl_b
        of = ob_b.reshape(-1, OBS_DIM); af = ac_b.reshape(-1, ACT_DIM); lpf = lp_b.reshape(-1)
        adf = (adv.reshape(-1)-adv.mean())/(adv.std()+1e-6); rtf = ret.reshape(-1)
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
            print(f"  [{args.mode.upper()}-ARMS] it={it:4d}/{n_iters} sp={ls['spine_deg']:.1f}d set={ls['settled']*100:.1f}% fall={ls['fall']*100:.2f}% v={ls['vxy']:.2f} {(it*T*N)/max(1e-3,time.perf_counter()-t0)/1e3:.1f}k/s", flush=True)
        if (args.smoke and it == n_iters) or (it > warmup and (it % eval_every == 0 or it == n_iters)):
            cand = args.out_dir / "amp_policy_cand.bin"; export_exact(cand)
            ev = do_eval(cand); sc = score_v230(args.mode, ev); mk = ""
            if sc > best_sc:
                best_sc = sc; best_ev = ev; stale = 0
                export_exact(args.out_dir / "amp_policy_best.bin")
                (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mk = "  <-- NEW BEST!!"
            else: stale += 1
            print(f"  >> EVAL [{args.mode}-ARMS] it={it:4d}: {ev}{mk}", flush=True)
            if not args.smoke and stale >= 12: print(f"  [EARLY-STOP] {stale}", flush=True); break
    print(f"=== DONE [{args.mode}-ARMS] | BEST: {best_ev} ===", flush=True)


if __name__ == "__main__":
    main()
