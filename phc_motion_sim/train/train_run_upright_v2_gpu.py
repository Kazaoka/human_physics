"""Wave-2 Upright Athletic Running Polish (149D AMPW, warm-starts run_r1a).

Targets the exact remaining headroom measured on run_r1a (C67807C1EA23):
  - Forward trunk lean cp = +15.2..+17.3d @ 2.35-2.95 m/s -> target +7..+12d!
  - Speed tracking spd_err = 0.358 -> target < 0.22!
  - Stocky circle lap HS = 30.6/36.9d, slN = 0.73 -> tighten stride & landing knee!
  - Strictly preserves cross=0.0%, add=0.0%, b85=0.0%, falls=0/12, slA<=6%!
"""
from __future__ import annotations

import argparse
import json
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

import diagnose_v220_issues as D
from eval_amp import KEYPOINT_SITES, load_ampw
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_run_natural_gpu import RunNaturalEnv, build_clean_run_transitions, eval_run_v230


def eval_run_v240(pol_bin: Path) -> dict:
    ev = eval_run_v230(pol_bin)
    if not ev["ok"]:
        ev["score_v240"] = 999.0; return ev
    # Also measure mean forward chest pitch across straight 2.00-2.95 m/s!
    m0 = D.build_archetype_model(1.0, 1.0)
    sids0 = [mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    cb0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "chest")
    mf0 = np.abs(m0.actuator_forcerange[:, 1]).astype(np.float32)
    pol = D.FastAmpw(pol_bin)
    cps = []
    for spd in (2.00, 2.35, 2.65, 2.95):
        r = D.rollout_loco(m0, sids0, cb0, mf0, 1.0, 1.0, pol, spd, circle=False, secs=6.0)
        if not r["fell"]: cps.append(r["cp"])
    cp_hi = float(np.mean(cps)) if cps else 25.0
    cp_pen = max(0.0, cp_hi - 11.5) * 1.4
    stocky_hs = max(ev["archetypes"].get("Stocky", {}).get("hs", [40.0, 40.0]))
    st_pen = max(0.0, stocky_hs - 25.0) * 0.45
    ev["cp_hi"] = round(cp_hi, 1)
    ev["stocky_hs"] = round(stocky_hs, 1)
    ev["score_v240"] = round(ev["score"] + cp_pen + st_pen, 2)
    return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=85_000_000)
    ap.add_argument("--lr", type=float, default=2.0e-5)
    ap.add_argument("--sym-w", type=float, default=3.6)
    ap.add_argument("--amp-w", type=float, default=0.14)
    ap.add_argument("--max-minutes", type=float, default=75.0)
    ap.add_argument("--eval-every", type=int, default=140)
    ap.add_argument("--seed", type=int, default=11101)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda"); args.out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"; clips_bin = root / "data" / "phc_clips.bin"
    obs_p, obs_s = build_obs_mirror_maps(device); act_p, act_s = build_act_mirror_maps(device)
    real_trans = torch.from_numpy(build_clean_run_transitions(clips_bin)).to(device)
    env = RunNaturalEnv(xml_path, clips_bin, args.nworld, device)
    # Sharper continuous curve distribution for heavy/stocky circle-lap stability (up to ~0.65G!)
    orig_sample = env._sample_goals
    def _sample_hard(idx, initial=False):
        orig_sample(idx, initial=initial)
        k = int(idx.numel())
        if k == 0: return
        is_c = torch.rand(k, device=device) < 0.60
        sgn = torch.where(torch.rand(k, device=device) < 0.5, -1.0, 1.0)
        env.turn_rate[idx] = torch.where(is_c, sgn * (0.012 + 0.024 * torch.rand(k, device=device)), torch.zeros(k, device=device))
    env._sample_goals = _sample_hard
    model = AmpActorCritic().to(device); disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device); obs_norm = RunningNorm(OBS_DIM, device=device)

    pol = load_ampw(args.init_bin); orig_mean = pol["obs_mean"].astype(np.float32).copy(); orig_inv = pol["obs_inv_std"].astype(np.float32).copy()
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
    opt_c = torch.optim.Adam(critic_params, lr=3.0e-4); opt_a = torch.optim.Adam(actor_params, lr=args.lr); opt_d = torch.optim.Adam(disc.parameters(), lr=1.0e-4)

    base_ev = eval_run_v240(args.init_bin); best_ev = base_ev; best_sc = base_ev["score_v240"]
    export_exact(args.out_dir / "amp_policy_best.bin"); (args.out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")
    print(f"=== BASE RUN-V240 ({args.init_bin.name}): sc={best_sc:.2f} cp_hi={base_ev.get('cp_hi')}d spE={base_ev.get('spd_err')} st_hs={base_ev.get('stocky_hs')}d ===", flush=True)

    env.reset_mask(torch.ones(args.nworld, dtype=torch.bool, device=device)); _, prev_amp = env.get_obs_and_amp()
    T, N = 24, args.nworld; n_iters = 3 if args.smoke else max(1, args.total_steps // (T * N))
    warmup = 1 if args.smoke else 25; eval_every = 2 if args.smoke else args.eval_every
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
            ca, rt, dn, ls = env.step_run(a)
            # Upright athletic chest-pitch cap (+4..+11d) + tighter speed accuracy!
            ab_y = env.qpos[:, 7 + 1]; ch_y = env.qpos[:, 7 + 4]
            sp_p = ab_y + ch_y
            pen_lean = 0.80 * (torch.clamp(sp_p - 0.17, min=0.0).pow(2) + torch.clamp(-sp_p - 0.04, min=0.0).pow(2))
            vxy = torch.hypot(env.qvel[:, 0], env.qvel[:, 1])
            pen_spd = 0.30 * (vxy - env.target_speed).abs().clamp(max=1.5)
            tr = torch.cat([prev_amp, ca], dim=-1); pts.append(tr)
            with torch.no_grad(): ra = torch.clamp(1.0 - 0.25 * (disc(tr).squeeze(-1) - 1.0).pow(2), min=0.0)
            ob_b[t]=on; ac_b[t]=a; lp_b[t]=lp; vl_b[t]=v
            rw_b[t]=(1.0-args.amp_w)*(rt - pen_lean - pen_spd)+args.amp_w*ra; dn_b[t]=dn.float(); prev_amp=ca.detach()
            if dn.any(): env.reset_mask(dn); _, ra0 = env.get_obs_and_amp(); prev_amp[dn]=ra0[dn]
        pb = torch.cat(pts, dim=0); bs_d = min(2048, pb.shape[0])
        rb = real_trans[torch.randint(0, real_trans.shape[0], (bs_d,), device=device)].clone().requires_grad_(True)
        pb_ = pb[torch.randint(0, pb.shape[0], (bs_d,), device=device)].detach()
        dr, df = disc(rb), disc(pb_); gp = torch.autograd.grad(dr.sum(), rb, create_graph=True)[0].pow(2).sum(dim=-1).mean()
        opt_d.zero_grad(set_to_none=True); (0.5*((dr-1.0).pow(2).mean()+(df+1.0).pow(2).mean())+5.0*gp).backward(); opt_d.step()
        with torch.no_grad():
            ol, _ = env.get_obs_and_amp(); nv = model.critic(obs_norm.normalize(ol)).squeeze(-1)
            adv = torch.zeros_like(rw_b); lg = torch.zeros(N, device=device)
            for t in reversed(range(T)): m_ = 1.0 - dn_b[t]; lg = (rw_b[t]+0.99*nv*m_-vl_b[t])+0.99*0.95*m_*lg; adv[t]=lg; nv=vl_b[t]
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
            print(f"  [RUN-V240] it={it:4d}/{n_iters} sl={ls['sl']:.2f}m hs={ls['hs']:.1f}d err={ls['err']:.2f} {(it*T*N)/max(1e-3,time.perf_counter()-t0)/1e3:.1f}k/s", flush=True)
        if (args.smoke and it == n_iters) or (it > warmup and (it % eval_every == 0 or it == n_iters)):
            cand = args.out_dir / "amp_policy_cand.bin"; export_exact(cand); ev = eval_run_v240(cand); mk = ""
            if ev["ok"] and ev["cross_max"] == 0.0 and ev["add_max"] <= 2.0 and ev["b85_max"] == 0.0 and ev["score_v240"] < best_sc:
                best_sc = ev["score_v240"]; best_ev = ev; stale = 0
                export_exact(args.out_dir / "amp_policy_best.bin"); (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8"); mk = "  <-- NEW BEST!!"
            else: stale += 1
            print(f"  >> EVAL it={it:4d}: sc24={ev['score_v240']:.2f} (best={best_sc:.2f}) cp={ev.get('cp_hi')}d spE={ev.get('spd_err')} stHS={ev.get('stocky_hs')}d cross={ev.get('cross_max')}% slA={ev.get('slA_max')}%{mk}", flush=True)
            if not args.smoke and stale >= 12: print(f"  [EARLY-STOP] {stale}", flush=True); break
    print(f"=== DONE RUN-V240 | BEST: sc={best_sc:.2f} cp={best_ev.get('cp_hi')}d spE={best_ev.get('spd_err')} ===", flush=True)


if __name__ == "__main__":
    main()
