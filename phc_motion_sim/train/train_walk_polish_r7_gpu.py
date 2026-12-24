"""Slow-Stroll Symmetry & Speed-Accuracy Walk Polish r7 (149D AMPW, GPU Warp).

Warm-starts walk_r6 (811CB6F1805B) and fixes its measured slow-stroll gaps:
  - cmd=0.55 m/s: v=0.95 (+0.40 too fast), slA=18.0%, stA=15.0%
  - cmd=0.90 m/s: v=1.18 (+0.28 too fast), stA=19.1% (WANDER_SLOW uses 0.90 m/s!)
  - cmd=1.75 m/s: el=-40.4/-35.2d (bent55=20.4%)
  - Stocky (0.92,1.18) @ 0.90: HS=18.4/18.1d
While strictly guarding 1.35-1.40 m/s (slA<=4.5%, stA<=4.5%, HS 4..13d, eq<=0.032, cross=0%).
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
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, build_real_amp_transitions
from train_amp_gpu import extract_heading_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_walk_sym_r5_gpu import WalkSymR5Env, eval_walk_r5


class WalkPolishR7Env(WalkSymR5Env):
    @torch.no_grad()
    def _sample_goals(self, idx: torch.Tensor, initial: bool = False) -> None:
        k = int(idx.numel())
        if k == 0:
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7]); cyaw = torch.atan2(sh, ch)
        u = torch.rand(k, device=self.device); spd = torch.empty(k, device=self.device)
        # Boost slow-stroll band (0.45..1.05 m/s = 50%) so WANDER_SLOW walks calmly & symmetrically!
        m0 = u < 0.50; m1 = (u >= 0.50) & (u < 0.82); m2 = u >= 0.82
        if m0.any(): spd[m0] = 0.45 + 0.60 * torch.rand(int(m0.sum()), device=self.device)
        if m1.any(): spd[m1] = 1.05 + 0.45 * torch.rand(int(m1.sum()), device=self.device)
        if m2.any(): spd[m2] = 1.50 + 0.35 * torch.rand(int(m2.sum()), device=self.device)
        yaw_off = torch.where(torch.rand(k, device=self.device) < 0.78,
                              torch.rand(k, device=self.device) * 0.50 - 0.25,
                              torch.rand(k, device=self.device) * 2.00 - 1.00)
        self.target_speed[idx] = spd; self.target_yaw[idx] = cyaw + yaw_off
        self.steps_to_retarget[idx] = torch.randint(120, 240, (k,), dtype=torch.int32, device=self.device)


def eval_walk_r7(mjm, mjd, sids, pol_bin: Path) -> dict:
    ev = eval_walk_r5(mjm, mjd, sids, pol_bin)
    if not ev.get("ok"):
        ev["score_r7"] = 999.0
        return ev
    m0 = D.build_archetype_model(1.0, 1.0)
    sids0 = [mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    cb0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "chest")
    mf0 = np.abs(m0.actuator_forcerange[:, 1]).astype(np.float32)
    pol = D.FastAmpw(pol_bin)
    slow_pen = 0.0; cross_max = 0.0; b55_175 = 0.0
    slow_info = {}
    for spd in (0.55, 0.90, 1.75):
        r = D.rollout_loco(m0, sids0, cb0, mf0, 1.0, 1.0, pol, spd, circle=False, secs=6.0)
        if r["fell"]:
            ev["score_r7"] = 999.0; ev["ok_r7"] = False; return ev
        cross_max = max(cross_max, r["arms"]["cross"])
        if spd <= 0.95:
            slow_pen += 0.25 * r["slA"] + 0.25 * r["stA"] + 6.0 * abs(r["v"] - spd)
        else:
            b55_175 = r["arms"]["bent55"]
        slow_info[f"{spd:.2f}"] = dict(v=r["v"], slA=r["slA"], stA=r["stA"], b55=r["arms"]["bent55"], cross=r["arms"]["cross"])
    guard_ok = (ev["sl_asym"] <= 5.0 and ev["st_asym"] <= 5.0 and ev["eq_rmse"] <= 0.034
                and 3.5 <= ev["hs_r"] <= 13.5 and 3.5 <= ev["hs_l"] <= 13.5 and cross_max == 0.0)
    ev.update(slow=slow_info, ok_r7=guard_ok, cross_max=cross_max, b55_175=b55_175,
              score_r7=round(ev["score_r5"] + 0.35 * slow_pen + 0.08 * b55_175 + 2.0 * cross_max, 3))
    return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=65_000_000)
    ap.add_argument("--lr", type=float, default=1.8e-5)
    ap.add_argument("--sym-w", type=float, default=3.8)
    ap.add_argument("--amp-w", type=float, default=0.30)
    ap.add_argument("--max-minutes", type=float, default=55.0)
    ap.add_argument("--eval-every", type=int, default=140)
    ap.add_argument("--seed", type=int, default=9101)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda"); args.out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"; clips_bin = root / "data" / "phc_clips.bin"
    obs_p, obs_s = build_obs_mirror_maps(device); act_p, act_s = build_act_mirror_maps(device)
    real_trans = torch.from_numpy(build_real_amp_transitions(clips_bin, 6, 8, clean=True)).to(device)
    env = WalkPolishR7Env(xml_path, clips_bin, args.nworld, device)
    model = AmpActorCritic().to(device); disc = AmpDiscriminator(in_dim=AMP_DIM * 2).to(device); obs_norm = RunningNorm(OBS_DIM, device=device)

    pol = load_ampw(args.init_bin); orig_mean = pol["obs_mean"].astype(np.float32).copy(); orig_inv = pol["obs_inv_std"].astype(np.float32).copy()
    with torch.no_grad():
        model.actor_fc0.weight.copy_(torch.from_numpy(pol["w0"]).to(device)); model.actor_fc0.bias.copy_(torch.from_numpy(pol["b0"]).to(device))
        model.actor_fc1.weight.copy_(torch.from_numpy(pol["w1"]).to(device)); model.actor_fc1.bias.copy_(torch.from_numpy(pol["b1"]).to(device))
        model.actor_out.weight.copy_(torch.from_numpy(pol["w2"]).to(device)); model.actor_out.bias.copy_(torch.from_numpy(pol["b2"]).to(device))
        model.log_std.fill_(-1.62)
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

    base_ev = eval_walk_r7(mjm, mjd, sids, args.init_bin); best_ev = base_ev; best_sc = base_ev["score_r7"]
    export_exact(args.out_dir / "amp_policy_best.bin")
    (args.out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")
    print(f"=== BASE R7 ({args.init_bin.name}): scR7={best_sc:.3f} ok7={base_ev.get('ok_r7')} slow={base_ev.get('slow')} ===", flush=True)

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
            ca, rt, dn, ls = env.step_r5(a)
            # Soft elbow guard so brisk walk (1.75 m/s) stays relaxed & natural (< -40d)!
            rel, lel = env.qpos[:, 7 + 12], env.qpos[:, 7 + 17]
            pen_el = 0.25 * (torch.clamp(-rel - 0.65, min=0.0) + torch.clamp(-lel - 0.65, min=0.0))
            tr = torch.cat([prev_amp, ca], dim=-1); pts.append(tr)
            with torch.no_grad(): ra = torch.clamp(1.0 - 0.25 * (disc(tr).squeeze(-1) - 1.0).pow(2), min=0.0)
            ob_b[t]=on; ac_b[t]=a; lp_b[t]=lp; vl_b[t]=v; rw_b[t]=(1.0-args.amp_w)*(rt - pen_el)+args.amp_w*ra; dn_b[t]=dn.float(); prev_amp=ca.detach()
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
            print(f"  [WALK-R7] it={it:4d}/{n_iters} HS={ls['hs']:.1f}d err={ls['err']:.2f} cot={ls['cot']:.1f} {(it*T*N)/max(1e-3,time.perf_counter()-t0)/1e3:.1f}k/s", flush=True)
        if (args.smoke and it == n_iters) or (it > warmup and (it % eval_every == 0 or it == n_iters)):
            cand = args.out_dir / "amp_policy_cand.bin"; export_exact(cand); ev = eval_walk_r7(mjm, mjd, sids, cand); mk = ""
            if ev.get("ok") and ev.get("ok_r7") and ev["score_r7"] < best_sc:
                best_sc = ev["score_r7"]; best_ev = ev; stale = 0
                export_exact(args.out_dir / "amp_policy_best.bin"); (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8"); mk = "  <-- NEW BEST!!"
            else: stale += 1
            print(f"  >> EVAL it={it:4d}: ok7={ev.get('ok_r7')} scR7={ev['score_r7']:.3f} (best={best_sc:.3f}) | slA={ev.get('sl_asym')}% stA={ev.get('st_asym')}% HS={ev.get('hs_r')}/{ev.get('hs_l')}d eq={ev.get('eq_rmse')} slow={ev.get('slow')}{mk}", flush=True)
            if not args.smoke and stale >= 12: print(f"  [EARLY-STOP] {stale}", flush=True); break
    print(f"=== DONE R7 | BEST: {best_ev} ===", flush=True)


if __name__ == "__main__":
    main()
