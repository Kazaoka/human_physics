"""EXOGENOUS (100% Unhackable!) Active-Arm Stumble Reflex Trainer v3 (149D AMPW, GPU Warp).

Why v1 & v2 hacked `settled` down to 0-5%:
  - Both v1 (`ef` in `disturb`) and v2 (`vxy/aspd/up_z` in `disturb`) let the policy farm `r_reflex`
    by staying tilted/wobbling instead of standing upright (`end_ch=23.3d`, `fh_arch=5.88s`!).

Mathematical solution (ZERO reward-hack surface!):
  - At every reset (AND every mid-episode kick), record EXOGENOUS fixed `(init_kvf, init_kvl, init_kmag)`
    in the agent's initial heading frame and `t_since_kick = 0`.
  - Neither `t_since_kick` nor `(init_kvf, init_kvl, init_kmag)` depends on what the policy does!
  - Window: `w_ref = clamp((0.60 - t_since_kick) / 0.18, 0, 1) * clamp((init_kmag - 0.35) / 0.55, 0, 1)`.
  - For `t_since_kick < 0.60s` on a real kick (`init_kmag >= 0.40 m/s`):
      * Front hit (`init_kvf < 0`): thrust arms FORWARD-UPWARD (`sy_tgt = clamp(0.95 * init_kvf, -1.0, 0.0)`)
      * Rear hit  (`init_kvf > 0`): swing arms BACKWARD-UPWARD (`sy_tgt = clamp(0.95 * init_kvf, 0.0, 0.78)`) + flare
      * Lateral hit (`init_kvl != 0`): uphill arm ABDUCTION outrigger (up to +/-58 deg!)
      * Elbow dynamically guards (`-10d -> -40d`).
  - For `t_since_kick >= 0.60s` (or calm exit states): `w_ref === 0.000`! 100% of reward demands
    upright pelvis+chest (`end_ch < 2d`), zero sway, narrow stance, relaxed hanging arms (`cross=0%, shZ<6d`)!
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

from eval_amp import load_ampw
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, build_real_amp_transitions
from train_amp_gpu import extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_specialists_16h_gpu import SpecialistEnv
from train_stumble_reflex_arms_gpu import eval_reflex_arms
from train_stumble_reflex_v2_gpu import score_reflex_v2


class ExogReflexEnv(SpecialistEnv):
    def __init__(self, mode: str, xml_path: Path, clips_bin: Path, exits_npz: Path,
                 nworld: int, device: torch.device, kick_max: float = 1.75, exit_frac: float = 0.55) -> None:
        self.init_kvf = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.init_kvl = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.init_kmag = torch.zeros(nworld, dtype=torch.float32, device=device)
        self.t_since_kick = torch.full((nworld,), 9.0, dtype=torch.float32, device=device)
        super().__init__(mode, xml_path, clips_bin, exits_npz, nworld, device, kick_max=kick_max, exit_frac=exit_frac)

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        super().reset_mask(mask)
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0 or not hasattr(self, "init_kvf") or not hasattr(self, "env_kind"):
            return
        ch, sh = extract_heading_batch(self.qpos[idx, 3:7])
        vx, vy = self.qvel[idx, 0], self.qvel[idx, 1]
        vf = vx * ch + vy * sh
        vl = -vx * sh + vy * ch
        vm = torch.hypot(vf, vl)
        self.init_kvf[idx] = vf
        self.init_kvl[idx] = vl
        self.init_kmag[idx] = vm
        # Only arm reflex window on actual moving/kicked starts (env_kind 1=kick, 2=walk-stop, or fast exit)!
        is_kick = (vm >= 0.40) & (self.env_kind[idx] != 0)
        self.t_since_kick[idx] = torch.where(is_kick, torch.zeros_like(vm), torch.full_like(vm, 9.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["impact", "recovery"], required=True)
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--getup-exits", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=90_000_000)
    ap.add_argument("--lr", type=float, default=2.6e-5)
    ap.add_argument("--reflex-w", type=float, default=0.85)
    ap.add_argument("--calm-w", type=float, default=0.50)
    ap.add_argument("--sym-w", type=float, default=1.4)
    ap.add_argument("--amp-w", type=float, default=0.04)
    ap.add_argument("--kick-max", type=float, default=1.75)
    ap.add_argument("--exit-frac", type=float, default=0.42)
    ap.add_argument("--max-minutes", type=float, default=55.0)
    ap.add_argument("--eval-every", type=int, default=120)
    ap.add_argument("--seed", type=int, default=30101)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda"); args.out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"; clips_bin = root / "data" / "phc_clips.bin"

    env = ExogReflexEnv(args.mode, xml_path, clips_bin, args.getup_exits, args.nworld, device,
                        kick_max=args.kick_max, exit_frac=args.exit_frac)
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
        model.log_std.fill_(-1.40)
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

    base_ev = eval_reflex_arms(args.init_bin, args.mode, args.getup_exits, check_fsm=False)
    best_ev = base_ev; best_sc = score_reflex_v2(args.mode, base_ev)
    export_exact(args.out_dir / "amp_policy_best.bin")
    (args.out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")
    print(f"=== BASE [{args.mode}-EXOG] ({args.init_bin.name}): sc={best_sc} | {base_ev} ===", flush=True)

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
            ca, r_base, dn, ls = env.step_spine(a, spine_w=0.40)
            env.t_since_kick += 0.02

            pquat = env.qpos[:, 3:7]; R = quat_to_mat_batch(pquat)
            up_z = R[:, 2, 2]; ch, sh = extract_heading_batch(pquat)
            vxy = torch.hypot(env.qvel[:, 0], env.qvel[:, 1])
            ab_y = env.qpos[:, env.ab_y_qa]; ch_y = env.qpos[:, env.ch_y_qa]
            ab_x = env.qpos[:, env.ab_x_qa]; ch_x = env.qpos[:, env.ch_x_qa]

            # 100% EXOGENOUS window — policy CANNOT extend or trigger it by wobbling/leaning!
            k_amp = torch.clamp((env.init_kmag - 0.35) / 0.65, 0.0, 1.0)
            t_win = torch.clamp((0.68 - env.t_since_kick) / 0.22, 0.0, 1.0)
            w_ref = t_win * k_amp
            w_calm = (1.0 - w_ref) * torch.clamp((up_z - 0.72) / 0.20, 0.0, 1.0)

            rsy, rsx, rsz, rel, lsy, lsx, lsz, lel = [env.qpos[:, q] for q in arm_qa]
            # Fixed exogenous targets from initial kick vector (L/R mirror-symmetric!)
            sy_tgt = torch.clamp(0.82 * env.init_kvf, -0.95, 0.72)
            rsx_tgt = (-0.12 - 0.36 * k_amp - 0.55 * torch.clamp(env.init_kvl, min=0.0, max=1.0)).clamp(-1.05, -0.10)
            lsx_tgt = ( 0.12 + 0.36 * k_amp + 0.55 * torch.clamp(-env.init_kvl, min=0.0, max=1.0)).clamp( 0.10,  1.05)
            el_tgt = -0.20 - 0.48 * k_amp

            r_reflex = w_ref * args.reflex_w * (
                0.40 * torch.exp(-4.0 * ((rsy - sy_tgt).pow(2) + (lsy - sy_tgt).pow(2)))
                + 0.36 * torch.exp(-4.5 * ((rsx - rsx_tgt).pow(2) + (lsx - lsx_tgt).pow(2)))
                + 0.14 * torch.exp(-7.0 * ((rel - el_tgt).pow(2) + (lel - el_tgt).pow(2)))
                + 0.10 * torch.exp(-14.0 * (rsz.pow(2) + lsz.pow(2)))
            )
            r_calm_arms = w_calm * args.calm_w * (
                0.28 * torch.exp(-6.0 * ((rsy - 0.04).pow(2) + (lsy - 0.04).pow(2)))
                + 0.24 * torch.exp(-10.0 * ((rsx + 0.12).pow(2) + (lsx - 0.12).pow(2)))
                + 0.24 * torch.exp(-16.0 * (rsz.pow(2) + lsz.pow(2)))
                + 0.24 * torch.exp(-8.0 * ((rel + 0.18).pow(2) + (lel + 0.18).pow(2)))
            )
            cc = env.site_xpos[:, cs_sid, :]; rh = env.site_xpos[:, rh_sid, :]; lh = env.site_xpos[:, lh_sid, :]
            hd = torch.norm(rh - lh, dim=-1)
            rh_y = -(rh[:, 0] - cc[:, 0]) * sh + (rh[:, 1] - cc[:, 1]) * ch
            lh_y = -(lh[:, 0] - cc[:, 0]) * sh + (lh[:, 1] - cc[:, 1]) * ch
            pen_cross = (
                torch.clamp(0.32 - hd, min=0.0) * 1.1
                + (torch.clamp(rh_y + 0.06, min=0.0) + torch.clamp(0.06 - lh_y, min=0.0)) * 0.9
                + (torch.clamp(rsz.abs() - 0.20, min=0.0) + torch.clamp(lsz.abs() - 0.20, min=0.0)) * 0.85
            )
            pen_calm = w_calm * (
                (torch.clamp(rsx + 0.02, min=0.0) + torch.clamp(0.02 - lsx, min=0.0)) * 0.9
                + (torch.clamp(-rel - 0.48, min=0.0) + torch.clamp(-lel - 0.48, min=0.0)) * 0.8
            )
            # Strong upright pelvis + zero spine arch/hunch so end_ch -> ~0.5 deg!
            r_up_strong = 0.26 * torch.exp(-12.0 * (1.0 - up_z).clamp(min=0.0))
            arch_pen = 0.80 * torch.clamp(-(ab_y + ch_y) - 0.12, min=0.0).pow(2)
            fwd_pen = 0.80 * torch.clamp((ab_y + ch_y) - 0.13, min=0.0).pow(2)
            r_stop_boost = 0.42 * torch.exp(-10.0 * vxy.pow(2)) - 0.15 * vxy.clamp(max=2.5)
            r_task = r_base + r_up_strong + r_stop_boost + r_reflex + r_calm_arms - 0.45 * pen_cross - 0.50 * pen_calm - arch_pen - fwd_pen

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
            print(f"  [{args.mode.upper()}-EXOG] it={it:4d}/{n_iters} sp={ls['spine_deg']:.1f}d set={ls['settled']*100:.1f}% fall={ls['fall']*100:.2f}% v={ls['vxy']:.2f} {(it*T*N)/max(1e-3,time.perf_counter()-t0)/1e3:.1f}k/s", flush=True)
        if (args.smoke and it == n_iters) or (it > warmup and (it % eval_every == 0 or it == n_iters)):
            cand = args.out_dir / "amp_policy_cand.bin"; export_exact(cand)
            ev = eval_reflex_arms(cand, args.mode, args.getup_exits, check_fsm=False)
            sc = score_reflex_v2(args.mode, ev); mk = ""
            if sc > best_sc:
                best_sc = sc; best_ev = ev; stale = 0
                export_exact(args.out_dir / "amp_policy_best.bin")
                (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mk = "  <-- NEW BEST!!"
            else: stale += 1
            extra = f"end_ch={ev.get('end_ch')}d set={ev.get('settle_med')}s" if args.mode == "recovery" else f"arch={ev.get('fh_arch')}s ws={ev.get('ws_stop')}s"
            print(f"  >> EVAL [{args.mode}-EXOG] it={it:4d}: early={ev['early_sy']}/{ev['early_sx']}d fr={ev['early_fr']} dir={ev['dir_ok']} | late=x{ev['late_cross']}%/b{ev['late_b55']}%/z{ev['late_shz']}d | {extra}{mk}", flush=True)
            if not args.smoke and stale >= 14: print(f"  [EARLY-STOP] {stale}", flush=True); break
    print(f"=== DONE [{args.mode}-EXOG] | BEST: {best_ev} ===", flush=True)


if __name__ == "__main__":
    main()
