"""Active-Arm Counterbalance / Outrigger Stumble Reflex Trainer (149D AMPW, GPU Warp).

Solves the EXACT measured defect of v2.3.0 impact_r8 & recovery_r4a:
  - impact_r8   @ 1.35 m/s rear hit: EARLY shY_max=5.9d, shX_max=4.4d, fr=0.053 (dead dangling arms!)
                @ front/lat hit:     LATE shZ=31.8-41.3d, cross=10-20%, b55=29.5-36.0%!
  - recovery_r4a@ 1.35 m/s rear hit: EARLY shY_max=7.3d, fr=0.042 (arms pinned at sides!)

Biomechanical design (Allum 2002 / Maki & McIlroy 2006 / Pijnappels 2010, 100% L/R mirror-symmetric!):
  - Continuous disturbance gate d in [0, 1] from heading-frame velocity, COM error, angular speed & tilt.
  - When disturbed (d -> 1):
      * Front hit / backward pitch (vFwd < 0): bilateral FORWARD-UPWARD arm thrust (sy_tgt < 0, elbow bent guard)
      * Rear hit  / forward trip  (vFwd > 0): bilateral BACKWARD-UPWARD counter-pitch swing (sy_tgt > 0) + outrigger abduction
      * Lateral hit (vLat != 0):              uphill arm ABDUCTION outrigger (r_shX more -, l_shX more +)
  - When settled (d -> 0):
      * Smoothly lowers BOTH arms back to relaxed hanging sides (cross=0%, b55=0%, shZ<8d, minHD>=0.44)!
  - Optional 3-variant merged getup exit bank (calm_v5 + crisp_r90 + subdued_v6) to raise crisp/subdued FSM50 -> 50/50!
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import struct
import sys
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
from eval_master_bundle import run_50_trial_v172
from train_amp import ACT_DIM, AMP_DIM, OBS_DIM, AmpActorCritic, AmpDiscriminator, RunningNorm, build_real_amp_transitions
from train_amp_gpu import extract_heading_batch, quat_to_mat_batch
from train_amp_sym_gpu import build_act_mirror_maps, build_obs_mirror_maps
from train_specialists_16h_gpu import SpecialistEnv, eval_impact, eval_recovery


def eval_reflex_arms(pol_bin: Path, mode: str, exits_npz: Path, check_fsm: bool = False) -> dict:
    m = D.build_archetype_model(1.0, 1.0)
    sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
    mf = np.abs(m.actuator_forcerange[:, 1]).astype(np.float32)
    pol = D.FastAmpw(pol_bin)

    base = eval_impact(pol_bin) if mode == "impact" else eval_recovery(pol_bin, exits_npz)

    # Measure EARLY (0-0.70s) active arm reflex vs LATE (1.30s+) relaxed standing across 8-dir 0.95 & 1.35 m/s!
    early_sy, early_sx, early_fr, early_sym_dir = [], [], [], []
    late_cross, late_b55, late_add, late_shz, late_hd = [], [], [], [], []
    kick_fells = 0
    for mag in (0.95, 1.35):
        for deg in range(0, 360, 45):
            r = math.radians(deg)
            vx0, vy0 = mag * math.cos(r), mag * math.sin(r)
            d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
            d.qpos[2] = 0.922; d.qpos[3] = 1.0; d.qvel[0] = vx0; d.qvel[1] = vy0
            mujoco.mj_forward(m, d)
            pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
            sy_e, sx_e, fr_e = [], [], []; hl = []; fell = False
            for s in range(160):
                mt = D.get_metrics(m, d, sids, cb, 1.0, 1.0)
                if mt["upZ"] < 0.48 or mt["pzN"] < 0.48:
                    fell = True; break
                pa[:] = pol.forward(D.build_obs(d, sids, pa, 0.0, 0.0, 1.0))
                for _ in range(4):
                    fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
                q = d.qpos[7:40]; fr = np.abs(d.actuator_force) / np.maximum(mf, 1.0)
                if s < 35:
                    sy_e.append([np.degrees(q[D.J_RSY]), np.degrees(q[D.J_LSY])])
                    sx_e.append([np.degrees(q[D.J_RSX]), np.degrees(q[D.J_LSX])])
                    fr_e.append(float(np.mean(fr[[D.J_RSY,D.J_RSX,D.J_RSZ,D.J_REL,D.J_LSY,D.J_LSX,D.J_LSZ,D.J_LEL]])))
                elif s >= 65:
                    hl.append(dict(q=q.copy(), act=pa.copy(), fr=fr.copy(), mt=mt))
            if fell:
                kick_fells += 1; continue
            sy_a = np.array(sy_e); sx_a = np.array(sx_e)
            early_sy.append(float(np.max(np.abs(sy_a))))
            early_sx.append(float(np.max(np.abs(sx_a))))
            early_fr.append(float(np.mean(fr_e)))
            # Check directional correctness on pure front/rear/lat 1.35 m/s hits!
            if mag >= 1.30:
                if abs(vx0) > 1.2:
                    mean_sy = float(np.mean(sy_a[5:25]))
                    # rear hit (vx0>0) -> sy>0; front hit (vx0<0) -> sy<0
                    early_sym_dir.append(1.0 if (mean_sy * vx0 > 2.0) else 0.0)
                elif abs(vy0) > 1.2:
                    # pushed left (vy0>0) -> r_shX more neg; pushed right -> l_shX more pos
                    rsx_m = float(np.mean(sx_a[5:25, 0])); lsx_m = float(np.mean(sx_a[5:25, 1]))
                    early_sym_dir.append(1.0 if ((vy0 > 0 and rsx_m < -15.0) or (vy0 < 0 and lsx_m > 15.0)) else 0.0)
            if hl:
                al = D.arm_stats(hl)
                late_cross.append(al["cross"]); late_b55.append(al["bent55"])
                late_add.append(al["sh_add"]); late_shz.append(max(abs(float(al["rsz"])), abs(float(al["lsz"]))))
                late_hd.append(al["min_hd"])

    # Also test getup exit arm cleanliness for recovery!
    ex_cross = 0.0; ex_b55 = 0.0; ex_add = 0.0; ex_hd = 0.5
    if mode == "recovery":
        ex = np.load(str(exits_npz))
        qps, qvs = ex["qpos"], ex["qvel"]
        he = []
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
                if s >= 55: he.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=np.abs(d.actuator_force)/np.maximum(mf,1), mt=mt))
        if he:
            ae = D.arm_stats(he)
            ex_cross = ae["cross"]; ex_b55 = ae["bent55"]; ex_add = ae["sh_add"]; ex_hd = ae["min_hd"]

    base.update(
        early_sy=round(float(np.mean(early_sy)) if early_sy else 0.0, 1),
        early_sx=round(float(np.mean(early_sx)) if early_sx else 0.0, 1),
        early_fr=round(float(np.mean(early_fr)) if early_fr else 0.0, 3),
        dir_ok=round(float(np.mean(early_sym_dir)) if early_sym_dir else 0.0, 2),
        late_cross=round(float(np.mean(late_cross)) if late_cross else 100.0, 1),
        late_b55=round(float(np.mean(late_b55)) if late_b55 else 100.0, 1),
        late_add=round(float(np.mean(late_add)) if late_add else 100.0, 1),
        late_shz=round(float(np.mean(late_shz)) if late_shz else 90.0, 1),
        late_hd=round(float(np.min(late_hd)) if late_hd else 0.0, 2),
        ex_cross=round(ex_cross, 1), ex_b55=round(ex_b55, 1), ex_add=round(ex_add, 1), ex_hd=round(ex_hd, 2),
        kick_fells_r=kick_fells,
    )

    if check_fsm:
        pdir = D.POL_DIR
        pols = dict(
            getup=pdir / "getup_policy.bin", amp=pdir / "amp_policy.bin",
            recovery=pol_bin if mode == "recovery" else pdir / "recovery_policy.bin",
            impact=pol_bin if mode == "impact" else pdir / "impact_policy.bin",
            stop=pdir / "stop_policy.bin",
        )
        fsm = run_50_trial_v172(pols)
        base["fsm50_tot"] = fsm["total"]; base["fsm50_rf"] = fsm["total_rf"]
    return base


def score_reflex(mode: str, ev: dict) -> tuple:
    # Balance BOTH: (1) active reflexive arms early (capped at natural 48d so zero crazy flailing!),
    # (2) crystal-clean relaxed hanging arms after settling!
    sy_gain = min(ev["early_sy"], 46.0)
    sx_gain = min(ev["early_sx"], 44.0)
    reflex_sc = 0.55 * sy_gain + 0.55 * sx_gain + 18.0 * ev["dir_ok"] + 120.0 * min(ev["early_fr"], 0.24)
    late_pen = (ev["late_cross"] * 1.4 + ev["late_b55"] * 0.9 + ev["late_add"] * 0.8
                + max(0.0, ev["late_shz"] - 8.0) * 1.1)
    if mode == "recovery":
        late_pen += ev["ex_cross"] * 1.6 + ev["ex_b55"] * 1.0 + ev["ex_add"] * 0.8
        clean_ok = int(ev["late_cross"] <= 6.0 and ev["late_b55"] <= 8.0 and ev["ex_cross"] <= 5.0 and ev["ex_b55"] <= 8.0)
        fsm_ok = int(ev.get("fsm50_tot", 50) >= 50 and ev.get("fsm50_rf", 0) == 0)
        surv_ok = int(ev["ex_surv"] >= ev["ex_n"] and ev["kick_surv"] >= 31)
        return (surv_ok, fsm_ok, clean_ok, round(reflex_sc - late_pen, 2), ev["kick_surv"], -ev["settle_med"])
    else:
        stops = int(ev["ws_end_h"] < 0.16 and ev["rh_end_h"] < 0.16 and ev["fh_end_h"] < 0.16)
        upright = int(ev["fh_min_tp"] > -20.0 and ev["fh_end_tp"] < 10.0 and ev["ws_tp"] < 14.5)
        clean_ok = int(ev["late_cross"] <= 6.0 and ev["late_b55"] <= 10.0 and ev["late_shz"] <= 14.0)
        fsm_ok = int(ev.get("fsm50_tot", 50) >= 50 and ev.get("fsm50_rf", 0) == 0)
        return (int(ev["surv"] >= 24), fsm_ok, stops, upright, clean_ok, round(reflex_sc - late_pen, 2), -ev["fh_arch"], -ev["ws_stop"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["impact", "recovery"], required=True)
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--getup-exits", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--total-steps", type=int, default=85_000_000)
    ap.add_argument("--lr", type=float, default=2.2e-5)
    ap.add_argument("--reflex-w", type=float, default=0.45)
    ap.add_argument("--calm-w", type=float, default=0.42)
    ap.add_argument("--sym-w", type=float, default=1.2)
    ap.add_argument("--amp-w", type=float, default=0.04)
    ap.add_argument("--kick-max", type=float, default=1.65)
    ap.add_argument("--exit-frac", type=float, default=0.58)
    ap.add_argument("--check-fsm", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=70.0)
    ap.add_argument("--eval-every", type=int, default=120)
    ap.add_argument("--seed", type=int, default=10101)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda"); args.out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"; clips_bin = root / "data" / "phc_clips.bin"

    env = SpecialistEnv(args.mode, xml_path, clips_bin, args.getup_exits, args.nworld, device,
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
        model.log_std.fill_(-1.42)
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

    base_ev = eval_reflex_arms(args.init_bin, args.mode, args.getup_exits, check_fsm=args.check_fsm)
    best_ev = base_ev; best_sc = score_reflex(args.mode, base_ev)
    export_exact(args.out_dir / "amp_policy_best.bin")
    (args.out_dir / "best_metrics.json").write_text(json.dumps(base_ev, indent=2), encoding="utf-8")
    print(f"=== BASE [{args.mode}-REFLEX] ({args.init_bin.name}): sc={best_sc} | {base_ev} ===", flush=True)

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
            ca, r_base, dn, ls = env.step_spine(a, spine_w=0.32)
            # Undo SpineStumbleEnv's unconditional relaxed-arm term effect by overriding with dynamic reflex vs calm arms!
            ppos = env.qpos[:, 0:3]; pquat = env.qpos[:, 3:7]; R = quat_to_mat_batch(pquat)
            up_z = R[:, 2, 2]; ch, sh = extract_heading_batch(pquat)
            vx, vy = env.qvel[:, 0], env.qvel[:, 1]
            vf = vx * ch + vy * sh; vl = -vx * sh + vy * ch
            vxy = torch.hypot(vx, vy); aspd = torch.hypot(env.qvel[:, 3], env.qvel[:, 4])
            rf = env.site_xpos[:, env.rf_sid, :]; lf = env.site_xpos[:, env.lf_sid, :]
            cdx = ppos[:, 0] - 0.5 * (rf[:, 0] + lf[:, 0]); cdy = ppos[:, 1] - 0.5 * (rf[:, 1] + lf[:, 1])
            ef = cdx * ch + cdy * sh; el_c = -cdx * sh + cdy * ch

            # Continuous disturbance intensity: 0 when calmly standing, 1 during sharp push/stumble!
            disturb = torch.clamp(
                (vxy - 0.18).clamp(min=0.0) * 1.15
                + (ef.abs() + el_c.abs() - 0.05).clamp(min=0.0) * 4.5
                + (aspd - 0.55).clamp(min=0.0) * 0.45
                + (0.96 - up_z).clamp(min=0.0) * 4.0,
                0.0, 1.0,
            )
            calm_g = (1.0 - disturb) * torch.clamp((up_z - 0.72) / 0.20, 0.0, 1.0)
            rsy, rsx, rsz, rel, lsy, lsx, lsz, lel = [env.qpos[:, q] for q in arm_qa]

            # Active directional counterbalance targets (100% L/R mirror-symmetric!)
            # Front hit (vf<0) -> arms thrust FORWARD-UPWARD (sy < 0)
            # Rear hit  (vf>0) -> arms swing BACKWARD-UPWARD (sy > 0) + outrigger flare
            sy_tgt = torch.clamp(0.78 * vf + 2.8 * ef, -1.05, 0.72)
            # Lateral hit: vl>0 (pushed left) -> right arm (uphill) flares more negative!
            # vl<0 (pushed right) -> left arm (uphill) flares more positive!
            rsx_tgt = (-0.11 - 0.42 * disturb - 0.48 * torch.clamp(vl, min=0.0, max=1.0)).clamp(-1.05, -0.06)
            lsx_tgt = ( 0.11 + 0.42 * disturb + 0.48 * torch.clamp(-vl, min=0.0, max=1.0)).clamp( 0.06,  1.05)
            el_tgt = -0.18 - 0.50 * disturb  # -10d calm -> -39d athletic reflex guard!

            r_reflex = disturb * args.reflex_w * (
                0.36 * torch.exp(-5.0 * ((rsy - sy_tgt).pow(2) + (lsy - sy_tgt).pow(2)))
                + 0.34 * torch.exp(-6.0 * ((rsx - rsx_tgt).pow(2) + (lsx - lsx_tgt).pow(2)))
                + 0.16 * torch.exp(-8.0 * ((rel - el_tgt).pow(2) + (lel - el_tgt).pow(2)))
                + 0.14 * torch.exp(-14.0 * (rsz.pow(2) + lsz.pow(2)))
            )

            # Relaxed hanging arms + strict midline clearance when settled (d -> 0)!
            r_calm_arms = calm_g * args.calm_w * (
                0.28 * torch.exp(-6.0 * ((rsy - 0.04).pow(2) + (lsy - 0.04).pow(2)))
                + 0.24 * torch.exp(-10.0 * ((rsx + 0.12).pow(2) + (lsx - 0.12).pow(2)))
                + 0.24 * torch.exp(-16.0 * (rsz.pow(2) + lsz.pow(2)))
                + 0.24 * torch.exp(-8.0 * ((rel + 0.18).pow(2) + (lel + 0.18).pow(2)))
            )
            cc = env.site_xpos[:, cs_sid, :]; rh = env.site_xpos[:, rh_sid, :]; lh = env.site_xpos[:, lh_sid, :]
            hd = torch.norm(rh - lh, dim=-1)
            rh_y = -(rh[:, 0] - cc[:, 0]) * sh + (rh[:, 1] - cc[:, 1]) * ch
            lh_y = -(lh[:, 0] - cc[:, 0]) * sh + (lh[:, 1] - cc[:, 1]) * ch
            # Always keep forearms uncrossed & neutral shZ; penalize elbow fold hard when calm!
            pen_cross = (
                torch.clamp(0.32 - hd, min=0.0) * 1.1
                + (torch.clamp(rh_y + 0.06, min=0.0) + torch.clamp(0.06 - lh_y, min=0.0)) * 0.9
                + (torch.clamp(rsz.abs() - 0.20, min=0.0) + torch.clamp(lsz.abs() - 0.20, min=0.0)) * 0.85
            )
            pen_calm = calm_g * (
                (torch.clamp(rsx + 0.02, min=0.0) + torch.clamp(0.02 - lsx, min=0.0)) * 0.9
                + (torch.clamp(-rel - 0.48, min=0.0) + torch.clamp(-lel - 0.48, min=0.0)) * 0.8
            )
            ab_y = env.qpos[:, env.ab_y_qa]; ch_y = env.qpos[:, env.ch_y_qa]
            arch_pen = 0.45 * torch.clamp(-(ab_y + ch_y) - 0.14, min=0.0).pow(2)
            r_stop_boost = 0.34 * torch.exp(-9.0 * vxy.pow(2)) - 0.15 * vxy.clamp(max=2.5)
            r_task = r_base + r_stop_boost + r_reflex + r_calm_arms - 0.45 * pen_cross - 0.50 * pen_calm - arch_pen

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
            print(f"  [{args.mode.upper()}-REFLEX] it={it:4d}/{n_iters} sp={ls['spine_deg']:.1f}d set={ls['settled']*100:.1f}% fall={ls['fall']*100:.2f}% v={ls['vxy']:.2f} {(it*T*N)/max(1e-3,time.perf_counter()-t0)/1e3:.1f}k/s", flush=True)
        if (args.smoke and it == n_iters) or (it > warmup and (it % eval_every == 0 or it == n_iters)):
            cand = args.out_dir / "amp_policy_cand.bin"; export_exact(cand)
            ev = eval_reflex_arms(cand, args.mode, args.getup_exits, check_fsm=args.check_fsm)
            sc = score_reflex(args.mode, ev); mk = ""
            if sc > best_sc:
                best_sc = sc; best_ev = ev; stale = 0
                export_exact(args.out_dir / "amp_policy_best.bin")
                (args.out_dir / "best_metrics.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
                mk = "  <-- NEW BEST!!"
            else: stale += 1
            print(f"  >> EVAL [{args.mode}-REFLEX] it={it:4d}: early={ev['early_sy']}/{ev['early_sx']}d fr={ev['early_fr']} dir={ev['dir_ok']} | late=x{ev['late_cross']}%/b{ev['late_b55']}%/z{ev['late_shz']}d | fsm={ev.get('fsm50_tot','-')}/{ev.get('fsm50_rf','-')}{mk}", flush=True)
            if not args.smoke and stale >= 12: print(f"  [EARLY-STOP] {stale}", flush=True); break
    print(f"=== DONE [{args.mode}-REFLEX] | BEST: {best_ev} ===", flush=True)


if __name__ == "__main__":
    main()
