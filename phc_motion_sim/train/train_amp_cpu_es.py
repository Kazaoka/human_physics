"""Direct Multi-Core CPU MuJoCo 4.1.0 OpenAI-ES Polisher for Walk / Jog / Run / Turn AMP (ZERO Sim2Sim Gap!).

Biomechanically grounded fast-convergence optimizer:
  - Hard: 0 falls at Walk 1.4 / Jog 2.4 / Run 3.4 / Turns, 7/7 morph_suite, 8/8 push_test (260N)
  - Soft: exact pareto_gate.py soft_total (23 clinical gait & zero-limp metrics + Turn symmetry)
  - Human Muscle Physiology (muscle_biomech.py):
      * Margaria/Falisse Metabolic Cost of Transport (CoT -> straight-knee inverted pendulum economy!)
      * Crowninshield & Brand (1981) cubic muscle endurance / quadriceps knee-extension fatigue
      * Hill Force-Velocity dynamic torque ceiling & asymmetric ankle dorsiflexion guard
      * Uno, Kawato & Suzuki (1989) Minimum Torque-Change (RFD smoothness)
  - Adaptive Fast-Convergence Controls:
      * --focus {balanced, knee_economy, smooth_power, symmetry_turn}: targets diagnosed bottleneck
      * --layers {head, last2}: unfreezes (w1, b1, w2, b2) when head-only plateaus
      * --patience N: early-stop after N eval intervals without improvement so autonomous loop escalates immediately
      * Adaptive 1/5th-rule sigma guard when population survival drops
  - 100% Pure Physics (0.0N external forces at eval), 100% identical AMPW binary format!
"""

from __future__ import annotations

import os
for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import struct
import time

import mujoco
import numpy as np

from audit_biomechanics import build_cmu_reference, get_amp_mirror_maps_np, rank_worst_regions, rollout_amp, rollout_amp_turns
from eval_amp import KEYPOINT_SITES, apply_morphology, load_ampw, run_demo
from pareto_gate import CHAMP_JSON, MIN_SPEEDS, morph_suite, push_test, soft_z, turn_soft_z

MAGIC_AMPW = b"AMPW"
SPEEDS = [("Walk", 1.4), ("Jog", 2.4), ("Run", 3.4)]
W1_SIGMA_RATIO = 0.25
# 2 toughest morphology/terrain guards so multi-layer (last2) ES NEVER drifts off 7/7 morph_suite!
_AMP_MORPH_GUARDS = [
    (1.00, 1.00, 0.75, 1.00, 0.0),   # Weak muscles (0.75x)
    (1.00, 1.00, 1.00, 0.55, 0.0),   # Slippery floor (fric=0.55)
]

_W_MODEL = None
_W_DATA = None
_W_SIDS = None
_W_REFS = None
_W_BASE = None
_W_BASE_MODEL = None
_W_CHAMP_Z = None
_W_FOCUS = "balanced"
_W_LAYERS = "head"


def _save_ampw_dict(pol: dict, out_path: Path) -> None:
    h1, obs_d = pol["w0"].shape
    h2 = pol["w1"].shape[0]
    act_d = pol["w2"].shape[0]
    with out_path.open("wb") as f:
        f.write(MAGIC_AMPW)
        f.write(struct.pack("<IIII", obs_d, h1, h2, act_d))
        for k in ("obs_mean", "obs_inv_std", "w0", "b0", "w1", "b1", "w2", "b2"):
            f.write(np.ascontiguousarray(pol[k], dtype="<f4").tobytes())


def _init_worker(root_str: str, base_bin_str: str, champ_z_json: str, focus: str, layers: str) -> None:
    global _W_MODEL, _W_DATA, _W_SIDS, _W_REFS, _W_BASE, _W_BASE_MODEL, _W_CHAMP_Z, _W_FOCUS, _W_LAYERS
    root = Path(root_str)
    _W_MODEL = mujoco.MjModel.from_xml_path(str(root / "models" / "phc_humanoid.xml"))
    _W_DATA = mujoco.MjData(_W_MODEL)
    _W_SIDS = [mujoco.mj_name2id(_W_MODEL, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    _W_REFS = build_cmu_reference(_W_MODEL, _W_DATA, _W_SIDS, root)
    _W_BASE = load_ampw(Path(base_bin_str))
    _W_BASE["mirror_eq"] = get_amp_mirror_maps_np()
    _W_BASE_MODEL = {
        "body_pos": _W_MODEL.body_pos.copy(), "body_mass": _W_MODEL.body_mass.copy(),
        "body_inertia": _W_MODEL.body_inertia.copy(), "geom_pos": _W_MODEL.geom_pos.copy(),
        "geom_size": _W_MODEL.geom_size.copy(), "site_pos": _W_MODEL.site_pos.copy(),
        "kp": _W_MODEL.actuator_gainprm[:, 0].copy(), "kv": (-_W_MODEL.actuator_biasprm[:, 2]).copy(),
        "max_force": _W_MODEL.actuator_forcerange[:, 1].copy(),
    }
    _W_CHAMP_Z = json.loads(champ_z_json)
    _W_FOCUS = focus
    _W_LAYERS = layers


def _sample_noise(seed: int, shapes: dict[str, tuple[int, ...]], layers: str) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out = {
        "w2": rng.standard_normal(shapes["w2"], dtype=np.float32),
        "b2": rng.standard_normal(shapes["b2"], dtype=np.float32),
    }
    if layers == "last2":
        out["w1"] = rng.standard_normal(shapes["w1"], dtype=np.float32)
        out["b1"] = rng.standard_normal(shapes["b1"], dtype=np.float32)
    return out


def _eval_candidate(args_tuple: tuple[int, dict[str, np.ndarray], float, int]) -> tuple[int, float, float, int, float]:
    cand_idx, center, sigma, seed = args_tuple
    sign = 1.0 if (cand_idx % 2 == 0) else -1.0
    shapes = {k: v.shape for k, v in center.items()}
    eps = _sample_noise(seed, shapes, _W_LAYERS)

    pol = dict(_W_BASE)
    pol["w2"] = (center["w2"] + (sign * sigma) * eps["w2"]).astype(np.float32)
    pol["b2"] = (center["b2"] + (sign * sigma) * eps["b2"]).astype(np.float32)
    if _W_LAYERS == "last2":
        s1 = sigma * W1_SIGMA_RATIO
        pol["w1"] = (center["w1"] + (sign * s1) * eps["w1"]).astype(np.float32)
        pol["b1"] = (center["b1"] + (sign * s1) * eps["b1"]).astype(np.float32)

    # Focus-dependent biomechanics multipliers (symptom-driven acceleration!)
    w_knee = 2.2 if _W_FOCUS == "knee_economy" else 1.0
    w_smooth = 2.2 if _W_FOCUS == "smooth_power" else 1.0
    w_sym = 1.8 if _W_FOCUS == "symmetry_turn" else 1.0
    w_cot = 0.28 if _W_FOCUS == "knee_economy" else (0.20 if _W_FOCUS == "smooth_power" else 0.14)
    w_rfd = 0.70 if _W_FOCUS == "smooth_power" else 0.30

    falls = 0
    total_soft = 0.0
    reg_pen = 0.0
    asym_pen = 0.0
    muscle_pen = 0.0
    for label, spd in SPEEDS:
        fell, m = rollout_amp(_W_MODEL, _W_DATA, _W_SIDS, pol, spd)
        if fell or not m:
            falls += 1
            total_soft += 50.0
            continue
        m["region_dev"] = float(rank_worst_regions(m, _W_REFS[label])[0][1])
        z = soft_z(m, _W_REFS[label])
        total_soft += sum(z.values())
        asym_pen += w_sym * (
            0.22 * (float(m["hip_asym"]) + float(m["knee_asym"]) + 0.65 * float(m["arm_asym"]))
            + 6.0 * abs(float(m["stance_ratio"]) - 1.0)
            + 0.25 * max(0.0, float(m["step_len_asym"]) - 4.0)
            + 0.28 * max(0.0, float(m["step_time_asym"]) - 3.5)
            + 0.30 * max(0.0, float(m["ic_knee_diff"]) - 4.0)
            + 0.35 * max(0.0, float(m["knee_mean_diff"]) - 2.5)
            + 0.80 * max(0.0, float(m["pelvis_roll_bias"]) - 1.0)
            + 0.25 * max(0.0, float(m["pelvis_z_asym_mm"]) - 2.5)
            + 0.50 * max(0.0, float(m["chest_roll_bias"]) - 1.5)
            + 0.40 * max(0.0, float(m["spine_yaw_bias"]) - 2.0)
            + 0.35 * max(0.0, float(m["foot_fwd_asym_cm"]) - 3.0)
            + 0.22 * max(0.0, float(m["ankle_mean_diff"]) - 3.5)
            + 0.18 * max(0.0, float(m["sh_abd_diff"]) - 5.0)
            + 180.0 * max(0.0, float(m.get("eq_rmse", 0.0)) - 0.010)
            + 1.60 * max(0.0, float(m.get("leg_cyc_rmse", 0.0)) - 1.5)
            + 0.80 * max(0.0, float(m.get("arm_cyc_rmse", 0.0)) - 2.5)
            + 1.20 * max(0.0, float(m.get("pelvis_z_cyc_mm", 0.0)) - 2.0)
            + 0.90 * max(0.0, float(m.get("foot_pitch_cyc_rmse", 0.0)) - 2.0)
        )
        # Anti-speed-cheating & anti-crab-drift guard!
        act_spd = float(m.get("actual_speed", spd))
        min_spd = MIN_SPEEDS.get(label, 0.85 * spd)
        asym_pen += (
            45.0 * max(0.0, min_spd - act_spd)
            + 0.65 * max(0.0, float(m.get("speed_err_pct", 0.0)) - 6.0)
            + 65.0 * max(0.0, float(m.get("lat_drift_ms", 0.0)) - 0.020)
        )
        # Human Muscle Economy + Straight-Knee Pendulum + Hill F-V + Uno-Kawato Min Torque-Change
        cot = float(m.get("cot", 0.0))
        fat3 = float(m.get("fatigue_cubic", 0.0))
        fv_exc = float(m.get("fv_excess", 0.0))
        t_rate = float(m.get("torque_rate", 0.0))
        kn_f3 = float(m.get("knee_ext_fatigue", 0.0))
        ank_df = float(m.get("ankle_df_excess", 0.0))
        fp_thr = 24.0 if label == "Walk" else 16.0
        sw_kn_tgt = 64.0 if label == "Walk" else (80.0 if label == "Jog" else 96.0)
        tsw_kn_max = 28.0 if label == "Walk" else 34.0
        elb_now = float(m.get("elbow_mean_deg", 35.0))
        elb_pen = (
            0.16 * max(0.0, elb_now - 32.0) if label == "Walk"
            else (0.12 * max(0.0, 92.0 - elb_now) if label == "Run" else 0.0)
        )
        # VOR/VCR vestibular gaze stabilization (steady locomotion -> calm level head!)
        gaze_pen = (
            0.35 * max(0.0, float(m.get("head_yaw_std", 0.0)) - 3.5)
            + 0.35 * max(0.0, float(m.get("head_pitch_std", 0.0)) - 3.0)
            + 0.35 * max(0.0, float(m.get("head_roll_std", 0.0)) - 2.5)
            + 2.80 * max(0.0, float(m.get("neck_vel_rms", 0.0)) - 0.35)
        )
        muscle_pen += (
            w_knee * (
                0.28 * max(0.0, float(m["ic_knee_mean"]) - 12.0)
                + 0.22 * max(0.0, float(m.get("ic_ankle_df", 0.0)) - 15.0)
                + 0.25 * max(0.0, float(m.get("ic_foot_pitch", 0.0)) - fp_thr)
                + 0.18 * max(0.0, float(m.get("ic_toe_up", 0.0)) - 15.0)
                + 0.18 * max(0.0, sw_kn_tgt - float(m.get("swing_knee_p95", sw_kn_tgt)))
                + 0.20 * max(0.0, float(m.get("swing_ankle_df_p95", 0.0)) - 22.0)
                + 0.16 * max(0.0, float(m.get("swing_toe_up_p95", 0.0)) - 22.0)
                + 0.24 * max(0.0, float(m.get("term_swing_knee", 0.0)) - tsw_kn_max)
                + 0.22 * max(0.0, float(m.get("term_swing_ankle_df", 0.0)) - 18.0)
                + 0.18 * max(0.0, float(m.get("term_swing_toe_up", 0.0)) - 16.0)
                + 18.0 * kn_f3
            )
            + elb_pen
            + gaze_pen
            + w_smooth * (0.85 * float(z.get("qacc", 0.0)) + 0.50 * float(z.get("hf_pct", 0.0)))
            + w_cot * max(0.0, cot - 5.0)
            + 3.5 * fat3
            + 25.0 * fv_exc
            + 12.0 * ank_df
            + w_rfd * max(0.0, t_rate - 2.0)
        )
        if label in _W_CHAMP_Z:
            for k, zv in z.items():
                diff = zv - _W_CHAMP_Z[label].get(k, 0.0)
                if diff > 0.70:
                    reg_pen += 6.0 * (diff - 0.70)

    tfell, tm = rollout_amp_turns(_W_MODEL, _W_DATA, _W_SIDS, pol)
    if tfell:
        falls += 1
        total_soft += 25.0
    else:
        tz = turn_soft_z(tm)
        total_soft += tz
        asym_pen += (2.4 if _W_FOCUS == "symmetry_turn" else 1.5) * tz

    if falls == 0:
        for hs, ms, ss, fric, push_n in _AMP_MORPH_GUARDS:
            mf = apply_morphology(_W_MODEL, _W_DATA, _W_BASE_MODEL, hs, ms, ss)
            r_mg = run_demo(_W_MODEL, _W_DATA, _W_SIDS, mf, pol, hs, ms, ss, fric=fric, push_n=push_n, seconds=16.0)
            if not r_mg["completed"]:
                falls += 1
        apply_morphology(_W_MODEL, _W_DATA, _W_BASE_MODEL, 1.0, 1.0, 1.0)
        _W_MODEL.geom_friction[0] = 1.0

    if falls > 0:
        fit = -200.0 - 50.0 * falls - total_soft
    else:
        fit = -total_soft - reg_pen - asym_pen - muscle_pen
    return cand_idx, float(fit), float(total_soft), int(falls), float(muscle_pen)


def main() -> None:
    p = argparse.ArgumentParser(description="Direct Multi-Core CPU MuJoCo 4.1.0 Biomechanics-Guided OpenAI-ES for Walk/Jog/Run AMP.")
    p.add_argument("--base-bin", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--generations", type=int, default=180)
    p.add_argument("--pop-pairs", type=int, default=12)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--sigma", type=float, default=0.0020)
    p.add_argument("--lr", type=float, default=0.00075)
    p.add_argument("--focus", type=str, default="balanced", choices=("balanced", "knee_economy", "smooth_power", "symmetry_turn"))
    p.add_argument("--layers", type=str, default="head", choices=("head", "last2"))
    p.add_argument("--patience", type=int, default=6, help="Early-stop after N eval intervals (x10 gens) without center improvement")
    p.add_argument("--seed", type=int, default=601)
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pol = load_ampw(args.base_bin)
    pol["mirror_eq"] = get_amp_mirror_maps_np()
    keys = ["w2", "b2"] if args.layers == "head" else ["w1", "b1", "w2", "b2"]
    center = {k: pol[k].copy().astype(np.float32) for k in keys}
    shapes = {k: v.shape for k, v in center.items()}

    mjm = mujoco.MjModel.from_xml_path(str(root / "models" / "phc_humanoid.xml"))
    mjd = mujoco.MjData(mjm)
    sids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    refs = build_cmu_reference(mjm, mjd, sids, root)

    champ_z = {}
    if CHAMP_JSON.exists():
        ch = json.loads(CHAMP_JSON.read_text())
        champ_z = {sp: ch["speeds"][sp]["z"] for sp in ch["speeds"]}

    def eval_center_full(pol_c: dict) -> tuple[int, int, int, int, int, float, float, float, float, float, float]:
        falls = 0
        soft_tot = 0.0
        max_reg = 0.0
        max_asym = 0.0
        max_eq = 0.0
        max_leg_cyc = 0.0
        max_pz_cyc = 0.0
        speed_ok = True
        cots, trates = [], []
        for label, spd in SPEEDS:
            fell, m = rollout_amp(mjm, mjd, sids, pol_c, spd)
            if fell or not m:
                falls += 1
                soft_tot += 50.0
                speed_ok = False
                continue
            m["region_dev"] = float(rank_worst_regions(m, refs[label])[0][1])
            z = soft_z(m, refs[label])
            soft_tot += sum(z.values())
            max_asym = max(max_asym, float(m["hip_asym"]), float(m["knee_asym"]), float(m["arm_asym"]))
            max_eq = max(max_eq, float(m.get("eq_rmse", 1.0)))
            max_leg_cyc = max(max_leg_cyc, float(m.get("leg_cyc_rmse", 99.0)))
            max_pz_cyc = max(max_pz_cyc, float(m.get("pelvis_z_cyc_mm", 99.0)))
            if float(m.get("actual_speed", 0.0)) < MIN_SPEEDS[label] or float(m.get("lat_drift_ms", 1.0)) > 0.06:
                speed_ok = False
            cots.append(float(m.get("cot", 0.0)))
            trates.append(float(m.get("torque_rate", 0.0)))
            if label in champ_z:
                for k, zv in z.items():
                    max_reg = max(max_reg, zv - champ_z[label].get(k, 0.0))
        tfell, tm = rollout_amp_turns(mjm, mjd, sids, pol_c)
        if tfell:
            falls += 1
            soft_tot += 25.0
        else:
            soft_tot += turn_soft_z(tm)
        eq_ok = (falls == 0) and (max_eq <= 0.030) and (max_leg_cyc <= 4.5) and (max_pz_cyc <= 5.0)
        if falls == 0:
            p8 = push_test(mjm, sids, pol_c, mag=260.0)
            m7 = morph_suite(pol_c) if p8 >= 7 else 0
        else:
            p8, m7 = 0, 0
        mean_cot = float(np.mean(cots)) if cots else 99.0
        mean_rfd = float(np.mean(trates)) if trates else 99.0
        return falls, int(eq_ok), int(speed_ok), m7, p8, soft_tot, max_reg, max_asym, max_eq, mean_cot, mean_rfd

    best_bin = out_dir / "amp_policy.bin"
    _save_ampw_dict(pol, best_bin)
    f0, eq0, sp0, m0, p0, s0, r0, a0, eqv0, cot0, rfd0 = eval_center_full(pol)
    best_key = (int(f0 == 0), eq0, sp0, m0, p0, -s0)
    print(
        f"=== AMP CPU-ES START ({args.base_bin.parent.name}, focus={args.focus}, layers={args.layers}) | "
        f"falls={f0} eqOK={eq0}({eqv0:.4f}) spOK={sp0} morph={m0}/7 push={p0}/8 soft={s0:.2f} CoT={cot0:.1f} RFD={rfd0:.2f}/s maxAsym={a0:.1f}% ===",
        flush=True,
    )

    m_opt = {k: np.zeros_like(v, dtype=np.float64) for k, v in center.items()}
    v_opt = {k: np.zeros_like(v, dtype=np.float64) for k, v in center.items()}
    beta1, beta2, eps_a = 0.9, 0.999, 1e-8
    sigma_mult = 1.0
    no_imp_evals = 0
    t0 = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(root), str(args.base_bin), json.dumps(champ_z), args.focus, args.layers),
    ) as pool:
        for gen in range(1, args.generations + 1):
            frac = (gen - 1) / max(args.generations - 1, 1)
            sigma_now = args.sigma * sigma_mult * (0.35 + 0.65 * (1.0 - frac))
            lr_now = args.lr * (0.25 + 0.75 * 0.5 * (1.0 + np.cos(np.pi * frac)))

            tasks, seeds = [], []
            for k in range(args.pop_pairs):
                sd = args.seed * 100000 + gen * 1000 + k
                seeds.append(sd)
                tasks.append((2 * k, center, sigma_now, sd))
                tasks.append((2 * k + 1, center, sigma_now, sd))

            results = list(pool.map(_eval_candidate, tasks))
            results.sort(key=lambda r: r[0])

            fits = np.array([r[1] for r in results], dtype=np.float64)
            softs = np.array([r[2] for r in results], dtype=np.float64)
            falls_a = np.array([r[3] for r in results], dtype=np.int32)

            # Adaptive 1/5th-rule stability guard: shrink sigma if too many perturbed samples fall
            ok_ratio = float((falls_a == 0).mean())
            if ok_ratio < 0.70:
                sigma_mult = max(0.35, sigma_mult * 0.90)
            elif ok_ratio > 0.95 and sigma_mult < 1.0:
                sigma_mult = min(1.0, sigma_mult * 1.03)

            ranks = np.argsort(np.argsort(fits)).astype(np.float64)
            shaped = (ranks / (len(fits) - 1.0)) - 0.5

            grads = {k: np.zeros_like(v, dtype=np.float64) for k, v in center.items()}
            for k in range(args.pop_pairs):
                diff = shaped[2 * k] - shaped[2 * k + 1]
                if abs(diff) < 1e-12:
                    continue
                eps = _sample_noise(seeds[k], shapes, args.layers)
                for p_k in keys:
                    grads[p_k] += diff * eps[p_k]

            for p_k in keys:
                s_k = sigma_now * (W1_SIGMA_RATIO if p_k in ("w1", "b1") else 1.0)
                g = grads[p_k] / (args.pop_pairs * max(s_k, 1e-8))
                m_opt[p_k] = beta1 * m_opt[p_k] + (1.0 - beta1) * g
                v_opt[p_k] = beta2 * v_opt[p_k] + (1.0 - beta2) * (g * g)
                mh = m_opt[p_k] / (1.0 - beta1 ** gen)
                vh = v_opt[p_k] / (1.0 - beta2 ** gen)
                lr_k = lr_now * (W1_SIGMA_RATIO if p_k in ("w1", "b1") else 1.0)
                center[p_k] = (center[p_k] + lr_k * mh / (np.sqrt(vh) + eps_a)).astype(np.float32)

            if gen % 10 == 0 or gen == args.generations:
                pol_c = dict(pol)
                for p_k in keys:
                    pol_c[p_k] = center[p_k]
                fc, eqc, spc, mc, pc, sc, rc, ac, eqvc, cotc, rfdc = eval_center_full(pol_c)
                el = time.perf_counter() - t0
                n0 = int((falls_a == 0).sum())
                min_s = float(softs[falls_a == 0].min()) if n0 > 0 else 99.9
                print(
                    f"[Gen {gen:3d}/{args.generations} | {el:6.1f}s] popOK={n0:2d}/{2*args.pop_pairs} minPopSoft={min_s:5.2f} | "
                    f"CENTER: falls={fc} eqOK={eqc}({eqvc:.4f}) spOK={spc} morph={mc}/7 push={pc}/8 soft={sc:5.2f} CoT={cotc:4.1f} RFD={rfdc:.2f}/s maxAsym={ac:4.1f}%",
                    flush=True,
                )
                key = (int(fc == 0), eqc, spc, mc, pc, -sc)
                if key > best_key and (rc <= 0.95 or eqc > best_key[1] or spc > best_key[2]) and ac <= 16.0:
                    best_key = key
                    no_imp_evals = 0
                    _save_ampw_dict(pol_c, best_bin)
                    print(
                        f"  >>> NEW BEST AMP CPU-ES CHAMPION SAVED: falls={fc} eqOK={eqc}({eqvc:.4f}) spOK={spc} "
                        f"morph={mc}/7 push={pc}/8 soft={sc:.2f} CoT={cotc:.1f} RFD={rfdc:.2f}/s!",
                        flush=True,
                    )
                else:
                    no_imp_evals += 1
                    if args.patience > 0 and no_imp_evals >= args.patience and gen >= 40:
                        print(f"  [Early-Stop] No improvement for {no_imp_evals} eval intervals ({no_imp_evals*10} gens). Stopping cleanly!", flush=True)
                        break

    print(f"Done AMP CPU-ES! Total time: {time.perf_counter() - t0:.1f}s | Best: {best_key} -> {best_bin}", flush=True)


if __name__ == "__main__":
    main()
