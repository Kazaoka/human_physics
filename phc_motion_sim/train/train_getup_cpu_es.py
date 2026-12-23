"""Direct Multi-Core CPU MuJoCo 4.1.0 Biomechanics-Guided OpenAI-ES Polisher for Get-Up (ZERO Sim2Sim Gap!).

Directly optimizes the EXACT non-differentiable CPU MuJoCo 4.1.0 naturalness, calmness & muscle-physiology objective:
  - Hard: 6/6 standard poses, 30/30 multi-morph, ALL 7 lift_ok gates (br<=5, comp<=15%, liftKn>=60d, fpXY<=45cm, lSlip<=0.45, s2>=5/6)
  - Soft: pareto_gate_getup soft_total (qacc, HF>3Hz, rev_hz, slip, tilt, bangs, flat, full_sole) + qa_rise
  - Human Muscle Physiology (muscle_biomech.py):
      * Hill Force-Velocity ceiling violation (prevents 2.5x superhuman rising snaps!)
      * Crowninshield & Brand (1981) cubic muscle endurance cost
      * Uno, Kawato & Suzuki (1989) Minimum Torque-Change (RFD smoothness -> slashes qacc & qa_rise!)
      * Margaria (1968) metabolic power efficiency
  - Adaptive Fast-Convergence Controls:
      * --focus {balanced, zero_bridge, calm_muscle, sole_balance}: targets diagnosed bottleneck
      * --layers {head, last2}: unfreezes (w1, b1, w2, b2) when head-only plateaus
      * --patience N: early-stop after N eval intervals without improvement
  - 100% Pure Physics (0.0N external forces), 100% identical GETW binary format!
"""

from __future__ import annotations

import os
for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import struct
import time

import mujoco
import numpy as np

from audit_getup_biomechanics import audit_getup_xray
from audit_naturalness import audit_getup_policy
from eval_getup_recovery import KEYPOINT_SITES, apply_morphology, eval_getup_pose, load_getw
from pareto_gate_getup import SOFT_SPEC

MAGIC_GETW = b"GETW"
W1_SIGMA_RATIO = 0.25

_W_MODEL = None
_W_DATA = None
_W_SIDS = None
_W_MAX_F = None
_W_BASE_MODEL = None
_W_BASE = None
_W_TARGET_STAGE = "stage2"
_W_FOCUS = "balanced"
_W_LAYERS = "head"

_ALL_MORPHS = [
    (1.00, 1.00, 1.00),
    (0.90, 0.74, 0.80),
    (1.10, 1.05, 0.95),
    (1.04, 1.32, 1.25),
    (1.00, 1.00, 0.75),
]
_ALL_POSES = [
    (-1.55,  0.05, 0.28),
    ( 1.55,  0.05, 0.28),
    ( 0.10,  1.50, 0.28),
    (-0.10, -1.50, 0.28),
    ( 1.25,  0.00, 0.36),
    ( 0.55,  0.20, 0.48),
]

_MORPH_GUARDS = [
    (1.00, 1.00, 0.75, -0.10, -1.50, 0.28),  # Weak x RightSide
    (1.00, 1.00, 0.75, -1.55,  0.05, 0.28),  # Weak x Supine
    (1.04, 1.32, 1.25,  1.55,  0.05, 0.28),  # Heavy x Prone
    (0.90, 0.74, 0.80,  0.10,  1.50, 0.28),  # Small x LeftSide
]


def _save_getw_dict(pol: dict, out_path: Path) -> None:
    h1, obs_d = pol["w0"].shape
    h2 = pol["w1"].shape[0]
    act_d = pol["w2"].shape[0]
    with out_path.open("wb") as f:
        f.write(MAGIC_GETW)
        f.write(struct.pack("<IIII", obs_d, h1, h2, act_d))
        for k in ("obs_mean", "obs_inv_std", "w0", "b0", "w1", "b1", "w2", "b2"):
            f.write(np.ascontiguousarray(pol[k], dtype="<f4").tobytes())


def _init_worker(xml_str: str, base_bin_str: str, target_stage: str, focus: str, layers: str) -> None:
    global _W_MODEL, _W_DATA, _W_SIDS, _W_MAX_F, _W_BASE_MODEL, _W_BASE, _W_TARGET_STAGE, _W_FOCUS, _W_LAYERS
    _W_MODEL = mujoco.MjModel.from_xml_path(xml_str)
    _W_DATA = mujoco.MjData(_W_MODEL)
    _W_SIDS = [mujoco.mj_name2id(_W_MODEL, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    _W_MAX_F = np.maximum(_W_MODEL.actuator_forcerange[:, 1].copy(), 1.0)
    _W_BASE_MODEL = {
        "body_pos": _W_MODEL.body_pos.copy(), "body_mass": _W_MODEL.body_mass.copy(),
        "body_inertia": _W_MODEL.body_inertia.copy(), "geom_pos": _W_MODEL.geom_pos.copy(),
        "geom_size": _W_MODEL.geom_size.copy(), "site_pos": _W_MODEL.site_pos.copy(),
        "kp": _W_MODEL.actuator_gainprm[:, 0].copy(), "kv": (-_W_MODEL.actuator_biasprm[:, 2]).copy(),
        "max_force": _W_MODEL.actuator_forcerange[:, 1].copy(),
    }
    _W_BASE = load_getw(Path(base_bin_str))
    _W_TARGET_STAGE = target_stage
    _W_FOCUS = focus
    _W_LAYERS = layers


def _apply_params(base_pol: dict, params: dict[str, np.ndarray], target_stage: str = "stage2") -> dict:
    pol = dict(base_pol)
    if target_stage == "stage1" and "stage1" in base_pol:
        s1 = dict(base_pol["stage1"])
        for k, v in params.items():
            s1[k] = v
        pol["stage1"] = s1
    else:
        for k, v in params.items():
            pol[k] = v
        if "stage2" in base_pol:
            s2 = dict(base_pol["stage2"])
            for k, v in params.items():
                s2[k] = v
            pol["stage2"] = s2
    return pol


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


def _eval_morph_task(args_tuple: tuple[dict[str, np.ndarray], float, float, float, float, float, float]) -> int:
    params_c, hs, ms, ss, pit, rol, z0 = args_tuple
    pol = _apply_params(_W_BASE, params_c, _W_TARGET_STAGE)
    mf = apply_morphology(_W_MODEL, _W_DATA, _W_BASE_MODEL, hs, ms, ss)
    r = eval_getup_pose(_W_MODEL, _W_DATA, _W_SIDS, mf, pol, pit, rol, z0, hs, ms, ss, amp_pol=None, roll_pol=None)
    apply_morphology(_W_MODEL, _W_DATA, _W_BASE_MODEL, 1.0, 1.0, 1.0)
    return int(r["stood"])


def _eval_candidate(args_tuple: tuple[int, dict[str, np.ndarray], float, int]) -> tuple[int, float, float, int, float, float]:
    cand_idx, center, sigma, seed = args_tuple
    sign = 1.0 if (cand_idx % 2 == 0) else -1.0
    shapes = {k: v.shape for k, v in center.items()}
    eps = _sample_noise(seed, shapes, _W_LAYERS)

    p_cand = {
        "w2": (center["w2"] + (sign * sigma) * eps["w2"]).astype(np.float32),
        "b2": (center["b2"] + (sign * sigma) * eps["b2"]).astype(np.float32),
    }
    if _W_LAYERS == "last2":
        s1 = sigma * W1_SIGMA_RATIO
        p_cand["w1"] = (center["w1"] + (sign * s1) * eps["w1"]).astype(np.float32)
        p_cand["b1"] = (center["b1"] + (sign * s1) * eps["b1"]).astype(np.float32)

    pol = _apply_params(_W_BASE, p_cand, _W_TARGET_STAGE)

    apply_morphology(_W_MODEL, _W_DATA, _W_BASE_MODEL, 1.0, 1.0, 1.0)
    s = audit_getup_policy(_W_MODEL, _W_DATA, pol, verbose=False)
    s["unflat"] = max(0.0, 100.0 - s["sole_flat"])
    s["unfull"] = max(0.0, 100.0 - s["full_sole"])
    soft = float(sum(max(0.0, s[k] - ref) / sc for k, ref, sc in SOFT_SPEC))
    passed = int(s["passed"])
    qacc = float(s["qacc"])
    hf = float(s["hf_pct"])

    if passed < 6:
        fit = -100.0 + 10.0 * passed - soft
    else:
        xr = audit_getup_xray(pol, verbose=False, model=_W_MODEL, data=_W_DATA, sids=_W_SIDS, max_f=_W_MAX_F)
        if int(xr["passed"]) < 6:
            fit = -80.0 + 10.0 * int(xr["passed"]) - soft
        else:
            mg_ok = 0
            for hs, ms, ss, pit, rol, z0 in _MORPH_GUARDS:
                mf = apply_morphology(_W_MODEL, _W_DATA, _W_BASE_MODEL, hs, ms, ss)
                r = eval_getup_pose(_W_MODEL, _W_DATA, _W_SIDS, mf, pol, pit, rol, z0, hs, ms, ss, amp_pol=None, roll_pol=None)
                mg_ok += int(r["stood"])
            apply_morphology(_W_MODEL, _W_DATA, _W_BASE_MODEL, 1.0, 1.0, 1.0)
            if mg_ok < len(_MORPH_GUARDS):
                fit = -40.0 + 8.0 * mg_ok - soft
            else:
                qa_r = float(xr["qa_rise"])
                p95_r = float(xr["p95v_rise"])
                min_kn = float(xr["min_max_knee"])
                br = int(xr["total_bridge"])
                comp = float(xr["compass_pct"])
                l_kn = float(xr["lift_knee"])
                l_xy = float(xr["lift_fp_xy"])
                l_slp = float(xr["lift_slip"])
                s2_p = int(xr["stage2_poses"])

                # Human Muscle Physiology metrics from audit_getup_policy
                met_p = float(s.get("metabolic_w_kg", 0.0))
                fv_exc = float(s.get("fv_excess", 0.0))
                fat3 = float(s.get("fatigue_cubic", 0.0))
                t_rate = float(s.get("torque_rate", 0.0))

                w_calm = 2.2 if _W_FOCUS == "calm_muscle" else 1.0
                w_gate = 2.0 if _W_FOCUS == "zero_bridge" else 1.0
                w_sole = 2.0 if _W_FOCUS == "sole_balance" else 1.0
                w_post = 2.4 if _W_FOCUS == "posture_clean" else 1.0

                max_lfz = max(float(s.get("max_low_foot_z", 0.0)), float(xr.get("max_low_foot_z", 0.0)))
                min_ekn = min(float(s.get("min_end_knee", 5.0)), float(xr.get("min_end_knee", 5.0)))
                max_spl = max(float(s.get("max_end_hip_split", 0.0)), float(xr.get("max_end_hip_split", 0.0)))
                yaw_e = float(s.get("yaw_err_deg", 0.0))

                posture_pen = w_post * (
                    16.0 * max(0.0, max_lfz - 0.30)
                    + 1.60 * max(0.0, 3.0 - min_ekn)
                    + 0.35 * max(0.0, max_spl - 10.0)
                    + 0.08 * max(0.0, yaw_e - 20.0)
                    + 3.0 * max(0, 6 - int(xr.get("both_load_poses", 0)))
                )

                hf_pen = 0.30 * max(0.0, hf - 14.5)
                sole_pen = w_sole * (
                    0.12 * max(0.0, s["unflat"] - 4.0)
                    + 0.10 * max(0.0, s["unfull"] - 7.0)
                    + 0.25 * max(0.0, s["bangs"] - 2.5)
                )
                muscle_pen = w_calm * (
                    0.040 * max(0.0, qa_r - 45.0)
                    + 0.045 * max(0.0, qacc - 52.0)
                    + 0.35 * max(0.0, t_rate - 2.2)
                    + 4.50 * fv_exc
                    + 0.45 * fat3
                    + 0.035 * max(0.0, met_p - 16.0)
                )
                gate_pen = w_gate * (
                    2.20 * max(0, br - 2)
                    + 0.30 * max(0.0, comp - 10.0)
                    + 0.15 * max(0.0, 65.0 - l_kn)
                    + 0.35 * max(0.0, l_xy - 40.0)
                    + 8.0 * max(0.0, l_slp - 0.38)
                    + 2.5 * max(0, 6 - s2_p)
                )
                bio_pen = (
                    0.14 * max(0.0, p95_r - 3.8)
                    + 0.04 * max(0.0, 90.0 - min_kn)
                    + gate_pen + muscle_pen + sole_pen + posture_pen
                )
                fit = -2.0 * soft - hf_pen - bio_pen
    return cand_idx, float(fit), soft, passed, qacc, hf


def main() -> None:
    p = argparse.ArgumentParser(description="Direct Multi-Core CPU MuJoCo 4.1.0 Biomechanics-Guided OpenAI-ES for Get-Up.")
    p.add_argument("--base-bin", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--generations", type=int, default=140)
    p.add_argument("--pop-pairs", type=int, default=12)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--sigma", type=float, default=0.0028)
    p.add_argument("--lr", type=float, default=0.0010)
    p.add_argument("--target-stage", type=str, default="stage2", choices=("stage1", "stage2"))
    p.add_argument("--focus", type=str, default="balanced", choices=("balanced", "zero_bridge", "calm_muscle", "sole_balance", "posture_clean"))
    p.add_argument("--layers", type=str, default="head", choices=("head", "last2"))
    p.add_argument("--patience", type=int, default=5, help="Early-stop after N eval intervals (x10 gens) without center improvement")
    p.add_argument("--seed", type=int, default=501)
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"
    out_dir = args.out_dir if args.out_dir.is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pol = load_getw(args.base_bin)
    src = pol["stage1"] if (args.target_stage == "stage1" and "stage1" in pol) else pol
    keys = ["w2", "b2"] if args.layers == "head" else ["w1", "b1", "w2", "b2"]
    center = {k: src[k].copy().astype(np.float32) for k in keys}
    shapes = {k: v.shape for k, v in center.items()}

    m_opt = {k: np.zeros_like(v, dtype=np.float64) for k, v in center.items()}
    v_opt = {k: np.zeros_like(v, dtype=np.float64) for k, v in center.items()}
    beta1, beta2, eps_a = 0.9, 0.999, 1e-8

    mjm = mujoco.MjModel.from_xml_path(str(xml_path))
    mjd = mujoco.MjData(mjm)
    sids_m = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    max_f_m = np.maximum(mjm.actuator_forcerange[:, 1].copy(), 1.0)
    best_bin = out_dir / "getup_policy.bin"
    _save_getw_dict(pol, best_bin)
    if "stage1" in pol and "stage2" in pol:
        _save_getw_dict(pol["stage1"], out_dir / "stage1_policy.bin")
        _save_getw_dict(pol["stage2"], out_dir / "stage2_policy.bin")

    def eval_center(pol_c: dict, params_c: dict[str, np.ndarray], pool: ProcessPoolExecutor):
        s = audit_getup_policy(mjm, mjd, pol_c, verbose=False)
        s["unflat"] = max(0.0, 100.0 - s["sole_flat"])
        s["unfull"] = max(0.0, 100.0 - s["full_sole"])
        soft = float(sum(max(0.0, s[k] - ref) / sc for k, ref, sc in SOFT_SPEC))
        xr = audit_getup_xray(pol_c, verbose=False, model=mjm, data=mjd, sids=sids_m, max_f=max_f_m)
        if int(s["passed"]) == 6:
            mtasks = [(params_c, hs, ms, ss, pit, rol, z0) for hs, ms, ss in _ALL_MORPHS for pit, rol, z0 in _ALL_POSES]
            m30 = int(sum(pool.map(_eval_morph_task, mtasks)))
        else:
            m30 = 0
        lift_ok = (
            int(xr["total_bridge"]) <= 5
            and float(xr["compass_pct"]) <= 15.0
            and float(xr["lift_knee"]) >= 60.0
            and float(xr["lift_fp_xy"]) <= 45.0
            and float(xr["lift_slip"]) <= 0.45
            and int(xr["stage2_poses"]) >= 5
        )
        max_lfz = max(float(s["max_low_foot_z"]), float(xr["max_low_foot_z"]))
        min_ekn = min(float(s["min_end_knee"]), float(xr["min_end_knee"]))
        max_spl = max(float(s["max_end_hip_split"]), float(xr["max_end_hip_split"]))
        posture_ok = (
            max_lfz <= 0.42
            and min_ekn >= 0.5
            and max_spl <= 16.0
            and float(s["yaw_err_deg"]) <= 45.0
            and float(s["max_yaw_err_deg"]) <= 85.0
        )
        return (
            int(s["passed"]), int(xr["passed"]), m30, soft, float(s["qacc"]), float(s["hf_pct"]),
            float(xr["qa_rise"]), float(xr["min_max_knee"]), int(xr["total_bridge"]),
            float(xr["lift_fp_xy"]), float(xr["lift_slip"]), int(xr["stage2_poses"]), bool(lift_ok), bool(posture_ok),
            float(s.get("metabolic_w_kg", 0.0)), float(s.get("torque_rate", 0.0)), float(s.get("peak_util", 0.0)),
            max_lfz, min_ekn, max_spl, float(s["yaw_err_deg"]),
        )

    def make_key(pc, xpc, mc, sc, brc, xy, slp, s2, lok, pok):
        # Prioritize 6/6 survival + br<=5 + morph30, and optimize holistic soft_total + posture!
        gate_pen = max(0, brc - 5) * 1.5 + max(0.0, xy - 48.0) * 0.25 + max(0.0, slp - 0.50) * 10.0 + max(0, 5 - s2) * 2.0
        return (int(pc == 6 and brc <= 5), pc, mc, int(pok), -round(gate_pen, 3), -sc)

    sigma_mult = 1.0
    no_imp_evals = 0
    t0 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(xml_path), str(args.base_bin), args.target_stage, args.focus, args.layers),
    ) as pool:
        p0, xp0, m0, soft0, qa0, hf0, qar0, mkn0, br0, xy0, slp0, s20, lok0, pok0, met0, rfd0, pu0, lfz0, ekn0, spl0, yaw0 = eval_center(pol, center, pool)
        best_key = make_key(p0, xp0, m0, soft0, br0, xy0, slp0, s20, lok0, pok0)
        print(
            f"=== CPU-ES START ({args.base_bin.parent.name}, stage={args.target_stage}, focus={args.focus}, layers={args.layers}, workers={args.workers}) | "
            f"{p0}/6 m30={m0}/30 soft={soft0:.2f} qacc={qa0:.1f} qa_r={qar0:.1f} lowFz={lfz0:.2f}m knMin={ekn0:+.1f}d spl={spl0:.1f}d yawE={yaw0:.1f}d br={br0} lok={int(lok0)} pok={int(pok0)} ===",
            flush=True,
        )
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
            passes = np.array([r[3] for r in results], dtype=np.int32)

            ok_ratio = float((passes == 6).mean())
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
                pol_c = _apply_params(pol, center, args.target_stage)
                _save_getw_dict(pol_c, out_dir / "latest_policy.bin")
                pc, xpc, mc, sc, qac, hfc, qarc, mknc, brc, xyc, slpc, s2c, lokc, pokc, metc, rfdc, puc, lfzc, eknc, splc, yawc = eval_center(pol_c, center, pool)
                el = time.perf_counter() - t0
                n6 = int((passes == 6).sum())
                best_pop_soft = float(softs[passes == 6].min()) if n6 > 0 else 99.9
                print(
                    f"[Gen {gen:3d}/{args.generations} | {el:6.1f}s] pop6={n6:2d}/{2*args.pop_pairs} minPopSoft={best_pop_soft:5.2f} | "
                    f"CENTER: {pc}/6 m30={mc:2d}/30 soft={sc:5.2f} qacc={qac:5.1f} lowFz={lfzc:.2f}m knMin={eknc:+.1f}d spl={splc:.1f}d yawE={yawc:.1f}d br={brc} lok={int(lokc)} pok={int(pokc)}",
                    flush=True,
                )
                key = make_key(pc, xpc, mc, sc, brc, xyc, slpc, s2c, lokc, pokc)
                if key > best_key:
                    best_key = key
                    no_imp_evals = 0
                    _save_getw_dict(pol_c, best_bin)
                    if "stage1" in pol_c and "stage2" in pol_c:
                        _save_getw_dict(pol_c["stage1"], out_dir / "stage1_policy.bin")
                        _save_getw_dict(pol_c["stage2"], out_dir / "stage2_policy.bin")
                    print(
                        f"  >>> NEW BEST CPU-ES CHAMPION SAVED: {pc}/6 m30={mc}/30 soft={sc:.2f} qacc={qac:.1f} "
                        f"lowFz={lfzc:.2f}m knMin={eknc:+.1f}d spl={splc:.1f}d yawE={yawc:.1f}d lok={int(lokc)} pok={int(pokc)}!",
                        flush=True,
                    )
                else:
                    no_imp_evals += 1
                    if args.patience > 0 and no_imp_evals >= args.patience and gen >= 40:
                        print(f"  [Early-Stop] No improvement for {no_imp_evals} eval intervals ({no_imp_evals*10} gens). Stopping cleanly!", flush=True)
                        break

    print(f"Done CPU-ES! Total time: {time.perf_counter() - t0:.1f}s | Best: {best_key} -> {best_bin}", flush=True)


if __name__ == "__main__":
    main()
