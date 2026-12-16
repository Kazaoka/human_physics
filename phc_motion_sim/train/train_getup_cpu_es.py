"""Direct 16-Core CPU MuJoCo 4.1.0 OpenAI-ES / ARS Polisher for Get-Up Champions (ZERO Sim2Sim Gap!).

Directly optimizes the EXACT non-differentiable CPU MuJoCo 4.1.0 naturalness & calmness objective:
  - Hard 6/6 standard poses PASS (and periodic 30/30 multi-morph verification!)
  - Direct optimization of: pareto_gate_getup soft_total (qacc, HF>3Hz, rev_hz, slip, tilt, bangs, flat, full_sole)
    + rising-phase qa_rise + zero back-bridge + natural knee flexion (>= 85 deg)!
  - Perturbs the actor output head (w2, b2: 16,929 params) with antithetic Gaussian noise (+eps / -eps),
    evaluates 32 candidates in parallel across 16 CPU MuJoCo 4.1.0 workers, and updates with Adam.
  - 100% Pure Physics (0.0N external forces), 100% identical GETW binary format!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import contextlib
import io
import struct
import time

import mujoco
import numpy as np

from audit_getup_biomechanics import audit_getup_xray
from audit_naturalness import audit_getup_policy
from eval_getup_recovery import KEYPOINT_SITES, apply_morphology, eval_getup_pose, load_getw
from pareto_gate_getup import SOFT_SPEC, eval_morph30

MAGIC_GETW = b"GETW"

# Per-worker cached MuJoCo model/data & base weights
_W_MODEL = None
_W_DATA = None
_W_SIDS = None
_W_BASE_MODEL = None
_W_BASE = None
_W_TMP = None

# 4 toughest morphology x pose guards so ES NEVER drifts off 30/30 multi-morph!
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


def _init_worker(xml_str: str, base_bin_str: str, tmp_dir_str: str) -> None:
    global _W_MODEL, _W_DATA, _W_SIDS, _W_BASE_MODEL, _W_BASE, _W_TMP
    _W_MODEL = mujoco.MjModel.from_xml_path(xml_str)
    _W_DATA = mujoco.MjData(_W_MODEL)
    _W_SIDS = [mujoco.mj_name2id(_W_MODEL, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    _W_BASE_MODEL = {
        "body_pos": _W_MODEL.body_pos.copy(), "body_mass": _W_MODEL.body_mass.copy(),
        "body_inertia": _W_MODEL.body_inertia.copy(), "geom_pos": _W_MODEL.geom_pos.copy(),
        "geom_size": _W_MODEL.geom_size.copy(), "site_pos": _W_MODEL.site_pos.copy(),
        "kp": _W_MODEL.actuator_gainprm[:, 0].copy(), "kv": (-_W_MODEL.actuator_biasprm[:, 2]).copy(),
        "max_force": _W_MODEL.actuator_forcerange[:, 1].copy(),
    }
    _W_BASE = load_getw(Path(base_bin_str))
    _W_TMP = Path(tmp_dir_str)


def _eval_candidate(args_tuple: tuple[int, np.ndarray, np.ndarray, float, int]) -> tuple[int, float, float, int, float, float]:
    """Evaluate a single (+ or -) perturbed head on exact CPU MuJoCo 4.1.0 with morph guards."""
    cand_idx, w2_center, b2_center, sigma, seed = args_tuple
    sign = 1.0 if (cand_idx % 2 == 0) else -1.0
    rng = np.random.default_rng(seed)
    dw2 = rng.standard_normal(w2_center.shape, dtype=np.float32)
    db2 = rng.standard_normal(b2_center.shape, dtype=np.float32)

    pol = dict(_W_BASE)
    pol["w2"] = (w2_center + (sign * sigma) * dw2).astype(np.float32)
    pol["b2"] = (b2_center + (sign * sigma) * db2).astype(np.float32)

    tmp_p = _W_TMP / f"_es_w_{cand_idx}.bin"
    _save_getw_dict(pol, tmp_p)
    apply_morphology(_W_MODEL, _W_DATA, _W_BASE_MODEL, 1.0, 1.0, 1.0)
    with contextlib.redirect_stdout(io.StringIO()):
        s = audit_getup_policy(_W_MODEL, _W_DATA, tmp_p)
    s["unflat"] = max(0.0, 100.0 - s["sole_flat"])
    s["unfull"] = max(0.0, 100.0 - s["full_sole"])
    soft = float(sum(max(0.0, s[k] - ref) / sc for k, ref, sc in SOFT_SPEC))
    passed = int(s["passed"])
    qacc = float(s["qacc"])
    hf = float(s["hf_pct"])

    # Fitness to MAXIMIZE: HARD 6/6 on audit_naturalness + 6/6 on audit_getup_xray + 4/4 morph guards!
    if passed < 6:
        fit = -100.0 + 10.0 * passed - soft
    else:
        xr = audit_getup_xray(tmp_p, verbose=False)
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
                hf_pen = 0.30 * max(0.0, hf - 14.5)
                bio_pen = 0.015 * max(0.0, qa_r - 60.0) + 0.14 * max(0.0, p95_r - 3.8) + 0.04 * max(0.0, 90.0 - min_kn) + 0.20 * br
                fit = -2.0 * soft - hf_pen - bio_pen
    return cand_idx, float(fit), soft, passed, qacc, hf


def main() -> None:
    p = argparse.ArgumentParser(description="Direct 16-Core CPU MuJoCo 4.1.0 OpenAI-ES Polisher for Get-Up.")
    p.add_argument("--base-bin", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--generations", type=int, default=300)
    p.add_argument("--pop-pairs", type=int, default=16, help="Number of antithetic (+eps/-eps) pairs per gen (= 2x workers)")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--sigma", type=float, default=0.0035)
    p.add_argument("--lr", type=float, default=0.0012)
    p.add_argument("--seed", type=int, default=501)
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"
    out_dir = args.out_dir if args.out_dir.is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    pol = load_getw(args.base_bin)
    w2 = pol["w2"].copy().astype(np.float32)
    b2 = pol["b2"].copy().astype(np.float32)

    # Adam state for ES gradient
    m_w2, v_w2 = np.zeros_like(w2), np.zeros_like(w2)
    m_b2, v_b2 = np.zeros_like(b2), np.zeros_like(b2)
    beta1, beta2, eps_a = 0.9, 0.999, 1e-8

    mjm = mujoco.MjModel.from_xml_path(str(xml_path))
    mjd = mujoco.MjData(mjm)
    best_bin = out_dir / "getup_policy.bin"
    _save_getw_dict(pol, best_bin)

    def eval_center(path: Path) -> tuple[int, int, int, float, float, float, float, float, int]:
        with contextlib.redirect_stdout(io.StringIO()):
            s = audit_getup_policy(mjm, mjd, path)
        s["unflat"] = max(0.0, 100.0 - s["sole_flat"])
        s["unfull"] = max(0.0, 100.0 - s["full_sole"])
        soft = float(sum(max(0.0, s[k] - ref) / sc for k, ref, sc in SOFT_SPEC))
        xr = audit_getup_xray(path, verbose=False)
        m30 = eval_morph30(path) if (int(s["passed"]) == 6 and int(xr["passed"]) == 6) else 0
        return int(s["passed"]), int(xr["passed"]), int(m30), soft, float(s["qacc"]), float(s["hf_pct"]), float(xr["qa_rise"]), float(xr["min_max_knee"]), int(xr["total_bridge"])

    p0, xp0, m0, soft0, qa0, hf0, qar0, mkn0, br0 = eval_center(best_bin)
    best_key = (p0, xp0, m0, -soft0)
    print(f"=== CPU-ES START ({args.base_bin.parent.name}) | {p0}/6 xr={xp0}/6 m30={m0}/30 soft={soft0:.2f} qacc={qa0:.1f} HF={hf0:.1f}% qa_rise={qar0:.1f} minKn={mkn0:.1f}d br={br0} ===", flush=True)

    t0 = time.perf_counter()
    center_tmp = tmp_dir / "_center.bin"
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(xml_path), str(args.base_bin), str(tmp_dir)),
    ) as pool:
        for gen in range(1, args.generations + 1):
            frac = (gen - 1) / max(args.generations - 1, 1)
            sigma_now = args.sigma * (0.35 + 0.65 * (1.0 - frac))
            lr_now = args.lr * (0.25 + 0.75 * 0.5 * (1.0 + np.cos(np.pi * frac)))

            tasks = []
            seeds = []
            for k in range(args.pop_pairs):
                sd = args.seed * 100000 + gen * 1000 + k
                seeds.append(sd)
                tasks.append((2 * k, w2, b2, sigma_now, sd))
                tasks.append((2 * k + 1, w2, b2, sigma_now, sd))

            results = list(pool.map(_eval_candidate, tasks))
            results.sort(key=lambda r: r[0])

            fits = np.array([r[1] for r in results], dtype=np.float64)
            softs = np.array([r[2] for r in results], dtype=np.float64)
            passes = np.array([r[3] for r in results], dtype=np.int32)

            # Centered rank-shaped fitness (robust OpenAI-ES against outliers/falls!)
            ranks = np.argsort(np.argsort(fits)).astype(np.float64)
            shaped = (ranks / (len(fits) - 1.0)) - 0.5

            gw2 = np.zeros_like(w2, dtype=np.float64)
            gb2 = np.zeros_like(b2, dtype=np.float64)
            for k in range(args.pop_pairs):
                diff = shaped[2 * k] - shaped[2 * k + 1]
                if abs(diff) < 1e-12:
                    continue
                rng = np.random.default_rng(seeds[k])
                dw2 = rng.standard_normal(w2.shape, dtype=np.float32)
                db2 = rng.standard_normal(b2.shape, dtype=np.float32)
                gw2 += diff * dw2
                gb2 += diff * db2
            gw2 /= (args.pop_pairs * sigma_now)
            gb2 /= (args.pop_pairs * sigma_now)

            # Adam ascent step
            m_w2 = beta1 * m_w2 + (1.0 - beta1) * gw2
            v_w2 = beta2 * v_w2 + (1.0 - beta2) * (gw2 * gw2)
            m_b2 = beta1 * m_b2 + (1.0 - beta1) * gb2
            v_b2 = beta2 * v_b2 + (1.0 - beta2) * (gb2 * gb2)
            mh_w2 = m_w2 / (1.0 - beta1 ** gen)
            vh_w2 = v_w2 / (1.0 - beta2 ** gen)
            mh_b2 = m_b2 / (1.0 - beta1 ** gen)
            vh_b2 = v_b2 / (1.0 - beta2 ** gen)
            w2 = (w2 + lr_now * mh_w2 / (np.sqrt(vh_w2) + eps_a)).astype(np.float32)
            b2 = (b2 + lr_now * mh_b2 / (np.sqrt(vh_b2) + eps_a)).astype(np.float32)

            if gen % 10 == 0 or gen == args.generations:
                pol_c = dict(pol); pol_c["w2"] = w2; pol_c["b2"] = b2
                _save_getw_dict(pol_c, center_tmp)
                pc, xpc, mc, sc, qac, hfc, qarc, mknc, brc = eval_center(center_tmp)
                el = time.perf_counter() - t0
                n6 = int((passes == 6).sum())
                best_pop_soft = float(softs[passes == 6].min()) if n6 > 0 else 99.9
                print(
                    f"[Gen {gen:3d}/{args.generations} | {el:6.1f}s] pop6={n6:2d}/{2*args.pop_pairs} minPopSoft={best_pop_soft:5.2f} | "
                    f"CENTER: {pc}/6 xr={xpc}/6 m30={mc:2d}/30 soft={sc:5.2f} qacc={qac:5.1f} HF={hfc:4.1f}% qa_r={qarc:5.1f} minKn={mknc:4.1f}d br={brc}",
                    flush=True,
                )
                key = (pc, xpc, mc, -sc)
                if key > best_key and hfc <= 16.0 and brc == 0:
                    best_key = key
                    _save_getw_dict(pol_c, best_bin)
                    print(f"  >>> NEW BEST CPU-ES CHAMPION SAVED: {pc}/6 xr={xpc}/6 m30={mc}/30 soft={sc:.2f} qacc={qac:.1f} HF={hfc:.1f}% qa_r={qarc:.1f} minKn={mknc:.1f}d!", flush=True)

    print(f"Done CPU-ES! Total time: {time.perf_counter() - t0:.1f}s | Best: {best_key} -> {best_bin}", flush=True)


if __name__ == "__main__":
    main()
