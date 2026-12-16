"""Direct 16-Core CPU MuJoCo 4.1.0 OpenAI-ES Polisher for Walk / Jog / Run AMP (ZERO Sim2Sim Gap!).

Directly optimizes the EXACT non-differentiable pareto_gate.py objective on CPU MuJoCo 4.1.0:
  - Hard: 0 falls at Walk 1.4 / Jog 2.4 / Run 3.4 m/s, 7/7 morph_suite, 8/8 push_test (260N)
  - Soft: exact pareto_gate.py soft_total (all 11 biomechanical metrics across Walk, Jog, Run)
    + L/R gait symmetry bonus + single-metric non-regression guard!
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

from audit_biomechanics import build_cmu_reference, rank_worst_regions, rollout_amp
from eval_amp import KEYPOINT_SITES, load_ampw
from pareto_gate import CHAMP_JSON, morph_suite, push_test, soft_z

MAGIC_AMPW = b"AMPW"
SPEEDS = [("Walk", 1.4), ("Jog", 2.4), ("Run", 3.4)]

_W_MODEL = None
_W_DATA = None
_W_SIDS = None
_W_REFS = None
_W_BASE = None
_W_CHAMP_Z = None


def _save_ampw_dict(pol: dict, out_path: Path) -> None:
    h1, obs_d = pol["w0"].shape
    h2 = pol["w1"].shape[0]
    act_d = pol["w2"].shape[0]
    with out_path.open("wb") as f:
        f.write(MAGIC_AMPW)
        f.write(struct.pack("<IIII", obs_d, h1, h2, act_d))
        for k in ("obs_mean", "obs_inv_std", "w0", "b0", "w1", "b1", "w2", "b2"):
            f.write(np.ascontiguousarray(pol[k], dtype="<f4").tobytes())


def _init_worker(root_str: str, base_bin_str: str, champ_z_json: str) -> None:
    global _W_MODEL, _W_DATA, _W_SIDS, _W_REFS, _W_BASE, _W_CHAMP_Z
    root = Path(root_str)
    _W_MODEL = mujoco.MjModel.from_xml_path(str(root / "models" / "phc_humanoid.xml"))
    _W_DATA = mujoco.MjData(_W_MODEL)
    _W_SIDS = [mujoco.mj_name2id(_W_MODEL, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    _W_REFS = build_cmu_reference(_W_MODEL, _W_DATA, _W_SIDS, root)
    _W_BASE = load_ampw(Path(base_bin_str))
    _W_CHAMP_Z = json.loads(champ_z_json)


def _eval_candidate(args_tuple: tuple[int, np.ndarray, np.ndarray, float, int]) -> tuple[int, float, float, int, float]:
    cand_idx, w2_center, b2_center, sigma, seed = args_tuple
    sign = 1.0 if (cand_idx % 2 == 0) else -1.0
    rng = np.random.default_rng(seed)
    dw2 = rng.standard_normal(w2_center.shape, dtype=np.float32)
    db2 = rng.standard_normal(b2_center.shape, dtype=np.float32)

    pol = dict(_W_BASE)
    pol["w2"] = (w2_center + (sign * sigma) * dw2).astype(np.float32)
    pol["b2"] = (b2_center + (sign * sigma) * db2).astype(np.float32)

    falls = 0
    total_soft = 0.0
    reg_pen = 0.0
    asym_pen = 0.0
    for label, spd in SPEEDS:
        fell, m = rollout_amp(_W_MODEL, _W_DATA, _W_SIDS, pol, spd)
        if fell or not m:
            falls += 1
            total_soft += 50.0
            continue
        m["region_dev"] = float(rank_worst_regions(m, _W_REFS[label])[0][1])
        z = soft_z(m, _W_REFS[label])
        total_soft += sum(z.values())
        asym_pen += (
            0.14 * (float(m["hip_asym"]) + float(m["knee_asym"]) + 0.55 * float(m["arm_asym"]))
            + 6.0 * abs(float(m["stance_ratio"]) - 1.0)
            + 0.25 * max(0.0, float(m["step_len_asym"]) - 4.0)
            + 0.30 * max(0.0, float(m["ic_knee_diff"]) - 4.0)
            + 0.35 * max(0.0, float(m["knee_mean_diff"]) - 2.5)
            + 0.18 * max(0.0, float(m["ic_knee_mean"]) - 12.0)
        )
        if label in _W_CHAMP_Z:
            for k, zv in z.items():
                diff = zv - _W_CHAMP_Z[label].get(k, 0.0)
                if diff > 0.70:
                    reg_pen += 6.0 * (diff - 0.70)

    if falls > 0:
        fit = -200.0 - 50.0 * falls - total_soft
    else:
        fit = -total_soft - reg_pen - asym_pen
    return cand_idx, float(fit), float(total_soft), int(falls), float(asym_pen)


def main() -> None:
    p = argparse.ArgumentParser(description="Direct 16-Core CPU MuJoCo 4.1.0 OpenAI-ES Polisher for Walk/Jog/Run AMP.")
    p.add_argument("--base-bin", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--generations", type=int, default=200)
    p.add_argument("--pop-pairs", type=int, default=16)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--sigma", type=float, default=0.0025)
    p.add_argument("--lr", type=float, default=0.0009)
    p.add_argument("--seed", type=int, default=601)
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir if args.out_dir.is_absolute() else (root / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pol = load_ampw(args.base_bin)
    w2 = pol["w2"].copy().astype(np.float32)
    b2 = pol["b2"].copy().astype(np.float32)

    mjm = mujoco.MjModel.from_xml_path(str(root / "models" / "phc_humanoid.xml"))
    mjd = mujoco.MjData(mjm)
    sids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    refs = build_cmu_reference(mjm, mjd, sids, root)

    champ_z = {}
    if CHAMP_JSON.exists():
        ch = json.loads(CHAMP_JSON.read_text())
        champ_z = {sp: ch["speeds"][sp]["z"] for sp in ch["speeds"]}

    def eval_center_full(pol_c: dict) -> tuple[int, int, int, float, float, float]:
        falls = 0
        soft_tot = 0.0
        max_reg = 0.0
        max_asym = 0.0
        for label, spd in SPEEDS:
            fell, m = rollout_amp(mjm, mjd, sids, pol_c, spd)
            if fell or not m:
                falls += 1
                soft_tot += 50.0
                continue
            m["region_dev"] = float(rank_worst_regions(m, refs[label])[0][1])
            z = soft_z(m, refs[label])
            soft_tot += sum(z.values())
            max_asym = max(max_asym, float(m["hip_asym"]), float(m["knee_asym"]), float(m["arm_asym"]))
            if label in champ_z:
                for k, zv in z.items():
                    max_reg = max(max_reg, zv - champ_z[label].get(k, 0.0))
        if falls == 0:
            p8 = push_test(mjm, sids, pol_c, mag=260.0)
            m7 = morph_suite(pol_c) if p8 >= 7 else 0
        else:
            p8, m7 = 0, 0
        return falls, m7, p8, soft_tot, max_reg, max_asym

    best_bin = out_dir / "amp_policy.bin"
    _save_ampw_dict(pol, best_bin)
    f0, m0, p0, s0, r0, a0 = eval_center_full(pol)
    best_key = (int(f0 == 0), m0, p0, int(a0 <= 10.0), -s0)
    print(f"=== AMP CPU-ES START ({args.base_bin.parent.name}) | falls={f0} morph={m0}/7 push={p0}/8 soft={s0:.2f} maxReg={r0:+.2f} maxAsym={a0:.1f}% ===", flush=True)

    m_w2, v_w2 = np.zeros_like(w2), np.zeros_like(w2)
    m_b2, v_b2 = np.zeros_like(b2), np.zeros_like(b2)
    beta1, beta2, eps_a = 0.9, 0.999, 1e-8
    t0 = time.perf_counter()

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(root), str(args.base_bin), json.dumps(champ_z)),
    ) as pool:
        for gen in range(1, args.generations + 1):
            frac = (gen - 1) / max(args.generations - 1, 1)
            sigma_now = args.sigma * (0.35 + 0.65 * (1.0 - frac))
            lr_now = args.lr * (0.25 + 0.75 * 0.5 * (1.0 + np.cos(np.pi * frac)))

            tasks, seeds = [], []
            for k in range(args.pop_pairs):
                sd = args.seed * 100000 + gen * 1000 + k
                seeds.append(sd)
                tasks.append((2 * k, w2, b2, sigma_now, sd))
                tasks.append((2 * k + 1, w2, b2, sigma_now, sd))

            results = list(pool.map(_eval_candidate, tasks))
            results.sort(key=lambda r: r[0])

            fits = np.array([r[1] for r in results], dtype=np.float64)
            softs = np.array([r[2] for r in results], dtype=np.float64)
            falls_a = np.array([r[3] for r in results], dtype=np.int32)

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
                fc, mc, pc, sc, rc, ac = eval_center_full(pol_c)
                el = time.perf_counter() - t0
                n0 = int((falls_a == 0).sum())
                min_s = float(softs[falls_a == 0].min()) if n0 > 0 else 99.9
                print(
                    f"[Gen {gen:3d}/{args.generations} | {el:6.1f}s] popOK={n0:2d}/{2*args.pop_pairs} minPopSoft={min_s:5.2f} | "
                    f"CENTER: falls={fc} morph={mc}/7 push={pc}/8 soft={sc:5.2f} maxReg={rc:+.2f} maxAsym={ac:4.1f}%",
                    flush=True,
                )
                key = (int(fc == 0), mc, pc, int(ac <= 10.0), -sc)
                if key > best_key and rc <= 0.90:
                    best_key = key
                    _save_ampw_dict(pol_c, best_bin)
                    print(f"  >>> NEW BEST AMP CPU-ES CHAMPION SAVED: falls={fc} morph={mc}/7 push={pc}/8 soft={sc:.2f} maxAsym={ac:.1f}%!", flush=True)

    print(f"Done AMP CPU-ES! Total time: {time.perf_counter() - t0:.1f}s | Best: {best_key} -> {best_bin}", flush=True)


if __name__ == "__main__":
    main()
