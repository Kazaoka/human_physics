"""Measure reactive arm usage during early stumble (0.0-0.6s) vs settled stance (1.2-2.5s)
plus all remaining v2.3.0 headroom (subdued_v6 FSM, run chest pitch, walk slow/CoT, impact shZ).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import mujoco
import numpy as np

TRAIN_DIR = Path(__file__).resolve().parent
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

import diagnose_v220_issues as D
from eval_master_bundle import run_50_trial_v172


def measure_phase_arms(label: str, pol: D.FastAmpw, m, sids, cb, mf, scenarios):
    early_rom_sy, early_rom_sx, early_el, early_fr, early_max_abs_sy, early_max_abs_sx = [], [], [], [], [], []
    late_cross, late_b55, late_shz, late_fr, late_hd = [], [], [], [], []
    fells = 0
    for init_fn, yaw, secs in scenarios:
        d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
        d.qpos[2] = 0.922; d.qpos[3] = 1.0
        init_fn(d); mujoco.mj_forward(m, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
        sy_e, sx_e, el_e, fr_e = [], [], [], []
        h_late = []
        fell = False
        for s in range(int(secs / 0.02)):
            mt = D.get_metrics(m, d, sids, cb, 1.0, 1.0)
            if mt["upZ"] < 0.48 or mt["pzN"] < 0.48:
                fell = True; break
            pa[:] = pol.forward(D.build_obs(d, sids, pa, yaw, 0.0, 1.0))
            for _ in range(4):
                fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
            q = d.qpos[7:40]
            fr = np.abs(d.actuator_force) / np.maximum(mf, 1.0)
            arm_fr = float(np.mean(fr[[D.J_RSY,D.J_RSX,D.J_RSZ,D.J_REL,D.J_LSY,D.J_LSX,D.J_LSZ,D.J_LEL]]))
            if s < 35:  # 0.0 - 0.70s reactive stumble window!
                sy_e.append([np.degrees(q[D.J_RSY]), np.degrees(q[D.J_LSY])])
                sx_e.append([np.degrees(q[D.J_RSX]), np.degrees(q[D.J_LSX])])
                el_e.append([np.degrees(q[D.J_REL]), np.degrees(q[D.J_LEL])])
                fr_e.append(arm_fr)
            elif s >= 65:  # 1.30s+ settled window!
                h_late.append(dict(q=q.copy(), act=pa.copy(), fr=fr.copy(), mt=mt))
        if fell:
            fells += 1; continue
        sy_e = np.array(sy_e); sx_e = np.array(sx_e); el_e = np.array(el_e)
        early_rom_sy.append(float(max(np.ptp(sy_e[:,0]), np.ptp(sy_e[:,1]))))
        early_rom_sx.append(float(max(np.ptp(sx_e[:,0]), np.ptp(sx_e[:,1]))))
        early_max_abs_sy.append(float(np.max(np.abs(sy_e))))
        early_max_abs_sx.append(float(np.max(np.abs(sx_e))))
        early_el.append(float(np.min(el_e)))
        early_fr.append(float(np.mean(fr_e)))
        if h_late:
            al = D.arm_stats(h_late)
            late_cross.append(al["cross"]); late_b55.append(al["bent55"])
            late_shz.append(max(abs(float(al["rsz"])), abs(float(al["lsz"]))))
            late_fr.append(al["arm_fr"]); late_hd.append(al["min_hd"])
    print(f"  {label:18s}: fells={fells}/{len(scenarios)} | "
          f"EARLY(0-0.7s): shY_max={np.mean(early_max_abs_sy):4.1f}d(rom {np.mean(early_rom_sy):4.1f}) "
          f"shX_max={np.mean(early_max_abs_sx):4.1f}d(rom {np.mean(early_rom_sx):4.1f}) "
          f"el_pk={np.mean(early_el):5.1f}d fr={np.mean(early_fr):.3f} | "
          f"LATE(1.3s+): cross={np.mean(late_cross):4.1f}% b55={np.mean(late_b55):4.1f}% "
          f"shZ={np.mean(late_shz):4.1f}d fr={np.mean(late_fr):.3f} minHD={np.min(late_hd):.2f}")


def main():
    m = D.build_archetype_model(1.0, 1.0)
    sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in D.KEYPOINT_SITES]
    cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
    mf = np.abs(m.actuator_forcerange[:, 1]).astype(np.float32)

    IMP = D.FastAmpw(D.POL_DIR / "impact_policy.bin")
    REC = D.FastAmpw(D.POL_DIR / "recovery_policy.bin")
    STP = D.FastAmpw(D.POL_DIR / "stop_policy.bin")

    print("=" * 115)
    print("EARLY REACTIVE STUMBLE ARM DYNAMICS (0.0-0.7s) vs SETTLED STANDING ARMS (1.3s+)")
    print("=" * 115)
    kick_095 = [(lambda d, vx=0.95*math.cos(math.radians(deg)), vy=0.95*math.sin(math.radians(deg)): d.qvel.__setitem__(slice(0,2), [vx, vy]), 0.0, 3.0) for deg in range(0, 360, 45)]
    kick_135 = [(lambda d, vx=1.35*math.cos(math.radians(deg)), vy=1.35*math.sin(math.radians(deg)): d.qvel.__setitem__(slice(0,2), [vx, vy]), 0.0, 3.2) for deg in range(0, 360, 45)]
    kick_front = [(lambda d, v=v: d.qvel.__setitem__(0, -v), 0.0, 3.2) for v in (0.85, 1.10, 1.35)]
    kick_rear  = [(lambda d, v=v: d.qvel.__setitem__(0,  v), 0.0, 3.2) for v in (0.85, 1.10, 1.35)]
    kick_lat   = [(lambda d, v=v: d.qvel.__setitem__(1,  v), 0.0, 3.2) for v in (-1.35, -0.95, 0.95, 1.35)]

    measure_phase_arms("IMPACT 0.95 (8dir)", IMP, m, sids, cb, mf, kick_095)
    measure_phase_arms("IMPACT 1.35 (8dir)", IMP, m, sids, cb, mf, kick_135)
    measure_phase_arms("IMPACT FRONT hit",   IMP, m, sids, cb, mf, kick_front)
    measure_phase_arms("IMPACT REAR hit",    IMP, m, sids, cb, mf, kick_rear)
    measure_phase_arms("IMPACT LATERAL hit", IMP, m, sids, cb, mf, kick_lat)
    measure_phase_arms("RECOV  0.95 (8dir)", REC, m, sids, cb, mf, kick_095)
    measure_phase_arms("RECOV  1.35 (8dir)", REC, m, sids, cb, mf, kick_135)
    measure_phase_arms("RECOV  FRONT hit",   REC, m, sids, cb, mf, kick_front)
    measure_phase_arms("RECOV  REAR hit",    REC, m, sids, cb, mf, kick_rear)
    measure_phase_arms("RECOV  LATERAL hit", REC, m, sids, cb, mf, kick_lat)
    nudge_070 = [(lambda d, vx=0.70*math.cos(math.radians(deg)), vy=0.70*math.sin(math.radians(deg)): d.qvel.__setitem__(slice(0,2), [vx, vy]), 0.0, 3.0) for deg in range(0, 360, 45)]
    measure_phase_arms("STOP   0.70 (8dir)", STP, m, sids, cb, mf, nudge_070)

    print("\n--- CHECK SUBDUED_V6 + CRISP_R90 WITH NEW v2.3.0 RECOVERY_R4A ---")
    for gname in ("getup_policy.bin", "getup_policy_crisp.bin", "getup_policy_subdued.bin"):
        pols = {
            "getup": D.POL_DIR / gname,
            "amp": D.POL_DIR / "amp_policy.bin",
            "recovery": D.POL_DIR / "recovery_policy.bin",
            "impact": D.POL_DIR / "impact_policy.bin",
            "stop": D.POL_DIR / "stop_policy.bin",
        }
        res = run_50_trial_v172(pols)
        print(f"  {gname:26s}: {res}")


if __name__ == "__main__":
    main()
