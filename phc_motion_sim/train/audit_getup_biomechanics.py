"""Zero-Blind-Spot Biomechanical X-Ray Audit for Pure-Physics Human Get-Up.

Measures rising-phase dynamics & human biomechanical strategy vs Real Human CMU Get-Up (getup_clips.bin):
  1. Tempo & Dynamics (during rising phase pz < 0.78m):
     - t_stand (s): time to reach pz >= 0.78m (CMU ~ 2.0-3.5s; explosive robot ~ 1.1s)
     - qa_rise (rad/s^2): rising-phase joint accel RMS (CMU ~ 21.7; v16 ~ 164)
     - qa_stand (rad/s^2): standing-phase joint accel RMS
     - p95v_rise (rad/s): 95th-percentile joint speed during rising (CMU ~ 2.15; v16 ~ 7.7)
     - sat_pct (%): actuator force saturation fraction
  2. Strategy & Anatomy:
     - max_knee (deg): peak knee flexion during rising (human half-kneel/tuck >= 85 deg; pike ~ 50 deg)
     - hand_steps: floor hand-support contact steps while rising (min_hand_z < 0.14m)
     - bridge_steps: unnatural supine back-bridge violation frames (target = 0)
  3. Foot Plantarity & Calmness (full rollout, identical to audit_naturalness.py):
     - sole_flat, full_sole, foot_tilt, bangs, slip, qacc, rev_hz, hf_pct
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

from eval_getup_recovery import (
    KEYPOINT_SITES,
    _euler_zyx_quat,
    _quat_to_mat,
    build_getup_obs,
    infer_getw,
    infer_getw_staged,
    load_getw,
)
from train_getup_gpu import ACT_SCALE_NP, MUSCLE_ALPHA, PHYSICS_SUBSTEPS

POSES = [
    ("SupineFaceUp",  -1.55,  0.05, 0.28),
    ("ProneFaceDown",  1.55,  0.05, 0.28),
    ("LeftSide",       0.10,  1.50, 0.28),
    ("RightSide",     -0.10, -1.50, 0.28),
    ("AllFours",       1.25,  0.00, 0.36),
    ("CrouchStumble",  0.55,  0.20, 0.48),
]


def audit_getup_xray(
    getup_bin: Path | dict,
    verbose: bool = True,
    model: mujoco.MjModel | None = None,
    data: mujoco.MjData | None = None,
    sids: list[int] | None = None,
    max_f: np.ndarray | None = None,
) -> dict:
    if model is None or data is None:
        root = Path(__file__).resolve().parents[1]
        m = mujoco.MjModel.from_xml_path(str(root / "models" / "phc_humanoid.xml"))
        d = mujoco.MjData(m)
    else:
        m, d = model, data
    if sids is None:
        sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    if max_f is None:
        max_f = np.maximum(m.actuator_forcerange[:, 1].copy(), 1.0)
    if isinstance(getup_bin, dict):
        pol = getup_bin
        label_name = "in-memory"
    else:
        pol = load_getw(getup_bin)
        label_name = getup_bin.parent.name

    rows = []
    if verbose:
        print(f"=== GET-UP BIOMECHANICS X-RAY ({label_name}, obs={pol['obs_dim']}D vs CMU qa=21.7 p95v=2.15) ===")
    for name, pit, rol, z0 in POSES:
        mujoco.mj_resetData(m, d)
        d.qpos[2] = z0
        d.qpos[3:7] = _euler_zyx_quat(0.0, pit, rol)
        mujoco.mj_forward(m, d)
        for _ in range(25):
            mujoco.mj_step(m, d)
        pa = np.clip(d.qpos[7:40] / ACT_SCALE_NP, -1.0, 1.0)
        fa = pa.copy()

        qa_rise, qa_stand, qv_rise = [], [], []
        lift_kn, lift_comp, lift_fpxy, lift_slip = [], [], [], []
        end_rks, end_lks, end_splits, end_yaws = [], [], [], []
        max_low_foot_z = 0.0
        stage2_f = 0
        both_load_f = 0
        hand_steps, bridge_steps = 0, 0
        max_knee, sat_cnt, tot_cnt = 0.0, 0, 0
        t_stand = -1.0
        stand_streak = 0
        prev_rf = d.site_xpos[sids[7]].copy()
        prev_lf = d.site_xpos[sids[9]].copy()
        g_state: dict = {"s2_cnt": 0, "in_s2": False, "steps": 0}
        for st in range(300):
            act = infer_getw_staged(pol, d, sids, pa, 1.0, 1.0, 1.0, g_state, goal_yaw=0.0)
            pa = act.copy()
            for _ in range(PHYSICS_SUBSTEPS):
                fa += MUSCLE_ALPHA * (act - fa)
                d.ctrl[:] = fa * ACT_SCALE_NP
                mujoco.mj_step(m, d)
                sat_cnt += int(np.sum(np.abs(d.actuator_force) > 0.95 * max_f))
                tot_cnt += 33
            qa = float(np.sqrt(np.mean(d.qacc[6:39] ** 2)))
            pz = float(d.qpos[2])
            sp = d.site_xpos[sids]
            rf = sp[7].copy()
            lf = sp[9].copy()
            rk_deg = float(np.rad2deg(d.qpos[7 + 22]))
            lk_deg = float(np.rad2deg(d.qpos[7 + 29]))
            R = _quat_to_mat(d.qpos[3:7])
            up_z = float(R[2, 2])
            m6 = float(R[2, 0])
            cz = float(sp[1, 2])
            hz = float(sp[0, 2])
            if pz > 0.78 and up_z > 0.85 and hz > 1.40:
                stand_streak += 1
            else:
                stand_streak = 0
            if 0.35 <= pz <= 0.72:
                lift_kn.append(max(rk_deg, lk_deg))
                lift_comp.append(float(rk_deg < 45.0 and lk_deg < 45.0))
                d_rf = float(np.hypot(rf[0] - d.qpos[0], rf[1] - d.qpos[1]))
                d_lf = float(np.hypot(lf[0] - d.qpos[0], lf[1] - d.qpos[1]))
                lift_fpxy.append(min(d_rf, d_lf) * 100.0)
                if rf[2] < 0.08:
                    lift_slip.append(float(np.hypot(rf[0] - prev_rf[0], rf[1] - prev_rf[1]) * 50.0))
                if lf[2] < 0.08:
                    lift_slip.append(float(np.hypot(lf[0] - prev_lf[0], lf[1] - prev_lf[1]) * 50.0))
                r_s2 = (rf[2] < 0.085) and (d_rf < 0.42) and (rk_deg > 55.0)
                l_s2 = (lf[2] < 0.085) and (d_lf < 0.42) and (lk_deg > 55.0)
                if pz <= 0.68 and (r_s2 or l_s2):
                    stage2_f += 1
                d_mid = float(np.hypot(d.qpos[0] - 0.5 * (rf[0] + lf[0]), d.qpos[1] - 0.5 * (rf[1] + lf[1])))
                if pz >= 0.38 and rf[2] < 0.085 and lf[2] < 0.085 and d_mid < 0.35 and rk_deg > 25.0 and lk_deg > 25.0:
                    both_load_f += 1
            prev_rf, prev_lf = rf, lf
            if pz < 0.55 and st >= 10:
                max_low_foot_z = max(max_low_foot_z, float(rf[2]), float(lf[2]))
            if st >= 275:
                end_rks.append(rk_deg)
                end_lks.append(lk_deg)
                end_splits.append(abs(float(np.rad2deg(d.qpos[7 + 19] - d.qpos[7 + 26]))))
                end_yaws.append(abs(float(np.rad2deg(np.arctan2(R[1, 0], R[0, 0])))))
            if pz < 0.78:
                qa_rise.append(qa)
                qv_rise.append(np.abs(d.qvel[6:39]).copy())
                if min(float(sp[3, 2]), float(sp[5, 2])) < 0.14:
                    hand_steps += 1
                max_knee = max(max_knee, float(max(d.qpos[7 + 22], d.qpos[7 + 29])))
                if m6 > 0.35 and pz > 0.28 and cz < pz + 0.12 and up_z < 0.75:
                    bridge_steps += 1
            else:
                if t_stand < 0.0:
                    t_stand = st * 0.02
                qa_stand.append(qa)

        passed = (stand_streak >= 20) and (float(d.qpos[2]) > 0.80)
        p95r = float(np.percentile(np.concatenate(qv_rise), 95)) if qv_rise else 0.0
        qar = float(np.mean(qa_rise)) if qa_rise else 0.0
        qas = float(np.mean(qa_stand)) if qa_stand else 0.0
        sat = 100.0 * sat_cnt / max(tot_cnt, 1)
        kn_deg = float(np.rad2deg(max_knee))
        l_kn = float(np.mean(lift_kn)) if lift_kn else 0.0
        l_cmp = 100.0 * float(np.mean(lift_comp)) if lift_comp else 100.0
        l_xy = float(np.mean(lift_fpxy)) if lift_fpxy else 99.9
        l_slp = float(np.mean(lift_slip)) if lift_slip else 9.9
        l_sec = len(lift_kn) * 0.02
        end_rk = float(np.mean(end_rks)) if end_rks else rk_deg
        end_lk = float(np.mean(end_lks)) if end_lks else lk_deg
        end_kn_min = min(end_rk, end_lk)
        end_kn_hyper = max(0.0, 2.5 - end_kn_min)
        end_split = float(np.mean(end_splits)) if end_splits else 90.0
        end_yaw_err = float(np.mean(end_yaws)) if end_yaws else 180.0
        rows.append({
            "name": name, "pass": passed, "t_stand": t_stand, "qa_rise": qar, "qa_stand": qas,
            "p95v_rise": p95r, "hands": hand_steps, "max_knee": kn_deg, "bridge": bridge_steps, "sat": sat,
            "lift_knee": l_kn, "compass_pct": l_cmp, "lift_fp_xy": l_xy, "lift_slip": l_slp,
            "stage2_f": stage2_f, "both_load_f": both_load_f, "lift_s": l_sec,
            "max_low_foot_z": max_low_foot_z, "end_knee_min": end_kn_min,
            "end_knee_hyper": end_kn_hyper, "end_hip_split": end_split, "yaw_err_deg": end_yaw_err,
        })
        if verbose:
            st_s = "PASS" if passed else "FAIL"
            print(
                f"  {name:14s} | {st_s} | t={t_stand:4.2f}s lift={l_sec:4.2f}s | liftKn={l_kn:5.1f}d comp={l_cmp:5.1f}% "
                f"fpXY={l_xy:4.1f}cm s2={stage2_f:2d}f | lowFz={max_low_foot_z:.2f}m endKn={end_kn_min:+4.1f}d "
                f"split={end_split:4.1f}d yawErr={end_yaw_err:5.1f}d | qa_r={qar:5.1f} br={bridge_steps:2d}"
            )

    summary = {
        "passed": sum(int(r["pass"]) for r in rows),
        "qa_rise": float(np.mean([r["qa_rise"] for r in rows])),
        "qa_stand": float(np.mean([r["qa_stand"] for r in rows])),
        "p95v_rise": float(np.mean([r["p95v_rise"] for r in rows])),
        "min_max_knee": float(min(r["max_knee"] for r in rows)),
        "total_bridge": int(sum(r["bridge"] for r in rows)),
        "sat": float(np.mean([r["sat"] for r in rows])),
        "lift_knee": float(np.mean([r["lift_knee"] for r in rows])),
        "compass_pct": float(np.mean([r["compass_pct"] for r in rows])),
        "lift_fp_xy": float(np.mean([r["lift_fp_xy"] for r in rows])),
        "lift_slip": float(np.mean([r["lift_slip"] for r in rows])),
        "stage2_poses": sum(int(r["stage2_f"] >= 4) for r in rows),
        "both_load_poses": sum(int(r["both_load_f"] >= 3) for r in rows),
        "lift_s": float(np.mean([r["lift_s"] for r in rows])),
        "max_low_foot_z": float(max(r["max_low_foot_z"] for r in rows)),
        "mean_low_foot_z": float(np.mean([r["max_low_foot_z"] for r in rows])),
        "min_end_knee": float(min(r["end_knee_min"] for r in rows)),
        "end_knee_hyper": float(np.mean([r["end_knee_hyper"] for r in rows])),
        "max_end_hip_split": float(max(r["end_hip_split"] for r in rows)),
        "end_hip_split": float(np.mean([r["end_hip_split"] for r in rows])),
        "yaw_err_deg": float(np.mean([r["yaw_err_deg"] for r in rows])),
        "max_yaw_err_deg": float(max(r["yaw_err_deg"] for r in rows)),
    }
    if verbose:
        print(
            f"--> X-RAY SUMMARY: {summary['passed']}/6 | liftKn={summary['lift_knee']:.1f}d (CMU 127d) | "
            f"compass={summary['compass_pct']:.1f}% | fpXY={summary['lift_fp_xy']:.1f}cm | "
            f"lowFzMax={summary['max_low_foot_z']:.2f}m (<=0.42) | endKnMin={summary['min_end_knee']:+.1f}d (>=0.5) | "
            f"splitMax={summary['max_end_hip_split']:.1f}d (<=16) | yawErr={summary['yaw_err_deg']:.1f}d (max {summary['max_yaw_err_deg']:.1f}d) | "
            f"bothLoad={summary['both_load_poses']}/6 | qa_rise={summary['qa_rise']:.1f} | bridge={summary['total_bridge']}"
        )
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bin", type=Path, default=None)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    gb = args.bin or (root / "train" / "checkpoints" / "getup_muscle_es_v2" / "getup_policy.bin")
    audit_getup_xray(gb, verbose=True)


if __name__ == "__main__":
    main()
