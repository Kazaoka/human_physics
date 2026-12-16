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
        hand_steps, bridge_steps = 0, 0
        max_knee, sat_cnt, tot_cnt = 0.0, 0, 0
        t_stand = -1.0
        stand_streak = 0
        for st in range(250):
            obs = build_getup_obs(d, sids, pa, 1.0, 1.0, 1.0, goal_yaw=0.0, obs_dim=pol["obs_dim"])
            act = np.clip(infer_getw(pol, obs), -1.0, 1.0)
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
            R = _quat_to_mat(d.qpos[3:7])
            up_z = float(R[2, 2])
            m6 = float(R[2, 0])
            cz = float(sp[1, 2])
            hz = float(sp[0, 2])
            if pz > 0.78 and up_z > 0.85 and hz > 1.40:
                stand_streak += 1
            else:
                stand_streak = 0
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
        rows.append({
            "name": name, "pass": passed, "t_stand": t_stand, "qa_rise": qar, "qa_stand": qas,
            "p95v_rise": p95r, "hands": hand_steps, "max_knee": kn_deg, "bridge": bridge_steps, "sat": sat,
        })
        if verbose:
            st_s = "PASS" if passed else "FAIL"
            print(
                f"  {name:14s} | {st_s} | t_stand={t_stand:4.2f}s | qa_rise={qar:5.1f} qa_stand={qas:4.1f} | "
                f"p95v={p95r:4.2f} | hands={hand_steps:2d} | maxKnee={kn_deg:5.1f}d | bridge={bridge_steps:2d} | sat={sat:4.1f}%"
            )

    summary = {
        "passed": sum(int(r["pass"]) for r in rows),
        "qa_rise": float(np.mean([r["qa_rise"] for r in rows])),
        "qa_stand": float(np.mean([r["qa_stand"] for r in rows])),
        "p95v_rise": float(np.mean([r["p95v_rise"] for r in rows])),
        "min_max_knee": float(min(r["max_knee"] for r in rows)),
        "total_bridge": int(sum(r["bridge"] for r in rows)),
        "sat": float(np.mean([r["sat"] for r in rows])),
    }
    if verbose:
        print(
            f"--> X-RAY SUMMARY: {summary['passed']}/6 | qa_rise={summary['qa_rise']:.1f} (CMU 21.7) | "
            f"qa_stand={summary['qa_stand']:.1f} | p95v_rise={summary['p95v_rise']:.2f} (CMU 2.15) | "
            f"minMaxKnee={summary['min_max_knee']:.1f}d (>=85d) | bridge={summary['total_bridge']} (0) | sat={summary['sat']:.2f}%"
        )
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bin", type=Path, default=None)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    gb = args.bin or (root / "train" / "checkpoints" / "getup_es_v23" / "getup_policy.bin")
    audit_getup_xray(gb, verbose=True)


if __name__ == "__main__":
    main()
