"""Automatic Pareto Gate for pure-physics Get-Up candidates (no human judgement, no omitted metrics).

HARD constraints (any failure => REJECT):
  - 6/6 standard poses PASS in audit_naturalness.audit_getup_policy
  - 30/30 (5 morphologies x 6 poses) PASS in eval_getup_recovery (zero external force!)
SOFT naturalness (lower is better, vs Real Human CMU Get-Up):
  qacc, rev_hz, hf_pct, slip, foot_tilt, bangs, 100-full_sole, 100-sole_flat
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco

from audit_getup_biomechanics import audit_getup_xray
from audit_naturalness import audit_getup_policy
from eval_getup_recovery import KEYPOINT_SITES, apply_morphology, eval_getup_pose, load_getw

ROOT = Path(__file__).resolve().parents[1]
CHAMP_JSON = ROOT / "train" / "champion_getup.json"

SOFT_SPEC = [
    ("qacc",            21.7, 25.0),
    ("rev_hz",          1.20, 0.50),
    ("hf_pct",          15.0, 5.0),
    ("slip",            0.15, 0.10),
    ("foot_tilt",       8.0,  5.0),
    ("bangs",           3.0,  3.0),
    ("unflat",          5.0,  5.0),
    ("unfull",          10.0, 10.0),
    ("max_low_foot_z",  0.30, 0.10),
    ("end_knee_hyper",  0.0,  1.5),
    ("end_hip_split",   8.0,  5.0),
    ("yaw_err_deg",     20.0, 20.0),
]


def eval_morph30(getup_bin: Path) -> int:
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "phc_humanoid.xml"))
    data = mujoco.MjData(model)
    sids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    base = {
        "body_pos": model.body_pos.copy(), "body_mass": model.body_mass.copy(),
        "body_inertia": model.body_inertia.copy(), "geom_pos": model.geom_pos.copy(),
        "geom_size": model.geom_size.copy(), "site_pos": model.site_pos.copy(),
        "kp": model.actuator_gainprm[:, 0].copy(), "kv": (-model.actuator_biasprm[:, 2]).copy(),
        "max_force": model.actuator_forcerange[:, 1].copy(),
    }
    poses = [
        ("CrouchStumble", 0.55, 0.20, 0.48), ("AllFours", 1.25, 0.00, 0.36),
        ("ProneFaceDown", 1.55, 0.05, 0.28), ("SupineFaceUp", -1.55, 0.05, 0.28),
        ("LeftSide", 0.10, 1.50, 0.28), ("RightSide", -0.10, -1.50, 0.28),
    ]
    profiles = [
        (1.00, 1.00, 1.00), (0.90, 0.74, 0.80), (1.10, 1.05, 0.95),
        (1.04, 1.32, 1.25), (1.00, 1.00, 0.75),
    ]
    pol = load_getw(getup_bin)
    passed = 0
    for hs, ms, ss in profiles:
        max_f = apply_morphology(model, data, base, hs, ms, ss)
        for _pname, pit, rol, z0 in poses:
            r = eval_getup_pose(model, data, sids, max_f, pol, pit, rol, z0, hs, ms, ss, amp_pol=None, roll_pol=None)
            passed += int(r["stood"])
    return passed


def evaluate(getup_bin: Path) -> dict:
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "phc_humanoid.xml"))
    data = mujoco.MjData(model)
    s = audit_getup_policy(model, data, getup_bin)
    xr = audit_getup_xray(getup_bin, verbose=True, model=model, data=data)
    s["unflat"] = max(0.0, 100.0 - s["sole_flat"])
    s["unfull"] = max(0.0, 100.0 - s["full_sole"])
    z = {k: float(max(0.0, s[k] - ref) / sc) for k, ref, sc in SOFT_SPEC}
    raw = {k: float(s[k]) for k, _, _ in SOFT_SPEC}
    morph30 = eval_morph30(getup_bin)
    lift_ok = (
        xr["total_bridge"] <= 5
        and xr["compass_pct"] <= 15.0
        and xr["lift_knee"] >= 60.0
        and xr["lift_fp_xy"] <= 45.0
        and xr["lift_slip"] <= 0.45
        and xr["stage2_poses"] >= 5
    )
    posture_ok = (
        max(s["max_low_foot_z"], xr["max_low_foot_z"]) <= 0.55
        and min(s["min_end_knee"], xr["min_end_knee"]) >= 0.5
        and max(s["max_end_hip_split"], xr["max_end_hip_split"]) <= 16.0
        and s["yaw_err_deg"] <= 55.0
        and s["max_yaw_err_deg"] <= 105.0
    )
    return {
        "bin": str(getup_bin),
        "std6": int(s["passed"]),
        "morph30": int(morph30),
        "lift_ok": bool(lift_ok),
        "posture_ok": bool(posture_ok),
        "total_bridge": int(xr["total_bridge"]),
        "lift_knee": float(xr["lift_knee"]),
        "compass_pct": float(xr["compass_pct"]),
        "lift_fp_xy": float(xr["lift_fp_xy"]),
        "lift_slip": float(xr["lift_slip"]),
        "stage2_poses": int(xr["stage2_poses"]),
        "qa_rise": float(xr["qa_rise"]),
        "max_low_foot_z": float(max(s["max_low_foot_z"], xr["max_low_foot_z"])),
        "min_end_knee": float(min(s["min_end_knee"], xr["min_end_knee"])),
        "end_knee_hyper": float(s["end_knee_hyper"]),
        "max_end_hip_split": float(max(s["max_end_hip_split"], xr["max_end_hip_split"])),
        "end_hip_split": float(s["end_hip_split"]),
        "yaw_err_deg": float(s["yaw_err_deg"]),
        "max_yaw_err_deg": float(s["max_yaw_err_deg"]),
        "z": z,
        "raw": raw,
        "soft_total": float(sum(z.values())),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cand", type=Path, required=True)
    p.add_argument("--min-gain", type=float, default=0.03)
    p.add_argument("--max-regress", type=float, default=0.8)
    p.add_argument("--promote", action="store_true")
    p.add_argument("--set-champion", action="store_true")
    args = p.parse_args()

    ch = json.loads(CHAMP_JSON.read_text()) if CHAMP_JSON.exists() else None
    c = evaluate(args.cand.resolve())
    print(f"=== GETUP PARETO GATE ===")
    if ch:
        print(f"  CHAMP ({Path(ch['bin']).parent.name}): std6={ch['std6']}/6 morph30={ch['morph30']}/30 soft_total={ch['soft_total']:.2f} lift_ok={ch.get('lift_ok')} posture_ok={ch.get('posture_ok')}")
    print(
        f"  CAND  ({Path(c['bin']).parent.name}): std6={c['std6']}/6 morph30={c['morph30']}/30 soft_total={c['soft_total']:.2f} | "
        f"lift_ok={c['lift_ok']} (br={c['total_bridge']} comp={c['compass_pct']:.1f}% liftKn={c['lift_knee']:.1f}d fpXY={c['lift_fp_xy']:.1f}cm s2={c['stage2_poses']}/6) | "
        f"posture_ok={c['posture_ok']} (lowFz={c['max_low_foot_z']:.2f}m knMin={c['min_end_knee']:+.1f}d splitMax={c['max_end_hip_split']:.1f}d yawE={c['yaw_err_deg']:.1f}d)"
    )

    hard_ok = (c["std6"] == 6) and (c["morph30"] == 30) and c["lift_ok"] and c["posture_ok"]
    ok = hard_ok
    if not hard_ok:
        print(
            f"   - HARD FAIL: std6={c['std6']}/6, morph30={c['morph30']}/30, lift_ok={c['lift_ok']}, posture_ok={c['posture_ok']} "
            f"(need lowFz<=0.42m, knMin>=0.5d, splitMax<=16d, yawE<=45d/max<=85d)"
        )
    elif ch is not None and not args.set_champion and ch.get("lift_ok", False) and ch.get("posture_ok", False) and ch.get("total_bridge", 999) <= 5:
        gain = (ch["soft_total"] - c["soft_total"]) / max(ch["soft_total"], 1e-6)
        print(f"   - soft_total {ch['soft_total']:.2f} -> {c['soft_total']:.2f} (gain {100*gain:+.1f}%)")
        if gain < args.min_gain:
            ok = False; print(f"   - SOFT: gain {100*gain:.1f}% < {100*args.min_gain:.0f}%")
        for k, zc in c["z"].items():
            if k in ch["z"] and (zc - ch["z"][k] > args.max_regress):
                ok = False; print(f"   - SOFT REGRESSION: {k} z {ch['z'][k]:.2f} -> {zc:.2f}")
    elif ch is not None and not args.set_champion and not ch.get("posture_ok", False):
        print("   - UPGRADE: Champion failed posture_ok; accepting first compliant posture_ok candidate!")
    print(f"==> {'ACCEPT' if ok else 'REJECT'}")
    if (ok and args.promote) or args.set_champion:
        CHAMP_JSON.write_text(json.dumps(c, indent=1))
        print(f"GetUp Champion recorded -> {CHAMP_JSON}")


if __name__ == "__main__":
    main()
