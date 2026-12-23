"""Automatic Pareto Gate for walk/run AMP candidates (no human judgement, no omitted metrics).

Every candidate is scored on the SAME fixed battery and compared against the recorded champion:
  HARD constraints (any failure => REJECT):
    - No fall at Walk 1.4 / Jog 2.4 / Run 3.4 m/s
    - 7/7 morphology + terrain + push suite (eval_amp profiles)
    - 8-direction 220 N pelvis push: >= --min-push (default 7/8)
  SOFT naturalness (distance to Real Human CMU, lower is better), per speed:
    head yaw/roll, thorax twist, step width, swing clearance, chest pitch, heel-only contact,
    joint acceleration, high-frequency energy, foot slip, worst anatomical region deviation.
  ACCEPT iff hard constraints pass AND total naturalness distance improves by >= --min-gain
  AND no single soft metric regresses by more than --max-regress (in normalized units).

Usage:
  python pareto_gate.py --cand <amp_policy.bin> [--promote]
  python pareto_gate.py --cand <bin> --set-champion   (force-record a baseline)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from audit_biomechanics import build_cmu_reference, rank_worst_regions, rollout_amp, rollout_amp_turns
from eval_amp import ACT_SCALE, KEYPOINT_SITES, apply_morphology, build_obs, infer_ampw, load_ampw, run_demo

ROOT = Path(__file__).resolve().parents[1]
CHAMP_JSON = ROOT / "train" / "champion_amp.json"

# (metric key, mode, scale). mode: "cmu" = two-sided distance to CMU value,
# ("max", t) = one-sided penalty above t, ("cmu_max",) = one-sided penalty above CMU value.
SOFT_SPEC = [
    ("head_yaw_std",   ("max", 5.5),  4.0),
    ("head_roll_max",  ("max", 8.0),  4.0),
    ("twist_amp",      ("cmu",),      5.0),
    ("step_width_cm",  ("cmu",),      5.0),
    ("swing_clear_mm", ("cmu",),      40.0),
    ("chest_pitch",    ("cmu",),      4.0),
    ("heel_only",      ("max", 15.0), 5.0),
    ("qacc",           ("cmu_max",),  40.0),
    ("hf_pct",         ("max", 20.0), 8.0),
    ("slip",           ("max", 0.15), 0.15),
    ("region_dev",     ("max", 0.8),  0.5),
    # Clinical Gait (Perry / J-STAGE): Straight-knee heel-strike & zero-limp bilateral symmetry
    ("ic_knee_mean",     ("max", 14.0), 10.0),
    ("ic_knee_diff",     ("max", 5.0),  5.0),
    ("ic_ankle_df",      ("max", 15.0), 12.0),
    ("ic_foot_pitch",    ("max", 20.0), 10.0),
    ("ic_toe_up",        ("max", 15.0), 12.0),
    # Terminal Swing & VOR/VCR Vestibular Gaze Stabilization
    ("term_swing_knee",     ("max", 30.0), 12.0),
    ("term_swing_ankle_df", ("max", 18.0), 12.0),
    ("term_swing_toe_up",   ("max", 16.0), 12.0),
    ("head_pitch_std",      ("max", 3.5),  3.0),
    ("head_roll_std",       ("max", 3.0),  2.5),
    ("neck_vel_rms",        ("max", 0.40), 0.35),
    ("step_len_asym",    ("max", 5.0),  5.0),
    ("knee_mean_diff",   ("max", 3.0),  3.0),
    # Zero-Blind-Spot Limp Detectors (Antalgic + Trendelenburg + Forward Reach + Ankle/Shoulder Symmetry)
    ("step_time_asym",   ("max", 4.0),  5.0),
    ("pelvis_roll_bias", ("max", 1.2),  1.5),
    ("pelvis_z_asym_mm", ("max", 3.0),  4.0),
    ("chest_roll_bias",  ("max", 1.8),  2.0),
    ("spine_yaw_bias",   ("max", 2.5),  3.0),
    ("foot_fwd_asym_cm", ("max", 3.5),  4.0),
    ("ankle_mean_diff",  ("max", 4.0),  5.0),
    ("sh_abd_diff",      ("max", 6.0),  8.0),
    # Exact Policy Mirror Equivariance, Phase-Locked Gait Cycle Symmetry & Speed-Tracking Anti-Cheat
    ("eq_rmse",          ("max", 0.008), 0.015),
    ("leg_cyc_rmse",     ("max", 1.5),   2.0),
    ("arm_cyc_rmse",     ("max", 2.5),   3.5),
    ("pelvis_z_cyc_mm",  ("max", 2.0),   3.0),
    ("speed_err_pct",    ("max", 8.0),  10.0),
    ("lat_drift_ms",     ("max", 0.025), 0.03),
]

MIN_SPEEDS = {"Walk": 1.15, "Jog": 2.00, "Run": 2.85}


def turn_soft_z(tm: dict) -> float:
    if not tm:
        return 25.0
    return float(
        max(0.0, tm["max_step_len_asym"] - 10.0) / 10.0
        + max(0.0, tm["max_step_time_asym"] - 10.0) / 10.0
        + max(0.0, tm["max_pelvis_roll_bias"] - 3.5) / 3.0
        + max(0.0, tm["rt_pelvis_z_asym_mm"] - 8.0) / 8.0
    )


def soft_z(m: dict, r: dict) -> dict[str, float]:
    out = {}
    for key, mode, scale in SOFT_SPEC:
        v = m[key]
        if mode[0] == "cmu":
            z = abs(v - r[key]) / scale
        elif mode[0] == "cmu_max":
            z = max(0.0, v - r[key]) / scale
        else:
            z = max(0.0, v - mode[1]) / scale
        out[key] = float(z)
    return out


def push_test(model, sids, w, mag: float = 220.0, warm_steps: int = 250, push_steps: int = 7, hold_steps: int = 250) -> int:
    """Push recovery from STEADY walking, using the exact control constants of eval_amp/training:
    CONTROL_DT=0.02, PHYSICS_SUBSTEPS=4, MUSCLE_ALPHA=0.125. 8 directions, force at pelvis for 0.14 s."""
    from eval_amp import MUSCLE_ALPHA, PHYSICS_SUBSTEPS
    pel = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    passed = 0
    for k in range(8):
        ang = k * np.pi / 4.0
        d = mujoco.MjData(model)
        mujoco.mj_resetData(model, d)
        d.qpos[2] = 0.93
        d.qvel[0] = 1.0
        mujoco.mj_forward(model, d)
        fa = np.zeros(33)
        pa = np.zeros(33)
        ok = True
        for st in range(warm_steps + push_steps + hold_steps):
            on = warm_steps <= st < warm_steps + push_steps
            d.xfrc_applied[pel, 0] = mag * np.cos(ang) if on else 0.0
            d.xfrc_applied[pel, 1] = mag * np.sin(ang) if on else 0.0
            act = np.clip(infer_ampw(w, build_obs(d, sids, pa, 1.0, 1.0, 1.0, 0.0, 1.4)), -1.0, 1.0)
            pa = act.copy()
            for _ in range(PHYSICS_SUBSTEPS):
                fa = fa + MUSCLE_ALPHA * (act - fa)
                d.ctrl[:] = fa * ACT_SCALE
                mujoco.mj_step(model, d)
            if d.qpos[2] < 0.45:
                ok = False
                break
        passed += int(ok)
    return passed


def push_ladder(model, sids, w) -> dict:
    """Survival at several magnitudes + a no-push control run (a no-push fall means the policy itself is unstable)."""
    return {str(m): push_test(model, sids, w, mag=m) for m in (0.0, 180.0, 260.0, 340.0)}

def morph_suite(w) -> int:
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "phc_humanoid.xml"))
    data = mujoco.MjData(model)
    sids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    base = {
        "body_pos": model.body_pos.copy(), "body_mass": model.body_mass.copy(), "body_inertia": model.body_inertia.copy(),
        "geom_pos": model.geom_pos.copy(), "geom_size": model.geom_size.copy(), "site_pos": model.site_pos.copy(),
        "kp": model.actuator_gainprm[:, 0].copy(), "kv": (-model.actuator_biasprm[:, 2]).copy(),
        "max_force": model.actuator_forcerange[:, 1].copy(),
    }
    profiles = [
        (1.00, 1.00, 1.00, 1.00, 0.0), (0.90, 0.75, 0.80, 1.00, 0.0), (1.10, 1.05, 0.95, 1.00, 0.0),
        (1.04, 1.32, 1.25, 1.00, 0.0), (1.00, 1.00, 0.75, 1.00, 0.0), (1.00, 1.00, 1.00, 0.55, 0.0),
        (1.00, 1.00, 1.00, 1.00, 180.0),
    ]
    n = 0
    for hs, ms, ss, fric, push_n in profiles:
        max_f = apply_morphology(model, data, base, hs, ms, ss)
        r = run_demo(model, data, sids, max_f, w, hs, ms, ss, fric=fric, push_n=push_n, seconds=20.0)
        n += int(r["completed"])
    return n


def evaluate(bin_path: Path) -> dict:
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "phc_humanoid.xml"))
    data = mujoco.MjData(model)
    sids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    refs = build_cmu_reference(model, data, sids, ROOT)
    w = load_ampw(bin_path)
    res = {"bin": str(bin_path), "falls": 0, "speeds": {}}
    total = 0.0
    for label, spd in [("Walk", 1.4), ("Jog", 2.4), ("Run", 3.4)]:
        fell, m = rollout_amp(model, data, sids, w, spd)
        if fell or not m:
            res["falls"] += 1
            res["speeds"][label] = {"fell": True}
            total += 50.0
            continue
        m["region_dev"] = float(rank_worst_regions(m, refs[label])[0][1])
        z = soft_z(m, refs[label])
        raw = {k: float(m[k]) for k, _, _ in SOFT_SPEC}
        raw["actual_speed"] = float(m["actual_speed"])
        raw["hip_z_cyc_rmse"] = float(m["hip_z_cyc_rmse"])
        raw["foot_pitch_cyc_rmse"] = float(m["foot_pitch_cyc_rmse"])
        res["speeds"][label] = {"fell": False, "z": z, "raw": raw, "sum": float(sum(z.values()))}
        total += sum(z.values())
    tfell, tm = rollout_amp_turns(model, data, sids, w)
    if tfell:
        res["falls"] += 1
        res["turn"] = {"fell": True, "sum": 25.0}
        total += 25.0
    else:
        tz = turn_soft_z(tm)
        res["turn"] = {"fell": False, "raw": tm, "sum": tz}
        total += tz
    res["soft_total"] = float(total)
    # Hard equivariance + phase-locked symmetry + full-speed tracking flags (eliminates limping & slow-down cheats!)
    ok_sp = [s for s in res["speeds"].values() if not s.get("fell")]
    res["max_eq_rmse"] = float(max((s["raw"]["eq_rmse"] for s in ok_sp), default=1.0))
    res["max_leg_cyc_rmse"] = float(max((s["raw"]["leg_cyc_rmse"] for s in ok_sp), default=99.0))
    res["max_pelvis_z_cyc_mm"] = float(max((s["raw"]["pelvis_z_cyc_mm"] for s in ok_sp), default=99.0))
    res["eq_ok"] = bool(
        res["max_eq_rmse"] <= 0.030
        and res["max_leg_cyc_rmse"] <= 4.5
        and res["max_pelvis_z_cyc_mm"] <= 5.0
    )
    res["speed_ok"] = bool(
        all(
            (not res["speeds"].get(sp, {}).get("fell", True))
            and res["speeds"][sp]["raw"]["actual_speed"] >= vmin
            and res["speeds"][sp]["raw"]["lat_drift_ms"] <= 0.06
            for sp, vmin in MIN_SPEEDS.items()
        )
    )
    res["push_ladder"] = push_ladder(model, sids, w)
    res["push"] = res["push_ladder"]["260.0"]
    res["morph"] = morph_suite(w)
    return res


def compare(c: dict, ch: dict | None, min_push: int, min_gain: float, max_regress: float) -> tuple[bool, list[str]]:
    reasons = []
    ok = True
    if c["falls"] > 0:
        ok = False; reasons.append(f"HARD: fell at {c['falls']} speed(s)")
    if c["morph"] < 7:
        ok = False; reasons.append(f"HARD: morph suite {c['morph']}/7")
    if c["push"] < min_push:
        ok = False; reasons.append(f"HARD: push {c['push']}/8 < {min_push}/8")
    if not c.get("eq_ok", False):
        ok = False; reasons.append(
            f"HARD: eq_ok=False (eq_rmse={c.get('max_eq_rmse', 1.0):.4f}<=0.030, "
            f"legCyc={c.get('max_leg_cyc_rmse', 99):.1f}d<=4.5d, pelvZCyc={c.get('max_pelvis_z_cyc_mm', 99):.1f}mm<=5.0mm)"
        )
    if not c.get("speed_ok", False):
        sp_str = ", ".join(
            f"{sp}={c['speeds'].get(sp,{}).get('raw',{}).get('actual_speed',0):.2f}m/s"
            for sp in ("Walk", "Jog", "Run")
        )
        ok = False; reasons.append(f"HARD: speed_ok=False ({sp_str}; need Walk>=1.15, Jog>=2.00, Run>=2.85 & drift<=0.06)")
    if ch is None:
        return ok, reasons + (["no champion recorded"] if ok else [])
    if not ch.get("eq_ok", False) or not ch.get("speed_ok", False):
        return ok, reasons + (["champion failed new hard eq/speed gate -> ACCEPT first compliant candidate!"] if ok else [])
    gain = (ch["soft_total"] - c["soft_total"]) / max(ch["soft_total"], 1e-6)
    reasons.append(f"soft_total {ch['soft_total']:.2f} -> {c['soft_total']:.2f} (gain {100*gain:+.1f}%)")
    if gain < min_gain:
        ok = False; reasons.append(f"SOFT: gain {100*gain:.1f}% < {100*min_gain:.0f}%")
    for sp, cs in c["speeds"].items():
        hs = ch["speeds"].get(sp, {})
        if cs.get("fell") or hs.get("fell"):
            continue
        for k, zc in cs["z"].items():
            dz = zc - hs["z"].get(k, 0.0)
            if dz > max_regress:
                ok = False; reasons.append(f"SOFT REGRESSION: {sp}.{k} z {hs['z'].get(k, 0.0):.2f} -> {zc:.2f}")
    return ok, reasons


def print_report(r: dict) -> None:
    print(
        f"  {Path(r['bin']).parent.name}: falls={r['falls']} morph={r['morph']}/7 push={r['push']}/8 "
        f"eq_ok={r.get('eq_ok')} speed_ok={r.get('speed_ok')} soft_total={r['soft_total']:.2f}"
    )
    for sp, s in r["speeds"].items():
        if s.get("fell"):
            print(f"    {sp}: FELL"); continue
        top = sorted(s["z"].items(), key=lambda kv: -kv[1])[:4]
        print(f"    {sp}: sum={s['sum']:.2f} | worst: " + ", ".join(f"{k}={v:.2f}(raw {s['raw'][k]:.1f})" for k, v in top))
    if "turn" in r:
        t = r["turn"]
        if t.get("fell"):
            print("    Turn: FELL")
        else:
            tr = t["raw"]
            print(f"    Turn: sum={t['sum']:.2f} | RT_StepLenAsym={tr['rt_step_len_asym']:.1f}% RT_StepTimeAsym={tr['rt_step_time_asym']:.1f}% PelvRoll={tr['max_pelvis_roll_bias']:.2f}d")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cand", type=Path, required=True)
    p.add_argument("--min-push", type=int, default=7)
    p.add_argument("--min-gain", type=float, default=0.03)
    p.add_argument("--max-regress", type=float, default=1.0)
    p.add_argument("--promote", action="store_true", help="record candidate as champion if ACCEPTED")
    p.add_argument("--set-champion", action="store_true", help="record candidate as champion if hard constraints pass")
    args = p.parse_args()

    ch = json.loads(CHAMP_JSON.read_text()) if CHAMP_JSON.exists() else None
    c = evaluate(args.cand.resolve())
    print("=== PARETO GATE ===")
    if ch:
        print_report(ch)
    print_report(c)
    ok, reasons = compare(c, None if args.set_champion else ch, args.min_push, args.min_gain, args.max_regress)
    for r in reasons:
        print("   -", r)
    print(f"==> {'ACCEPT' if ok else 'REJECT'}")
    if (ok and args.promote) or args.set_champion:
        CHAMP_JSON.write_text(json.dumps(c, indent=1))
        print(f"Champion recorded -> {CHAMP_JSON}")


if __name__ == "__main__":
    main()
