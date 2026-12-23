"""Phase 2 Evaluator & 3D Viewer for Autonomous Style-Driven AMP Locomotion.

Zero mocap playback, zero frame-locked reference tracing!
The humanoid autonomously walks, turns 90/180 deg, accelerates to an athletic run, and cruises freely
across diverse body heights, masses, and muscle strengths.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import time

import mujoco
import mujoco.viewer
import numpy as np


OBS_DIM = 149
ACT_DIM = 33
CONTROL_DT = 0.02
PHYSICS_SUBSTEPS = 4
MUSCLE_ALPHA = 0.125

KEYPOINT_SITES = [
    "head_site", "chest_site",
    "r_elbow_site", "r_hand_site",
    "l_elbow_site", "l_hand_site",
    "r_knee_site", "r_foot_site",
    "l_knee_site", "l_foot_site",
]

ACT_SCALE = np.array([
    1.0, 1.1, 0.75, 1.0, 0.95, 0.70, 1.3, 0.9, 0.75,
    2.8, 2.5, 2.0, 2.6, 1.3, 2.8, 2.5, 2.0, 2.6, 1.3,
    2.2, 1.1, 1.0, 2.6, 1.1, 0.65, 1.0,
    2.2, 1.1, 1.0, 2.6, 1.1, 0.65, 1.0,
], dtype=np.float64)


def load_ampw(path: Path) -> dict[str, np.ndarray]:
    buf = path.read_bytes()
    assert buf[:4] == b"AMPW", f"Invalid AMPW magic in {path}"
    obs_d, h1, h2, act_d = struct.unpack_from("<IIII", buf, 4)
    assert obs_d == OBS_DIM and act_d == ACT_DIM
    arr = np.frombuffer(buf, dtype="<f4", offset=20)
    idx = 0
    def take(n: int) -> np.ndarray:
        nonlocal idx
        out = arr[idx : idx + n].copy(); idx += n
        return out
    return dict(
        obs_mean=take(obs_d), obs_inv_std=take(obs_d),
        w0=take(h1 * obs_d).reshape(h1, obs_d), b0=take(h1),
        w1=take(h2 * h1).reshape(h2, h1), b1=take(h2),
        w2=take(act_d * h2).reshape(act_d, h2), b2=take(act_d),
    )


def infer_ampw(pol: dict[str, np.ndarray], obs: np.ndarray) -> np.ndarray:
    def _fwd(o: np.ndarray) -> np.ndarray:
        x = np.clip((o - pol["obs_mean"]) * pol["obs_inv_std"], -10.0, 10.0)
        z1 = x @ pol["w0"].T + pol["b0"]
        h1 = z1 / (1.0 + np.exp(-np.clip(z1, -30.0, 30.0)))
        z2 = h1 @ pol["w1"].T + pol["b1"]
        h2 = z2 / (1.0 + np.exp(-np.clip(z2, -30.0, 30.0)))
        return (h2 @ pol["w2"].T + pol["b2"]).astype(np.float64)

    a1 = _fwd(obs)
    mq = pol.get("mirror_eq")
    if mq is None:
        return a1
    obs_p, obs_s, act_p, act_s = mq
    a2 = _fwd(obs[obs_p] * obs_s)[act_p] * act_s
    return 0.5 * (a1 + a2)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def _heading(q: np.ndarray) -> tuple[float, float]:
    w, x, y, z = q
    fx = 1.0 - 2.0 * (y*y + z*z); fy = 2.0 * (x*y + w*z)
    n = float(np.hypot(fx, fy))
    return (fx / n, fy / n) if n > 1e-6 else (1.0, 0.0)


def _w2h(ch: float, sh: float, v: np.ndarray) -> np.ndarray:
    return np.array([ch * v[0] + sh * v[1], -sh * v[0] + ch * v[1], v[2]], dtype=np.float64)


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    qv = np.array([x, y, z], dtype=np.float64)
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def apply_morphology(model, data, base, hs=1.0, ms=1.0, ss=1.0) -> np.ndarray:
    model.body_pos[2:] = base["body_pos"][2:] * hs
    model.body_mass[1:] = base["body_mass"][1:] * ms
    model.body_inertia[1:] = base["body_inertia"][1:] * (ms * hs * hs)
    model.geom_pos[1:] = base["geom_pos"][1:] * hs
    model.geom_size[1:] = base["geom_size"][1:] * hs
    model.site_pos[:] = base["site_pos"] * hs
    pds = float(np.sqrt(ss))
    model.actuator_gainprm[:, 0] = base["kp"] * pds
    model.actuator_biasprm[:, 1] = -base["kp"] * pds
    model.actuator_biasprm[:, 2] = -base["kv"] * pds
    model.actuator_forcerange[:, 0] = -base["max_force"] * ss
    model.actuator_forcerange[:, 1] = base["max_force"] * ss
    mujoco.mj_setConst(model, data)
    return (base["max_force"] * ss).astype(np.float64).copy()


def build_obs(data, site_ids, prev_act, hs, ms, ss, tgt_yaw, tgt_spd) -> np.ndarray:
    ppos = data.qpos[0:3]; pquat = data.qpos[3:7]
    inv_h = 1.0 / hs
    min_fz = min(float(data.site_xpos[site_ids[7]][2]), float(data.site_xpos[site_ids[9]][2]))
    pz_n = float(np.clip((ppos[2] - min_fz) * inv_h, 0.0, 1.8))
    ch, sh = _heading(pquat)
    m = _quat_to_mat(pquat)
    r6 = np.concatenate([_w2h(ch, sh, m[:, 0]), _w2h(ch, sh, m[:, 2])])
    lv = _w2h(ch, sh, data.qvel[0:3] * inv_h)
    av = _w2h(ch, sh, _quat_rotate(pquat, data.qvel[3:6]))
    kpts = np.concatenate([_w2h(ch, sh, (data.site_xpos[sid] - ppos) * inv_h) for sid in site_ids])
    dyaw = tgt_yaw - float(np.arctan2(sh, ch))
    spd_n = tgt_spd * inv_h
    goal = np.array([np.cos(dyaw), np.sin(dyaw), spd_n, 1.0 if spd_n > 2.2 else 0.0], dtype=np.float64)
    return np.concatenate([
        np.array([pz_n]), r6, lv, av, data.qpos[7:40], data.qvel[6:39] * 0.1,
        kpts, prev_act, np.array([hs - 1.0, ms - 1.0, ss - 1.0]), goal,
    ]).astype(np.float32)


def run_demo(model, data, site_ids, max_f, pol, hs=1.0, ms=1.0, ss=1.0, fric=1.0, push_n=0.0, seconds=20.0, viewer=None) -> dict:
    # Autonomous 20s athletic choreography: Walk -> Turn Left 90deg -> Accelerate to 3.4m/s Run -> Turn Right 120deg -> Brake to Walk/Stop
    schedule = [
        (0.0,  0.0,  1.4),
        (4.0,  1.4,  1.6),
        (8.0,  1.4,  3.4),
        (12.5, -0.7, 3.0),
        (16.0, -0.7, 1.3),
        (18.0, -0.7, 0.0),
    ]
    model.geom_friction[0] = 1.0 * fric
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 0.93 * hs
    data.qvel[0] = 1.0 * hs
    if pol.get("mirror_eq") is not None:
        # Tiny gait-initiation stride offset so exact mirror-equivariant policies step cleanly instead of symmetric hopping
        data.qpos[7 + 19] = -0.08
        data.qpos[7 + 26] = +0.08
        data.qpos[7 + 22] = +0.10
    mujoco.mj_forward(model, data)
    prev_act = np.zeros(ACT_DIM, dtype=np.float64)
    filt_act = np.zeros(ACT_DIM, dtype=np.float64)
    prev_rf = data.site_xpos[site_ids[7]].copy()
    prev_lf = data.site_xpos[site_ids[9]].copy()

    n_steps = int(seconds / CONTROL_DT)
    v_errs, y_errs, qaccs, sats, slips = [], [], [], [], []
    fell = False
    for st in range(n_steps):
        t_sim = st * CONTROL_DT
        t_yaw, t_spd = 0.0, 1.4
        for ts, ty, tsp in schedule:
            if t_sim >= ts:
                t_yaw, t_spd = ty, tsp * hs

        # Optional physical lateral shove test at t=6.0s and t=14.0s (0.14s duration)
        if push_n > 0.0 and ((300 <= st < 307) or (700 <= st < 707)):
            ang = 1.57 if st < 500 else -1.57
            data.xfrc_applied[1, 0] = push_n * ms * np.cos(ang)
            data.xfrc_applied[1, 1] = push_n * ms * np.sin(ang)
        else:
            data.xfrc_applied[1, 0] = 0.0
            data.xfrc_applied[1, 1] = 0.0

        t0 = time.perf_counter()
        obs = build_obs(data, site_ids, prev_act, hs, ms, ss, t_yaw, t_spd)
        act = np.clip(infer_ampw(pol, obs), -1.0, 1.0)
        prev_act = act
        for _ in range(PHYSICS_SUBSTEPS):
            filt_act += MUSCLE_ALPHA * (act - filt_act)
            data.ctrl[:] = filt_act * ACT_SCALE
            mujoco.mj_step(model, data)
            qaccs.append(float(np.mean(data.qacc[6:39] ** 2)))
            sats.append(float(np.mean(np.abs(data.actuator_force / np.maximum(max_f, 1.0)) > 0.95)))

        rf = data.site_xpos[site_ids[7]].copy()
        lf = data.site_xpos[site_ids[9]].copy()
        min_fz_step = min(float(rf[2]), float(lf[2]))
        if rf[2] < min_fz_step + 0.025 * hs:
            slips.append(float(np.hypot(rf[0] - prev_rf[0], rf[1] - prev_rf[1]) / CONTROL_DT))
        if lf[2] < min_fz_step + 0.025 * hs:
            slips.append(float(np.hypot(lf[0] - prev_lf[0], lf[1] - prev_lf[1]) / CONTROL_DT))
        prev_rf, prev_lf = rf, lf

        tv = np.array([t_spd * np.cos(t_yaw), t_spd * np.sin(t_yaw)])
        v_errs.append(float(np.linalg.norm(data.qvel[0:2] - tv)))
        ch, sh = _heading(data.qpos[3:7])
        y_errs.append(float(np.degrees(np.arccos(np.clip(ch * np.cos(t_yaw) + sh * np.sin(t_yaw), -1.0, 1.0)))))

        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.cam.lookat[:] = [float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2])]
            viewer.sync()
            wait = CONTROL_DT - (time.perf_counter() - t0)
            if wait > 0:
                time.sleep(wait)

        m = _quat_to_mat(data.qpos[3:7])
        if (data.qpos[2] - min_fz_step) < 0.45 * hs or m[2, 2] < 0.45:
            fell = True
            if viewer is None:
                break

    return dict(
        completed=not fell,
        seconds=len(v_errs) * CONTROL_DT,
        v_err=float(np.mean(v_errs)) if v_errs else 9.9,
        yaw_deg=float(np.mean(y_errs)) if y_errs else 180.0,
        qacc_rms=float(np.sqrt(np.mean(qaccs))) if qaccs else 999.0,
        sat_pct=float(100.0 * np.mean(sats)) if sats else 100.0,
        slip_ms=float(np.mean(slips)) if slips else 0.0,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate or view Phase 2 Autonomous AMP Locomotion")
    p.add_argument("--bin", type=Path, default=None)
    p.add_argument("--height-scale", type=float, default=1.0)
    p.add_argument("--mass-scale", type=float, default=1.0)
    p.add_argument("--strength-scale", type=float, default=1.0)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--loop", action="store_true")
    p.add_argument("--morph-suite", action="store_true")
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    pol_path = args.bin or (root / "train" / "checkpoints" / "amp_muscle_es_v3" / "amp_policy.bin")
    pol = load_ampw(pol_path)
    model = mujoco.MjModel.from_xml_path(str(root / "models" / "phc_humanoid.xml"))
    data = mujoco.MjData(model)
    site_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    base = {
        "body_pos": model.body_pos.copy(), "body_mass": model.body_mass.copy(), "body_inertia": model.body_inertia.copy(),
        "geom_pos": model.geom_pos.copy(), "geom_size": model.geom_size.copy(), "site_pos": model.site_pos.copy(),
        "kp": model.actuator_gainprm[:, 0].copy(), "kv": (-model.actuator_biasprm[:, 2]).copy(),
        "max_force": model.actuator_forcerange[:, 1].copy(),
    }

    if args.viewer:
        max_f = apply_morphology(model, data, base, args.height_scale, args.mass_scale, args.strength_scale)
        with mujoco.viewer.launch_passive(model, data) as v:
            v.cam.azimuth = 135.0; v.cam.elevation = -16.0; v.cam.distance = 3.8
            while v.is_running():
                r = run_demo(model, data, site_ids, max_f, pol, args.height_scale, args.mass_scale, args.strength_scale, fric=1.0, push_n=0.0, seconds=args.seconds, viewer=v)
                print(f"Autonomous 20s Free-Roam -> PASS={r['completed']} ({r['seconds']:.1f}s) | v_err={r['v_err']:.2f}m/s | yaw={r['yaw_deg']:.1f}deg | qacc={r['qacc_rms']:.1f} | sat={r['sat_pct']:.1f}%")
                if not args.loop:
                    break
        return

    profiles = [
        ("Standard   (1.78m, 74kg, 1.00x)", 1.00, 1.00, 1.00, 1.00, 0.0),
        ("Petite     (1.60m, 55kg, 0.80x)", 0.90, 0.75, 0.80, 1.00, 0.0),
        ("TallLean   (1.96m, 78kg, 0.95x)", 1.10, 1.05, 0.95, 1.00, 0.0),
        ("HeavyPow   (1.85m, 98kg, 1.25x)", 1.04, 1.32, 1.25, 1.00, 0.0),
        ("LowStr     (1.78m, 74kg, 0.75x)", 1.00, 1.00, 0.75, 1.00, 0.0),
        ("Slippery   (fric=0.55 turf/wet)", 1.00, 1.00, 1.00, 0.55, 0.0),
        ("Push180N   (2x lateral shoves!)", 1.00, 1.00, 1.00, 1.00, 180.0),
    ] if args.morph_suite else [("Custom", args.height_scale, args.mass_scale, args.strength_scale, 1.0, 0.0)]

    print(f"=== Phase 2 Autonomous AMP Biomechanical Audit ({pol_path.parent.name}, ZERO Mocap Tracing) ===")
    for label, hs, ms, ss, fric, push_n in profiles:
        max_f = apply_morphology(model, data, base, hs, ms, ss)
        r = run_demo(model, data, site_ids, max_f, pol, hs, ms, ss, fric=fric, push_n=push_n, seconds=args.seconds)
        flag = "PASS" if r["completed"] else "FALL"
        print(
            f"  {label:<32s} | {flag} ({r['seconds']:4.1f}/{args.seconds:.0f}s) | "
            f"v_err={r['v_err']:.2f}m/s | yaw={r['yaw_deg']:4.1f}deg | slip={r['slip_ms']:.2f}m/s | qacc={r['qacc_rms']:5.1f} | sat={r['sat_pct']:4.1f}%"
        )


if __name__ == "__main__":
    main()
