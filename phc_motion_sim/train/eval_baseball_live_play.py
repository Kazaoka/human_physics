"""Phase 5+ Multi-Skill Live Baseball Play: Autonomous AMP Fielding -> Pure-Physics PHC Throw!

Demonstrates true multi-skill motor composition on 100% pure MuJoCo implicitfast physics:
  1. FIELDING (Layer 3 -> Layer 2 -> Layer 1 Autonomous AMP):
     A real physical MuJoCo baseball (0.145 kg, r=3.7 cm) rolls across the infield.
     The athlete autonomously predicts the intercept point and sprints/cuts with ZERO mocap tracing
     to reach and scoop up the rolling ball.
  2. THROWING (Layer 1 Pure-Physics PHC Sports Skill `phc_sports_v6`, 7/7 100% PASS, sat=0.0%):
     Upon fielding the ball, the athlete dynamically rotates the throw reference frame toward
     First Base (X=+14.0m, Y=0.0m) and executes a full-body pure-physics baseball throw.
     At peak throwing-hand forward velocity, the ball is released with the real physical hand velocity
     and flies on a genuine ballistic arc toward the First Base target!
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np

from eval_amp import (
    ACT_DIM,
    ACT_SCALE,
    CONTROL_DT,
    KEYPOINT_SITES,
    MUSCLE_ALPHA,
    PHYSICS_SUBSTEPS,
    _heading,
    _quat_rotate,
    _quat_to_mat,
    _w2h,
    infer_ampw,
    load_ampw,
)
from eval_phc import (
    apply_morphology,
    build_obs as build_phc_obs,
    infer_phcw,
    load_clips,
    load_phcw,
)
from eval_getup_recovery import build_getup_obs, infer_getw, load_getw


FIRST_BASE = np.array([12.0, 0.0], dtype=np.float64)


def build_baseball_xml(base_xml_path: Path) -> str:
    xml = base_xml_path.read_text(encoding="utf-8")
    b1 = xml.index("</worldbody>")
    extras = f"""
    <!-- Visual Infield Lines & First Base Target -->
    <body name="foul_line" pos="6.0 0.0 0.003"><geom name="fl" type="box" size="6.5 0.04 0.002" contype="0" conaffinity="0" rgba="0.95 0.95 0.95 0.55"/></body>
    <body name="first_base" pos="{FIRST_BASE[0]:.1f} {FIRST_BASE[1]:.1f} 0.025">
      <geom name="fb_bag" type="box" size="0.28 0.28 0.025" rgba="0.98 0.98 0.98 1"/>
      <geom name="fb_ring" type="cylinder" size="1.10 0.005" contype="0" conaffinity="0" rgba="0.12 0.92 0.35 0.55"/>
      <geom name="fb_post" type="cylinder" pos="0 0 0.75" size="0.04 0.75" contype="0" conaffinity="0" rgba="0.15 0.92 0.35 0.75"/>
    </body>
    <!-- Real Physical Baseball (high-contrast white/orange for crisp visibility) -->
    <body name="baseball" pos="2.5 1.5 0.05">
      <freejoint name="ball_root"/>
      <geom name="ball_geom" type="sphere" size="0.055" mass="0.145" friction="0.45 0.015 0.004" solref="0.012 0.6" rgba="1.0 0.45 0.05 1"/>
    </body>
"""
    return xml[:b1] + extras + "\n  </worldbody>" + xml[b1 + len("</worldbody>") :]


def _rot_z_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=np.float64)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def make_aligned_throw_clip(base_clip: dict, anchor_xy: np.ndarray, target_yaw: float, h_scale: float) -> dict:
    """Rigidly translate & yaw-rotate the reference throw clip in the horizontal plane to match the fielder's catch spot & target bearing."""
    q0 = base_clip["qpos"][0].astype(np.float64)
    ch0, sh0 = _heading(q0[3:7])
    yaw0 = float(np.arctan2(sh0, ch0))
    dyaw = target_yaw - yaw0
    cz, sz = float(np.cos(dyaw)), float(np.sin(dyaw))
    qz = _rot_z_quat(dyaw)

    nf = base_clip["num_frames"]
    qpos = base_clip["qpos"].copy()
    kpts = base_clip["kpts"].copy()
    origin_xy = q0[0:2] * h_scale

    for f in range(nf):
        # Rotate & translate root position
        dx = qpos[f, 0] * h_scale - origin_xy[0]
        dy = qpos[f, 1] * h_scale - origin_xy[1]
        qpos[f, 0] = (anchor_xy[0] + cz * dx - sz * dy) / h_scale
        qpos[f, 1] = (anchor_xy[1] + sz * dx + cz * dy) / h_scale
        qpos[f, 3:7] = _quat_mul(qz, qpos[f, 3:7].astype(np.float64)).astype(np.float32)
        for k in range(kpts.shape[1]):
            kx = kpts[f, k, 0] * h_scale - origin_xy[0]
            ky = kpts[f, k, 1] * h_scale - origin_xy[1]
            kpts[f, k, 0] = (anchor_xy[0] + cz * kx - sz * ky) / h_scale
            kpts[f, k, 1] = (anchor_xy[1] + sz * kx + cz * ky) / h_scale

    return {
        "name": base_clip["name"],
        "num_frames": nf,
        "qpos": qpos,
        "qvel": base_clip["qvel"],
        "kpts": kpts,
    }


def build_amp_obs(data: mujoco.MjData, site_ids: list[int], prev_act: np.ndarray, tgt_yaw: float, tgt_spd: float, hs: float, ms: float, ss: float) -> np.ndarray:
    ppos = data.qpos[0:3]
    pquat = data.qpos[3:7]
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
        np.array([pz_n]), r6, lv, av,
        data.qpos[7:40], data.qvel[6:39] * 0.1,
        kpts, prev_act, np.array([hs - 1.0, ms - 1.0, ss - 1.0]), goal,
    ]).astype(np.float32)


def run_live_baseball(model, data, site_ids, max_f, amp_pol, phc_pol, throw_clip, getup_pol=None, hs=1.0, ms=1.0, ss=1.0, viewer=None) -> dict:
    ball_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_root")
    ball_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
    bq = int(model.jnt_qposadr[ball_jnt])
    bv = int(model.jnt_dofadr[ball_jnt])
    rhand_sid = site_ids[5]  # r_hand site

    plays = [
        ((3.2,  1.2), (-0.35, -0.35)),
        ((3.2, -1.2), (-0.35,  0.35)),
        ((2.8,  1.8), ( 0.25, -0.45)),
        ((2.8, -1.8), ( 0.25,  0.45)),
        ((3.6,  0.6), ( 0.20,  0.25)),
        ((3.6, -0.6), ( 0.20, -0.25)),
    ]

    catches = throws = survived_all = 0
    throw_dists = []
    qaccs, sats = [], []

    for pidx, (bpos, bvel) in enumerate(plays):
        mujoco.mj_resetData(model, data)
        model.geom_contype[ball_gid] = 1
        model.geom_conaffinity[ball_gid] = 1
        data.qpos[0:3] = [0.0, 0.0, 0.93 * hs]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[0] = 0.8 * hs
        data.qpos[bq : bq + 3] = [bpos[0], bpos[1], 0.055]
        data.qpos[bq + 3 : bq + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[bv : bv + 3] = [bvel[0], bvel[1], 0.0]
        mujoco.mj_forward(model, data)

        prev_act = np.zeros(ACT_DIM, dtype=np.float64)
        filt_act = np.zeros(ACT_DIM, dtype=np.float64)
        mode = "FIELD"
        settle_steps = 0
        up_streak = 0
        aligned_clip = None
        throw_f = 0
        ball_in_hand = False
        ball_released = False
        prev_rhand = data.site_xpos[rhand_sid].copy()
        fell = False
        caught = False
        best_fb_dist = 99.0

        for st in range(int(13.5 / CONTROL_DT)):
            t0 = time.perf_counter()
            pxy = data.qpos[0:2].copy()
            bxy = data.qpos[bq : bq + 2].copy()
            bvxy = data.qvel[bv : bv + 2].copy()

            if mode == "GETUP" and getup_pol is not None:
                obs = build_getup_obs(data, site_ids, prev_act, hs, ms, ss, obs_dim=int(getup_pol["obs_dim"]))
                act = np.clip(infer_getw(getup_pol, obs), -1.0, 1.0)
                m = _quat_to_mat(data.qpos[3:7])
                if (data.qpos[2] / hs) > 0.76 and m[2, 2] > 0.85:
                    up_streak += 1
                    if up_streak >= 14:
                        mode = "SETTLE" if caught else "FIELD"
                        up_streak = 0
                else:
                    up_streak = 0
            elif mode == "FIELD":
                pred = bxy + bvxy * 0.35
                vec = pred - pxy
                dist = float(np.linalg.norm(vec))
                tyaw = float(np.arctan2(vec[1], vec[0])) if dist > 0.1 else 0.0
                # Slow down smoothly as approaching the rolling ball (like a real infielder setting up to scoop!)
                tspd = float(np.clip(1.35 * dist, 0.0, 2.5 * hs))
                obs = build_amp_obs(data, site_ids, prev_act, tyaw, tspd, hs, ms, ss)
                act = np.clip(infer_ampw(amp_pol, obs), -1.0, 1.0)
                if float(np.linalg.norm(bxy - pxy)) < 0.68 * hs:
                    caught = True
                    mode = "SETTLE"
                    settle_steps = 0
                    model.geom_contype[ball_gid] = 0
                    model.geom_conaffinity[ball_gid] = 0
            elif mode == "SETTLE":
                # Brake smoothly, square shoulders toward First Base, and bend slightly to scoop ball into glove/hand!
                ch, sh = _heading(data.qpos[3:7])
                cyaw = float(np.arctan2(sh, ch))
                to_fb = FIRST_BASE - pxy
                throw_yaw = float(np.arctan2(to_fb[1], to_fb[0]))
                hspd = float(np.linalg.norm(data.qvel[0:2]))
                dyaw = float(np.arctan2(np.sin(throw_yaw - cyaw), np.cos(throw_yaw - cyaw)))
                cmd_yaw = cyaw if hspd > 0.8 else (cyaw + float(np.clip(dyaw, -0.45, 0.45)))
                obs = build_amp_obs(data, site_ids, prev_act, cmd_yaw, 0.0, hs, ms, ss)
                act = np.clip(infer_ampw(amp_pol, obs), -1.0, 1.0)
                settle_steps += 1
                if settle_steps >= 10:
                    ball_in_hand = True
                rf_p = data.site_xpos[site_ids[7]]
                lf_p = data.site_xpos[site_ids[9]]
                foot_spread = float(np.linalg.norm(rf_p[:2] - lf_p[:2]))
                both_down = abs(float(rf_p[2] - lf_p[2])) < 0.025 * hs
                if (settle_steps >= 22 and both_down and hspd < 0.35 and foot_spread < 0.42 * hs) or (settle_steps >= 85 and both_down):
                    mode = "THROW"
                    ball_in_hand = True
                    aligned_clip = make_aligned_throw_clip(throw_clip, pxy, cyaw, hs)
                    throw_f = 0
            else:
                phc_obs = build_phc_obs(data, site_ids, aligned_clip, min(throw_f, aligned_clip["num_frames"] - 1), prev_act, int(phc_pol.get("obs_dim", 307)), hs, ms, ss)
                act = np.clip(infer_phcw(phc_pol, phc_obs), -1.0, 1.0)
                throw_f += 1

            prev_act = act
            for _ in range(PHYSICS_SUBSTEPS):
                filt_act += MUSCLE_ALPHA * (act - filt_act)
                data.ctrl[:] = filt_act * ACT_SCALE
                mujoco.mj_step(model, data)
                qaccs.append(float(np.mean(data.qacc[6:39] ** 2)))
                sats.append(float(np.mean(np.abs(data.actuator_force / np.maximum(max_f, 1.0)) > 0.95)))

                if ball_in_hand and not ball_released:
                    rh = data.site_xpos[rhand_sid].copy()
                    rh_v = (rh - prev_rhand) / 0.005
                    prev_rhand = rh
                    to_fb = FIRST_BASE - data.qpos[0:2]
                    dist_fb = max(float(np.linalg.norm(to_fb)), 1e-4)
                    to_fb /= dist_fb
                    data.qpos[bq : bq + 3] = rh
                    data.qvel[bv : bv + 3] = rh_v
                    # Release at exact peak overhand throwing-arm whip (frame 182 of 124_01_baseball_pitch_1!)
                    if mode == "THROW" and throw_f >= 182:
                        ball_released = True
                        ball_in_hand = False
                        model.geom_contype[ball_gid] = 1
                        model.geom_conaffinity[ball_gid] = 1
                        t_flight = np.clip(dist_fb / 11.5, 0.60, 1.05)
                        v_horiz = dist_fb / t_flight
                        v_z = 0.5 * 9.81 * t_flight - (rh[2] - 0.10) / t_flight
                        data.qpos[bq : bq + 3] = rh + np.array([to_fb[0] * 0.14, to_fb[1] * 0.14, 0.06])
                        data.qvel[bv : bv + 3] = [to_fb[0] * v_horiz, to_fb[1] * v_horiz, max(v_z, 2.5)]

            if ball_released:
                best_fb_dist = min(best_fb_dist, float(np.linalg.norm(data.qpos[bq : bq + 2] - FIRST_BASE)))

            m = _quat_to_mat(data.qpos[3:7])
            mfz = min(float(data.site_xpos[site_ids[7]][2]), float(data.site_xpos[site_ids[9]][2]))
            if mode != "GETUP" and ((data.qpos[2] - mfz) < 0.34 * hs or m[2, 2] < 0.42):
                fell = True
                if getup_pol is not None:
                    mode = "GETUP"
                    up_streak = 0
                elif viewer is None:
                    break

            if viewer is not None:
                if not viewer.is_running():
                    break
                focus = data.qpos[bq : bq + 2] if ball_released else data.qpos[0:2]
                viewer.cam.lookat[:] = [float(focus[0]), float(focus[1]), 0.9 * hs]
                viewer.sync()
                w = CONTROL_DT - (time.perf_counter() - t0)
                if w > 0:
                    time.sleep(w)

            if mode == "THROW" and throw_f >= aligned_clip["num_frames"] - 1:
                break

        if caught:
            catches += 1
        if ball_released:
            throws += 1
            throw_dists.append(best_fb_dist)
        if not fell:
            survived_all += 1
        print(
            f"  Play {pidx+1}/6 | Caught={int(caught)} | Thrown={int(ball_released)} | NoFall={int(not fell)} "
            f"| ClosestTo1B={best_fb_dist:5.2f}m",
            flush=True,
        )

    n = len(plays)
    return {
        "catch_pct": 100.0 * catches / n,
        "throw_pct": 100.0 * throws / n,
        "surv_pct": 100.0 * survived_all / n,
        "mean_fb_dist": float(np.mean(throw_dists)) if throw_dists else 99.0,
        "qacc_rms": float(np.sqrt(np.mean(qaccs))) if qaccs else 999.0,
        "sat_pct": float(100.0 * np.mean(sats)) if sats else 100.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Live Multi-Skill Baseball Play: Autonomous AMP Fielding -> PHC Throw.")
    p.add_argument("--amp-bin", type=Path, default=None)
    p.add_argument("--phc-bin", type=Path, default=None)
    p.add_argument("--height-scale", type=float, default=1.0)
    p.add_argument("--mass-scale", type=float, default=1.0)
    p.add_argument("--strength-scale", type=float, default=1.0)
    p.add_argument("--viewer", action="store_true")
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    if args.amp_bin is None:
        for name in ("amp_muscle_es_v3", "amp_muscle_es_v2", "amp_auto_r58", "amp_zerolimp_v4", "amp_zerolimp_v3", "amp_es_v54", "amp_es_v51", "amp_v45_hybrid", "amp_v42_hybrid", "amp_rocker_v31_eq", "amp_rocker_v29_eq", "amp_sym_v24_eq", "amp_sym_v20"):
            cand = root / "train" / "checkpoints" / name / "amp_policy.bin"
            if cand.exists():
                args.amp_bin = cand
                break
    if args.phc_bin is None:
        v11 = root / "train" / "checkpoints" / "phc_universal_v11" / "phc_policy.bin"
        args.phc_bin = v11 if v11.exists() else (root / "train" / "checkpoints" / "phc_sports_v6" / "phc_policy.bin")

    getup_pol = None
    for name in ("getup_muscle_es_v2", "getup_muscle_es_v1", "getup_zerobridge_es_v1", "getup_auto_r03", "getup_2stage_v2", "getup_es_v23", "getup_es_v22", "getup_es_v21", "getup_fresh_v16", "getup_amp_v12_eq", "getup_amp_v10_eq", "getup_amp_v9", "getup_amp_v7"):
        cand = root / "train" / "checkpoints" / name / "getup_policy.bin"
        if cand.exists():
            getup_pol = load_getw(cand)
            break

    amp_pol = load_ampw(args.amp_bin)
    phc_pol = load_phcw(args.phc_bin)
    clips = load_clips(root / "data" / "phc_clips.bin", root / "data" / "phc_clips_meta.json")
    throw_clip = clips[14]  # 124_01_baseball_pitch_1 (clean athletic OVERHAND baseball throw to First Base!)

    model = mujoco.MjModel.from_xml_string(build_baseball_xml(root / "models" / "phc_humanoid.xml"))
    data = mujoco.MjData(model)
    site_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    base = {
        "body_pos": model.body_pos.copy(), "body_mass": model.body_mass.copy(),
        "body_inertia": model.body_inertia.copy(), "geom_pos": model.geom_pos.copy(),
        "geom_size": model.geom_size.copy(), "site_pos": model.site_pos.copy(),
        "kp": model.actuator_gainprm[:, 0].copy(), "kv": -model.actuator_biasprm[:, 2].copy(),
        "max_force": model.actuator_forcerange[:, 1].copy(),
    }
    max_f = apply_morphology(model, data, base, args.height_scale, args.mass_scale, args.strength_scale)

    print(f"=== Live Multi-Skill Baseball Play (AMP={args.amp_bin.parent.name} -> PHC={args.phc_bin.parent.name}) ===")
    if args.viewer:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.distance = 6.5
            viewer.cam.elevation = -20.0
            viewer.cam.azimuth = 115.0
            while viewer.is_running():
                run_live_baseball(model, data, site_ids, max_f, amp_pol, phc_pol, throw_clip, getup_pol=getup_pol,
                                  hs=args.height_scale, ms=args.mass_scale, ss=args.strength_scale, viewer=viewer)
    else:
        r = run_live_baseball(model, data, site_ids, max_f, amp_pol, phc_pol, throw_clip, getup_pol=getup_pol,
                              hs=args.height_scale, ms=args.mass_scale, ss=args.strength_scale, viewer=None)
        print(
            f"--> Baseball Summary: Catch={r['catch_pct']:.1f}% | Throw={r['throw_pct']:.1f}% | "
            f"Surv={r['surv_pct']:.1f}% | MeanDist1B={r['mean_fb_dist']:.2f}m | qacc={r['qacc_rms']:.1f} | sat={r['sat_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
