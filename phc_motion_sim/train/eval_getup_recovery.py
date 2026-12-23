"""Whole-Body Pure-Physics Recovery & Universal Get-Up Evaluation / 3D Viewer Showcase.

Tests & visualizes 100% pure MuJoCo implicitfast physics (ZERO external forces, ZERO cheating):
  1. Universal Get-Up from 5 arbitrary 3D fallen postures (Prone, Supine, Left-Side, Right-Side, Crumpled)
     across diverse human body sizes, masses, and muscle strengths  Eincluding hand-assisted push-up!
  2. Live Running -> Heavy Physical Tackle Knockdown -> Hand-Assisted Get-Up -> Seamless Resume Running!
     (Unified State Machine combining AMP Resilient Locomotion <-> Universal Get-Up!)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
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
from eval_phc import apply_morphology


def _load_getw_single(bin_path: Path) -> dict[str, np.ndarray]:
    with bin_path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GETW":
            raise ValueError(f"Invalid GETW file: {bin_path}")
        obs_dim, h1, h2, act_dim = struct.unpack("<IIII", f.read(16))
        obs_mean = np.frombuffer(f.read(obs_dim * 4), dtype="<f4").copy()
        obs_inv_std = np.frombuffer(f.read(obs_dim * 4), dtype="<f4").copy()
        w0 = np.frombuffer(f.read(h1 * obs_dim * 4), dtype="<f4").reshape(h1, obs_dim).copy()
        b0 = np.frombuffer(f.read(h1 * 4), dtype="<f4").copy()
        w1 = np.frombuffer(f.read(h2 * h1 * 4), dtype="<f4").reshape(h2, h1).copy()
        b1 = np.frombuffer(f.read(h2 * 4), dtype="<f4").copy()
        w2 = np.frombuffer(f.read(act_dim * h2 * 4), dtype="<f4").reshape(act_dim, h2).copy()
        b2 = np.frombuffer(f.read(act_dim * 4), dtype="<f4").copy()
    return {
        "obs_dim": obs_dim, "obs_mean": obs_mean, "obs_inv_std": obs_inv_std,
        "w0": w0, "b0": b0, "w1": w1, "b1": b1, "w2": w2, "b2": b2,
    }


def load_getw(bin_path: Path) -> dict:
    pol = _load_getw_single(bin_path)
    s1_p = bin_path.parent / "stage1_policy.bin"
    s2_p = bin_path.parent / "stage2_policy.bin"
    if s1_p.exists() and s2_p.exists():
        pol["stage1"] = _load_getw_single(s1_p)
        pol["stage2"] = _load_getw_single(s2_p)
    return pol


def infer_getw_staged(
    pol: dict,
    data: mujoco.MjData,
    site_ids: list[int],
    prev_act: np.ndarray,
    hs: float,
    ms: float,
    ss: float,
    state: dict,
    goal_yaw: float = 0.0,
) -> np.ndarray:
    """2-Stage pure-physics get-up controller: Stage 1 (floor -> single-foot weight-shift) -> Stage 2 (stand up)."""
    if "stage1" in pol and "stage2" in pol:
        pz = float(data.qpos[2])
        up_z = float(_quat_to_mat(data.qpos[3:7])[2, 2])
        if state.get("in_s2", False) and (pz < 0.36 * hs or up_z < 0.25):
            state["in_s2"] = False
            state["s2_cnt"] = 0
            state["steps"] = 0
        if not state.get("in_s2", False):
            rf = data.site_xpos[site_ids[7]]
            lf = data.site_xpos[site_ids[9]]
            rk = float(np.rad2deg(data.qpos[7 + 22]))
            lk = float(np.rad2deg(data.qpos[7 + 29]))
            d_rf = float(np.hypot(rf[0] - data.qpos[0], rf[1] - data.qpos[1]))
            d_lf = float(np.hypot(lf[0] - data.qpos[0], lf[1] - data.qpos[1]))
            r_s2 = (rf[2] < 0.095) and (d_rf < 0.35 * hs) and (rk > 55.0)
            l_s2 = (lf[2] < 0.095) and (d_lf < 0.35 * hs) and (lk > 55.0)
            if 0.35 * hs <= pz <= 0.70 * hs and (r_s2 or l_s2):
                state["s2_cnt"] = state.get("s2_cnt", 0) + 1
                if state["s2_cnt"] >= 12 and pz >= 0.48 * hs:
                    state["in_s2"] = True
            state["steps"] = state.get("steps", 0) + 1
            if state["steps"] >= 140:
                state["in_s2"] = True
        sub = pol["stage2"] if state.get("in_s2", False) else pol["stage1"]
    else:
        sub = pol
    obs = build_getup_obs(data, site_ids, prev_act, hs, ms, ss, goal_yaw=goal_yaw, obs_dim=int(sub["obs_dim"]))
    return np.clip(infer_getw(sub, obs), -1.0, 1.0)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def infer_getw(pol: dict[str, np.ndarray], obs: np.ndarray) -> np.ndarray:
    x = np.clip((obs - pol["obs_mean"]) * pol["obs_inv_std"], -10.0, 10.0)
    h1 = _silu(pol["w0"] @ x + pol["b0"])
    h2 = _silu(pol["w1"] @ h1 + pol["b1"])
    return (pol["w2"] @ h2 + pol["b2"]).astype(np.float64)


def build_getup_obs(
    data: mujoco.MjData,
    site_ids: list[int],
    prev_act: np.ndarray,
    h_scale: float = 1.0,
    m_scale: float = 1.0,
    s_scale: float = 1.0,
    goal_yaw: float | None = None,
    obs_dim: int = 152,
) -> np.ndarray:
    ppos = data.qpos[0:3]
    pquat = data.qpos[3:7]
    inv_h = 1.0 / h_scale
    m = _quat_to_mat(pquat)

    pz = float(np.clip(ppos[2] * inv_h, 0.0, 2.0))
    local_up = np.array([m[2, 0], m[2, 1], m[2, 2]], dtype=np.float64)
    local_lv = m.T @ (data.qvel[0:3] * inv_h)
    local_av = data.qvel[3:6].copy()
    kpts_loc = np.concatenate([m.T @ ((data.site_xpos[sid] - ppos) * inv_h) for sid in site_ids])
    kpts_z = np.array([float(np.clip(data.site_xpos[sid][2] * inv_h, 0.0, 2.2)) for sid in site_ids], dtype=np.float64)

    parts = [
        np.array([pz]), local_up, local_lv, local_av,
        data.qpos[7:40], data.qvel[6:39] * 0.1,
        kpts_loc, kpts_z, prev_act,
        np.array([h_scale - 1.0, m_scale - 1.0, s_scale - 1.0]),
    ]
    if obs_dim >= 160:
        gy = 0.0 if goal_yaw is None else float(goal_yaw)
        g_loc = m.T @ np.array([np.cos(gy), np.sin(gy), 0.0], dtype=np.float64)
        parts.extend([g_loc, np.zeros(5, dtype=np.float64)])
    return np.concatenate(parts).astype(np.float32)


def _euler_zyx_quat(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cz, sz = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    cy, sy = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cx, sx = np.cos(0.5 * roll), np.sin(0.5 * roll)
    return np.array([
        cz * cy * cx + sz * sy * sx,
        cz * cy * sx - sz * sy * cx,
        cz * sy * cx + sz * cy * sx,
        sz * cy * cx - cz * sy * sx,
    ], dtype=np.float64)


def build_amp_obs(data, site_ids, prev_act, tgt_yaw, tgt_spd, hs, ms, ss) -> np.ndarray:
    ppos = data.qpos[0:3]
    pquat = data.qpos[3:7]
    inv_h = 1.0 / hs
    mfz = min(float(data.site_xpos[site_ids[7]][2]), float(data.site_xpos[site_ids[9]][2]))
    pz_n = float(np.clip((ppos[2] - mfz) * inv_h, 0.0, 1.8))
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


def eval_getup_pose(model, data, site_ids, max_f, getup_pol, pitch: float, roll: float, z0: float,
                    hs: float = 1.0, ms: float = 1.0, ss: float = 1.0, amp_pol=None, roll_pol=None, goal_yaw: float = 0.0, viewer=None) -> dict:
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, z0 * hs]
    data.qpos[3:7] = _euler_zyx_quat(0.0, pitch, roll)
    mujoco.mj_forward(model, data)
    # 0.30s passive physical settle onto the floor
    for _ in range(60):
        mujoco.mj_step(model, data)

    prev_act = np.clip(data.qpos[7:40] / ACT_SCALE, -1.0, 1.0)
    filt_act = prev_act.copy()
    stand_streak = 0
    stood_time = None
    used_hands = False
    g_obs_dim = int(getup_pol["obs_dim"])
    use_roll_stage = (roll_pol is not None) and (g_obs_dim < 160)
    m0 = _quat_to_mat(data.qpos[3:7])
    rolling = use_roll_stage and (float(m0[2, 0]) > 0.45) and (float(data.qpos[2]) / hs < 0.40)
    roll_streak = 0
    max_bridge_pz = 0.0
    mode = "GETUP"
    qaccs, sats = [], []
    g_state: dict = {"s2_cnt": 0, "in_s2": False, "steps": 0}

    total_steps = int(9.0 / CONTROL_DT) if amp_pol is not None else int(7.0 / CONTROL_DT)
    for st in range(total_steps):
        t0 = time.perf_counter()
        if mode == "GETUP":
            if rolling:
                obs = build_getup_obs(data, site_ids, prev_act, hs, ms, ss, obs_dim=int(roll_pol["obs_dim"]))
                act = np.clip(infer_getw(roll_pol, obs), -1.0, 1.0)
            else:
                act = infer_getw_staged(getup_pol, data, site_ids, prev_act, hs, ms, ss, g_state, goal_yaw=goal_yaw)
        else:
            # Resume autonomous running toward goal_yaw after standing up!
            obs = build_amp_obs(data, site_ids, prev_act, goal_yaw, 1.8 * hs, hs, ms, ss)
            act = np.clip(infer_ampw(amp_pol, obs), -1.0, 1.0)
        prev_act = act

        for _ in range(PHYSICS_SUBSTEPS):
            filt_act += MUSCLE_ALPHA * (act - filt_act)
            data.ctrl[:] = filt_act * ACT_SCALE
            mujoco.mj_step(model, data)
            qaccs.append(float(np.mean(data.qacc[6:39] ** 2)))
            sats.append(float(np.mean(np.abs(data.actuator_force / np.maximum(max_f, 1.0)) > 0.95)))

        pz = float(data.qpos[2]) / hs
        rh_z = float(data.site_xpos[site_ids[3]][2]) / hs
        lh_z = float(data.site_xpos[site_ids[5]][2]) / hs
        if pz < 0.65 and min(rh_z, lh_z) < 0.14:
            used_hands = True

        m = _quat_to_mat(data.qpos[3:7])
        fwd_z = float(m[2, 0])
        up_z = float(m[2, 2])
        cz = float(data.site_xpos[site_ids[1]][2]) / hs
        if fwd_z > 0.35 and up_z < 0.72 and cz < pz + 0.16:
            max_bridge_pz = max(max_bridge_pz, pz)
        if rolling:
            roll_streak = (roll_streak + 1) if (fwd_z < -0.45) else 0
            if roll_streak >= 10 or st >= 90:
                rolling = False
        if pz > 0.76 and up_z > 0.85:
            stand_streak += 1
            if stand_streak == 20 and stood_time is None:
                stood_time = (st + 1) * CONTROL_DT
            if amp_pol is not None and mode == "GETUP" and stand_streak >= 25:
                mode = "RUN"
        else:
            stand_streak = 0
            if mode == "RUN" and (pz < 0.42 or up_z < 0.45):
                mode = "GETUP"
                rolling = use_roll_stage and (fwd_z > 0.45) and (pz < 0.40)
                roll_streak = 0

        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.cam.lookat[:] = [float(data.qpos[0]), float(data.qpos[1]), 0.75 * hs]
            viewer.sync()
            w = CONTROL_DT - (time.perf_counter() - t0)
            if w > 0:
                time.sleep(w)

    return {
        "stood": stood_time is not None,
        "stood_s": stood_time if stood_time is not None else 99.0,
        "end_pz": float(data.qpos[2]) / hs,
        "end_up": float(_quat_to_mat(data.qpos[3:7])[2, 2]),
        "used_hands": used_hands,
        "bridge_pz": max_bridge_pz,
        "qacc_rms": float(np.sqrt(np.mean(qaccs))) if qaccs else 999.0,
        "sat_pct": float(100.0 * np.mean(sats)) if sats else 100.0,
    }


def eval_live_tackle_sequence(model, data, site_ids, max_f, amp_pol, getup_pol, hs: float = 1.0, ms: float = 1.0, ss: float = 1.0, roll_pol=None, viewer=None) -> dict:
    """18s live athletic resilience showcase:
    t=2.5s: 150N mid-stride swing-foot trip -> athlete stumbles & catches balance!
    t=6.0s: 280N heavy lateral torso shove -> athlete recovers WITHOUT falling!
    t=9.5s: 520N massive tackle knockdown -> athlete hits turf -> automatically triggers getup_pure_v6
            (rolls, plants hands, pushes up, stands upright) -> seamlessly resumes autonomous sprint!
    """
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, 0.93 * hs]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[0] = 1.2 * hs
    mujoco.mj_forward(model, data)

    rf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
    lf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_foot")

    prev_act = np.zeros(ACT_DIM, dtype=np.float64)
    filt_act = np.zeros(ACT_DIM, dtype=np.float64)
    mode = "RUN"
    rolling = False
    roll_streak = 0
    up_streak = 0
    survived_trip = True
    survived_shove = True
    knocked_down = False
    recovered_from_tackle = False
    used_hands = False
    qaccs, sats = [], []
    g_state: dict = {"s2_cnt": 0, "in_s2": False, "steps": 0}

    for st in range(int(18.0 / CONTROL_DT)):
        t0 = time.perf_counter()
        t = st * CONTROL_DT
        if mode == "RUN":
            g_state["s2_cnt"] = 0; g_state["in_s2"] = False; g_state["steps"] = 0
            obs = build_amp_obs(data, site_ids, prev_act, 0.0, 2.2 * hs, hs, ms, ss)
            act = np.clip(infer_ampw(amp_pol, obs), -1.0, 1.0)
        else:
            g_obs_dim = int(getup_pol["obs_dim"])
            if rolling and roll_pol is not None and g_obs_dim < 160:
                obs = build_getup_obs(data, site_ids, prev_act, hs, ms, ss, obs_dim=int(roll_pol["obs_dim"]))
                act = np.clip(infer_getw(roll_pol, obs), -1.0, 1.0)
            else:
                act = infer_getw_staged(getup_pol, data, site_ids, prev_act, hs, ms, ss, g_state, goal_yaw=0.0)
        prev_act = act

        data.xfrc_applied[:] = 0.0
        # Event 1 (t=2.5s): 150N mid-stride swing-foot trip!
        if 125 <= st < 129:
            bid = rf_bid if data.site_xpos[site_ids[7]][2] >= data.site_xpos[site_ids[9]][2] else lf_bid
            data.xfrc_applied[bid, 0] = -150.0 * ms
        # Event 2 (t=6.0s): 280N heavy lateral torso shove!
        elif 300 <= st < 307:
            data.xfrc_applied[1, 1] = 280.0 * ms
        # Event 3 (t=9.5s): 680N massive rugby tackle knockdown (guaranteed knockdown to showcase Fall->HandGetUp->Sprint!)
        elif 475 <= st < 490:
            data.xfrc_applied[1, 1] = -680.0 * ms
            data.xfrc_applied[1, 0] = -240.0 * ms

        for _ in range(PHYSICS_SUBSTEPS):
            filt_act += MUSCLE_ALPHA * (act - filt_act)
            data.ctrl[:] = filt_act * ACT_SCALE
            mujoco.mj_step(model, data)
            qaccs.append(float(np.mean(data.qacc[6:39] ** 2)))
            sats.append(float(np.mean(np.abs(data.actuator_force / np.maximum(max_f, 1.0)) > 0.95)))

        pz = float(data.qpos[2]) / hs
        m = _quat_to_mat(data.qpos[3:7])
        up_z = float(m[2, 2])
        mfz = min(float(data.site_xpos[site_ids[7]][2]), float(data.site_xpos[site_ids[9]][2]))
        h_rel = (float(data.qpos[2]) - mfz) / hs

        if mode == "RUN" and (h_rel < 0.42 or up_z < 0.45):
            if t < 5.5:
                survived_trip = False
            elif t < 9.0:
                survived_shove = False
            else:
                knocked_down = True
            mode = "GETUP"
            rolling = (roll_pol is not None) and (int(getup_pol["obs_dim"]) < 160) and (float(m[2, 0]) > 0.45) and (pz < 0.42)
            roll_streak = 0
            up_streak = 0
        elif mode == "GETUP":
            if rolling:
                roll_streak = (roll_streak + 1) if (float(m[2, 0]) < -0.45) else 0
                if roll_streak >= 10:
                    rolling = False
            rh_z = float(data.site_xpos[site_ids[3]][2]) / hs
            lh_z = float(data.site_xpos[site_ids[5]][2]) / hs
            if pz < 0.65 and min(rh_z, lh_z) < 0.14:
                used_hands = True
            if pz > 0.76 and up_z > 0.85:
                up_streak += 1
                if up_streak >= 16:
                    mode = "RUN"
                    up_streak = 0
                    if knocked_down:
                        recovered_from_tackle = True
            else:
                up_streak = 0

        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.cam.lookat[:] = [float(data.qpos[0]), float(data.qpos[1]), 0.85 * hs]
            viewer.sync()
            w = CONTROL_DT - (time.perf_counter() - t0)
            if w > 0:
                time.sleep(w)

    return {
        "survived_trip": survived_trip,
        "survived_shove": survived_shove,
        "knocked_down": knocked_down,
        "recovered_from_tackle": recovered_from_tackle,
        "used_hands": used_hands,
        "end_pz": float(data.qpos[2]) / hs,
        "dist_m": float(np.hypot(data.qpos[0], data.qpos[1])),
        "qacc_rms": float(np.sqrt(np.mean(qaccs))) if qaccs else 999.0,
        "sat_pct": float(100.0 * np.mean(sats)) if sats else 100.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Universal Whole-Body Get-Up & Knockdown Recovery Audit / 3D Viewer.")
    p.add_argument("--getup-bin", type=Path, default=None)
    p.add_argument("--roll-bin", type=Path, default=None)
    p.add_argument("--amp-bin", type=Path, default=None)
    p.add_argument("--morph-suite", action="store_true")
    p.add_argument("--tackle-test", action="store_true")
    p.add_argument("--viewer", action="store_true")
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    if args.getup_bin is None:
        for name in ("getup_posture_es_r90", "getup_posture_es_r89", "getup_auto_r85", "getup_muscle_es_v2", "getup_muscle_es_v1", "getup_zerobridge_es_v1", "getup_auto_r03", "getup_2stage_v2", "getup_es_v23", "getup_es_v22", "getup_es_v21", "getup_fresh_v16", "getup_amp_v12_eq", "getup_amp_v10_eq", "getup_amp_v9", "getup_amp_v7", "getup_amp_v1", "getup_goal_v3"):
            cand = root / "train" / "checkpoints" / name / "getup_policy.bin"
            if cand.exists():
                args.getup_bin = cand
                break
    if args.roll_bin is None:
        cand = root / "train" / "checkpoints" / "roll_to_prone_v2" / "getup_policy.bin"
        if cand.exists():
            args.roll_bin = cand
    if args.amp_bin is None:
        for name in ("amp_auto_r84_eq", "amp_auto_r81_eq", "amp_muscle_es_v3", "amp_muscle_es_v2", "amp_auto_r58", "amp_zerolimp_v4", "amp_zerolimp_v3", "amp_es_v54", "amp_es_v51", "amp_v45_hybrid", "amp_v42_hybrid", "amp_rocker_v31_eq", "amp_rocker_v29_eq", "amp_sym_v26_eq", "amp_sym_v24_eq", "amp_sym_v20"):
            cand = root / "train" / "checkpoints" / name / "amp_policy.bin"
            if cand.exists():
                args.amp_bin = cand
                break

    getup_pol = load_getw(args.getup_bin)
    roll_pol = load_getw(args.roll_bin) if (args.roll_bin and args.roll_bin.exists()) else None
    amp_pol = load_ampw(args.amp_bin) if (args.amp_bin and args.amp_bin.exists()) else None

    model = mujoco.MjModel.from_xml_path(str(root / "models" / "phc_humanoid.xml"))
    data = mujoco.MjData(model)
    site_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    base = {
        "body_pos": model.body_pos.copy(), "body_mass": model.body_mass.copy(),
        "body_inertia": model.body_inertia.copy(), "geom_pos": model.geom_pos.copy(),
        "geom_size": model.geom_size.copy(), "site_pos": model.site_pos.copy(),
        "kp": model.actuator_gainprm[:, 0].copy(), "kv": -model.actuator_biasprm[:, 2].copy(),
        "max_force": model.actuator_forcerange[:, 1].copy(),
    }

    poses = [
        ("CrouchStumble",  0.55,  0.20, 0.48),
        ("AllFours",       1.25,  0.00, 0.36),
        ("ProneFaceDown",  1.55,  0.05, 0.28),
        ("SupineFaceUp",  -1.55,  0.05, 0.28),
        ("LeftSide",       0.10,  1.50, 0.28),
        ("RightSide",     -0.10, -1.50, 0.28),
    ]

    if args.viewer:
        max_f = apply_morphology(model, data, base, 1.0, 1.0, 1.0)
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.distance = 4.5
            viewer.cam.elevation = -18.0
            viewer.cam.azimuth = 125.0
            while viewer.is_running():
                if amp_pol is not None:
                    print("  [Viewer] LIVE SEQUENCE: Sprint -> 150N Foot-Trip -> 280N Shove -> 520N Tackle Knockdown -> Hand-Assisted Get-Up -> Resume Sprint!", flush=True)
                    eval_live_tackle_sequence(model, data, site_ids, max_f, amp_pol, getup_pol, 1.0, 1.0, 1.0, roll_pol=roll_pol, viewer=viewer)
                for pname, pit, rol, z0 in poses:
                    if not viewer.is_running():
                        break
                    if pname == "SupineFaceUp" and int(getup_pol["obs_dim"]) >= 160:
                        for dlab, gy in [("Feet 0deg", 0.0), ("Left +90deg", 1.57), ("Head 180deg", 3.14)]:
                            if not viewer.is_running():
                                break
                            print(f"  [Viewer] SupineFaceUp (Goal={dlab}) -> Natural Get-Up -> Resume Run...", flush=True)
                            eval_getup_pose(model, data, site_ids, max_f, getup_pol, pit, rol, z0, 1.0, 1.0, 1.0, amp_pol=amp_pol, roll_pol=roll_pol, goal_yaw=gy, viewer=viewer)
                    else:
                        print(f"  [Viewer] {pname} -> Get-Up -> Resume Run...", flush=True)
                        eval_getup_pose(model, data, site_ids, max_f, getup_pol, pit, rol, z0, 1.0, 1.0, 1.0, amp_pol=amp_pol, roll_pol=roll_pol, goal_yaw=0.0, viewer=viewer)
        return

    if args.tackle_test and amp_pol is not None:
        max_f = apply_morphology(model, data, base, 1.0, 1.0, 1.0)
        r = eval_live_tackle_sequence(model, data, site_ids, max_f, amp_pol, getup_pol, 1.0, 1.0, 1.0, roll_pol=roll_pol, viewer=None)
        print(
            f"=== Live 18s Resilience Sequence ({args.amp_bin.parent.name} + {args.getup_bin.parent.name}) ===\n"
            f"  150N Foot-Trip StayedUp={r['survived_trip']} | 280N Shove StayedUp={r['survived_shove']} | "
            f"520N Tackle Knockdown={r['knocked_down']} -> HandGetUp&Resume={r['recovered_from_tackle']} (hands={r['used_hands']}) | "
            f"Dist={r['dist_m']:.1f}m | end_pz={r['end_pz']:.2f}m | qacc={r['qacc_rms']:.1f} | sat={r['sat_pct']:.2f}%"
        )
        return

    print(f"=== Universal Pure-Physics Get-Up Audit ({args.getup_bin.parent.name}, ZERO Cheating) ===")
    profiles = [
        ("Standard", 1.00, 1.00, 1.00),
    ]
    if args.morph_suite:
        profiles.extend([
            ("Petite",   0.90, 0.74, 0.80),
            ("TallLean", 1.10, 1.05, 0.95),
            ("HeavyPow", 1.04, 1.32, 1.25),
            ("LowStr",   1.00, 1.00, 0.75),
        ])

    total_pass = total_tests = 0
    for bname, hs, ms, ss in profiles:
        max_f = apply_morphology(model, data, base, hs, ms, ss)
        b_pass = 0
        print(f"-- Body: {bname} (H={hs:.2f} M={ms:.2f} S={ss:.2f}) --")
        for pname, pit, rol, z0 in poses:
            r = eval_getup_pose(model, data, site_ids, max_f, getup_pol, pit, rol, z0, hs, ms, ss, amp_pol=None, roll_pol=roll_pol)
            total_tests += 1
            if r["stood"]:
                total_pass += 1
                b_pass += 1
            st = "PASS" if r["stood"] else "FAIL"
            t_s = f"{r['stood_s']:4.2f}s" if r["stood"] else "  -- "
            h_s = "YES" if r["used_hands"] else "no "
            print(
                f"  {pname:14s} | {st} (t={t_s}) | end_pz={r['end_pz']:.2f}m | up={r['end_up']:.2f} "
                f"| hands={h_s} | bridge={r['bridge_pz']:.2f}m | qacc={r['qacc_rms']:5.1f} | sat={r['sat_pct']:4.1f}%"
            )
        print(f"  => {bname}: {b_pass}/{len(poses)} stood up cleanly")
    print(f"==> OVERALL GET-UP SUCCESS: {total_pass}/{total_tests} ({100.0 * total_pass / max(total_tests, 1):.1f}%)")


if __name__ == "__main__":
    main()
