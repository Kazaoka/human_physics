"""Quantitative Biomechanics Diagnostics Suite for v4 (32-DOF / 39-Act / 115-Obs) Policies.

Measures human-likeness against sports biomechanics benchmarks:
  - Vertical GRF (body-weight multiples) & peak landing impact G
  - X-Factor (lumbar + thorax torsional separation, deg)
  - Gait L/R Symmetry Index (100% = perfect bilateral symmetry)
  - Head stabilization (deg), Toe push-off ROM (deg), Muscle tone modulation [min..max], Jitter
  - Standard flat gait (fat=0.1 & 0.7) + 25cm Drop-Landing Shock Absorption test
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import numpy as np

from models.model_builder import build_player_mjcf, load_player_specs
from train.eval_visualize import BinPolicyRunner

JOINT_DOF = 32
CONTROL_DT = 0.01
PHYSICS_SUBSTEPS = 2
MAX_DELAY_STEPS = 45

READY_QPOS_V4 = np.array([
    0.0, 0.03, 0.0,
    0.0, 0.02, 0.0,
    0.0, 0.0,
    -0.18, -0.12, 0.0, -0.58, 0.0,
    -0.18,  0.12, 0.0, -0.58, 0.0,
    -0.22, -0.07, 0.0, 0.42, -0.20,  0.07, 0.0,
    -0.22,  0.07, 0.0, 0.42, -0.20, -0.07, 0.0,
], dtype=np.float64)

JOINT_KP_V4 = np.array([
    115.0, 155.0, 115.0,
    95.0,  120.0, 95.0,
    24.0,  24.0,
    50.0, 45.0, 32.0, 38.0, 18.0,
    50.0, 45.0, 32.0, 38.0, 18.0,
    205.0, 135.0, 75.0, 185.0, 135.0, 85.0, 75.0,
    205.0, 135.0, 75.0, 185.0, 135.0, 85.0, 75.0,
], dtype=np.float64)

JOINT_KD_V4 = np.array([
    12.0, 16.0, 12.0,
    10.0, 12.5, 10.0,
    3.0,  3.0,
    5.0, 4.5, 3.2, 3.8, 1.8,
    5.0, 4.5, 3.2, 3.8, 1.8,
    20.0, 13.5, 7.5, 18.0, 13.5, 8.5, 6.5,
    20.0, 13.5, 7.5, 18.0, 13.5, 8.5, 6.5,
], dtype=np.float64)

ACTION_SCALE_V4 = np.array([
    0.55, 0.42, 0.35,
    0.55, 0.38, 0.30,
    1.00, 0.45,
    1.35, 0.95, 0.85, 1.10, 0.85,
    1.35, 0.95, 0.85, 1.10, 0.85,
    0.90, 0.42, 0.35, 1.00, 0.55, 0.32, 0.50,
    0.90, 0.42, 0.35, 1.00, 0.55, 0.32, 0.50,
], dtype=np.float64)

JOINT_TO_TONE_V4 = np.array([
    0, 0, 0,  0, 0, 0,  0, 0,
    1, 1, 1, 1, 1,
    2, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4,
    5, 5, 5, 5, 6, 6, 6,
], dtype=np.int32)

JOINT_VMAX_V4 = np.array([
    18.0, 18.0, 18.0,  18.0, 18.0, 18.0,  22.0, 22.0,
    26.0, 24.0, 26.0, 28.0, 32.0,
    26.0, 24.0, 26.0, 28.0, 32.0,
    24.0, 20.0, 20.0, 28.0, 26.0, 22.0, 26.0,
    24.0, 20.0, 20.0, 28.0, 26.0, 22.0, 26.0,
], dtype=np.float64)

DEMO_PHASES = [
    (2.5,  0.0,  0.0, 0.50),
    (6.5,  1.1,  0.0, 0.05),
    (9.0,  0.5,  0.35, 0.05),
    (11.5, 0.5, -0.35, 0.05),
    (13.5, 0.0,  0.0, 0.50),
]


def _quat_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    qv = np.array([-x, -y, -z], dtype=np.float64)
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


OMNI_PHASES = [
    (2.0,  0.0,  0.0, 0.50),   # Stand
    (4.5,  1.6,  0.0, 0.05),   # Forward run
    (7.0, -0.8,  0.0, 0.05),   # Backpedal!
    (9.5,  0.0,  0.80, 0.05),  # Pure Left Lateral Shuffle!
    (12.0, 0.0, -0.80, 0.05),  # Pure Right Lateral Shuffle!
    (13.5, 0.0,  0.0, 0.50),   # Sudden Stop & Hold
]


def _get_cmd(t_sec: float, phases=DEMO_PHASES) -> tuple[float, float, float]:
    prev_end, prev_vx, prev_vy, prev_rel = 0.0, 0.0, 0.0, 0.50
    for end_s, vx, vy, rel in phases:
        if t_sec < end_s:
            a = min(1.0, max(0.0, (t_sec - prev_end) / 0.5))
            return prev_vx + a * (vx - prev_vx), prev_vy + a * (vy - prev_vy), prev_rel + a * (rel - prev_rel)
        prev_end, prev_vx, prev_vy, prev_rel = end_s, vx, vy, rel
    return 0.0, 0.0, 0.50


def step_v4_physics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    gears: np.ndarray,
    act_q: np.ndarray,
    tone: np.ndarray,
    m_scale: float,
    torque_scale: float,
) -> None:
    q_tgt = READY_QPOS_V4 + act_q * ACTION_SCALE_V4
    j_tone = tone[JOINT_TO_TONE_V4]
    kp = (JOINT_KP_V4 * m_scale) * j_tone
    kd = (JOINT_KD_V4 * m_scale) * np.sqrt(j_tone)
    for _ in range(PHYSICS_SUBSTEPS):
        q = data.qpos[14 : 14 + JOINT_DOF]
        qv = data.qvel[12 : 12 + JOINT_DOF]
        tau = kp * (q_tgt - q) - kd * qv
        # Biarticular Hamstrings & Gastrocnemius coupling
        for b, hk_g, at_g in ((18, 3, 4), (25, 5, 6)):
            t_hk, t_at = tone[hk_g], tone[at_g]
            dq_h = q[b] - READY_QPOS_V4[b]
            dq_k = q[b + 3] - READY_QPOS_V4[b + 3]
            dq_a = q[b + 4] - READY_QPOS_V4[b + 4]
            tau_ham = (20.0 * m_scale * t_hk) * (dq_h - dq_k) + (1.8 * m_scale * np.sqrt(t_hk)) * (qv[b] - qv[b + 3])
            tau[b] -= tau_ham
            tau[b + 3] += tau_ham
            tau_gas = (16.0 * m_scale * t_at) * (dq_k + dq_a) + (1.5 * m_scale * np.sqrt(t_at)) * (qv[b + 3] + qv[b + 4])
            tau[b + 3] -= tau_gas
            tau[b + 4] -= tau_gas
        sv = np.where(tau >= 0.0, qv, -qv) / JOINT_VMAX_V4
        fv_c = np.maximum(0.25, (1.0 - np.minimum(sv, 0.90)) / (1.0 + 1.2 * np.minimum(sv, 0.90)))
        ev = np.minimum(-sv, 2.0)
        fv_e = 1.0 + 0.35 * (ev / (0.25 + ev))
        max_ctrl = torque_scale * np.where(sv >= 0.0, fv_c, fv_e)
        data.ctrl[:] = np.clip(tau / gears, -max_ctrl, max_ctrl)
        mujoco.mj_step(model, data)


def diagnose_player(
    bin_path: Path,
    player_idx: int,
    fatigue: float = 0.1,
    drop_height: float = 0.0,
    omni: bool = False,
) -> dict[str, float]:
    phases = OMNI_PHASES if omni else DEMO_PHASES
    policy = BinPolicyRunner(bin_path)
    specs = [s for s in load_player_specs(PROJECT_ROOT / "data" / "synthetic_players_1000.csv") if s.role != "umpire"]
    spec = specs[player_idx % len(specs)]
    spec_vec = np.asarray(spec.to_feature_vector(), dtype=np.float64)

    model = mujoco.MjModel.from_xml_string(build_player_mjcf(spec))
    data = mujoco.MjData(model)
    r_foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r_foot_site")
    l_foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "l_foot_site")
    r_toe_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r_toe_site")
    l_toe_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "l_toe_site")
    gaze_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gaze_site")
    gears = model.actuator_gear[:, 0].copy()
    m_scale = float(np.clip(spec.weight_kg / 80.0, 0.65, 1.60))
    tgt_z = 0.86 * (spec.height_m / 1.80) * spec.leg_length_ratio

    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [20.0, 20.0, 0.05]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[14 : 14 + JOINT_DOF] = READY_QPOS_V4
    mujoco.mj_forward(model, data)
    min_z = min(
        float(data.site_xpos[r_foot_id][2]),
        float(data.site_xpos[l_foot_id][2]),
        float(data.site_xpos[r_toe_id][2]),
        float(data.site_xpos[l_toe_id][2]),
    )
    data.qpos[9] -= (min_z - 0.002)
    if drop_height > 0.0:
        data.qpos[9] += drop_height
    mujoco.mj_forward(model, data)

    torque_scale = float(max(0.35, 1.0 - fatigue * spec.fatigue_torque_drop))
    delay_sec = float(np.clip((spec.reaction_delay_ms + fatigue * spec.fatigue_delay_increase_ms) / 1000.0, 0.05, 0.44))
    delay_steps = int(round(delay_sec / CONTROL_DT))
    buf: deque[np.ndarray] = deque(maxlen=MAX_DELAY_STEPS)
    init_cmd = np.array([0, 0, 0, 0, 0, 0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.0, 0.0], dtype=np.float64)
    for _ in range(MAX_DELAY_STEPS):
        buf.append(init_cmd.copy())

    filt_act = np.zeros(JOINT_DOF, dtype=np.float64)
    tone = np.ones(7, dtype=np.float64)
    prev_vz = float(data.qvel[8])
    gait_phase = 0.0

    errs, h_tilts, toe_roms, jitters, imp_gs, xfactors = [], [], [], [], [], []
    r_knee_hist, l_knee_hist = [], []
    tone_min, tone_max = 10.0, 0.0
    total_steps = int(DEMO_PHASES[-1][0] / CONTROL_DT)
    fell_at = None

    for s in range(total_steps):
        t_cur = s * CONTROL_DT
        vx, vy, relax = _get_cmd(t_cur, phases)
        fvx, fvy, _ = _get_cmd(t_cur + 0.35, phases)  # APA +0.35s preview!
        ppos, pquat = data.qpos[7:10], data.qpos[10:14]
        pg = _quat_rotate_inv(pquat, np.array([0.0, 0.0, -1.0]))
        lv = _quat_rotate_inv(pquat, data.qvel[6:9])
        av = _quat_rotate_inv(pquat, data.qvel[9:12])
        dcmd = buf[-1 - min(delay_steps, len(buf) - 1)]
        obs = np.concatenate([
            np.array([ppos[2]]), pg, lv, av,
            data.qpos[14 : 14 + JOINT_DOF], data.qvel[12 : 12 + JOINT_DOF] * 0.1,
            dcmd, np.array([0.0]), spec_vec,
            np.array([fatigue, torque_scale, delay_sec]), tone,
        ]).astype(np.float32)

        raw_full, _ = policy.predict(obs, deterministic=True)
        raw_full = np.clip(raw_full, -1.0, 1.0)
        new_filt = 0.85 * raw_full[:JOINT_DOF] + 0.15 * filt_act
        tgt_tone = np.clip(0.98 + 0.56 * raw_full[JOINT_DOF : JOINT_DOF + 7], 0.42, 1.54)
        alpha = np.where(tgt_tone >= tone, 0.48, 0.20)
        tone = tone + alpha * (tgt_tone - tone)

        step_v4_physics(model, data, gears, new_filt, tone, m_scale, torque_scale)
        cur_vz = float(data.qvel[8])
        imp_gs.append(max(0.0, (cur_vz - prev_vz) / CONTROL_DT) / 9.81)
        prev_vz = cur_vz
        jitters.append(float(np.sqrt(np.mean((new_filt - filt_act) ** 2))))
        filt_act = new_filt
        tone_min = min(tone_min, float(np.min(tone)))
        tone_max = max(tone_max, float(np.max(tone)))

        cmd_spd = float(np.hypot(vx, vy))
        if cmd_spd > 0.15:
            gait_freq = 1.10 + 0.30 * min(cmd_spd, 3.5)
            gait_phase = (gait_phase + 2.0 * np.pi * gait_freq * CONTROL_DT) % (2.0 * np.pi)
            p_sin, p_cos = float(np.sin(gait_phase)), float(np.cos(gait_phase))
        else:
            p_sin, p_cos = 0.0, 0.0
        buf.append(np.array([p_sin, p_cos, 0, 0, 0, 0, vx, vy, 1.0, 0.0, 0.0, relax, fvx, fvy], dtype=np.float64))

        pquat = data.qpos[10:14]
        pg = _quat_rotate_inv(pquat, np.array([0.0, 0.0, -1.0]))
        lv = _quat_rotate_inv(pquat, data.qvel[6:9])
        errs.append(float(np.hypot(lv[0] - vx, lv[1] - vy)))
        gmat = data.site_xmat[gaze_id].reshape(3, 3)
        h_tilts.append(float(np.degrees(np.arccos(np.clip(gmat[2, 2], -1.0, 1.0)))))
        toe_roms.append(0.5 * (abs(float(data.qpos[14 + 24])) + abs(float(data.qpos[14 + 31]))))
        xfactors.append(abs(float(np.degrees(data.qpos[14 + 3]))))  # chest_z separation from lumbar
        if 250 <= s < 650:
            r_knee_hist.append(float(data.qpos[14 + 21]))
            l_knee_hist.append(float(data.qpos[14 + 28]))
        if (data.qpos[9] < 0.54 * tgt_z) or (-pg[2] < 0.82):
            fell_at = s * CONTROL_DT
            break

    surv = fell_at if fell_at is not None else total_steps * CONTROL_DT
    dist = float(np.hypot(data.qpos[7], data.qpos[8]))
    sym_pct = 100.0
    if r_knee_hist and l_knee_hist:
        r_std, l_std = float(np.std(r_knee_hist)), float(np.std(l_knee_hist))
        sym_pct = 100.0 * (1.0 - abs(r_std - l_std) / max(r_std + l_std, 1e-4))
    print(
        f"Player {spec.player_id:3d} ({spec.height_m:.2f}m/{spec.weight_kg:5.1f}kg, fat={fatigue:.1f}): "
        f"surv={surv:5.2f}s/13.5s | dist={dist:4.2f}m | vel_err={np.mean(errs):.3f} | "
        f"head={np.mean(h_tilts):4.1f}deg | toe={np.degrees(np.mean(toe_roms)):4.1f}deg | "
        f"sym={sym_pct:5.1f}% | xfac={np.max(xfactors):4.1f}deg | "
        f"tone=[{tone_min:.2f}..{tone_max:.2f}] | peakG={np.max(imp_gs):4.1f}g | jit={np.mean(jitters):.3f}"
    )
    return {"survived": surv, "vel_err": float(np.mean(errs)), "sym_pct": sym_pct, "peak_g": float(np.max(imp_gs))}


def main() -> None:
    parser = argparse.ArgumentParser(description="v4 Biomechanics Diagnostics Suite.")
    parser.add_argument("--bin", type=Path, default=PROJECT_ROOT / "runtime_cpp" / "locomotion_policy_weights.bin")
    args = parser.parse_args()
    pids = [0, 2, 3, 6, 8, 9, 11, 13, 16, 21]
    for label, fat, dh, omni in [
        ("v7 GAIT (fat=0.1, flat)", 0.1, 0.0, False),
        ("v7 GAIT (fat=0.7, flat)", 0.7, 0.0, False),
        ("v7 DROP-LANDING 25cm (fat=0.1)", 0.1, 0.25, False),
        ("v7 OMNIDIRECTIONAL AGILITY (Run->Backpedal->L/R Shuffle->Stop)", 0.1, 0.0, True),
    ]:
        print(f"=== {label} ===")
        ok = 0
        for pid in pids:
            r = diagnose_player(args.bin, pid, fatigue=fat, drop_height=dh, omni=omni)
            if r["survived"] >= 13.49:
                ok += 1
        print(f"--> Full 13.5s completion: {ok}/10\n")


if __name__ == "__main__":
    main()
