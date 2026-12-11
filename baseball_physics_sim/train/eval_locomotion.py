"""Evaluate and visualize the v4 (32-DOF / 39-Act / 115-Obs) AMP+APA+Biarticular locomotion policy."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import mujoco.viewer
import numpy as np

from models.model_builder import build_player_mjcf, load_player_specs
from train.eval_biomechanics import (
    CONTROL_DT,
    DEMO_PHASES,
    JOINT_DOF,
    MAX_DELAY_STEPS,
    READY_QPOS_V4,
    _get_cmd,
    _quat_rotate_inv,
    diagnose_player,
    step_v4_physics,
)
from train.eval_visualize import BinPolicyRunner


def run_viewer(bin_path: Path, player_idx: int, fatigue: float, loop: bool, drop_height: float) -> None:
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
    gears = model.actuator_gear[:, 0].copy()
    m_scale = float(np.clip(spec.weight_kg / 80.0, 0.65, 1.60))
    tgt_z = 0.86 * (spec.height_m / 1.80) * spec.leg_length_ratio
    torque_scale = float(max(0.35, 1.0 - fatigue * spec.fatigue_torque_drop))
    delay_sec = float(np.clip((spec.reaction_delay_ms + fatigue * spec.fatigue_delay_increase_ms) / 1000.0, 0.05, 0.44))
    delay_steps = int(round(delay_sec / CONTROL_DT))
    total_steps = int(DEMO_PHASES[-1][0] / CONTROL_DT)

    def reset_sim():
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
        buf = deque(maxlen=MAX_DELAY_STEPS)
        init_cmd = np.array([0, 0, 0, 0, 0, 0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.0, 0.0], dtype=np.float64)
        for _ in range(MAX_DELAY_STEPS):
            buf.append(init_cmd.copy())
        return buf, np.zeros(JOINT_DOF, dtype=np.float64), np.ones(7, dtype=np.float64)

    buf, filt_act, tone = reset_sim()
    with mujoco.viewer.launch_passive(model, data) as v:
        v.cam.azimuth = 130.0
        v.cam.elevation = -18.0
        v.cam.distance = 3.8
        run_idx = 0
        while v.is_running() and (loop or run_idx == 0):
            if run_idx > 0:
                buf, filt_act, tone = reset_sim()
            run_idx += 1
            gait_phase = 0.0
            for s in range(total_steps):
                if not v.is_running():
                    break
                t0 = time.perf_counter()
                t_cur = s * CONTROL_DT
                vx, vy, relax = _get_cmd(t_cur)
                fvx, fvy, _ = _get_cmd(t_cur + 0.35)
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
                filt_act = 0.85 * raw_full[:JOINT_DOF] + 0.15 * filt_act
                tgt_tone = np.clip(0.98 + 0.56 * raw_full[JOINT_DOF : JOINT_DOF + 7], 0.42, 1.54)
                alpha = np.where(tgt_tone >= tone, 0.48, 0.20)
                tone = tone + alpha * (tgt_tone - tone)
                step_v4_physics(model, data, gears, filt_act, tone, m_scale, torque_scale)

                cmd_spd = float(np.hypot(vx, vy))
                if cmd_spd > 0.15:
                    gait_freq = 1.10 + 0.30 * min(cmd_spd, 3.5)
                    gait_phase = (gait_phase + 2.0 * np.pi * gait_freq * CONTROL_DT) % (2.0 * np.pi)
                    p_sin, p_cos = float(np.sin(gait_phase)), float(np.cos(gait_phase))
                else:
                    p_sin, p_cos = 0.0, 0.0
                buf.append(np.array([p_sin, p_cos, 0, 0, 0, 0, vx, vy, 1.0, 0.0, 0.0, relax, fvx, fvy], dtype=np.float64))

                v.cam.lookat[0] = float(data.qpos[7])
                v.cam.lookat[1] = float(data.qpos[8])
                v.cam.lookat[2] = 0.9
                v.sync()
                pg_now = _quat_rotate_inv(data.qpos[10:14], np.array([0.0, 0.0, -1.0]))
                if (data.qpos[9] < 0.54 * tgt_z) or (-pg_now[2] < 0.82):
                    time.sleep(0.5)
                    break
                dt = time.perf_counter() - t0
                if dt < CONTROL_DT:
                    time.sleep(CONTROL_DT - dt)
            if v.is_running():
                time.sleep(0.6)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate/visualize v4 32-DOF AMP+APA locomotion policy.")
    parser.add_argument("--bin", type=Path, default=PROJECT_ROOT / "runtime_cpp" / "locomotion_policy_weights.bin")
    parser.add_argument("--player", type=int, default=0)
    parser.add_argument("--fatigue", type=float, default=0.1)
    parser.add_argument("--drop-height", type=float, default=0.0)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--loop", action="store_true")
    args = parser.parse_args()
    if args.viewer:
        run_viewer(args.bin, args.player, args.fatigue, args.loop, args.drop_height)
    else:
        diagnose_player(args.bin, args.player, args.fatigue, args.drop_height)


if __name__ == "__main__":
    main()
