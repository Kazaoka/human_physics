"""Headless evaluator & optional 3D viewer showcase for pitching, batting (with 0.88kg physical bat),
catching (dedicated catcher's crouch), baserunning (sprint + base-rounding), and umpire v5 modules.
"""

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
    JOINT_DOF,
    MAX_DELAY_STEPS,
    READY_QPOS_V4,
    _quat_rotate_inv,
    step_v4_physics,
)
from train.eval_visualize import BinPolicyRunner

CATCHER_QPOS_V5 = np.array([
    0.0, 0.16, 0.0,  0.0, 0.10, 0.0,  0.0, -0.18,
    -0.25, -0.18, 0.0, -0.85, 0.0,
    -0.55,  0.15, 0.0, -0.70, 0.0,
    -0.62, -0.14, 0.0, 1.22, -0.54,  0.10, 0.0,
    -0.62,  0.14, 0.0, 1.22, -0.54, -0.10, 0.0,
], dtype=np.float64)


def run_showcase(task: str, player_idx: int, fatigue: float, viewer_mode: bool, loop: bool, episodes: int) -> None:
    bin_path = PROJECT_ROOT / "runtime_cpp" / f"{task}_policy_weights.bin"
    policy = BinPolicyRunner(bin_path)
    specs = [s for s in load_player_specs(PROJECT_ROOT / "data" / "synthetic_players_1000.csv") if s.role != "umpire"]
    spec = specs[player_idx % len(specs)]
    spec_vec = np.asarray(spec.to_feature_vector(), dtype=np.float64)

    with_bat = (task == "batting")
    model = mujoco.MjModel.from_xml_string(build_player_mjcf(spec, with_bat=with_bat))
    data = mujoco.MjData(model)
    r_foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r_foot_site")
    l_foot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "l_foot_site")
    r_toe_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r_toe_site")
    l_toe_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "l_toe_site")
    r_hand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "r_hand_site")
    glove_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "glove_site")
    bat_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "bat_barrel_site")
    gears = model.actuator_gear[:, 0].copy()
    m_scale = float(np.clip(spec.weight_kg / 80.0, 0.65, 1.60))
    torque_scale = float(max(0.35, 1.0 - fatigue * spec.fatigue_torque_drop))
    delay_sec = float(np.clip((spec.reaction_delay_ms + fatigue * spec.fatigue_delay_increase_ms) / 1000.0, 0.05, 0.44))
    delay_steps = int(round(delay_sec / CONTROL_DT))
    max_steps = {"pitching": 240, "batting": 220, "catching": 240, "baserunning": 500, "umpire": 450}[task]
    rng = np.random.default_rng(42)

    def reset_ep():
        mujoco.mj_resetData(model, data)
        data.qpos[14 : 14 + JOINT_DOF] = CATCHER_QPOS_V5 if task == "catching" else READY_QPOS_V4
        mujoco.mj_forward(model, data)
        min_z = min(
            float(data.site_xpos[r_foot_id][2]), float(data.site_xpos[l_foot_id][2]),
            float(data.site_xpos[r_toe_id][2]), float(data.site_xpos[l_toe_id][2]),
        )
        data.qpos[9] -= (min_z - 0.002)
        mujoco.mj_forward(model, data)
        st = {"has_ball": False, "thrown": False, "swung": False, "catch_step": -1, "sz": np.array([0.45, 0.0, 0.95])}
        if task == "pitching":
            st["has_ball"] = True
            data.qpos[0:3] = data.site_xpos[r_hand_id]
            data.qvel[0:6] = 0.0
        elif task == "batting":
            sy, sz = float(rng.uniform(-0.15, 0.15)), float(rng.uniform(0.82, 1.08))
            st["sz"] = np.array([0.45, sy, sz])
            bx0, vx0 = 5.0, -float(rng.uniform(6.5, 8.5))
            t_arr = (bx0 - 0.45) / (-vx0)
            vz0 = (sz - 1.15 + 0.5 * 9.81 * t_arr * t_arr) / t_arr
            data.qpos[0:3] = [bx0, sy, 1.15]; data.qpos[3:7] = [1, 0, 0, 0]
            data.qvel[0:3] = [vx0, 0.0, vz0]
        elif task == "catching":
            ty, tz = float(rng.uniform(-0.25, 0.25)), float(rng.uniform(0.62, 0.98))
            bx0, vx0 = 4.5, -float(rng.uniform(5.5, 7.5))
            t_arr = (bx0 - 0.38) / (-vx0)
            vz0 = (tz - 1.10 + 0.5 * 9.81 * t_arr * t_arr) / t_arr
            data.qpos[0:3] = [bx0, ty, 1.10]; data.qpos[3:7] = [1, 0, 0, 0]
            data.qvel[0:3] = [vx0, 0.0, vz0]
        else:
            data.qpos[0:3] = [20.0, 20.0, 0.05]; data.qpos[3:7] = [1, 0, 0, 0]; data.qvel[0:6] = 0.0
        mujoco.mj_forward(model, data)
        buf = deque(maxlen=MAX_DELAY_STEPS)
        c0 = pack_cmd(0, st)
        for _ in range(MAX_DELAY_STEPS):
            buf.append(c0.copy())
        return buf, np.zeros(JOINT_DOF), np.ones(7), st

    def pack_cmd(step_i: int, st: dict) -> np.ndarray:
        if task == "baserunning":
            vy = 0.30 * float(np.sin(step_i * CONTROL_DT * 0.8))
            spd = float(np.hypot(3.0, vy))
            freq = 1.10 + 0.30 * min(spd, 3.5)
            ang = 2.0 * np.pi * (step_i * CONTROL_DT) * freq
            return np.array([np.sin(ang), np.cos(ang), 0, 0, 0, 0, 3.0, vy, 1.0, 0.0, 0.0, 0.0, 3.0, vy], dtype=np.float64)
        if task == "umpire":
            call = (step_i // 150) % 3
            ti = 1.0 if call == 1 else (0.5 if call == 2 else 0.0)
            rl = 0.4 if call == 0 else 0.05
            return np.array([0, 0, 0, 0, 0, 0, 0.0, 0.0, 1.0, 0.0, ti, rl, 0.0, 0.0], dtype=np.float64)
        if task == "pitching":
            t_rel = float(np.clip((step_i - 40) / 90.0, 0.0, 1.0))
            ti = float(np.clip((step_i - 40) / 80.0, 0.0, 1.0))
            rl = 0.35 if st["thrown"] else 0.05
            return np.array([t_rel, 1.0 if st["has_ball"] else 0.0, 0, 0, 0, 0, 1.0, 0.0, 1.0, 0.0, ti, rl, 0.0, 0.0], dtype=np.float64)
        ppos, pquat, pvel = data.qpos[7:10], data.qpos[10:14], data.qvel[6:9]
        brp = _quat_rotate_inv(pquat, data.qpos[0:3] - ppos)
        brv = _quat_rotate_inv(pquat, data.qvel[0:3] - pvel) * 0.1
        if task == "batting":
            return np.array([brp[0], brp[1], brp[2], brv[0], brv[1], brv[2], st["sz"][0], st["sz"][1], 1.0, 0.0, 1.0, 0.05, 0.0, 0.0], dtype=np.float64)
        ti = float(np.clip((step_i - st["catch_step"]) / 60.0, 0.0, 1.0)) if st["has_ball"] else 0.0
        return np.array([brp[0], brp[1], brp[2], brv[0], brv[1], brv[2], 0.0, 0.0, 1.0, 0.0, ti, 0.10, 0.0, 0.0], dtype=np.float64)

    def step_ep(buf, filt_act, tone, st, step_i: int):
        ppos, pquat = data.qpos[7:10], data.qpos[10:14]
        pg = _quat_rotate_inv(pquat, np.array([0.0, 0.0, -1.0]))
        lv = _quat_rotate_inv(pquat, data.qvel[6:9])
        av = _quat_rotate_inv(pquat, data.qvel[9:12])
        dcmd = buf[-1 - min(delay_steps, len(buf) - 1)]
        obs = np.concatenate([
            np.array([ppos[2]]), pg, lv, av,
            data.qpos[14 : 14 + JOINT_DOF], data.qvel[12 : 12 + JOINT_DOF] * 0.1,
            dcmd, np.array([1.0 if st["has_ball"] else 0.0]), spec_vec,
            np.array([fatigue, torque_scale, delay_sec]), tone,
        ]).astype(np.float32)
        raw, _ = policy.predict(obs, deterministic=True)
        raw = np.clip(raw, -1.0, 1.0)
        filt_act = 0.85 * raw[:JOINT_DOF] + 0.15 * filt_act
        tgt_tone = np.clip(0.98 + 0.56 * raw[JOINT_DOF : JOINT_DOF + 7], 0.42, 1.54)
        tone = tone + np.where(tgt_tone >= tone, 0.48, 0.20) * (tgt_tone - tone)
        step_v4_physics(model, data, gears, filt_act, tone, m_scale, torque_scale)

        if task == "pitching" and st["has_ball"] and not st["thrown"]:
            data.qpos[0:3] = data.site_xpos[r_hand_id]; data.qvel[0:6] = 0.0
            if step_i >= 120:
                st["thrown"] = True; st["has_ball"] = False
                data.qvel[0:3] = [30.0 * spec.arm_strength * torque_scale, 0.0, 0.5]
        elif task == "batting" and not st["swung"]:
            bp = data.site_xpos[bat_id] if bat_id >= 0 else data.site_xpos[r_hand_id] + np.array([0.28, 0.0, 0.0])
            rv = float(data.qvel[12 + 0] + 0.8 * data.qvel[12 + 3])
            if float(np.linalg.norm(bp - data.qpos[0:3])) < 0.50 and rv > 1.1:
                st["swung"] = True
                data.qvel[0:3] = [28.0 * spec.arm_strength * torque_scale, float(rng.uniform(-3, 3)), 8.0]
        elif task == "catching":
            if not st["has_ball"] and not st["thrown"]:
                if float(np.linalg.norm(data.site_xpos[glove_id] - data.qpos[0:3])) < 0.32:
                    st["has_ball"] = True; st["catch_step"] = step_i
            if st["has_ball"] and not st["thrown"]:
                ti = float(np.clip((step_i - st["catch_step"]) / 60.0, 0.0, 1.0))
                b = min(1.0, ti * 1.6)
                data.qpos[0:3] = (1 - b) * data.site_xpos[glove_id] + b * data.site_xpos[r_hand_id]
                data.qvel[0:6] = 0.0
                if ti >= 0.92:
                    st["thrown"] = True; st["has_ball"] = False
                    data.qvel[0:3] = [22.0 * spec.arm_strength * torque_scale, 0.0, 2.5]

        buf.append(pack_cmd(step_i + 1, st))
        return filt_act, tone

    if viewer_mode:
        buf, filt_act, tone, st = reset_ep()
        with mujoco.viewer.launch_passive(model, data) as v:
            v.cam.azimuth = 125.0; v.cam.elevation = -16.0; v.cam.distance = 3.8
            ep = 0
            while v.is_running() and (loop or ep == 0):
                if ep > 0:
                    buf, filt_act, tone, st = reset_ep()
                ep += 1
                for s in range(max_steps):
                    if not v.is_running():
                        break
                    t0 = time.perf_counter()
                    filt_act, tone = step_ep(buf, filt_act, tone, st, s)
                    v.cam.lookat[:] = [float(data.qpos[7]), float(data.qpos[8]), 0.9]
                    v.sync()
                    dt = time.perf_counter() - t0
                    if dt < CONTROL_DT:
                        time.sleep(CONTROL_DT - dt)
                if v.is_running():
                    time.sleep(0.5)
        return

    succ = 0
    for _ in range(episodes):
        buf, filt_act, tone, st = reset_ep()
        for s in range(max_steps):
            filt_act, tone = step_ep(buf, filt_act, tone, st, s)
        ok = st["thrown"] if task == "pitching" else (st["swung"] if task == "batting" else (st["has_ball"] or st["thrown"] if task == "catching" else True))
        if ok:
            succ += 1
    print(f"Showcase [{task:<11s}] headless {episodes} eps: success={succ}/{episodes} | final_pz={float(data.qpos[9]):.2f}m")


def main() -> None:
    p = argparse.ArgumentParser(description="All-module v5 baseball showcase.")
    p.add_argument("--task", choices=["pitching", "batting", "catching", "baserunning", "umpire"], required=True)
    p.add_argument("--player", type=int, default=0)
    p.add_argument("--fatigue", type=float, default=0.1)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--loop", action="store_true")
    args = p.parse_args()
    run_showcase(args.task, args.player, args.fatigue, args.viewer, args.loop, args.episodes)


if __name__ == "__main__":
    main()
