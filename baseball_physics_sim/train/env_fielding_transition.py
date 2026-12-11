"""Gymnasium environment for contextual fielding transitions:
Ready stance -> Ball tracking -> Glove catch -> Runner glance -> Throw windup -> Throw or Cancel.

Observation space (84 floats, matches runtime_cpp/policy_inference.h):
  [0:1]   pelvis height z
  [1:4]   projected gravity in pelvis local frame
  [4:7]   pelvis linear velocity in pelvis local frame
  [7:10]  pelvis angular velocity in pelvis local frame
  [10:31] 21 joint positions (rad)
  [31:52] 21 joint velocities (rad/s) * 0.1
  [52:55] delayed ball relative pos in pelvis local frame
  [55:58] delayed ball relative vel in pelvis local frame * 0.1
  [58:60] delayed target relative xy in pelvis local frame
  [60:62] delayed gaze target dir xy in pelvis local frame
  [62:63] delayed throw_intent (0.0 .. 1.0)
  [63:64] delayed relax_level (0.0 .. 1.0)
  [64:65] has_ball flag (0.0 or 1.0)
  [65:81] 16-dim normalized PlayerSpec feature vector
  [81:82] current fatigue_level (0.0 .. 1.0)
  [82:83] effective torque scale after fatigue
  [83:84] effective reaction delay (seconds)

Action space (21 floats in [-1, 1]):
  Normalized joint motor commands scaled by player strength and fatigue.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from models.model_builder import PlayerSpec, build_player_mjcf, load_player_specs


OBS_DIM = 115
ACT_DIM = 32
CONTROL_DT = 0.01       # 100 Hz policy control rate
PHYSICS_SUBSTEPS = 2    # 200 Hz MuJoCo physics (timestep=0.005s)
MAX_DELAY_STEPS = 45    # Up to 450 ms delay buffer at 100 Hz
ACT_EMA_ALPHA = 0.85    # Light muscle low-pass EMA smoothing

# Athletic fielding ready stance (32 joint target defaults in rad)
READY_QPOS = np.array([
    0.0, 0.03, 0.0,
    0.0, 0.02, 0.0,
    0.0, 0.0,
    -0.18, -0.12, 0.0, -0.58, 0.0,
    -0.18,  0.12, 0.0, -0.58, 0.0,
    -0.22, -0.07, 0.0, 0.42, -0.20,  0.07, 0.0,
    -0.22,  0.07, 0.0, 0.42, -0.20, -0.07, 0.0,
], dtype=np.float64)

JOINT_KP = np.array([
    115, 155, 115,
    95, 120, 95,
    24, 24,
    50, 45, 32, 38, 18,
    50, 45, 32, 38, 18,
    205, 135, 75, 185, 135, 85, 75,
    205, 135, 75, 185, 135, 85, 75,
], dtype=np.float64)

JOINT_KD = np.array([
    12, 16, 12,
    10, 12.5, 10,
    3.0, 3.0,
    5.0, 4.5, 3.2, 3.8, 1.8,
    5.0, 4.5, 3.2, 3.8, 1.8,
    20, 13.5, 7.5, 18, 13.5, 8.5, 6.5,
    20, 13.5, 7.5, 18, 13.5, 8.5, 6.5,
], dtype=np.float64)

ACTION_ANGLE_SCALE = np.array([
    0.55, 0.42, 0.35,
    0.55, 0.38, 0.30,
    1.00, 0.45,
    1.35, 0.95, 0.85, 1.10, 0.85,
    1.35, 0.95, 0.85, 1.10, 0.85,
    0.90, 0.42, 0.35, 1.00, 0.55, 0.32, 0.50,
    0.90, 0.42, 0.35, 1.00, 0.55, 0.32, 0.50,
], dtype=np.float64)


def _quat_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector v from world frame into body local frame given MuJoCo quat [w,x,y,z]."""
    w, x, y, z = q
    # Conjugate quaternion [w, -x, -y, -z]
    qv = np.array([-x, -y, -z], dtype=np.float64)
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


class FieldingTransitionEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        players_csv: Path | str | None = None,
        pool_size: int = 32,
        max_episode_steps: int = 500,
        render_mode: str | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if players_csv is None:
            players_csv = (
                Path(__file__).resolve().parent.parent / "data" / "synthetic_players_1000.csv"
            )
        all_specs = load_player_specs(Path(players_csv))
        # Prefer fielders (infielder / outfielder / pitcher / catcher) for fielding module
        fielder_specs = [s for s in all_specs if s.role != "umpire"]
        self._rng = np.random.default_rng(seed)

        # Build a cached pool of MuJoCo models to avoid XML recompilation every reset
        pool_size = min(pool_size, len(fielder_specs))
        chosen_idx = self._rng.choice(len(fielder_specs), size=pool_size, replace=False)
        self._spec_pool: list[PlayerSpec] = [fielder_specs[int(i)] for i in chosen_idx]
        self._model_pool: list[mujoco.MjModel] = [
            mujoco.MjModel.from_xml_string(build_player_mjcf(s)) for s in self._spec_pool
        ]

        self.max_episode_steps = max_episode_steps
        self.render_mode = render_mode

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(ACT_DIM + 7,), dtype=np.float32
        )
        self._muscle_tone = np.ones(7, dtype=np.float64)
        self._joint_to_tone = np.array([
            0, 0, 0, 0, 0, 0, 0, 0,
            1, 1, 1, 1, 1,
            2, 2, 2, 2, 2,
            3, 3, 3, 3, 4, 4, 4,
            5, 5, 5, 5, 6, 6, 6,
        ], dtype=np.int32)
        self._joint_vmax = np.array([
            18.0, 18.0, 18.0, 18.0, 18.0, 18.0, 22.0, 22.0,
            26.0, 24.0, 26.0, 28.0, 32.0,
            26.0, 24.0, 26.0, 28.0, 32.0,
            24.0, 20.0, 20.0, 28.0, 26.0, 22.0, 26.0,
            24.0, 20.0, 20.0, 28.0, 26.0, 22.0, 26.0,
        ], dtype=np.float64)

        # Runtime episode state
        self._spec: PlayerSpec = self._spec_pool[0]
        self.model: mujoco.MjModel = self._model_pool[0]
        self.data: mujoco.MjData = mujoco.MjData(self.model)
        self._init_ids()

        self._step_count = 0
        self._fatigue = 0.0
        self._has_ball = False
        self._ball_thrown = False
        self._catch_step = -1
        self._cancel_throw = False
        self._target_xy = np.zeros(2, dtype=np.float64)
        self._throw_target_xy = np.array([12.0, 0.0], dtype=np.float64)
        self._gaze_dir_xy = np.array([1.0, 0.0], dtype=np.float64)
        self._throw_intent = 0.0
        self._relax_level = 0.2
        self._prev_action = np.zeros(ACT_DIM, dtype=np.float64)
        self._muscle_tone = np.ones(7, dtype=np.float64)
        self._cmd_buffer: deque[np.ndarray] = deque(maxlen=MAX_DELAY_STEPS)
        self._spec_vec = np.array(self._spec.to_feature_vector(), dtype=np.float64)

    def _init_ids(self) -> None:
        self._glove_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "glove_site")
        self._r_hand_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "r_hand_site")
        self._gaze_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gaze_site")
        self._ball_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ball_site")
        self._target_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "target_marker")
        self._r_foot_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "r_foot_site")
        self._l_foot_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "l_foot_site")
        self._actuator_gears = self.model.actuator_gear[:, 0].copy()

    def _effective_torque_scale(self) -> float:
        return float(max(0.35, 1.0 - self._fatigue * self._spec.fatigue_torque_drop))

    def _effective_delay_sec(self) -> float:
        ms = self._spec.reaction_delay_ms + self._fatigue * self._spec.fatigue_delay_increase_ms
        return float(np.clip(ms / 1000.0, 0.05, (MAX_DELAY_STEPS - 1) * CONTROL_DT))

    def _pack_raw_command(self) -> np.ndarray:
        """Compute instantaneous (undelayed) external perception & tactical command (12 floats)."""
        pelvis_pos = self.data.qpos[7:10]
        pelvis_quat = self.data.qpos[10:14]
        pelvis_vel = self.data.qvel[6:9]

        ball_pos = self.data.qpos[0:3]
        ball_vel = self.data.qvel[0:3]

        ball_rel_pos = _quat_rotate_inv(pelvis_quat, ball_pos - pelvis_pos)
        ball_rel_vel = _quat_rotate_inv(pelvis_quat, ball_vel - pelvis_vel) * 0.1

        target_world = np.array([self._target_xy[0], self._target_xy[1], pelvis_pos[2]])
        target_rel = _quat_rotate_inv(pelvis_quat, target_world - pelvis_pos)[:2]

        gaze_world = np.array([self._gaze_dir_xy[0], self._gaze_dir_xy[1], 0.0])
        gaze_local = _quat_rotate_inv(pelvis_quat, gaze_world)[:2]
        g_norm = np.linalg.norm(gaze_local)
        if g_norm > 1e-6:
            gaze_local = gaze_local / g_norm

        pred_tx = float(np.clip(target_rel[0] + (ball_rel_vel[0] * 10.0) * 0.35, -10.0, 10.0))
        pred_ty = float(np.clip(target_rel[1] + (ball_rel_vel[1] * 10.0) * 0.35, -10.0, 10.0))
        return np.array(
            [
                ball_rel_pos[0], ball_rel_pos[1], ball_rel_pos[2],
                ball_rel_vel[0], ball_rel_vel[1], ball_rel_vel[2],
                np.clip(target_rel[0], -10.0, 10.0), np.clip(target_rel[1], -10.0, 10.0),
                gaze_local[0], gaze_local[1],
                self._throw_intent,
                self._relax_level,
                pred_tx, pred_ty,
            ],
            dtype=np.float64,
        )

    def _update_tactical_ai(self) -> None:
        """High-level 10-20 Hz tactical commander driving continuous fielding transitions."""
        if not self._has_ball:
            # Phase 1: Track incoming grounder / line drive
            ball_pos = self.data.qpos[0:3]
            self._target_xy = ball_pos[:2].copy()
            d_xy = ball_pos[:2] - self.data.qpos[7:9]
            norm = np.linalg.norm(d_xy)
            if norm > 1e-4:
                self._gaze_dir_xy = d_xy / norm
            self._throw_intent = 0.0
            self._relax_level = 0.1
            return

        elapsed_after_catch = self._step_count - self._catch_step
        if elapsed_after_catch < 35:
            # Phase 2: Glance at runner / base before committing to throw
            runner_dir = np.array([0.3, 0.95], dtype=np.float64)
            self._gaze_dir_xy = runner_dir / np.linalg.norm(runner_dir)
            self._throw_intent = float(np.clip(elapsed_after_catch / 60.0, 0.0, 0.5))
            self._relax_level = 0.15
        elif elapsed_after_catch < 80:
            # Phase 3: Windup toward throw target, or begin cancel
            d_throw = self._throw_target_xy - self.data.qpos[7:9]
            self._gaze_dir_xy = d_throw / max(np.linalg.norm(d_throw), 1e-4)
            self._target_xy = self.data.qpos[7:9].copy()
            if self._cancel_throw:
                # Smoothly cancel throw intent back to 0.0 (pump fake / hold runner)
                t = (elapsed_after_catch - 35) / 45.0
                self._throw_intent = float(max(0.0, 0.55 * (1.0 - t)))
                self._relax_level = float(0.2 + 0.5 * t)
            else:
                t = (elapsed_after_catch - 35) / 45.0
                self._throw_intent = float(np.clip(0.5 + 0.5 * t, 0.0, 1.0))
                self._relax_level = 0.05
        else:
            # Phase 4: Post-throw follow-through / relax
            self._throw_intent = 0.0 if self._cancel_throw else 1.0
            self._relax_level = 0.65 if self._cancel_throw else 0.35

    def _get_obs(self) -> np.ndarray:
        pelvis_pos = self.data.qpos[7:10]
        pelvis_quat = self.data.qpos[10:14]
        pelvis_linvel = _quat_rotate_inv(pelvis_quat, self.data.qvel[6:9])
        pelvis_angvel = _quat_rotate_inv(pelvis_quat, self.data.qvel[9:12])
        proj_gravity = _quat_rotate_inv(pelvis_quat, np.array([0.0, 0.0, -1.0]))

        joint_qpos = self.data.qpos[14 : 14 + ACT_DIM]
        joint_qvel = self.data.qvel[12 : 12 + ACT_DIM] * 0.1

        delay_steps = int(round(self._effective_delay_sec() / CONTROL_DT))
        delay_steps = min(delay_steps, len(self._cmd_buffer) - 1)
        delayed_cmd = self._cmd_buffer[-1 - delay_steps]

        obs = np.concatenate(
            [
                np.array([pelvis_pos[2]], dtype=np.float64),
                proj_gravity,
                pelvis_linvel,
                pelvis_angvel,
                joint_qpos,
                joint_qvel,
                delayed_cmd,
                np.array([1.0 if self._has_ball else 0.0], dtype=np.float64),
                self._spec_vec,
                np.array(
                    [
                        self._fatigue,
                        self._effective_torque_scale(),
                        self._effective_delay_sec(),
                    ],
                    dtype=np.float64,
                ),
                self._muscle_tone,
            ]
        )
        return obs.astype(np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if options and "pool_index" in options:
            idx = int(options["pool_index"]) % len(self._spec_pool)
        else:
            idx = int(self._rng.integers(0, len(self._spec_pool)))
        new_model = self._model_pool[idx]
        self._spec = self._spec_pool[idx]
        self._spec_vec = np.array(self._spec.to_feature_vector(), dtype=np.float64)
        if new_model is not self.model:
            self.model = new_model
            self.data = mujoco.MjData(self.model)
            self._init_ids()

        mujoco.mj_resetData(self.model, self.data)

        # Athletic fielding ready stance (slight hip/knee flexion, glove forward)
        self.data.qpos[14 : 14 + ACT_DIM] = READY_QPOS + self._rng.uniform(-0.02, 0.02, size=ACT_DIM)
        mujoco.mj_forward(self.model, self.data)
        # Snap pelvis height so lowest foot sole sits cleanly on ground (z = 0.002m)
        min_foot_z = min(
            float(self.data.site_xpos[self._r_foot_site_id][2]),
            float(self.data.site_xpos[self._l_foot_site_id][2]),
        )
        self.data.qpos[9] -= (min_foot_z - 0.002)

        # Spawn incoming ball on exact ballistic arc arriving in fielder's reachable glove zone
        ball_x = float(self._rng.uniform(2.6, 3.8))
        ball_y = float(self._rng.uniform(-0.55, 0.55))
        ball_z = 0.85
        vx0 = -float(self._rng.uniform(2.2, 3.0))
        t_arr = (ball_x - 0.35) / (-vx0)
        target_y = float(self._rng.uniform(-0.42, 0.42))
        target_z = float(self._rng.uniform(0.68, 1.15))
        vy0 = (target_y - ball_y) / t_arr
        vz0 = (target_z - ball_z + 0.5 * 9.81 * t_arr * t_arr) / t_arr
        self.data.qpos[0:3] = [ball_x, ball_y, ball_z]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[0:3] = [vx0, vy0, vz0]

        self._step_count = 0
        if options and "fatigue" in options:
            self._fatigue = float(np.clip(options["fatigue"], 0.0, 1.0))
        else:
            self._fatigue = float(self._rng.uniform(0.0, 0.75))
        self._has_ball = False
        self._ball_thrown = False
        self._catch_step = -1
        self._cancel_throw = bool(
            options["cancel_throw"] if (options and "cancel_throw" in options) else (self._rng.random() < 0.35)
        )
        self._prev_action = np.zeros(ACT_DIM, dtype=np.float64)
        self._muscle_tone = np.ones(7, dtype=np.float64)
        self._throw_target_xy = np.array(
            [float(self._rng.uniform(8.0, 18.0)), float(self._rng.uniform(-6.0, 6.0))],
            dtype=np.float64,
        )

        mujoco.mj_forward(self.model, self.data)
        self._update_tactical_ai()

        # Pre-fill delay buffer with initial command
        self._cmd_buffer.clear()
        init_cmd = self._pack_raw_command()
        for _ in range(MAX_DELAY_STEPS):
            self._cmd_buffer.append(init_cmd.copy())

        return self._get_obs(), {"player_id": self._spec.player_id, "fatigue": self._fatigue}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        full_act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        raw_act = full_act[:ACT_DIM]
        act = 0.85 * raw_act + 0.15 * self._prev_action
        if full_act.shape[0] >= ACT_DIM + 7:
            tgt_tone = np.clip(0.98 + 0.56 * full_act[ACT_DIM:ACT_DIM + 7], 0.42, 1.54)
            alpha = np.where(tgt_tone >= self._muscle_tone, 0.48, 0.20)
            self._muscle_tone = self._muscle_tone + alpha * (tgt_tone - self._muscle_tone)
        torque_scale = self._effective_torque_scale()
        m_scale = float(np.clip(self._spec.weight_kg / 80.0, 0.65, 1.60))
        q_target = READY_QPOS + act * ACTION_ANGLE_SCALE
        j_tone = self._muscle_tone[self._joint_to_tone]

        # 200 Hz physics substeps with variable-impedance PD + biarticular coupling + Hill Force-Velocity
        for _ in range(PHYSICS_SUBSTEPS):
            q_cur = self.data.qpos[14 : 14 + ACT_DIM]
            qd_cur = self.data.qvel[12 : 12 + ACT_DIM]
            tau_des = (JOINT_KP * m_scale * j_tone) * (q_target - q_cur) - (JOINT_KD * m_scale * np.sqrt(j_tone)) * qd_cur
            for b, hk_g, at_g in ((18, 3, 4), (25, 5, 6)):
                t_hk, t_at = self._muscle_tone[hk_g], self._muscle_tone[at_g]
                dq_h = q_cur[b] - READY_QPOS[b]
                dq_k = q_cur[b + 3] - READY_QPOS[b + 3]
                dq_a = q_cur[b + 4] - READY_QPOS[b + 4]
                tau_ham = (20.0 * m_scale * t_hk) * (dq_h - dq_k) + (1.8 * m_scale * np.sqrt(t_hk)) * (qd_cur[b] - qd_cur[b + 3])
                tau_des[b] -= tau_ham
                tau_des[b + 3] += tau_ham
                tau_gas = (16.0 * m_scale * t_at) * (dq_k + dq_a) + (1.5 * m_scale * np.sqrt(t_at)) * (qd_cur[b + 3] + qd_cur[b + 4])
                tau_des[b + 3] -= tau_gas
                tau_des[b + 4] -= tau_gas
            sv = np.where(tau_des >= 0.0, qd_cur, -qd_cur) / self._joint_vmax
            fv_c = np.maximum(0.25, (1.0 - np.minimum(sv, 0.90)) / (1.0 + 1.2 * np.minimum(sv, 0.90)))
            ev = np.minimum(-sv, 2.0)
            fv_e = 1.0 + 0.35 * (ev / (0.25 + ev))
            max_ctrl = torque_scale * np.where(sv >= 0.0, fv_c, fv_e)
            ctrl_norm = np.clip(tau_des / self._actuator_gears, -max_ctrl, max_ctrl)
            self.data.ctrl[:] = ctrl_norm
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1

        # Update fatigue from mechanical work & recovery when relaxed
        joint_qvel = self.data.qvel[12 : 12 + ACT_DIM]
        mech_effort = float(np.mean(np.abs(act * joint_qvel))) * 0.0025
        fatigue_gain = mech_effort * self._spec.fatigue_rate / self._spec.stamina_capacity
        fatigue_rec = 0.0008 * self._relax_level * self._spec.fatigue_recovery_rate
        self._fatigue = float(np.clip(self._fatigue + fatigue_gain - fatigue_rec, 0.0, 1.0))

        # Check glove catch / ball attachment / throw release
        glove_pos = self.data.site_xpos[self._glove_site_id]
        r_hand_pos = self.data.site_xpos[self._r_hand_site_id]
        ball_pos = self.data.qpos[0:3]

        catch_bonus = 0.0
        throw_bonus = 0.0

        if not self._has_ball and not self._ball_thrown:
            dist_glove_ball = float(np.linalg.norm(glove_pos - ball_pos))
            catch_radius = 0.30 * (0.9 + 0.15 * self._spec.grip_strength)
            if dist_glove_ball < catch_radius:
                self._has_ball = True
                self._catch_step = self._step_count
                catch_bonus = 8.0

        if self._has_ball and not self._ball_thrown:
            # Transfer ball from glove to throwing hand as throw_intent rises
            blend = float(np.clip(self._throw_intent * 1.6, 0.0, 1.0))
            hold_pos = (1.0 - blend) * glove_pos + blend * r_hand_pos
            self.data.qpos[0:3] = hold_pos
            self.data.qvel[0:6] = 0.0

            # Release ball when throw_intent >= 0.92 and not cancelled
            if (not self._cancel_throw) and self._throw_intent >= 0.92:
                self._ball_thrown = True
                self._has_ball = False
                d_throw = self._throw_target_xy - r_hand_pos[:2]
                d_norm = max(float(np.linalg.norm(d_throw)), 1e-4)
                throw_speed = 18.0 * self._spec.arm_strength * torque_scale
                self.data.qvel[0:3] = [
                    (d_throw[0] / d_norm) * throw_speed,
                    (d_throw[1] / d_norm) * throw_speed,
                    3.2,
                ]
                throw_bonus = 6.0

        # Update high-level command at 20 Hz (every 5 control steps)
        if self._step_count % 5 == 0:
            self._update_tactical_ai()
        self._cmd_buffer.append(self._pack_raw_command())

        # Compute reward
        pelvis_z = float(self.data.qpos[9])
        pelvis_quat = self.data.qpos[10:14]
        up_vec = _quat_rotate_inv(pelvis_quat, np.array([0.0, 0.0, 1.0]))
        upright_reward = float(np.clip(up_vec[2], 0.0, 1.0)) ** 2
        target_z = 0.84 * (self._spec.height_m / 1.80) * self._spec.leg_length_ratio
        height_reward = float(np.exp(-6.0 * ((pelvis_z - target_z) ** 2)))
        alive_bonus = 0.5

        # Distance & velocity tracking toward ball (before catch) or holding steady (after catch)
        if not self._has_ball and not self._ball_thrown:
            to_ball_xy = ball_pos[:2] - self.data.qpos[7:9]
            dist_xy = float(np.linalg.norm(to_ball_xy))
            track_reward = float(np.exp(-0.5 * dist_xy))
            if dist_xy > 0.15:
                vel_toward = float(np.dot(self.data.qvel[6:8], to_ball_xy / dist_xy))
                vel_reward = 0.35 * float(np.clip(vel_toward, -1.0, 3.0))
            else:
                vel_reward = 0.3
            glove_reach = float(np.exp(-1.5 * np.linalg.norm(glove_pos - ball_pos)))
        else:
            track_reward = 0.7
            vel_reward = 0.25 * float(np.exp(-0.5 * np.linalg.norm(self.data.qvel[6:8])))
            glove_reach = 0.2

        # Gaze alignment reward (neck_yaw + pelvis heading toward gaze_dir_xy)
        gaze_mat = self.data.site_xmat[self._gaze_site_id].reshape(3, 3)
        head_fwd_xy = gaze_mat[:2, 0]
        h_norm = max(float(np.linalg.norm(head_fwd_xy)), 1e-6)
        gaze_align = float(np.dot(head_fwd_xy / h_norm, self._gaze_dir_xy))
        gaze_reward = 0.4 * max(0.0, gaze_align)

        # Energy & action smoothness penalties (stronger when relax_level is high)
        energy_weight = 0.02 + 0.08 * self._relax_level
        energy_penalty = energy_weight * float(np.mean(act ** 2))
        smooth_penalty = 0.03 * float(np.mean((act - self._prev_action) ** 2))
        self._prev_action = act.copy()

        reward = (
            alive_bonus
            + 1.0 * upright_reward
            + 0.8 * height_reward
            + 1.0 * track_reward
            + vel_reward
            + 0.8 * glove_reach
            + gaze_reward
            + catch_bonus
            + throw_bonus
            - energy_penalty
            - smooth_penalty
        )

        # Terminate if fallen or unstable
        fallen = pelvis_z < 0.45 or not np.all(np.isfinite(self.data.qpos))
        if fallen:
            reward -= 5.0
        truncated = self._step_count >= self.max_episode_steps

        info = {
            "player_id": self._spec.player_id,
            "fatigue": self._fatigue,
            "has_ball": self._has_ball,
            "ball_thrown": self._ball_thrown,
            "throw_intent": self._throw_intent,
            "cancel_throw": self._cancel_throw,
        }
        return self._get_obs(), float(reward), bool(fallen), bool(truncated), info
