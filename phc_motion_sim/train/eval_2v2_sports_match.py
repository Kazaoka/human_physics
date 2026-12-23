"""Phase 5+: Full 5-Layer 2v2 Pure-Physics Team Sports Match (4 x 33-DOF = 132 Active Joints!).

Complete realization of the 5-layer cognitive & motor sports AI hierarchy on 100% pure MuJoCo physics:
  - Layer 5 (MatchRuleEngine): Full 2-ended pitch (Blue Goal X=-8.0m, Red Goal X=+8.0m), live scoreboard
    (Blue vs Red), live possession tracking, sideline out-of-bounds, and automatic kickoff reset.
  - Layer 4 (Dual-Team TacticsEngine): BOTH teams dynamically coordinate 2 distinct athletes with 0.35s
    role-switch hysteresis:
      * Blue Team: B1 (Petite Agile 1.60m/55kg/0.80x) + B2 (Tall Athletic 1.92m/80kg/1.00x)
      * Red Team:  R1 (Heavy Power 1.85m/98kg/1.25x)  + R2 (Standard Wing 1.78m/74kg/1.00x)
      * Attacking team assigns BALL_STRIKER + OPEN_SPACE_SUPPORT_WING.
      * Defending team assigns BALL_PRESSER + GOAL_LINE_SWEEPER.
  - Layer 3 (PlayerRoleController): Body-aware trajectory prediction & behind-ball strike alignment
    so physical foot/body impact drives the real rolling ball toward the opponent's goal.
  - Layer 2 (AthleticMotionPlanner): Forward-corridor avoidance around field cones and other players.
  - Layer 1 (Pure-Physics AMP Muscles): Drives all 132 active joints simultaneously via MuJoCo
    implicitfast <position> actuators + 35ms muscle activation filter (ZERO mocap tracing, ZERO cheating!).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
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
from eval_getup_recovery import infer_getw, load_getw


OBSTACLES = [
    (0.0,  2.4, 0.20),
    (0.0, -2.4, 0.20),
]
GOAL_X = 7.6
GOAL_HALF_W = 2.4
SIDELINE_Y = 4.5


def _prefix_block(block: str, prefix: str, torso_rgba: str) -> str:
    out = re.sub(r'(name|joint)="([^"]+)"', rf'\1="{prefix}\2"', block)
    if torso_rgba:
        out = out.replace('material="torso_mat"', f'rgba="{torso_rgba}"')
    return out


def build_2v2_match_xml(base_xml_path: Path) -> str:
    """Build a 4-player (2v2 = 132 active DOF) MuJoCo match pitch with two goals & real ball."""
    xml = base_xml_path.read_text(encoding="utf-8")
    b0 = xml.index('<body name="pelvis"')
    b1 = xml.index('</worldbody>')
    human_body = xml[b0:b1]

    a0 = xml.index('<actuator>')
    a1 = xml.index('</actuator>') + len('</actuator>')
    act_inner = xml[a0 + len('<actuator>'): xml.index('</actuator>')]

    b1_body = _prefix_block(human_body, "b1_", "0.14 0.42 0.90 1")  # Blue 1 (Petite Agile)
    b2_body = _prefix_block(human_body, "b2_", "0.10 0.68 0.82 1")  # Blue 2 (Tall Athletic)
    r1_body = _prefix_block(human_body, "r1_", "0.86 0.16 0.18 1")  # Red 1  (Heavy Power)
    r2_body = _prefix_block(human_body, "r2_", "0.94 0.44 0.14 1")  # Red 2  (Standard Wing)

    b1_act = _prefix_block(act_inner, "b1_", "")
    b2_act = _prefix_block(act_inner, "b2_", "")
    r1_act = _prefix_block(act_inner, "r1_", "")
    r2_act = _prefix_block(act_inner, "r2_", "")

    obs_xml = "\n".join(
        f'    <body name="obs_{i}" pos="{ox:.2f} {oy:.2f} 0.30">'
        f'<geom name="obs_geom_{i}" type="cylinder" size="{r:.2f} 0.30" rgba="0.88 0.68 0.14 0.90"/></body>'
        for i, (ox, oy, r) in enumerate(OBSTACLES)
    )
    arena_extras = f"""
{obs_xml}
    <!-- Red Goal (Blue attacks +X) -->
    <body name="r_post_l" pos="{GOAL_X:.1f}  {GOAL_HALF_W:.1f} 0.9"><geom name="rp_l" type="cylinder" size="0.07 0.9" rgba="0.95 0.25 0.25 1"/></body>
    <body name="r_post_r" pos="{GOAL_X:.1f} -{GOAL_HALF_W:.1f} 0.9"><geom name="rp_r" type="cylinder" size="0.07 0.9" rgba="0.95 0.25 0.25 1"/></body>
    <body name="r_gline"  pos="{GOAL_X:.1f} 0 0.005"><geom name="rgl" type="box" size="0.05 {GOAL_HALF_W:.1f} 0.004" contype="0" conaffinity="0" rgba="0.95 0.25 0.25 0.65"/></body>

    <!-- Blue Goal (Red attacks -X) -->
    <body name="b_post_l" pos="-{GOAL_X:.1f}  {GOAL_HALF_W:.1f} 0.9"><geom name="bp_l" type="cylinder" size="0.07 0.9" rgba="0.20 0.50 0.95 1"/></body>
    <body name="b_post_r" pos="-{GOAL_X:.1f} -{GOAL_HALF_W:.1f} 0.9"><geom name="bp_r" type="cylinder" size="0.07 0.9" rgba="0.20 0.50 0.95 1"/></body>
    <body name="b_gline"  pos="-{GOAL_X:.1f} 0 0.005"><geom name="bgl" type="box" size="0.05 {GOAL_HALF_W:.1f} 0.004" contype="0" conaffinity="0" rgba="0.20 0.50 0.95 0.65"/></body>

    <!-- Center Line & Indoor Futsal Physical Side-Boards + 45-deg Angled Corner Boards (zero dead corners!) -->
    <body name="midline"  pos="0 0 0.004"><geom name="ml" type="box" size="0.04 {SIDELINE_Y:.1f} 0.003" contype="0" conaffinity="0" rgba="0.9 0.9 0.9 0.35"/></body>
    <body name="board_n"  pos="0  {SIDELINE_Y:.1f} 0.16"><geom name="bn" type="box" size="{GOAL_X - 1.2:.1f} 0.06 0.16" rgba="0.28 0.32 0.38 0.85"/></body>
    <body name="board_s"  pos="0 -{SIDELINE_Y:.1f} 0.16"><geom name="bs" type="box" size="{GOAL_X - 1.2:.1f} 0.06 0.16" rgba="0.28 0.32 0.38 0.85"/></body>
    <body name="corner_ne" pos=" {GOAL_X - 0.4:.2f}  3.45 0.16" euler="0 0 -45"><geom name="cne" type="box" size="1.55 0.06 0.16" rgba="0.32 0.38 0.46 0.85"/></body>
    <body name="corner_se" pos=" {GOAL_X - 0.4:.2f} -3.45 0.16" euler="0 0  45"><geom name="cse" type="box" size="1.55 0.06 0.16" rgba="0.32 0.38 0.46 0.85"/></body>
    <body name="corner_nw" pos="-{GOAL_X - 0.4:.2f}  3.45 0.16" euler="0 0  45"><geom name="cnw" type="box" size="1.55 0.06 0.16" rgba="0.32 0.38 0.46 0.85"/></body>
    <body name="corner_sw" pos="-{GOAL_X - 0.4:.2f} -3.45 0.16" euler="0 0 -45"><geom name="csw" type="box" size="1.55 0.06 0.16" rgba="0.32 0.38 0.46 0.85"/></body>

    <!-- Real Physical Match Ball (freejoint sphere) -->
    <body name="match_ball" pos="0.0 0.0 0.13">
      <freejoint name="ball_root"/>
      <geom name="ball_geom" type="sphere" size="0.12" mass="0.42" friction="0.38 0.014 0.004" solref="0.014 0.55" rgba="0.98 0.85 0.08 1"/>
    </body>
"""
    new_xml = (
        xml[:b0]
        + b1_body + "\n    " + b2_body + "\n    " + r1_body + "\n    " + r2_body + arena_extras
        + "\n  </worldbody>" + xml[b1 + len('</worldbody>'):a0]
        + "<actuator>\n" + b1_act + "\n" + b2_act + "\n" + r1_act + "\n" + r2_act + "\n  </actuator>" + xml[a1:]
    )
    return new_xml


class MatchAthlete2v2:
    def __init__(self, model: mujoco.MjModel, prefix: str, idx: int, team: str, hs: float, ms: float, ss: float) -> None:
        self.prefix, self.team = prefix, team
        self.hs, self.ms, self.ss = hs, ms, ss
        stw = np.clip(ss / max(ms, 0.5), 0.7, 1.4)
        self.v_max = float(2.50 * hs * (0.85 + 0.15 * stw))

        root_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}root")
        self.qpos_adr = int(model.jnt_qposadr[root_jnt])
        self.qvel_adr = int(model.jnt_dofadr[root_jnt])
        self.site_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}{s}") for s in KEYPOINT_SITES]
        self.act_start = idx * ACT_DIM
        self.pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}pelvis")
        self.bodies = [b for b in range(1, model.nbody) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(prefix)]
        self.geoms = [g for g in range(1, model.ngeom) if model.geom_bodyid[g] in self.bodies]
        self.max_f = np.ones(ACT_DIM, dtype=np.float64)

    def apply_morphology(self, model: mujoco.MjModel, base: dict[str, np.ndarray]) -> None:
        hs, ms, ss = self.hs, self.ms, self.ss
        for b in self.bodies:
            if b != self.pelvis_id:
                model.body_pos[b] = base["body_pos"][b] * hs
            model.body_mass[b] = base["body_mass"][b] * ms
            model.body_inertia[b] = base["body_inertia"][b] * (ms * hs * hs)
        for g in self.geoms:
            model.geom_pos[g] = base["geom_pos"][g] * hs
            model.geom_size[g] = base["geom_size"][g] * hs
        for sid in self.site_ids:
            model.site_pos[sid] = base["site_pos"][sid] * hs
        a0, a1 = self.act_start, self.act_start + ACT_DIM
        pds = float(np.sqrt(ss))
        model.actuator_gainprm[a0:a1, 0] = base["kp"][a0:a1] * pds
        model.actuator_biasprm[a0:a1, 1] = -base["kp"][a0:a1] * pds
        model.actuator_biasprm[a0:a1, 2] = -base["kv"][a0:a1] * pds
        model.actuator_forcerange[a0:a1, 0] = -base["max_force"][a0:a1] * ss
        model.actuator_forcerange[a0:a1, 1] = base["max_force"][a0:a1] * ss
        self.max_f = (base["max_force"][a0:a1] * ss).astype(np.float64).copy()

    def build_obs(self, data: mujoco.MjData, prev_act: np.ndarray, tgt_yaw: float, tgt_spd: float) -> np.ndarray:
        q0, v0 = self.qpos_adr, self.qvel_adr
        ppos = data.qpos[q0 : q0 + 3]
        pquat = data.qpos[q0 + 3 : q0 + 7]
        inv_h = 1.0 / self.hs
        min_fz = min(float(data.site_xpos[self.site_ids[7]][2]), float(data.site_xpos[self.site_ids[9]][2]))
        pz_n = float(np.clip((ppos[2] - min_fz) * inv_h, 0.0, 1.8))
        ch, sh = _heading(pquat)
        m = _quat_to_mat(pquat)
        r6 = np.concatenate([_w2h(ch, sh, m[:, 0]), _w2h(ch, sh, m[:, 2])])
        lv = _w2h(ch, sh, data.qvel[v0 : v0 + 3] * inv_h)
        av = _w2h(ch, sh, _quat_rotate(pquat, data.qvel[v0 + 3 : v0 + 6]))
        kpts = np.concatenate([_w2h(ch, sh, (data.site_xpos[sid] - ppos) * inv_h) for sid in self.site_ids])
        dyaw = tgt_yaw - float(np.arctan2(sh, ch))
        spd_n = tgt_spd * inv_h
        goal = np.array([np.cos(dyaw), np.sin(dyaw), spd_n, 1.0 if spd_n > 2.2 else 0.0], dtype=np.float64)
        return np.concatenate([
            np.array([pz_n]), r6, lv, av,
            data.qpos[q0 + 7 : q0 + 40], data.qvel[v0 + 6 : v0 + 39] * 0.1,
            kpts, prev_act, np.array([self.hs - 1.0, self.ms - 1.0, self.ss - 1.0]), goal,
        ]).astype(np.float32)

    def build_getup_obs(self, data: mujoco.MjData, prev_act: np.ndarray, goal_yaw: float = 0.0, obs_dim: int = 152) -> np.ndarray:
        q0, v0 = self.qpos_adr, self.qvel_adr
        ppos = data.qpos[q0 : q0 + 3]
        pquat = data.qpos[q0 + 3 : q0 + 7]
        inv_h = 1.0 / self.hs
        m = _quat_to_mat(pquat)
        pz = float(np.clip(ppos[2] * inv_h, 0.0, 2.0))
        local_up = np.array([m[2, 0], m[2, 1], m[2, 2]], dtype=np.float64)
        local_lv = m.T @ (data.qvel[v0 : v0 + 3] * inv_h)
        local_av = data.qvel[v0 + 3 : v0 + 6].copy()
        kpts_loc = np.concatenate([m.T @ ((data.site_xpos[sid] - ppos) * inv_h) for sid in self.site_ids])
        kpts_z = np.array([float(np.clip(data.site_xpos[sid][2] * inv_h, 0.0, 2.2)) for sid in self.site_ids], dtype=np.float64)
        parts = [
            np.array([pz]), local_up, local_lv, local_av,
            data.qpos[q0 + 7 : q0 + 40], data.qvel[v0 + 6 : v0 + 39] * 0.1,
            kpts_loc, kpts_z, prev_act, np.array([self.hs - 1.0, self.ms - 1.0, self.ss - 1.0]),
        ]
        if obs_dim >= 160:
            g_loc = m.T @ np.array([np.cos(goal_yaw), np.sin(goal_yaw), 0.0], dtype=np.float64)
            parts.extend([g_loc, np.zeros(5, dtype=np.float64)])
        return np.concatenate(parts).astype(np.float32)

    def is_fallen(self, data: mujoco.MjData) -> bool:
        q0 = self.qpos_adr
        m = _quat_to_mat(data.qpos[q0 + 3 : q0 + 7])
        mfz = min(float(data.site_xpos[self.site_ids[7]][2]), float(data.site_xpos[self.site_ids[9]][2]))
        return bool((data.qpos[q0 + 2] - mfz) < 0.42 * self.hs or m[2, 2] < 0.45)

    def is_upright_stable(self, data: mujoco.MjData) -> bool:
        q0 = self.qpos_adr
        m = _quat_to_mat(data.qpos[q0 + 3 : q0 + 7])
        return bool((data.qpos[q0 + 2] / self.hs) > 0.76 and m[2, 2] > 0.85)


def plan_layer2(self_xy, cur_yaw, target_xy, desired_spd, hs, avoid_pts):
    vec = target_xy - self_xy
    dist = float(np.linalg.norm(vec))
    if dist < 0.18:
        return cur_yaw, 0.0
    goal_dir = vec / dist
    steer = goal_dir.copy()
    for ox, oy, r in avoid_pts:
        to_obs = np.array([ox, oy], dtype=np.float64) - self_xy
        along = float(np.dot(to_obs, goal_dir))
        if along <= -0.15 or along > min(dist, 2.2 * hs):
            continue
        perp = to_obs - along * goal_dir
        pd = float(np.linalg.norm(perp))
        clr = r + 0.72 * hs
        if pd < clr:
            sdir = -perp / max(pd, 1e-4) if pd > 1e-3 else np.array([-goal_dir[1], goal_dir[0]])
            w = ((clr - pd) / clr) * (1.0 - along / (2.2 * hs))
            steer += 2.15 * w * sdir
    raw_yaw = float(np.arctan2(steer[1], steer[0]))
    dyaw = float(np.arctan2(np.sin(raw_yaw - cur_yaw), np.cos(raw_yaw - cur_yaw)))
    return raw_yaw, float(np.clip(desired_spd * np.clip(np.cos(0.45 * dyaw), 0.60, 1.0), 0.0, 3.1 * hs))


def run_2v2_match(model, data, athletes: list[MatchAthlete2v2], pol, getup_pol=None, roll_pol=None, viewer=None) -> dict:
    """Run an 8-possession 2v2 pure-physics match (132 active DOF) with automatic Fall->GetUp->Resume recovery!"""
    b1, b2, r1, r2 = athletes
    ball_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_root")
    bq = int(model.jnt_qposadr[ball_jnt])
    bv = int(model.jnt_dofadr[ball_jnt])

    kickoffs = [
        (( 0.0,  0.4), ( 0.3, -0.2)),
        (( 0.0, -0.4), (-0.3,  0.2)),
        (( 1.2,  0.8), ( 0.4,  0.3)),
        ((-1.2, -0.8), (-0.4, -0.3)),
        (( 0.6, -1.0), ( 0.5,  0.4)),
        ((-0.6,  1.0), (-0.5, -0.4)),
        (( 0.0,  0.0), ( 0.6,  0.1)),
        (( 0.0,  0.0), (-0.6, -0.1)),
    ]

    blue_touches = red_touches = blue_goals = red_goals = 0
    surv_counts = [0, 0, 0, 0]
    getup_recoveries = 0
    min_teammate_seps = []
    qaccs, sats = [], []

    for pidx, (bpos, bvel) in enumerate(kickoffs):
        mujoco.mj_resetData(model, data)
        starts = [
            (b1, [-3.0,  1.5, 0.93 * b1.hs], [1.0, 0.0, 0.0, 0.0],  0.7),
            (b2, [-3.4, -1.5, 0.93 * b2.hs], [1.0, 0.0, 0.0, 0.0],  0.7),
            (r1, [ 3.4,  1.5, 0.93 * r1.hs], [0.0, 0.0, 0.0, 1.0], -0.7),
            (r2, [ 3.0, -1.5, 0.93 * r2.hs], [0.0, 0.0, 0.0, 1.0], -0.7),
        ]
        for a, pos, quat, vx in starts:
            data.qpos[a.qpos_adr : a.qpos_adr + 3] = pos
            data.qpos[a.qpos_adr + 3 : a.qpos_adr + 7] = quat
            data.qvel[a.qvel_adr] = vx * a.hs

        data.qpos[bq : bq + 3] = [bpos[0], bpos[1], 0.13]
        data.qpos[bq + 3 : bq + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[bv : bv + 3] = [bvel[0], bvel[1], 0.0]
        mujoco.mj_forward(model, data)

        pas = [np.zeros(ACT_DIM) for _ in range(4)]
        fas = [np.zeros(ACT_DIM) for _ in range(4)]
        fell = [False, False, False, False]
        in_getup = [False, False, False, False]
        in_roll = [False, False, False, False]
        roll_streak = [0, 0, 0, 0]
        up_streak = [0, 0, 0, 0]
        prim_blue = 0
        prim_red = 0
        b_touched = r_touched = False
        outcome = "PLAY_END"
        min_sep_ep = 99.0

        for st in range(int(8.0 / CONTROL_DT)):
            t0 = time.perf_counter()
            xys = [data.qpos[a.qpos_adr : a.qpos_adr + 2].copy() for a in athletes]
            bxy = data.qpos[bq : bq + 2].copy()
            bvxy = data.qvel[bv : bv + 2].copy()
            pred_ball = bxy + bvxy * 0.45

            min_sep_ep = min(
                min_sep_ep,
                float(np.linalg.norm(xys[0] - xys[1])),
                float(np.linalg.norm(xys[2] - xys[3])),
            )

            # Layer 4 (Dual-Team Tactics with 0.35s role-switch hysteresis)
            eta_b1 = float(np.linalg.norm(pred_ball - xys[0])) / b1.v_max
            eta_b2 = float(np.linalg.norm(pred_ball - xys[1])) / b2.v_max
            if prim_blue == 1:
                choose_b1 = eta_b1 <= eta_b2 + 0.35
            elif prim_blue == 2:
                choose_b1 = eta_b1 + 0.35 < eta_b2
            else:
                choose_b1 = eta_b1 <= eta_b2
            prim_blue = 1 if choose_b1 else 2

            eta_r1 = float(np.linalg.norm(pred_ball - xys[2])) / r1.v_max
            eta_r2 = float(np.linalg.norm(pred_ball - xys[3])) / r2.v_max
            if prim_red == 1:
                choose_r1 = eta_r1 <= eta_r2 + 0.35
            elif prim_red == 2:
                choose_r1 = eta_r1 + 0.35 < eta_r2
            else:
                choose_r1 = eta_r1 <= eta_r2
            prim_red = 1 if choose_r1 else 2

            # Layer 3 (Role Targets):
            # Blue attacks +X (GOAL_X), Red attacks -X (-GOAL_X)
            # Dynamic Attack vs Defense switching: team closer to ball attacks; other team's secondary sweeps goal-side!
            blue_min_eta = min(eta_b1, eta_b2)
            red_min_eta = min(eta_r1, eta_r2)
            blue_has_init = blue_min_eta <= red_min_eta

            r_goal = np.array([GOAL_X, 0.0], dtype=np.float64)
            b_goal = np.array([-GOAL_X, 0.0], dtype=np.float64)

            to_rg = r_goal - bxy
            to_rg /= max(float(np.linalg.norm(to_rg)), 1e-4)
            blue_strike = pred_ball - 0.36 * to_rg
            b_wing_y = -2.5 if bxy[1] >= 0.0 else 2.5
            if blue_has_init:
                blue_support = np.array([float(np.clip(bxy[0] + 1.9, -5.0, GOAL_X - 1.2)), b_wing_y], dtype=np.float64)
            else:
                # Goal-side sweeper protecting Blue goal (-GOAL_X)
                blue_support = np.array([float(np.clip(bxy[0] - 2.2, -GOAL_X + 1.4, 3.5)), float(np.clip(bxy[1] * 0.5, -1.6, 1.6))], dtype=np.float64)

            to_bg = b_goal - bxy
            to_bg /= max(float(np.linalg.norm(to_bg)), 1e-4)
            red_strike = pred_ball - 0.36 * to_bg
            r_wing_y = -2.5 if bxy[1] >= 0.0 else 2.5
            if not blue_has_init:
                red_support = np.array([float(np.clip(bxy[0] - 1.9, -GOAL_X + 1.2, 5.0)), r_wing_y], dtype=np.float64)
            else:
                # Goal-side sweeper protecting Red goal (+GOAL_X)
                red_support = np.array([float(np.clip(bxy[0] + 2.2, -3.5, GOAL_X - 1.4)), float(np.clip(bxy[1] * 0.5, -1.6, 1.6))], dtype=np.float64)

            targets = [
                np.clip(blue_strike if prim_blue == 1 else blue_support, [-GOAL_X + 0.8, -SIDELINE_Y + 0.9], [GOAL_X - 0.8, SIDELINE_Y - 0.9]),
                np.clip(blue_strike if prim_blue == 2 else blue_support, [-GOAL_X + 0.8, -SIDELINE_Y + 0.9], [GOAL_X - 0.8, SIDELINE_Y - 0.9]),
                np.clip(red_strike if prim_red == 1 else red_support,   [-GOAL_X + 0.8, -SIDELINE_Y + 0.9], [GOAL_X - 0.8, SIDELINE_Y - 0.9]),
                np.clip(red_strike if prim_red == 2 else red_support,   [-GOAL_X + 0.8, -SIDELINE_Y + 0.9], [GOAL_X - 0.8, SIDELINE_Y - 0.9]),
            ]
            is_primary = [prim_blue == 1, prim_blue == 2, prim_red == 1, prim_red == 2]

            # Layer 2 + Layer 1 (with automatic Fall -> Hand-Assisted Get-Up -> Resume Running!) for all 4 athletes (132 active DOF)
            acts = []
            for idx, a in enumerate(athletes):
                if getup_pol is not None and in_getup[idx]:
                    g_obs_dim = int(getup_pol["obs_dim"])
                    to_ball = bxy - xys[idx]
                    ball_yaw = float(np.arctan2(to_ball[1], to_ball[0]))
                    if in_roll[idx] and roll_pol is not None and g_obs_dim < 160:
                        g_obs = a.build_getup_obs(data, pas[idx], obs_dim=int(roll_pol["obs_dim"]))
                        act = np.clip(infer_getw(roll_pol, g_obs), -1.0, 1.0)
                        m_g = _quat_to_mat(data.qpos[a.qpos_adr + 3 : a.qpos_adr + 7])
                        roll_streak[idx] = (roll_streak[idx] + 1) if (float(m_g[2, 0]) < -0.45) else 0
                        if roll_streak[idx] >= 10:
                            in_roll[idx] = False
                    else:
                        g_obs = a.build_getup_obs(data, pas[idx], goal_yaw=ball_yaw, obs_dim=g_obs_dim)
                        act = np.clip(infer_getw(getup_pol, g_obs), -1.0, 1.0)
                    if a.is_upright_stable(data):
                        up_streak[idx] += 1
                        if up_streak[idx] >= 12:  # 0.24s solid upright -> hand back to AMP sprint!
                            in_getup[idx] = False
                            in_roll[idx] = False
                            up_streak[idx] = 0
                            getup_recoveries += 1
                    else:
                        up_streak[idx] = 0
                else:
                    ch, sh = _heading(data.qpos[a.qpos_adr + 3 : a.qpos_adr + 7])
                    cyaw = float(np.arctan2(sh, ch))
                    dist_t = float(np.linalg.norm(targets[idx] - xys[idx]))
                    nearest_other = min(float(np.linalg.norm(xys[j] - xys[idx])) for j in range(4) if j != idx)
                    crowd_scale = float(np.clip((nearest_other - 0.55) / 1.1, 0.52, 1.0))
                    des_spd = (
                        float(np.clip(1.40 * dist_t, 0.0, 2.75 * a.hs)) if is_primary[idx]
                        else float(np.clip(1.00 * dist_t, 0.0, 2.05 * a.hs))
                    ) * crowd_scale
                    avoid = list(OBSTACLES) + [(float(xys[j][0]), float(xys[j][1]), 0.58) for j in range(4) if j != idx]
                    tyaw, tspd = plan_layer2(xys[idx], cyaw, targets[idx], des_spd, a.hs, avoid)
                    obs = a.build_obs(data, pas[idx], tyaw, tspd)
                    act = np.clip(infer_ampw(pol, obs), -1.0, 1.0)
                pas[idx] = act
                acts.append(act)

            for _ in range(PHYSICS_SUBSTEPS):
                for idx, a in enumerate(athletes):
                    fas[idx] += MUSCLE_ALPHA * (acts[idx] - fas[idx])
                    data.ctrl[a.act_start : a.act_start + ACT_DIM] = fas[idx] * ACT_SCALE
                mujoco.mj_step(model, data)
                for a in athletes:
                    qaccs.append(float(np.mean(data.qacc[a.qvel_adr + 6 : a.qvel_adr + 39] ** 2)))
                    f_sub = data.actuator_force[a.act_start : a.act_start + ACT_DIM]
                    sats.append(float(np.mean(np.abs(f_sub / np.maximum(a.max_f, 1.0)) > 0.95)))

            # Layer 5 (Live Match Rules: Ball Touches, Automatic Get-Up Trigger, Goals, Out-of-Bounds)
            bxy = data.qpos[bq : bq + 2]
            for idx, a in enumerate(athletes):
                if a.is_fallen(data):
                    fell[idx] = True
                    if getup_pol is not None and not in_getup[idx]:
                        in_getup[idx] = True
                        m_f = _quat_to_mat(data.qpos[a.qpos_adr + 3 : a.qpos_adr + 7])
                        in_roll[idx] = (roll_pol is not None) and (float(m_f[2, 0]) > 0.45)
                        roll_streak[idx] = 0
                        up_streak[idx] = 0
                if any(float(np.linalg.norm(data.site_xpos[a.site_ids[k]][:2] - bxy)) < 0.42 for k in (7, 9, 4, 5)):
                    if a.team == "BLUE":
                        b_touched = True
                    else:
                        r_touched = True

            if bxy[0] >= GOAL_X and abs(bxy[1]) <= GOAL_HALF_W:
                blue_goals += 1
                outcome = "BLUE_GOAL!"
                break
            if bxy[0] <= -GOAL_X and abs(bxy[1]) <= GOAL_HALF_W:
                red_goals += 1
                outcome = "RED_GOAL!"
                break
            if abs(bxy[1]) > SIDELINE_Y + 0.9 or abs(bxy[0]) > GOAL_X + 1.5:
                outcome = "OUT_OF_BOUNDS"
                break

            if viewer is not None:
                if not viewer.is_running():
                    break
                viewer.cam.lookat[:] = [float(bxy[0]) * 0.65, float(bxy[1]) * 0.4, 0.95]
                viewer.sync()
                w = CONTROL_DT - (time.perf_counter() - t0)
                if w > 0:
                    time.sleep(w)

        if b_touched:
            blue_touches += 1
        if r_touched:
            red_touches += 1
        for i in range(4):
            if not fell[i]:
                surv_counts[i] += 1
        min_teammate_seps.append(min_sep_ep)
        print(
            f"  Play {pidx+1}/8 | {outcome:13s} | BlueTouch={int(b_touched)} RedTouch={int(r_touched)} "
            f"| Surv=[B1:{int(not fell[0])} B2:{int(not fell[1])} R1:{int(not fell[2])} R2:{int(not fell[3])}] "
            f"| MinTeamSep={min_sep_ep:.2f}m | BallEnd=({bxy[0]:+.1f},{bxy[1]:+.1f})",
            flush=True,
        )

    n = len(kickoffs)
    return {
        "blue_touch_pct": 100.0 * blue_touches / n,
        "red_touch_pct": 100.0 * red_touches / n,
        "blue_goals": blue_goals,
        "red_goals": red_goals,
        "getup_recoveries": getup_recoveries,
        "surv_pct": [100.0 * c / n for c in surv_counts],
        "mean_min_sep": float(np.mean(min_teammate_seps)),
        "qacc_rms": float(np.sqrt(np.mean(qaccs))) if qaccs else 999.0,
        "sat_pct": float(100.0 * np.mean(sats)) if sats else 100.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 5+: Full 5-Layer 2v2 Pure-Physics Sports Match (132 Active DOF + Live Get-Up).")
    p.add_argument("--bin", type=Path, default=None)
    p.add_argument("--getup-bin", type=Path, default=None)
    p.add_argument("--roll-bin", type=Path, default=None)
    p.add_argument("--viewer", action="store_true")
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    if args.bin is None:
        for name in ("amp_muscle_es_v3", "amp_muscle_es_v2", "amp_auto_r58", "amp_zerolimp_v4", "amp_zerolimp_v3", "amp_es_v54", "amp_es_v51", "amp_v45_hybrid", "amp_v42_hybrid", "amp_rocker_v31_eq", "amp_rocker_v29_eq", "amp_sym_v24_eq", "amp_sym_v20"):
            cand = root / "train" / "checkpoints" / name / "amp_policy.bin"
            if cand.exists():
                args.bin = cand
                break
    if args.getup_bin is None:
        for name in ("getup_muscle_es_v2", "getup_muscle_es_v1", "getup_zerobridge_es_v1", "getup_auto_r03", "getup_2stage_v2", "getup_es_v23", "getup_es_v22", "getup_es_v21", "getup_fresh_v16", "getup_amp_v12_eq", "getup_amp_v10_eq", "getup_amp_v9", "getup_amp_v7"):
            cand = root / "train" / "checkpoints" / name / "getup_policy.bin"
            if cand.exists():
                args.getup_bin = cand
                break
    if args.roll_bin is None:
        cand = root / "train" / "checkpoints" / "roll_to_prone_v2" / "getup_policy.bin"
        if cand.exists():
            args.roll_bin = cand

    pol = load_ampw(args.bin)
    getup_pol = load_getw(args.getup_bin) if (args.getup_bin and args.getup_bin.exists()) else None
    roll_pol = load_getw(args.roll_bin) if (args.roll_bin and args.roll_bin.exists()) else None
    model = mujoco.MjModel.from_xml_string(build_2v2_match_xml(root / "models" / "phc_humanoid.xml"))
    data = mujoco.MjData(model)

    base = {
        "body_pos": model.body_pos.copy(), "body_mass": model.body_mass.copy(),
        "body_inertia": model.body_inertia.copy(), "geom_pos": model.geom_pos.copy(),
        "geom_size": model.geom_size.copy(), "site_pos": model.site_pos.copy(),
        "kp": model.actuator_gainprm[:, 0].copy(), "kv": -model.actuator_biasprm[:, 2].copy(),
        "max_force": model.actuator_forcerange[:, 1].copy(),
    }

    athletes = [
        MatchAthlete2v2(model, "b1_", 0, "BLUE", 0.90, 0.74, 0.80),  # Petite Agile Striker
        MatchAthlete2v2(model, "b2_", 1, "BLUE", 1.08, 1.08, 1.00),  # Tall Athletic Playmaker
        MatchAthlete2v2(model, "r1_", 2, "RED",  1.04, 1.32, 1.25),  # Heavy Power Sweeper
        MatchAthlete2v2(model, "r2_", 3, "RED",  1.00, 1.00, 1.00),  # Standard Agile Wing
    ]
    for a in athletes:
        a.apply_morphology(model, base)
    mujoco.mj_setConst(model, data)

    gname = args.getup_bin.parent.name if getup_pol is not None else "none"
    print(f"=== Phase 5+: Full 5-Layer 2v2 Pure-Physics Sports Match (132 Active DOF, AMP={args.bin.parent.name}, GetUp={gname}) ===")
    if args.viewer:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.distance = 12.5
            viewer.cam.elevation = -26.0
            viewer.cam.azimuth = 90.0
            while viewer.is_running():
                run_2v2_match(model, data, athletes, pol, getup_pol=getup_pol, roll_pol=roll_pol, viewer=viewer)
    else:
        r = run_2v2_match(model, data, athletes, pol, getup_pol=getup_pol, roll_pol=roll_pol, viewer=None)
        s = r["surv_pct"]
        print(
            f"--> 2v2 Match Summary (132 Active Joints!): "
            f"BlueTouch={r['blue_touch_pct']:.1f}% | RedTouch={r['red_touch_pct']:.1f}% | "
            f"Score: Blue {r['blue_goals']} - {r['red_goals']} Red | LiveGetUps={r['getup_recoveries']} | "
            f"SurvNoFall=[B1:{s[0]:.0f}% B2:{s[1]:.0f}% R1:{s[2]:.0f}% R2:{s[3]:.0f}%] | "
            f"TeamSep={r['mean_min_sep']:.2f}m | qacc={r['qacc_rms']:.1f} | sat={r['sat_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
