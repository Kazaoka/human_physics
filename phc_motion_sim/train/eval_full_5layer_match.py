"""Phase 5: Full 5-Layer 2v1 Pure-Physics Team Sports Match (3 x 33-DOF = 99 Active Joints!).

Complete realization of the 5-layer cognitive & motor sports AI hierarchy on 100% pure MuJoCo physics:
  - Layer 5 (MatchRuleEngine): Live game rules, scoreboard (Blue vs Red), possession, goal detection,
    play clock, and automatic kickoff reset.
  - Layer 4 (TeamTacticsEngine): Coordinates Blue Team (B1 Petite Agile 1.60m + B2 Tall Athletic 1.92m)
    into STRIKER_DRIVE + SUPPORT_WING against Red Defender (R1 Heavy Power 1.85m / 98kg / 1.25x)!
  - Layer 3 (PlayerRoleController): Body-aware trajectory prediction & behind-ball strike alignment
    so physical foot/body contact drives the real rolling ball toward the goal zone.
  - Layer 2 (AthleticMotionPlanner): Forward-corridor avoidance around field cones and teammates.
  - Layer 1 (Pure-Physics AMP v6 Muscles): Drives all 99 joints via MuJoCo implicitfast <position>
    actuators + 35ms muscle activation filter (ZERO mocap tracing, ZERO external root forces!).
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


OBSTACLES = [
    (3.2,  1.9, 0.20),
    (3.2, -1.9, 0.20),
]
GOAL_X = 7.8
GOAL_HALF_W = 1.9


def _prefix_block(block: str, prefix: str, torso_rgba: str) -> str:
    out = re.sub(r'(name|joint)="([^"]+)"', rf'\1="{prefix}\2"', block)
    if torso_rgba:
        out = out.replace('material="torso_mat"', f'rgba="{torso_rgba}"')
    return out


def build_5layer_match_xml(base_xml_path: Path) -> str:
    """Build a 3-player (2v1) MuJoCo match arena with goal posts, obstacles, and real physical ball."""
    xml = base_xml_path.read_text(encoding="utf-8")
    b0 = xml.index('<body name="pelvis"')
    b1 = xml.index('</worldbody>')
    human_body = xml[b0:b1]

    a0 = xml.index('<actuator>')
    a1 = xml.index('</actuator>') + len('</actuator>')
    act_inner = xml[a0 + len('<actuator>'): xml.index('</actuator>')]

    b1_body = _prefix_block(human_body, "b1_", "0.14 0.42 0.88 1")  # Blue 1 (Petite Agile)
    b2_body = _prefix_block(human_body, "b2_", "0.12 0.68 0.78 1")  # Blue 2 (Tall Athletic)
    r1_body = _prefix_block(human_body, "r1_", "0.84 0.18 0.20 1")  # Red 1  (Heavy Power Defender)

    b1_act = _prefix_block(act_inner, "b1_", "")
    b2_act = _prefix_block(act_inner, "b2_", "")
    r1_act = _prefix_block(act_inner, "r1_", "")

    obs_xml = "\n".join(
        f'    <body name="obs_{i}" pos="{ox:.2f} {oy:.2f} 0.32">'
        f'<geom name="obs_geom_{i}" type="cylinder" size="{r:.2f} 0.32" rgba="0.88 0.62 0.12 0.90"/></body>'
        for i, (ox, oy, r) in enumerate(OBSTACLES)
    )
    arena_extras = f"""
{obs_xml}
    <!-- Goal Posts & Visual Goal Line at X = {GOAL_X:.1f}m -->
    <body name="goal_post_l" pos="{GOAL_X:.1f}  {GOAL_HALF_W:.1f} 0.9"><geom name="gp_l" type="cylinder" size="0.07 0.9" rgba="0.95 0.95 0.95 1"/></body>
    <body name="goal_post_r" pos="{GOAL_X:.1f} -{GOAL_HALF_W:.1f} 0.9"><geom name="gp_r" type="cylinder" size="0.07 0.9" rgba="0.95 0.95 0.95 1"/></body>
    <body name="goal_line" pos="{GOAL_X:.1f} 0 0.005"><geom name="gl" type="box" size="0.05 {GOAL_HALF_W:.1f} 0.004" contype="0" conaffinity="0" rgba="0.2 0.9 0.3 0.7"/></body>

    <!-- Real Physical Match Ball (freejoint sphere) -->
    <body name="match_ball" pos="3.2 0.0 0.13">
      <freejoint name="ball_root"/>
      <geom name="ball_geom" type="sphere" size="0.12" mass="0.42" friction="0.40 0.015 0.004" solref="0.014 0.55" rgba="0.98 0.52 0.06 1"/>
    </body>
"""
    new_xml = (
        xml[:b0]
        + b1_body + "\n    " + b2_body + "\n    " + r1_body + arena_extras
        + "\n  </worldbody>" + xml[b1 + len('</worldbody>'):a0]
        + "<actuator>\n" + b1_act + "\n" + b2_act + "\n" + r1_act + "\n  </actuator>" + xml[a1:]
    )
    return new_xml


class MatchAthlete:
    def __init__(self, model: mujoco.MjModel, prefix: str, idx: int, team: str, hs: float, ms: float, ss: float) -> None:
        self.prefix, self.team = prefix, team
        self.hs, self.ms, self.ss = hs, ms, ss
        stw = np.clip(ss / max(ms, 0.5), 0.7, 1.4)
        self.v_max = float(2.45 * hs * (0.85 + 0.15 * stw))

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

    def is_fallen(self, data: mujoco.MjData) -> bool:
        q0 = self.qpos_adr
        m = _quat_to_mat(data.qpos[q0 + 3 : q0 + 7])
        mfz = min(float(data.site_xpos[self.site_ids[7]][2]), float(data.site_xpos[self.site_ids[9]][2]))
        return bool((data.qpos[q0 + 2] - mfz) < 0.45 * self.hs or m[2, 2] < 0.45)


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
        clr = r + 0.58 * hs
        if pd < clr:
            sdir = -perp / max(pd, 1e-4) if pd > 1e-3 else np.array([-goal_dir[1], goal_dir[0]])
            w = ((clr - pd) / clr) * (1.0 - along / (2.2 * hs))
            steer += 1.6 * w * sdir
    raw_yaw = float(np.arctan2(steer[1], steer[0]))
    dyaw = float(np.arctan2(np.sin(raw_yaw - cur_yaw), np.cos(raw_yaw - cur_yaw)))
    return raw_yaw, float(np.clip(desired_spd * np.clip(np.cos(0.45 * dyaw), 0.60, 1.0), 0.0, 3.0 * hs))


def run_5layer_match(model, data, athletes: list[MatchAthlete], pol, viewer=None) -> dict:
    """Run a 6-possession 2v1 pure-physics match under Layer 5 rules & Layer 4 team tactics."""
    b1, b2, r1 = athletes
    ball_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_root")
    bq = int(model.jnt_qposadr[ball_jnt])
    bv = int(model.jnt_dofadr[ball_jnt])

    kickoffs = [
        ((3.0,  1.2), ( 0.4, -0.3)),
        ((3.0, -1.2), ( 0.4,  0.3)),
        ((2.6,  0.5), ( 0.8,  0.4)),
        ((2.6, -0.5), ( 0.8, -0.4)),
        ((3.4,  0.0), ( 0.5,  0.5)),
        ((3.4,  0.0), ( 0.5, -0.5)),
    ]

    blue_touches = red_touches = blue_goals = 0
    surv_counts = [0, 0, 0]
    qaccs, sats = [], []

    for pidx, (bpos, bvel) in enumerate(kickoffs):
        mujoco.mj_resetData(model, data)
        starts = [
            (b1, [0.0,  1.4, 0.93 * b1.hs], [1.0, 0.0, 0.0, 0.0],  0.8),
            (b2, [0.0, -1.4, 0.93 * b2.hs], [1.0, 0.0, 0.0, 0.0],  0.8),
            (r1, [6.2,  0.0, 0.93 * r1.hs], [0.0, 0.0, 0.0, 1.0], -0.6),  # Facing -X toward Blue!
        ]
        for a, pos, quat, vx in starts:
            data.qpos[a.qpos_adr : a.qpos_adr + 3] = pos
            data.qpos[a.qpos_adr + 3 : a.qpos_adr + 7] = quat
            data.qvel[a.qvel_adr] = vx * a.hs

        data.qpos[bq : bq + 3] = [bpos[0], bpos[1], 0.13]
        data.qpos[bq + 3 : bq + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[bv : bv + 3] = [bvel[0], bvel[1], 0.0]
        mujoco.mj_forward(model, data)

        pas = [np.zeros(ACT_DIM) for _ in range(3)]
        fas = [np.zeros(ACT_DIM) for _ in range(3)]
        fell = [False, False, False]
        primary_blue = 0  # hysteresis
        b_touched = r_touched = scored = False
        outcome = "PLAY_END"

        for st in range(int(7.5 / CONTROL_DT)):
            t0 = time.perf_counter()
            xys = [data.qpos[a.qpos_adr : a.qpos_adr + 2].copy() for a in athletes]
            bxy = data.qpos[bq : bq + 2].copy()
            bvxy = data.qvel[bv : bv + 2].copy()

            # Layer 4 (Team Tactics): Blue Team assigns STRIKER_DRIVE vs SUPPORT_WING with 0.35s hysteresis
            pred_ball = bxy + bvxy * 0.45
            eta_b1 = float(np.linalg.norm(pred_ball - xys[0])) / b1.v_max
            eta_b2 = float(np.linalg.norm(pred_ball - xys[1])) / b2.v_max
            if primary_blue == 1:
                choose_b1 = eta_b1 <= eta_b2 + 0.35
            elif primary_blue == 2:
                choose_b1 = eta_b1 + 0.35 < eta_b2
            else:
                choose_b1 = eta_b1 <= eta_b2
            primary_blue = 1 if choose_b1 else 2

            # Layer 3 (Role Targets):
            # Striker approaches 0.35m behind ball along goal vector so physical contact drives ball toward +X goal!
            goal_pt = np.array([GOAL_X, 0.0], dtype=np.float64)
            to_goal = goal_pt - bxy
            to_goal /= max(float(np.linalg.norm(to_goal)), 1e-4)
            striker_tgt = pred_ball + 0.25 * to_goal if float(np.linalg.norm(xys[0 if choose_b1 else 1] - bxy)) < 1.1 else (pred_ball - 0.35 * to_goal)
            wing_side = -1.0 if bxy[1] >= 0.0 else 1.0
            wing_tgt = np.array([min(GOAL_X - 1.2, bxy[0] + 1.5), np.clip(bxy[1] + wing_side * 2.5, -2.8, 2.8)])

            # Red Defender (R1) defends between ball and goal, or attacks ball if closer!
            red_tgt = 0.72 * pred_ball + 0.28 * goal_pt

            targets = [
                (striker_tgt, b1.v_max * 1.15) if choose_b1 else (wing_tgt, b1.v_max * 0.95),
                (wing_tgt, b2.v_max * 0.95) if choose_b1 else (striker_tgt, b2.v_max * 1.15),
                (red_tgt, r1.v_max * 1.05),
            ]

            acts = []
            for i, a in enumerate(athletes):
                ch, sh = _heading(data.qpos[a.qpos_adr + 3 : a.qpos_adr + 7])
                avoid = list(OBSTACLES)
                # Teammates avoid each other cleanly
                if i == 0:
                    avoid.append((float(xys[1][0]), float(xys[1][1]), 0.45))
                elif i == 1:
                    avoid.append((float(xys[0][0]), float(xys[0][1]), 0.45))
                ty, ts = plan_layer2(xys[i], float(np.arctan2(sh, ch)), targets[i][0], targets[i][1], a.hs, avoid)
                act = np.clip(infer_ampw(pol, a.build_obs(data, pas[i], ty, ts)), -1.0, 1.0)
                pas[i] = act
                acts.append(act)

            for _ in range(PHYSICS_SUBSTEPS):
                for i, a in enumerate(athletes):
                    fas[i] += MUSCLE_ALPHA * (acts[i] - fas[i])
                    data.ctrl[a.act_start : a.act_start + ACT_DIM] = fas[i] * ACT_SCALE
                mujoco.mj_step(model, data)
                for i, a in enumerate(athletes):
                    qaccs.append(float(np.mean(data.qacc[a.qvel_adr + 6 : a.qvel_adr + 39] ** 2)))
                    sats.append(float(np.mean(np.abs(data.actuator_force[a.act_start : a.act_start + ACT_DIM] / a.max_f) > 0.95)))

            if viewer is not None:
                if not viewer.is_running():
                    return {}
                viewer.cam.lookat[:] = [float(bxy[0]), float(bxy[1]), 0.85]
                viewer.sync()
                wait = CONTROL_DT - (time.perf_counter() - t0)
                if wait > 0:
                    time.sleep(wait)

            for i, a in enumerate(athletes):
                if a.is_fallen(data):
                    fell[i] = True

            # Layer 5 (Match Rules: physical ball touches & goal detection)
            bxy_n = data.qpos[bq : bq + 2]
            if min(float(np.linalg.norm(xys[0] - bxy_n)), float(np.linalg.norm(xys[1] - bxy_n))) < 0.70:
                b_touched = True
            if float(np.linalg.norm(xys[2] - bxy_n)) < 0.70:
                r_touched = True
            if bxy_n[0] >= GOAL_X and abs(bxy_n[1]) <= GOAL_HALF_W:
                scored = True
                outcome = "BLUE_GOAL!"
                break

        blue_touches += int(b_touched)
        red_touches += int(r_touched)
        blue_goals += int(scored)
        for i in range(3):
            surv_counts[i] += int(not fell[i])
        print(
            f"  Possession {pidx+1}/{len(kickoffs)} | {outcome:<10s} | BlueTouch={b_touched!s:<5s} RedTouch={r_touched!s:<5s} | "
            f"Surv(B1/B2/R1)={int(not fell[0])}/{int(not fell[1])}/{int(not fell[2])} | ball_x={data.qpos[bq]:.2f}m",
            flush=True,
        )
        if viewer is not None and viewer.is_running():
            time.sleep(0.5)

    n = len(kickoffs)
    return dict(
        blue_touch_pct=100.0 * blue_touches / n,
        red_touch_pct=100.0 * red_touches / n,
        blue_goals=blue_goals,
        surv_pct=100.0 * sum(surv_counts) / (3 * n),
        qacc_rms=float(np.sqrt(np.mean(qaccs))),
        sat_pct=float(100.0 * np.mean(sats)),
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 5: Full 5-Layer 2v1 Pure-Physics Team Sports Match (99 Active Joints)")
    p.add_argument("--bin", type=Path, default=None)
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--loop", action="store_true")
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    pol_path = args.bin or (root / "train" / "checkpoints" / "amp_terrain_v6" / "amp_policy.bin")
    pol = load_ampw(pol_path)

    xml = build_5layer_match_xml(root / "models" / "phc_humanoid.xml")
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    base = {
        "body_pos": model.body_pos.copy(), "body_mass": model.body_mass.copy(), "body_inertia": model.body_inertia.copy(),
        "geom_pos": model.geom_pos.copy(), "geom_size": model.geom_size.copy(), "site_pos": model.site_pos.copy(),
        "kp": model.actuator_gainprm[:, 0].copy(), "kv": (-model.actuator_biasprm[:, 2]).copy(),
        "max_force": model.actuator_forcerange[:, 1].copy(),
    }
    athletes = [
        MatchAthlete(model, "b1_", 0, "BLUE", hs=0.90, ms=0.75, ss=0.80),  # Petite Agile
        MatchAthlete(model, "b2_", 1, "BLUE", hs=1.08, ms=1.18, ss=1.15),  # Tall Athletic
        MatchAthlete(model, "r1_", 2, "RED",  hs=1.04, ms=1.32, ss=1.25),  # Heavy Power Defender
    ]
    for a in athletes:
        a.apply_morphology(model, base)
    mujoco.mj_setConst(model, data)

    if args.viewer:
        with mujoco.viewer.launch_passive(model, data) as v:
            v.cam.azimuth = 115.0; v.cam.elevation = -28.0; v.cam.distance = 10.5
            while v.is_running():
                run_5layer_match(model, data, athletes, pol, viewer=v)
                if not args.loop:
                    break
        return

    print("=== Phase 5 Full 5-Layer 2v1 Pure-Physics Sports Match (3 Athletes x 33-DOF = 99 Active Joints) ===")
    r = run_5layer_match(model, data, athletes, pol)
    print(
        f"--> Match Summary: BlueTouch={r['blue_touch_pct']:.1f}% | RedContest={r['red_touch_pct']:.1f}% | "
        f"Goals={r['blue_goals']} | All3_Surv={r['surv_pct']:.1f}% | qacc={r['qacc_rms']:.1f} | sat={r['sat_pct']:.2f}%"
    )


if __name__ == "__main__":
    main()
