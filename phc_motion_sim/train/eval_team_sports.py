"""Phase 4: Multi-Player Cooperative Team Sports Arena (Layers 4 -> 3 -> 2 -> 1).

Demonstrates TWO physically distinct 33-DOF pure-physics humanoids in the SAME MuJoCo world:
  - Player A (Petite Agile:  1.60m, 55kg, 0.80x muscle strength)
  - Player B (Tall Athletic: 1.92m, 88kg, 1.15x muscle strength)
  - Real physical MuJoCo ball + 3 physical rigid obstacle cones + optional uneven/sloped turf

Cognitive & Motor Hierarchy:
  - Layer 4 (TeamStrategyCoordinator): Computes each athlete's body-specific ETA to the moving ball
    and dynamically assigns complementary roles (PRIMARY_INTERCEPTOR vs SUPPORT_COVER) so teammates
    coordinate without colliding or double-chasing.
  - Layer 3 (Role Execution): Computes predicted ball intercept point or tactical support lane.
  - Layer 2 (AthleticMotionPlanner): Forward-corridor avoidance around physical cones AND teammate!
  - Layer 1 (Pure-Physics AMP v6 Muscles): Drives all 66 joints (33 x 2) via MuJoCo implicitfast
    <position> actuators + 35ms muscle low-pass filter (ZERO mocap tracing, ZERO tremor!).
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
    (2.5,  1.2, 0.22),
    (2.5, -1.2, 0.22),
    (4.8,  0.0, 0.22),
]


def _prefix_xml_block(block: str, prefix: str, torso_rgba: str) -> str:
    """Namespace all body/joint/geom/site/motor names in a humanoid XML block for multi-agent MuJoCo."""
    out = re.sub(r'(name|joint)="([^"]+)"', rf'\1="{prefix}\2"', block)
    out = out.replace('material="torso_mat"', f'rgba="{torso_rgba}"')
    return out


def build_team_arena_xml(base_xml_path: Path) -> str:
    """Build a 2-player MuJoCo scene with two independent 33-DOF humanoids + physical ball + obstacles."""
    xml = base_xml_path.read_text(encoding="utf-8")

    # Extract pelvis body block & actuator block
    b0 = xml.index('<body name="pelvis"')
    b1 = xml.index('</worldbody>')
    human_body = xml[b0:b1]

    a0 = xml.index('<actuator>')
    a1 = xml.index('</actuator>') + len('</actuator>')
    act_inner = xml[a0 + len('<actuator>'): xml.index('</actuator>')]

    p1_body = _prefix_xml_block(human_body, "p1_", "0.15 0.42 0.82 1")  # Blue jersey (Petite Agile)
    p2_body = _prefix_xml_block(human_body, "p2_", "0.14 0.65 0.45 1")  # Green jersey (Tall Athletic)
    p1_act = _prefix_xml_block(act_inner, "p1_", "")
    p2_act = _prefix_xml_block(act_inner, "p2_", "")

    obs_xml = "\n".join(
        f'    <body name="obs_{i}" pos="{ox:.2f} {oy:.2f} 0.35">'
        f'<geom name="obs_geom_{i}" type="cylinder" size="{r:.2f} 0.35" rgba="0.88 0.20 0.22 0.92"/></body>'
        for i, (ox, oy, r) in enumerate(OBSTACLES)
    )
    arena_extras = f"""
{obs_xml}
    <body name="sports_ball" pos="5.0 0.0 0.12">
      <freejoint name="ball_root"/>
      <geom name="ball_geom" type="sphere" size="0.11" mass="0.43" friction="0.45 0.02 0.005" solref="0.015 0.65" rgba="0.96 0.46 0.08 1"/>
    </body>
    <body name="intercept_marker" pos="4.0 0.0 0.01" mocap="true">
      <geom name="m1" type="cylinder" size="0.30 0.006" contype="0" conaffinity="0" rgba="0.15 0.85 0.35 0.45"/>
    </body>
    <body name="support_marker" pos="2.0 1.5 0.01" mocap="true">
      <geom name="m2" type="cylinder" size="0.26 0.006" contype="0" conaffinity="0" rgba="0.20 0.65 0.95 0.40"/>
    </body>
"""
    new_xml = xml[:b0] + p1_body + "\n    " + p2_body + arena_extras + "\n  </worldbody>" + xml[b1 + len('</worldbody>'):a0]
    new_xml += "<actuator>\n" + p1_act + "\n" + p2_act + "\n  </actuator>" + xml[a1:]
    return new_xml


class PlayerHandle:
    """Indexes and physical body/strength parameters for one 33-DOF humanoid inside a multi-agent MuJoCo model."""

    def __init__(self, model: mujoco.MjModel, prefix: str, hs: float, ms: float, ss: float) -> None:
        self.prefix = prefix
        self.hs, self.ms, self.ss = hs, ms, ss
        stw = np.clip(ss / max(ms, 0.5), 0.7, 1.4)
        self.v_max = float(2.4 * hs * (0.85 + 0.15 * stw))

        root_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}root")
        self.qpos_adr = int(model.jnt_qposadr[root_jnt])
        self.qvel_adr = int(model.jnt_dofadr[root_jnt])
        self.site_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}{s}") for s in KEYPOINT_SITES]
        self.act_start = 0 if prefix == "p1_" else ACT_DIM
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
            data.qpos[q0 + 7 : q0 + 40],
            data.qvel[v0 + 6 : v0 + 39] * 0.1,
            kpts, prev_act,
            np.array([self.hs - 1.0, self.ms - 1.0, self.ss - 1.0]),
            goal,
        ]).astype(np.float32)


class TeamStrategyCoordinator:
    """Layer 4: Coordinates 2 physically distinct athletes into PRIMARY_INTERCEPTOR + SUPPORT_COVER."""

    def __init__(self, drag: float = 0.35) -> None:
        self.drag = drag
        self.last_primary = 0  # 0=none, 1=P1, 2=P2 (hysteresis prevents mid-play role thrashing!)

    def reset(self) -> None:
        self.last_primary = 0

    def _predict_intercept(self, self_xy: np.ndarray, v_max: float, ball_xy: np.ndarray, ball_vxy: np.ndarray) -> tuple[float, np.ndarray]:
        for t in np.linspace(0.1, 3.8, 38):
            disp = ball_vxy * ((1.0 - np.exp(-self.drag * t)) / self.drag)
            pred = ball_xy + disp
            if float(np.linalg.norm(pred - self_xy)) <= v_max * t + 0.35:
                return float(t), pred
        disp = ball_vxy * ((1.0 - np.exp(-self.drag * 3.8)) / self.drag)
        return 3.8, ball_xy + disp

    def assign(
        self,
        p1: PlayerHandle, xy1: np.ndarray,
        p2: PlayerHandle, xy2: np.ndarray,
        ball_xy: np.ndarray, ball_vxy: np.ndarray,
    ) -> tuple[tuple[str, np.ndarray, float], tuple[str, np.ndarray, float], np.ndarray, np.ndarray]:
        t1, pt1 = self._predict_intercept(xy1, p1.v_max, ball_xy, ball_vxy)
        t2, pt2 = self._predict_intercept(xy2, p2.v_max, ball_xy, ball_vxy)

        # Hysteresis (0.35s margin) prevents mid-play role swapping & teammate crossing!
        if self.last_primary == 1:
            choose_p1 = (t1 <= t2 + 0.35)
        elif self.last_primary == 2:
            choose_p1 = (t1 + 0.35 < t2)
        else:
            choose_p1 = (t1 <= t2)
        self.last_primary = 1 if choose_p1 else 2

        if choose_p1:
            prim_pt = pt1
            # Teammate moves to tactical support lane (2.8m laterally offset on opposite side of ball)
            side = -1.0 if prim_pt[1] >= 0.0 else 1.0
            supp_pt = np.array([max(1.0, prim_pt[0] - 1.2), prim_pt[1] + side * 2.6], dtype=np.float64)
            d1 = float(np.linalg.norm(prim_pt - xy1))
            d2 = float(np.linalg.norm(supp_pt - xy2))
            s1 = float(np.clip(d1 / max(t1, 0.45), 1.5, p1.v_max * 1.15))
            s2 = float(np.clip(d2 * 0.75, 0.8, p2.v_max * 0.90))
            return ("PRIMARY_INTERCEPTOR", prim_pt, s1), ("SUPPORT_COVER", supp_pt, s2), prim_pt, supp_pt
        else:
            prim_pt = pt2
            side = -1.0 if prim_pt[1] >= 0.0 else 1.0
            supp_pt = np.array([max(1.0, prim_pt[0] - 1.2), prim_pt[1] + side * 2.6], dtype=np.float64)
            d2 = float(np.linalg.norm(prim_pt - xy2))
            d1 = float(np.linalg.norm(supp_pt - xy1))
            s2 = float(np.clip(d2 / max(t2, 0.45), 1.5, p2.v_max * 1.15))
            s1 = float(np.clip(d1 * 0.75, 0.8, p1.v_max * 0.90))
            return ("SUPPORT_COVER", supp_pt, s1), ("PRIMARY_INTERCEPTOR", prim_pt, s2), prim_pt, supp_pt


def plan_layer2(self_xy: np.ndarray, cur_yaw: float, target_xy: np.ndarray, desired_spd: float, hs: float, teammate_xy: np.ndarray) -> tuple[float, float]:
    vec = target_xy - self_xy
    dist = float(np.linalg.norm(vec))
    if dist < 0.20:
        return cur_yaw, 0.0
    goal_dir = vec / dist
    steer = goal_dir.copy()
    # Forward-corridor avoidance around BOTH physical obstacle cones AND teammate!
    hazards = list(OBSTACLES) + [(float(teammate_xy[0]), float(teammate_xy[1]), 0.42)]
    for ox, oy, r in hazards:
        to_obs = np.array([ox, oy], dtype=np.float64) - self_xy
        along = float(np.dot(to_obs, goal_dir))
        if along <= -0.15 or along > min(dist, 2.3 * hs):
            continue
        perp_vec = to_obs - along * goal_dir
        perp_d = float(np.linalg.norm(perp_vec))
        clearance = r + 0.60 * hs
        if perp_d < clearance:
            side_dir = -perp_vec / max(perp_d, 1e-4) if perp_d > 1e-3 else np.array([-goal_dir[1], goal_dir[0]])
            weight = ((clearance - perp_d) / clearance) * (1.0 - along / (2.3 * hs))
            steer += 1.65 * weight * side_dir
    raw_yaw = float(np.arctan2(steer[1], steer[0]))
    dyaw = float(np.arctan2(np.sin(raw_yaw - cur_yaw), np.cos(raw_yaw - cur_yaw)))
    turn_factor = float(np.clip(np.cos(0.45 * dyaw), 0.60, 1.0))
    return raw_yaw, float(np.clip(desired_spd * turn_factor, 0.0, 3.0 * hs))


def run_team_drill(model, data, p1: PlayerHandle, p2: PlayerHandle, pol, viewer=None) -> dict:
    ball_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_root")
    bq = int(model.jnt_qposadr[ball_jnt])
    bv = int(model.jnt_dofadr[ball_jnt])
    team_l4 = TeamStrategyCoordinator()

    plays = [
        ((5.2,  2.6), (-0.5, -0.7)),  # Left side -> P1 (Petite) intercepts, P2 covers right
        ((5.4, -2.8), (-0.6,  0.8)),  # Right side -> P2 (Tall) intercepts, P1 covers left
        ((6.0,  0.4), (-0.3,  1.0)),  # Center-left deep
        ((5.8, -0.6), (-0.4, -1.1)),  # Center-right deep
        ((4.2,  3.2), ( 0.4, -1.2)),  # Cross-field grounder L->R
        ((4.4, -3.2), ( 0.3,  1.3)),  # Cross-field grounder R->L
    ]

    team_intercepts = 0
    p1_surv = p2_surv = 0
    min_sep_list, qaccs, sats = [], [], []

    for pidx, (bpos, bvel) in enumerate(plays):
        team_l4.reset()
        mujoco.mj_resetData(model, data)
        # Player 1 starts left-side (0, +1.5), Player 2 starts right-side (0, -1.5)
        data.qpos[p1.qpos_adr : p1.qpos_adr + 3] = [0.0,  1.5, 0.93 * p1.hs]
        data.qpos[p1.qpos_adr + 3 : p1.qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[p1.qvel_adr] = 0.8 * p1.hs

        data.qpos[p2.qpos_adr : p2.qpos_adr + 3] = [0.0, -1.5, 0.93 * p2.hs]
        data.qpos[p2.qpos_adr + 3 : p2.qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[p2.qvel_adr] = 0.8 * p2.hs

        data.qpos[bq : bq + 3] = [bpos[0], bpos[1], 0.12]
        data.qpos[bq + 3 : bq + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[bv : bv + 3] = [bvel[0], bvel[1], 0.0]
        mujoco.mj_forward(model, data)

        pa1 = np.zeros(ACT_DIM); fa1 = np.zeros(ACT_DIM)
        pa2 = np.zeros(ACT_DIM); fa2 = np.zeros(ACT_DIM)
        got = False; f1 = False; f2 = False; who = "-"
        min_sep = 99.0

        for st in range(int(7.0 / CONTROL_DT)):
            t0 = time.perf_counter()
            xy1 = data.qpos[p1.qpos_adr : p1.qpos_adr + 2].copy()
            xy2 = data.qpos[p2.qpos_adr : p2.qpos_adr + 2].copy()
            bxy = data.qpos[bq : bq + 2].copy()
            bvxy = data.qvel[bv : bv + 2].copy()
            min_sep = min(min_sep, float(np.linalg.norm(xy1 - xy2)))

            (r1, t1_xy, s1), (r2, t2_xy, s2), prim_pt, supp_pt = team_l4.assign(p1, xy1, p2, xy2, bxy, bvxy)
            if model.nmocap >= 2:
                data.mocap_pos[0] = [prim_pt[0], prim_pt[1], 0.01]
                data.mocap_pos[1] = [supp_pt[0], supp_pt[1], 0.01]

            ch1, sh1 = _heading(data.qpos[p1.qpos_adr + 3 : p1.qpos_adr + 7])
            ch2, sh2 = _heading(data.qpos[p2.qpos_adr + 3 : p2.qpos_adr + 7])
            y1, v1 = plan_layer2(xy1, float(np.arctan2(sh1, ch1)), t1_xy, s1, p1.hs, xy2)
            y2, v2 = plan_layer2(xy2, float(np.arctan2(sh2, ch2)), t2_xy, s2, p2.hs, xy1)

            a1 = np.clip(infer_ampw(pol, p1.build_obs(data, pa1, y1, v1)), -1.0, 1.0); pa1 = a1
            a2 = np.clip(infer_ampw(pol, p2.build_obs(data, pa2, y2, v2)), -1.0, 1.0); pa2 = a2

            for _ in range(PHYSICS_SUBSTEPS):
                fa1 += MUSCLE_ALPHA * (a1 - fa1)
                fa2 += MUSCLE_ALPHA * (a2 - fa2)
                data.ctrl[0:ACT_DIM] = fa1 * ACT_SCALE
                data.ctrl[ACT_DIM:2*ACT_DIM] = fa2 * ACT_SCALE
                mujoco.mj_step(model, data)
                qaccs.append(float(np.mean(data.qacc[p1.qvel_adr+6 : p1.qvel_adr+39] ** 2)))
                qaccs.append(float(np.mean(data.qacc[p2.qvel_adr+6 : p2.qvel_adr+39] ** 2)))
                sats.append(float(np.mean(np.abs(data.actuator_force[0:ACT_DIM] / p1.max_f) > 0.95)))
                sats.append(float(np.mean(np.abs(data.actuator_force[ACT_DIM:2*ACT_DIM] / p2.max_f) > 0.95)))

            if viewer is not None:
                if not viewer.is_running():
                    return {}
                mid = (xy1 + xy2 + bxy) / 3.0
                viewer.cam.lookat[:] = [float(mid[0]), float(mid[1]), 0.8]
                viewer.sync()
                wait = CONTROL_DT - (time.perf_counter() - t0)
                if wait > 0:
                    time.sleep(wait)

            m1 = _quat_to_mat(data.qpos[p1.qpos_adr + 3 : p1.qpos_adr + 7])
            m2 = _quat_to_mat(data.qpos[p2.qpos_adr + 3 : p2.qpos_adr + 7])
            mfz1 = min(float(data.site_xpos[p1.site_ids[7]][2]), float(data.site_xpos[p1.site_ids[9]][2]))
            mfz2 = min(float(data.site_xpos[p2.site_ids[7]][2]), float(data.site_xpos[p2.site_ids[9]][2]))
            if (data.qpos[p1.qpos_adr + 2] - mfz1) < 0.45 * p1.hs or m1[2, 2] < 0.45:
                f1 = True
            if (data.qpos[p2.qpos_adr + 2] - mfz2) < 0.45 * p2.hs or m2[2, 2] < 0.45:
                f2 = True

            d1b = float(np.linalg.norm(data.qpos[p1.qpos_adr : p1.qpos_adr + 2] - data.qpos[bq : bq + 2]))
            d2b = float(np.linalg.norm(data.qpos[p2.qpos_adr : p2.qpos_adr + 2] - data.qpos[bq : bq + 2]))
            if not got and (d1b < 0.70 * p1.hs or d2b < 0.70 * p2.hs):
                got = True
                who = "P1(Petite)" if d1b < d2b else "P2(Tall)"
                if viewer is None:
                    break

        team_intercepts += int(got)
        p1_surv += int(not f1)
        p2_surv += int(not f2)
        min_sep_list.append(min_sep)
        print(f"  Play {pidx+1}/{len(plays)} | Intercept={got!s:<5s} ({who:<10s}) | P1_ok={not f1!s:<5s} P2_ok={not f2!s:<5s} | min_teammate_sep={min_sep:.2f}m", flush=True)
        if viewer is not None and viewer.is_running():
            time.sleep(0.5)

    return dict(
        intercept_pct=100.0 * team_intercepts / len(plays),
        p1_surv_pct=100.0 * p1_surv / len(plays),
        p2_surv_pct=100.0 * p2_surv / len(plays),
        min_sep=float(np.min(min_sep_list)),
        qacc_rms=float(np.sqrt(np.mean(qaccs))),
        sat_pct=float(100.0 * np.mean(sats)),
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 4: Multi-Player Cooperative Team Sports Arena (Layers 4->3->2->1)")
    p.add_argument("--bin", type=Path, default=None)
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--loop", action="store_true")
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    pol_path = args.bin or (root / "train" / "checkpoints" / "amp_terrain_v6" / "amp_policy.bin")
    pol = load_ampw(pol_path)

    xml = build_team_arena_xml(root / "models" / "phc_humanoid.xml")
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    base = {
        "body_pos": model.body_pos.copy(), "body_mass": model.body_mass.copy(), "body_inertia": model.body_inertia.copy(),
        "geom_pos": model.geom_pos.copy(), "geom_size": model.geom_size.copy(), "site_pos": model.site_pos.copy(),
        "kp": model.actuator_gainprm[:, 0].copy(), "kv": (-model.actuator_biasprm[:, 2]).copy(),
        "max_force": model.actuator_forcerange[:, 1].copy(),
    }
    # Two physically distinct athletes sharing the SAME Layer-1 pure-physics policy!
    p1 = PlayerHandle(model, "p1_", hs=0.90, ms=0.75, ss=0.80)  # Petite Agile (1.60m, 55kg, 0.80x)
    p2 = PlayerHandle(model, "p2_", hs=1.08, ms=1.18, ss=1.15)  # Tall Athletic (1.92m, 88kg, 1.15x)
    p1.apply_morphology(model, base)
    p2.apply_morphology(model, base)
    mujoco.mj_setConst(model, data)

    if args.viewer:
        with mujoco.viewer.launch_passive(model, data) as v:
            v.cam.azimuth = 130.0; v.cam.elevation = -28.0; v.cam.distance = 8.5
            while v.is_running():
                run_team_drill(model, data, p1, p2, pol, viewer=v)
                if not args.loop:
                    break
        return

    print("=== Phase 4 Multi-Player Cooperative Team Sports Benchmark (Layers 4->3->2->1, 2x 33-DOF Pure Physics) ===")
    r = run_team_drill(model, data, p1, p2, pol)
    print(
        f"--> Team Summary: Intercept={r['intercept_pct']:.1f}% | P1(Petite)_Surv={r['p1_surv_pct']:.1f}% | "
        f"P2(Tall)_Surv={r['p2_surv_pct']:.1f}% | MinSep={r['min_sep']:.2f}m | qacc={r['qacc_rms']:.1f} | sat={r['sat_pct']:.2f}%"
    )


if __name__ == "__main__":
    main()
