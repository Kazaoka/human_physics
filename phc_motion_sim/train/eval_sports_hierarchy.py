"""Phase 3: End-to-End Hierarchical Sports Athlete Demo (Layers 3 -> 2 -> 1).

Demonstrates the full hierarchical sports AI architecture on 100% pure MuJoCo physics:
  - Layer 3 (Situation & Role Engine): Predicts physical rolling ball trajectory with friction decay,
    computes optimal intercept point & role (PURSUE_INTERCEPT / DECELERATE_FIELD / READY_STANCE)
    adapted to the athlete's OWN body height, mass, and muscle strength!
  - Layer 2 (Athletic Motion Planner): Converts intercept target + obstacle/turn constraints into
    smooth, physically feasible (target_heading, target_speed) commands.
  - Layer 1 (Pure-Physics AMP Muscle Controller): Drives all 33 joints via MuJoCo implicitfast
    <position> actuators + 35ms physiological muscle filter (ZERO mocap tracing, ZERO tremor!).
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
    _quat_to_mat,
    apply_morphology,
    build_obs,
    infer_ampw,
    load_ampw,
)


OBSTACLES = [
    (2.2,  0.9, 0.22),
    (2.5, -1.1, 0.22),
    (4.0,  0.0, 0.22),
]


def build_sports_arena_xml(base_xml_path: Path) -> str:
    """Inject a real physical rolling ball, physical field obstacle cones, and visual intercept marker."""
    xml = base_xml_path.read_text(encoding="utf-8")
    obs_xml = "\n".join(
        f'    <body name="obs_{i}" pos="{ox:.2f} {oy:.2f} 0.35">'
        f'<geom name="obs_geom_{i}" type="cylinder" size="{r:.2f} 0.35" rgba="0.88 0.20 0.22 0.92"/></body>'
        for i, (ox, oy, r) in enumerate(OBSTACLES)
    )
    arena_bodies = f"""
    <!-- Real Physical Field Obstacles (rigid MuJoCo collisions!) -->
{obs_xml}
    <!-- Real Physical Sports Ball (freejoint sphere with realistic mass, bounce, and rolling friction) -->
    <body name="sports_ball" pos="4.5 1.5 0.12">
      <freejoint name="ball_root"/>
      <geom name="ball_geom" type="sphere" size="0.11" mass="0.43" friction="0.45 0.02 0.005" solref="0.015 0.65" rgba="0.95 0.42 0.10 1"/>
    </body>
    <!-- Visual-only intercept target marker (contype=0, conaffinity=0 -> zero physics interference) -->
    <body name="intercept_marker" pos="4.0 1.5 0.01" mocap="true">
      <geom name="marker_ring" type="cylinder" size="0.32 0.006" contype="0" conaffinity="0" rgba="0.15 0.85 0.35 0.45"/>
    </body>
"""
    anchor = "</worldbody>"
    return xml.replace(anchor, arena_bodies + "\n  " + anchor, 1)


class SituationRoleEngine:
    """Layer 3: Situation understanding & role decision conditioned on athlete's own body/strength."""

    def __init__(self, h_scale: float, m_scale: float, s_scale: float) -> None:
        # Estimate athlete's own physical sustainable top speed based on body height & strength-to-weight ratio
        stw = np.clip(s_scale / max(m_scale, 0.5), 0.7, 1.4)
        self.v_max = float(2.4 * h_scale * (0.85 + 0.15 * stw))
        self.ball_drag = 0.35  # effective ground rolling deceleration factor

    def decide(
        self,
        self_xy: np.ndarray,
        ball_xy: np.ndarray,
        ball_vxy: np.ndarray,
    ) -> tuple[str, np.ndarray, float]:
        """Return (role, intercept_xy, desired_speed_hint)."""
        # Predict ball position over t in [0.0 .. 3.5s] and pick earliest reachable intercept point
        best_pt = ball_xy.copy()
        best_t = 0.0
        for t in np.linspace(0.1, 3.5, 35):
            # Exponential velocity decay model for rolling friction
            disp = ball_vxy * ((1.0 - np.exp(-self.ball_drag * t)) / self.ball_drag)
            pred_xy = ball_xy + disp
            dist = float(np.linalg.norm(pred_xy - self_xy))
            if dist <= self.v_max * t + 0.35:
                best_pt = pred_xy
                best_t = float(t)
                break
        else:
            disp = ball_vxy * ((1.0 - np.exp(-self.ball_drag * 3.5)) / self.ball_drag)
            best_pt = ball_xy + disp
            best_t = 3.5

        dist_now = float(np.linalg.norm(best_pt - self_xy))
        if dist_now < 0.70:
            return "FIELD_CONTROL", best_pt, 1.0
        if dist_now < 1.6:
            return "DECELERATE_APPROACH", best_pt, min(self.v_max, 1.8)
        urgency = np.clip(dist_now / max(best_t, 0.45), 1.7, self.v_max * 1.15)
        return "PURSUE_INTERCEPT", best_pt, float(urgency)


class AthleticMotionPlanner:
    """Layer 2: Converts Layer-3 intercept point + physical obstacle avoidance into smooth (heading, speed) commands."""

    def __init__(self, h_scale: float) -> None:
        self.h_scale = h_scale

    def plan(
        self,
        self_xy: np.ndarray,
        cur_yaw: float,
        target_xy: np.ndarray,
        desired_speed: float,
    ) -> tuple[float, float]:
        vec = target_xy - self_xy
        dist = float(np.linalg.norm(vec))
        if dist < 0.15:
            return cur_yaw, 0.0
        goal_dir = vec / dist
        # Forward-corridor obstacle avoidance: only steer around obstacles actually blocking the path ahead!
        steer = goal_dir.copy()
        for ox, oy, r in OBSTACLES:
            to_obs = np.array([ox, oy], dtype=np.float64) - self_xy
            along = float(np.dot(to_obs, goal_dir))
            if along <= -0.1 or along > min(dist, 2.2 * self.h_scale):
                continue
            perp_vec = to_obs - along * goal_dir
            perp_d = float(np.linalg.norm(perp_vec))
            clearance = r + 0.58 * self.h_scale
            if perp_d < clearance:
                # Choose smooth lateral sidestep away from obstacle center
                side_dir = -perp_vec / max(perp_d, 1e-4) if perp_d > 1e-3 else np.array([-goal_dir[1], goal_dir[0]])
                weight = ((clearance - perp_d) / clearance) * (1.0 - along / (2.2 * self.h_scale))
                steer += 1.6 * weight * side_dir
        raw_yaw = float(np.arctan2(steer[1], steer[0]))
        dyaw = float(np.arctan2(np.sin(raw_yaw - cur_yaw), np.cos(raw_yaw - cur_yaw)))
        turn_factor = float(np.clip(np.cos(0.45 * dyaw), 0.60, 1.0))
        cmd_speed = float(np.clip(desired_speed * turn_factor, 0.0, 3.0 * self.h_scale))
        return raw_yaw, cmd_speed


def run_fielding_drill(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_ids: list[int],
    max_f: np.ndarray,
    pol: dict[str, np.ndarray],
    hs: float = 1.0,
    ms: float = 1.0,
    ss: float = 1.0,
    fric: float = 1.0,
    num_plays: int = 8,
    viewer=None,
) -> dict:
    """Run N randomized physical ball-interception plays and audit sports + biomechanical metrics."""
    model.geom_friction[0] = 1.0 * fric
    layer3 = SituationRoleEngine(hs, ms, ss)
    layer2 = AthleticMotionPlanner(hs)

    # Deterministic diverse ball launch scenarios (cross-field grounders, angled passes, left/right cuts)
    plays = [
        ((3.8,  2.2), (-0.4, -1.0)),
        ((4.2, -2.5), (-0.5,  1.2)),
        ((5.0,  0.5), (-0.2,  1.1)),
        ((3.2, -3.0), ( 0.4,  1.3)),
        ((3.5,  3.2), ( 0.3, -1.4)),
        ((5.5, -1.2), (-0.7,  0.6)),
        ((2.8,  2.8), ( 0.8, -0.5)),
        ((4.8,  1.8), (-0.6, -0.8)),
    ][:num_plays]

    intercepts = 0
    survived_plays = 0
    intercept_times = []
    qaccs, sats, slips = [], [], []

    for play_idx, (b_pos, b_vel) in enumerate(plays):
        mujoco.mj_resetData(model, data)
        # Pelvis qpos[0:7], joints qpos[7:40], ball freejoint qpos[40:47]
        data.qpos[0:3] = [0.0, 0.0, 0.93 * hs]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[0] = 0.8 * hs
        data.qpos[40:43] = [b_pos[0] * hs, b_pos[1] * hs, 0.12]
        data.qpos[43:47] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[39:42] = [b_vel[0] * hs, b_vel[1] * hs, 0.0]
        mujoco.mj_forward(model, data)

        prev_act = np.zeros(ACT_DIM, dtype=np.float64)
        filt_act = np.zeros(ACT_DIM, dtype=np.float64)
        prev_rf = data.site_xpos[site_ids[7]].copy()
        prev_lf = data.site_xpos[site_ids[9]].copy()

        got_ball = False
        fell = False
        max_steps = int(7.5 / CONTROL_DT)

        for st in range(max_steps):
            t0 = time.perf_counter()
            self_xy = data.qpos[0:2].copy()
            ball_xy = data.qpos[40:42].copy()
            ball_vxy = data.qvel[39:41].copy()
            ch, sh = _heading(data.qpos[3:7])
            cur_yaw = float(np.arctan2(sh, ch))

            # Layer 3 -> Layer 2 -> Layer 1
            role, intercept_xy, spd_hint = layer3.decide(self_xy, ball_xy, ball_vxy)
            cmd_yaw, cmd_spd = layer2.plan(self_xy, cur_yaw, intercept_xy, spd_hint)

            # Update visual marker
            if model.nmocap > 0:
                data.mocap_pos[0] = [intercept_xy[0], intercept_xy[1], 0.01]

            obs = build_obs(data, site_ids, prev_act, hs, ms, ss, cmd_yaw, cmd_spd)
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
            if rf[2] < 0.035 * hs:
                slips.append(float(np.hypot(rf[0] - prev_rf[0], rf[1] - prev_rf[1]) / CONTROL_DT))
            if lf[2] < 0.035 * hs:
                slips.append(float(np.hypot(lf[0] - prev_lf[0], lf[1] - prev_lf[1]) / CONTROL_DT))
            prev_rf, prev_lf = rf, lf

            if viewer is not None:
                if not viewer.is_running():
                    return dict(intercept_pct=0.0, surv_pct=0.0, mean_t=0.0, qacc_rms=0.0, sat_pct=0.0, slip_ms=0.0)
                mid = 0.65 * data.qpos[0:2] + 0.35 * data.qpos[40:42]
                viewer.cam.lookat[:] = [float(mid[0]), float(mid[1]), 0.75 * hs]
                viewer.sync()
                wait = CONTROL_DT - (time.perf_counter() - t0)
                if wait > 0:
                    time.sleep(wait)

            m = _quat_to_mat(data.qpos[3:7])
            if data.qpos[2] < 0.48 * hs or m[2, 2] < 0.45:
                fell = True
                break

            dist_ball = float(np.linalg.norm(data.qpos[0:2] - data.qpos[40:42]))
            if dist_ball < 0.65 * hs and not got_ball:
                got_ball = True
                intercept_times.append(st * CONTROL_DT)
                if viewer is None:
                    break

        if not fell:
            survived_plays += 1
        if got_ball:
            intercepts += 1
        if viewer is not None and viewer.is_running():
            print(f"  Play {play_idx+1}/{len(plays)} | intercepted={got_ball} | fell={fell} | role={role}", flush=True)
            time.sleep(0.5)

    return dict(
        intercept_pct=100.0 * intercepts / len(plays),
        surv_pct=100.0 * survived_plays / len(plays),
        mean_t=float(np.mean(intercept_times)) if intercept_times else 9.9,
        qacc_rms=float(np.sqrt(np.mean(qaccs))) if qaccs else 999.0,
        sat_pct=float(100.0 * np.mean(sats)) if sats else 100.0,
        slip_ms=float(np.mean(slips)) if slips else 0.0,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 3: Hierarchical Sports Athlete Ball-Interception Arena (Layers 3->2->1)")
    p.add_argument("--bin", type=Path, default=None)
    p.add_argument("--height-scale", type=float, default=1.0)
    p.add_argument("--mass-scale", type=float, default=1.0)
    p.add_argument("--strength-scale", type=float, default=1.0)
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--loop", action="store_true")
    p.add_argument("--morph-suite", action="store_true")
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    pol_path = args.bin or (root / "train" / "checkpoints" / "amp_locomotion_v4" / "amp_policy.bin")
    pol = load_ampw(pol_path)

    arena_xml = build_sports_arena_xml(root / "models" / "phc_humanoid.xml")
    model = mujoco.MjModel.from_xml_string(arena_xml)
    data = mujoco.MjData(model)
    site_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    # Note: ball & marker are extra bodies; only scale humanoid bodies (pelvis..l_toe) & humanoid geoms
    # Capture base parameters for morphology scaling
    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    non_human = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "sports_ball"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "intercept_marker"),
        *[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"obs_{i}") for i in range(len(OBSTACLES))],
    }
    human_bodies = [b for b in range(1, model.nbody) if b not in non_human]
    human_geoms = [g for g in range(1, model.ngeom) if model.geom_bodyid[g] in human_bodies]

    base = {
        "body_pos": model.body_pos.copy(), "body_mass": model.body_mass.copy(), "body_inertia": model.body_inertia.copy(),
        "geom_pos": model.geom_pos.copy(), "geom_size": model.geom_size.copy(), "site_pos": model.site_pos.copy(),
        "kp": model.actuator_gainprm[:, 0].copy(), "kv": (-model.actuator_biasprm[:, 2]).copy(),
        "max_force": model.actuator_forcerange[:, 1].copy(),
    }

    def set_human_morph(hs: float, ms: float, ss: float) -> np.ndarray:
        for b in human_bodies:
            if b != pelvis_id:
                model.body_pos[b] = base["body_pos"][b] * hs
            model.body_mass[b] = base["body_mass"][b] * ms
            model.body_inertia[b] = base["body_inertia"][b] * (ms * hs * hs)
        for g in human_geoms:
            model.geom_pos[g] = base["geom_pos"][g] * hs
            model.geom_size[g] = base["geom_size"][g] * hs
        model.site_pos[:] = base["site_pos"] * hs
        pds = float(np.sqrt(ss))
        model.actuator_gainprm[:, 0] = base["kp"] * pds
        model.actuator_biasprm[:, 1] = -base["kp"] * pds
        model.actuator_biasprm[:, 2] = -base["kv"] * pds
        model.actuator_forcerange[:, 0] = -base["max_force"] * ss
        model.actuator_forcerange[:, 1] = base["max_force"] * ss
        mujoco.mj_setConst(model, data)
        return (base["max_force"] * ss).astype(np.float64).copy()

    if args.viewer:
        max_f = set_human_morph(args.height_scale, args.mass_scale, args.strength_scale)
        with mujoco.viewer.launch_passive(model, data) as v:
            v.cam.azimuth = 125.0; v.cam.elevation = -24.0; v.cam.distance = 6.5
            while v.is_running():
                r = run_fielding_drill(model, data, site_ids, max_f, pol, args.height_scale, args.mass_scale, args.strength_scale, viewer=v)
                print(f"Drill Summary -> Intercept={r['intercept_pct']:.0f}% | Surv={r['surv_pct']:.0f}% | t={r['mean_t']:.2f}s | qacc={r['qacc_rms']:.1f} | sat={r['sat_pct']:.1f}%")
                if not args.loop:
                    break
        return

    profiles = [
        ("Standard   (1.78m, 74kg, 1.00x)", 1.00, 1.00, 1.00, 1.00),
        ("Petite     (1.60m, 55kg, 0.80x)", 0.90, 0.75, 0.80, 1.00),
        ("TallLean   (1.96m, 78kg, 0.95x)", 1.10, 1.05, 0.95, 1.00),
        ("HeavyPow   (1.85m, 98kg, 1.25x)", 1.04, 1.32, 1.25, 1.00),
        ("LowStr     (1.78m, 74kg, 0.75x)", 1.00, 1.00, 0.75, 1.00),
        ("Slippery   (fric=0.55 turf/wet)", 1.00, 1.00, 1.00, 0.55),
    ] if args.morph_suite else [("Custom", args.height_scale, args.mass_scale, args.strength_scale, 1.00)]

    print(f"=== Phase 3 Hierarchical Sports Athlete Benchmark (Layers 3->2->1, 8 Physical Ball Plays) ===")
    for label, hs, ms, ss, fric in profiles:
        max_f = set_human_morph(hs, ms, ss)
        r = run_fielding_drill(model, data, site_ids, max_f, pol, hs, ms, ss, fric=fric)
        print(
            f"  {label:<32s} | Intercept={r['intercept_pct']:5.1f}% | Surv={r['surv_pct']:5.1f}% | "
            f"t={r['mean_t']:.2f}s | slip={r['slip_ms']:.2f}m/s | qacc={r['qacc_rms']:5.1f} | sat={r['sat_pct']:4.1f}%"
        )


if __name__ == "__main__":
    main()
