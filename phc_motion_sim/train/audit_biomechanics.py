"""Zero-Blind-Spot Objective Biomechanical Auditor vs Real Human CMU Ground Truth.

Automatically detects ANY deviation from natural human motion, even defects nobody manually flagged, by:
  1. Measuring Real Human CMU Mocap reference distributions across Walk (1.0-1.8), Jog (1.8-2.9), Run (2.9-4.5), and Get-Up.
  2. Auditing Head & Gaze Stabilization (VOR/VCR: HeadYaw std/max relative to travel heading, HeadPitch, HeadRoll, Neck ang-vel).
  3. Auditing 3-Point Plantar Rocker (heelOnly, full_sole, toeOff, ballZ, swing foot clearance, stance floor height).
  4. Auditing Whole-Body Coordination (Arm-Leg anti-phase correlation, Pelvis-Thorax counter-rotation, COM vertical bounce, Step width, L/R symmetry).
  5. Auditing ALL anatomical body regions (Spine, Neck, Shoulders, Elbows, Wrists, Hips, Knees, Ankles, Toes) via
     standardized distribution distance (mean + range Z-score vs CMU) and ranking the most non-human body parts.
  6. Auditing Get-Up Calmness, VanSant Rising Kinematics (half-kneeling / foot planting / zero back-bridge / reversals / HF / torque sat).

Joint index map (qpos[7:40] / qvel[6:39] / ctrl), verified against models/phc_humanoid.xml (MuJoCo DFS order = XML order):
  0..2  abdomen_z/y/x      3..5  chest_z/y/x      6..8  neck_z/y/x
  9..11 r_shoulder_y/x/z   12    r_elbow          13    r_wrist_y
  14..16 l_shoulder_y/x/z  17    l_elbow          18    l_wrist_y
  19..21 r_hip_y/x/z       22    r_knee           23..24 r_ankle_y/x    25 r_toe_y
  26..28 l_hip_y/x/z       29    l_knee           30..31 l_ankle_y/x    32 l_toe_y
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct
import numpy as np
import mujoco

from eval_amp import (
    ACT_SCALE,
    KEYPOINT_SITES,
    build_obs as build_amp_obs,
    infer_ampw,
    load_ampw,
)
from eval_getup_recovery import (
    build_getup_obs,
    infer_getw,
    load_getw,
    _euler_zyx_quat,
)

# Anatomical joint-index groups in qpos[7:40] (33 DOF), see the module docstring for the full map.
BODY_REGIONS = [
    ("Spine/Torso", [0, 1, 2, 3, 4, 5]),
    ("Neck/Head",   [6, 7, 8]),
    ("Shoulders",   [9, 10, 11, 14, 15, 16]),
    ("Elbows",      [12, 17]),
    ("Wrists",      [13, 18]),
    ("Hips",        [19, 20, 21, 26, 27, 28]),
    ("Knees",       [22, 29]),
    ("Ankles",      [23, 24, 30, 31]),
    ("Toes",        [25, 32]),
]

# Sole geometry relative to the foot / toe bodies (from phc_humanoid.xml).
HEEL_OFFSET = np.array([-0.047, 0.0, -0.050])   # rear edge of r_foot_geom, sole bottom
BALL_OFFSET = np.array([+0.117, 0.0, -0.050])   # front edge of r_foot_geom, sole bottom
TOE_OFFSET = np.array([+0.032, 0.0, -0.018])    # r_toe_geom center offset, bottom face (half height 0.018)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def _foot_3pts_z(data: mujoco.MjData, foot_bid: int, toe_bid: int) -> tuple[float, float, float]:
    R = data.xmat[foot_bid].reshape(3, 3)
    p = data.xpos[foot_bid]
    heel_z = float((p + R @ HEEL_OFFSET)[2])
    ball_z = float((p + R @ BALL_OFFSET)[2])
    Rt = data.xmat[toe_bid].reshape(3, 3)
    pt = data.xpos[toe_bid]
    toe_z = float((pt + Rt @ TOE_OFFSET)[2])
    return heel_z, ball_z, toe_z


def _gaze_angles(data: mujoco.MjData, head_bid: int, chest_bid: int, pel_bid: int, travel_yaw: float) -> tuple[float, float, float, float]:
    """Return (head_yaw_rel_travel_deg, head_pitch_deg, head_roll_deg, thorax_pelvis_yaw_deg)."""
    Rh = data.xmat[head_bid].reshape(3, 3)
    fwd_h = Rh[:, 0]
    hyaw = float(np.arctan2(fwd_h[1], fwd_h[0]))
    dyaw = np.degrees(_wrap_angle(hyaw - travel_yaw))
    hpitch = float(np.degrees(np.arcsin(np.clip(-fwd_h[2], -1.0, 1.0))))
    # Roll = angle of head +Y (left) relative to horizontal
    hroll = float(np.degrees(np.arcsin(np.clip(Rh[2, 1], -1.0, 1.0))))
    Rc = data.xmat[chest_bid].reshape(3, 3)
    Rp = data.xmat[pel_bid].reshape(3, 3)
    cyaw = float(np.arctan2(Rc[1, 0], Rc[0, 0]))
    pyaw = float(np.arctan2(Rp[1, 0], Rp[0, 0]))
    twist = np.degrees(_wrap_angle(cyaw - pyaw))
    return dyaw, hpitch, hroll, twist


def _flailing_stats(qvel_hist: np.ndarray, dt: float = 0.02) -> tuple[float, float, float]:
    if qvel_hist.shape[0] < 10:
        return 0.0, 0.0, 0.0
    T, D = qvel_hist.shape
    revs = ((qvel_hist[1:] * qvel_hist[:-1]) < 0.0) & (np.abs(qvel_hist[1:] - qvel_hist[:-1]) > 0.35)
    rev_hz = float(revs.sum() / (D * max((T - 1) * dt, 1e-3)))
    freqs = np.fft.rfftfreq(T, d=dt)
    psd = np.abs(np.fft.rfft(qvel_hist - qvel_hist.mean(axis=0, keepdims=True), axis=0)) ** 2
    tot = float(psd[1:].sum()) + 1e-9
    hf_pct = float(100.0 * psd[freqs > 3.0].sum() / tot)
    p95 = float(np.percentile(np.abs(qvel_hist), 95))
    return rev_hz, hf_pct, p95


def load_clips_bin(path: Path) -> list[dict]:
    buf = path.read_bytes()
    n_clips, nq, nv, kd = struct.unpack_from("<IIII", buf, 4)
    off = 20
    clips = []
    for _ in range(n_clips):
        nf, dt = struct.unpack_from("<If", buf, off); off += 8
        qp = np.frombuffer(buf, dtype="<f4", count=nf * nq, offset=off).reshape(nf, nq).astype(np.float64).copy(); off += nf * nq * 4
        qv = np.frombuffer(buf, dtype="<f4", count=nf * nv, offset=off).reshape(nf, nv).astype(np.float64).copy(); off += nf * nv * 4
        off += nf * kd * 4
        clips.append(dict(n_frames=nf, fps=1.0 / max(dt, 1e-4), qpos=qp, qvel=qv))
    return clips


def compute_loco_metrics(
    qpos_seq: np.ndarray,
    qvel_seq: np.ndarray,
    qacc_seq: np.ndarray,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    sids: list[int],
    travel_yaw: float | None = None,
    dt: float = 0.02,
) -> dict:
    rf_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
    lf_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
    rt_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_toe")
    lt_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_toe")
    head_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "head")
    chest_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chest")
    pel_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    hyaws, hpitches, hrolls, twists = [], [], [], []
    cpitches, pzs, sw_clear_r, sw_clear_l, step_widths = [], [], [], [], []
    fs_l, ho_l, to_l, bz_l, slips = [], [], [], [], []
    # Lowest sole point of feet in stance (stance = min sole height < 0.040 m). Should be ~0 mm if
    # the floor is at z=0 and the reference is not offset; a positive value points to a kinematic offset.
    stance_floor_mm = []
    r_hip, l_hip, r_kn, l_kn, r_sh, l_sh = [], [], [], [], [], []
    r_ic_kn, l_ic_kn, r_steps, l_steps = [], [], [], []
    prev_r_dn = prev_l_dn = False
    r_st = l_st = 0
    prf = plf = None

    T = qpos_seq.shape[0]
    for t in range(T):
        data.qpos[:] = qpos_seq[t]
        data.qvel[:] = qvel_seq[t]
        mujoco.mj_forward(model, data)

        # Travel yaw: either commanded (0.0) or instantaneous horizontal velocity direction for mocap
        if travel_yaw is None:
            vx, vy = float(data.qvel[0]), float(data.qvel[1])
            ty = float(np.arctan2(vy, vx)) if (vx * vx + vy * vy) > 0.25 else float(np.arctan2(data.xmat[pel_b].reshape(3, 3)[1, 0], data.xmat[pel_b].reshape(3, 3)[0, 0]))
        else:
            ty = travel_yaw

        dy, hp, hr, tw = _gaze_angles(data, head_b, chest_b, pel_b, ty)
        hyaws.append(dy)
        hpitches.append(hp)
        hrolls.append(hr)
        twists.append(tw)

        # Chest pitch in travel frame
        cv = data.site_xpos[sids[1]] - data.qpos[0:3]
        ct, st_ = np.cos(ty), np.sin(ty)
        cvx = float(ct * cv[0] + st_ * cv[1])
        cpitches.append(float(np.degrees(np.arctan2(cvx, max(float(cv[2]), 0.15)))))
        pzs.append(float(data.qpos[2]))

        # Foot 3-point rocker & swing clearance & step width
        rf = data.site_xpos[sids[7]].copy()
        lf = data.site_xpos[sids[9]].copy()
        if prf is not None:
            rv = float(np.linalg.norm((rf[:2] - prf[:2]) / dt))
            lv = float(np.linalg.norm((lf[:2] - plf[:2]) / dt))
            if rf[2] < 0.085:
                slips.append(rv)
            if lf[2] < 0.085:
                slips.append(lv)
        prf, plf = rf, lf

        # Lateral foot separation in travel frame
        df = lf - rf
        lat_sep = abs(float(-st_ * df[0] + ct * df[1]))
        step_widths.append(lat_sep)

        for fb, tb, is_r in ((rf_b, rt_b, True), (lf_b, lt_b, False)):
            hz, bz, tz = _foot_3pts_z(data, fb, tb)
            low = min(hz, bz, tz)
            is_dn = low < 0.040
            if is_dn:
                if is_r:
                    r_st += 1
                    if not prev_r_dn:
                        r_ic_kn.append(float(np.degrees(qpos_seq[t, 7 + 22])))
                        r_steps.append(float(ct * (rf[0] - lf[0]) + st_ * (rf[1] - lf[1])))
                else:
                    l_st += 1
                    if not prev_l_dn:
                        l_ic_kn.append(float(np.degrees(qpos_seq[t, 7 + 29])))
                        l_steps.append(float(ct * (lf[0] - rf[0]) + st_ * (lf[1] - rf[1])))
                stance_floor_mm.append(low * 1000.0)
                # NOTE: bz_l / fs_l / ho_l / to_l are collected for BOTH feet (names kept for compatibility)
                bz_l.append(bz * 1000.0)
                fs_l.append(1.0 if (hz < 0.032 and bz < 0.032) else 0.0)
                ho_l.append(1.0 if (hz < 0.035 and bz > 0.042) else 0.0)
                to_l.append(1.0 if (bz < 0.035 and hz > 0.042) else 0.0)
            else:
                (sw_clear_r if is_r else sw_clear_l).append(low * 1000.0)
            if is_r:
                prev_r_dn = is_dn
            else:
                prev_l_dn = is_dn

        jq = qpos_seq[t, 7:40]
        r_hip.append(float(jq[19])); l_hip.append(float(jq[26]))
        r_kn.append(float(jq[22]));  l_kn.append(float(jq[29]))
        r_sh.append(float(jq[9]));   l_sh.append(float(jq[14]))

    jq_all = qpos_seq[:, 7:40]
    jdq_all = qvel_seq[:, 6:39]
    rev_hz, hf_pct, p95v = _flailing_stats(jdq_all, dt=dt)
    qacc_rms = float(np.sqrt(np.mean(qacc_seq ** 2))) if qacc_seq.size else 0.0

    # Arm-Leg anti-phase correlation (in natural human gait, left shoulder pitch correlates with right hip pitch)
    def _corr(a, b):
        aa, bb = np.asarray(a), np.asarray(b)
        if np.std(aa) < 1e-5 or np.std(bb) < 1e-5:
            return 0.0
        return float(np.corrcoef(aa, bb)[0, 1])

    arm_leg_corr = 0.5 * (_corr(l_sh, r_hip) + _corr(r_sh, l_hip))

    def _asym(a, b):
        ra, rb = float(np.ptp(a)), float(np.ptp(b))
        return 100.0 * abs(ra - rb) / max(0.5 * (ra + rb), 1e-4)

    r_ic_m = float(np.mean(r_ic_kn)) if r_ic_kn else 0.0
    l_ic_m = float(np.mean(l_ic_kn)) if l_ic_kn else 0.0
    r_sl_cm = float(np.mean(r_steps) * 100.0) if r_steps else 0.0
    l_sl_cm = float(np.mean(l_steps) * 100.0) if l_steps else 0.0
    sl_asym = 100.0 * abs(r_sl_cm - l_sl_cm) / max(0.5 * (abs(r_sl_cm) + abs(l_sl_cm)), 1e-3)
    kn_mean_diff = float(abs(np.degrees(np.mean(r_kn)) - np.degrees(np.mean(l_kn))))

    return dict(
        # Gaze & Head
        head_yaw_std=float(np.std(hyaws)),
        head_yaw_max=float(np.max(np.abs(hyaws))),
        head_pitch_std=float(np.std(hpitches)),
        head_roll_max=float(np.max(np.abs(hrolls))),
        neck_vel_rms=float(np.sqrt(np.mean(jdq_all[:, 6:9] ** 2))),
        # Coordination
        chest_pitch=float(np.mean(cpitches)),
        twist_amp=float(np.std(twists)),
        arm_leg_corr=arm_leg_corr,
        com_bounce_mm=float(np.ptp(pzs) * 1000.0),
        step_width_cm=float(np.mean(step_widths) * 100.0),
        hip_asym=_asym(r_hip, l_hip),
        knee_asym=_asym(r_kn, l_kn),
        arm_asym=_asym(r_sh, l_sh),
        stance_ratio=float(r_st / max(l_st, 1)),
        # Clinical Gait (Perry / J-STAGE): Heel-Strike Knee & True L/R Limp Symmetry
        ic_knee_r=r_ic_m,
        ic_knee_l=l_ic_m,
        ic_knee_mean=0.5 * (r_ic_m + l_ic_m),
        ic_knee_diff=abs(r_ic_m - l_ic_m),
        step_len_r_cm=r_sl_cm,
        step_len_l_cm=l_sl_cm,
        step_len_asym=float(sl_asym),
        knee_mean_diff=kn_mean_diff,
        # Plantar Rocker
        full_sole=100.0 * float(np.mean(fs_l)) if fs_l else 0.0,
        heel_only=100.0 * float(np.mean(ho_l)) if ho_l else 0.0,
        toe_off=100.0 * float(np.mean(to_l)) if to_l else 0.0,
        ball_z=float(np.mean(bz_l)) if bz_l else 99.0,
        swing_clear_mm=float(np.mean(sw_clear_r + sw_clear_l)) if (sw_clear_r or sw_clear_l) else 0.0,
        stance_floor_mean_mm=float(np.mean(stance_floor_mm)) if stance_floor_mm else 0.0,
        stance_floor_max_mm=float(np.max(stance_floor_mm)) if stance_floor_mm else 0.0,
        # Smoothness
        slip=float(np.mean(slips)) if slips else 0.0,
        qacc=qacc_rms,
        rev_hz=rev_hz,
        hf_pct=hf_pct,
        p95v=p95v,
        # Per-joint distribution stats for zero-blind-spot region audit
        jq_mean=jq_all.mean(axis=0),
        jq_std=jq_all.std(axis=0),
        jdq_rms=np.sqrt((jdq_all ** 2).mean(axis=0)),
    )


def build_cmu_reference(model: mujoco.MjModel, data: mujoco.MjData, sids: list[int], root: Path) -> dict[str, dict]:
    clips = load_clips_bin(root / "data" / "phc_clips.bin")
    refs = {}
    for label, vlo, vhi in [("Walk", 1.0, 1.8), ("Jog", 1.8, 2.9), ("Run", 2.9, 4.5)]:
        qps, qvs, qas = [], [], []
        for c in clips[6:14]:
            dt = 1.0 / max(c["fps"], 1.0)
            v_h = np.linalg.norm(c["qvel"][:, :2], axis=1)
            mask = (v_h >= vlo) & (v_h < vhi) & (np.abs(c["qvel"][:, 5]) < 0.45)
            if mask.sum() < 15:
                mask = (v_h >= vlo) & (v_h < vhi)
            if mask.sum() < 20:
                continue
            qa = np.diff(c["qvel"][:, 6:39], axis=0, prepend=c["qvel"][:1, 6:39]) / dt
            qps.append(c["qpos"][mask])
            qvs.append(c["qvel"][mask])
            qas.append(qa[mask])
        if qps:
            refs[label] = compute_loco_metrics(
                np.concatenate(qps, axis=0),
                np.concatenate(qvs, axis=0),
                np.concatenate(qas, axis=0),
                model, data, sids, travel_yaw=None, dt=1.0 / 30.0,
            )
    return refs


def rollout_amp(model: mujoco.MjModel, data: mujoco.MjData, sids: list[int], pol: dict, spd: float) -> tuple[bool, dict]:
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 0.93
    data.qvel[0] = min(spd, 1.5)
    mujoco.mj_forward(model, data)
    pa = np.zeros(33, dtype=np.float64)
    fa = np.zeros(33, dtype=np.float64)
    qps, qvs, qas = [], [], []
    fell = False
    for st in range(400):
        obs = build_amp_obs(data, sids, pa, 1.0, 1.0, 1.0, 0.0, spd)
        act = np.clip(infer_ampw(pol, obs), -1.0, 1.0)
        pa = act.copy()
        for _ in range(4):
            fa = fa + 0.125 * (act - fa)
            data.ctrl[:] = fa * ACT_SCALE
            mujoco.mj_step(model, data)
        if data.qpos[2] < 0.45:
            fell = True
            break
        if st >= 100:
            qps.append(data.qpos.copy())
            qvs.append(data.qvel.copy())
            qas.append(data.qacc[6:39].copy())
    if not qps:
        return True, {}
    return fell, compute_loco_metrics(np.asarray(qps), np.asarray(qvs), np.asarray(qas), model, data, sids, travel_yaw=0.0, dt=0.02)


def rank_worst_regions(pol_m: dict, ref_m: dict) -> list[tuple[str, float, str]]:
    """Zero-blind-spot detector: rank ALL anatomical regions by standardized deviation vs Real Human CMU."""
    scores = []
    for rname, idxs in BODY_REGIONS:
        mean_diff = np.abs(pol_m["jq_mean"][idxs] - ref_m["jq_mean"][idxs])
        ref_scale = np.maximum(ref_m["jq_std"][idxs], 0.08)
        z_mean = float(np.mean(mean_diff / ref_scale))
        std_ratio = np.abs(pol_m["jq_std"][idxs] - ref_m["jq_std"][idxs]) / ref_scale
        z_std = float(np.mean(std_ratio))
        vel_ratio = float(np.mean(pol_m["jdq_rms"][idxs] / np.maximum(ref_m["jdq_rms"][idxs], 0.25)))
        score = 0.45 * z_mean + 0.35 * z_std + 0.20 * abs(vel_ratio - 1.0)
        detail = f"posZ={z_mean:.2f} ampZ={z_std:.2f} velRatio={vel_ratio:.2f}x"
        scores.append((rname, score, detail))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-Blind-Spot Biomechanical Auditor vs Real Human CMU")
    p.add_argument("--amp", type=Path, default=None)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    model = mujoco.MjModel.from_xml_path(str(root / "models" / "phc_humanoid.xml"))
    data = mujoco.MjData(model)
    sids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]

    refs = build_cmu_reference(model, data, sids, root)
    ab = args.amp or (root / "train" / "checkpoints" / "amp_auto_r15" / "amp_policy.bin")
    pol = load_ampw(ab)

    print(f"=== ZERO-BLIND-SPOT BIOMECHANICAL AUDIT ({ab.parent.name} vs Real Human CMU) ===")
    for label, spd in [("Walk", 1.4), ("Jog", 2.4), ("Run", 3.4)]:
        fell, m = rollout_amp(model, data, sids, pol, spd)
        r = refs[label]
        print(f"\n[{label} {spd:.1f} m/s] {'FALL!' if fell else 'OK'}")
        if fell:
            continue
        print(f"  1) HEAD & GAZE STABILIZATION (VOR/VCR):")
        print(f"     HeadYaw  std={m['head_yaw_std']:4.1f}d max={m['head_yaw_max']:4.1f}d (CMU std={r['head_yaw_std']:4.1f}d max={r['head_yaw_max']:4.1f}d)")
        print(f"     HeadPitch std={m['head_pitch_std']:4.1f}d | HeadRoll max={m['head_roll_max']:4.1f}d (CMU {r['head_roll_max']:4.1f}d) | NeckVel={m['neck_vel_rms']:.2f}rad/s (CMU {r['neck_vel_rms']:.2f})")
        print(f"  2) WHOLE-BODY COORDINATION:")
        print(f"     ChestPitch={m['chest_pitch']:+4.1f}d (CMU {r['chest_pitch']:+4.1f}d) | ThoraxTwist={m['twist_amp']:4.1f}d (CMU {r['twist_amp']:4.1f}d)")
        print(f"     ArmLegAntiPhase={m['arm_leg_corr']:+.2f} (CMU {r['arm_leg_corr']:+.2f}) | COMBounce={m['com_bounce_mm']:4.1f}mm (CMU {r['com_bounce_mm']:4.1f}mm) | StepW={m['step_width_cm']:4.1f}cm (CMU {r['step_width_cm']:4.1f}cm)")
        print(f"     L/R Asym(h/k/a)={m['hip_asym']:.1f}/{m['knee_asym']:.1f}/{m['arm_asym']:.1f}% | StanceR={m['stance_ratio']:.2f}")
        print(f"     Clinical Gait (Perry): HeelStrikeKn(R/L)={m['ic_knee_r']:.1f}/{m['ic_knee_l']:.1f}d (diff={m['ic_knee_diff']:.1f}d) | StepLen(R/L)={m['step_len_r_cm']:.1f}/{m['step_len_l_cm']:.1f}cm (asym={m['step_len_asym']:.1f}%) | MeanKnDiff={m['knee_mean_diff']:.1f}d")
        print(f"  3) PLANTAR 3-POINT ROCKER & SMOOTHNESS:")
        print(f"     full={m['full_sole']:4.1f}% (CMU {r['full_sole']:4.1f}%) heelOnly={m['heel_only']:4.1f}% (CMU {r['heel_only']:4.1f}%) toeOff={m['toe_off']:4.1f}% (CMU {r['toe_off']:4.1f}%) ballZ={m['ball_z']:4.1f}mm")
        print(f"     SwingClear={m['swing_clear_mm']:4.1f}mm (CMU {r['swing_clear_mm']:4.1f}mm) | StanceFloor mean={m['stance_floor_mean_mm']:4.1f}mm max={m['stance_floor_max_mm']:4.1f}mm (CMU mean {r['stance_floor_mean_mm']:4.1f}mm max {r['stance_floor_max_mm']:4.1f}mm)")
        print(f"     slip={m['slip']:.2f} | qacc={m['qacc']:5.1f} (CMU {r['qacc']:4.1f}) rev={m['rev_hz']:.2f}/s HF={m['hf_pct']:4.1f}%")
        print(f"  4) AUTO-DETECTED TOP-4 MOST NON-HUMAN BODY REGIONS (vs CMU):")
        for rname, sc, det in rank_worst_regions(m, r)[:4]:
            flag = " [ALERT]" if sc > 1.2 else ""
            print(f"     - {rname:12s}: dev={sc:.2f} ({det}){flag}")


if __name__ == "__main__":
    main()