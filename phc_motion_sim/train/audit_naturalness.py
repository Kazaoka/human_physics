"""Objective Human-Calibrated Biomechanical Naturalness Auditor (Sim vs Real Human CMU Mocap).

Directly measures every visual naturalness criterion against real human CMU mocap ground truth:
  1) FOOT ROCKER & PLANTAR CONTACT (catches heel-only shuffling & floating forefoot/toes!):
     - full_sole_pct : % of stance frames with BOTH heel (<32mm) AND ball-of-foot (<32mm) planted
     - heel_only_pct : % of stance frames with heel down (<32mm) while ball-of-foot floats (>42mm)
     - toe_off_pct   : % of stance frames with active forefoot/toe push-off (ball <35mm, heel >42mm)
     - ball_z_mm     : mean height of ball-of-foot (metatarsal) during stance (mm)
  2) SPEED-APPROPRIATE TRUNK LEAN (Walk 1.4 / Jog 2.4 / Run 3.4 m/s):
     - chest_pitch   : forward lean angle of pelvis->chest vector (deg) vs real human CMU mocap
     - head_roll     : lateral sway (deg)
  3) FLAILING / FRANTICNESS ("バタバタ度") METRICS (Get-Up & Locomotion):
     - qacc_rms      : joint acceleration RMS (rad/s^2; real human Get-Up ~22, Walk ~35)
     - rev_hz        : mean joint-velocity sign reversals/sec across 16 primary limb DOFs (flailing!)
     - hf_pct        : % of joint velocity FFT power above 3.0 Hz (chatter/tremor energy!)
     - p95_qvel      : 95th-percentile limb joint speed (rad/s)
  4) L/R SYMMETRY, SLIP, BANGS & POSTURE:
     - hip/knee/arm asym %, stanceRatio, sole_flat %, foot_tilt deg, bangs, slip m/s, end_pz, end_knee
"""

from __future__ import annotations

import argparse
from pathlib import Path
import struct

import mujoco
import numpy as np

from eval_amp import (
    ACT_SCALE,
    CONTROL_DT,
    KEYPOINT_SITES,
    MUSCLE_ALPHA,
    PHYSICS_SUBSTEPS,
    _quat_to_mat,
    build_obs as build_amp_obs,
    infer_ampw,
    load_ampw,
)
from eval_getup_recovery import (
    _euler_zyx_quat,
    build_getup_obs,
    infer_getw,
    infer_getw_staged,
    load_getw,
)
from muscle_biomech import compute_muscle_metrics_np

# 3-point plantar landmarks matching phc_humanoid.xml (r_foot_geom pos=0.035 0 -0.026 size=0.082 0.044 0.024)
HEEL_LOCAL = np.array([-0.047, 0.0, -0.050], dtype=np.float64)
BALL_LOCAL = np.array([+0.117, 0.0, -0.050], dtype=np.float64)
TOE_LOCAL  = np.array([+0.066, 0.0, -0.018], dtype=np.float64)

# 16 primary limb DOFs (both shoulders y/x, elbows, both hips y/x, knees, ankles y)
LIMB_DOFS = [9, 10, 12, 14, 15, 17, 19, 20, 22, 23, 26, 27, 29, 30]


def foot_landmarks(data, foot_bid: int, toe_bid: int):
    Rf = data.xmat[foot_bid].reshape(3, 3)
    pf = data.xpos[foot_bid]
    heel_w = pf + Rf @ HEEL_LOCAL
    ball_w = pf + Rf @ BALL_LOCAL
    Rt = data.xmat[toe_bid].reshape(3, 3)
    pt = data.xpos[toe_bid]
    toe_w = pt + Rt @ TOE_LOCAL
    return Rf, heel_w, ball_w, toe_w


def compute_flailing_metrics(qvel_traj: np.ndarray, dt: float) -> tuple[float, float, float]:
    """Compute (rev_hz, hf_pct, p95_qvel) on (T, 33) joint velocity trajectory."""
    if qvel_traj.shape[0] < 16:
        return 0.0, 0.0, 0.0
    v = qvel_traj[:, LIMB_DOFS]
    T = v.shape[0]
    dur = T * dt
    # Sign reversals/sec with 0.35 rad/s deadband (ignores tiny micro-noise near zero)
    revs = 0
    for j in range(v.shape[1]):
        s = 0
        for t in range(T):
            val = v[t, j]
            if val > 0.35:
                if s == -1:
                    revs += 1
                s = 1
            elif val < -0.35:
                if s == 1:
                    revs += 1
                s = -1
    rev_hz = revs / (v.shape[1] * max(dur, 1e-3))

    # FFT high-frequency (> 3.0 Hz) power fraction
    freqs = np.fft.rfftfreq(T, d=dt)
    spec = np.abs(np.fft.rfft(v - v.mean(axis=0, keepdims=True), axis=0)) ** 2
    tot_p = float(spec.sum()) + 1e-9
    hf_p = float(spec[freqs > 3.0].sum())
    hf_pct = 100.0 * hf_p / tot_p
    p95 = float(np.percentile(np.abs(v), 95))
    return rev_hz, hf_pct, p95


def audit_real_mocap(model, data, root: Path) -> None:
    rf_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
    lf_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
    rt_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_toe")
    lt_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_toe")
    sids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]

    print("=== REAL HUMAN CMU MOCAP GROUND TRUTH ===")
    getup_bin = root / "data" / "getup_clips.bin"
    if getup_bin.exists():
        buf = getup_bin.read_bytes()
        n_clips, nq, nv, kd = struct.unpack_from("<IIII", buf, 4)
        off = 20
        sfs, fss, qas, revs, hfs, p95s = [], [], [], [], [], []
        for _ in range(n_clips):
            nf, dt = struct.unpack_from("<If", buf, off); off += 8
            qp = np.frombuffer(buf, dtype="<f4", count=nf * nq, offset=off).reshape(nf, nq).astype(np.float64); off += nf * nq * 4
            qv = np.frombuffer(buf, dtype="<f4", count=nf * nv, offset=off).reshape(nf, nv).astype(np.float64); off += nf * nv * 4
            off += nf * kd * 4
            qa = np.diff(qv[:, 6:39], axis=0) / max(dt, 1e-3)
            qas.append(float(np.sqrt(np.mean(qa ** 2))))
            rv, hf, p9 = compute_flailing_metrics(qv[:, 6:39], dt)
            revs.append(rv); hfs.append(hf); p95s.append(p9)
            for t in range(nf):
                data.qpos[:] = qp[t]; mujoco.mj_forward(model, data)
                for fb, tb in ((rf_b, rt_b), (lf_b, lt_b)):
                    Rf, hw, bw, tw = foot_landmarks(data, fb, tb)
                    if min(hw[2], bw[2], tw[2]) < 0.045:
                        sfs.append(float(Rf[2, 2] > 0.85))
                        fss.append(float(hw[2] < 0.035 and bw[2] < 0.035))
        print(
            f"  [CMU Get-Up ({n_clips} clips)] sole_flat={100*np.mean(sfs):4.1f}% full_sole={100*np.mean(fss):4.1f}% | "
            f"qacc={np.mean(qas):5.1f} | rev={np.mean(revs):.2f}/s | HF>3Hz={np.mean(hfs):4.1f}% | p95_vel={np.mean(p95s):.2f}rad/s"
        )

    phc_bin = root / "data" / "phc_clips.bin"
    if phc_bin.exists():
        buf = phc_bin.read_bytes()
        n_clips, nq, nv, kd = struct.unpack_from("<IIII", buf, 4)
        off = 20
        buckets = {"Walk(1.0-1.8)": [], "Jog (1.8-2.9)": [], "Run (2.9-4.5)": []}
        for cid in range(n_clips):
            nf, dt = struct.unpack_from("<If", buf, off); off += 8
            qp = np.frombuffer(buf, dtype="<f4", count=nf * nq, offset=off).reshape(nf, nq).astype(np.float64); off += nf * nq * 4
            qv = np.frombuffer(buf, dtype="<f4", count=nf * nv, offset=off).reshape(nf, nv).astype(np.float64); off += nf * nv * 4
            off += nf * kd * 4
            if not (6 <= cid <= 13) or nf < 30:
                continue
            spd = float(np.mean(np.hypot(qv[:, 0], qv[:, 1])))
            bname = "Walk(1.0-1.8)" if spd < 1.8 else ("Jog (1.8-2.9)" if spd < 2.9 else "Run (2.9-4.5)")
            qa = float(np.sqrt(np.mean((np.diff(qv[:, 6:39], axis=0) / max(dt, 1e-3)) ** 2)))
            rv, hf, p9 = compute_flailing_metrics(qv[:, 6:39], dt)
            fs_l, ho_l, to_l, bz_l, cp_l = [], [], [], [], []
            for t in range(nf):
                data.qpos[:] = qp[t]; mujoco.mj_forward(model, data)
                R = _quat_to_mat(data.qpos[3:7])
                ch, sh = R[0, 0], R[1, 0]; hn = max(np.hypot(ch, sh), 1e-5); ch /= hn; sh /= hn
                cv = data.site_xpos[sids[1]] - data.qpos[0:3]
                cx = ch * cv[0] + sh * cv[1]; cz = cv[2]
                cp_l.append(np.rad2deg(np.arctan2(cx, cz)))
                for fb, tb in ((rf_b, rt_b), (lf_b, lt_b)):
                    Rf, hw, bw, tw = foot_landmarks(data, fb, tb)
                    if min(hw[2], bw[2], tw[2]) < 0.040:
                        fs_l.append(float(hw[2] < 0.035 and bw[2] < 0.035))
                        ho_l.append(float(hw[2] < 0.035 and bw[2] > 0.042))
                        to_l.append(float(bw[2] < 0.038 and hw[2] > 0.042))
                        bz_l.append(bw[2] * 1000.0)
            buckets[bname].append((np.mean(fs_l)*100, np.mean(ho_l)*100, np.mean(to_l)*100, np.mean(bz_l), np.mean(cp_l), qa, rv, hf))
        for bname, vals in buckets.items():
            if vals:
                arr = np.mean(vals, axis=0)
                print(
                    f"  [CMU {bname}] full_sole={arr[0]:4.1f}% heel_only={arr[1]:4.1f}% toe_off={arr[2]:4.1f}% ball_z={arr[3]:4.1f}mm | "
                    f"ChestPitch={arr[4]:+4.1f}deg | qacc={arr[5]:5.1f} | rev={arr[6]:.2f}/s | HF>3Hz={arr[7]:4.1f}%"
                )


def audit_getup_policy(model, data, getup_bin: Path | dict, verbose: bool = True) -> dict:
    if isinstance(getup_bin, dict):
        pol = getup_bin
        label_name = "in-memory"
    else:
        pol = load_getw(getup_bin)
        label_name = getup_bin.parent.name
    obs_dim = int(pol["obs_dim"])
    sids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    rf_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
    lf_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
    rt_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_toe")
    lt_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_toe")

    poses = [
        ("SupineFaceUp",  -1.55,  0.05, 0.28),
        ("ProneFaceDown",  1.55,  0.05, 0.28),
        ("LeftSide",       0.10,  1.50, 0.28),
        ("RightSide",     -0.10, -1.50, 0.28),
        ("AllFours",       1.25,  0.00, 0.36),
        ("CrouchStumble",  0.55,  0.20, 0.48),
    ]

    if verbose:
        print(f"\n=== OBJECTIVE GET-UP NATURALNESS & CALMNESS AUDIT ({label_name}, obs={obs_dim}D) ===")
    all_sf, all_fs, all_pt, all_bg, all_sl, all_qa, all_rv, all_hf, all_pz, all_ek = [], [], [], [], [], [], [], [], [], []
    all_met, all_fv, all_fat, all_tr, all_pu = [], [], [], [], []
    all_lfz, all_ekm, all_ekh, all_spl, all_yaw = [], [], [], [], []
    passed = 0
    for pname, pit, rol, z0 in poses:
        mujoco.mj_resetData(model, data)
        data.qpos[0:3] = [0.0, 0.0, z0]
        data.qpos[3:7] = _euler_zyx_quat(0.0, pit, rol)
        mujoco.mj_forward(model, data)
        for _ in range(60):
            mujoco.mj_step(model, data)

        pa = np.clip(data.qpos[7:40] / ACT_SCALE, -1.0, 1.0)
        fa = pa.copy()
        prf = data.site_xpos[sids[7]].copy()
        plf = data.site_xpos[sids[9]].copy()
        r_was_down = bool(prf[2] < 0.08)
        l_was_down = bool(plf[2] < 0.08)
        bangs = 0
        sole_flats, full_soles, pitches, slips, qaccs, qvels, taus = [], [], [], [], [], [], []
        end_rks, end_lks, end_splits, end_yaws = [], [], [], []
        max_low_fz = 0.0
        streak = 0
        stood_t = None
        g_state: dict = {"s2_cnt": 0, "in_s2": False, "steps": 0}

        for st in range(300):
            act = infer_getw_staged(pol, data, sids, pa, 1.0, 1.0, 1.0, g_state, goal_yaw=0.0)
            pa = act.copy()
            for _ in range(PHYSICS_SUBSTEPS):
                fa += MUSCLE_ALPHA * (act - fa)
                data.ctrl[:] = fa * ACT_SCALE
                mujoco.mj_step(model, data)
                qaccs.append(float(np.mean(data.qacc[6:39] ** 2)))
            qvels.append(data.qvel[6:39].copy())
            taus.append(data.actuator_force.copy())

            rf = data.site_xpos[sids[7]]
            lf = data.site_xpos[sids[9]]
            pz_now = float(data.qpos[2])
            r_down = bool(rf[2] < 0.08)
            l_down = bool(lf[2] < 0.08)
            if r_down and not r_was_down: bangs += 1
            if l_down and not l_was_down: bangs += 1
            r_was_down, l_was_down = r_down, l_down

            for fb, tb, fpos, prev_f in ((rf_b, rt_b, rf, prf), (lf_b, lt_b, lf, plf)):
                if fpos[2] < 0.22 and pz_now > 0.30:
                    Rf, hw, bw, tw = foot_landmarks(data, fb, tb)
                    sole_flats.append(float(Rf[2, 2] > 0.85 and fpos[2] < 0.065))
                    full_soles.append(float(hw[2] < 0.035 and bw[2] < 0.035))
                    pitches.append(float(np.rad2deg(np.arccos(np.clip(Rf[2, 2], -1.0, 1.0)))))
                    if fpos[2] < 0.17:
                        slips.append(float(np.hypot(fpos[0] - prev_f[0], fpos[1] - prev_f[1]) * 50.0))
            prf = rf.copy(); plf = lf.copy()

            R = _quat_to_mat(data.qpos[3:7])
            if pz_now < 0.55 and st >= 10:
                max_low_fz = max(max_low_fz, float(rf[2]), float(lf[2]))
            if st >= 275:
                end_rks.append(float(np.rad2deg(data.qpos[7 + 22])))
                end_lks.append(float(np.rad2deg(data.qpos[7 + 29])))
                end_splits.append(abs(float(np.rad2deg(data.qpos[7 + 19] - data.qpos[7 + 26]))))
                end_yaws.append(abs(float(np.rad2deg(np.arctan2(R[1, 0], R[0, 0])))))
            if pz_now > 0.76 and R[2, 2] > 0.85:
                streak += 1
                if streak == 20 and stood_t is None:
                    stood_t = (st + 1) * CONTROL_DT
            else:
                streak = 0

        end_pz = float(data.qpos[2])
        end_kn = float(0.5 * (np.rad2deg(data.qpos[7 + 22]) + np.rad2deg(data.qpos[7 + 29])))
        end_kn_min = float(min(np.mean(end_rks), np.mean(end_lks))) if end_rks else end_kn
        end_kn_hyper = float(max(0.0, 2.5 - end_kn_min))
        end_split = float(np.mean(end_splits)) if end_splits else 90.0
        end_yaw_err = float(np.mean(end_yaws)) if end_yaws else 180.0
        sf = 100.0 * float(np.mean(sole_flats)) if sole_flats else 0.0
        fs = 100.0 * float(np.mean(full_soles)) if full_soles else 0.0
        pt = float(np.mean(pitches)) if pitches else 90.0
        sl = float(np.mean(slips)) if slips else 9.9
        qa = float(np.sqrt(np.mean(qaccs)))
        rv, hf, p9 = compute_flailing_metrics(np.asarray(qvels), CONTROL_DT)
        mm = compute_muscle_metrics_np(np.asarray(taus), np.asarray(qvels), CONTROL_DT)
        ok = stood_t is not None and end_pz > 0.76
        passed += int(ok)
        all_sf.append(sf); all_fs.append(fs); all_pt.append(pt); all_bg.append(bangs)
        all_sl.append(sl); all_qa.append(qa); all_rv.append(rv); all_hf.append(hf)
        all_pz.append(end_pz); all_ek.append(end_kn)
        all_met.append(mm["metabolic_w_kg"]); all_fv.append(mm["fv_excess"])
        all_fat.append(mm["fatigue_cubic"]); all_tr.append(mm["torque_rate"]); all_pu.append(mm["peak_util"])
        all_lfz.append(max_low_fz); all_ekm.append(end_kn_min); all_ekh.append(end_kn_hyper)
        all_spl.append(end_split); all_yaw.append(end_yaw_err)
        if verbose:
            print(
                f"  {pname:14s} | {'PASS' if ok else 'FAIL'} | flat={sf:4.1f}% full={fs:4.1f}% tilt={pt:4.1f}d | "
                f"bangs={bangs:2d} slip={sl:.2f} | qacc={qa:5.1f} rev={rv:.2f}/s HF={hf:4.1f}% | "
                f"lowFz={max_low_fz:.2f}m knMin={end_kn_min:+4.1f}d split={end_split:4.1f}d yawE={end_yaw_err:5.1f}d | FV={mm['peak_util']:.2f}x"
            )

    s = dict(
        passed=passed, sole_flat=float(np.mean(all_sf)), full_sole=float(np.mean(all_fs)),
        foot_tilt=float(np.mean(all_pt)), bangs=float(np.mean(all_bg)), slip=float(np.mean(all_sl)),
        qacc=float(np.mean(all_qa)), rev_hz=float(np.mean(all_rv)), hf_pct=float(np.mean(all_hf)),
        end_pz=float(np.mean(all_pz)), end_knee=float(np.mean(all_ek)),
        metabolic_w_kg=float(np.mean(all_met)), fv_excess=float(np.mean(all_fv)),
        fatigue_cubic=float(np.mean(all_fat)), torque_rate=float(np.mean(all_tr)),
        peak_util=float(np.mean(all_pu)),
        max_low_foot_z=float(max(all_lfz)), mean_low_foot_z=float(np.mean(all_lfz)),
        min_end_knee=float(min(all_ekm)), end_knee_hyper=float(np.mean(all_ekh)),
        max_end_hip_split=float(max(all_spl)), end_hip_split=float(np.mean(all_spl)),
        yaw_err_deg=float(np.mean(all_yaw)), max_yaw_err_deg=float(max(all_yaw)),
    )
    if verbose:
        print(
            f"--> GET-UP SUMMARY: {passed}/6 | flat={s['sole_flat']:.1f}% full_sole={s['full_sole']:.1f}% tilt={s['foot_tilt']:.1f}d | "
            f"bangs={s['bangs']:.1f} slip={s['slip']:.2f} | qacc={s['qacc']:.1f} (<=65) rev={s['rev_hz']:.2f}/s HF={s['hf_pct']:.1f}% | "
            f"lowFzMax={s['max_low_foot_z']:.2f}m knMin={s['min_end_knee']:+.1f}d splitMax={s['max_end_hip_split']:.1f}d yawE={s['yaw_err_deg']:.1f}d"
        )
    return s


def audit_amp_policy(model, data, amp_bin: Path) -> dict:
    pol = load_ampw(amp_bin)
    sids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    rf_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
    lf_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
    rt_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_toe")
    lt_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_toe")

    print(f"\n=== OBJECTIVE WALK / JOG / RUN BIOMECHANICS AUDIT ({amp_bin.parent.name}) ===")
    out = {}
    for label, spd in [("Walk 1.4m/s", 1.4), ("Jog  2.4m/s", 2.4), ("Run  3.4m/s", 3.4)]:
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 0.93
        data.qvel[0] = min(spd, 1.5)
        mujoco.mj_forward(model, data)
        pa = np.zeros(33, dtype=np.float64)
        fa = np.zeros(33, dtype=np.float64)
        prf = data.site_xpos[sids[7]].copy()
        plf = data.site_xpos[sids[9]].copy()

        r_hip, l_hip, r_kn, l_kn, r_sh, l_sh = [], [], [], [], [], []
        r_st = l_st = 0
        cp_l, hr_l, pzs, slips, qaccs, qvels = [], [], [], [], [], []
        fs_l, ho_l, to_l, bz_l = [], [], [], []
        fell = False
        for st in range(400):
            obs = build_amp_obs(data, sids, pa, 1.0, 1.0, 1.0, 0.0, spd)
            act = np.clip(infer_ampw(pol, obs), -1.0, 1.0)
            pa = act.copy()
            for _ in range(PHYSICS_SUBSTEPS):
                fa += MUSCLE_ALPHA * (act - fa)
                data.ctrl[:] = fa * ACT_SCALE
                mujoco.mj_step(model, data)
                if st >= 100:
                    qaccs.append(float(np.mean(data.qacc[6:39] ** 2)))
            if data.qpos[2] < 0.45:
                fell = True
                break
            rf = data.site_xpos[sids[7]]
            lf = data.site_xpos[sids[9]]
            if st >= 100:
                qvels.append(data.qvel[6:39].copy())
                r_hip.append(data.qpos[7 + 19]); l_hip.append(data.qpos[7 + 26])
                r_kn.append(data.qpos[7 + 22]);  l_kn.append(data.qpos[7 + 29])
                r_sh.append(data.qpos[7 + 9]);   l_sh.append(data.qpos[7 + 14])
                for idx_f, (fb, tb, fpos, prev_f) in enumerate(((rf_b, rt_b, rf, prf), (lf_b, lt_b, lf, plf))):
                    Rf, hw, bw, tw = foot_landmarks(data, fb, tb)
                    is_st = min(hw[2], bw[2], tw[2]) < 0.040
                    if is_st:
                        if idx_f == 0: r_st += 1
                        else: l_st += 1
                        fs_l.append(float(hw[2] < 0.035 and bw[2] < 0.035))
                        ho_l.append(float(hw[2] < 0.035 and bw[2] > 0.042))
                        to_l.append(float(bw[2] < 0.038 and hw[2] > 0.042))
                        bz_l.append(bw[2] * 1000.0)
                        slips.append(float(np.hypot(fpos[0] - prev_f[0], fpos[1] - prev_f[1]) * 50.0))
                R = _quat_to_mat(data.qpos[3:7])
                ch, sh = R[0, 0], R[1, 0]; hn = max(np.hypot(ch, sh), 1e-5); ch /= hn; sh /= hn
                cv = data.site_xpos[sids[1]] - data.qpos[0:3]
                cx = ch * cv[0] + sh * cv[1]; cy = -sh * cv[0] + ch * cv[1]; cz = cv[2]
                cp_l.append(np.rad2deg(np.arctan2(cx, cz)))
                hr_l.append(np.rad2deg(np.arctan2(cy, cz)))
                pzs.append(float(data.qpos[2]))
            prf = rf.copy(); plf = lf.copy()

        def asym_pct(a, b):
            if not a: return 99.9
            ra = np.ptp(a); rb = np.ptp(b)
            return 100.0 * abs(ra - rb) / max(0.5 * (ra + rb), 1e-4)

        hip_a, kn_a, arm_a = asym_pct(r_hip, l_hip), asym_pct(r_kn, l_kn), asym_pct(r_sh, l_sh)
        st_r = l_st / max(r_st, 1)
        qa = float(np.sqrt(np.mean(qaccs))) if qaccs else 999.0
        rv, hf, _ = compute_flailing_metrics(np.asarray(qvels), CONTROL_DT) if qvels else (9.9, 99.0, 9.9)
        fs = 100.0 * float(np.mean(fs_l)) if fs_l else 0.0
        ho = 100.0 * float(np.mean(ho_l)) if ho_l else 100.0
        to = 100.0 * float(np.mean(to_l)) if to_l else 0.0
        bz = float(np.mean(bz_l)) if bz_l else 99.9
        sl = float(np.mean(slips)) if slips else 9.9
        cp = float(np.mean(cp_l)) if cp_l else 0.0
        hr = float(np.max(np.abs(hr_l))) if hr_l else 99.0
        pz = float(np.mean(pzs)) if pzs else 0.0
        tag = "FALL" if fell else " OK "
        print(
            f"  {label} [{tag}] | Asym(h/k/a)={hip_a:3.1f}/{kn_a:3.1f}/{arm_a:3.1f}% stR={st_r:.2f} | "
            f"full={fs:4.1f}% heelOnly={ho:4.1f}% toeOff={to:4.1f}% ballZ={bz:4.1f}mm | "
            f"ChestPitch={cp:+4.1f}d RollMax={hr:3.1f}d pz={pz:.2f}m | slip={sl:.2f} qacc={qa:5.1f} rev={rv:.2f}/s HF={hf:4.1f}%"
        )
        out[label] = dict(fell=fell, full_sole=fs, heel_only=ho, toe_off=to, ball_z=bz, chest_pitch=cp, qacc=qa, rev_hz=rv, hf_pct=hf)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--getup", "--getup-bin", dest="getup_bin", type=Path, default=None)
    p.add_argument("--amp", "--amp-bin", dest="amp_bin", type=Path, default=None)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    model = mujoco.MjModel.from_xml_path(str(root / "models" / "phc_humanoid.xml"))
    data = mujoco.MjData(model)

    audit_real_mocap(model, data, root)

    gb = args.getup_bin or (root / "train" / "checkpoints" / "getup_muscle_es_v2" / "getup_policy.bin")
    ab = args.amp_bin or (root / "train" / "checkpoints" / "amp_muscle_es_v3" / "amp_policy.bin")
    if gb.exists():
        audit_getup_policy(model, data, gb)
    if ab.exists():
        audit_amp_policy(model, data, ab)


if __name__ == "__main__":
    main()
