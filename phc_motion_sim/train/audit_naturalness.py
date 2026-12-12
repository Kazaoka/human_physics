"""Objective Biomechanical Naturalness Auditor (Sim Policies vs Real Human CMU Mocap).

Computes hard, quantitative, human-verifiable naturalness metrics — NEVER relying on PASS/FAIL alone:
  1) GET-UP NATURALNESS:
     - sole_flat_pct   : % of grounded foot frames with sole flat on floor (R_foot[2,2] > 0.85, i.e. <32 deg tilt)
     - foot_pitch_deg  : mean grounded foot sole tilt angle (deg from horizontal; real human < 18 deg)
     - toe_point_pct   : % of grounded foot frames with extreme downward toe-pointing (R_foot[2,0] < -0.50)
     - foot_bangs      : number of distinct floor impact events per foot during rise (real human 1-3, chatter > 8)
     - mean_slip_mps   : mean grounded horizontal foot slip speed (m/s; real human < 0.20 m/s)
     - qacc_rms        : joint acceleration RMS (rad/s^2; real human < 75, jerky > 150)
     - end_pz & end_kn : final upright pelvis height (target >= 0.88m) & final knee bend (target < 25 deg)
     - bridge_pz       : max belly-up hip-bridge height (target < 0.30m)
  2) STRAIGHT WALKING / RUNNING SYMMETRY & NATURALNESS:
     - lr_hip_sym_pct  : L/R hip_y ROM asymmetry % (real human < 8%)
     - lr_knee_sym_pct : L/R knee ROM asymmetry % (real human < 8%)
     - lr_arm_sym_pct  : L/R shoulder_y ROM asymmetry % (real human < 12%)
     - stance_ratio    : L_stance / R_stance duration ratio (real human 0.94..1.06)
     - head_pitch_deg  : mean & max head-over-pelvis pitch (real human walk < 6 deg)
     - head_roll_deg   : mean & max head-over-pelvis roll (real human walk < 4 deg)
     - sole_flat_pct   : % of grounded stance frames with flat sole
     - mean_slip_mps   : grounded foot slip speed (m/s)
     - qacc_rms        : joint acceleration RMS (rad/s^2; real human walk ~ 45-75)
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
    load_getw,
)


def audit_real_mocap_getup(model, data, clips_bin: Path) -> None:
    rf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
    lf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
    sids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    buf = clips_bin.read_bytes()
    n_clips, nq, nv, kd = struct.unpack_from("<IIII", buf, 4)
    off = 20
    sole_flats, pitches, toe_pts, qaccs = [], [], [], []
    for _ in range(n_clips):
        nf, dt = struct.unpack_from("<If", buf, off); off += 8
        qpos = np.frombuffer(buf, dtype="<f4", count=nf * nq, offset=off).reshape(nf, nq).astype(np.float64); off += nf * nq * 4
        qvel = np.frombuffer(buf, dtype="<f4", count=nf * nv, offset=off).reshape(nf, nv).astype(np.float64); off += nf * nv * 4
        off += nf * kd * 4
        qacc = np.diff(qvel[:, 6:39], axis=0) / max(dt, 1e-3)
        qaccs.append(float(np.sqrt(np.mean(qacc ** 2))))
        for t in range(nf):
            data.qpos[:] = qpos[t]
            mujoco.mj_forward(model, data)
            for bid, sid in ((rf_bid, sids[7]), (lf_bid, sids[9])):
                if data.site_xpos[sid][2] < 0.10:
                    Rf = data.xmat[bid].reshape(3, 3)
                    sole_flats.append(float(Rf[2, 2] > 0.85))
                    pitches.append(float(np.rad2deg(np.arccos(np.clip(Rf[2, 2], -1.0, 1.0)))))
                    toe_pts.append(float(Rf[2, 0] < -0.50))
    print(
        f"[GROUND TRUTH: Real Human CMU Get-Up ({n_clips} clips)] "
        f"sole_flat={100*np.mean(sole_flats):5.1f}% | foot_tilt={np.mean(pitches):4.1f}deg | "
        f"toe_point={100*np.mean(toe_pts):4.1f}% | qacc={np.mean(qaccs):5.1f} rad/s^2"
    )


def audit_getup_policy(model, data, getup_bin: Path) -> dict:
    pol = load_getw(getup_bin)
    obs_dim = int(pol["obs_dim"])
    sids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    rf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
    lf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_foot")

    poses = [
        ("SupineFaceUp",  -1.55,  0.05, 0.28),
        ("ProneFaceDown",  1.55,  0.05, 0.28),
        ("LeftSide",       0.10,  1.50, 0.28),
        ("RightSide",     -0.10, -1.50, 0.28),
        ("AllFours",       1.25,  0.00, 0.36),
        ("CrouchStumble",  0.55,  0.20, 0.48),
    ]

    print(f"\n=== OBJECTIVE GET-UP NATURALNESS AUDIT ({getup_bin.parent.name}, obs={obs_dim}D) ===")
    all_sf, all_pt, all_tp, all_bg, all_sl, all_qa, all_pz, all_ek = [], [], [], [], [], [], [], []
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
        r_was_down = bool(prf[2] < 0.07)
        l_was_down = bool(plf[2] < 0.07)
        bangs = 0
        sole_flats, pitches, toe_pts, slips, qaccs = [], [], [], [], []
        streak = 0
        stood_t = None
        max_br = 0.0

        for st in range(300):
            obs = build_getup_obs(data, sids, pa, 1.0, 1.0, 1.0, goal_yaw=0.0, obs_dim=obs_dim)
            act = np.clip(infer_getw(pol, obs), -1.0, 1.0)
            pa = act.copy()
            for _ in range(PHYSICS_SUBSTEPS):
                fa += MUSCLE_ALPHA * (act - fa)
                data.ctrl[:] = fa * ACT_SCALE
                mujoco.mj_step(model, data)
                qaccs.append(float(np.mean(data.qacc[6:39] ** 2)))

            rf = data.site_xpos[sids[7]]
            lf = data.site_xpos[sids[9]]
            pz_now = float(data.qpos[2])
            r_down = bool(rf[2] < 0.08)
            l_down = bool(lf[2] < 0.08)
            if r_down and not r_was_down:
                bangs += 1
            if l_down and not l_was_down:
                bangs += 1
            r_was_down, l_was_down = r_down, l_down

            # Measure ALL near-floor / weight-bearing foot frames (z < 0.22m when rising/standing) so ballerina tiptoeing (z~0.14m) can NEVER hide!
            for bid, fpos, prev_f in ((rf_bid, rf, prf), (lf_bid, lf, plf)):
                if fpos[2] < 0.22 and pz_now > 0.30:
                    Rf = data.xmat[bid].reshape(3, 3)
                    sole_flats.append(float(Rf[2, 2] > 0.85 and fpos[2] < 0.065))
                    pitches.append(float(np.rad2deg(np.arccos(np.clip(Rf[2, 2], -1.0, 1.0)))))
                    toe_pts.append(float(Rf[2, 0] < -0.45))
                    if fpos[2] < 0.17:
                        slips.append(float(np.hypot(fpos[0] - prev_f[0], fpos[1] - prev_f[1]) * 50.0))
            prf = rf.copy()
            plf = lf.copy()

            R = _quat_to_mat(data.qpos[3:7])
            pz = float(data.qpos[2])
            cz = float(data.site_xpos[sids[1]][2])
            if R[2, 0] > 0.35 and R[2, 2] < 0.72 and cz < pz + 0.16:
                max_br = max(max_br, pz)
            if pz > 0.76 and R[2, 2] > 0.85:
                streak += 1
                if streak == 20 and stood_t is None:
                    stood_t = (st + 1) * CONTROL_DT
            else:
                streak = 0

        end_pz = float(data.qpos[2])
        end_kn = float(0.5 * (np.rad2deg(data.qpos[7 + 22]) + np.rad2deg(data.qpos[7 + 29])))
        sf = 100.0 * float(np.mean(sole_flats)) if sole_flats else 0.0
        pt = float(np.mean(pitches)) if pitches else 90.0
        tp = 100.0 * float(np.mean(toe_pts)) if toe_pts else 100.0
        sl = float(np.mean(slips)) if slips else 9.9
        qa = float(np.sqrt(np.mean(qaccs)))
        ok = stood_t is not None and end_pz > 0.76
        passed += int(ok)
        all_sf.append(sf); all_pt.append(pt); all_tp.append(tp); all_bg.append(bangs)
        all_sl.append(sl); all_qa.append(qa); all_pz.append(end_pz); all_ek.append(end_kn)
        print(
            f"  {pname:14s} | {'PASS' if ok else 'FAIL'} | sole_flat={sf:5.1f}% | tilt={pt:4.1f}deg | "
            f"toe_pt={tp:4.1f}% | bangs={bangs:2d} | slip={sl:.2f}m/s | qacc={qa:5.1f} | end_pz={end_pz:.2f}m | end_knee={end_kn:4.1f}deg"
        )

    summary = dict(
        passed=passed, sole_flat=float(np.mean(all_sf)), foot_tilt=float(np.mean(all_pt)),
        toe_point=float(np.mean(all_tp)), bangs=float(np.mean(all_bg)), slip=float(np.mean(all_sl)),
        qacc=float(np.mean(all_qa)), end_pz=float(np.mean(all_pz)), end_knee=float(np.mean(all_ek)),
    )
    print(
        f"--> GET-UP SUMMARY: {passed}/6 | sole_flat={summary['sole_flat']:.1f}% (target >=80%) | "
        f"tilt={summary['foot_tilt']:.1f}deg (<=18) | toe_pt={summary['toe_point']:.1f}% (<=5%) | "
        f"bangs={summary['bangs']:.1f} (<=4) | slip={summary['slip']:.2f}m/s (<=0.25) | "
        f"qacc={summary['qacc']:.1f} (<=90) | end_pz={summary['end_pz']:.2f}m (>=0.88) | end_knee={summary['end_knee']:.1f}deg (<=22)"
    )
    return summary


def audit_amp_policy(model, data, amp_bin: Path) -> dict:
    pol = load_ampw(amp_bin)
    sids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    rf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
    lf_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_foot")

    print(f"\n=== OBJECTIVE WALKING/RUNNING SYMMETRY & NATURALNESS AUDIT ({amp_bin.parent.name}) ===")
    res_walk = {}
    for label, spd in [("Walk 1.4m/s", 1.4), ("Run  2.8m/s", 2.8)]:
        mujoco.mj_resetData(model, data)
        data.qpos[2] = 0.93
        data.qvel[0] = min(spd, 1.4)
        mujoco.mj_forward(model, data)
        pa = np.zeros(33, dtype=np.float64)
        fa = np.zeros(33, dtype=np.float64)
        prf = data.site_xpos[sids[7]].copy()
        plf = data.site_xpos[sids[9]].copy()

        r_hip, l_hip, r_kn, l_kn, r_sh, l_sh = [], [], [], [], [], []
        r_st = l_st = 0
        hp, hr, pzs, slips, qaccs, sole_flats = [], [], [], [], [], []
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

            rf = data.site_xpos[sids[7]]
            lf = data.site_xpos[sids[9]]
            if st >= 100:
                r_hip.append(data.qpos[7 + 19]); l_hip.append(data.qpos[7 + 26])
                r_kn.append(data.qpos[7 + 22]);  l_kn.append(data.qpos[7 + 29])
                r_sh.append(data.qpos[7 + 9]);   l_sh.append(data.qpos[7 + 14])
                r_d = rf[2] < 0.08
                l_d = lf[2] < 0.08
                r_st += int(r_d); l_st += int(l_d)
                for bid, fpos, prev_f, is_d in ((rf_bid, rf, prf, r_d), (lf_bid, lf, plf, l_d)):
                    if is_d:
                        Rf = data.xmat[bid].reshape(3, 3)
                        sole_flats.append(float(Rf[2, 2] > 0.85))
                        slips.append(float(np.hypot(fpos[0] - prev_f[0], fpos[1] - prev_f[1]) * 50.0))
                R = _quat_to_mat(data.qpos[3:7])
                ch, sh = R[0, 0], R[1, 0]
                hn = max(np.hypot(ch, sh), 1e-5); ch /= hn; sh /= hn
                hv = data.site_xpos[sids[0]] - data.qpos[0:3]
                hx = ch * hv[0] + sh * hv[1]; hy = -sh * hv[0] + ch * hv[1]; hz = hv[2]
                hp.append(np.rad2deg(np.arctan2(hx, hz)))
                hr.append(np.rad2deg(np.arctan2(hy, hz)))
                pzs.append(float(data.qpos[2]))
            prf = rf.copy(); plf = lf.copy()

        def asym_pct(a, b):
            ra = np.ptp(a); rb = np.ptp(b)
            return 100.0 * abs(ra - rb) / max(0.5 * (ra + rb), 1e-4)

        hip_a = asym_pct(r_hip, l_hip)
        kn_a = asym_pct(r_kn, l_kn)
        arm_a = asym_pct(r_sh, l_sh)
        st_r = l_st / max(r_st, 1)
        qa = float(np.sqrt(np.mean(qaccs)))
        sf = 100.0 * float(np.mean(sole_flats)) if sole_flats else 0.0
        sl = float(np.mean(slips)) if slips else 9.9
        print(
            f"  {label} | L/R Asym: hip={hip_a:4.1f}% knee={kn_a:4.1f}% arm={arm_a:4.1f}% stanceRatio={st_r:.2f} | "
            f"Pitch={np.mean(hp):+.1f}deg Roll={np.mean(hr):+.1f}deg(max {np.max(np.abs(hr)):.1f}) | "
            f"pz={np.mean(pzs):.2f}m | sole_flat={sf:4.1f}% | slip={sl:.2f}m/s | qacc={qa:5.1f}"
        )
        if "Walk" in label:
            res_walk = dict(hip_asym=hip_a, knee_asym=kn_a, arm_asym=arm_a, stance_ratio=st_r, qacc=qa, slip=sl, pz=float(np.mean(pzs)))
    return res_walk


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--getup-bin", type=Path, default=None)
    p.add_argument("--amp-bin", type=Path, default=None)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    model = mujoco.MjModel.from_xml_path(str(root / "models" / "phc_humanoid.xml"))
    data = mujoco.MjData(model)

    if (root / "data" / "getup_clips.bin").exists():
        audit_real_mocap_getup(model, data, root / "data" / "getup_clips.bin")

    gb = args.getup_bin or (root / "train" / "checkpoints" / "getup_amp_v1" / "getup_policy.bin")
    ab = args.amp_bin or (root / "train" / "checkpoints" / "amp_upright_v16" / "amp_policy.bin")
    if gb.exists():
        audit_getup_policy(model, data, gb)
    if ab.exists():
        audit_amp_policy(model, data, ab)


if __name__ == "__main__":
    main()
