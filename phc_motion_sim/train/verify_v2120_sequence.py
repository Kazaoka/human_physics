"""End-to-end exact user-repro verifier for PHYSHUMAN v2.12.0:
  IDLE (2s) -> JOG (8s) -> SPR (8s) -> RUN/settle (6s) -> JOG (12s)
Matches updated MuJoCoSimulationCore.cpp logic (SetLocomotionMode reset,
1.75 m/s JOG ramp start, smooth inward spiral targetR, fenceR=5.20f).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

import diagnose_v220_issues as D
from eval_amp import KEYPOINT_SITES
from eval_jog_spr_arms_and_sym import _alternating_steps


ARCHS = [
    ("Standard", 1.00, 1.00),
    ("TallLean", 1.10, 0.88),
    ("Petite",   0.88, 0.88),
    ("Stocky",   0.92, 1.18),
]


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def run_sequence(run_bin: Path, spr_bin: Path, old_fsm: bool = False) -> dict:
    pol_dir = Path(r"d:\human_physics\android_demo\app\src\main\assets\policies")
    idle_pol = D.FastAmpw(pol_dir / "idle_policy.bin")
    stop_pol = D.FastAmpw(pol_dir / "stop_policy.bin")
    rec_pol = D.FastAmpw(pol_dir / "recovery_policy.bin")
    run_pol = D.FastAmpw(run_bin)
    spr_pol = D.FastAmpw(spr_bin)

    out = {}
    for aid, (nm, hS, wS) in enumerate(ARCHS):
        m = D.build_archetype_model(hS, wS)
        ss = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        d = mujoco.MjData(m)
        mujoco.mj_resetData(m, d)
        d.qpos[2] = 0.945 * hS
        d.qpos[3] = 1.0
        mujoco.mj_forward(m, d)

        pa = np.zeros(33, np.float32)
        fa = np.zeros(33, np.float32)
        tgt_yaw = 0.0
        ramp = 0.0
        spr_decel = 0.0
        stumble_t = 0.0
        mode = 0
        beh = "IDLE"
        use_run = False
        use_spr = False

        # (label, duration_s, target_mode)
        phases = [
            ("IDLE",    2.0, 0),
            ("JOG_1",   8.0, 1),
            ("SPR",     8.0, 2),
            ("RUN_STL", 6.0, 0),
            ("JOG_2",  12.0, 1),
        ]
        p_stats = {}
        fell_any = False

        for plabel, dur, pmode in phases:
            if pmode != mode:
                mode = pmode
                ramp = 0.0
                if mode == 2:
                    use_spr = True
                    use_run = False
                    spr_decel = 0.0
                    beh = "WANDER"
                elif mode == 1:
                    use_spr = False
                    use_run = True
                    spr_decel = 0.0
                    beh = "WANDER"
                else:
                    if beh == "WANDER":
                        beh = "STUMBLE"
                        spr_decel = 0.50 if use_spr else 0.0
                        stumble_t = 0.78 if use_spr else 0.28
                        if not use_spr:
                            use_run = False

            nsteps = int(round(dur / 0.02))
            R, L, T, SP, qlog, rh_log, lh_log = [], [], [], [], [], [], []
            cross_cnt = 0
            p_fell = False
            for s in range(nsteps):
                rot = D.quat_to_mat(d.qpos[3:7])
                if rot[2, 2] < 0.50 or d.qpos[2] < 0.48 * hS:
                    p_fell = True
                    fell_any = True
                    break
                hl = max(1e-6, math.hypot(rot[0, 0], rot[1, 0]))
                ch, sh = rot[0, 0] / hl, rot[1, 0] / hl
                cyaw = math.atan2(sh, ch)
                cx, cy_p = float(d.qpos[0]), float(d.qpos[1])
                curR = math.hypot(cx, cy_p)
                hv = math.hypot(float(d.qvel[0]), float(d.qvel[1]))

                goalX, goalY, tgt_spd = cx, cy_p, 0.0
                pol = idle_pol

                if mode == 2:
                    ramp = min(1.0, ramp + 0.02 * 0.90)
                    lapR = 4.20 + 0.40 * (aid % 3)
                    ca = math.atan2(cy_p, cx)
                    goalX = math.cos(ca + 0.50) * lapR
                    goalY = math.sin(ca + 0.50) * lapR
                    tgt_spd = (1.70 + (2.10 + 0.25 * (aid % 3)) * ramp) * hS
                    fenceR = 5.60
                    if curR > fenceR:
                        goalX, goalY = 0.0, 0.0
                    rd = math.atan2(goalY - cy_p, goalX - cx)
                    tgt_yaw = _wrap(tgt_yaw + max(-1.85 * 0.02, min(1.85 * 0.02, _wrap(rd - tgt_yaw))))
                    pol = spr_pol
                elif mode == 1:
                    ramp = min(1.0, ramp + 0.02 * 1.10)
                    lapR = 2.65 + 0.25 * (aid % 3)
                    if old_fsm:
                        targetR = lapR
                        tgt_spd = 1.30 + (0.95 + 0.20 * (aid % 3)) * ramp
                        fenceR = 3.80
                    else:
                        targetR = max(lapR, curR - 1.10) if curR > lapR + 0.6 else lapR
                        tgt_spd = 1.75 + (0.50 + 0.20 * (aid % 3)) * ramp
                        fenceR = 5.20
                    ca = math.atan2(cy_p, cx)
                    goalX = math.cos(ca + 0.52) * targetR
                    goalY = math.sin(ca + 0.52) * targetR
                    if curR > fenceR:
                        goalX, goalY = 0.0, 0.0
                    rd = math.atan2(goalY - cy_p, goalX - cx)
                    tgt_yaw = _wrap(tgt_yaw + max(-1.85 * 0.02, min(1.85 * 0.02, _wrap(rd - tgt_yaw))))
                    pol = run_pol
                else:
                    if beh == "STUMBLE":
                        if spr_decel > 0.0:
                            spr_decel -= 0.02
                            pol = spr_pol
                            tgt_spd = 2.0 * hS
                            if spr_decel <= 0.0:
                                use_spr = False
                        else:
                            stumble_t -= 0.02
                            pol = stop_pol
                            tgt_spd = 0.0
                            if stumble_t <= 0.0 and hv < 0.22:
                                beh = "IDLE"
                    else:
                        # Exact quiet-standing ankle-PD controller from MuJoCoSimulationCore.cpp lines 1551-1600
                        com = d.subtree_com[1]
                        rfp, lfp = d.site_xpos[ss[7]], d.site_xpos[ss[9]]
                        cdx = float(com[0] - 0.5 * (rfp[0] + lfp[0]))
                        cdy = float(com[1] - 0.5 * (rfp[1] + lfp[1]))
                        eF = (cdx * ch + cdy * sh) / hS
                        eL = (-cdx * sh + cdy * ch) / hS
                        vF = (float(d.qvel[0]) * ch + float(d.qvel[1]) * sh) / hS
                        vL = (-float(d.qvel[0]) * sh + float(d.qvel[1]) * ch) / hS
                        pT = rot[0, 2] * ch + rot[1, 2] * sh
                        rT = -rot[0, 2] * sh + rot[1, 2] * ch
                        act = np.zeros(33, np.float32)
                        sc = D.ACT_SCALE
                        act[1] = (-0.55 * pT - 0.16 * float(d.qvel[7])) / sc[1]
                        act[2] = (-0.45 * rT - 0.16 * float(d.qvel[8])) / sc[2]
                        act[4] = (-0.35 * pT - 0.12 * float(d.qvel[10])) / sc[4]
                        act[5] = (-0.35 * rT - 0.12 * float(d.qvel[11])) / sc[5]
                        act[9] = 0.04 / sc[9]; act[10] = -0.07 / sc[10]; act[12] = -0.18 / sc[12]
                        act[14] = 0.04 / sc[14]; act[15] = 0.07 / sc[15]; act[17] = -0.18 / sc[17]
                        act[19] = -0.02 / sc[19]; act[26] = -0.02 / sc[26]
                        act[20] = (-0.015 + max(-0.35, min(0.35, 2.0 * eL + 0.9 * vL))) / sc[20]
                        act[27] = ( 0.015 + max(-0.35, min(0.35, 2.0 * eL + 0.9 * vL))) / sc[27]
                        act[22] = 0.04 / sc[22]; act[29] = 0.04 / sc[29]
                        act[23] = max(-0.75, min(0.75, 9.0 * eF + 3.0 * vF)) / sc[23]
                        act[30] = act[23]
                        act[24] = max(-0.60, min(0.60, -6.0 * eL - 2.2 * vL)) / sc[24]
                        act[31] = act[24]
                        pa[:] = act
                        for _ in range(4):
                            fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
                        continue

                obs = D.build_obs(d, ss, pa, tgt_yaw, tgt_spd, hS)
                obs[148] = 1.0 if tgt_spd > 2.2 else 0.0
                pa[:] = pol.forward(obs)
                for _ in range(4):
                    fa += 0.125 * (pa - fa)
                    d.ctrl[:] = fa * D.ACT_SCALE
                    mujoco.mj_step(m, d)

                if s >= 50 or plabel == "IDLE":
                    R.append(d.site_xpos[ss[7]].copy())
                    L.append(d.site_xpos[ss[9]].copy())
                    T.append(s * 0.02)
                    SP.append(math.hypot(d.qvel[0], d.qvel[1]))
                    qlog.append(d.qpos[7:40].copy())
                    cc = d.site_xpos[ss[1]]
                    rh_w = d.site_xpos[ss[3]]; lh_w = d.site_xpos[ss[5]]
                    rh_rel = rh_w - d.qpos[:3]; lh_rel = lh_w - d.qpos[:3]
                    rh_log.append((ch * rh_rel[0] + sh * rh_rel[1], -sh * rh_rel[0] + ch * rh_rel[1]))
                    lh_log.append((ch * lh_rel[0] + sh * lh_rel[1], -sh * lh_rel[0] + ch * lh_rel[1]))
                    rh_yc = -(rh_w[0] - cc[0]) * sh + (rh_w[1] - cc[1]) * ch
                    lh_yc = -(lh_w[0] - cc[0]) * sh + (lh_w[1] - cc[1]) * ch
                    if rh_yc > 0.0 or lh_yc < 0.0 or np.linalg.norm(rh_w - lh_w) < 0.22 * hS:
                        cross_cnt += 1

            if plabel in ("JOG_1", "SPR", "JOG_2"):
                if p_fell or len(T) < 20:
                    p_stats[plabel] = dict(fell=True)
                else:
                    # Count <=30cm, <=50cm, dt<0.25s alternating steps
                    ev = []
                    for side, arr in (("R", np.array(R)), ("L", np.array(L))):
                        dn = bool(arr[0, 2] < 0.08); pk = 0.0
                        for i in range(1, len(arr)):
                            z = float(arr[i, 2])
                            if not dn:
                                pk = max(pk, z)
                                if z < 0.075 and pk > 0.08:
                                    ev.append((float(T[i]), side, arr[i, :2].copy()))
                                    dn = True; pk = 0.0
                            elif z > 0.09:
                                dn = False; pk = z
                    ev.sort(key=lambda x: x[0])
                    le30 = le50 = dt25 = streak = max_streak = nst = 0
                    for i in range(1, len(ev)):
                        if ev[i][1] == ev[i - 1][1]:
                            continue
                        nst += 1
                        sl = float(np.linalg.norm(ev[i][2] - ev[i - 1][2]))
                        dt = float(ev[i][0] - ev[i - 1][0])
                        if sl <= 0.30:
                            le30 += 1; streak += 1; max_streak = max(max_streak, streak)
                        else:
                            streak = 0
                        if sl <= 0.50:
                            le50 += 1
                        if dt < 0.25:
                            dt25 += 1
                    st = _alternating_steps(np.array(R), np.array(L), np.array(T))
                    Q = np.degrees(np.array(qlog))
                    RH = np.array(rh_log) / hS; LH = np.array(lh_log) / hS
                    rsy, lsy = Q[:, 9], Q[:, 14]
                    rel, lel = Q[:, 12], Q[:, 17]
                    i_fwd, i_bak = int(np.argmin(rsy)), int(np.argmax(rsy))
                    p_stats[plabel] = dict(
                        fell=False, v=round(float(np.mean(SP)), 2),
                        steps=nst, le30=le30, le50=le50, dt25=dt25, max_stk30=max_streak,
                        slA=round(st["slA"], 1), dtA=round(st["dtA"], 1),
                        abdZ=round(float(np.ptp(Q[:, 0])), 1), chZ=round(float(np.ptp(Q[:, 3])), 1),
                        el_mean=round(0.5 * float(np.mean(rel) + np.mean(lel)), 1),
                        el_rom=round(0.5 * float(np.ptp(rel) + np.ptp(lel)), 1),
                        el_fwd=round(float(rel[i_fwd]), 1), el_bak=round(float(rel[i_bak]), 1),
                        rh_x_min=round(0.5 * float(np.min(RH[:, 0]) + np.min(LH[:, 0])), 2),
                        cross=round(100.0 * cross_cnt / max(1, len(T)), 1),
                    )
        out[nm] = dict(fell_any=fell_any, phases=p_stats)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run-bin", type=Path, required=True)
    p.add_argument("--spr-bin", type=Path, required=True)
    p.add_argument("--old-fsm", action="store_true")
    args = p.parse_args()
    print(json.dumps(run_sequence(args.run_bin, args.spr_bin, old_fsm=args.old_fsm), indent=2))
