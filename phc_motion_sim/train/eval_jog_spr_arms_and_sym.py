"""Unified 6-Archetype Evaluator for JOG & SPR: Arm-Swing Biomechanics, Quiet Spine & Anti-Shuffle Symmetry."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

import diagnose_v220_issues as D
from eval_amp import KEYPOINT_SITES


ARCHS = [
    ("Standard",  1.00, 1.00),
    ("TallLean",  1.10, 0.88),
    ("Petite",    0.88, 0.88),
    ("Athletic",  1.04, 1.08),
    ("Stocky",    0.92, 1.18),
    ("TallBroad", 1.10, 1.15),
]


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _alternating_steps(R: np.ndarray, L: np.ndarray, T: np.ndarray):
    ev = []
    for side, arr in (("R", R), ("L", L)):
        dn = bool(arr[0, 2] < 0.08)
        pk = 0.0
        for i in range(1, len(arr)):
            z = float(arr[i, 2])
            if not dn:
                pk = max(pk, z)
                if z < 0.075 and pk > 0.08:
                    ev.append((float(T[i]), side, arr[i, :2].copy()))
                    dn = True
                    pk = 0.0
            elif z > 0.09:
                dn = False
                pk = z
    ev.sort(key=lambda x: x[0])
    r_sl, l_sl, r_dt, l_dt = [], [], [], []
    sh35, sh_dt = 0, 0
    for i in range(1, len(ev)):
        if ev[i][1] == ev[i - 1][1]:
            continue
        sl = float(np.linalg.norm(ev[i][2] - ev[i - 1][2]))
        dt = float(ev[i][0] - ev[i - 1][0])
        if sl <= 0.35:
            sh35 += 1
        if dt < 0.25:
            sh_dt += 1
        if ev[i][1] == "R":
            r_sl.append(sl); r_dt.append(dt)
        else:
            l_sl.append(sl); l_dt.append(dt)
    rm_sl = float(np.mean(r_sl)) if r_sl else 0.0
    lm_sl = float(np.mean(l_sl)) if l_sl else 0.0
    rm_dt = float(np.mean(r_dt)) if r_dt else 0.0
    lm_dt = float(np.mean(l_dt)) if l_dt else 0.0
    slA = abs(rm_sl - lm_sl) / max(0.01, 0.5 * (rm_sl + lm_sl)) * 100.0
    dtA = abs(rm_dt - lm_dt) / max(0.01, 0.5 * (rm_dt + lm_dt)) * 100.0
    return dict(
        n=len(r_sl) + len(l_sl),
        sl_mean=0.5 * (rm_sl + lm_sl),
        dt_mean=0.5 * (rm_dt + lm_dt),
        slA=slA, dtA=dtA, sh35=sh35, sh_dt=sh_dt,
    )


def _rollout_case(pol: D.FastAmpw, hS: float, wS: float, spd: float, dyaw: float = 0.0,
                  steps: int = 380, warm: int = 90, scale_h: bool = False, obs148_cpp: bool = True) -> dict:
    m = D.build_archetype_model(hS, wS)
    ss = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
    hb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "head")
    d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
    d.qpos[2] = 0.945 * hS; d.qpos[3] = 1.0; mujoco.mj_forward(m, d)
    pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
    cmd = spd * (hS if scale_h else 1.0)

    R, L, T, SP = [], [], [], []
    qlog, rh_log, lh_log, ch_r, hd_r, ch_p, hd_cross = [], [], [], [], [], [], 0
    n_post = 0
    fell = False
    for s in range(steps):
        rot = D.quat_to_mat(d.qpos[3:7])
        cy = math.atan2(rot[1, 0], rot[0, 0])
        if rot[2, 2] < 0.52 or d.qpos[2] < 0.50 * hS:
            fell = True
            break
        obs = D.build_obs(d, ss, pa, _wrap(cy + dyaw), cmd, hS)
        if obs148_cpp:
            obs[148] = 1.0 if cmd > 2.2 else 0.0
        pa[:] = pol.forward(obs)
        for _ in range(4):
            fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
        if s >= warm:
            n_post += 1
            rot = D.quat_to_mat(d.qpos[3:7])
            hl = max(1e-6, math.hypot(rot[0, 0], rot[1, 0]))
            ch, sh = rot[0, 0] / hl, rot[1, 0] / hl
            R.append(d.site_xpos[ss[7]].copy()); L.append(d.site_xpos[ss[9]].copy())
            T.append(s * 0.02); SP.append(math.hypot(d.qvel[0], d.qvel[1]))
            qlog.append(d.qpos[7:40].copy())
            cc = d.site_xpos[ss[1]]
            rh_w = d.site_xpos[ss[3]]; lh_w = d.site_xpos[ss[5]]
            rh_rel = rh_w - d.qpos[:3]; lh_rel = lh_w - d.qpos[:3]
            rh_log.append((ch * rh_rel[0] + sh * rh_rel[1], -sh * rh_rel[0] + ch * rh_rel[1], rh_rel[2]))
            lh_log.append((ch * lh_rel[0] + sh * lh_rel[1], -sh * lh_rel[0] + ch * lh_rel[1], lh_rel[2]))
            rh_y_c = -(rh_w[0] - cc[0]) * sh + (rh_w[1] - cc[1]) * ch
            lh_y_c = -(lh_w[0] - cc[0]) * sh + (lh_w[1] - cc[1]) * ch
            if rh_y_c > 0.0 or lh_y_c < 0.0 or np.linalg.norm(rh_w - lh_w) < 0.22 * hS:
                hd_cross += 1
            cm = d.xmat[cb].reshape(3, 3); hm = d.xmat[hb].reshape(3, 3)
            ch_p.append(math.degrees(math.asin(max(-1.0, min(1.0, ch * cm[0, 2] + sh * cm[1, 2])))))
            ch_r.append(math.degrees(math.asin(max(-1.0, min(1.0, -sh * cm[0, 2] + ch * cm[1, 2])))))
            hd_r.append(math.degrees(math.asin(max(-1.0, min(1.0, -sh * hm[0, 2] + ch * hm[1, 2])))))

    if fell or len(T) < 20:
        return dict(fell=True, v=0.0, slA=99.0, dtA=99.0, sh35=99, sh_dt=99, cross=100.0)
    st = _alternating_steps(np.array(R), np.array(L), np.array(T))
    Q = np.degrees(np.array(qlog))
    RH = np.array(rh_log) / hS
    LH = np.array(lh_log) / hS
    rsy, lsy = Q[:, 9], Q[:, 14]
    rel, lel = Q[:, 12], Q[:, 17]
    rsz, lsz = Q[:, 11], Q[:, 16]
    i_fwd = int(np.argmin(rsy)); i_bak = int(np.argmax(rsy))
    corr_rl = float(np.corrcoef(rsy, Q[:, 26])[0, 1]) if np.std(rsy) > 1e-3 and np.std(Q[:, 26]) > 1e-3 else 0.0
    return dict(
        fell=False,
        v=round(float(np.mean(SP)), 2),
        sl_mean=round(st["sl_mean"], 2),
        dt_mean=round(st["dt_mean"], 2),
        slA=round(st["slA"], 1),
        dtA=round(st["dtA"], 1),
        sh35=st["sh35"],
        sh_dt=st["sh_dt"],
        abdZ=round(float(np.ptp(Q[:, 0])), 1),
        chZ=round(float(np.ptp(Q[:, 3])), 1),
        el_mean=round(0.5 * float(np.mean(rel) + np.mean(lel)), 1),
        el_rom=round(0.5 * float(np.ptp(rel) + np.ptp(lel)), 1),
        el_fwd=round(float(rel[i_fwd]), 1),
        el_bak=round(float(rel[i_bak]), 1),
        shY_min=round(0.5 * float(np.min(rsy) + np.min(lsy)), 1),
        shY_max=round(0.5 * float(np.max(rsy) + np.max(lsy)), 1),
        shY_rom=round(0.5 * float(np.ptp(rsy) + np.ptp(lsy)), 1),
        shZ_mean=round(0.5 * float(np.mean(rsz) - np.mean(lsz)), 1),
        rh_x_min=round(0.5 * float(np.min(RH[:, 0]) + np.min(LH[:, 0])), 2),
        rh_x_max=round(0.5 * float(np.max(RH[:, 0]) + np.max(LH[:, 0])), 2),
        rh_z_max=round(0.5 * float(np.max(RH[:, 2]) + np.max(LH[:, 2])), 2),
        corr_rl=round(corr_rl, 2),
        chR_std=round(float(np.std(ch_r)), 1),
        hdR_std=round(float(np.std(hd_r)), 1),
        chP_mean=round(float(np.mean(ch_p)), 1),
        cross=round(100.0 * hd_cross / max(1, n_post), 1),
    )


def _eval_turn_sign(pol: D.FastAmpw, spd: float) -> dict:
    res = {}
    for dy_d in (-60, 0, +60):
        m = D.build_archetype_model(1.0, 1.0)
        ss = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[2] = 0.945; d.qpos[3] = 1.0; mujoco.mj_forward(m, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
        wzs = []; fell = False
        for s in range(200):
            rot = D.quat_to_mat(d.qpos[3:7]); cy = math.atan2(rot[1, 0], rot[0, 0])
            if rot[2, 2] < 0.55 or d.qpos[2] < 0.50:
                fell = True; break
            des = _wrap(cy + (math.radians(dy_d) if s >= 60 else 0.0))
            obs = D.build_obs(d, ss, pa, des, spd, 1.0); obs[148] = 1.0 if spd > 2.2 else 0.0
            pa[:] = pol.forward(obs)
            for _ in range(4):
                fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
            if 75 <= s < 160:
                wzs.append(math.degrees(float(d.qvel[5])))
        res[f"{dy_d:+d}"] = round(float(np.mean(wzs)), 1) if (wzs and not fell) else 999.0
    return res


def _eval_6targets(pol: D.FastAmpw, mode: str) -> tuple[int, float]:
    is_spr = (mode == "spr")
    ok = 0; lats = []
    for ang_d in (0, 60, 120, 180, -120, -60):
        ang = math.radians(ang_d)
        dist = 5.5 if is_spr else 4.0
        gx, gy = math.cos(ang) * dist, math.sin(ang) * dist
        m = D.build_archetype_model(1.0, 1.0)
        ss = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[2] = 0.945; d.qpos[3] = 1.0; mujoco.mj_forward(m, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
        arr = False; max_lat = 0.0; ramp = 0.0
        for s in range(320):
            rot = D.quat_to_mat(d.qpos[3:7]); cy = math.atan2(rot[1, 0], rot[0, 0])
            if rot[2, 2] < 0.52 or d.qpos[2] < 0.50: break
            cx, cy_p = float(d.qpos[0]), float(d.qpos[1])
            dd = math.hypot(gx - cx, gy - cy_p)
            if dd < (0.48 if is_spr else 0.38):
                arr = True; break
            ramp = min(1.0, ramp + 0.02 * (0.95 if is_spr else 1.2))
            tgt_s = (1.70 + 2.80 * ramp) if is_spr else (1.75 + 0.90 * ramp)
            rd = math.atan2(gy - cy_p, gx - cx)
            errB = _wrap(rd - cy)
            hv = math.hypot(float(d.qvel[0]), float(d.qvel[1]))
            vy = math.atan2(float(d.qvel[1]), float(d.qvel[0])) if hv > 0.5 else cy
            eff = cy + 0.45 * _wrap(vy - cy)
            gain = 1.10 if is_spr else 1.15
            dy = max(-1.55, min(1.55, _wrap(rd - eff) * gain))
            cs = tgt_s * max(0.45 if is_spr else 0.50, math.cos(min(1.2, abs(errB))))
            obs = D.build_obs(d, ss, pa, _wrap(cy + dy), cs, 1.0); obs[148] = 1.0 if cs > 2.2 else 0.0
            pa[:] = pol.forward(obs)
            for _ in range(4):
                fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
            # Perpendicular drift from straight line (0,0)->(gx,gy)
            lat = abs(-math.sin(ang) * cx + math.cos(ang) * cy_p)
            max_lat = max(max_lat, lat)
        if arr: ok += 1
        lats.append(max_lat)
    return ok, round(float(np.mean(lats)), 3)


def _eval_6arch_laps(pol: D.FastAmpw, mode: str) -> tuple[int, int]:
    is_spr = (mode == "spr")
    ok = 0; tot_sh_dt = 0
    for i, (nm, hS, wS) in enumerate(ARCHS):
        m = D.build_archetype_model(hS, wS)
        ss = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
        lapR = (4.20 + 0.40 * (i % 3)) if is_spr else (2.65 + 0.25 * (i % 3))
        d.qpos[0] = lapR; d.qpos[2] = 0.945 * hS
        d.qpos[3] = math.cos(math.pi * 0.25); d.qpos[6] = math.sin(math.pi * 0.25); mujoco.mj_forward(m, d)
        pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
        tgt_y = math.pi * 0.5; ramp = 0.0; fell = False
        R, L, T = [], [], []
        for s in range(1000):  # 20.0 seconds!
            rot = D.quat_to_mat(d.qpos[3:7])
            if rot[2, 2] < 0.50 or d.qpos[2] < 0.48 * hS:
                fell = True; break
            cx, cy_p = float(d.qpos[0]), float(d.qpos[1])
            ca = math.atan2(cy_p, cx)
            la = ca + (0.50 if is_spr else 0.52)
            gx, gy = math.cos(la) * lapR, math.sin(la) * lapR
            ramp = min(1.0, ramp + 0.02 * (0.90 if is_spr else 1.10))
            ts = ((1.70 + (2.10 + 0.25 * (i % 3)) * ramp) * hS) if is_spr else (1.75 + (0.50 + 0.20 * (i % 3)) * ramp)
            rd = math.atan2(gy - cy_p, gx - cx)
            tgt_y = _wrap(tgt_y + max(-1.85 * 0.02, min(1.85 * 0.02, _wrap(rd - tgt_y))))
            obs = D.build_obs(d, ss, pa, tgt_y, ts, hS); obs[148] = 1.0 if ts > 2.2 else 0.0
            pa[:] = pol.forward(obs)
            for _ in range(4):
                fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
            if s >= 100:
                R.append(d.site_xpos[ss[7]].copy()); L.append(d.site_xpos[ss[9]].copy()); T.append(s * 0.02)
        if not fell:
            ok += 1
            st = _alternating_steps(np.array(R), np.array(L), np.array(T))
            tot_sh_dt += st["sh_dt"]
    return ok, tot_sh_dt


def eval_policy(pol_bin: Path, mode: str) -> dict:
    pol = D.FastAmpw(pol_bin)
    is_spr = (mode == "spr")
    str_spd = 4.30 if is_spr else 2.45
    str_res = {}
    falls = 0
    for nm, hS, wS in ARCHS:
        r = _rollout_case(pol, hS, wS, str_spd, dyaw=0.0, scale_h=is_spr)
        str_res[nm] = r
        falls += int(r["fell"])
    trn_spd = 4.00 if is_spr else 2.45
    trn_p = {nm: _rollout_case(pol, hS, wS, trn_spd, dyaw=+0.5, scale_h=is_spr) for nm, hS, wS in ARCHS}
    for r in trn_p.values(): falls += int(r["fell"])
    turn_sign = _eval_turn_sign(pol, 3.40 if is_spr else 2.35)
    t6_ok, t6_lat = _eval_6targets(pol, mode)
    laps_ok, laps_sh_dt = _eval_6arch_laps(pol, mode)

    # Extra 90-deg turn startup survival (fixes Standard/TallLean/Petite JOG starts!)
    turn90_ok = 0
    for nm, hS, wS in ARCHS:
        r90 = _rollout_case(pol, hS, wS, 2.20 if is_spr else 1.75, dyaw=math.radians(90), steps=200, warm=50, scale_h=is_spr)
        if not r90["fell"]: turn90_ok += 1

    std = str_res["Standard"]
    stk = str_res["Stocky"]
    valid_s = [r for r in str_res.values() if not r["fell"]]
    valid_t = [r for r in trn_p.values() if not r["fell"]]
    max_abdZ = max((r["abdZ"] for r in valid_s), default=99.0)
    max_chZ = max((r["chZ"] for r in valid_s), default=99.0)
    mean_el = float(np.mean([r["el_mean"] for r in valid_s])) if valid_s else 0.0
    mean_el_rom = float(np.mean([r["el_rom"] for r in valid_s])) if valid_s else 0.0
    mean_rhx_min = float(np.mean([r["rh_x_min"] for r in valid_s])) if valid_s else 9.0
    max_cross = max((r["cross"] for r in valid_s + valid_t), default=100.0)
    max_slA_str = max((r["slA"] for r in valid_s), default=99.0)
    max_dtA_str = max((r["dtA"] for r in valid_s), default=99.0)
    max_slA_trn = max((r["slA"] for r in valid_t), default=99.0)
    max_dtA_trn = max((r["dtA"] for r in valid_t), default=99.0)
    max_sh_dt = sum(r["sh_dt"] for r in valid_s) + sum(r["sh_dt"] for r in valid_t)
    max_chR = max((r["chR_std"] for r in valid_s), default=99.0)
    max_hdR = max((r["hdR_std"] for r in valid_s), default=99.0)

    # Biomechanical score (lower is better!)
    el_lo, el_hi = (-110.0, -80.0) if is_spr else (-100.0, -72.0)
    abd_lim = 30.0 if is_spr else 26.0
    chz_lim = 14.0 if is_spr else 10.0
    el_rom_min = 20.0 if is_spr else 14.0
    spd_pen = 0.0 if (std.get("v", 0.0) >= (3.85 if is_spr else 2.25)) else ((3.85 if is_spr else 2.25) - std.get("v", 0.0)) * 140.0
    turn_ok = (turn_sign["-60"] < -30.0 and turn_sign["+60"] > 30.0 and abs(turn_sign["+0"]) < 18.0)

    score = (
        falls * 120.0
        + (6 - t6_ok) * 55.0
        + (6 - laps_ok) * 65.0
        + (6 - turn90_ok) * 18.0
        + (0.0 if turn_ok else 80.0)
        + max(0.0, max_cross - 3.0) * 2.0
        + max(0.0, max_slA_str - 8.0) * 1.4
        + max(0.0, max_dtA_str - 8.0) * 1.4
        + max(0.0, max_slA_trn - 24.0) * 0.6
        + max(0.0, max_dtA_trn - 24.0) * 0.6
        + max_sh_dt * 1.5
        + laps_sh_dt * 0.8
        + max(0.0, max_abdZ - abd_lim) * 1.8
        + max(0.0, max_chZ - chz_lim) * 2.2
        + (max(0.0, el_lo - mean_el) + max(0.0, mean_el - el_hi)) * 1.8
        + max(0.0, el_rom_min - mean_el_rom) * 2.2
        + max(0.0, mean_rhx_min - (-0.04 if is_spr else -0.02)) * 90.0
        + max(0.0, max_chR - 4.0) * 3.0
        + max(0.0, max_hdR - 3.5) * 3.0
        + t6_lat * 10.0
        + spd_pen
    )
    # Check elbow dynamic direction (tighter forward than backswing!)
    el_dyn = float(std.get("el_bak", -50.0) - std.get("el_fwd", -50.0)) if not std["fell"] else -99.0
    if el_dyn < 0.0:
        score += abs(el_dyn) * 0.8

    return dict(
        mode=mode,
        score=round(score, 2),
        falls=falls,
        t6=f"{t6_ok}/6", t6_lat=t6_lat,
        laps=f"{laps_ok}/6", laps_sh_dt=laps_sh_dt,
        turn90=f"{turn90_ok}/6",
        turn_sign=turn_sign, turn_ok=turn_ok,
        std_v=std.get("v", 0.0),
        max_slA_str=round(max_slA_str, 1), max_dtA_str=round(max_dtA_str, 1),
        stk_slA=stk.get("slA", 99.0), stk_dtA=stk.get("dtA", 99.0),
        stk_trn_slA=trn_p["Stocky"].get("slA", 99.0), stk_trn_dtA=trn_p["Stocky"].get("dtA", 99.0),
        max_slA_trn=round(max_slA_trn, 1), max_dtA_trn=round(max_dtA_trn, 1),
        sh_dt=max_sh_dt,
        max_abdZ=round(max_abdZ, 1), max_chZ=round(max_chZ, 1),
        el_mean=round(mean_el, 1), el_rom=round(mean_el_rom, 1),
        el_fwd=std.get("el_fwd", 0.0), el_bak=std.get("el_bak", 0.0),
        shY_rng=f"{std.get('shY_min',0):+.0f}..{std.get('shY_max',0):+.0f}",
        rh_x_min=round(mean_rhx_min, 2),
        max_cross=round(max_cross, 1),
        max_chR=round(max_chR, 1), max_hdR=round(max_hdR, 1),
        std_chP=std.get("chP_mean", 0.0),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["jog", "spr"], required=True)
    p.add_argument("--bin", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(eval_policy(args.bin, args.mode), indent=2))
