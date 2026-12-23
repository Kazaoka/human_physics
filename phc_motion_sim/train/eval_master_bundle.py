"""Bundle Evaluator & Fresh Get-Up Exit State Collector for Master 16h Campaign.

Provides:
  --mode collect-exits: Rolls out a GETW policy across 6 poses x 4 yaws x 3 styles x 3 sides
                        and merges real GETTING_UP exit states with legacy getup_exit_states.npz.
  --mode eval-bundle:   Evaluates any 5-policy bundle (getup, walk, recovery, impact, stop)
                        using exact v1.7.2 FSM routing (50-trial Suites A/B/D + style diversity).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np

SCRATCH_DIR = Path(r"C:\Users\hkaza\.gemini\antigravity\brain\0602217d-9f96-43e6-8920-0b1d4c25c45b\scratch")
if str(SCRATCH_DIR) not in sys.path:
    sys.path.insert(0, str(SCRATCH_DIR))

from eval_getup_recovery import KEYPOINT_SITES, load_getw
from train_getup_style_gpu import AUDIT_POSES, build_getup_style_obs_np, eval_getup_style_cpu
from train_specialists_16h_gpu import eval_impact, eval_recovery, eval_stop_clean
from train_walk_sym_r3_gpu import eval_walk_full


def md5_of(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest().upper()[:12]


def collect_exits(getup_bin: Path, legacy_npz: Path, out_npz: Path) -> int:
    import benchmark_app_v162 as B
    m = B.M
    pol = load_getw(getup_bin)
    has_style = bool(pol["obs_inv_std"][155] > 0.1)
    qps, qvs = [], []
    if legacy_npz.exists():
        leg = np.load(str(legacy_npz))
        qps.append(leg["qpos"]); qvs.append(leg["qvel"])
    new_qps, new_qvs = [], []
    styles = [(0.0, 0.0), (0.6, -1.0), (0.6, 1.0), (1.0, 0.0)] if has_style else [(0.0, 0.0)]
    gpol = B.BinPolicy(str(getup_bin))
    for _, pit, rol, z0 in AUDIT_POSES:
        for yaw in (0.0, math.pi / 2, math.pi, -math.pi / 2):
            for sc, ss in styles:
                d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
                d.qpos[2] = z0
                q = B.quat_mul(B.quat_from_axis_angle([0, 0, 1], yaw),
                               B.quat_mul(B.quat_from_axis_angle([0, 1, 0], pit),
                                          B.quat_from_axis_angle([1, 0, 0], rol)))
                d.qpos[3:7] = q
                mujoco.mj_forward(m, d)
                pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32)
                for _ in range(380):
                    mt = B.get_metrics(d)
                    if mt["upZ"] > 0.86 and mt["pz"] > 0.82:
                        new_qps.append(d.qpos.copy().astype(np.float32))
                        new_qvs.append(d.qvel.copy().astype(np.float32))
                        break
                    obs = build_getup_style_obs_np(d, B.SITE_IDS, pa, yaw, sc, ss)
                    pa[:] = gpol.forward(obs)
                    for _ in range(4):
                        fa += 0.125 * (pa - fa); d.ctrl[:] = fa * B.ACT_SCALE; mujoco.mj_step(m, d)
    if new_qps:
        qps.append(np.stack(new_qps)); qvs.append(np.stack(new_qvs))
    all_qp = np.concatenate(qps, axis=0)
    all_qv = np.concatenate(qvs, axis=0)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_npz), qpos=all_qp, qvel=all_qv)
    print(f"Collected {len(new_qps)} fresh exits -> merged total {len(all_qp)} saved to {out_npz}", flush=True)
    return len(all_qp)


def run_50_trial_v172(pols: dict[str, Path]) -> dict:
    """Exact PHYSHUMAN v1.7.2 FSM 50-trial benchmark (A=24 getups, B=10 standing, D=16 360-deg kicks)."""
    import benchmark_app_v162 as B
    m = B.M
    WALK = B.BinPolicy(str(pols["amp"]))
    STOP = B.BinPolicy(str(pols["stop"]))
    REC  = B.BinPolicy(str(pols["recovery"]))
    IMP  = B.BinPolicy(str(pols["impact"]))
    GET  = B.BinPolicy(str(pols["getup"]))
    chest_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
    ab_y_va = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "abdomen_y")])
    ab_x_va = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "abdomen_x")])
    ch_y_va = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "chest_y")])
    ch_x_va = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "chest_x")])
    K_DT = 0.02

    def sim(init_fn, secs=14.0, kick_t=None, kick_v=(0.0, 0.0), init_getup=False, style_c=0.0, style_s=0.0):
        d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[2]=0.918; d.qpos[3]=1.0
        init_fn(d); mujoco.mj_forward(m, d)
        pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32)
        behavior = "FALLEN" if init_getup else "IDLE"
        in_getup = init_getup; hard = False; post_g = False
        hard_t = 0.0; stum_t = 0.0; set_t = 0.0; crouch = 0.0
        yaw = B.get_metrics(d)["yaw"]; kicked = False; ever_stood = not init_getup
        rf = 0; pp = 0; stum_ticks = 0; prev_b = behavior
        for step in range(int(secs / K_DT)):
            t = step * K_DT
            if kick_t is not None and not kicked and t >= kick_t:
                d.qvel[0] += kick_v[0]; d.qvel[1] += kick_v[1]; kicked = True
            mt = B.get_metrics(d); eF = mt["eFwd_raw"]; eL = mt["eLat"]; vF = mt["vFwd"]; vL = mt["vLat"]
            chest_up_z = float(d.xmat[chest_bid].reshape(3, 3)[2, 2])
            if not in_getup and (mt["upZ"] < 0.55 or mt["pz"] < 0.52):
                in_getup = True; hard = False; post_g = False; behavior = "FALLEN"
                if ever_stood: rf += 1
            elif in_getup and mt["upZ"] > 0.86 and mt["pz"] > 0.82:
                in_getup = False; ever_stood = True; hard = True; post_g = True
                hard_t = 1.60; behavior = "STUMBLE"; stum_t = 0.25; set_t = 1.6
            elif in_getup:
                behavior = "GETTING_UP" if (mt["pz"] > 0.36 or mt["upZ"] > 0.45) else "FALLEN"
            elif behavior == "STUMBLE":
                stum_t -= K_DT
                if hard:
                    hard_t -= K_DT
                if stum_t <= 0.0 and mt["hSpd"] < 0.25 and mt["aSpd"] < 1.0 and abs(eF) <= 0.08 and abs(eL) <= 0.08 and mt["fLat"] <= 0.32 and mt["fFwd"] <= 0.22 and mt["upZ"] > 0.89 and mt["pz"] > 0.82:
                    hard = False; post_g = False; behavior = "IDLE"; set_t = 1.4; crouch = 0.5
            elif mt["aSpd"] > 2.8 or mt["upZ"] < 0.72:
                behavior = "STUMBLE"; hard = True; post_g = False; hard_t = 0.85; stum_t = 0.45
            if set_t > 0.0: set_t = max(0.0, set_t - K_DT)
            if behavior == "IDLE" and not in_getup:
                mc = 0.22 if set_t > 0 else 0.18; mv = 0.85 if set_t > 0 else 0.62
                if mt["upZ"] < 0.84 or chest_up_z < 0.90 or mt["pz"] < 0.76 or abs(eF) > mc or abs(eL) > mc or abs(vF) > mv or abs(vL) > mv or mt["fLat"] > 0.36 or mt["fFwd"] > 0.26:
                    behavior = "STUMBLE"; hard = (mt["upZ"] < 0.76 or mt["aSpd"] > 2.2 or mt["hSpd"] > 0.45 or mt["fLat"] > 0.45 or mt["fFwd"] > 0.32)
                    post_g = False; hard_t = 0.75 if hard else 0.0; stum_t = 0.40
                    if prev_b == "IDLE": pp += 1
            prev_b = behavior
            if behavior == "STUMBLE": stum_ticks += 1
            raw = np.zeros(33, dtype=np.float32)
            if behavior == "IDLE" and not in_getup and mt["upZ"] > 0.74 and mt["pz"] > 0.72:
                instab = max(0.0, min(1.0, (abs(eF) + abs(eL) - 0.03) * 8.0 + mt["hSpd"] * 1.5 + max(0.0, set_t / 1.4) * 0.6))
                crouch += (0.5 * instab - crouch) * 0.08
                kn = 0.04 + 0.32 * crouch; hp = -0.02 - 0.18 * crouch; ank_comp = -0.14 * crouch
                raw[1] = (-0.55*mt["pTilt"] - 0.16*float(d.qvel[ab_y_va]))/B.ACT_SCALE[1]
                raw[2] = (-0.45*mt["rTilt"] - 0.16*float(d.qvel[ab_x_va]))/B.ACT_SCALE[2]
                raw[4] = (-0.35*mt["pTilt"] - 0.12*float(d.qvel[ch_y_va]))/B.ACT_SCALE[4]
                raw[5] = (-0.35*mt["rTilt"] - 0.12*float(d.qvel[ch_x_va]))/B.ACT_SCALE[5]
                raw[10] = -0.07/B.ACT_SCALE[10]; raw[12] = -0.18/B.ACT_SCALE[12]
                raw[15] =  0.07/B.ACT_SCALE[15]; raw[17] = -0.18/B.ACT_SCALE[17]
                ankY = max(-0.75, min(0.75, 9.0*eF + 3.0*vF + ank_comp))
                ankX = max(-0.60, min(0.60, -6.0*eL - 2.2*vL))
                hipX = max(-0.35, min(0.35, 2.0*eL + 0.9*vL))
                raw[19] = hp/B.ACT_SCALE[19]; raw[26] = hp/B.ACT_SCALE[26]
                raw[20] = (-0.015+hipX)/B.ACT_SCALE[20]; raw[27] = (0.015+hipX)/B.ACT_SCALE[27]
                raw[22] = kn/B.ACT_SCALE[22]; raw[29] = kn/B.ACT_SCALE[29]
                raw[23] = ankY/B.ACT_SCALE[23]; raw[30] = ankY/B.ACT_SCALE[30]
                raw[24] = ankX/B.ACT_SCALE[24]; raw[31] = ankX/B.ACT_SCALE[31]
            elif in_getup:
                raw = GET.forward(build_getup_style_obs_np(d, B.SITE_IDS, pa, yaw, style_c, style_s))
            elif hard and not post_g:
                raw = IMP.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, yaw, 0.0))
            elif hard and post_g:
                raw = REC.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, yaw, 0.0))
            elif behavior == "STUMBLE":
                raw = STOP.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, yaw, 0.0))
            else:
                raw = WALK.forward(B.build_amp_obs(m, d, B.SITE_IDS, pa, yaw, 0.0))
            pa[:] = raw
            alpha = 0.35 if (behavior == "IDLE" and not in_getup) else 0.125
            for _ in range(4):
                fa += alpha * (pa - fa); d.ctrl[:] = fa * B.ACT_SCALE; mujoco.mj_step(m, d)
        ok = (behavior == "IDLE" and not in_getup and rf == 0)
        return ok, rf, pp, stum_ticks * K_DT

    # Suite A: 24 getups (6 poses x 4 yaws)
    a_ok = 0; a_rf = 0; a_pp = 0; a_st = []
    for _, pit, rol, z0 in AUDIT_POSES:
        for yaw in (0.0, math.pi / 2, math.pi, -math.pi / 2):
            def fn(d, p=pit, r=rol, z=z0, y=yaw):
                d.qpos[2] = z
                d.qpos[3:7] = B.quat_mul(B.quat_from_axis_angle([0,0,1], y),
                                         B.quat_mul(B.quat_from_axis_angle([0,1,0], p), B.quat_from_axis_angle([1,0,0], r)))
            ok, rf, pp, st = sim(fn, secs=14.0, init_getup=True)
            a_ok += int(ok); a_rf += rf; a_pp += pp; a_st.append(st)

    # Suite B: 10 standing / pitch / drift tests (exact match to test_compliant_crouch.py!)
    b_ok = 0; b_rf = 0
    b_fns = [
        lambda d: None,
        lambda d: d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0], -0.10)),
        lambda d: d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0], -0.21)),
        lambda d: d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0],  0.10)),
        lambda d: d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0],  0.21)),
        lambda d: d.qvel.__setitem__(0, -0.30),
        lambda d: d.qvel.__setitem__(0, -0.50),
        lambda d: d.qvel.__setitem__(0,  0.50),
        lambda d: d.qvel.__setitem__(1,  0.40),
        lambda d: d.qvel.__setitem__(1,  0.60),
    ]
    for fn in b_fns:
        ok, rf, _, _ = sim(fn, secs=10.0)
        b_ok += int(ok); b_rf += rf

    # Suite D: 16 360-deg kicks (0.75, 1.15 m/s x 8 dirs)
    d_ok = 0; d_rf = 0; d_pp = 0; d_st = []
    for mag in (0.75, 1.15):
        for deg in range(0, 360, 45):
            r = math.radians(deg)
            ok, rf, pp, st = sim(lambda d: None, secs=10.0, kick_t=0.5, kick_v=(mag*math.cos(r), mag*math.sin(r)))
            d_ok += int(ok); d_rf += rf; d_pp += pp; d_st.append(st)

    return dict(
        total=a_ok + b_ok + d_ok, total_rf=a_rf + b_rf + d_rf,
        A=dict(ok=a_ok, rf=a_rf, pp=a_pp, stum=round(float(np.mean(a_st)), 2)),
        B=dict(ok=b_ok, rf=b_rf),
        D=dict(ok=d_ok, rf=d_rf, pp=d_pp, stum=round(float(np.mean(d_st)), 2)),
    )


def eval_bundle(pols: dict[str, Path], exits_npz: Path) -> dict:
    root = Path(__file__).resolve().parents[1]
    xml_path = root / "models" / "phc_humanoid.xml"
    mjm = mujoco.MjModel.from_xml_path(str(xml_path))
    mjd = mujoco.MjData(mjm)
    sids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    gpol = load_getw(pols["getup"])
    g0 = eval_getup_style_cpu(mjm, mjd, sids, gpol, 0.0, 0.0)
    g1 = eval_getup_style_cpu(mjm, mjd, sids, gpol, 1.0, 0.0)
    gm = eval_getup_style_cpu(mjm, mjd, sids, gpol, 0.8, -1.0)
    gp = eval_getup_style_cpu(mjm, mjd, sids, gpol, 0.8, +1.0)
    wk = eval_walk_full(mjm, mjd, sids, pols["amp"])
    im = eval_impact(pols["impact"])
    rc = eval_recovery(pols["recovery"], exits_npz)
    st = eval_stop_clean(pols["stop"])
    fsm = run_50_trial_v172(pols)
    return dict(
        md5={k: md5_of(v) for k, v in pols.items()},
        getup_s0={k: v for k, v in g0.items() if k != "rows"},
        getup_s1={k: v for k, v in g1.items() if k != "rows"},
        getup_side=dict(m1=round(gm["side_bias"], 3), p1=round(gp["side_bias"], 3)),
        walk=wk, impact=im, recovery=rc, stop=st, fsm50=fsm,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["collect-exits", "eval-bundle"], required=True)
    ap.add_argument("--getup", type=Path, required=True)
    ap.add_argument("--amp", type=Path, default=None)
    ap.add_argument("--recovery", type=Path, default=None)
    ap.add_argument("--impact", type=Path, default=None)
    ap.add_argument("--stop", type=Path, default=None)
    ap.add_argument("--exits", type=Path, default=Path(r"d:\human_physics\phc_motion_sim\data\getup_exit_states.npz"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.mode == "collect-exits":
        collect_exits(args.getup, Path(r"d:\human_physics\phc_motion_sim\data\getup_exit_states.npz"), args.out)
    else:
        pols = dict(getup=args.getup, amp=args.amp, recovery=args.recovery, impact=args.impact, stop=args.stop)
        res = eval_bundle(pols, args.exits)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
