"""Test pure-physics vestibular/spinal arm counterbalance reflex layered on v2.4.3 policies'
muscle actuators during STUMBLE (zero external forces, zero animation, zero change when calm!).

Measures:
  1. EARLY (0.0-0.70s) active arm angles, torque ratio, directional accuracy (0.95 & 1.35 m/s)
  2. LATE (1.30s+) calm standing arms (cross%, b55%, shZ, minHD)
  3. Survival @ 0.75, 1.15, 1.45, 1.75 m/s (32 kicks!)
  4. Full 3-variant 50-trial FSM (calm_v5, crisp_r90, subdued_v6)!
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import mujoco
import numpy as np

TRAIN_DIR = Path(__file__).resolve().parent
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

import diagnose_v220_issues as D
from train_getup_style_gpu import AUDIT_POSES, build_getup_style_obs_np


def vestibular_arm_reflex(raw: np.ndarray, mt: dict, wF: float, wL: float, gain: float) -> np.ndarray:
    """Pure-physics spinal/vestibular arm reflex driving real MuJoCo shoulder/elbow muscle targets.
    Strictly zero when calmly standing (hSpd<0.22, tilt<0.07, omega<0.45).
    """
    if gain <= 0.0:
        return raw
    tilt = math.hypot(mt["pTilt"], mt["rTilt"])
    wmag = math.hypot(wF, wL)
    amp = max(0.0, min(1.0,
        max(0.0, mt["hSpdN"] - 0.22) * 0.90
        + max(0.0, tilt - 0.07) * 2.4
        + max(0.0, wmag - 0.45) * 0.32
    ))
    if amp < 1e-3:
        return raw
    g = gain * amp
    vF, vL = mt["vFN"], mt["vLN"]
    # Counter-pitch shoulder Y (front hit vF<0 -> forward-upward -Y; rear hit vF>0 -> back-upward +Y)
    sy = max(-1.05, min(0.75, 0.80 * vF + 1.45 * mt["pTilt"] + 0.22 * wL))
    # Uphill lateral outrigger abduction (r_shX < 0 is outward right; l_shX > 0 is outward left)
    rsx = max(-1.05, min(-0.08, -0.14 - 0.42 * amp - 0.55 * max(0.0, vL) - 0.85 * max(0.0, mt["rTilt"])))
    lsx = max( 0.08, min( 1.05,  0.14 + 0.42 * amp + 0.55 * max(0.0,-vL) + 0.85 * max(0.0,-mt["rTilt"])))
    el = -0.16 - 0.50 * amp  # relaxed -> athletic reflex bend ~-38d
    out = raw.copy()
    tgt_j = [(9, sy), (10, rsx), (11, 0.0), (12, el), (14, sy), (15, lsx), (16, 0.0), (17, el)]
    for j, t_rad in tgt_j:
        t_act = max(-1.0, min(1.0, t_rad / float(D.ACT_SCALE[j])))
        out[j] = out[j] + g * (t_act - out[j])
    return out


def eval_with_reflex(gain: float):
    m = D.build_archetype_model(1.0, 1.0)
    sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in D.KEYPOINT_SITES]
    cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
    mf = np.abs(m.actuator_forcerange[:, 1]).astype(np.float32)

    WALK = D.FastAmpw(D.POL_DIR / "amp_policy.bin")
    STOP = D.FastAmpw(D.POL_DIR / "stop_policy.bin")
    REC  = D.FastAmpw(D.POL_DIR / "recovery_policy.bin")
    IMP  = D.FastAmpw(D.POL_DIR / "impact_policy.bin")

    def omega_hl(d):
        rot = D.quat_to_mat(d.qpos[3:7])
        hl = math.hypot(rot[0, 0], rot[1, 0])
        ch = rot[0, 0] / hl if hl > 1e-6 else 1.0
        sh = rot[1, 0] / hl if hl > 1e-6 else 0.0
        avw = D.quat_rotate(d.qpos[3:7], d.qvel[3:6])
        return ch * avw[0] + sh * avw[1], -sh * avw[0] + ch * avw[1]

    # 1. Early vs Late arms & 32-kick survival (0.75, 1.15, 1.45, 1.75 m/s x 8 dirs!)
    for pname, pol in (("IMPACT", IMP), ("RECOVERY", REC)):
        surv = 0; esy, esx, efr, edok, lcross, lb55, lshz, lhd = [], [], [], [], [], [], [], []
        for mag in (0.75, 1.15, 1.45, 1.75):
            for deg in range(0, 360, 45):
                r = math.radians(deg)
                vx0, vy0 = mag * math.cos(r), mag * math.sin(r)
                d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
                d.qpos[2] = 0.922; d.qpos[3] = 1.0; d.qvel[0] = vx0; d.qvel[1] = vy0
                mujoco.mj_forward(m, d)
                pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
                sye, sxe, fre, hl = [], [], [], []; fell = False
                for s in range(180):
                    mt = D.get_metrics(m, d, sids, cb, 1.0, 1.0)
                    if mt["upZ"] < 0.48 or mt["pzN"] < 0.48: fell = True; break
                    raw = pol.forward(D.build_obs(d, sids, pa, 0.0, 0.0, 1.0))
                    wF, wL = omega_hl(d)
                    pa[:] = vestibular_arm_reflex(raw, mt, wF, wL, gain)
                    for _ in range(4): fa += 0.125 * (pa - fa); d.ctrl[:] = fa * D.ACT_SCALE; mujoco.mj_step(m, d)
                    q = d.qpos[7:40]; fr = np.abs(d.actuator_force) / np.maximum(mf, 1.0)
                    if mag in (1.15, 1.45):
                        if s < 35:
                            sye.append([np.degrees(q[D.J_RSY]), np.degrees(q[D.J_LSY])])
                            sxe.append([np.degrees(q[D.J_RSX]), np.degrees(q[D.J_LSX])])
                            fre.append(float(np.mean(fr[[D.J_RSY,D.J_RSX,D.J_RSZ,D.J_REL,D.J_LSY,D.J_LSX,D.J_LSZ,D.J_LEL]])))
                        elif s >= 70:
                            hl.append(dict(q=q.copy(), act=pa.copy(), fr=fr.copy(), mt=mt))
                if not fell:
                    surv += 1
                    if sye:
                        sa, xa = np.array(sye), np.array(sxe)
                        esy.append(float(np.max(np.abs(sa)))); esx.append(float(np.max(np.abs(xa))))
                        efr.append(float(np.mean(fre)))
                        if mag >= 1.40:
                            if abs(vx0) > 1.3: edok.append(1.0 if np.mean(sa[4:22]) * vx0 > 3.0 else 0.0)
                            elif abs(vy0) > 1.3: edok.append(1.0 if ((vy0 > 0 and np.mean(xa[4:22,0]) < -18) or (vy0 < 0 and np.mean(xa[4:22,1]) > 18)) else 0.0)
                    if hl:
                        al = D.arm_stats(hl)
                        lcross.append(al["cross"]); lb55.append(al["bent55"])
                        lshz.append(max(abs(float(al["rsz"])), abs(float(al["lsz"]))))
                        lhd.append(al["min_hd"])
        print(f"  g={gain:.2f} {pname:8s}: surv={surv:2d}/32 | EARLY shY={np.mean(esy):4.1f}d shX={np.mean(esx):4.1f}d fr={np.mean(efr):.3f} dir={np.mean(edok):.2f} | LATE x={np.mean(lcross):4.1f}% b55={np.mean(lb55):4.1f}% shZ={np.mean(lshz):4.1f}d minHD={np.min(lhd):.2f}")

    # 2. Check 3-variant FSM50!
    SCRATCH_DIR = Path(r"C:\Users\hkaza\.gemini\antigravity\brain\0602217d-9f96-43e6-8920-0b1d4c25c45b\scratch")
    if str(SCRATCH_DIR) not in sys.path: sys.path.insert(0, str(SCRATCH_DIR))
    import benchmark_app_v162 as B
    bm = B.M
    cb_b = mujoco.mj_name2id(bm, mujoco.mjtObj.mjOBJ_BODY, "chest")
    ab_y_va = int(bm.jnt_dofadr[mujoco.mj_name2id(bm, mujoco.mjtObj.mjOBJ_JOINT, "abdomen_y")])
    ab_x_va = int(bm.jnt_dofadr[mujoco.mj_name2id(bm, mujoco.mjtObj.mjOBJ_JOINT, "abdomen_x")])
    ch_y_va = int(bm.jnt_dofadr[mujoco.mj_name2id(bm, mujoco.mjtObj.mjOBJ_JOINT, "chest_y")])
    ch_x_va = int(bm.jnt_dofadr[mujoco.mj_name2id(bm, mujoco.mjtObj.mjOBJ_JOINT, "chest_x")])
    fsm_s = []
    for gname in ("getup_policy.bin", "getup_policy_crisp.bin", "getup_policy_subdued.bin"):
        GET = B.BinPolicy(str(D.POL_DIR / gname))
        def sim(init_fn, secs=14.0, kick_t=None, kick_v=(0.0,0.0), init_getup=False):
            d = mujoco.MjData(bm); mujoco.mj_resetData(bm, d); d.qpos[2]=0.918; d.qpos[3]=1.0
            init_fn(d); mujoco.mj_forward(bm, d)
            pa = np.zeros(33, np.float32); fa = np.zeros(33, np.float32)
            behav = "FALLEN" if init_getup else "IDLE"; in_g = init_getup; hard = False; post_g = False
            stum_t = 0.0; set_t = 0.0; crouch = 0.0; yaw = B.get_metrics(d)["yaw"]
            kicked = False; ever_s = not init_getup; rf = 0
            for step in range(int(secs / 0.02)):
                t = step * 0.02
                if kick_t is not None and not kicked and t >= kick_t:
                    d.qvel[0] += kick_v[0]; d.qvel[1] += kick_v[1]; kicked = True
                mt = B.get_metrics(d); eF, eL, vF, vL = mt["eFwd_raw"], mt["eLat"], mt["vFwd"], mt["vLat"]
                cuz = float(d.xmat[cb_b].reshape(3,3)[2,2])
                if not in_g and (mt["upZ"] < 0.55 or mt["pz"] < 0.52):
                    in_g = True; hard = False; post_g = False; behav = "FALLEN"
                    if ever_s: rf += 1
                elif in_g and mt["upZ"] > 0.86 and mt["pz"] > 0.82:
                    in_g = False; ever_s = True; hard = True; post_g = True; behav = "STUMBLE"; stum_t = 0.25; set_t = 1.6
                elif in_g: behav = "GETTING_UP" if (mt["pz"] > 0.36 or mt["upZ"] > 0.45) else "FALLEN"
                elif behav == "STUMBLE":
                    stum_t -= 0.02
                    if stum_t <= 0 and mt["hSpd"] < 0.25 and mt["aSpd"] < 1.0 and abs(eF)<=0.08 and abs(eL)<=0.08 and mt["fLat"]<=0.32 and mt["fFwd"]<=0.22 and mt["upZ"]>0.89 and mt["pz"]>0.82:
                        hard=False; post_g=False; behav="IDLE"; set_t=1.4; crouch=0.5
                elif mt["aSpd"] > 2.8 or mt["upZ"] < 0.72:
                    behav="STUMBLE"; hard=True; post_g=False; stum_t=0.45
                if set_t > 0: set_t = max(0.0, set_t - 0.02)
                if behav == "IDLE" and not in_g:
                    mc = 0.22 if set_t>0 else 0.18; mv = 0.85 if set_t>0 else 0.62
                    if mt["upZ"]<0.84 or cuz<0.90 or mt["pz"]<0.76 or abs(eF)>mc or abs(eL)>mc or abs(vF)>mv or abs(vL)>mv or mt["fLat"]>0.36 or mt["fFwd"]>0.26:
                        behav="STUMBLE"; hard=(mt["upZ"]<0.76 or mt["aSpd"]>2.2 or mt["hSpd"]>0.45 or mt["fLat"]>0.45 or mt["fFwd"]>0.32)
                        post_g=False; stum_t=0.40
                raw = np.zeros(33, np.float32)
                if behav == "IDLE" and not in_g and mt["upZ"]>0.74 and mt["pz"]>0.72:
                    instab = max(0.0, min(1.0, (abs(eF)+abs(eL)-0.03)*8.0 + mt["hSpd"]*1.5 + max(0.0,set_t/1.4)*0.6))
                    crouch += (0.5*instab - crouch)*0.08
                    kn=0.04+0.32*crouch; hp=-0.02-0.18*crouch; ac=-0.14*crouch
                    raw[1]=(-0.55*mt["pTilt"]-0.16*float(d.qvel[ab_y_va]))/B.ACT_SCALE[1]
                    raw[2]=(-0.45*mt["rTilt"]-0.16*float(d.qvel[ab_x_va]))/B.ACT_SCALE[2]
                    raw[4]=(-0.35*mt["pTilt"]-0.12*float(d.qvel[ch_y_va]))/B.ACT_SCALE[4]
                    raw[5]=(-0.35*mt["rTilt"]-0.12*float(d.qvel[ch_x_va]))/B.ACT_SCALE[5]
                    raw[10]=-0.07/B.ACT_SCALE[10]; raw[12]=-0.18/B.ACT_SCALE[12]
                    raw[15]= 0.07/B.ACT_SCALE[15]; raw[17]=-0.18/B.ACT_SCALE[17]
                    ay=max(-0.75,min(0.75,9.0*eF+3.0*vF+ac)); ax=max(-0.60,min(0.60,-6.0*eL-2.2*vL)); hx=max(-0.35,min(0.35,2.0*eL+0.9*vL))
                    raw[19]=hp/B.ACT_SCALE[19]; raw[26]=hp/B.ACT_SCALE[26]
                    raw[20]=(-0.015+hx)/B.ACT_SCALE[20]; raw[27]=(0.015+hx)/B.ACT_SCALE[27]
                    raw[22]=kn/B.ACT_SCALE[22]; raw[29]=kn/B.ACT_SCALE[29]
                    raw[23]=ay/B.ACT_SCALE[23]; raw[30]=ay/B.ACT_SCALE[30]
                    raw[24]=ax/B.ACT_SCALE[24]; raw[31]=ax/B.ACT_SCALE[31]
                elif in_g:
                    raw = GET.forward(build_getup_style_obs_np(d, B.SITE_IDS, pa, yaw, 0.0, 0.0))
                else:
                    if hard and not post_g: raw = IMP.forward(B.build_amp_obs(bm, d, B.SITE_IDS, pa, yaw, 0.0))
                    elif hard and post_g: raw = REC.forward(B.build_amp_obs(bm, d, B.SITE_IDS, pa, yaw, 0.0))
                    elif behav == "STUMBLE": raw = STOP.forward(B.build_amp_obs(bm, d, B.SITE_IDS, pa, yaw, 0.0))
                    else: raw = WALK.forward(B.build_amp_obs(bm, d, B.SITE_IDS, pa, yaw, 0.0))
                    if behav == "STUMBLE" and gain > 0.0:
                        md = D.get_metrics(bm, d, B.SITE_IDS, cb_b, 1.0, 1.0)
                        wF, wL = omega_hl(d)
                        raw = vestibular_arm_reflex(raw, md, wF, wL, gain)
                pa[:] = raw
                alpha = 0.35 if (behav == "IDLE" and not in_g) else 0.125
                for _ in range(4): fa += alpha*(pa-fa); d.ctrl[:] = fa*B.ACT_SCALE; mujoco.mj_step(bm, d)
            return (behav == "IDLE" and not in_g and rf == 0), rf
        ok_a = rf_a = 0
        for _, pit, rol, z0 in AUDIT_POSES:
            for yaw in (0.0, math.pi/2, math.pi, -math.pi/2):
                def fn(d, p=pit, r=rol, z=z0, y=yaw):
                    d.qpos[2]=z; d.qpos[3:7]=B.quat_mul(B.quat_from_axis_angle([0,0,1],y), B.quat_mul(B.quat_from_axis_angle([0,1,0],p), B.quat_from_axis_angle([1,0,0],r)))
                o, r_ = sim(fn, 14.0, init_getup=True); ok_a+=int(o); rf_a+=r_
        b_fns = [lambda d: None, lambda d: d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0],-0.10)),
                 lambda d: d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0],-0.21)),
                 lambda d: d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0], 0.10)),
                 lambda d: d.qpos.__setitem__(slice(3,7), B.quat_from_axis_angle([0,1,0], 0.21)),
                 lambda d: d.qvel.__setitem__(0,-0.30), lambda d: d.qvel.__setitem__(0,-0.50),
                 lambda d: d.qvel.__setitem__(0, 0.50), lambda d: d.qvel.__setitem__(1, 0.40), lambda d: d.qvel.__setitem__(1, 0.60)]
        ok_b = rf_b = 0
        for fn in b_fns: o, r_ = sim(fn, 10.0); ok_b+=int(o); rf_b+=r_
        ok_d = rf_d = 0
        for mag in (0.75, 1.15):
            for deg in range(0, 360, 45):
                rr = math.radians(deg); o, r_ = sim(lambda d: None, 10.0, 0.5, (mag*math.cos(rr), mag*math.sin(rr)))
                ok_d+=int(o); rf_d+=r_
        fsm_s.append(f"{gname.split('_')[-1][:5]}={ok_a+ok_b+ok_d}/50(rf{rf_a+rf_b+rf_d})")
    print(f"  g={gain:.2f} FSM3: {' | '.join(fsm_s)}")


if __name__ == "__main__":
    for g in (0.0, 0.55, 0.75, 0.90):
        print(f"--- GAIN {g:.2f} ---")
        eval_with_reflex(g)
