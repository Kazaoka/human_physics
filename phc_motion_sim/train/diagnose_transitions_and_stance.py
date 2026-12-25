"""Comprehensive Pure-Physics Forensic Diagnostic for PHYSHUMAN v2.12.0:
  Suite 1: Post-Get-Up balance sway & micro-shuffling (3 variants x 6 poses x 4 archetypes = 72 trials)
  Suite 2: Wide-stance upright -> narrow-stance repositioning (single-step vs bilateral shuffling)
  Suite 3A: Gait Initiation (IDLE -> WALK/JOG: APA, first step, trunk jerk, stutter)
  Suite 3B: Gait Termination (WALK/JOG/SPR -> STOP -> IDLE: step count, arm reflex hijack, lunge, bounce)
Mirrors MuJoCoSimulationCore.cpp v2.12.0 faithfully (100% pure physics, zero external forces).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np

SCRATCH_DIR = Path(r"C:\Users\hkaza\.gemini\antigravity\brain\0602217d-9f96-43e6-8920-0b1d4c25c45b\scratch")
if str(SCRATCH_DIR) not in sys.path:
    sys.path.insert(0, str(SCRATCH_DIR))

import diagnose_v220_issues as D
from eval_amp import KEYPOINT_SITES
from eval_getup_recovery import build_getup_obs, infer_getw, load_getw
from train_getup_style_gpu import AUDIT_POSES


POL_DIR = Path(r"d:\human_physics\android_demo\app\src\main\assets\policies")
ARCHS = [
    ("Standard", 1.00, 1.00),
    ("TallLean", 1.10, 0.88),
    ("Petite",   0.88, 0.88),
    ("Stocky",   0.92, 1.18),
]


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _quat_mul(a, b):
    return np.array([
        a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3],
        a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
        a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1],
        a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0],
    ], dtype=np.float64)


def _quat_axis(axis, ang):
    ax = np.asarray(axis, dtype=np.float64)
    ax /= np.linalg.norm(ax)
    s = math.sin(0.5 * ang)
    return np.array([math.cos(0.5 * ang), ax[0]*s, ax[1]*s, ax[2]*s], dtype=np.float64)


def _quat_rotate(q, v):
    m = D.quat_to_mat(q)
    return m @ v


def _load_policies():
    return dict(
        amp=D.FastAmpw(POL_DIR / "amp_policy.bin"),
        run=D.FastAmpw(POL_DIR / "run_policy.bin"),
        spr=D.FastAmpw(POL_DIR / "sprint_policy.bin"),
        stop=D.FastAmpw(POL_DIR / "stop_policy.bin"),
        rec=D.FastAmpw(POL_DIR / "recovery_policy.bin"),
        imp=D.FastAmpw(POL_DIR / "impact_policy.bin"),
        get_calm=load_getw(POL_DIR / "getup_policy.bin"),
        get_crisp=load_getw(POL_DIR / "getup_policy_crisp.bin"),
        get_sub=load_getw(POL_DIR / "getup_policy_subdued.bin"),
    )


class CppFsmSim:
    """Faithful 50 Hz / 200 Hz mirror of MuJoCoSimulationCore.cpp (v2.12.0 default, or v2.13.0 when v2130=True)."""

    def __init__(self, pols: dict, hS: float, wS: float, v2130: bool = False):
        self.pols = pols
        self.hS = hS
        self.wS = wS
        self.v2130 = v2130
        self.invH = 1.0 / max(0.5, hS)
        self.latScale = max(0.95, wS)
        self.m = D.build_archetype_model(hS, wS)
        self.d = mujoco.MjData(self.m)
        self.ss = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        self.cb = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "chest")
        self.hb = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "head")
        self.pb = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.rf_bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
        self.lf_bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
        self.reset_state()

    def reset_state(self):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[2] = 0.945 * self.hS
        self.d.qpos[3] = 1.0
        mujoco.mj_forward(self.m, self.d)
        self.pa = np.zeros(33, dtype=np.float32)
        self.fa = np.zeros(33, dtype=np.float32)
        self.beh = "IDLE"
        self.in_getup = False
        self.hard_impact = False
        self.post_getup = False
        self.wide_hold = 0.0
        self.stumble_t = 0.0
        self.settle_t = 0.0
        self.crouch = 0.0
        self.spr_decel = 0.0
        self.jog_decel = 0.0
        self.narrow_phase = 0
        self.narrow_t = 0.0
        self.narrow_side = 1.0
        self.narrow_yaw0 = 0.0
        self.narrow_sw_hx0 = 0.0
        self.narrow_cd = 0.0
        self.narrow_prev_sw_lat = None
        self.apa_t = 0.0
        self.apa_dur = 0.20
        self.apa_side = 1.0
        self.use_run = False
        self.use_spr = False
        self.shuf_r_air = False
        self.shuf_l_air = False
        self.shuf_last_t = -10.0
        self.shuf_last_x = 0.0
        self.shuf_last_y = 0.0
        self.shuf_streak = 0
        self.shuf_esc = False
        self.sim_t = 0.0
        self.tgt_yaw = 0.0
        self.walk_pivoting = False
        self.walk_ramp = 0.0
        self.getup_pol_key = "get_calm"
        self.last_pol_name = "IDLE_PD"
        self.last_arm_reflex_g = 0.0

    def metrics(self) -> dict:
        pq, pv = self.d.qpos, self.d.qvel
        rot = D.quat_to_mat(pq[3:7])
        upZ = float(rot[2, 2])
        pz = float(pq[2])
        hl = max(1e-6, math.hypot(rot[0, 0], rot[1, 0]))
        ch, sh = rot[0, 0] / hl, rot[1, 0] / hl
        com = self.d.subtree_com[self.pb]
        rf = self.d.site_xpos[self.ss[7]]
        lf = self.d.site_xpos[self.ss[9]]
        cdx = float(com[0] - 0.5 * (rf[0] + lf[0]))
        cdy = float(com[1] - 0.5 * (rf[1] + lf[1]))
        eF = (cdx * ch + cdy * sh) * self.invH
        eL = (-cdx * sh + cdy * ch) * self.invH
        vF = (float(pv[0]) * ch + float(pv[1]) * sh) * self.invH
        vL = (-float(pv[0]) * sh + float(pv[1]) * ch) * self.invH
        pT = float(rot[0, 2] * ch + rot[1, 2] * sh)
        rT = float(-rot[0, 2] * sh + rot[1, 2] * ch)
        fLat = abs(-(rf[0] - lf[0]) * sh + (rf[1] - lf[1]) * ch)
        fFwd = abs((rf[0] - lf[0]) * ch + (rf[1] - lf[1]) * sh)
        cm = self.d.xmat[self.cb].reshape(3, 3)
        hm = self.d.xmat[self.hb].reshape(3, 3)
        chP = math.degrees(math.asin(max(-1.0, min(1.0, ch * cm[0, 2] + sh * cm[1, 2]))))
        chR = math.degrees(math.asin(max(-1.0, min(1.0, -sh * cm[0, 2] + ch * cm[1, 2]))))
        hdR = math.degrees(math.asin(max(-1.0, min(1.0, -sh * hm[0, 2] + ch * hm[1, 2]))))
        chUpZ = float(cm[2, 2])
        # Compute vertical ground reaction force on R foot vs L foot (from mjData.cfrc_ext or contact forces)
        rf_fz, lf_fz = 0.0, 0.0
        for ci in range(self.d.ncon):
            con = self.d.contact[ci]
            g1, g2 = con.geom1, con.geom2
            b1, b2 = self.m.geom_bodyid[g1], self.m.geom_bodyid[g2]
            cf = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(self.m, self.d, ci, cf)
            fz = float(cf[0])  # normal force in contact frame (floor normal is +Z)
            # r_foot=13, r_toe=14, l_foot=17, l_toe=18 -> check subtree
            if b1 in (self.rf_bid, self.rf_bid + 1) or b2 in (self.rf_bid, self.rf_bid + 1):
                rf_fz += fz
            elif b1 in (self.lf_bid, self.lf_bid + 1) or b2 in (self.lf_bid, self.lf_bid + 1):
                lf_fz += fz
        return dict(
            upZ=upZ, pz=pz, ch=ch, sh=sh, yaw=math.atan2(sh, ch),
            eF=eF, eL=eL, vF=vF, vL=vL, pT=pT, rT=rT,
            fLat=float(fLat), fFwd=float(fFwd),
            hSpd=math.hypot(float(pv[0]), float(pv[1])),
            aSpd=math.hypot(float(pv[3]), float(pv[4])),
            chP=chP, chR=chR, hdR=hdR, chUpZ=chUpZ,
            rf=rf.copy(), lf=lf.copy(), com=com.copy(),
            rf_fz=rf_fz, lf_fz=lf_fz,
            r_shx=math.degrees(float(pq[7 + 10])), l_shx=math.degrees(float(pq[7 + 15])),
            qacc_rms=float(np.sqrt(np.mean(self.d.qacc[6:39] ** 2))),
        )

    def step_fsm(self, goal_xy: tuple[float, float] | None = None, cmd_mode: str = "IDLE",
                 target_spd: float = 0.0, enable_arm_reflex: bool = True) -> dict:
        """One 50 Hz control step (4 x 5ms MuJoCo steps) matching MuJoCoSimulationCore.cpp."""
        mt = self.metrics()
        upZ, pz = mt["upZ"], mt["pz"]
        eF, eL, vF, vL = mt["eF"], mt["eL"], mt["vF"], mt["vL"]
        ch, sh, curYaw = mt["ch"], mt["sh"], mt["yaw"]
        fLat, fFwd = mt["fLat"], mt["fFwd"]
        prev_beh = self.beh

        # Fall / getup exit
        if not self.in_getup and (upZ < 0.55 or pz < 0.52 * self.hS):
            self.in_getup = True; self.hard_impact = False; self.post_getup = False
            self.wide_hold = 0.0; self.shuf_streak = 0; self.shuf_esc = False
            self.narrow_phase = 0; self.narrow_t = 0.0; self.narrow_prev_sw_lat = None; self.narrow_cd = 0.0
            self.jog_decel = 0.0; self.spr_decel = 0.0; self.apa_t = 0.0
            self.beh = "FALLEN"
        elif self.in_getup and upZ > 0.86 and pz > 0.82 * self.hS:
            self.in_getup = False; self.hard_impact = True; self.post_getup = True
            self.wide_hold = 0.0; self.beh = "STUMBLE"; self.stumble_t = 0.25
            self.narrow_phase = 0; self.narrow_t = 0.0; self.narrow_prev_sw_lat = None; self.narrow_cd = 0.45
            self.jog_decel = 0.0; self.spr_decel = 0.0
            self.shuf_streak = 0; self.shuf_esc = False; self.settle_t = 1.6
        elif self.in_getup:
            self.beh = "GETUP" if (pz > 0.36 * self.hS or upZ > 0.45) else "FALLEN"

        # Shuffle tracker in STUMBLE (exact C++ lines 1114-1152)
        if self.beh == "STUMBLE" and not self.in_getup and self.narrow_phase == 0:
            rz, lz = float(mt["rf"][2]), float(mt["lf"][2])
            if rz > 0.045: self.shuf_r_air = True
            if lz > 0.045: self.shuf_l_air = True
            def on_plant(fx, fy):
                if self.shuf_last_t > -5.0 and (self.sim_t - self.shuf_last_t) >= 0.08:
                    sl = math.hypot(fx - self.shuf_last_x, fy - self.shuf_last_y)
                    if sl <= 0.30:
                        self.shuf_streak += 1
                        if not self.shuf_esc and self.shuf_streak >= 2:
                            self.shuf_esc = True; self.hard_impact = True
                            self.post_getup = False; self.wide_hold = 0.0
                    else:
                        self.shuf_streak = 0
                self.shuf_last_x, self.shuf_last_y, self.shuf_last_t = fx, fy, self.sim_t
            if self.shuf_r_air and rz < 0.032:
                self.shuf_r_air = False; on_plant(float(mt["rf"][0]), float(mt["rf"][1]))
            if self.shuf_l_air and lz < 0.032:
                self.shuf_l_air = False; on_plant(float(mt["lf"][0]), float(mt["lf"][1]))
        else:
            self.shuf_r_air = self.shuf_l_air = False
            self.shuf_last_t = -10.0; self.shuf_streak = 0

        # STUMBLE exit & wide-stance handoff
        if self.narrow_cd > 0.0:
            self.narrow_cd = max(0.0, self.narrow_cd - 0.02)
        if self.beh == "STUMBLE" and not self.in_getup:
            self.stumble_t -= 0.02
            feet_ok = (fLat <= 0.32 * self.latScale and fFwd <= 0.22 * self.hS)
            xcomF = eF + vF / 3.16; xcomL = eL + vL / 3.16
            com_ok = (abs(eF) <= 0.08 and abs(eL) <= 0.08 and
                      (not self.v2130 or (abs(xcomF) <= 0.090 and abs(xcomL) <= 0.090 and mt["chUpZ"] > 0.945)))
            if self.v2130 and self.narrow_phase > 0:
                if (upZ < 0.84 or mt["chUpZ"] < 0.92 or pz < 0.70 * self.hS or
                    mt["aSpd"] > 2.2 or mt["hSpd"] > 0.85 or abs(eF) > 0.15 or abs(vF) > 0.45):
                    self.narrow_phase = 0; self.narrow_t = 0.0; self.narrow_prev_sw_lat = None
                    self.narrow_cd = 1.6
                    self.hard_impact = True; self.post_getup = True; self.stumble_t = 0.30
            can_ss = (self.v2130 and self.narrow_phase == 0 and self.narrow_cd <= 0.0 and
                      fLat > 0.36 * self.latScale and fLat <= 0.62 * self.hS and fFwd <= 0.18 * self.hS and
                      upZ > 0.89 and mt["chUpZ"] > 0.955 and pz > 0.80 * self.hS and
                      mt["hSpd"] < 0.20 and mt["aSpd"] < 0.85 and
                      abs(eF) <= 0.09 and abs(eL) <= 0.11)
            if can_ss:
                self.wide_hold += 0.02
                if self.wide_hold >= 0.14:
                    self.narrow_phase = 1; self.narrow_t = 0.0; self.narrow_yaw0 = curYaw; self.narrow_prev_sw_lat = None
                    rf_proj = float(mt["rf"][0]) * ch + float(mt["rf"][1]) * sh
                    lf_proj = float(mt["lf"][0]) * ch + float(mt["lf"][1]) * sh
                    if fFwd > 0.14 * self.hS:
                        self.narrow_side = 1.0 if lf_proj > rf_proj else -1.0
                    elif abs(eL) >= 0.015:
                        self.narrow_side = 1.0 if eL >= 0.0 else -1.0
                    else:
                        self.narrow_side = 1.0
                    self.wide_hold = 0.0; self.shuf_streak = 0; self.shuf_esc = False
            elif self.narrow_phase == 0:
                allow_wide_ho = (not self.shuf_esc) or (mt["hSpd"] < 0.12)
                if (not self.post_getup and allow_wide_ho and not feet_ok and upZ > 0.86 and
                    pz > 0.79 * self.hS and mt["hSpd"] < 0.25 and mt["aSpd"] < 1.0 and
                    abs(eF) <= 0.12 and abs(eL) <= 0.12):
                    self.wide_hold += 0.02
                    if self.wide_hold >= 0.45:
                        self.post_getup = True; self.hard_impact = True; self.wide_hold = 0.0
                else:
                    self.wide_hold = 0.0
            if (self.narrow_phase == 0 and self.stumble_t <= 0.0 and self.spr_decel <= 0.0 and self.jog_decel <= 0.0 and
                upZ > 0.89 and pz > 0.82 * self.hS and mt["hSpd"] < 0.25 and mt["aSpd"] < 1.0 and feet_ok and com_ok):
                self.hard_impact = False; self.post_getup = False; self.wide_hold = 0.0
                self.shuf_streak = 0; self.shuf_esc = False; self.beh = "IDLE"
                self.settle_t = 1.4; self.crouch = 0.5
        elif not self.in_getup and (mt["aSpd"] > 2.8 or upZ < 0.72):
            self.beh = "STUMBLE"; self.hard_impact = True; self.post_getup = False
            self.narrow_phase = 0; self.apa_t = 0.0; self.jog_decel = 0.0; self.spr_decel = 0.0
            self.wide_hold = 0.0; self.shuf_streak = 0; self.shuf_esc = False; self.stumble_t = 0.45

        if self.settle_t > 0.0:
            self.settle_t = max(0.0, self.settle_t - 0.02)

        # IDLE hysteresis guard
        idle_break_reason = ""
        if self.beh == "IDLE" and not self.in_getup and cmd_mode == "IDLE":
            maxCom = 0.22 if self.settle_t > 0.0 else 0.18
            maxVel = 0.85 if self.settle_t > 0.0 else 0.62
            minUp = 0.82 if self.settle_t > 0.0 else 0.84
            minPz = 0.76 * self.hS
            tooWide = (fLat > (0.38 if self.v2130 else 0.36) * self.latScale or fFwd > (0.28 if self.v2130 else 0.26) * self.hS)
            chestBad = (mt["chUpZ"] < 0.94)
            if (chestBad or upZ < minUp or pz < minPz or abs(eF) > maxCom or abs(eL) > maxCom or
                abs(vF) > maxVel or abs(vL) > maxVel or tooWide):
                reasons = []
                if chestBad: reasons.append(f"chUpZ={mt['chUpZ']:.3f}")
                if upZ < minUp: reasons.append(f"upZ={upZ:.3f}")
                if pz < minPz: reasons.append(f"pz={pz:.3f}")
                if abs(eF) > maxCom: reasons.append(f"eF={eF:+.3f}")
                if abs(eL) > maxCom: reasons.append(f"eL={eL:+.3f}")
                if abs(vF) > maxVel: reasons.append(f"vF={vF:+.3f}")
                if abs(vL) > maxVel: reasons.append(f"vL={vL:+.3f}")
                if tooWide: reasons.append(f"wide={fLat:.2f}/{fFwd:.2f}")
                idle_break_reason = ",".join(reasons)
                self.beh = "STUMBLE"; self.hard_impact = True; self.post_getup = False
                self.stumble_t = 0.35 if tooWide else 0.45

        raw = np.zeros(33, dtype=np.float32)
        self.last_arm_reflex_g = 0.0
        alpha = 0.125
        sc = D.ACT_SCALE

        if self.v2130 and self.beh == "STUMBLE" and self.narrow_phase > 0 and not self.in_getup:
            self.last_pol_name = f"NARROW_P{self.narrow_phase}"
            side = self.narrow_side
            st_p = mt["lf"] if side > 0 else mt["rf"]; sw_p = mt["rf"] if side > 0 else mt["lf"]
            st_off = 26 if side > 0 else 19; sw_off = 19 if side > 0 else 26
            dx_st = float(mt["com"][0] - st_p[0]); dy_st = float(mt["com"][1] - st_p[1])
            eF_st = (dx_st * ch + dy_st * sh) * self.invH; eL_st = (-dx_st * sh + dy_st * ch) * self.invH
            dfx = float(sw_p[0] - st_p[0]); dfy = float(sw_p[1] - st_p[1])
            sw_fwd = (dfx * ch + dfy * sh) * self.invH; sw_lat = (-dfx * sh + dfy * ch) * self.invH
            sw_vlat = 0.0 if self.narrow_prev_sw_lat is None else (sw_lat - self.narrow_prev_sw_lat) / 0.02
            self.narrow_prev_sw_lat = sw_lat
            tgt_lat = -side * 0.25 * self.wS * self.invH; sw_z = float(sw_p[2]) * self.invH
            avW = _quat_rotate(self.d.qpos[3:7], self.d.qvel[3:6])
            rollVel = float(avW[0] * ch + avW[1] * sh); yawVel = float(avW[2])
            yawErr = _wrap(curYaw - self.narrow_yaw0)
            hz = max(-0.35, min(0.35, 1.4 * yawErr + 0.30 * yawVel))
            pT, rT = mt["pT"], mt["rT"]
            self.narrow_t += 0.02
            if self.narrow_phase == 1:
                alpha = 0.26
                r1 = min(1.0, self.narrow_t / 0.18)
                latB = max(1.0, 1.0 / max(0.84, self.wS))
                errL = (eL_st - (-side * 0.042)) * r1; errF = eF_st - 0.024
                xcomL_st = (eL_st - (-side * 0.042)) + vL / 3.16; xcomF_st = errF + vF / 3.16
                span = math.hypot(fLat * self.invH, fFwd * self.invH)
                st_kn = max(0.20, min(0.76, (0.20 + 1.15 * max(0.0, span - 0.28)) * r1 + 0.10 * (1.0 - r1)))
                st_hy = -0.48 * st_kn - 1.35 * errF - 0.40 * vF
                st_ay = max(-0.75, min(0.75, -0.32 * st_kn + 12.0 * errF + 3.8 * vF))
                st_hx = max(-0.55, min(0.55, (2.7 * latB) * errL + 0.85 * vL - 0.85 * rT + 0.22 * rollVel))
                st_ax = max(-0.62, min(0.62, (-7.8 * latB) * errL - 2.6 * vL))
                raw[st_off+0] = st_hy/sc[st_off+0]; raw[st_off+1] = st_hx/sc[st_off+1]; raw[st_off+2] = hz/sc[st_off+2]
                raw[st_off+3] = st_kn/sc[st_off+3]; raw[st_off+4] = st_ay/sc[st_off+4]; raw[st_off+5] = st_ax/sc[st_off+5]
                push_u = max(0.0, min(1.0, (-side * xcomL_st) / 0.16)) * r1
                sw_la = max(-0.62, min(0.62, (sw_lat - eL_st + side * 0.10 * self.wS * self.invH) / 0.78))
                sw_fa = max(-0.42, min(0.42, (sw_fwd - eF_st) / 0.78))
                sw_hx = max(-0.68, min(0.68, sw_la + (2.1 * latB) * errL * push_u))
                sw_ax = max(-0.65, min(0.65, -sw_la - (3.8 * latB) * errL * push_u))
                sw_hy = max(-0.45, min(0.45, -sw_fa - 0.55 * errF))
                sw_ay = max(-0.45, min(0.65, sw_fa + 0.36 * push_u + 5.0 * errF))
                raw[sw_off+0] = sw_hy/sc[sw_off+0]; raw[sw_off+1] = sw_hx/sc[sw_off+1]; raw[sw_off+2] = hz/sc[sw_off+2]
                raw[sw_off+3] = 0.03/sc[sw_off+3]; raw[sw_off+4] = sw_ay/sc[sw_off+4]; raw[sw_off+5] = sw_ax/sc[sw_off+5]
                trl = max(-0.18, min(0.18, 0.95 * errL))
                raw[1] = (-0.95*pT - 0.24*float(self.d.qvel[7]) + 0.06*st_kn)/sc[1]
                raw[2] = (-0.70*rT - 0.18*float(self.d.qvel[8]) + trl)/sc[2]
                raw[4] = (-0.65*pT - 0.18*float(self.d.qvel[10]))/sc[4]
                raw[5] = (-0.50*rT - 0.14*float(self.d.qvel[11]) + 0.65*trl)/sc[5]
                raw[9]=0.04/sc[9]; raw[10]=-0.10/sc[10]; raw[12]=-0.18/sc[12]
                raw[14]=0.04/sc[14]; raw[15]=0.10/sc[15]; raw[17]=-0.18/sc[17]
                shifted_ok = (abs(eL_st) < 0.105 and abs(xcomL_st) < 0.060 and abs(xcomF_st) < 0.075 and mt["chUpZ"] > 0.945)
                if shifted_ok and self.narrow_t >= 0.18:
                    self.narrow_phase = 2; self.narrow_t = 0.0
                    self.narrow_sw_hx0 = float(self.d.qpos[7 + sw_off + 1])
                elif self.narrow_t >= 0.95:
                    # NEVER lift a loaded foot on timeout! Safely abort back to recoveryPolicy_
                    self.narrow_phase = 0; self.narrow_t = 0.0; self.narrow_prev_sw_lat = None
                    self.narrow_cd = 1.6
                    self.hard_impact = True; self.post_getup = True; self.stumble_t = 0.30
            else:
                alpha = 0.44
                t_sw = 0.29 * math.sqrt(max(0.5, self.hS))
                u = min(1.0, self.narrow_t / t_sw); lb = math.sin(math.pi * min(1.0, u / 0.86))
                errL = eL_st - (-side * (0.040 + 0.045 * max(0.0, u - 0.50) / 0.50)); errF = eF_st - 0.026
                st_kn = 0.06 + 0.22 * (1.0 - u); st_hy = -0.45 * st_kn - 1.45 * errF - 0.42 * vF
                st_ay = max(-0.80, min(0.80, -0.22 * st_kn + 12.5 * errF + 4.2 * vF))
                st_ax = max(-0.75, min(0.75, -12.5 * errL - 4.2 * vL))
                st_hx = max(-0.50, min(0.50, side * 0.14 + 2.6 * errL + 1.0 * vL - 1.5 * rT + 0.25 * rollVel))
                raw[st_off+0]=st_hy/sc[st_off+0]; raw[st_off+1]=st_hx/sc[st_off+1]; raw[st_off+2]=hz/sc[st_off+2]
                raw[st_off+3]=st_kn/sc[st_off+3]; raw[st_off+4]=st_ay/sc[st_off+4]; raw[st_off+5]=st_ax/sc[st_off+5]
                ka = 1.25 + 1.15 * max(0.0, 1.0 - self.hS); kn_sw = 0.06 + ka * lb
                hy_sw = float(self.d.qpos[7+st_off+0]) - 0.58 * ka * lb + max(-0.55, min(0.55, 2.05 * sw_fwd))
                out_m = max(0.04, min(0.16, 0.088 + 0.36 * (1.0 - self.wS)))
                hx_tgt = max(-0.45, min(0.45, float(self.d.qpos[7+st_off+1]) - side*(out_m+0.015) - 1.55*(sw_lat - tgt_lat) - 0.22*sw_vlat))
                hx_tgt = min(hx_tgt, -out_m) if side > 0 else max(hx_tgt, out_m)
                # Lift-first! Hold initial hip_x while lifting clear of floor (u < 0.20), then adduct cleanly while airborne!
                ad_w = max(0.0, min(1.0, (u - 0.18) / 0.62))
                ad_w = ad_w * ad_w * (3.0 - 2.0 * ad_w)
                hx_sw = self.narrow_sw_hx0 + ad_w * (hx_tgt - self.narrow_sw_hx0)
                ay_sw = max(-0.55, min(0.45, -0.34 * lb + (1.0 - lb) * (-0.04)))
                raw[sw_off+0]=hy_sw/sc[sw_off+0]; raw[sw_off+1]=hx_sw/sc[sw_off+1]; raw[sw_off+2]=0.0
                raw[sw_off+3]=kn_sw/sc[sw_off+3]; raw[sw_off+4]=ay_sw/sc[sw_off+4]; raw[sw_off+5]=(-0.5*hx_sw)/sc[sw_off+5]
                trc = max(-0.20, min(0.20, 1.5 * errL + 0.5 * vL))
                raw[1]=(-0.95*pT - 0.24*float(self.d.qvel[7]))/sc[1]; raw[2]=(-0.75*rT - 0.22*float(self.d.qvel[8]) + trc)/sc[2]
                raw[4]=(-0.65*pT - 0.18*float(self.d.qvel[10]))/sc[4]; raw[5]=(-0.50*rT - 0.16*float(self.d.qvel[11]) + 0.6*trc)/sc[5]
                raw[9]=0.04/sc[9]; raw[10]=(-0.11-0.05*lb)/sc[10]; raw[12]=-0.20/sc[12]
                raw[14]=0.04/sc[14]; raw[15]=(0.11+0.05*lb)/sc[15]; raw[17]=-0.20/sc[17]
                if (u >= 0.85 and sw_z < 0.026) or self.narrow_t >= (t_sw + 0.08):
                    self.narrow_phase = 0; self.narrow_t = 0.0; self.narrow_prev_sw_lat = None
                    self.narrow_cd = 1.2
                    feet_done = (fLat <= 0.36 * self.latScale and fFwd <= 0.26 * self.hS)
                    if mt["chUpZ"] > 0.95 and upZ > 0.88 and feet_done and abs(eF) <= 0.11 and abs(eL) <= 0.11:
                        self.hard_impact = False; self.post_getup = False; self.wide_hold = 0.0
                        self.shuf_streak = 0; self.shuf_esc = False; self.beh = "IDLE"
                        self.settle_t = 1.4; self.crouch = 0.28
                    else:
                        self.hard_impact = True; self.post_getup = True; self.stumble_t = 0.22
            raw = np.clip(raw, -1.0, 1.0)
        elif self.v2130 and self.apa_t > 0.0 and not self.in_getup and self.beh != "STUMBLE":
            self.last_pol_name = "APA_GI"
            alpha = 0.35
            u = max(0.0, min(1.0, (self.apa_dur - self.apa_t) / max(0.05, self.apa_dur)))
            wBoost = max(1.0, self.wS * 1.15) if self.wS > 1.05 else 1.0
            errF = eF - 0.078 * u; errL = eL - self.apa_side * 0.095 * wBoost * u
            raw[1] = (-0.55*mt["pT"] - 0.16*float(self.d.qvel[7]) + 0.04*u)/sc[1]
            raw[2] = (-0.45*mt["rT"] - 0.16*float(self.d.qvel[8]))/sc[2]
            raw[4] = (-0.35*mt["pT"] - 0.12*float(self.d.qvel[10]) + 0.03*u)/sc[4]
            raw[5] = (-0.35*mt["rT"] - 0.12*float(self.d.qvel[11]))/sc[5]
            raw[9] = (0.04 + 0.06*self.apa_side*u)/sc[9]; raw[10] = -0.08/sc[10]; raw[12] = -0.18/sc[12]
            raw[14] = (0.04 - 0.06*self.apa_side*u)/sc[14]; raw[15] = 0.08/sc[15]; raw[17] = -0.18/sc[17]
            ankY = max(-0.75, min(0.75, 10.5*errF + 3.4*vF))
            ankX = max(-0.65, min(0.65, (-7.8*wBoost)*errL - 2.4*vL))
            hipX = max(-0.40, min(0.40, (2.5*wBoost)*errL + 0.9*vL))
            sw_off = 19 if self.apa_side > 0 else 26; st_off = 26 if self.apa_side > 0 else 19
            raw[st_off+0]=(-0.02-0.06*u)/sc[st_off+0]; raw[st_off+1]=((0.015 if st_off==26 else -0.015)+hipX)/sc[st_off+1]
            raw[st_off+3]=(0.04+0.08*u)/sc[st_off+3]; raw[st_off+4]=ankY/sc[st_off+4]; raw[st_off+5]=ankX/sc[st_off+5]
            raw[sw_off+0]=(-0.02-0.18*u)/sc[sw_off+0]; raw[sw_off+1]=((0.015 if sw_off==26 else -0.015)+hipX)/sc[sw_off+1]
            raw[sw_off+3]=(0.04+0.30*u)/sc[sw_off+3]; raw[sw_off+4]=(ankY-0.14*u)/sc[sw_off+4]; raw[sw_off+5]=ankX/sc[sw_off+5]
            raw = np.clip(raw, -1.0, 1.0)
            self.apa_t = max(0.0, self.apa_t - 0.02)
            if self.apa_t <= 0.0:
                self.walk_ramp = 0.35
        elif self.beh == "IDLE" and cmd_mode == "IDLE" and not self.in_getup and upZ > 0.74 and pz > 0.72 * self.hS:
            self.last_pol_name = "IDLE_PD"
            alpha = 0.35
            hSpdI = mt["hSpd"] * self.invH
            instab = max(0.0, min(1.0, (abs(eF) + abs(eL) - 0.03) * 8.0 + hSpdI * 1.5 + max(0.0, self.settle_t / 1.4) * 0.6))
            self.crouch += (0.50 * instab - self.crouch) * 0.08
            xcomF = eF + vF / 3.16
            hipS = (max(-0.22, min(0.22, 1.35 * (abs(xcomF) - 0.02) * (1.0 if xcomF > 0 else -1.0))) if (self.v2130 and abs(xcomF) > 0.02) else 0.0)
            kn = 0.04 + 0.32 * self.crouch
            hp = -0.02 - 0.18 * self.crouch - hipS
            fwdFade = max(0.0, 1.0 - max(0.0, xcomF) / 0.05) if self.v2130 else 1.0
            ankC = -0.14 * self.crouch * fwdFade
            raw[1] = (-0.55 * mt["pT"] - 0.16 * float(self.d.qvel[7]) - 0.30 * hipS) / sc[1]
            raw[2] = (-0.45 * mt["rT"] - 0.16 * float(self.d.qvel[8])) / sc[2]
            raw[4] = (-0.35 * mt["pT"] - 0.12 * float(self.d.qvel[10]) - 0.25 * hipS) / sc[4]
            raw[5] = (-0.35 * mt["rT"] - 0.12 * float(self.d.qvel[11])) / sc[5]
            raw[9] = 0.04 / sc[9]; raw[10] = -0.07 / sc[10]; raw[12] = -0.18 / sc[12]
            raw[14] = 0.04 / sc[14]; raw[15] = 0.07 / sc[15]; raw[17] = -0.18 / sc[17]
            ankY = max(-0.75, min(0.75, (10.5 if self.v2130 else 9.0) * eF + (3.6 if self.v2130 else 3.0) * vF + ankC))
            ankX = max(-0.60, min(0.60, -6.0 * eL - 2.2 * vL))
            hipX = max(-0.35, min(0.35, 2.0 * eL + 0.9 * vL))
            raw[19] = hp / sc[19]; raw[26] = hp / sc[26]
            raw[20] = (-0.015 + hipX) / sc[20]; raw[27] = (0.015 + hipX) / sc[27]
            raw[22] = kn / sc[22]; raw[29] = kn / sc[29]
            raw[23] = ankY / sc[23]; raw[30] = ankY / sc[30]
            raw[24] = ankX / sc[24]; raw[31] = ankX / sc[31]
        elif self.in_getup:
            self.last_pol_name = self.getup_pol_key
            gpol = self.pols[self.getup_pol_key]
            obs = build_getup_obs(self.d, self.ss, self.pa, self.hS, 1.0, 1.0, goal_yaw=self.tgt_yaw, obs_dim=int(gpol["obs_dim"]))
            raw = np.clip(infer_getw(gpol, obs), -1.0, 1.0).astype(np.float32)
        else:
            cmdSpd = target_spd if (cmd_mode != "IDLE" and self.beh != "STUMBLE") else 0.0
            desYaw = self.tgt_yaw
            if self.beh == "STUMBLE" and not self.in_getup:
                if self.spr_decel > 0.0 and not self.hard_impact and not self.post_getup:
                    self.spr_decel = max(0.0, self.spr_decel - 0.02)
                    cmdSpd = 2.0 * self.hS
                    if self.spr_decel <= 0.0:
                        self.use_spr = False; self.use_run = False
                elif self.v2130 and self.jog_decel > 0.0 and not self.hard_impact and not self.post_getup:
                    self.jog_decel = max(0.0, self.jog_decel - 0.02)
                    cmdSpd = 1.25 * self.hS
                    if self.jog_decel <= 0.0:
                        self.use_run = False
                else:
                    cmdSpd = 0.0
            elif cmd_mode == "WALK" and goal_xy is not None:
                gx, gy = goal_xy
                cx, cy_p = float(self.d.qpos[0]), float(self.d.qpos[1])
                dist = math.hypot(gx - cx, gy - cy_p)
                if dist > 0.25:
                    rawDes = math.atan2(gy - cy_p, gx - cx)
                    errB = _wrap(rawDes - curYaw)
                    if self.walk_pivoting and abs(errB) < 0.38:
                        self.walk_pivoting = False; self.walk_ramp = 0.0
                    elif not self.walk_pivoting and abs(errB) > 0.95 and dist > 0.45:
                        self.walk_pivoting = True; self.walk_ramp = 0.0
                    if self.walk_pivoting:
                        dyaw = max(-1.55, min(1.55, errB * 1.50))
                        cmdSpd = 0.68
                    else:
                        self.walk_ramp = min(1.0, self.walk_ramp + 1.8 * 0.02)
                        hv = mt["hSpd"]
                        vy = math.atan2(float(self.d.qvel[1]), float(self.d.qvel[0])) if hv > 0.35 else curYaw
                        eff = curYaw + 0.50 * _wrap(vy - curYaw)
                        dyaw = max(-1.55, min(1.55, _wrap(rawDes - eff) * 2.4))
                        maxW = target_spd
                        turnFrac = max(0.0, min(1.0, (abs(errB) - 0.25) / 0.40))
                        turnCap = maxW + (0.85 - maxW) * turnFrac
                        spdT = min(turnCap, max(0.75, min(maxW, dist * 1.15)) * max(0.45, math.cos(min(1.2, abs(errB)))))
                        cmdSpd = 0.75 + (spdT - 0.75) * self.walk_ramp
                    desYaw = _wrap(curYaw + dyaw)
            obs = D.build_obs(self.d, self.ss, self.pa, desYaw, cmdSpd, self.hS)
            obs[148] = 1.0 if cmdSpd > 2.2 else 0.0
            if self.post_getup:
                self.last_pol_name = "REC"; raw = self.pols["rec"].forward(obs)
            elif self.hard_impact:
                self.last_pol_name = "IMP"; raw = self.pols["imp"].forward(obs)
            elif self.beh == "STUMBLE" and self.spr_decel > 0.0 and self.use_spr:
                self.last_pol_name = "SPR_DECEL"; raw = self.pols["spr"].forward(obs)
            elif self.v2130 and self.beh == "STUMBLE" and self.jog_decel > 0.0 and self.use_run:
                self.last_pol_name = "JOG_DECEL"; raw = self.pols["run"].forward(obs)
            elif self.beh == "STUMBLE":
                self.last_pol_name = "STOP"; raw = self.pols["stop"].forward(obs)
            elif self.use_spr:
                self.last_pol_name = "SPR"; raw = self.pols["spr"].forward(obs)
            elif self.use_run:
                self.last_pol_name = "RUN"; raw = self.pols["run"].forward(obs)
            else:
                self.last_pol_name = "WALK"; raw = self.pols["amp"].forward(obs)

            # Vestibular arm reflex (v2.13.0 suppresses during calm voluntary stop!)
            tilt_arm = math.hypot(mt["pT"], mt["rT"])
            allow_arm_r = (not self.v2130) or (self.hard_impact or self.post_getup or tilt_arm > 0.22)
            if enable_arm_reflex and allow_arm_r and self.beh == "STUMBLE" and not self.in_getup:
                hSpdN = math.hypot(vF, vL)
                tilt = math.hypot(mt["pT"], mt["rT"])
                avW = _quat_rotate(self.d.qpos[3:7], self.d.qvel[3:6])
                wF = ch * avW[0] + sh * avW[1]; wL = -sh * avW[0] + ch * avW[1]
                wMag = math.hypot(wF, wL)
                amp = max(0.0, min(1.0, max(0.0, hSpdN - 0.22) * 0.90 + max(0.0, tilt - 0.07) * 2.4 + max(0.0, wMag - 0.45) * 0.32))
                if amp >= 1e-3:
                    baseGain = 0.55 if (self.hard_impact or self.post_getup) else 0.28
                    g = baseGain * amp
                    self.last_arm_reflex_g = g
                    sy = max(-1.05, min(0.75, 0.80 * vF + 1.45 * mt["pT"] + 0.22 * wL))
                    rsx = max(-1.05, min(-0.08, -0.14 - 0.42 * amp - 0.55 * max(0.0, vL) - 0.85 * max(0.0, mt["rT"])))
                    lsx = max(0.08, min(1.05, 0.14 + 0.42 * amp + 0.55 * max(0.0, -vL) + 0.85 * max(0.0, -mt["rT"])))
                    el = -0.16 - 0.50 * amp
                    kIdx = (9, 10, 11, 12, 14, 15, 16, 17)
                    kTgt = (sy, rsx, 0.0, el, sy, lsx, 0.0, el)
                    for jj, tt in zip(kIdx, kTgt):
                        tAct = max(-1.0, min(1.0, tt / D.ACT_SCALE[jj]))
                        raw[jj] += g * (tAct - raw[jj])

        self.pa[:] = raw
        for _ in range(4):
            self.fa += alpha * (self.pa - self.fa)
            self.d.ctrl[:] = self.fa * D.ACT_SCALE
            mujoco.mj_step(self.m, self.d)
        self.sim_t += 0.02
        mt["beh"] = self.beh
        mt["prev_beh"] = prev_beh
        mt["pol"] = self.last_pol_name
        mt["arm_g"] = self.last_arm_reflex_g
        mt["idle_break"] = idle_break_reason
        return mt


def count_foot_moves(rf_arr: np.ndarray, lf_arr: np.ndarray, t_arr: np.ndarray,
                     lift_thr: float = 0.022, plant_thr: float = 0.018, slide_thr: float = 0.04) -> dict:
    """Detect BOTH lifted steps (even low 2.2cm lifts!) AND ground-dragging slides (>4cm)."""
    events = []
    for side, arr in (("R", rf_arr), ("L", lf_arr)):
        air = False; start_xy = arr[0, :2].copy(); pk_z = float(arr[0, 2])
        anchor_xy = arr[0, :2].copy()
        for i in range(1, len(arr)):
            z = float(arr[i, 2])
            if not air and z > lift_thr:
                air = True; start_xy = arr[i - 1, :2].copy(); pk_z = z
            elif air:
                pk_z = max(pk_z, z)
                if z < plant_thr:
                    disp = float(np.linalg.norm(arr[i, :2] - start_xy))
                    events.append(dict(t=float(t_arr[i]), side=side, kind="step", disp=round(disp, 3), pk_cm=round(pk_z * 100.0, 1)))
                    air = False; anchor_xy = arr[i, :2].copy()
            else:
                d_slide = float(np.linalg.norm(arr[i, :2] - anchor_xy))
                if d_slide >= slide_thr:
                    events.append(dict(t=float(t_arr[i]), side=side, kind="slide", disp=round(d_slide, 3), pk_cm=round(z * 100.0, 1)))
                    anchor_xy = arr[i, :2].copy()
    events.sort(key=lambda e: e["t"])
    n_r = sum(1 for e in events if e["side"] == "R")
    n_l = sum(1 for e in events if e["side"] == "L")
    alt = sum(1 for i in range(1, len(events)) if events[i]["side"] != events[i - 1]["side"])
    short30 = sum(1 for e in events if e["disp"] <= 0.30)
    tiny15 = sum(1 for e in events if e["disp"] <= 0.15)
    low_lift = sum(1 for e in events if e["kind"] == "step" and e["pk_cm"] < 4.5)
    return dict(n_tot=len(events), n_r=n_r, n_l=n_l, alt=alt, short30=short30, tiny15=tiny15, low_lift=low_lift, events=events[:10])


def run_suite1_post_getup(pols: dict, v2130: bool = False) -> dict:
    """72 full FALLEN -> GETUP -> STUMBLE -> IDLE trials (3 variants x 6 poses x 4 archetypes)."""
    anomalies = []
    tot = 0; refalls = 0; idle_breaks = 0; sway_shuf = 0; slow_settle = 0
    for vkey in ("get_calm", "get_crisp", "get_sub"):
        for pname, pit, rol, z0 in AUDIT_POSES:
            for aname, hS, wS in ARCHS:
                tot += 1
                sim = CppFsmSim(pols, hS, wS, v2130=v2130)
                sim.getup_pol_key = vkey
                sim.d.qpos[2] = z0 * hS
                sim.d.qpos[3:7] = _quat_mul(_quat_axis([0, 1, 0], pit), _quat_axis([1, 0, 0], rol))
                mujoco.mj_forward(sim.m, sim.d)
                sim.in_getup = True; sim.beh = "FALLEN"
                stood_t = None; idle_t = None; refell = False
                bounces = []; post_rf, post_lf, post_t, post_ef, post_pol = [], [], [], [], []
                for s in range(600):  # 12s
                    mt = sim.step_fsm(cmd_mode="IDLE")
                    if stood_t is None and not sim.in_getup and mt["beh"] == "STUMBLE":
                        stood_t = sim.sim_t
                    if stood_t is not None:
                        if sim.in_getup:
                            refell = True; break
                        if mt["idle_break"]:
                            bounces.append(f"{sim.sim_t-stood_t:.2f}s:{mt['idle_break']}")
                        if idle_t is None and mt["beh"] == "IDLE":
                            idle_t = sim.sim_t
                        if sim.sim_t - stood_t <= 5.0:
                            post_rf.append(mt["rf"]); post_lf.append(mt["lf"])
                            post_t.append(sim.sim_t - stood_t); post_ef.append(mt["eF"]); post_pol.append(mt["pol"])
                if refell:
                    refalls += 1
                    anomalies.append(dict(case=f"{vkey}/{pname}/{aname}", type="REFALL"))
                    continue
                if stood_t is None:
                    anomalies.append(dict(case=f"{vkey}/{pname}/{aname}", type="NO_STAND"))
                    continue
                ef_arr = np.array(post_ef)
                # Count slow fore-aft sway reversals (|eF| > 0.045)
                ef_s = np.convolve(ef_arr, np.ones(5)/5.0, mode="same") if len(ef_arr) >= 5 else ef_arr
                zc = int(np.sum((ef_s[:-1] * ef_s[1:]) < 0)) if len(ef_s) > 2 else 0
                ef_ptp = float(np.ptp(ef_arr)) if len(ef_arr) else 0.0
                fm = count_foot_moves(np.array(post_rf), np.array(post_lf), np.array(post_t)) if len(post_t) > 5 else dict(n_tot=0, short30=0, tiny15=0, low_lift=0, alt=0, events=[])
                dt_idle = (idle_t - stood_t) if idle_t is not None else 9.9
                if bounces: idle_breaks += 1
                if dt_idle > 2.0: slow_settle += 1
                is_sway_shuf = (len(bounces) > 0 or dt_idle > 1.8 or fm["short30"] >= 3 or (ef_ptp > 0.14 and zc >= 2))
                if is_sway_shuf:
                    sway_shuf += 1
                    anomalies.append(dict(
                        case=f"{vkey}/{pname}/{aname}",
                        dt_idle=round(dt_idle, 2), bounces=bounces[:3],
                        ef_ptp=round(ef_ptp, 3), ef_zc=zc,
                        moves=fm["n_tot"], short30=fm["short30"], tiny15=fm["tiny15"],
                        low_lift=fm["low_lift"], alt=fm["alt"],
                        pols=sorted(set(post_pol)),
                        end_beh=sim.beh,
                    ))
    return dict(
        total=tot, refalls=refalls, idle_breaks=idle_breaks,
        slow_settle_gt2s=slow_settle, sway_or_shuf_cases=sway_shuf,
        top_anomalies=sorted(anomalies, key=lambda x: (-x.get("short30", 0), -x.get("dt_idle", 0)))[:14],
    )


def run_suite2_wide_to_narrow(pols: dict, v2130: bool = False) -> dict:
    """Measure wide-stance upright -> narrow-stance transition kinematics (single-step vs bilateral shuffle)."""
    rows = []
    for aname, hS, wS in ARCHS:
        for fLat_tgt in (0.46, 0.56):
            sim = CppFsmSim(pols, hS, wS, v2130=v2130)
            # Set upright wide lateral stance cleanly using hip_x abduction & ankle_x compensation
            hip_ang = math.asin(max(-0.5, min(0.5, (fLat_tgt - 0.21 * wS) / (2.0 * 0.83 * hS))))
            sim.d.qpos[7 + 20] = -hip_ang   # r_hip_x (abduct right)
            sim.d.qpos[7 + 27] =  hip_ang   # l_hip_x (abduct left)
            sim.d.qpos[7 + 24] =  hip_ang   # r_ankle_x flat
            sim.d.qpos[7 + 31] = -hip_ang   # l_ankle_x flat
            sim.d.qpos[2] = 0.945 * hS * math.cos(hip_ang)
            mujoco.mj_forward(sim.m, sim.d)
            # Drop feet onto floor cleanly & settle 0.2s in IDLE
            min_z = min(float(sim.d.site_xpos[sim.ss[7]][2]), float(sim.d.site_xpos[sim.ss[9]][2]))
            sim.d.qpos[2] -= (min_z - 0.002)
            mujoco.mj_forward(sim.m, sim.d)
            # Trigger exact C++ wide-stance handoff to recoveryPolicy_
            sim.beh = "STUMBLE"; sim.post_getup = True; sim.hard_impact = True; sim.stumble_t = 0.25
            mt0 = sim.metrics()
            rfs, lfs, ts, eLs, fLats, rf_fzs, lf_fzs = [], [], [], [], [], [], []
            narrow_t = None; fell = False
            for s in range(250):  # 5s
                mt = sim.step_fsm(cmd_mode="IDLE")
                if mt["upZ"] < 0.55 or mt["pz"] < 0.52 * hS:
                    fell = True; break
                rfs.append(mt["rf"]); lfs.append(mt["lf"]); ts.append(sim.sim_t)
                eLs.append(mt["eL"]); fLats.append(mt["fLat"])
                rf_fzs.append(mt["rf_fz"]); lf_fzs.append(mt["lf_fz"])
                if narrow_t is None and mt["beh"] == "IDLE":
                    narrow_t = sim.sim_t
            fm = count_foot_moves(np.array(rfs), np.array(lfs), np.array(ts))
            r_disp = float(np.linalg.norm(rfs[-1][:2] - rfs[0][:2])) if rfs else 0.0
            l_disp = float(np.linalg.norm(lfs[-1][:2] - lfs[0][:2])) if lfs else 0.0
            # Check unilateral unloading: did one foot drop to <15% body weight before stepping?
            bw = sum(sim.m.body_mass) * 9.81
            min_rf_pct = min(rf_fzs) / bw * 100.0 if rf_fzs else 100.0
            min_lf_pct = min(lf_fzs) / bw * 100.0 if lf_fzs else 100.0
            max_eL_shift = max(abs(x) for x in eLs) if eLs else 0.0
            is_single_step = (not fell and fm["n_tot"] <= 2 and (min(r_disp, l_disp) < 0.06 and max(r_disp, l_disp) > 0.12))
            rows.append(dict(
                arch=aname, init_fLat=round(mt0["fLat"], 2), end_fLat=round(fLats[-1], 2) if fLats else 9.0,
                fell=fell, narrow_t=round(narrow_t, 2) if narrow_t else 9.9,
                n_moves=fm["n_tot"], n_r=fm["n_r"], n_l=fm["n_l"], alt=fm["alt"],
                r_disp_cm=round(r_disp*100, 1), l_disp_cm=round(l_disp*100, 1),
                max_eL_cm=round(max_eL_shift*100, 1),
                min_rf_bw_pct=round(min_rf_pct, 1), min_lf_bw_pct=round(min_lf_pct, 1),
                single_step_like=is_single_step,
                first_events=fm["events"][:5],
            ))
    return dict(
        n_cases=len(rows),
        single_step_count=sum(1 for r in rows if r["single_step_like"]),
        bilateral_shuffle_count=sum(1 for r in rows if r["n_r"] > 0 and r["n_l"] > 0),
        avg_moves=round(float(np.mean([r["n_moves"] for r in rows])), 2),
        rows=rows,
    )


def run_suite3_gait_transitions(pols: dict, v2130: bool = False) -> dict:
    """Measure 3A Gait Initiation (IDLE->WALK) and 3B Gait Termination (WALK/JOG->STOP->IDLE)."""
    # 3A: Gait Initiation
    gi_rows = []
    for aname, hS, wS in ARCHS:
        for spd in (0.90, 1.25):
            sim = CppFsmSim(pols, hS, wS, v2130=v2130)
            # Calm IDLE for 0.8s first
            for _ in range(40):
                sim.step_fsm(cmd_mode="IDLE")
            # Command straight walk to (6.0, 0.0)
            sim.beh = "WANDER"; sim.walk_pivoting = False; sim.walk_ramp = 0.0
            if v2130:
                sim.apa_dur = 0.20 * max(1.0, wS)
                sim.apa_t = sim.apa_dur; sim.apa_side = 1.0
            rfs, lfs, ts, vs, chPs, chRs, eLs, qaccs = [], [], [], [], [], [], [], []
            rf_fzs, lf_fzs = [], []
            t0 = sim.sim_t; fell = False; t80 = None; first_lift_t = None; first_lift_side = None
            pre_lift_eL = 0.0
            for s in range(150):  # 3.0s
                mt = sim.step_fsm(goal_xy=(6.0, 0.0), cmd_mode="WALK", target_spd=spd)
                if mt["upZ"] < 0.55 or mt["pz"] < 0.52 * hS:
                    fell = True; break
                dt = sim.sim_t - t0
                rfs.append(mt["rf"]); lfs.append(mt["lf"]); ts.append(dt)
                vs.append(mt["vF"] * hS); chPs.append(mt["chP"]); chRs.append(mt["chR"])
                eLs.append(mt["eL"]); qaccs.append(mt["qacc_rms"])
                rf_fzs.append(mt["rf_fz"]); lf_fzs.append(mt["lf_fz"])
                if t80 is None and mt["vF"] * hS >= 0.80 * spd:
                    t80 = dt
                if first_lift_t is None:
                    if mt["rf"][2] > 0.032:
                        first_lift_t = dt; first_lift_side = "R"; pre_lift_eL = mt["eL"]
                    elif mt["lf"][2] > 0.032:
                        first_lift_t = dt; first_lift_side = "L"; pre_lift_eL = mt["eL"]
            fm = count_foot_moves(np.array(rfs), np.array(lfs), np.array(ts))
            first_step_m = fm["events"][0]["disp"] if fm["events"] else 0.0
            # Expected lateral COM shift sign: lifting R foot -> COM should shift LEFT (+eL); lifting L -> RIGHT (-eL)
            apa_sign_ok = (first_lift_side == "R" and pre_lift_eL > 0.015) or (first_lift_side == "L" and pre_lift_eL < -0.015)
            gi_rows.append(dict(
                arch=aname, spd=spd, fell=fell,
                apa_lift_t=round(first_lift_t, 2) if first_lift_t else 9.9,
                apa_side=first_lift_side, pre_lift_eL_cm=round(pre_lift_eL*100, 1), apa_sign_ok=apa_sign_ok,
                first_step_cm=round(first_step_m*100, 1),
                t80_s=round(t80, 2) if t80 else 9.9,
                init_chP_rng=f"{min(chPs[:50]):+.1f}..{max(chPs[:50]):+.1f}" if chPs else "0",
                init_chR_pk=round(max(abs(x) for x in chRs[:50]), 1) if chRs else 0.0,
                init_qacc=round(float(np.mean(qaccs[:25])), 1) if qaccs else 0.0,
                steady_qacc=round(float(np.mean(qaccs[75:])), 1) if len(qaccs) > 75 else 0.0,
            ))

    # 3B: Gait Termination (WALK 0.90/1.25 + JOG 2.25 -> STOP -> IDLE)
    gt_rows = []
    for aname, hS, wS in ARCHS:
        for mode_name, spd in (("WALK_090", 0.90), ("WALK_125", 1.25), ("JOG_225", 2.25)):
            sim = CppFsmSim(pols, hS, wS, v2130=v2130)
            sim.beh = "WANDER"
            if mode_name.startswith("JOG"):
                sim.use_run = True
            # Walk/Jog 2.2s to steady state
            for _ in range(110):
                sim.step_fsm(goal_xy=(20.0, 0.0), cmd_mode=("WALK" if not sim.use_run else "JOG"), target_spd=spd)
            # Trigger exact C++ calm arrival stop (STUMBLE, hardImpact=false)
            x0 = float(sim.d.qpos[0]); t0 = sim.sim_t
            sim.beh = "STUMBLE"; sim.hard_impact = False; sim.post_getup = False
            if v2130 and mode_name.startswith("JOG"):
                sim.jog_decel = 0.14; sim.use_run = True; sim.use_spr = False; sim.stumble_t = 0.35; sim.settle_t = 1.6
            else:
                sim.use_run = False; sim.use_spr = False; sim.stumble_t = 0.25; sim.settle_t = 1.6
            rfs, lfs, ts, chPs, armGs, shX_max = [], [], [], [], [], 0.0
            stop_t = None; bounces = 0; wide_ho = False; shuf_esc = False; fell = False
            for s in range(250):  # 5.0s
                mt = sim.step_fsm(cmd_mode="IDLE")
                if mt["upZ"] < 0.55 or mt["pz"] < 0.52 * hS:
                    fell = True; break
                dt = sim.sim_t - t0
                rfs.append(mt["rf"]); lfs.append(mt["lf"]); ts.append(dt)
                chPs.append(mt["chP"]); armGs.append(mt["arm_g"])
                shX_max = max(shX_max, abs(mt["r_shx"]), abs(mt["l_shx"]))
                if mt["idle_break"]: bounces += 1
                if sim.post_getup: wide_ho = True
                if sim.shuf_esc: shuf_esc = True
                if stop_t is None and mt["beh"] == "IDLE":
                    stop_t = dt
            fm = count_foot_moves(np.array(rfs), np.array(lfs), np.array(ts))
            end_mt = sim.metrics()
            gt_rows.append(dict(
                arch=aname, mode=mode_name, fell=fell,
                stop_dist_m=round(float(sim.d.qpos[0]) - x0, 2),
                stop_t_s=round(stop_t, 2) if stop_t else 9.9,
                n_moves=fm["n_tot"], short30=fm["short30"], tiny15=fm["tiny15"],
                chP_rng=f"{min(chPs):+.1f}..{max(chPs):+.1f}" if chPs else "0",
                max_arm_reflex_g=round(max(armGs), 2) if armGs else 0.0,
                max_shX_deg=round(shX_max, 1),
                bounces=bounces, wide_ho=wide_ho, shuf_esc=shuf_esc,
                end_fLat=round(end_mt["fLat"], 2), end_fFwd=round(end_mt["fFwd"], 2),
            ))
    return dict(gait_initiation=gi_rows, gait_termination=gt_rows)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2130", action="store_true")
    ap.add_argument("--stop-bin", type=Path, default=None)
    args = ap.parse_args()
    pols = _load_policies()
    if args.stop_bin is not None:
        pols["stop"] = D.FastAmpw(args.stop_bin)
    tag = "v2.13.0" if args.v2130 else "v2.12.0"
    print(f"=== SUITE 1 ({tag}): POST-GETUP SWAY & SHUFFLE (72 TRIALS) ===", flush=True)
    s1 = run_suite1_post_getup(pols, v2130=args.v2130)
    print(json.dumps(s1, indent=2), flush=True)
    print(f"\n=== SUITE 2 ({tag}): WIDE-TO-NARROW STANCE (8 TRIALS) ===", flush=True)
    s2 = run_suite2_wide_to_narrow(pols, v2130=args.v2130)
    print(json.dumps(s2, indent=2), flush=True)
    print(f"\n=== SUITE 3 ({tag}): GAIT INITIATION & TERMINATION ===", flush=True)
    s3 = run_suite3_gait_transitions(pols, v2130=args.v2130)
    print(json.dumps(s3, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)), flush=True)


if __name__ == "__main__":
    main()
