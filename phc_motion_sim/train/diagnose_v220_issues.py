"""Quantitative root-cause diagnostic for PHYSHUMAN v2.2.0 user-reported motion defects:
  1. Unnaturally limp arms & short mincing strides while running/walking
  2. Unnaturally bent or crossed/folded arms while standing / settling / recovering / stopping
  3. Weak walk-to-stop (and run-to-stop, plus direct MOVE_TO_USER_TARGET -> IDLE jump!)

Tests across ALL 6 body archetypes (exact match to MuJoCoSimulationCore.cpp kArchetypes[6]).
Zero guessing — pure MuJoCo 4.1.0 measurements.
"""

from __future__ import annotations

import json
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

ROOT = Path(__file__).resolve().parents[1]
POL_DIR = Path(r"d:\human_physics\android_demo\app\src\main\assets\policies")
EXITS_NPZ = ROOT / "data" / "getup_exit_states.npz"
XML_BASE = ROOT / "models" / "phc_humanoid.xml"

ACT_SCALE = np.array([
    1.0, 1.1, 0.75, 1.0, 0.95, 0.70, 1.3, 0.9, 0.75,
    2.8, 2.5, 2.0, 2.6, 1.3, 2.8, 2.5, 2.0, 2.6, 1.3,
    2.2, 1.1, 1.0, 2.6, 1.1, 0.65, 1.0,
    2.2, 1.1, 1.0, 2.6, 1.1, 0.65, 1.0,
], dtype=np.float32)

KEYPOINT_SITES = [
    "head_site", "chest_site",
    "r_elbow_site", "r_hand_site",
    "l_elbow_site", "l_hand_site",
    "r_knee_site", "r_foot_site",
    "l_knee_site", "l_foot_site",
]

ARCHETYPES = [
    ("Standard",   1.00, 1.00),
    ("TallLean",   1.10, 0.88),
    ("Petite",     0.88, 0.88),
    ("Athletic",   1.04, 1.08),
    ("Stocky",     0.92, 1.18),
    ("TallBroad",  1.10, 1.15),
]

# Joint indices inside qpos[7:40] / prev_act[0:33]
J_ABZ, J_ABY, J_ABX = 0, 1, 2
J_CHZ, J_CHY, J_CHX = 3, 4, 5
J_NKZ, J_NKY, J_NKX = 6, 7, 8
J_RSY, J_RSX, J_RSZ, J_REL, J_RWR = 9, 10, 11, 12, 13
J_LSY, J_LSX, J_LSZ, J_LEL, J_LWR = 14, 15, 16, 17, 18
J_RHY, J_RHX, J_RHZ, J_RK, J_RAY, J_RAX, J_RTO = 19, 20, 21, 22, 23, 24, 25
J_LHY, J_LHX, J_LHZ, J_LK, J_LAY, J_LAX, J_LTO = 26, 27, 28, 29, 30, 31, 32


class FastAmpw:
    def __init__(self, path: Path) -> None:
        import struct
        buf = path.read_bytes()
        magic, obs_d, h1, h2, act_d = struct.unpack_from("<4sIIII", buf, 0)
        assert magic == b"AMPW", f"Bad magic {magic} in {path}"
        off = 20
        def take(n):
            nonlocal off
            arr = np.frombuffer(buf, dtype="<f4", count=n, offset=off).copy()
            off += n * 4
            return arr
        self.mean = take(obs_d)
        self.inv = take(obs_d)
        self.w0 = take(h1 * obs_d).reshape(h1, obs_d)
        self.b0 = take(h1)
        self.w1 = take(h2 * h1).reshape(h2, h1)
        self.b1 = take(h2)
        self.w2 = take(act_d * h2).reshape(act_d, h2)
        self.b2 = take(act_d)

    def forward(self, obs: np.ndarray) -> np.ndarray:
        x = np.clip((obs - self.mean) * self.inv, -5.0, 5.0)
        h = self.w0 @ x + self.b0
        h = h / (1.0 + np.exp(-np.clip(h, -40.0, 40.0)))
        h = self.w1 @ h + self.b1
        h = h / (1.0 + np.exp(-np.clip(h, -40.0, 40.0)))
        return np.clip(self.w2 @ h + self.b2, -1.0, 1.0).astype(np.float32)


def build_archetype_model(hS: float, wS: float) -> mujoco.MjModel:
    """Exact XML scaling matching MuJoCoSimulationCore.cpp BuildAgentXmlBody/Actuators."""
    rS = 0.5 * (hS + wS)
    fS = hS * hS * wS * wS
    arm = 0.015 * fS
    def dmp(v): return v * fS
    def act_line(j, kp, kv, fr):
        return f"<position joint='{j}' kp='{kp*fS:.2f}' kv='{kv*fS:.2f}' forcelimited='true' forcerange='-{fr*fS:.2f} {fr*fS:.2f}'/>"
    acts = "\n    ".join([
        act_line("abdomen_z",150,15,160), act_line("abdomen_y",180,18,200), act_line("abdomen_x",150,15,160),
        act_line("chest_z",130,13,140), act_line("chest_y",150,15,160), act_line("chest_x",130,13,140),
        act_line("neck_z",35,3.5,45), act_line("neck_y",35,3.5,45), act_line("neck_x",28,2.8,35),
        act_line("r_shoulder_y",75,7.5,115), act_line("r_shoulder_x",75,7.5,115), act_line("r_shoulder_z",60,6.0,90), act_line("r_elbow",60,6.0,85), act_line("r_wrist_y",20,2.0,30),
        act_line("l_shoulder_y",75,7.5,115), act_line("l_shoulder_x",75,7.5,115), act_line("l_shoulder_z",60,6.0,90), act_line("l_elbow",60,6.0,85), act_line("l_wrist_y",20,2.0,30),
        act_line("r_hip_y",200,20,260), act_line("r_hip_x",150,15,190), act_line("r_hip_z",110,11,130), act_line("r_knee",180,18,230), act_line("r_ankle_y",120,12,160), act_line("r_ankle_x",60,6.0,75), act_line("r_toe_y",22,2.2,35),
        act_line("l_hip_y",200,20,260), act_line("l_hip_x",150,15,190), act_line("l_hip_z",110,11,130), act_line("l_knee",180,18,230), act_line("l_ankle_y",120,12,160), act_line("l_ankle_x",60,6.0,75), act_line("l_toe_y",22,2.2,35),
    ])
    xml = f"""<mujoco model="arch">
  <compiler angle="degree" inertiafromgeom="true"/>
  <option timestep="0.005" integrator="implicitfast" iterations="50" solver="Newton" tolerance="1e-6" gravity="0 0 -9.81"/>
  <default><joint armature="{arm:.6f}" limited="true"/><geom conaffinity="1" condim="3" friction="1.0 0.01 0.001" margin="0.001"/><position ctrllimited="false"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="60 60 0.1" condim="3" friction="1.0 0.01 0.001"/>
    <body name="pelvis" pos="0 0 {0.95*hS:.4f}">
      <freejoint name="root"/>
      <geom type="capsule" fromto="0 {-0.095*wS:.4f} 0 0 {0.095*wS:.4f} 0" size="{0.088*wS:.4f}" density="1050"/>
      <site name="pelvis_site" pos="0 0 0" size="0.02"/>
      <body name="abdomen" pos="0 0 {0.10*hS:.4f}">
        <joint name="abdomen_z" type="hinge" axis="0 0 1" range="-55 55" damping="{dmp(2.0):.4f}"/>
        <joint name="abdomen_y" type="hinge" axis="0 1 0" range="-45 65" damping="{dmp(2.0):.4f}"/>
        <joint name="abdomen_x" type="hinge" axis="1 0 0" range="-40 40" damping="{dmp(2.0):.4f}"/>
        <geom type="capsule" fromto="0 0 {0.01*hS:.4f} 0 0 {0.15*hS:.4f}" size="{0.092*wS:.4f}" density="1000"/>
        <body name="chest" pos="0 0 {0.17*hS:.4f}">
          <joint name="chest_z" type="hinge" axis="0 0 1" range="-55 55" damping="{dmp(1.8):.4f}"/>
          <joint name="chest_y" type="hinge" axis="0 1 0" range="-35 55" damping="{dmp(1.8):.4f}"/>
          <joint name="chest_x" type="hinge" axis="1 0 0" range="-35 35" damping="{dmp(1.8):.4f}"/>
          <geom type="capsule" fromto="0 {-0.105*wS:.4f} {0.13*hS:.4f} 0 {0.105*wS:.4f} {0.13*hS:.4f}" size="{0.102*wS:.4f}" density="1000"/>
          <site name="chest_site" pos="0 0 {0.14*hS:.4f}" size="0.02"/>
          <body name="head" pos="0 0 {0.27*hS:.4f}">
            <joint name="neck_z" type="hinge" axis="0 0 1" range="-75 75" damping="{dmp(1.0):.4f}"/>
            <joint name="neck_y" type="hinge" axis="0 1 0" range="-50 50" damping="{dmp(1.0):.4f}"/>
            <joint name="neck_x" type="hinge" axis="1 0 0" range="-40 40" damping="{dmp(1.0):.4f}"/>
            <geom type="sphere" pos="0 0 {0.10*hS:.4f}" size="{0.095*rS:.4f}" density="1050"/>
            <site name="head_site" pos="0 0 {0.10*hS:.4f}" size="0.02"/>
          </body>
          <body name="r_upper_arm" pos="0 {-0.195*wS:.4f} {0.19*hS:.4f}">
            <joint name="r_shoulder_y" type="hinge" axis="0 1 0" range="-175 95" damping="{dmp(0.8):.4f}"/>
            <joint name="r_shoulder_x" type="hinge" axis="1 0 0" range="-165 55" damping="{dmp(0.8):.4f}"/>
            <joint name="r_shoulder_z" type="hinge" axis="0 0 1" range="-115 115" damping="{dmp(0.6):.4f}"/>
            <geom type="capsule" fromto="0 0 0 0 0 {-0.29*hS:.4f}" size="{0.044*wS:.4f}" density="1000"/>
            <body name="r_forearm" pos="0 0 {-0.30*hS:.4f}">
              <joint name="r_elbow" type="hinge" axis="0 1 0" range="-150 5" damping="{dmp(0.5):.4f}"/>
              <site name="r_elbow_site" pos="0 0 0" size="0.018"/>
              <geom type="capsule" fromto="0 0 0 0 0 {-0.25*hS:.4f}" size="{0.036*wS:.4f}" density="1000"/>
              <body name="r_hand" pos="0 0 {-0.26*hS:.4f}">
                <joint name="r_wrist_y" type="hinge" axis="0 1 0" range="-75 75" damping="{dmp(0.4):.4f}"/>
                <geom type="sphere" pos="0 0 {-0.04*hS:.4f}" size="{0.042*rS:.4f}" density="1000"/>
                <site name="r_hand_site" pos="0 0 {-0.05*hS:.4f}" size="0.02"/>
              </body>
            </body>
          </body>
          <body name="l_upper_arm" pos="0 {0.195*wS:.4f} {0.19*hS:.4f}">
            <joint name="l_shoulder_y" type="hinge" axis="0 1 0" range="-175 95" damping="{dmp(0.8):.4f}"/>
            <joint name="l_shoulder_x" type="hinge" axis="1 0 0" range="-55 165" damping="{dmp(0.8):.4f}"/>
            <joint name="l_shoulder_z" type="hinge" axis="0 0 1" range="-115 115" damping="{dmp(0.6):.4f}"/>
            <geom type="capsule" fromto="0 0 0 0 0 {-0.29*hS:.4f}" size="{0.044*wS:.4f}" density="1000"/>
            <body name="l_forearm" pos="0 0 {-0.30*hS:.4f}">
              <joint name="l_elbow" type="hinge" axis="0 1 0" range="-150 5" damping="{dmp(0.5):.4f}"/>
              <site name="l_elbow_site" pos="0 0 0" size="0.018"/>
              <geom type="capsule" fromto="0 0 0 0 0 {-0.25*hS:.4f}" size="{0.036*wS:.4f}" density="1000"/>
              <body name="l_hand" pos="0 0 {-0.26*hS:.4f}">
                <joint name="l_wrist_y" type="hinge" axis="0 1 0" range="-75 75" damping="{dmp(0.4):.4f}"/>
                <geom type="sphere" pos="0 0 {-0.04*hS:.4f}" size="{0.042*rS:.4f}" density="1000"/>
                <site name="l_hand_site" pos="0 0 {-0.05*hS:.4f}" size="0.02"/>
              </body>
            </body>
          </body>
        </body>
      </body>
      <body name="r_thigh" pos="0 {-0.105*wS:.4f} {-0.04*hS:.4f}">
        <joint name="r_hip_y" type="hinge" axis="0 1 0" range="-130 55" damping="{dmp(1.5):.4f}"/>
        <joint name="r_hip_x" type="hinge" axis="1 0 0" range="-65 40" damping="{dmp(1.2):.4f}"/>
        <joint name="r_hip_z" type="hinge" axis="0 0 1" range="-55 55" damping="{dmp(1.0):.4f}"/>
        <geom type="capsule" fromto="0 0 0 0 0 {-0.41*hS:.4f}" size="{0.068*wS:.4f}" density="1050"/>
        <body name="r_shin" pos="0 0 {-0.42*hS:.4f}">
          <joint name="r_knee" type="hinge" axis="0 1 0" range="-3 150" damping="{dmp(1.0):.4f}"/>
          <site name="r_knee_site" pos="0 0 0" size="0.018"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-0.40*hS:.4f}" size="{0.050*wS:.4f}" density="1050"/>
          <body name="r_foot" pos="0 0 {-0.41*hS:.4f}">
            <joint name="r_ankle_y" type="hinge" axis="0 1 0" range="-55 65" damping="{dmp(0.6):.4f}"/>
            <joint name="r_ankle_x" type="hinge" axis="1 0 0" range="-35 35" damping="{dmp(0.5):.4f}"/>
            <geom type="box" pos="{0.035*hS:.4f} 0 {-0.026*hS:.4f}" size="{0.082*hS:.4f} {0.044*wS:.4f} {0.024*hS:.4f}" density="1100" solref="0.018 0.90" solimp="0.88 0.96 0.005"/>
            <site name="r_foot_site" pos="{0.035*hS:.4f} 0 {-0.048*hS:.4f}" size="0.018"/>
            <body name="r_toe" pos="{0.117*hS:.4f} 0 {-0.026*hS:.4f}">
              <joint name="r_toe_y" type="hinge" axis="0 1 0" range="-65 30" damping="{dmp(0.35):.4f}"/>
              <geom type="box" pos="{0.032*hS:.4f} 0 0" size="{0.034*hS:.4f} {0.042*wS:.4f} {0.018*hS:.4f}" density="1000" solref="0.018 0.90" solimp="0.88 0.96 0.005"/>
            </body>
          </body>
        </body>
      </body>
      <body name="l_thigh" pos="0 {0.105*wS:.4f} {-0.04*hS:.4f}">
        <joint name="l_hip_y" type="hinge" axis="0 1 0" range="-130 55" damping="{dmp(1.5):.4f}"/>
        <joint name="l_hip_x" type="hinge" axis="1 0 0" range="-40 65" damping="{dmp(1.2):.4f}"/>
        <joint name="l_hip_z" type="hinge" axis="0 0 1" range="-55 55" damping="{dmp(1.0):.4f}"/>
        <geom type="capsule" fromto="0 0 0 0 0 {-0.41*hS:.4f}" size="{0.068*wS:.4f}" density="1050"/>
        <body name="l_shin" pos="0 0 {-0.42*hS:.4f}">
          <joint name="l_knee" type="hinge" axis="0 1 0" range="-3 150" damping="{dmp(1.0):.4f}"/>
          <site name="l_knee_site" pos="0 0 0" size="0.018"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-0.40*hS:.4f}" size="{0.050*wS:.4f}" density="1050"/>
          <body name="l_foot" pos="0 0 {-0.41*hS:.4f}">
            <joint name="l_ankle_y" type="hinge" axis="0 1 0" range="-55 65" damping="{dmp(0.6):.4f}"/>
            <joint name="l_ankle_x" type="hinge" axis="1 0 0" range="-35 35" damping="{dmp(0.5):.4f}"/>
            <geom type="box" pos="{0.035*hS:.4f} 0 {-0.026*hS:.4f}" size="{0.082*hS:.4f} {0.044*wS:.4f} {0.024*hS:.4f}" density="1100" solref="0.018 0.90" solimp="0.88 0.96 0.005"/>
            <site name="l_foot_site" pos="{0.035*hS:.4f} 0 {-0.048*hS:.4f}" size="0.018"/>
            <body name="l_toe" pos="{0.117*hS:.4f} 0 {-0.026*hS:.4f}">
              <joint name="l_toe_y" type="hinge" axis="0 1 0" range="-65 30" damping="{dmp(0.35):.4f}"/>
              <geom type="box" pos="{0.032*hS:.4f} 0 0" size="{0.034*hS:.4f} {0.042*wS:.4f} {0.018*hS:.4f}" density="1000" solref="0.018 0.90" solimp="0.88 0.96 0.005"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    {acts}
  </actuator>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ], dtype=np.float64)


def quat_rotate(q, v):
    w, x, y, z = q
    qv = np.array([x, y, z], dtype=np.float64)
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def build_obs(d, sids, pa, desired_yaw, cmd_spd, hS):
    """Exact height-normalized 149D AMPW observation from MuJoCoSimulationCore.cpp."""
    invH = 1.0 / max(0.5, hS)
    pq, pv = d.qpos, d.qvel
    rot = quat_to_mat(pq[3:7])
    hl = math.hypot(rot[0, 0], rot[1, 0])
    ch = rot[0, 0] / hl if hl > 1e-6 else 1.0
    sh = rot[1, 0] / hl if hl > 1e-6 else 0.0
    def w2h(v):
        return (ch * v[0] + sh * v[1], -sh * v[0] + ch * v[1], v[2])
    obs = np.zeros(149, dtype=np.float32)
    k = 0
    min_fz = min(d.site_xpos[sids[7], 2], d.site_xpos[sids[9], 2])
    obs[k] = np.clip((pq[2] - min_fz) * invH, 0.0, 1.8); k += 1
    obs[k:k+3] = w2h(rot[:, 0]); k += 3
    obs[k:k+3] = w2h(rot[:, 2]); k += 3
    obs[k:k+3] = w2h(pv[0:3] * invH); k += 3
    obs[k:k+3] = w2h(quat_rotate(pq[3:7], pv[3:6])); k += 3
    obs[k:k+33] = pq[7:40]; k += 33
    obs[k:k+33] = pv[6:39] * 0.1; k += 33
    for sid in sids:
        obs[k:k+3] = w2h((d.site_xpos[sid] - pq[0:3]) * invH); k += 3
    obs[k:k+33] = pa; k += 33
    k += 3 # schema zeros
    dyaw = wrap(desired_yaw - math.atan2(sh, ch))
    obs[k] = math.cos(dyaw); obs[k+1] = math.sin(dyaw)
    obs[k+2] = cmd_spd; obs[k+3] = 1.0 if cmd_spd > 2.2 else 0.0
    return obs


def get_metrics(m, d, sids, chest_bid, hS, wS):
    invH = 1.0 / max(0.5, hS)
    pq, pv = d.qpos, d.qvel
    rot = quat_to_mat(pq[3:7])
    hl = math.hypot(rot[0, 0], rot[1, 0])
    ch = rot[0, 0] / hl if hl > 1e-6 else 1.0
    sh = rot[1, 0] / hl if hl > 1e-6 else 0.0
    com = d.subtree_com[1]
    rf = d.site_xpos[sids[7]]
    lf = d.site_xpos[sids[9]]
    rh = d.site_xpos[sids[3]]
    lh = d.site_xpos[sids[5]]
    cdx = com[0] - 0.5 * (rf[0] + lf[0])
    cdy = com[1] - 0.5 * (rf[1] + lf[1])
    eF = cdx * ch + cdy * sh
    eL = -cdx * sh + cdy * ch
    vF = pv[0] * ch + pv[1] * sh
    vL = -pv[0] * sh + pv[1] * ch
    pTilt = rot[0, 2] * ch + rot[1, 2] * sh
    rTilt = -rot[0, 2] * sh + rot[1, 2] * ch
    fLat = abs(-(rf[0] - lf[0]) * sh + (rf[1] - lf[1]) * ch)
    fFwd = abs((rf[0] - lf[0]) * ch + (rf[1] - lf[1]) * sh)
    xm = d.xmat[chest_bid].reshape(3, 3)
    chl = math.hypot(xm[0, 0], xm[1, 0])
    cch = xm[0, 0] / chl if chl > 1e-6 else 1.0
    csh = xm[1, 0] / chl if chl > 1e-6 else 0.0
    chest_pitch = math.degrees(math.asin(max(-1.0, min(1.0, xm[0, 2] * cch + xm[1, 2] * csh))))
    # Hand positions in chest heading frame relative to chest center
    cc = d.site_xpos[sids[1]]
    def rel_ch(p):
        vx, vy, vz = p[0] - cc[0], p[1] - cc[1], p[2] - cc[2]
        return np.array([cch * vx + csh * vy, -csh * vx + cch * vy, vz])
    rh_l = rel_ch(rh)
    lh_l = rel_ch(lh)
    hand_dist = float(np.linalg.norm(rh - lh))
    # Crossed: right hand moves to +Y side (> -0.05*wS) or left hand moves to -Y side (< 0.05*wS) in front of chest
    crossed = bool(((rh_l[1] > -0.04 * wS and rh_l[0] > 0.0) or (lh_l[1] < 0.04 * wS and lh_l[0] > 0.0) or hand_dist < 0.22 * wS))
    return dict(
        upZ=float(rot[2, 2]), chestUpZ=float(xm[2, 2]), pz=float(pq[2]), pzN=float(pq[2]*invH),
        hSpd=float(math.hypot(pv[0], pv[1])), hSpdN=float(math.hypot(pv[0], pv[1])*invH),
        aSpd=float(math.hypot(pv[3], pv[4])), yaw=float(math.atan2(sh, ch)),
        eF=float(eF), eL=float(eL), eFN=float(eF*invH), eLN=float(eL*invH),
        vF=float(vF), vL=float(vL), vFN=float(vF*invH), vLN=float(vL*invH),
        pTilt=float(pTilt), rTilt=float(rTilt), fLat=float(fLat), fFwd=float(fFwd),
        fLatN=float(fLat/wS), fFwdN=float(fFwd*invH), chest_pitch=chest_pitch,
        hand_distN=hand_dist / wS, rh_yN=float(rh_l[1] / wS), lh_yN=float(lh_l[1] / wS),
        rh_xN=float(rh_l[0] * invH), lh_xN=float(lh_l[0] * invH), crossed=crossed,
    )


def arm_stats(hist):
    """hist: list of dicts with q (33), act (33), force_ratio (33), mt."""
    if not hist:
        return {}
    qs = np.array([h["q"] for h in hist])
    fr = np.array([h["fr"] for h in hist])
    mts = [h["mt"] for h in hist]
    rsy, lsy = np.degrees(qs[:, J_RSY]), np.degrees(qs[:, J_LSY])
    rsx, lsx = np.degrees(qs[:, J_RSX]), np.degrees(qs[:, J_LSX])
    rsz, lsz = np.degrees(qs[:, J_RSZ]), np.degrees(qs[:, J_LSZ])
    rel, lel = np.degrees(qs[:, J_REL]), np.degrees(qs[:, J_LEL])
    r_sh_rom = float(np.percentile(rsy, 95) - np.percentile(rsy, 5))
    l_sh_rom = float(np.percentile(lsy, 95) - np.percentile(lsy, 5))
    # Mean abs torque ratio across shoulder + elbow
    arm_fr = float(np.mean(np.abs(fr[:, [J_RSY,J_RSX,J_RSZ,J_REL,J_LSY,J_LSX,J_LSZ,J_LEL]])))
    # Elbow flexion > 55 deg (elbow < -55), > 85 deg (folded)
    el_bent55 = float(np.mean((rel < -55) | (lel < -55)) * 100)
    el_bent85 = float(np.mean((rel < -85) | (lel < -85)) * 100)
    # Shoulder flared backward/forward or abducted/adducted
    sh_back = float(np.mean((rsy > 25) | (lsy > 25)) * 100)
    sh_fwd = float(np.mean((rsy < -35) | (lsy < -35)) * 100)
    # Adduction inward: r_shoulder_x > +5 deg OR l_shoulder_x < -5 deg
    sh_add = float(np.mean((rsx > 5) | (lsx < -5)) * 100)
    crossed_pct = float(np.mean([mt["crossed"] for mt in mts]) * 100)
    min_hdist = float(np.min([mt["hand_distN"] for mt in mts]))
    return dict(
        rsy=f"{rsy.mean():+.1f}±{rsy.std():.1f}", lsy=f"{lsy.mean():+.1f}±{lsy.std():.1f}",
        sh_rom=f"{r_sh_rom:.1f}/{l_sh_rom:.1f}",
        rsx=f"{rsx.mean():+.1f}", lsx=f"{lsx.mean():+.1f}",
        rsz=f"{rsz.mean():+.1f}", lsz=f"{lsz.mean():+.1f}",
        rel=f"{rel.mean():+.1f}", lel=f"{lel.mean():+.1f}",
        el_std=f"{rel.std():.1f}/{lel.std():.1f}",
        arm_fr=round(arm_fr, 3),
        bent55=round(el_bent55, 1), bent85=round(el_bent85, 1),
        sh_add=round(sh_add, 1), sh_fwd=round(sh_fwd, 1), sh_back=round(sh_back, 1),
        cross=round(crossed_pct, 1), min_hd=round(min_hdist, 2),
    )


def idle_pd_action(m, d, mt, hS):
    """Exact IDLE_LOOK_AROUND controller from MuJoCoSimulationCore.cpp lines 1293-1340."""
    raw = np.zeros(33, dtype=np.float32)
    ab_y_va = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "abdomen_y")])
    ab_x_va = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "abdomen_x")])
    ch_y_va = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "chest_y")])
    ch_x_va = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "chest_x")])
    raw[1] = (-0.55 * mt["pTilt"] - 0.16 * float(d.qvel[ab_y_va])) / ACT_SCALE[1]
    raw[2] = (-0.45 * mt["rTilt"] - 0.16 * float(d.qvel[ab_x_va])) / ACT_SCALE[2]
    raw[4] = (-0.35 * mt["pTilt"] - 0.12 * float(d.qvel[ch_y_va])) / ACT_SCALE[4]
    raw[5] = (-0.35 * mt["rTilt"] - 0.12 * float(d.qvel[ch_x_va])) / ACT_SCALE[5]
    raw[9]  = 0.04 / ACT_SCALE[9]
    raw[10] = -0.07 / ACT_SCALE[10]
    raw[12] = -0.18 / ACT_SCALE[12]
    raw[14] = 0.04 / ACT_SCALE[14]
    raw[15] = 0.07 / ACT_SCALE[15]
    raw[17] = -0.18 / ACT_SCALE[17]
    raw[19] = -0.02 / ACT_SCALE[19]; raw[26] = -0.02 / ACT_SCALE[26]
    raw[20] = -0.015 / ACT_SCALE[20]; raw[27] = 0.015 / ACT_SCALE[27]
    raw[22] = 0.04 / ACT_SCALE[22]; raw[29] = 0.04 / ACT_SCALE[29]
    ankY = max(-0.75, min(0.75, 9.0 * mt["eFN"] + 3.0 * mt["vFN"]))
    ankX = max(-0.60, min(0.60, -6.0 * mt["eLN"] - 2.2 * mt["vLN"]))
    hipX = max(-0.35, min(0.35, 2.0 * mt["eLN"] + 0.9 * mt["vLN"]))
    raw[20] += hipX / ACT_SCALE[20]; raw[27] += hipX / ACT_SCALE[27]
    raw[23] = ankY / ACT_SCALE[23]; raw[30] = ankY / ACT_SCALE[30]
    raw[24] = ankX / ACT_SCALE[24]; raw[31] = ankX / ACT_SCALE[31]
    return raw


def rollout_loco(m, sids, chest_bid, max_f, hS, wS, pol, cmd_spd, circle=False, secs=6.0):
    d = mujoco.MjData(m); mujoco.mj_resetData(m, d)
    d.qpos[2] = 0.922 * hS; d.qpos[3] = 1.0
    d.qvel[0] = min(1.0, cmd_spd * 0.6) * hS
    mujoco.mj_forward(m, d)
    pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32)
    hist = []; fell = False
    r_prev = l_prev = False; last_st_pos = None; last_st_t = None
    r_sl, l_sl, r_dur, l_dur, r_hs, l_hs = [], [], [], [], [], []
    spds = []; head_yaws = []; chest_ps = []
    for s in range(int(secs / 0.02)):
        t = s * 0.02
        mt = get_metrics(m, d, sids, chest_bid, hS, wS)
        if mt["upZ"] < 0.48 or mt["pzN"] < 0.48:
            fell = True; break
        if circle:
            cur_ang = math.atan2(d.qpos[1], d.qpos[0]) if math.hypot(d.qpos[0], d.qpos[1]) > 0.2 else 0.0
            gx = math.cos(cur_ang + 0.72) * 1.65
            gy = math.sin(cur_ang + 0.72) * 1.65
            dyaw = math.atan2(gy - d.qpos[1], gx - d.qpos[0])
        else:
            dyaw = 0.0
        pa[:] = pol.forward(build_obs(d, sids, pa, dyaw, cmd_spd, hS))
        for _ in range(4):
            fa += 0.125 * (pa - fa)
            d.ctrl[:] = fa * ACT_SCALE
            mujoco.mj_step(m, d)
        if s >= 75:  # steady state after 1.5s
            fr = np.abs(d.actuator_force) / np.maximum(max_f, 1.0)
            hist.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=fr.copy(), mt=mt))
            spds.append(mt["hSpd"]); chest_ps.append(mt["chest_pitch"])
            head_yaws.append(abs(float(np.degrees(d.qpos[7 + J_NKZ]))))
            rf, lf = d.site_xpos[sids[7]], d.site_xpos[sids[9]]
            rd = rf[2] < 0.032 * hS; ld = lf[2] < 0.032 * hS
            rs = rd and not r_prev; ls = ld and not l_prev
            r_prev, l_prev = rd, ld
            if rs or ls:
                fxy = rf[:2].copy() if rs else lf[:2].copy()
                kn = float(np.degrees(d.qpos[7 + (J_RK if rs else J_LK)]))
                if last_st_pos is not None:
                    sl = float(np.linalg.norm(fxy - last_st_pos))
                    dur = t - last_st_t
                    if 0.15 < dur < 1.8:
                        (r_sl if rs else l_sl).append(sl)
                        (r_dur if rs else l_dur).append(dur)
                        (r_hs if rs else l_hs).append(kn)
                last_st_pos = fxy; last_st_t = t
    all_sl = r_sl + l_sl
    all_dur = r_dur + l_dur
    sl_m = float(np.mean(all_sl)) if all_sl else 0.0
    slN = sl_m / hS
    cad = (1.0 / float(np.mean(all_dur))) if all_dur else 0.0
    sl_asym = (abs(np.mean(r_sl) - np.mean(l_sl)) / max(1e-3, 0.5*(np.mean(r_sl)+np.mean(l_sl))) * 100) if (r_sl and l_sl) else 0.0
    st_asym = (abs(np.mean(r_dur) - np.mean(l_dur)) / max(1e-3, 0.5*(np.mean(r_dur)+np.mean(l_dur))) * 100) if (r_dur and l_dur) else 0.0
    ast = arm_stats(hist)
    return dict(
        fell=fell, v=round(float(np.mean(spds)) if spds else 0.0, 2),
        sl=round(sl_m, 2), slN=round(slN, 2), cad=round(cad, 2),
        slA=round(float(sl_asym), 1), stA=round(float(st_asym), 1),
        hsR=round(float(np.mean(r_hs)) if r_hs else 0.0, 1),
        hsL=round(float(np.mean(l_hs)) if l_hs else 0.0, 1),
        cp=round(float(np.mean(chest_ps)) if chest_ps else 0.0, 1),
        n_steps=len(all_sl), arms=ast,
    )


def main():
    POL_WALK = FastAmpw(POL_DIR / "amp_policy.bin")
    POL_RUN  = FastAmpw(POL_DIR / "run_policy.bin")
    POL_STOP = FastAmpw(POL_DIR / "stop_policy.bin")
    POL_REC  = FastAmpw(POL_DIR / "recovery_policy.bin")
    POL_IMP  = FastAmpw(POL_DIR / "impact_policy.bin")

    print("=" * 100)
    print("DIAGNOSTIC 1: RUN POLICY (amp_pro_v10) SPEED SWEEP & 6-ARCHETYPE ARM/STRIDE CHECK")
    print("=" * 100)
    m0 = build_archetype_model(1.0, 1.0)
    sids0 = [mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    cb0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "chest")
    mf0 = np.abs(m0.actuator_forcerange[:, 1]).astype(np.float32)

    for spd in (1.25, 1.65, 2.00, 2.35, 2.65, 2.95):
        r = rollout_loco(m0, sids0, cb0, mf0, 1.0, 1.0, POL_RUN, spd, circle=False)
        a = r["arms"]
        print(f"  RUN str cmd={spd:.2f}: fell={r['fell']} v={r['v']:.2f} sl={r['sl']:.2f}m cad={r['cad']:.2f}/s "
              f"slA={r['slA']}% HS={r['hsR']}/{r['hsL']}d cp={r['cp']:+.1f}d | "
              f"shY={a['rsy']}/{a['lsy']} ROM={a['sh_rom']} shX={a['rsx']}/{a['lsx']} el={a['rel']}/{a['lel']} "
              f"elStd={a['el_std']} fr={a['arm_fr']:.3f} bent55={a['bent55']}% bent85={a['bent85']}% cross={a['cross']}% add={a['sh_add']}%")

    print("\n  --- RUN CIRCLE LAP (exact MuJoCoSimulationCore.cpp:1084-1094) ACROSS 6 ARCHETYPES ---")
    for i, (name, hS, wS) in enumerate(ARCHETYPES):
        m = build_archetype_model(hS, wS)
        sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
        mf = np.abs(m.actuator_forcerange[:, 1]).astype(np.float32)
        cmd = 1.30 + (1.15 + 0.30 * (i % 3))
        r = rollout_loco(m, sids, cb, mf, hS, wS, POL_RUN, cmd, circle=True, secs=7.0)
        a = r["arms"]
        print(f"  {name:9s} ({hS:.2f},{wS:.2f}) cmd={cmd:.2f}: fell={r['fell']} v={r['v']:.2f} sl={r['sl']:.2f}m (slN={r['slN']:.2f}) "
              f"cad={r['cad']:.2f} HS={r['hsR']}/{r['hsL']}d | ROM={a['sh_rom']} el={a['rel']}/{a['lel']} fr={a['arm_fr']:.3f} "
              f"bent55={a['bent55']}% cross={a['cross']}% add={a['sh_add']}%")

    print("\n" + "=" * 100)
    print("DIAGNOSTIC 2: WALK POLICY (walk_r6) SPEED SWEEP & 6-ARCHETYPE ARM/STRIDE CHECK")
    print("=" * 100)
    for spd in (0.55, 0.90, 1.35, 1.75):
        r = rollout_loco(m0, sids0, cb0, mf0, 1.0, 1.0, POL_WALK, spd, circle=False)
        a = r["arms"]
        print(f"  WALK str cmd={spd:.2f}: fell={r['fell']} v={r['v']:.2f} sl={r['sl']:.2f}m cad={r['cad']:.2f}/s "
              f"slA={r['slA']}% stA={r['stA']}% HS={r['hsR']}/{r['hsL']}d cp={r['cp']:+.1f}d | "
              f"shY={a['rsy']}/{a['lsy']} ROM={a['sh_rom']} shX={a['rsx']}/{a['lsx']} el={a['rel']}/{a['lel']} "
              f"fr={a['arm_fr']:.3f} bent55={a['bent55']}% cross={a['cross']}% add={a['sh_add']}%")

    print("\n  --- WALK (0.90 m/s) ACROSS 6 ARCHETYPES ---")
    for name, hS, wS in ARCHETYPES:
        m = build_archetype_model(hS, wS)
        sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
        mf = np.abs(m.actuator_forcerange[:, 1]).astype(np.float32)
        r = rollout_loco(m, sids, cb, mf, hS, wS, POL_WALK, 0.90, circle=False, secs=6.0)
        a = r["arms"]
        print(f"  {name:9s} ({hS:.2f},{wS:.2f}): fell={r['fell']} v={r['v']:.2f} slN={r['slN']:.2f} cad={r['cad']:.2f} "
              f"slA={r['slA']}% HS={r['hsR']}/{r['hsL']}d | ROM={a['sh_rom']} el={a['rel']}/{a['lel']} fr={a['arm_fr']:.3f} cross={a['cross']}%")

    print("\n" + "=" * 100)
    print("DIAGNOSTIC 3: STANDING / SETTLE / RECOVERY / IMPACT / STOP ARM POSTURE")
    print("=" * 100)
    # (a) Pure IDLE PD
    d = mujoco.MjData(m0); mujoco.mj_resetData(m0, d); d.qpos[2]=0.922; d.qpos[3]=1.0; mujoco.mj_forward(m0, d)
    fa = np.zeros(33, dtype=np.float32); hist = []
    for s in range(250):
        mt = get_metrics(m0, d, sids0, cb0, 1.0, 1.0)
        pa = idle_pd_action(m0, d, mt, 1.0)
        for _ in range(4): fa += 0.35 * (pa - fa); d.ctrl[:] = fa * ACT_SCALE; mujoco.mj_step(m0, d)
        if s >= 50:
            hist.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=np.abs(d.actuator_force)/np.maximum(mf0,1), mt=mt))
    a = arm_stats(hist)
    print(f"  IDLE PD:      shY={a['rsy']}/{a['lsy']} shX={a['rsx']}/{a['lsx']} shZ={a['rsz']}/{a['lsz']} el={a['rel']}/{a['lel']} "
          f"fr={a['arm_fr']:.3f} bent55={a['bent55']}% cross={a['cross']}% add={a['sh_add']}% minHD={a['min_hd']}")

    # (b) Recovery policy on getup_exit_states.npz
    ex = np.load(str(EXITS_NPZ))
    qps, qvs = ex["qpos"], ex["qvel"]
    hist_rec = []; rec_fells = 0
    for idx in np.linspace(0, len(qps)-1, min(24, len(qps)), dtype=int):
        d = mujoco.MjData(m0); mujoco.mj_resetData(m0, d)
        d.qpos[:] = qps[idx]; d.qvel[:] = qvs[idx]; mujoco.mj_forward(m0, d)
        pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32)
        yaw = get_metrics(m0, d, sids0, cb0, 1.0, 1.0)["yaw"]
        for s in range(200):
            mt = get_metrics(m0, d, sids0, cb0, 1.0, 1.0)
            if mt["upZ"] < 0.48 or mt["pzN"] < 0.48: rec_fells += 1; break
            pa[:] = POL_REC.forward(build_obs(d, sids0, pa, yaw, 0.0, 1.0))
            for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*ACT_SCALE; mujoco.mj_step(m0, d)
            if s >= 50:
                hist_rec.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=np.abs(d.actuator_force)/np.maximum(mf0,1), mt=mt))
    a = arm_stats(hist_rec)
    print(f"  RECOVERY(ex): fells={rec_fells} shY={a['rsy']}/{a['lsy']} shX={a['rsx']}/{a['lsx']} shZ={a['rsz']}/{a['lsz']} el={a['rel']}/{a['lel']} "
          f"fr={a['arm_fr']:.3f} bent55={a['bent55']}% bent85={a['bent85']}% cross={a['cross']}% add={a['sh_add']}% minHD={a['min_hd']}")

    # (c) Impact policy on 8-dir 0.95 m/s kicks
    hist_imp = []; imp_fells = 0
    for deg in range(0, 360, 45):
        r = math.radians(deg)
        d = mujoco.MjData(m0); mujoco.mj_resetData(m0, d); d.qpos[2]=0.922; d.qpos[3]=1.0
        d.qvel[0] = 0.95*math.cos(r); d.qvel[1] = 0.95*math.sin(r); mujoco.mj_forward(m0, d)
        pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32)
        for s in range(200):
            mt = get_metrics(m0, d, sids0, cb0, 1.0, 1.0)
            if mt["upZ"] < 0.48 or mt["pzN"] < 0.48: imp_fells += 1; break
            pa[:] = POL_IMP.forward(build_obs(d, sids0, pa, 0.0, 0.0, 1.0))
            for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*ACT_SCALE; mujoco.mj_step(m0, d)
            if s >= 75:
                hist_imp.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=np.abs(d.actuator_force)/np.maximum(mf0,1), mt=mt))
    a = arm_stats(hist_imp)
    print(f"  IMPACT(0.95): fells={imp_fells} shY={a['rsy']}/{a['lsy']} shX={a['rsx']}/{a['lsx']} shZ={a['rsz']}/{a['lsz']} el={a['rel']}/{a['lel']} "
          f"fr={a['arm_fr']:.3f} bent55={a['bent55']}% bent85={a['bent85']}% cross={a['cross']}% add={a['sh_add']}% minHD={a['min_hd']}")

    # (d) Stop policy resting (zero speed cmd from standing)
    hist_stp = []
    for mag in (0.0, 0.40, 0.70):
        for deg in range(0, 360, 90):
            r = math.radians(deg)
            d = mujoco.MjData(m0); mujoco.mj_resetData(m0, d); d.qpos[2]=0.922; d.qpos[3]=1.0
            d.qvel[0] = mag*math.cos(r); d.qvel[1] = mag*math.sin(r); mujoco.mj_forward(m0, d)
            pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32)
            for s in range(200):
                mt = get_metrics(m0, d, sids0, cb0, 1.0, 1.0)
                if mt["upZ"] < 0.48 or mt["pzN"] < 0.48: break
                pa[:] = POL_STOP.forward(build_obs(d, sids0, pa, 0.0, 0.0, 1.0))
                for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*ACT_SCALE; mujoco.mj_step(m0, d)
                if s >= 75:
                    hist_stp.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=np.abs(d.actuator_force)/np.maximum(mf0,1), mt=mt))
    a = arm_stats(hist_stp)
    print(f"  STOP(settle): shY={a['rsy']}/{a['lsy']} shX={a['rsx']}/{a['lsx']} shZ={a['rsz']}/{a['lsz']} el={a['rel']}/{a['lel']} "
          f"fr={a['arm_fr']:.3f} bent55={a['bent55']}% bent85={a['bent85']}% cross={a['cross']}% add={a['sh_add']}% minHD={a['min_hd']}")

    print("\n" + "=" * 100)
    print("DIAGNOSTIC 4: MULTI-SPEED x 8-PHASE WALK-TO-STOP & RUN-TO-STOP (stop_r3 vs direct IDLE jump)")
    print("=" * 100)
    def test_stop_batch(src_pol, src_spd, stop_mode, hS=1.0, wS=1.0, phases=8):
        m = build_archetype_model(hS, wS)
        sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
        cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest")
        mf = np.abs(m.actuator_forcerange[:, 1]).astype(np.float32)
        fells = 0; never_stopped = 0; dists = []; st_ts = []; max_tps = []; min_tps = []; end_vs = []; extra_steps = []; hist_s = []; pp_cnt = 0
        for ph in range(phases):
            d = mujoco.MjData(m); mujoco.mj_resetData(m, d); d.qpos[2]=0.922*hS; d.qpos[3]=1.0
            d.qvel[0] = min(0.8, src_spd*0.6)*hS; mujoco.mj_forward(m, d)
            pa = np.zeros(33, dtype=np.float32); fa = np.zeros(33, dtype=np.float32)
            for _ in range(90 + ph * 5):
                pa[:] = src_pol.forward(build_obs(d, sids, pa, 0.0, src_spd, hS))
                for _ in range(4): fa += 0.125*(pa-fa); d.ctrl[:] = fa*ACT_SCALE; mujoco.mj_step(m, d)
            x0 = float(d.qpos[0]); st_t = 5.0; mtp = -99.0; mnt = 99.0; fell = False; hspds = []
            r_prev = d.site_xpos[sids[7], 2] < 0.032*hS
            l_prev = d.site_xpos[sids[9], 2] < 0.032*hS
            steps_taken = 0; behav = "IDLE" if stop_mode == "direct_idle" else "STOP"
            hard = False; hard_t = 0.0; stum_t = 0.25; set_t = 1.6 if behav == "STOP" else 1.2
            for s in range(250):
                mt = get_metrics(m, d, sids, cb, hS, wS)
                if mt["upZ"] < 0.48 or mt["pzN"] < 0.48: fell = True; break
                mtp = max(mtp, mt["chest_pitch"]); mnt = min(mnt, mt["chest_pitch"])
                if s >= 100: hspds.append(mt["hSpd"])
                if stop_mode == "stop_only":
                    pa[:] = POL_STOP.forward(build_obs(d, sids, pa, 0.0, 0.0, hS))
                    alpha = 0.125
                elif stop_mode == "fsm_stop":
                    # Exact MuJoCoSimulationCore.cpp STUMBLE(hard=false)->stopPolicy_->IDLE loop
                    if behav == "STOP":
                        stum_t -= 0.02
                        if hard: hard_t -= 0.02
                        if stum_t <= 0.0 and mt["upZ"] > 0.89 and mt["pzN"] > 0.82 and mt["hSpd"] < 0.25 and mt["aSpd"] < 1.0 and mt["fLatN"] <= 0.32 and mt["fFwdN"] <= 0.22 and abs(mt["eFN"]) <= 0.08 and abs(mt["eLN"]) <= 0.08:
                            behav = "IDLE"; hard = False; set_t = 1.4
                            if st_t == 5.0: st_t = (s + 1) * 0.02
                    else:
                        if set_t > 0: set_t = max(0.0, set_t - 0.02)
                        mc = 0.22 if set_t > 0 else 0.18; mv = 0.85 if set_t > 0 else 0.62
                        if mt["chestUpZ"] < 0.94 or mt["upZ"] < 0.84 or mt["pzN"] < 0.76 or abs(mt["eFN"]) > mc or abs(mt["eLN"]) > mc or abs(mt["vFN"]) > mv or abs(mt["vLN"]) > mv or mt["fLatN"] > 0.36 or mt["fFwdN"] > 0.26:
                            behav = "STOP"; hard = True; hard_t = 0.85; stum_t = 0.45; pp_cnt += 1
                    if behav == "IDLE":
                        pa[:] = idle_pd_action(m, d, mt, hS); alpha = 0.35
                    elif hard:
                        pa[:] = POL_IMP.forward(build_obs(d, sids, pa, 0.0, 0.0, hS)); alpha = 0.125
                    else:
                        pa[:] = POL_STOP.forward(build_obs(d, sids, pa, 0.0, 0.0, hS)); alpha = 0.125
                else:  # direct_idle (exact line 1071 MOVE_TO_USER_TARGET bug!)
                    if behav == "IDLE":
                        if set_t > 0: set_t = max(0.0, set_t - 0.02)
                        mc = 0.22 if set_t > 0 else 0.18; mv = 0.85 if set_t > 0 else 0.62
                        if mt["chestUpZ"] < 0.94 or mt["upZ"] < 0.84 or mt["pzN"] < 0.76 or abs(mt["eFN"]) > mc or abs(mt["eLN"]) > mc or abs(mt["vFN"]) > mv or abs(mt["vLN"]) > mv or mt["fLatN"] > 0.36 or mt["fFwdN"] > 0.26:
                            behav = "STOP"; hard = True; hard_t = 0.85; stum_t = 0.45; pp_cnt += 1
                    else:
                        stum_t -= 0.02
                        if stum_t <= 0.0 and mt["upZ"] > 0.89 and mt["pzN"] > 0.82 and mt["hSpd"] < 0.25 and mt["aSpd"] < 1.0 and mt["fLatN"] <= 0.32 and mt["fFwdN"] <= 0.22 and abs(mt["eFN"]) <= 0.08 and abs(mt["eLN"]) <= 0.08:
                            behav = "IDLE"; hard = False; set_t = 1.4
                            if st_t == 5.0: st_t = (s + 1) * 0.02
                    if behav == "IDLE":
                        pa[:] = idle_pd_action(m, d, mt, hS); alpha = 0.35
                    else:
                        pa[:] = POL_IMP.forward(build_obs(d, sids, pa, 0.0, 0.0, hS)); alpha = 0.125
                if stop_mode == "stop_only":
                    if st_t == 5.0 and s > 10 and mt["hSpd"] < 0.25 and abs(mt["eFN"]) <= 0.08 and abs(mt["eLN"]) <= 0.08 and mt["fLatN"] <= 0.32 and mt["fFwdN"] <= 0.22:
                        st_t = (s + 1) * 0.02
                for _ in range(4): fa += alpha * (pa - fa); d.ctrl[:] = fa * ACT_SCALE; mujoco.mj_step(m, d)
                rd = d.site_xpos[sids[7], 2] < 0.032*hS; ld = d.site_xpos[sids[9], 2] < 0.032*hS
                if (rd and not r_prev) or (ld and not l_prev):
                    if st_t == 5.0 or s * 0.02 < st_t:
                        steps_taken += 1
                r_prev, l_prev = rd, ld
                if s >= 20:
                    hist_s.append(dict(q=d.qpos[7:40].copy(), act=pa.copy(), fr=np.abs(d.actuator_force)/np.maximum(mf,1), mt=mt))
            if fell: fells += 1
            else:
                if st_t >= 5.0: never_stopped += 1
                dists.append(float(d.qpos[0]) - x0); st_ts.append(st_t)
                max_tps.append(mtp); min_tps.append(mnt); extra_steps.append(steps_taken)
                end_vs.append(float(np.mean(hspds[-50:])) if hspds else 9.9)
        ast = arm_stats(hist_s)
        return dict(
            fell=fells, ns=never_stopped, pp=pp_cnt,
            dist=round(float(np.mean(dists)) if dists else 9.9, 2),
            stop_t=round(float(np.mean(st_ts)) if st_ts else 5.0, 2),
            steps=round(float(np.mean(extra_steps)) if extra_steps else 99, 1),
            tp=f"{np.min(min_tps):+.1f}/+{np.max(max_tps):.1f}" if max_tps else "N/A",
            end_v=round(float(np.mean(end_vs)) if end_vs else 9.9, 2),
            bent55=ast.get("bent55", 0), cross=ast.get("cross", 0), el=f"{ast.get('rel')}/{ast.get('lel')}",
        )

    for label, src_pol, spd in [("WALK 0.90", POL_WALK, 0.90), ("WALK 1.35", POL_WALK, 1.35), ("WALK 1.75", POL_WALK, 1.75), ("RUN  2.25", POL_RUN, 2.25)]:
        for mode in ("stop_only", "fsm_stop", "direct_idle"):
            if label.startswith("RUN") and mode == "direct_idle": continue
            res = test_stop_batch(src_pol, spd, mode, phases=8)
            print(f"  {label} -> {mode:11s}: fell={res['fell']}/8 ns={res['ns']}/8 pp={res['pp']} "
                  f"dist={res['dist']:.2f}m stop={res['stop_t']:.2f}s steps={res['steps']:.1f} "
                  f"tp={res['tp']}d endV={res['end_v']:.2f} | el={res['el']} b55={res['bent55']}% cross={res['cross']}%")

    print("\n  --- WALK 1.35 -> fsm_stop ACROSS 6 ARCHETYPES (4 phases each) ---")
    for name, hS, wS in ARCHETYPES:
        res = test_stop_batch(POL_WALK, 1.35, "fsm_stop", hS=hS, wS=wS, phases=4)
        print(f"  {name:9s} ({hS:.2f},{wS:.2f}): fell={res['fell']}/4 ns={res['ns']}/4 pp={res['pp']} "
              f"dist={res['dist']:.2f}m stop={res['stop_t']:.2f}s steps={res['steps']:.1f} tp={res['tp']}d endV={res['end_v']:.2f} cross={res['cross']}%")

    print("\n  --- WALK 0.90 -> fsm_stop ACROSS 6 ARCHETYPES (4 phases each) ---")
    for name, hS, wS in ARCHETYPES:
        res = test_stop_batch(POL_WALK, 0.90, "fsm_stop", hS=hS, wS=wS, phases=4)
        print(f"  {name:9s} ({hS:.2f},{wS:.2f}): fell={res['fell']}/4 ns={res['ns']}/4 pp={res['pp']} "
              f"dist={res['dist']:.2f}m stop={res['stop_t']:.2f}s steps={res['steps']:.1f} tp={res['tp']}d endV={res['end_v']:.2f} cross={res['cross']}%")


if __name__ == "__main__":
    main()
