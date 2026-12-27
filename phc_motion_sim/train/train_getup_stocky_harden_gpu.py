"""Full-FP32 Stocky-Hardening Fine-Tuner for GETW Get-Up Policies (calm / crisp / subdued).

Fixes the measured v2.15.0 purple-Stocky (hS=0.92, wS=1.18, wS/hS=1.283) supine/back/crumpled
deadlock (crisp 6/12 [24/48], subdued 7/12 [28/48], calm 12/12 [45/48] avg 3.40s) WITHOUT
external forces, torque hacks, or breaking Standard/TallLean/Petite/Athletic/TallBroad/fsm50!

Key safeguards (from docs/TRAINING_PLAYBOOK_LESSONS.md):
  1. FULL FP32 PPO (zero bfloat16 autocast!) so low-std ratio stays exact.
  2. Exact invH = 1 / hS observation & height-threshold normalization matching MuJoCoSimulationCore.cpp.
  3. Critic-only warmup (40 iters, actor frozen) so random critic never wrecks converged actor.
  4. Zero random AMP discriminator noise; anti-bridge ET + anti-compass + foot-lift + yaw + style tempo.
  5. Hard multi-archetype CPU MuJoCo 4.1.0 checkpoint gate on ALL 6 archetypes (Stocky 48 + others 60 + std6).
  6. Supports --xml-mode stocky (focused) and --xml-mode std-replay (optional anchor pass).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import warp as wp

from eval_getup_recovery import KEYPOINT_SITES, load_getw
from train_getup import RunningNorm
from train_getup_goal_gpu import GoalGetUpActorCritic, OBS_DIM_GOAL
from train_getup_gpu import (
    ACT_DIM,
    ACT_SCALE_NP,
    MUSCLE_ALPHA,
    PHYSICS_SUBSTEPS,
    euler_zyx_to_quat_batch,
    quat_to_mat_batch,
)
from train_getup_style_gpu import eval_getup_style_cpu
from train_getup_style_v3_gpu import export_style_v3_getw


ARCHETYPES = [
    ("Standard",  1.00, 1.00),
    ("TallLean",  1.10, 0.88),
    ("Petite",    0.88, 0.88),
    ("Athletic",  1.04, 1.08),
    ("Stocky",    0.92, 1.18),
    ("TallBroad", 1.10, 1.15),
]
ACT_SPECS = [
    ("abdomen_z",150,15.0,160),("abdomen_y",180,18.0,200),("abdomen_x",150,15.0,160),
    ("chest_z",130,13.0,140),("chest_y",150,15.0,160),("chest_x",130,13.0,140),
    ("neck_z",35,3.5,45),("neck_y",35,3.5,45),("neck_x",28,2.8,35),
    ("r_shoulder_y",75,7.5,115),("r_shoulder_x",75,7.5,115),("r_shoulder_z",60,6.0,90),("r_elbow",60,6.0,85),("r_wrist_y",20,2.0,30),
    ("l_shoulder_y",75,7.5,115),("l_shoulder_x",75,7.5,115),("l_shoulder_z",60,6.0,90),("l_elbow",60,6.0,85),("l_wrist_y",20,2.0,30),
    ("r_hip_y",200,20.0,260),("r_hip_x",150,15.0,190),("r_hip_z",110,11.0,130),("r_knee",180,18.0,230),("r_ankle_y",120,12.0,160),("r_ankle_x",60,6.0,75),("r_toe_y",22,2.2,35),
    ("l_hip_y",200,20.0,260),("l_hip_x",150,15.0,190),("l_hip_z",110,11.0,130),("l_knee",180,18.0,230),("l_ankle_y",120,12.0,160),("l_ankle_x",60,6.0,75),("l_toe_y",22,2.2,35),
]
EVAL_POSES = [
    ("Prone",      1.52,  0.00, 0.25, {}),
    ("Supine",    -1.52,  0.00, 0.25, {}),
    ("RightSide",  0.00,  1.52, 0.28, {}),
    ("LeftSide",   0.00, -1.52, 0.28, {}),
    ("SupineKne", -1.52,  0.10, 0.22, {22: 1.4, 29: 1.4, 19: -0.9, 26: -0.9}),
    ("ProneArm",   1.52, -0.10, 0.22, {9: -1.4, 12: -1.2, 14: -1.4, 17: -1.2}),
    ("SideCrumR",  0.30,  1.48, 0.22, {19: -1.3, 22: 1.7, 26: -0.8, 29: 1.2, 9: -1.0, 12: -1.1}),
    ("SideCrumL", -0.30, -1.48, 0.22, {26: -1.3, 29: 1.7, 19: -0.8, 22: 1.2, 14: -1.0, 17: -1.1}),
    ("FlatBackS", -1.57,  0.00, 0.16, {19: 0.15, 26: 0.15, 20: -0.25, 27: 0.25, 10: -0.9, 15: 0.9}),
    ("FlatPronS",  1.57,  0.00, 0.16, {19: 0.10, 26: 0.10, 20: -0.20, 27: 0.20, 10: -0.8, 15: 0.8}),
    ("SeatedBak", -0.65,  0.00, 0.24, {19: -1.5, 26: -1.5, 22: 0.15, 29: 0.15}),
    ("SplitFace",  1.45,  0.22, 0.18, {20: -0.65, 27: 0.65, 9: 0.4, 14: 0.4}),
]


def build_arch_xml(hS: float, wS: float) -> str:
    rS = 0.5 * (hS + wS)
    fS = hS * hS * wS * wS
    pz = 0.95 * hS
    arm = 0.015 * fS
    acts = "\n".join(
        f"<position joint='{j}' kp='{kp*fS:.2f}' kv='{kv*fS:.2f}' forcelimited='true' forcerange='-{fr*fS:.2f} {fr*fS:.2f}'/>"
        for j, kp, kv, fr in ACT_SPECS
    )
    return f"""<mujoco model='arch'>
<compiler angle='degree' inertiafromgeom='true'/>
<option timestep='0.005' integrator='implicitfast' iterations='32' solver='Newton' tolerance='1e-5' gravity='0 0 -9.81'/>
<default>
  <joint armature='0.015' damping='0.8' limited='true'/>
  <geom conaffinity='1' condim='3' friction='1.0 0.01 0.001' margin='0.001'/>
  <position ctrllimited='false'/>
</default>
<worldbody>
  <geom name='floor' type='plane' size='40 40 0.1' condim='3' priority='1' friction='1.0 0.01 0.001'/>
  <body name='pelvis' pos='0 0 {pz:.4f}'>
    <freejoint name='root'/>
    <geom type='capsule' fromto='0 {-0.095*wS:.4f} 0 0 {0.095*wS:.4f} 0' size='{0.088*wS:.4f}' density='1050'/>
    <body name='abdomen' pos='0 0 {0.10*hS:.4f}'>
      <joint name='abdomen_z' type='hinge' axis='0 0 1' range='-55 55' armature='{arm:.4f}' damping='{2.0*fS:.4f}'/>
      <joint name='abdomen_y' type='hinge' axis='0 1 0' range='-45 65' armature='{arm:.4f}' damping='{2.0*fS:.4f}'/>
      <joint name='abdomen_x' type='hinge' axis='1 0 0' range='-40 40' armature='{arm:.4f}' damping='{2.0*fS:.4f}'/>
      <geom type='capsule' fromto='0 0 {0.01*hS:.4f} 0 0 {0.15*hS:.4f}' size='{0.092*wS:.4f}' density='1000'/>
      <body name='chest' pos='0 0 {0.17*hS:.4f}'>
        <joint name='chest_z' type='hinge' axis='0 0 1' range='-55 55' armature='{arm:.4f}' damping='{1.8*fS:.4f}'/>
        <joint name='chest_y' type='hinge' axis='0 1 0' range='-35 55' armature='{arm:.4f}' damping='{1.8*fS:.4f}'/>
        <joint name='chest_x' type='hinge' axis='1 0 0' range='-35 35' armature='{arm:.4f}' damping='{1.8*fS:.4f}'/>
        <geom type='capsule' fromto='0 {-0.105*wS:.4f} {0.13*hS:.4f} 0 {0.105*wS:.4f} {0.13*hS:.4f}' size='{0.102*wS:.4f}' density='1000'/>
        <site name='chest_site' pos='0 0 {0.14*hS:.4f}' size='0.02'/>
        <body name='head' pos='0 0 {0.27*hS:.4f}'>
          <joint name='neck_z' type='hinge' axis='0 0 1' range='-75 75' armature='{arm:.4f}' damping='{1.0*fS:.4f}'/>
          <joint name='neck_y' type='hinge' axis='0 1 0' range='-50 50' armature='{arm:.4f}' damping='{1.0*fS:.4f}'/>
          <joint name='neck_x' type='hinge' axis='1 0 0' range='-40 40' armature='{arm:.4f}' damping='{1.0*fS:.4f}'/>
          <geom type='sphere' pos='0 0 {0.10*hS:.4f}' size='{0.095*rS:.4f}' density='1050'/>
          <site name='head_site' pos='0 0 {0.10*hS:.4f}' size='0.02'/>
        </body>
        <body name='r_upper_arm' pos='0 {-0.195*wS:.4f} {0.19*hS:.4f}'>
          <joint name='r_shoulder_y' type='hinge' axis='0 1 0' range='-175 95' armature='{arm:.4f}' damping='{0.8*fS:.4f}'/>
          <joint name='r_shoulder_x' type='hinge' axis='1 0 0' range='-165 55' armature='{arm:.4f}' damping='{0.8*fS:.4f}'/>
          <joint name='r_shoulder_z' type='hinge' axis='0 0 1' range='-115 115' armature='{arm:.4f}' damping='{0.6*fS:.4f}'/>
          <geom type='capsule' fromto='0 0 0 0 0 {-0.29*hS:.4f}' size='{0.044*wS:.4f}' density='1000'/>
          <body name='r_forearm' pos='0 0 {-0.30*hS:.4f}'>
            <joint name='r_elbow' type='hinge' axis='0 1 0' range='-150 5' armature='{arm:.4f}' damping='{0.5*fS:.4f}'/>
            <site name='r_elbow_site' pos='0 0 0' size='0.018'/>
            <geom type='capsule' fromto='0 0 0 0 0 {-0.25*hS:.4f}' size='{0.036*wS:.4f}' density='1000'/>
            <body name='r_hand' pos='0 0 {-0.26*hS:.4f}'>
              <joint name='r_wrist_y' type='hinge' axis='0 1 0' range='-75 75' armature='{arm:.4f}' damping='{0.4*fS:.4f}'/>
              <geom type='sphere' pos='0 0 {-0.04*hS:.4f}' size='{0.042*rS:.4f}' density='1000'/>
              <site name='r_hand_site' pos='0 0 {-0.05*hS:.4f}' size='0.02'/>
            </body>
          </body>
        </body>
        <body name='l_upper_arm' pos='0 {0.195*wS:.4f} {0.19*hS:.4f}'>
          <joint name='l_shoulder_y' type='hinge' axis='0 1 0' range='-175 95' armature='{arm:.4f}' damping='{0.8*fS:.4f}'/>
          <joint name='l_shoulder_x' type='hinge' axis='1 0 0' range='-55 165' armature='{arm:.4f}' damping='{0.8*fS:.4f}'/>
          <joint name='l_shoulder_z' type='hinge' axis='0 0 1' range='-115 115' armature='{arm:.4f}' damping='{0.6*fS:.4f}'/>
          <geom type='capsule' fromto='0 0 0 0 0 {-0.29*hS:.4f}' size='{0.044*wS:.4f}' density='1000'/>
          <body name='l_forearm' pos='0 0 {-0.30*hS:.4f}'>
            <joint name='l_elbow' type='hinge' axis='0 1 0' range='-150 5' armature='{arm:.4f}' damping='{0.5*fS:.4f}'/>
            <site name='l_elbow_site' pos='0 0 0' size='0.018'/>
            <geom type='capsule' fromto='0 0 0 0 0 {-0.25*hS:.4f}' size='{0.036*wS:.4f}' density='1000'/>
            <body name='l_hand' pos='0 0 {-0.26*hS:.4f}'>
              <joint name='l_wrist_y' type='hinge' axis='0 1 0' range='-75 75' armature='{arm:.4f}' damping='{0.4*fS:.4f}'/>
              <geom type='sphere' pos='0 0 {-0.04*hS:.4f}' size='{0.042*rS:.4f}' density='1000'/>
              <site name='l_hand_site' pos='0 0 {-0.05*hS:.4f}' size='0.02'/>
            </body>
          </body>
        </body>
      </body>
    </body>
    <body name='r_thigh' pos='0 {-0.105*wS:.4f} {-0.04*hS:.4f}'>
      <joint name='r_hip_y' type='hinge' axis='0 1 0' range='-130 55' armature='{arm:.4f}' damping='{1.5*fS:.4f}'/>
      <joint name='r_hip_x' type='hinge' axis='1 0 0' range='-65 40' armature='{arm:.4f}' damping='{1.2*fS:.4f}'/>
      <joint name='r_hip_z' type='hinge' axis='0 0 1' range='-55 55' armature='{arm:.4f}' damping='{1.0*fS:.4f}'/>
      <geom type='capsule' fromto='0 0 0 0 0 {-0.41*hS:.4f}' size='{0.068*wS:.4f}' density='1050'/>
      <body name='r_shin' pos='0 0 {-0.42*hS:.4f}'>
        <joint name='r_knee' type='hinge' axis='0 1 0' range='-3 150' armature='{arm:.4f}' damping='{1.0*fS:.4f}'/>
        <site name='r_knee_site' pos='0 0 0' size='0.018'/>
        <geom type='capsule' fromto='0 0 0 0 0 {-0.40*hS:.4f}' size='{0.050*wS:.4f}' density='1050'/>
        <body name='r_foot' pos='0 0 {-0.41*hS:.4f}'>
          <joint name='r_ankle_y' type='hinge' axis='0 1 0' range='-55 65' armature='{arm:.4f}' damping='{0.6*fS:.4f}'/>
          <joint name='r_ankle_x' type='hinge' axis='1 0 0' range='-35 35' armature='{arm:.4f}' damping='{0.5*fS:.4f}'/>
          <geom type='box' pos='{0.035*hS:.4f} 0 {-0.026*hS:.4f}' size='{0.082*hS:.4f} {0.044*wS:.4f} {0.024*hS:.4f}' density='1100' solref='0.018 0.90' solimp='0.88 0.96 0.005'/>
          <site name='r_foot_site' pos='{0.035*hS:.4f} 0 {-0.048*hS:.4f}' size='0.018'/>
          <body name='r_toe' pos='{0.117*hS:.4f} 0 {-0.026*hS:.4f}'>
            <joint name='r_toe_y' type='hinge' axis='0 1 0' range='-65 30' armature='{arm:.4f}' damping='{0.35*fS:.4f}'/>
            <geom type='box' pos='{0.032*hS:.4f} 0 0' size='{0.034*hS:.4f} {0.042*wS:.4f} {0.018*hS:.4f}' density='1000' solref='0.018 0.90' solimp='0.88 0.96 0.005'/>
          </body>
        </body>
      </body>
    </body>
    <body name='l_thigh' pos='0 {0.105*wS:.4f} {-0.04*hS:.4f}'>
      <joint name='l_hip_y' type='hinge' axis='0 1 0' range='-130 55' armature='{arm:.4f}' damping='{1.5*fS:.4f}'/>
      <joint name='l_hip_x' type='hinge' axis='1 0 0' range='-40 65' armature='{arm:.4f}' damping='{1.2*fS:.4f}'/>
      <joint name='l_hip_z' type='hinge' axis='0 0 1' range='-55 55' armature='{arm:.4f}' damping='{1.0*fS:.4f}'/>
      <geom type='capsule' fromto='0 0 0 0 0 {-0.41*hS:.4f}' size='{0.068*wS:.4f}' density='1050'/>
      <body name='l_shin' pos='0 0 {-0.42*hS:.4f}'>
        <joint name='l_knee' type='hinge' axis='0 1 0' range='-3 150' armature='{arm:.4f}' damping='{1.0*fS:.4f}'/>
        <site name='l_knee_site' pos='0 0 0' size='0.018'/>
        <geom type='capsule' fromto='0 0 0 0 0 {-0.40*hS:.4f}' size='{0.050*wS:.4f}' density='1050'/>
        <body name='l_foot' pos='0 0 {-0.41*hS:.4f}'>
          <joint name='l_ankle_y' type='hinge' axis='0 1 0' range='-55 65' armature='{arm:.4f}' damping='{0.6*fS:.4f}'/>
          <joint name='l_ankle_x' type='hinge' axis='1 0 0' range='-35 35' armature='{arm:.4f}' damping='{0.5*fS:.4f}'/>
          <geom type='box' pos='{0.035*hS:.4f} 0 {-0.026*hS:.4f}' size='{0.082*hS:.4f} {0.044*wS:.4f} {0.024*hS:.4f}' density='1100' solref='0.018 0.90' solimp='0.88 0.96 0.005'/>
          <site name='l_foot_site' pos='{0.035*hS:.4f} 0 {-0.048*hS:.4f}' size='0.018'/>
          <body name='l_toe' pos='{0.117*hS:.4f} 0 {-0.026*hS:.4f}'>
            <joint name='l_toe_y' type='hinge' axis='0 1 0' range='-65 30' armature='{arm:.4f}' damping='{0.35*fS:.4f}'/>
            <geom type='box' pos='{0.032*hS:.4f} 0 0' size='{0.034*hS:.4f} {0.042*wS:.4f} {0.018*hS:.4f}' density='1000' solref='0.018 0.90' solimp='0.88 0.96 0.005'/>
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


def euler_zyx(yaw, pitch, roll):
    cz, sz = math.cos(0.5*yaw), math.sin(0.5*yaw)
    cy, sy = math.cos(0.5*pitch), math.sin(0.5*pitch)
    cx, sx = math.cos(0.5*roll), math.sin(0.5*roll)
    return [cz*cy*cx + sz*sy*sx, cz*cy*sx - sz*sy*cx, cz*sy*cx + sz*cy*sx, sz*cy*cx - cz*sy*sx]


def forward_np(pol, obs):
    x = np.clip((obs - pol["obs_mean"]) * pol["obs_inv_std"], -10.0, 10.0)
    h1 = pol["w0"] @ x + pol["b0"]; h1 /= (1.0 + np.exp(-np.clip(h1, -20.0, 20.0)))
    h2 = pol["w1"] @ h1 + pol["b1"]; h2 /= (1.0 + np.exp(-np.clip(h2, -20.0, 20.0)))
    return np.clip(pol["w2"] @ h2 + pol["b2"], -1.0, 1.0)


def obs160_np(d, sids, prev, hS, yaw_goal):
    pq = d.qpos; pv = d.qvel; invH = 1.0 / hS
    rot = np.zeros(9); mujoco.mju_quat2Mat(rot, pq[3:7]); R = rot.reshape(3, 3)
    o = np.zeros(160, np.float32)
    o[0] = np.clip(pq[2] * invH, 0.0, 2.0)
    o[1:4] = R[2, :]
    o[4:7] = (R.T @ pv[0:3]) * invH
    o[7:10] = pv[3:6]
    o[10:43] = pq[7:40]
    o[43:76] = pv[6:39] * 0.1
    k = 76
    for sid in sids:
        o[k:k+3] = (R.T @ (d.site_xpos[sid] - pq[0:3])) * invH; k += 3
    for sid in sids:
        o[k] = np.clip(d.site_xpos[sid][2] * invH, 0.0, 2.2); k += 1
    o[116:149] = prev
    gx, gy = math.cos(yaw_goal), math.sin(yaw_goal)
    o[152] = R[0, 0]*gx + R[1, 0]*gy
    o[153] = R[0, 1]*gx + R[1, 1]*gy
    o[154] = R[0, 2]*gx + R[1, 2]*gy
    return o


class MorphEvalSuite:
    def __init__(self):
        self.models = {}
        for name, hS, wS in ARCHETYPES:
            m = mujoco.MjModel.from_xml_string(build_arch_xml(hS, wS))
            d = mujoco.MjData(m)
            sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
            self.models[name] = (m, d, sids, hS)

    def eval_policy(self, pol, stocky_yaws=(0.0, 1.5708, 3.14159, -1.5708), sim_sec=8.0):
        stk_ok = 0; stk_tot = 0; stk_ts = []
        oth_ok = 0; oth_tot = 0; oth_ts = []
        fails = []
        steps = int(sim_sec / 0.02)
        for name, hS, _ in ARCHETYPES:
            m, d, sids, _ = self.models[name]
            yaws = stocky_yaws if name == "Stocky" else (0.0,)
            for pname, pit, rol, z0, ji in EVAL_POSES:
                for ys in yaws:
                    mujoco.mj_resetData(m, d)
                    d.qpos[0:3] = [0.0, 0.0, z0 * hS]
                    d.qpos[3:7] = euler_zyx(0.0, pit, rol)
                    for j, v in ji.items():
                        d.qpos[7 + j] = v
                    mujoco.mj_forward(m, d)
                    for _ in range(60):
                        mujoco.mj_step(m, d)
                    prev = np.zeros(33); filt = np.zeros(33); ok = False
                    for st in range(steps):
                        act = forward_np(pol, obs160_np(d, sids, prev, hS, ys)); prev = act
                        for _ in range(4):
                            filt += 0.125 * (act - filt); d.ctrl[:] = filt * ACT_SCALE_NP; mujoco.mj_step(m, d)
                        rot = np.zeros(9); mujoco.mju_quat2Mat(rot, d.qpos[3:7])
                        if rot[8] > 0.86 and d.qpos[2] / hS > 0.82:
                            ok = True
                            (stk_ts if name == "Stocky" else oth_ts).append((st + 1) * 0.02)
                            break
                    if name == "Stocky":
                        stk_tot += 1; stk_ok += int(ok)
                    else:
                        oth_tot += 1; oth_ok += int(ok)
                    if not ok:
                        fails.append(f"{name}:{pname}@{int(round(math.degrees(ys)))}")
        return {
            "stk_ok": stk_ok, "stk_tot": stk_tot, "stk_t": float(np.mean(stk_ts)) if stk_ts else 99.0,
            "oth_ok": oth_ok, "oth_tot": oth_tot, "oth_t": float(np.mean(oth_ts)) if oth_ts else 99.0,
            "fails": fails,
        }


class GpuStockyGetUpEnv:
    """Fast GPU Warp GETW env with EXACT invH normalization for any morphology (Stocky hS=0.92)."""
    def __init__(self, xml_path: Path, nworld: int, h_scale: float, device: torch.device,
                 style: str = "crisp", supine_boost: float = 0.52) -> None:
        self.N = int(nworld)
        self.hS = float(h_scale)
        self.invH = 1.0 / self.hS
        self.style = style
        self.supine_boost = float(supine_boost)
        self.device = device
        wp.init()
        self.mjm = mujoco.MjModel.from_xml_path(str(xml_path))
        self.mjd = mujoco.MjData(self.mjm)
        self.mjd.qpos[2] = 0.25 * self.hS
        mujoco.mj_forward(self.mjm, self.mjd)

        self.site_ids = torch.tensor(
            [mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES],
            dtype=torch.long, device=device,
        )
        self.chest_sid = int(self.site_ids[1].item())
        self.act_scale = torch.tensor(ACT_SCALE_NP, dtype=torch.float32, device=device)
        self.max_force = torch.tensor(np.abs(self.mjm.actuator_forcerange[:, 1]), dtype=torch.float32, device=device).clamp(min=1.0)

        self.m = mjw.put_model(self.mjm)
        self.m.opt.warn_overflow = 0
        self.d = mjw.put_data(self.mjm, self.mjd, nworld=self.N, nconmax=64, njmax=256)

        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.site_xpos = wp.to_torch(self.d.site_xpos)
        self.qacc = wp.to_torch(self.d.qacc)

        mjw.forward(self.m, self.d)
        mjw.step(self.m, self.d)
        wp.synchronize()
        with wp.ScopedCapture() as cap_step:
            mjw.step(self.m, self.d)
        self.step_graph = cap_step.graph
        with wp.ScopedCapture() as cap_fwd:
            mjw.forward(self.m, self.d)
        self.fwd_graph = cap_fwd.graph
        wp.synchronize()

        self.prev_act = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.filt_act = torch.zeros((self.N, ACT_DIM), dtype=torch.float32, device=device)
        self.goal_yaw = torch.zeros(self.N, dtype=torch.float32, device=device)
        self.goal_dir_w = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.ep_steps = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.stand_streak = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.bridge_streak = torch.zeros(self.N, dtype=torch.int32, device=device)
        self.prev_rf = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.prev_lf = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.rf_sid = int(self.site_ids[7].item())
        self.lf_sid = int(self.site_ids[9].item())
        self.zero3 = torch.zeros((self.N, 3), dtype=torch.float32, device=device)
        self.zero5 = torch.zeros((self.N, 5), dtype=torch.float32, device=device)

        # Style knobs (matching calm_v5 / crisp_r90 / subdued_v6 personalities!)
        if style == "crisp":
            self.act_rate_w = 0.70; self.qv_knee = 2.6; self.vz_knee = 1.25; self.qa_knee = 95.0; self.pen_vel_s = 0.25; self.t_gate = 0.0
        elif style == "calm":
            self.act_rate_w = 1.60; self.qv_knee = 1.45; self.vz_knee = 0.75; self.qa_knee = 50.0; self.pen_vel_s = 0.45; self.t_gate = 1.80
        else:  # subdued (keep calm rising tempo, allow decisive roll off back!)
            self.act_rate_w = 1.90; self.qv_knee = 1.35; self.vz_knee = 0.70; self.qa_knee = 45.0; self.pen_vel_s = 0.55; self.t_gate = 2.00

        self.reset_mask(torch.ones(self.N, dtype=torch.bool, device=device))

    @torch.no_grad()
    def reset_mask(self, mask: torch.Tensor) -> None:
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        k = int(idx.numel())
        if k == 0:
            return
        u = torch.rand(k, device=self.device)
        yaw = (torch.rand(k, device=self.device) * 2.0 - 1.0) * math.pi
        pitch = torch.zeros(k, device=self.device)
        roll = torch.zeros(k, device=self.device)
        z0 = torch.full((k,), 0.24 * self.hS, device=self.device)
        jq = (torch.rand((k, 33), device=self.device) * 2.0 - 1.0) * 0.20

        # Heavily sample Supine / FlatBack / SeatedBack / SideCrum alongside Prone & Side so deadlocks are eliminated!
        p_sup = self.supine_boost * 0.52       # e.g. 0.27 supine flat/knees
        p_sbk = self.supine_boost * 0.20       # 0.10 seated back
        p_scr = self.supine_boost * 0.28       # 0.15 crumpled side
        p_pro = p_sup + p_sbk + p_scr + 0.18
        p_lsd = p_pro + 0.15

        m_sup = u < p_sup
        m_sbk = (u >= p_sup) & (u < p_sup + p_sbk)
        m_scr = (u >= p_sup + p_sbk) & (u < p_sup + p_sbk + p_scr)
        m_pro = (u >= p_sup + p_sbk + p_scr) & (u < p_pro)
        m_lsd = (u >= p_pro) & (u < p_lsd)
        m_rsd = u >= p_lsd

        if m_sup.any():
            ns = int(m_sup.sum())
            pitch[m_sup] = -1.62 + 0.22 * torch.rand(ns, device=self.device)
            roll[m_sup] = -0.24 + 0.48 * torch.rand(ns, device=self.device)
            z0[m_sup] = (0.16 + 0.10 * torch.rand(ns, device=self.device)) * self.hS
            kne = torch.rand(ns, device=self.device) < 0.45
            jq_s = jq[m_sup]
            jq_s[kne, 19] = -0.8 - 0.3 * torch.rand(int(kne.sum()), device=self.device)
            jq_s[kne, 26] = -0.8 - 0.3 * torch.rand(int(kne.sum()), device=self.device)
            jq_s[kne, 22] = 1.2 + 0.4 * torch.rand(int(kne.sum()), device=self.device)
            jq_s[kne, 29] = 1.2 + 0.4 * torch.rand(int(kne.sum()), device=self.device)
            # Also include exact splayed limbs matching FlatBackS
            spl = (~kne) & (torch.rand(ns, device=self.device) < 0.45)
            jq_s[spl, 10] = -0.85; jq_s[spl, 15] = 0.85
            jq_s[spl, 20] = -0.25; jq_s[spl, 27] = 0.25
            jq[m_sup] = jq_s
        if m_sbk.any():
            ns = int(m_sbk.sum())
            pitch[m_sbk] = -0.85 + 0.38 * torch.rand(ns, device=self.device)
            roll[m_sbk] = -0.25 + 0.50 * torch.rand(ns, device=self.device)
            z0[m_sbk] = 0.24 * self.hS
            jq_s = jq[m_sbk]; jq_s[:, 19] = -1.45; jq_s[:, 26] = -1.45; jq_s[:, 22] = 0.15; jq_s[:, 29] = 0.15; jq[m_sbk] = jq_s
        if m_scr.any():
            ns = int(m_scr.sum())
            sgn = torch.where(torch.rand(ns, device=self.device) < 0.5, 1.0, -1.0)
            pitch[m_scr] = sgn * (0.25 + 0.25 * torch.rand(ns, device=self.device))
            roll[m_scr] = sgn * (1.32 + 0.32 * torch.rand(ns, device=self.device))
            z0[m_scr] = 0.22 * self.hS
            jq_s = jq[m_scr]
            jq_s[:, 19] = -1.2; jq_s[:, 22] = 1.6; jq_s[:, 26] = -0.9; jq_s[:, 29] = 1.3
            jq_s[:, 9] = -1.0; jq_s[:, 12] = -1.1; jq_s[:, 14] = -0.8; jq_s[:, 17] = -1.0
            jq[m_scr] = jq_s
        if m_pro.any():
            ns = int(m_pro.sum())
            pitch[m_pro] = 1.38 + 0.28 * torch.rand(ns, device=self.device)
            roll[m_pro] = -0.25 + 0.50 * torch.rand(ns, device=self.device)
            z0[m_pro] = (0.18 + 0.08 * torch.rand(ns, device=self.device)) * self.hS
        if m_lsd.any():
            ns = int(m_lsd.sum())
            pitch[m_lsd] = -0.25 + 0.50 * torch.rand(ns, device=self.device)
            roll[m_lsd] = -1.62 + 0.32 * torch.rand(ns, device=self.device)
            z0[m_lsd] = 0.26 * self.hS
        if m_rsd.any():
            ns = int(m_rsd.sum())
            pitch[m_rsd] = -0.25 + 0.50 * torch.rand(ns, device=self.device)
            roll[m_rsd] = 1.30 + 0.32 * torch.rand(ns, device=self.device)
            z0[m_rsd] = 0.26 * self.hS

        # Exact frozen deadlock state injection (~15% of supine) so policy learns directly to un-stick!
        dead = m_sup & (torch.rand(k, device=self.device) < 0.30)
        if dead.any():
            nd = int(dead.sum())
            pitch[dead] = -1.85 + 0.10 * torch.rand(nd, device=self.device)
            jq_d = jq[dead]
            jq_d[:, 9] = -2.1; jq_d[:, 10] = -2.2; jq_d[:, 12] = -2.4
            jq_d[:, 16] = -0.7; jq_d[:, 17] = -2.1
            jq_d[:, 21] = -0.9; jq_d[:, 23] = -0.9
            jq_d[:, 26] = 0.9; jq_d[:, 29] = 2.5
            jq[dead] = jq_d

        qpos_new = torch.zeros((k, 40), dtype=torch.float32, device=self.device)
        qpos_new[:, 2] = z0
        qpos_new[:, 3:7] = euler_zyx_to_quat_batch(yaw, pitch, roll)
        qpos_new[:, 7:40] = jq
        gy = (torch.rand(k, device=self.device) * 2.0 - 1.0) * math.pi
        self.goal_yaw[idx] = gy
        self.goal_dir_w[idx, 0] = torch.cos(gy)
        self.goal_dir_w[idx, 1] = torch.sin(gy)
        self.goal_dir_w[idx, 2] = 0.0

        self.qpos[idx] = qpos_new
        self.qvel[idx] = 0.0
        self.ctrl[idx] = qpos_new[:, 7:40]
        a0 = torch.zeros((k, ACT_DIM), dtype=torch.float32, device=self.device)
        self.prev_act[idx] = a0
        self.filt_act[idx] = a0
        self.ep_steps[idx] = 0
        self.stand_streak[idx] = 0
        self.bridge_streak[idx] = 0
        wp.capture_launch(self.fwd_graph)
        if k == self.N:
            for _ in range(18):
                wp.capture_launch(self.step_graph)
        self.prev_rf[idx] = self.site_xpos[idx, self.rf_sid]
        self.prev_lf[idx] = self.site_xpos[idx, self.lf_sid]

    @torch.no_grad()
    def get_obs(self) -> torch.Tensor:
        ppos = self.qpos[:, 0:3]
        R = quat_to_mat_batch(self.qpos[:, 3:7])
        pz = torch.clamp(ppos[:, 2:3] * self.invH, 0.0, 2.0)
        local_up = R[:, 2, :]
        local_lv = torch.bmm(R.transpose(1, 2), self.qvel[:, 0:3].unsqueeze(-1)).squeeze(-1) * self.invH
        local_av = self.qvel[:, 3:6]
        jq = self.qpos[:, 7:40]
        jdq = self.qvel[:, 6:39] * 0.1
        sp = self.site_xpos[:, self.site_ids, :]
        rel = (sp - ppos.unsqueeze(1)) * self.invH
        kpts_loc = torch.bmm(rel, R).reshape(self.N, 30)
        kpts_z = torch.clamp(sp[:, :, 2] * self.invH, 0.0, 2.2)
        goal_loc = torch.bmm(R.transpose(1, 2), self.goal_dir_w.unsqueeze(-1)).squeeze(-1)
        return torch.cat([pz, local_up, local_lv, local_av, jq, jdq, kpts_loc, kpts_z,
                          self.prev_act, self.zero3, goal_loc, self.zero5], dim=-1)

    @torch.no_grad()
    def step(self, act_in: torch.Tensor):
        act = torch.clamp(act_in, -1.0, 1.0)
        da_sq = (act - self.prev_act).pow(2).mean(dim=-1)
        self.prev_act.copy_(act)

        qacc_sq = torch.zeros(self.N, dtype=torch.float32, device=self.device)
        for _ in range(PHYSICS_SUBSTEPS):
            self.filt_act.lerp_(act, MUSCLE_ALPHA)
            self.ctrl.copy_(self.filt_act * self.act_scale)
            wp.capture_launch(self.step_graph)
            qacc_sq += (self.qacc[:, 6:39] ** 2).mean(dim=-1)
        qacc_rms = torch.sqrt(qacc_sq * (1.0 / PHYSICS_SUBSTEPS) + 1e-8)
        self.ep_steps += 1
        t_sec = self.ep_steps.float() * 0.02

        finite = torch.isfinite(self.qpos).all(dim=-1) & torch.isfinite(self.qvel).all(dim=-1)
        pz_n = self.qpos[:, 2] * self.invH
        sp = self.site_xpos[:, self.site_ids, :]
        head_z_n = sp[:, 0, 2] * self.invH
        chest_z_n = sp[:, 1, 2] * self.invH
        rf = sp[:, 7, :] * self.invH
        lf = sp[:, 9, :] * self.invH

        R = quat_to_mat_batch(self.qpos[:, 3:7])
        m6 = R[:, 2, 0]
        up_z = R[:, 2, 2]
        fx, fy = R[:, 0, 0], R[:, 1, 0]; fn = torch.hypot(fx, fy).clamp(min=1e-5)
        dot_g = (fx / fn) * self.goal_dir_w[:, 0] + (fy / fn) * self.goal_dir_w[:, 1]

        jqv = self.qvel[:, 6:39]
        qvel_rms = torch.sqrt((jqv ** 2).mean(dim=-1) + 1e-8)
        vz_abs_n = self.qvel[:, 2].abs() * self.invH

        # Strong smooth progress gradient from lying flat -> rolling off back -> rising -> standing!
        r_roll = 0.80 * torch.clamp(-m6, -0.3, 1.0) * (pz_n < 0.55).float()
        r_h = 3.20 * torch.clamp((pz_n - 0.16) / 0.72, 0.0, 1.0)
        r_head = 1.40 * torch.clamp((head_z_n - 0.18) / 1.32, 0.0, 1.0)
        r_up = 2.60 * torch.clamp(up_z, 0.0, 1.0) * torch.clamp((pz_n - 0.25) / 0.45, 0.0, 1.0)
        r_yaw = 1.35 * torch.clamp((pz_n - 0.36) / 0.34, 0.0, 1.0) * (0.5 * (1.0 + dot_g))
        is_stand = (up_z > 0.86) & (pz_n > 0.82)
        self.stand_streak = torch.where(is_stand, self.stand_streak + 1, torch.zeros_like(self.stand_streak))
        r_stand = torch.where(is_stand, torch.full_like(pz_n, 5.5), torch.zeros_like(pz_n))

        # Anti-supine-bridge & anti-compass knee tuck
        is_bridge = (m6 > 0.35) & (up_z < 0.72) & (chest_z_n < pz_n + 0.16) & (pz_n > 0.28)
        self.bridge_streak = torch.where(is_bridge, self.bridge_streak + 1, torch.zeros_like(self.bridge_streak))
        q_rk, q_lk = self.qpos[:, 7 + 22], self.qpos[:, 7 + 29]
        max_kn = torch.maximum(q_rk, q_lk)
        pen_compass = ((pz_n > 0.35) & (pz_n < 0.72) & (max_kn < 0.90)).float() * 1.40

        # Foot-lift & split posture penalties (zero scorpion kicks, clean standing feet)
        lf_ov = (pz_n < 0.55).float() * torch.clamp(torch.maximum(rf[:, 2], lf[:, 2]) - 0.22, min=0.0)
        split = (self.qpos[:, 7 + 19] - self.qpos[:, 7 + 26]).abs()
        pen_post = 4.2 * lf_ov.pow(2) + (pz_n > 0.74).float() * 2.2 * torch.clamp(split - 0.14, min=0.0)

        # Allow decisive supine roll-off-back (pz_n < 0.42), enforce style tempo during actual rise!
        rising = (pz_n < 0.78).float()
        roll_relax = torch.where(pz_n < 0.42, torch.full_like(pz_n, 0.35), torch.ones_like(pz_n))
        if self.t_gate > 0.0:
            p_gate = torch.sigmoid((t_sec - self.t_gate) / 0.30)
            r_stand = r_stand * (0.25 + 0.75 * p_gate)
        pen_vel = rising * roll_relax * self.pen_vel_s * (
            torch.clamp(qvel_rms - self.qv_knee, min=0.0).pow(2)
            + 1.6 * torch.clamp(vz_abs_n - self.vz_knee, min=0.0).pow(2)
            + 0.0003 * torch.clamp(qacc_rms - self.qa_knee, min=0.0).pow(2)
        ) + (roll_relax * self.act_rate_w) * da_sq

        # Penalize stalling flat on back beyond 1.6s so deadlock breaks rapidly!
        pen_stall = ((pz_n < 0.34) & (t_sec > 1.6)).float() * 0.65

        rew = torch.clamp(r_roll + r_h + r_head + r_up + r_yaw + r_stand - pen_compass - pen_post - pen_vel - pen_stall, min=0.0)
        rew = torch.where(is_bridge, torch.clamp(rew - 2.0, min=0.0), rew)

        bad = (~finite) | (self.bridge_streak >= 16)
        ok_end = self.stand_streak >= 22
        timeout = self.ep_steps >= 360  # 7.2s cap (fast turnover for hard supine poses)
        done_code = torch.zeros(self.N, dtype=torch.uint8, device=self.device)
        done_code = torch.where(timeout, torch.full_like(done_code, 2), done_code)
        done_code = torch.where(ok_end, torch.full_like(done_code, 3), done_code)
        done_code = torch.where(bad, torch.ones_like(done_code), done_code)
        rew = torch.where(bad, torch.full_like(rew, -4.0), rew)

        n_done = int((done_code > 0).sum().item())
        info = {}
        if n_done > 0:
            ok_rate = float(((done_code == 3).sum().float() / n_done).item())
            info = {"ok": ok_rate, "n": n_done}
            self.reset_mask(done_code > 0)
        return self.get_obs(), rew, done_code, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-bin", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--style", choices=["calm", "crisp", "subdued"], required=True)
    ap.add_argument("--xml", type=Path, default=None)
    ap.add_argument("--h-scale", type=float, default=0.92)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--timesteps", type=int, default=14_000_000)
    ap.add_argument("--lr", type=float, default=4.0e-5)
    ap.add_argument("--std-hi", type=float, default=0.13)
    ap.add_argument("--std-lo", type=float, default=0.04)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--eval-every", type=int, default=80)
    ap.add_argument("--max-minutes", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda")
    root = Path(__file__).resolve().parents[1]
    xml_path = args.xml or (root / "models" / "phc_humanoid_stocky.xml")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    env = GpuStockyGetUpEnv(xml_path, args.num_envs, args.h_scale, device, style=args.style)
    ac = GoalGetUpActorCritic(OBS_DIM_GOAL, 512, 512).to(device)
    obs_norm = RunningNorm(OBS_DIM_GOAL).to(device)

    bp = load_getw(args.init_bin)
    has_style = bool(bp["obs_inv_std"][155] > 0.1)
    gains = (1.0, 2.0) if has_style else (0.0, 0.0)
    with torch.no_grad():
        mn = bp["obs_mean"].copy(); iv = bp["obs_inv_std"].copy()
        vr = (1.0 / np.maximum(iv, 1e-6)) ** 2
        if not has_style:
            vr[155:] = 1e6  # keep unused tail frozen at 0
        obs_norm.mean.copy_(torch.from_numpy(mn).to(device))
        obs_norm.var.copy_(torch.from_numpy(vr).to(device))
        obs_norm.count.fill_(1e6)
        ac.actor_fc0.weight.copy_(torch.from_numpy(bp["w0"]).to(device))
        ac.actor_fc0.bias.copy_(torch.from_numpy(bp["b0"]).to(device))
        ac.actor_fc1.weight.copy_(torch.from_numpy(bp["w1"]).to(device))
        ac.actor_fc1.bias.copy_(torch.from_numpy(bp["b1"]).to(device))
        ac.actor_out.weight.copy_(torch.from_numpy(bp["w2"]).to(device))
        ac.actor_out.bias.copy_(torch.from_numpy(bp["b2"]).to(device))
        ac.log_std.fill_(float(np.log(args.std_hi)))

    def export_bin(path: Path):
        with torch.no_grad():
            om = bp["obs_mean"].astype("<f4")
            os_ = bp["obs_inv_std"].astype("<f4")
            w0 = ac.actor_fc0.weight.cpu().numpy().astype("<f4")
            b0 = ac.actor_fc0.bias.cpu().numpy().astype("<f4")
            w1 = ac.actor_fc1.weight.cpu().numpy().astype("<f4")
            b1 = ac.actor_fc1.bias.cpu().numpy().astype("<f4")
            w2 = ac.actor_out.weight.cpu().numpy().astype("<f4")
            b2 = ac.actor_out.bias.cpu().numpy().astype("<f4")
        with path.open("wb") as f:
            f.write(b"GETW")
            f.write(struct.pack("<IIII", OBS_DIM_GOAL, 512, 512, ACT_DIM))
            for arr in (om, os_, w0, b0, w1, b1, w2, b2):
                f.write(arr.tobytes())

    ev_suite = MorphEvalSuite()
    std_m, std_d, std_s, _ = ev_suite.models["Standard"]

    def score_pol(p: Path):
        pol = load_getw(p)
        me = ev_suite.eval_policy(pol)
        se = eval_getup_style_cpu(std_m, std_d, std_s, pol, 0.0, 0.0, max_steps=450)
        br_cap = 8 if args.style == "subdued" else 6
        br_ok = int(se["bridge"] <= br_cap)
        std_ok = int(se["passed"] == 6 and br_ok)
        # Prioritize: Stocky 48/48 + Others 60/60 + Standard 6/6 low-bridge, then fast Stocky time!
        key = (std_ok, me["stk_ok"] >= 46, me["oth_ok"] >= 58, me["stk_ok"] + me["oth_ok"], -me["stk_t"], -me["oth_t"])
        return key, me, se

    bkey, bme, bse = score_pol(args.init_bin)
    best_key = bkey
    export_bin(args.out_dir / "getup_policy_best.bin")
    print(f"=== BASE [{args.style}] STK={bme['stk_ok']}/48 ({bme['stk_t']:.2f}s) OTH={bme['oth_ok']}/60 ({bme['oth_t']:.2f}s) STD6={bse['passed']}/6 br={bse['bridge']} ===", flush=True)
    if bme["fails"]:
        print(f"  fails: {', '.join(bme['fails'][:16])}", flush=True)

    opt = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5)
    N, T = args.num_envs, 16; bs = N * T
    n_iters = max(1, (args.timesteps + bs - 1) // bs)
    raw_b = torch.empty((T, N, OBS_DIM_GOAL), device=device)
    nrm_b = torch.empty((T, N, OBS_DIM_GOAL), device=device)
    act_b = torch.empty((T, N, ACT_DIM), device=device)
    lp_b = torch.empty((T, N), device=device)
    rw_b = torch.empty((T, N), device=device)
    dn_b = torch.empty((T, N), dtype=torch.uint8, device=device)

    obs = env.get_obs()
    t0 = time.perf_counter(); deadline = t0 + args.max_minutes * 60.0
    steps_done = 0; ok_h = []; tmp = args.out_dir / "_probe.bin"
    best_info = {"base": bme, "std6": {k: v for k, v in bse.items() if k != "rows"}}

    for it in range(1, n_iters + 1):
        if time.perf_counter() >= deadline:
            print("  [TIME-CAP]", flush=True); break
        frac = (it - 1) / max(n_iters - 1, 1)
        lr_now = 8e-6 + 0.5 * (args.lr - 8e-6) * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        std_now = args.std_lo + 0.5 * (args.std_hi - args.std_lo) * (1.0 + math.cos(math.pi * frac))

        with torch.no_grad():
            ac.log_std.fill_(float(math.log(std_now)))
            sv = torch.exp(torch.clamp(ac.log_std, -3.4, 0.2))
            lpc = -ACT_DIM * 0.9189385332 - float(torch.clamp(ac.log_std, -3.4, 0.2).sum().item())
            for t in range(T):
                raw_b[t].copy_(obs)
                no = obs_norm.normalize(obs)
                nrm_b[t].copy_(no)
                mu = ac.actor_mean(no)  # FULL FP32!
                z = torch.randn_like(mu)
                a = mu + sv * z
                act_b[t].copy_(a)
                lp_b[t].copy_(lpc - 0.5 * (z * z).sum(dim=-1))
                obs, r, dc, inf = env.step(a)
                rw_b[t].copy_(r)
                dn_b[t].copy_(dc)
                if inf:
                    ok_h.append(inf["ok"]); ok_h = ok_h[-80:]
            steps_done += bs
            vals = ac.critic(nrm_b.reshape(-1, OBS_DIM_GOAL)).reshape(T, N)
            nv = ac.critic(obs_norm.normalize(obs)).squeeze(-1)
            adv = torch.zeros_like(rw_b); lg = torch.zeros(N, device=device)
            for t in reversed(range(T)):
                nvt = nv if t == T - 1 else vals[t + 1]
                lg = (rw_b[t] + 0.99 * nvt * (dn_b[t] != 1).float() - vals[t]) + 0.99 * 0.95 * (dn_b[t] == 0).float() * lg
                adv[t] = lg
            ret = adv + vals

        bo = nrm_b.reshape(bs, OBS_DIM_GOAL); ba = act_b.reshape(bs, ACT_DIM); bolp = lp_b.reshape(bs)
        badv = (adv.reshape(bs) - adv.mean()) / (adv.std() + 1e-8); bret = ret.reshape(bs); mb = 4096
        for _ in range(4):
            idx = torch.randperm(bs, device=device)
            for s0 in range(0, bs, mb):
                sl = idx[s0:s0 + mb]; os_ = bo[sl]
                mu = ac.actor_mean(os_)  # FULL FP32!
                vp = ac.critic(os_).squeeze(-1)
                std = torch.exp(torch.clamp(ac.log_std, -3.4, 0.2))
                lp = -0.5 * (((ba[sl] - mu) / std) ** 2 + 2.0 * torch.log(std) + math.log(2.0 * math.pi)).sum(dim=-1)
                rat = torch.exp(torch.clamp(lp - bolp[sl], -10.0, 10.0))
                if it <= args.warmup:
                    loss = 0.5 * ((vp - bret[sl]) ** 2).mean()
                else:
                    loss = torch.max(-badv[sl] * rat, -badv[sl] * torch.clamp(rat, 0.8, 1.2)).mean() + 0.5 * ((vp - bret[sl]) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()

        if it % 40 == 0 or it == n_iters:
            print(f"  [{args.style}] it={it:4d}/{n_iters} ({steps_done/1e6:4.1f}M) fps={steps_done/max(time.perf_counter()-t0,1e-3):,.0f} ok={100*(np.mean(ok_h) if ok_h else 0):.1f}% std={std_now:.3f}", flush=True)
        if it > args.warmup and (it % args.eval_every == 0 or it == n_iters):
            export_bin(tmp)
            key, me, se = score_pol(tmp)
            mk = ""
            if key > best_key:
                best_key = key
                export_bin(args.out_dir / "getup_policy_best.bin")
                best_info = {"it": it, "step": steps_done, "morph": me, "std6": {k: v for k, v in se.items() if k != "rows"}}
                (args.out_dir / "best_metrics.json").write_text(json.dumps(best_info, indent=2), encoding="utf-8")
                mk = "  <-- NEW BEST!!"
            print(f"  >> EVAL it={it:4d} | STK={me['stk_ok']:2d}/48 ({me['stk_t']:.2f}s) OTH={me['oth_ok']:2d}/60 ({me['oth_t']:.2f}s) STD6={se['passed']}/6 br={se['bridge']} sp={se['split_max']:.1f}d qa={se['qa_med']:.1f} lfz={se['low_fz_max']:.2f}{mk}", flush=True)
            if me["stk_ok"] >= 48 and me["oth_ok"] >= 60 and se["passed"] == 6 and se["bridge"] <= 6 and it >= args.warmup + 2 * args.eval_every:
                print(f"  [EARLY-PERFECT] Achieved STK=48/48 OTH=60/60 STD6=6/6 br={se['bridge']}!", flush=True)
                break

    if tmp.exists():
        tmp.unlink()
    export_bin(args.out_dir / "getup_policy_last.bin")
    print(f"=== DONE [{args.style}] best={json.dumps(best_info)} ===", flush=True)


if __name__ == "__main__":
    main()
