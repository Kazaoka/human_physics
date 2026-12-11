"""High-accuracy FK-verified BVH retargeter for phc_motion_sim (33-DOF MuJoCo humanoid).

Retargets curated Sports, Dance, and Locomotion CMU BVH clips at 50 Hz (dt = 0.02 s) into:
  - qpos (40): root_pos(3), root_quat(4, wxyz), 33 joint angles (rad)
  - qvel (39): root_world_linvel(3), root_local_angvel(3), 33 joint angular velocities (rad/s)
  - kpts (30): 10 MuJoCo FK 3D keypoint world positions (head, chest, r/l elbow, r/l hand, r/l knee, r/l foot)

Exports a single fast-load binary file `phc_clips.bin` (magic 'PHC1') for native C++17 loading.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
import mujoco
import numpy as np


C_B2M = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
], dtype=np.float64)

CMU_UNIT_TO_METERS = 0.056444
TARGET_DT = 0.02  # 50 Hz control rate (4 physics substeps @ 200 Hz)

KEYPOINT_SITES = [
    "head_site",
    "chest_site",
    "r_elbow_site",
    "r_hand_site",
    "l_elbow_site",
    "l_hand_site",
    "r_knee_site",
    "r_foot_site",
    "l_knee_site",
    "l_foot_site",
]


def _rot_x(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    r = np.zeros((len(a), 3, 3), dtype=np.float64)
    r[:, 0, 0] = 1.0
    r[:, 1, 1] = c; r[:, 1, 2] = -s
    r[:, 2, 1] = s; r[:, 2, 2] = c
    return r


def _rot_y(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    r = np.zeros((len(a), 3, 3), dtype=np.float64)
    r[:, 1, 1] = 1.0
    r[:, 0, 0] = c; r[:, 0, 2] = s
    r[:, 2, 0] = -s; r[:, 2, 2] = c
    return r


def _rot_z(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    r = np.zeros((len(a), 3, 3), dtype=np.float64)
    r[:, 2, 2] = 1.0
    r[:, 0, 0] = c; r[:, 0, 1] = -s
    r[:, 1, 0] = s; r[:, 1, 1] = c
    return r


def _bvh_zyx_to_mj_rot(rz_deg: np.ndarray, ry_deg: np.ndarray, rx_deg: np.ndarray) -> np.ndarray:
    R_bvh = _rot_z(np.radians(rz_deg)) @ _rot_y(np.radians(ry_deg)) @ _rot_x(np.radians(rx_deg))
    return C_B2M @ R_bvh @ C_B2M.T


def _euler_zyx(R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sy = np.clip(-R[:, 2, 0], -1.0, 1.0)
    ry = np.arcsin(sy)
    rz = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    rx = np.arctan2(R[:, 2, 1], R[:, 2, 2])
    return rz, ry, rx


def _euler_yxz(R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sx = np.clip(-R[:, 1, 2], -1.0, 1.0)
    rx = np.arcsin(sx)
    ry = np.arctan2(R[:, 0, 2], R[:, 2, 2])
    rz = np.arctan2(R[:, 1, 0], R[:, 1, 1])
    return ry, rx, rz


def _mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert (N, 3, 3) rotation matrices to continuous unit quaternions (N, 4) wxyz."""
    N = R.shape[0]
    q = np.zeros((N, 4), dtype=np.float64)
    for i in range(N):
        m = R[i]
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0.0:
            s = np.sqrt(tr + 1.0) * 2.0
            q[i] = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            q[i] = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
        elif m[1, 1] > m[2, 2]:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            q[i] = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            q[i] = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
        q[i] /= max(np.linalg.norm(q[i]), 1e-8)
        if i > 0 and np.dot(q[i], q[i - 1]) < 0.0:
            q[i] = -q[i]
    return q


def _smooth_3tap(arr: np.ndarray) -> np.ndarray:
    if len(arr) < 3:
        return arr
    out = arr.copy()
    out[1:-1] = 0.25 * arr[:-2] + 0.50 * arr[1:-1] + 0.25 * arr[2:]
    return out


def parse_bvh(path: Path) -> tuple[dict[str, tuple[int, list[str]]], dict[str, np.ndarray], np.ndarray, float]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    channels: dict[str, tuple[int, list[str]]] = {}
    offsets: dict[str, np.ndarray] = {}
    cur_joint = ""
    col = 0
    motion_start = -1
    frame_time = 1.0 / 120.0
    for i, raw in enumerate(lines):
        s = raw.strip()
        if s.startswith("ROOT ") or s.startswith("JOINT "):
            cur_joint = s.split()[1]
        elif s.startswith("OFFSET ") and cur_joint and cur_joint not in offsets:
            parts = s.split()
            offsets[cur_joint] = np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=np.float64)
        elif s.startswith("CHANNELS "):
            parts = s.split()
            n = int(parts[1])
            channels[cur_joint] = (col, parts[2 : 2 + n])
            col += n
        elif s.startswith("Frame Time:"):
            frame_time = float(s.split(":")[1].strip())
            motion_start = i + 1
            break
    rows = []
    for raw in lines[motion_start:]:
        s = raw.strip()
        if not s:
            continue
        vals = [float(x) for x in s.split()]
        if len(vals) == col:
            rows.append(vals)
    return channels, offsets, np.asarray(rows, dtype=np.float64), frame_time


def retarget_clip(
    path: Path,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_ids: list[int],
    jnt_limits: np.ndarray,
) -> dict | None:
    ch, offsets, raw, dt = parse_bvh(path)
    # Trim CMU BVH initial T-pose calibration frames (frames 0..2 often jump 180 deg to real pose!)
    if len(raw) < 40:
        return None
    raw = raw[3:].copy()

    # Unwrap all angle channels (everything except Hips XYZ translation cols 0..2) BEFORE resampling!
    h_idx, _ = ch["Hips"]
    for c in range(raw.shape[1]):
        if h_idx <= c < h_idx + 3:
            continue
        raw[:, c] = np.degrees(np.unwrap(np.radians(raw[:, c])))

    t_src = np.arange(len(raw)) * dt
    t_dst = np.arange(0.0, t_src[-1], TARGET_DT)
    if len(t_dst) < 30:
        return None
    N = len(t_dst)
    res = np.empty((N, raw.shape[1]), dtype=np.float64)
    for c in range(raw.shape[1]):
        res[:, c] = np.interp(t_dst, t_src, raw[:, c])

    def get_rot(name: str) -> np.ndarray:
        if name not in ch:
            return np.broadcast_to(np.eye(3), (N, 3, 3)).copy()
        idx, names = ch[name]
        off = 3 if len(names) == 6 else 0
        return _bvh_zyx_to_mj_rot(res[:, idx + off], res[:, idx + off + 1], res[:, idx + off + 2])

    # 1. Root pos & rot in MuJoCo frame, normalized to start at XY=(0,0) facing +X
    h_idx, _ = ch["Hips"]
    pos_mj = (C_B2M @ (res[:, h_idx : h_idx + 3] * CMU_UNIT_TO_METERS).T).T
    R_root = get_rot("Hips")

    # Rotate whole clip around world Z so frame 0 faces +X
    fwd0 = R_root[0, :, 0]
    yaw0 = float(np.arctan2(fwd0[1], fwd0[0]))
    Rz_align = _rot_z(np.array([-yaw0]))[0]
    pos_mj[:, 0] -= pos_mj[0, 0]
    pos_mj[:, 1] -= pos_mj[0, 1]
    pos_mj = (Rz_align @ pos_mj.T).T
    R_root = np.einsum("ij,njk->nik", Rz_align, R_root)

    # 2. Extract 33 joint angles (exact anatomical axis order matching phc_humanoid.xml)
    q = np.zeros((N, 33), dtype=np.float64)
    # 0..2: abdomen z, y, x
    q[:, 0], q[:, 1], q[:, 2] = _euler_zyx(get_rot("LowerBack") @ get_rot("Spine"))
    # 3..5: chest z, y, x
    q[:, 3], q[:, 4], q[:, 5] = _euler_zyx(get_rot("Spine1"))
    # 6..8: neck z, y, x (3-DOF!)
    q[:, 6], q[:, 7], q[:, 8] = _euler_zyx(get_rot("Neck") @ get_rot("Neck1") @ get_rot("Head"))

    # 9..13: Right arm (corrected T-pose -> hanging offset: Rx(-90 deg) maps -Z to -Y!)
    R_r_off = _rot_x(np.full(N, -np.pi / 2.0))
    R_l_off = _rot_x(np.full(N, +np.pi / 2.0))
    q[:, 9], q[:, 10], q[:, 11] = _euler_yxz(get_rot("RightShoulder") @ get_rot("RightArm") @ R_r_off)
    R_relb = get_rot("RightForeArm")
    q[:, 12] = -np.arccos(np.clip((np.trace(R_relb, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0))
    _, q[:, 13], _ = _euler_yxz(get_rot("RightHand"))

    # 14..18: Left arm
    q[:, 14], q[:, 15], q[:, 16] = _euler_yxz(get_rot("LeftShoulder") @ get_rot("LeftArm") @ R_l_off)
    R_lelb = get_rot("LeftForeArm")
    q[:, 17] = -np.arccos(np.clip((np.trace(R_lelb, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0))
    _, q[:, 18], _ = _euler_yxz(get_rot("LeftHand"))

    # 19..25: Right leg (compensate exact CMU BVH A-pose femur bind-pose roll offset!)
    r_leg_off = offsets.get("RightLeg", np.array([-2.4, -6.7, 0.0]))
    l_leg_off = offsets.get("LeftLeg",  np.array([+2.4, -6.7, 0.0]))
    r_bind_rx = float(np.arctan2(r_leg_off[0], max(-r_leg_off[1], 1e-6)))  # ~ -20 deg in MuJoCo +X roll
    l_bind_rx = float(np.arctan2(l_leg_off[0], max(-l_leg_off[1], 1e-6)))  # ~ +20 deg in MuJoCo +X roll
    R_rleg_bind = _rot_x(np.full(N, r_bind_rx))
    R_lleg_bind = _rot_x(np.full(N, l_bind_rx))

    q[:, 19], q[:, 20], q[:, 21] = _euler_yxz(get_rot("RHipJoint") @ get_rot("RightUpLeg") @ R_rleg_bind)
    R_rknee = get_rot("RightLeg")
    q[:, 22] = np.arccos(np.clip((np.trace(R_rknee, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0))
    q[:, 23], q[:, 24], _ = _euler_yxz(get_rot("RightFoot"))
    q[:, 25], _, _ = _euler_yxz(get_rot("RightToeBase"))

    # 26..32: Left leg
    q[:, 26], q[:, 27], q[:, 28] = _euler_yxz(get_rot("LHipJoint") @ get_rot("LeftUpLeg") @ R_lleg_bind)
    R_lknee = get_rot("LeftLeg")
    q[:, 29] = np.arccos(np.clip((np.trace(R_lknee, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0))
    q[:, 30], q[:, 31], _ = _euler_yxz(get_rot("LeftFoot"))
    q[:, 32], _, _ = _euler_yxz(get_rot("LeftToeBase"))

    # Smooth optical marker jitter & clamp to exact XML joint limits
    q = _smooth_3tap(np.unwrap(q, axis=0))
    q = np.clip(q, jnt_limits[:, 0], jnt_limits[:, 1])
    pos_mj = _smooth_3tap(pos_mj)
    quat_wxyz = _mat_to_quat_wxyz(R_root)

    # 3. Ground-height alignment using MuJoCo FK on every frame so stance foot sits cleanly at z = 0.002 m!
    qpos_all = np.zeros((N, 40), dtype=np.float64)
    qpos_all[:, 0:3] = pos_mj
    qpos_all[:, 3:7] = quat_wxyz
    qpos_all[:, 7:40] = q

    r_foot_idx = site_ids[KEYPOINT_SITES.index("r_foot_site")]
    l_foot_idx = site_ids[KEYPOINT_SITES.index("l_foot_site")]
    min_foot_z = np.empty(N, dtype=np.float64)
    for t in range(N):
        data.qpos[:] = qpos_all[t]
        mujoco.mj_kinematics(model, data)
        min_foot_z[t] = min(float(data.site_xpos[r_foot_idx][2]), float(data.site_xpos[l_foot_idx][2]))

    # Shift Z so 5th percentile lowest foot sits at 0.002 m above floor (clean stance contact!)
    z_shift = 0.002 - float(np.percentile(min_foot_z, 5))
    qpos_all[:, 2] += z_shift

    # Re-run FK after Z alignment to record exact 10x3 world keypoints for every frame
    kpts_all = np.zeros((N, len(site_ids) * 3), dtype=np.float64)
    for t in range(N):
        data.qpos[:] = qpos_all[t]
        mujoco.mj_kinematics(model, data)
        for k, sid in enumerate(site_ids):
            kpts_all[t, k * 3 : (k + 1) * 3] = data.site_xpos[sid]

    # 4. Exact finite-difference qvel (nv = 39):
    #    MuJoCo freejoint qvel = [world_linvel(3), local_angvel(3)]
    qvel_all = np.zeros((N, 39), dtype=np.float64)
    qvel_all[:, 0:3] = np.clip(np.gradient(qpos_all[:, 0:3], TARGET_DT, axis=0), -10.0, 10.0)
    # Exact body-local angular velocity from continuous quaternions: q_err = q_t^{-1} * q_{t+1}
    q0 = quat_wxyz[:-1]
    q1 = quat_wxyz[1:]
    # q_inv = [w, -x, -y, -z]
    w0, x0, y0, z0 = q0[:, 0], -q0[:, 1], -q0[:, 2], -q0[:, 3]
    w1, x1, y1, z1 = q1[:, 0],  q1[:, 1],  q1[:, 2],  q1[:, 3]
    ew = w0*w1 - x0*x1 - y0*y1 - z0*z1
    ex = w0*x1 + x0*w1 + y0*z1 - z0*y1
    ey = w0*y1 - x0*z1 + y0*w1 + z0*x1
    ez = w0*z1 + x0*y1 - y0*x1 + z0*w1
    vn = np.sqrt(ex*ex + ey*ey + ez*ez)
    ang = 2.0 * np.arctan2(vn, np.maximum(np.abs(ew), 1e-8))
    scale = np.where(vn > 1e-7, (ang / TARGET_DT) / np.maximum(vn, 1e-7), 0.0)
    sign_w = np.where(ew >= 0.0, 1.0, -1.0)
    qvel_all[:-1, 3] = sign_w * ex * scale
    qvel_all[:-1, 4] = sign_w * ey * scale
    qvel_all[:-1, 5] = sign_w * ez * scale
    qvel_all[-1, 3:6] = qvel_all[-2, 3:6]
    qvel_all[:, 3:6] = np.clip(qvel_all[:, 3:6], -12.0, 12.0)
    qvel_all[:, 6:39] = np.clip(np.gradient(qpos_all[:, 7:40], TARGET_DT, axis=0), -18.0, 18.0)

    return {
        "name": path.stem,
        "category": path.parent.name,
        "num_frames": N,
        "dt": TARGET_DT,
        "qpos": qpos_all.astype(np.float32),
        "qvel": qvel_all.astype(np.float32),
        "kpts": kpts_all.astype(np.float32),
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    xml_path = root / "models" / "phc_humanoid.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    assert model.nq == 40 and model.nv == 39 and model.nu == 33, (
        f"Unexpected model dims: nq={model.nq}, nv={model.nv}, nu={model.nu}"
    )

    site_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    assert all(sid >= 0 for sid in site_ids), f"Missing site in {KEYPOINT_SITES}"

    # Extract exact joint limits from XML (skipping joint 0 = freejoint)
    jnt_limits = np.zeros((33, 2), dtype=np.float64)
    for j in range(33):
        jnt_limits[j] = model.jnt_range[j + 1]

    bvh_root = root / "data" / "bvh"
    bvh_files = sorted(bvh_root.rglob("*.bvh"))
    clips = []
    for bf in bvh_files:
        c = retarget_clip(bf, model, data, site_ids, jnt_limits)
        if c is not None:
            clips.append(c)
            pz = c["qpos"][:, 2]
            spd = np.linalg.norm(c["qvel"][:, 0:2], axis=1)
            print(
                f"  [{c['category']:<10s}] {c['name']:<26s} | frames={c['num_frames']:4d} ({c['num_frames']*TARGET_DT:5.1f}s) | "
                f"pz=[{pz.min():.2f}..{pz.max():.2f}]m | spd_max={spd.max():.2f}m/s"
            )

    # Write compact binary PHC1 library for instant native C++ loading
    out_bin = root / "data" / "phc_clips.bin"
    with out_bin.open("wb") as f:
        f.write(b"PHC1")
        f.write(struct.pack("<IIII", len(clips), 40, 39, len(KEYPOINT_SITES) * 3))
        for c in clips:
            f.write(struct.pack("<If", c["num_frames"], float(c["dt"])))
            f.write(c["qpos"].tobytes())
            f.write(c["qvel"].tobytes())
            f.write(c["kpts"].tobytes())

    meta = [
        {"id": i, "name": c["name"], "category": c["category"], "num_frames": c["num_frames"], "seconds": round(c["num_frames"] * TARGET_DT, 2)}
        for i, c in enumerate(clips)
    ]
    (root / "data" / "phc_clips_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    total_sec = sum(c["num_frames"] * TARGET_DT for c in clips)
    print(f"Exported {len(clips)} clips ({total_sec:.1f}s total, {out_bin.stat().st_size / (1024*1024):.2f} MB) -> {out_bin}")


if __name__ == "__main__":
    main()
