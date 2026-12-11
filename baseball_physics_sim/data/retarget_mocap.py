"""Retarget CMU Motion Capture BVH clips into v4 32-DOF MuJoCo AMP transition datasets.

Coordinate transform from CMU BVH (+Z fwd, +Y up, +X left) to MuJoCo (+X fwd, +Y left, +Z up):
    x_m = z_b,  y_m = x_b,  z_m = y_b   (proper right-handed rotation C, det(C) = +1)

Outputs 74-dim proprioceptive state transitions (s_t, s_{t+1}) matching v4 raw_obs[0:74]:
    [0]     pelvis_z (m)
    [1:4]   projected gravity in pelvis local frame
    [4:7]   pelvis linear velocity in pelvis local frame (m/s)
    [7:10]  pelvis angular velocity in pelvis local frame (rad/s)
    [10:42] 32 joint angles (rad) in exact v4 base_humanoid.xml order
    [42:74] 32 joint angular velocities * 0.1 (rad/s * 0.1)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

# Exact CMU BVH -> MuJoCo rotation matrix (det = +1)
C_B2M = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
], dtype=np.float64)

CMU_UNIT_TO_METERS = 0.056444  # standard CMU ASF/BVH scale (1 / 0.45 * 2.54 cm)

# Joint limits in radians matching v4 base_humanoid.xml (32 DOF)
JOINT_LIMITS = np.radians(np.array([
    [-45, 45], [-25, 55], [-30, 30],       # abdomen z, y, x
    [-45, 45], [-25, 40], [-25, 25],       # chest z, y, x
    [-75, 75], [-35, 40],                  # neck yaw, pitch
    [-150, 95], [-130, 45], [-90, 90], [-145, 0], [-70, 70],  # r_arm
    [-150, 95], [-45, 130], [-90, 90], [-145, 0], [-70, 70],  # l_arm
    [-120, 40], [-45, 25], [-35, 35], [0, 145], [-45, 45], [-25, 25], [-45, 20],  # r_leg
    [-120, 40], [-25, 45], [-35, 35], [0, 145], [-45, 45], [-25, 25], [-45, 20],  # l_leg
], dtype=np.float64))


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
    """Convert BVH Zrotation Yrotation Xrotation (deg) to MuJoCo 3x3 rotation matrix."""
    R_bvh = _rot_z(np.radians(rz_deg)) @ _rot_y(np.radians(ry_deg)) @ _rot_x(np.radians(rx_deg))
    return C_B2M @ R_bvh @ C_B2M.T


def _euler_zyx(R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract intrinsic Z-Y-X Euler angles (yaw z, pitch y, roll x) from (N,3,3) rotation."""
    sy = np.clip(-R[:, 2, 0], -1.0, 1.0)
    ry = np.arcsin(sy)
    rz = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    rx = np.arctan2(R[:, 2, 1], R[:, 2, 2])
    return rz, ry, rx


def _euler_yxz(R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract intrinsic Y-X-Z Euler angles (pitch y, roll x, yaw z) matching our hip/shoulder hinge order."""
    sx = np.clip(-R[:, 1, 2], -1.0, 1.0)
    rx = np.arcsin(sx)
    ry = np.arctan2(R[:, 0, 2], R[:, 2, 2])
    rz = np.arctan2(R[:, 1, 0], R[:, 1, 1])
    return ry, rx, rz


def parse_bvh(path: Path) -> tuple[dict[str, tuple[int, list[str]]], np.ndarray, float]:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    channels: dict[str, tuple[int, list[str]]] = {}
    cur_joint = ""
    col = 0
    motion_start = -1
    frame_time = 1.0 / 120.0

    for i, raw in enumerate(lines):
        s = raw.strip()
        if s.startswith("ROOT ") or s.startswith("JOINT "):
            cur_joint = s.split()[1]
        elif s.startswith("CHANNELS "):
            parts = s.split()
            n = int(parts[1])
            ch_names = parts[2 : 2 + n]
            channels[cur_joint] = (col, ch_names)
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
    return channels, np.asarray(rows, dtype=np.float64), frame_time


AMP_POSE_IDX = [1, 2, 3] + list(range(10, 42))  # 35-dim height-invariant pose


def retarget_bvh_to_amp(path: Path, target_dt: float = 0.01) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retarget a single CMU BVH clip to (s_t, s_{t+1}, seq5) AMP datasets at 100 Hz.
    seq5 has shape (M, 5*35) = [p_{t-16}, p_{t-12}, p_{t-8}, p_{t-4}, p_t] (0.16s temporal rhythm window).
    """
    ch, data, dt = parse_bvh(path)
    if len(data) < 24:
        return (
            np.zeros((0, 74), dtype=np.float32),
            np.zeros((0, 74), dtype=np.float32),
            np.zeros((0, 5 * len(AMP_POSE_IDX)), dtype=np.float32),
        )

    # Resample to 100 Hz (target_dt = 0.01s) via linear interpolation
    t_src = np.arange(len(data)) * dt
    t_dst = np.arange(0.0, t_src[-1], target_dt)
    if len(t_dst) < 20:
        return (
            np.zeros((0, 74), dtype=np.float32),
            np.zeros((0, 74), dtype=np.float32),
            np.zeros((0, 5 * len(AMP_POSE_IDX)), dtype=np.float32),
        )
    res = np.empty((len(t_dst), data.shape[1]), dtype=np.float64)
    for c in range(data.shape[1]):
        res[:, c] = np.interp(t_dst, t_src, data[:, c])
    N = len(t_dst)

    def get_rot(name: str) -> np.ndarray:
        if name not in ch:
            return np.broadcast_to(np.eye(3), (N, 3, 3)).copy()
        idx, names = ch[name]
        # All CMU joints have Zrotation Yrotation Xrotation (after optional 3 pos channels)
        off = 3 if len(names) == 6 else 0
        return _bvh_zyx_to_mj_rot(res[:, idx + off], res[:, idx + off + 1], res[:, idx + off + 2])

    # 1. Root position & orientation in MuJoCo frame
    h_idx, _ = ch["Hips"]
    pos_bvh = res[:, h_idx : h_idx + 3] * CMU_UNIT_TO_METERS
    pos_mj = (C_B2M @ pos_bvh.T).T
    # Shift Z so median standing pelvis height aligns cleanly around ~0.88-0.96m (min > 0.45m)
    min_pz = float(np.percentile(pos_mj[:, 2], 5))
    if min_pz < 0.50 or min_pz > 1.10:
        pos_mj[:, 2] += (0.88 - float(np.median(pos_mj[:, 2])))

    R_root = get_rot("Hips")
    # Projected gravity in pelvis local frame: R_root^T @ [0, 0, -1]
    proj_g = np.einsum("nij,j->ni", np.transpose(R_root, (0, 2, 1)), np.array([0.0, 0.0, -1.0]))

    # Pelvis linear velocity in local frame
    vel_w = np.gradient(pos_mj, target_dt, axis=0)
    linvel_loc = np.einsum("nij,nj->ni", np.transpose(R_root, (0, 2, 1)), vel_w)

    # Pelvis angular velocity in local frame from R_t^T R_{t+1}
    dR = np.transpose(R_root[:-1], (0, 2, 1)) @ R_root[1:]
    angvel_loc = np.zeros((N, 3), dtype=np.float64)
    angvel_loc[:-1, 0] = (dR[:, 2, 1] - dR[:, 1, 2]) / (2.0 * target_dt)
    angvel_loc[:-1, 1] = (dR[:, 0, 2] - dR[:, 2, 0]) / (2.0 * target_dt)
    angvel_loc[:-1, 2] = (dR[:, 1, 0] - dR[:, 0, 1]) / (2.0 * target_dt)
    angvel_loc[-1] = angvel_loc[-2]

    # 2. Extract 32 joint angles
    q = np.zeros((N, 32), dtype=np.float64)

    # Lumbar (LowerBack @ Spine) -> abdomen z, y, x
    R_lumbar = get_rot("LowerBack") @ get_rot("Spine")
    q[:, 0], q[:, 1], q[:, 2] = _euler_zyx(R_lumbar)

    # Thorax (Spine1) -> chest z, y, x (X-Factor!)
    R_chest = get_rot("Spine1")
    q[:, 3], q[:, 4], q[:, 5] = _euler_zyx(R_chest)

    # Neck (Neck @ Neck1 @ Head) -> neck yaw, pitch
    R_neck = get_rot("Neck") @ get_rot("Neck1") @ get_rot("Head")
    nz, ny, _ = _euler_zyx(R_neck)
    q[:, 6], q[:, 7] = nz, ny

    # Arms: CMU T-pose has RightArm along -Y_m and LeftArm along +Y_m;
    # MuJoCo neutral pose has both arms hanging down along -Z_m.
    # Rotate T-pose -> hanging pose: R_r_offset = Rx(+90 deg), R_l_offset = Rx(-90 deg)
    R_r_off = _rot_x(np.full(N, np.pi / 2.0))
    R_l_off = _rot_x(np.full(N, -np.pi / 2.0))
    R_rsh = get_rot("RightShoulder") @ get_rot("RightArm") @ R_r_off
    q[:, 8], q[:, 9], q[:, 10] = _euler_yxz(R_rsh)
    R_lsh = get_rot("LeftShoulder") @ get_rot("LeftArm") @ R_l_off
    q[:, 13], q[:, 14], q[:, 15] = _euler_yxz(R_lsh)

    # Elbows (flexion is negative in our XML: range -145..0)
    # In CMU T-pose, forearm bends forward around Z_m (right: +Z, left: -Z) -> maps to negative elbow angle
    R_relb = get_rot("RightForeArm")
    R_lelb = get_rot("LeftForeArm")
    q[:, 11] = -np.arccos(np.clip((np.trace(R_relb, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0))
    q[:, 16] = -np.arccos(np.clip((np.trace(R_lelb, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0))

    # Wrists
    _, rwy, _ = _euler_yxz(get_rot("RightHand"))
    _, lwy, _ = _euler_yxz(get_rot("LeftHand"))
    q[:, 12] = rwy
    q[:, 17] = lwy

    # Right & Left Legs (already hanging down along -Z_m in CMU T-pose!)
    R_rhip = get_rot("RHipJoint") @ get_rot("RightUpLeg")
    q[:, 18], q[:, 19], q[:, 20] = _euler_yxz(R_rhip)
    R_rknee = get_rot("RightLeg")
    q[:, 21] = np.arccos(np.clip((np.trace(R_rknee, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0))
    R_rank = get_rot("RightFoot")
    ray, rax, _ = _euler_yxz(R_rank)
    q[:, 22], q[:, 23] = ray, rax
    rty, _, _ = _euler_yxz(get_rot("RightToeBase"))
    q[:, 24] = rty

    R_lhip = get_rot("LHipJoint") @ get_rot("LeftUpLeg")
    q[:, 25], q[:, 26], q[:, 27] = _euler_yxz(R_lhip)
    R_lknee = get_rot("LeftLeg")
    q[:, 28] = np.arccos(np.clip((np.trace(R_lknee, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0))
    R_lank = get_rot("LeftFoot")
    lay, lax, _ = _euler_yxz(R_lank)
    q[:, 29], q[:, 30] = lay, lax
    lty, _, _ = _euler_yxz(get_rot("LeftToeBase"))
    q[:, 31] = lty

    # Clamp to exact v4 anatomical joint limits and smooth lightly (3-tap) to remove mocap marker noise
    q = np.clip(q, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
    if N >= 5:
        q[1:-1] = 0.25 * q[:-2] + 0.50 * q[1:-1] + 0.25 * q[2:]
    qd = np.gradient(q, target_dt, axis=0) * 0.1

    states = np.concatenate([
        pos_mj[:, 2:3],
        proj_g,
        linvel_loc,
        angvel_loc,
        q,
        qd,
    ], axis=1).astype(np.float32)

    # Filter any non-finite or extreme velocity spikes
    valid = np.all(np.isfinite(states), axis=1) & (np.linalg.norm(linvel_loc, axis=1) < 9.0)
    s_t, s_tp1, seq5 = [], [], []
    poses = states[:, AMP_POSE_IDX]  # (N, 35)
    for i in range(N - 1):
        if valid[i] and valid[i + 1]:
            s_t.append(states[i])
            s_tp1.append(states[i + 1])
        if i >= 16 and bool(np.all(valid[i - 16 : i + 1])):
            seq5.append(np.concatenate([poses[i - 16], poses[i - 12], poses[i - 8], poses[i - 4], poses[i]]))
    if not s_t:
        return (
            np.zeros((0, 74), dtype=np.float32),
            np.zeros((0, 74), dtype=np.float32),
            np.zeros((0, 5 * len(AMP_POSE_IDX)), dtype=np.float32),
        )
    seq5_arr = np.asarray(seq5, dtype=np.float32) if seq5 else np.zeros((0, 5 * len(AMP_POSE_IDX)), dtype=np.float32)
    return np.asarray(s_t, dtype=np.float32), np.asarray(s_tp1, dtype=np.float32), seq5_arr


def main() -> None:
    root = Path(__file__).resolve().parent / "mocap"
    bvh_root = root / "bvh"
    out_dir = root / "amp_datasets"
    out_dir.mkdir(parents=True, exist_ok=True)

    groups = {
        "locomotion": sorted((bvh_root / "locomotion").glob("*.bvh")),
        "baserunning": sorted((bvh_root / "baserunning").glob("*.bvh")),
        "pitching": [bvh_root / "baseball" / "124_01.bvh", bvh_root / "baseball" / "124_02.bvh"],
        "batting": [bvh_root / "baseball" / "124_07.bvh", bvh_root / "baseball" / "124_08.bvh"],
        "fielding": sorted((bvh_root / "locomotion").glob("*.bvh")) + [
            bvh_root / "baseball" / "124_01.bvh",
            bvh_root / "baseball" / "124_11.bvh",
            bvh_root / "baseball" / "124_12.bvh",
        ],
    }

    for name, files in groups.items():
        all_st, all_stp1, all_seq5 = [], [], []
        for f in files:
            if not f.exists():
                continue
            st, stp1, sq5 = retarget_bvh_to_amp(f)
            if len(st) > 0:
                all_st.append(st)
                all_stp1.append(stp1)
            if len(sq5) > 0:
                all_seq5.append(sq5)
        s_t = np.concatenate(all_st, axis=0)
        s_tp1 = np.concatenate(all_stp1, axis=0)
        seq5 = np.concatenate(all_seq5, axis=0)
        out_path = out_dir / f"amp_{name}.npz"
        np.savez_compressed(out_path, s_t=s_t, s_tp1=s_tp1, seq5=seq5)
        xfactor_deg = np.degrees(np.abs(s_t[:, 10 + 0] - s_t[:, 10 + 3]))
        spd = np.hypot(s_t[:, 4], s_t[:, 5])
        print(
            f"  [AMP {name:<12s}] seq5={len(seq5):6d} ({len(seq5)*0.01:5.1f}s) | "
            f"pz=[{s_t[:,0].min():.2f}..{s_t[:,0].max():.2f}]m | "
            f"spd_mean={spd.mean():.2f}m/s (max={spd.max():.2f}) | "
            f"xfactor_p95={np.percentile(xfactor_deg, 95):.1f}deg -> {out_path.name}"
        )


if __name__ == "__main__":
    main()
