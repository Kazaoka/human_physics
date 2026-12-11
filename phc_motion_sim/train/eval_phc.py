"""Headless benchmark & 3D MuJoCo viewer for Pure-Physics PHC Motion Imitation.

Evaluates every clip from frame 0 to end under 100% pure MuJoCo physics (deterministic actor mean,
zero external root forces, zero animation playback), reporting:
  - Full-clip completion (surv / duration)
  - MPJPE (mm): Mean 3D error across all 10 keypoints
  - Head 3D error (mm) & Pelvis Yaw error (deg)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import time

import mujoco
import mujoco.viewer
import numpy as np


OBS_DIM = 304
ACT_DIM = 33
NQ = 40
NV = 39
NUM_KPTS = 10
HORIZON_STEPS = (1, 4, 10)
EE_IDX = (3, 5, 7, 9)
CONTROL_DT = 0.02
PHYSICS_SUBSTEPS = 4

KEYPOINT_SITES = [
    "head_site", "chest_site",
    "r_elbow_site", "r_hand_site",
    "l_elbow_site", "l_hand_site",
    "r_knee_site", "r_foot_site",
    "l_knee_site", "l_foot_site",
]

JOINT_KP = np.array([
    280, 340, 280, 240, 280, 240, 70, 70, 55,
    150, 150, 120, 120, 45, 150, 150, 120, 120, 45,
    400, 300, 210, 360, 250, 120, 50,
    400, 300, 210, 360, 250, 120, 50,
], dtype=np.float64)

JOINT_KD = np.array([
    24, 30, 24, 20, 24, 20, 6, 6, 5,
    12, 12, 10, 10, 4.0, 12, 12, 10, 10, 4.0,
    34, 26, 18, 30, 22, 11, 4.5,
    34, 26, 18, 30, 22, 11, 4.5,
], dtype=np.float64)

ACT_SCALE = np.array([
    1.0, 1.1, 0.75, 1.0, 0.95, 0.70, 1.3, 0.9, 0.75,
    2.8, 2.5, 2.0, 2.6, 1.3, 2.8, 2.5, 2.0, 2.6, 1.3,
    2.2, 1.1, 1.0, 2.6, 1.1, 0.65, 1.0,
    2.2, 1.1, 1.0, 2.6, 1.1, 0.65, 1.0,
], dtype=np.float64)


def load_phcw(path: Path) -> dict[str, np.ndarray]:
    buf = path.read_bytes()
    assert buf[:4] == b"PHCW", f"Invalid PHCW magic in {path}"
    obs_d, h1, h2, act_d = struct.unpack_from("<IIII", buf, 4)
    assert obs_d in (304, 307) and act_d == ACT_DIM
    arr = np.frombuffer(buf, dtype="<f4", offset=20)
    idx = 0

    def take(n: int) -> np.ndarray:
        nonlocal idx
        out = arr[idx : idx + n].copy()
        idx += n
        return out

    obs_mean = take(obs_d)
    obs_inv_std = take(obs_d)
    w0 = take(h1 * obs_d).reshape(h1, obs_d)
    b0 = take(h1)
    w1 = take(h2 * h1).reshape(h2, h1)
    b1 = take(h2)
    w2 = take(act_d * h2).reshape(act_d, h2)
    b2 = take(act_d)
    return dict(obs_dim=obs_d, obs_mean=obs_mean, obs_inv_std=obs_inv_std, w0=w0, b0=b0, w1=w1, b1=b1, w2=w2, b2=b2)


def infer_phcw(pol: dict[str, np.ndarray], obs: np.ndarray) -> np.ndarray:
    x = np.clip((obs - pol["obs_mean"]) * pol["obs_inv_std"], -10.0, 10.0)
    z1 = x @ pol["w0"].T + pol["b0"]
    h1 = z1 / (1.0 + np.exp(-np.clip(z1, -30.0, 30.0)))
    z2 = h1 @ pol["w1"].T + pol["b1"]
    h2 = z2 / (1.0 + np.exp(-np.clip(z2, -30.0, 30.0)))
    return (h2 @ pol["w2"].T + pol["b2"]).astype(np.float64)


def load_clips(bin_path: Path, meta_path: Path) -> list[dict]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    buf = bin_path.read_bytes()
    assert buf[:4] == b"PHC1"
    n_clips, nq, nv, kd = struct.unpack_from("<IIII", buf, 4)
    off = 20
    clips = []
    for i in range(n_clips):
        nf, dt = struct.unpack_from("<If", buf, off)
        off += 8
        qpos = np.frombuffer(buf, dtype="<f4", count=nf * nq, offset=off).reshape(nf, nq).copy()
        off += nf * nq * 4
        qvel = np.frombuffer(buf, dtype="<f4", count=nf * nv, offset=off).reshape(nf, nv).copy()
        off += nf * nv * 4
        kpts = np.frombuffer(buf, dtype="<f4", count=nf * kd, offset=off).reshape(nf, NUM_KPTS, 3).copy()
        off += nf * kd * 4
        clips.append({**meta[i], "dt": dt, "qpos": qpos, "qvel": qvel, "kpts": kpts})
    return clips


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def _heading(q: np.ndarray) -> tuple[float, float]:
    w, x, y, z = q
    fx = 1.0 - 2.0 * (y*y + z*z)
    fy = 2.0 * (x*y + w*z)
    n = float(np.hypot(fx, fy))
    return (fx / n, fy / n) if n > 1e-6 else (1.0, 0.0)


def _w2h(ch: float, sh: float, v: np.ndarray) -> np.ndarray:
    return np.array([ch * v[0] + sh * v[1], -sh * v[0] + ch * v[1], v[2]], dtype=np.float64)


def _rot6d_h(ch: float, sh: float, q: np.ndarray) -> np.ndarray:
    m = _quat_to_mat(q)
    c0 = _w2h(ch, sh, m[:, 0])
    c2 = _w2h(ch, sh, m[:, 2])
    return np.concatenate([c0, c2])


def _quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    qv = np.array([x, y, z], dtype=np.float64)
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def apply_morphology(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base: dict[str, np.ndarray],
    h_scale: float = 1.0,
    m_scale: float = 1.0,
    s_scale: float = 1.0,
) -> np.ndarray:
    model.body_pos[2:] = base["body_pos"][2:] * h_scale
    model.body_mass[1:] = base["body_mass"][1:] * m_scale
    model.body_inertia[1:] = base["body_inertia"][1:] * (m_scale * h_scale * h_scale)
    model.geom_pos[1:] = base["geom_pos"][1:] * h_scale
    model.geom_size[1:] = base["geom_size"][1:] * h_scale
    model.site_pos[:] = base["site_pos"] * h_scale
    pd_scale = float(np.sqrt(s_scale))
    model.actuator_gainprm[:, 0] = base["kp"] * pd_scale
    model.actuator_biasprm[:, 1] = -base["kp"] * pd_scale
    model.actuator_biasprm[:, 2] = -base["kv"] * pd_scale
    model.actuator_forcerange[:, 0] = -base["max_force"] * s_scale
    model.actuator_forcerange[:, 1] = base["max_force"] * s_scale
    mujoco.mj_setConst(model, data)
    return (base["max_force"] * s_scale).astype(np.float64).copy()


def build_obs(
    data: mujoco.MjData,
    site_ids: list[int],
    clip: dict,
    frame_idx: int,
    prev_act: np.ndarray,
    obs_dim: int = 307,
    h_scale: float = 1.0,
    m_scale: float = 1.0,
    s_scale: float = 1.0,
) -> np.ndarray:
    ppos = data.qpos[0:3]
    pquat = data.qpos[3:7]
    ch, sh = _heading(pquat)
    lv = _w2h(ch, sh, data.qvel[0:3])
    ww = _quat_rotate(pquat, data.qvel[3:6])
    av = _w2h(ch, sh, ww)
    kpts_h = np.concatenate([_w2h(ch, sh, data.site_xpos[sid] - ppos) for sid in site_ids])

    parts = [
        np.array([ppos[2]], dtype=np.float64),
        _rot6d_h(ch, sh, pquat),
        lv,
        av,
        data.qpos[7:40],
        data.qvel[6:39] * 0.1,
        kpts_h,
    ]
    nf = clip["num_frames"]
    for h in HORIZON_STEPS:
        tf = min(frame_idx + h, nf - 1)
        rq = clip["qpos"][tf].astype(np.float64)
        rk = clip["kpts"][tf].astype(np.float64)
        dr = _w2h(ch, sh, rq[0:3] * h_scale - ppos)
        dr = np.clip(dr, [-3.0, -3.0, -2.0], [3.0, 3.0, 2.0])
        r6 = _rot6d_h(ch, sh, rq[3:7])
        ees = np.concatenate([_w2h(ch, sh, (rk[ki] - rq[0:3]) * h_scale) for ki in EE_IDX])
        parts.extend([dr, r6, rq[7:40], ees])
    parts.append(prev_act)
    if obs_dim == 307:
        parts.append(np.array([h_scale - 1.0, m_scale - 1.0, s_scale - 1.0], dtype=np.float64))
    return np.concatenate(parts).astype(np.float32)


def run_clip(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_ids: list[int],
    gears: np.ndarray,
    pol: dict[str, np.ndarray],
    clip: dict,
    viewer=None,
    slowmo: float = 1.0,
    h_scale: float = 1.0,
    m_scale: float = 1.0,
    s_scale: float = 1.0,
) -> dict:
    mujoco.mj_resetData(model, data)
    data.qpos[0:3] = clip["qpos"][0, 0:3] * h_scale
    data.qpos[3:] = clip["qpos"][0, 3:]
    data.qvel[0:3] = clip["qvel"][0, 0:3] * h_scale
    data.qvel[3:] = clip["qvel"][0, 3:]
    mujoco.mj_forward(model, data)
    min_fz = min(float(data.site_xpos[site_ids[7]][2]), float(data.site_xpos[site_ids[9]][2]))
    if min_fz < 0.002:
        data.qpos[2] += (0.002 - min_fz)
        mujoco.mj_forward(model, data)

    prev_act = np.clip(data.qpos[7:40] / ACT_SCALE, -1.0, 1.0)
    filt_act = prev_act.copy()
    nf = clip["num_frames"]
    mpjpes, l_mpjpes, head_errs, yaw_errs, qacc_sq_list, sat_list = [], [], [], [], [], []
    fell = False
    obs_dim = int(pol.get("obs_dim", 304))

    for f in range(nf - 1):
        t0 = time.perf_counter()
        obs = build_obs(data, site_ids, clip, f, prev_act, obs_dim, h_scale, m_scale, s_scale)
        act = np.clip(infer_phcw(pol, obs), -1.0, 1.0)
        prev_act = act

        for _ in range(PHYSICS_SUBSTEPS):
            filt_act += 0.125 * (act - filt_act)
            data.ctrl[:] = filt_act * ACT_SCALE
            mujoco.mj_step(model, data)
            qacc_sq_list.append(float(np.mean(data.qacc[6:39] ** 2)))
            sat_list.append(float(np.mean(np.abs(data.actuator_force / np.maximum(gears, 1.0)) > 0.95)))

        rq = clip["qpos"][f + 1].astype(np.float64)
        rk = clip["kpts"][f + 1].astype(np.float64) * h_scale
        rpos = rq[0:3] * h_scale
        k_errs = [float(np.linalg.norm(data.site_xpos[sid] - rk[k])) for k, sid in enumerate(site_ids)]
        lk_errs = [
            float(np.linalg.norm((data.site_xpos[sid] - data.qpos[0:3]) - (rk[k] - rpos)))
            for k, sid in enumerate(site_ids)
        ]
        mpjpes.append(float(np.mean(k_errs)) * 1000.0)
        l_mpjpes.append(float(np.mean(lk_errs)) * 1000.0)
        head_errs.append(k_errs[0] * 1000.0)

        ch_s, sh_s = _heading(data.qpos[3:7])
        ch_r, sh_r = _heading(rq[3:7])
        yaw_diff = float(np.degrees(np.arccos(np.clip(ch_s * ch_r + sh_s * sh_r, -1.0, 1.0))))
        yaw_errs.append(yaw_diff)

        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.cam.lookat[:] = [float(data.qpos[0]), float(data.qpos[1]), 0.9 * h_scale]
            viewer.sync()
            dt = time.perf_counter() - t0
            wait = (CONTROL_DT / max(slowmo, 0.1)) - dt
            if wait > 0:
                time.sleep(wait)

        root_err = float(np.linalg.norm(data.qpos[0:3] - rpos))
        if root_err > 0.60 * h_scale or max(k_errs) > 0.75 * h_scale or (rpos[2] > 0.50 * h_scale and data.qpos[2] < 0.28 * h_scale):
            fell = True
            if viewer is None:
                break

    return {
        "completed": not fell,
        "frames": len(mpjpes),
        "total_frames": nf - 1,
        "mpjpe_mm": float(np.mean(mpjpes)) if mpjpes else 999.0,
        "l_mpjpe_mm": float(np.mean(l_mpjpes)) if l_mpjpes else 999.0,
        "head_mm": float(np.mean(head_errs)) if head_errs else 999.0,
        "yaw_deg": float(np.mean(yaw_errs)) if yaw_errs else 180.0,
        "qacc_rms": float(np.sqrt(np.mean(qacc_sq_list))) if qacc_sq_list else 999.0,
        "sat_pct": float(100.0 * np.mean(sat_list)) if sat_list else 100.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate or visualize Pure-Physics PHC Motion Imitation.")
    p.add_argument("--bin", type=Path, default=None)
    p.add_argument("--category", type=str, default="all", choices=["all", "locomotion", "sports", "dance"])
    p.add_argument("--clip", type=int, default=-1, help="Specific clip ID (-1 = all in category)")
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--loop", action="store_true")
    p.add_argument("--slowmo", type=float, default=1.0)
    p.add_argument("--height-scale", type=float, default=1.0)
    p.add_argument("--mass-scale", type=float, default=1.0)
    p.add_argument("--strength-scale", type=float, default=1.0)
    p.add_argument("--morph-suite", action="store_true", help="Benchmark across 5 diverse body/strength profiles")
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    pol_path = args.bin or (root / "train" / "checkpoints" / "phc_all21" / "phc_policy.bin")
    pol = load_phcw(pol_path)
    clips = load_clips(root / "data" / "phc_clips.bin", root / "data" / "phc_clips_meta.json")

    model = mujoco.MjModel.from_xml_path(str(root / "models" / "phc_humanoid.xml"))
    data = mujoco.MjData(model)
    site_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in KEYPOINT_SITES]
    base = {
        "body_pos": model.body_pos.copy(),
        "body_mass": model.body_mass.copy(),
        "body_inertia": model.body_inertia.copy(),
        "geom_pos": model.geom_pos.copy(),
        "geom_size": model.geom_size.copy(),
        "site_pos": model.site_pos.copy(),
        "kp": model.actuator_gainprm[:, 0].copy(),
        "kv": (-model.actuator_biasprm[:, 2]).copy(),
        "max_force": model.actuator_forcerange[:, 1].copy(),
    }
    gears = apply_morphology(model, data, base, args.height_scale, args.mass_scale, args.strength_scale)

    selected = [c for c in clips if (args.clip < 0 or c["id"] == args.clip) and (args.category == "all" or c["category"] == args.category)]

    if args.viewer:
        with mujoco.viewer.launch_passive(model, data) as v:
            v.cam.azimuth = 135.0; v.cam.elevation = -16.0; v.cam.distance = 3.6
            while v.is_running():
                for c in selected:
                    if not v.is_running():
                        break
                    print(f"Playing [{c['category']}] {c['name']} ({c['seconds']:.1f}s) [H={args.height_scale:.2f} M={args.mass_scale:.2f} S={args.strength_scale:.2f}]...", flush=True)
                    res = run_clip(model, data, site_ids, gears, pol, c, viewer=v, slowmo=args.slowmo,
                                   h_scale=args.height_scale, m_scale=args.mass_scale, s_scale=args.strength_scale)
                    print(f"  -> done={res['completed']} | gMPJPE={res['mpjpe_mm']:.1f}mm | lMPJPE={res['l_mpjpe_mm']:.1f}mm | yaw={res['yaw_deg']:.1f}deg")
                    if v.is_running():
                        time.sleep(0.6)
                if not args.loop:
                    break
        return

    if args.morph_suite:
        profiles = [
            ("Standard (1.78m, 74kg, 1.00x)", 1.00, 1.00, 1.00),
            ("Petite   (1.60m, 55kg, 0.80x)", 0.90, 0.75, 0.80),
            ("TallLean (1.96m, 78kg, 0.95x)", 1.10, 1.05, 0.95),
            ("HeavyPow (1.85m, 98kg, 1.25x)", 1.04, 1.32, 1.25),
            ("LowStr   (1.78m, 74kg, 0.75x)", 1.00, 1.00, 0.75),
        ]
        print(f"=== Multi-Body / Strength Generalization Suite ({pol_path.parent.name}) ===")
        for label, hs, ms, ss in profiles:
            g = apply_morphology(model, data, base, hs, ms, ss)
            ok = 0; gm, lm, yw = [], [], []
            for c in selected:
                r = run_clip(model, data, site_ids, g, pol, c, h_scale=hs, m_scale=ms, s_scale=ss)
                ok += int(r["completed"]); gm.append(r["mpjpe_mm"]); lm.append(r["l_mpjpe_mm"]); yw.append(r["yaw_deg"])
            print(f"  {label} | PASS={ok}/{len(selected)} | gMPJPE={np.mean(gm):5.1f}mm | lMPJPE={np.mean(lm):5.1f}mm | yaw={np.mean(yw):4.1f}deg")
        return

    print(f"=== Pure-Physics PHC Deterministic Evaluation ({pol_path.name}, H={args.height_scale:.2f} M={args.mass_scale:.2f} S={args.strength_scale:.2f}) ===")
    ok_cnt = 0
    all_mpjpe, all_lmpjpe, all_head, all_yaw, all_qacc, all_sat = [], [], [], [], [], []
    for c in selected:
        r = run_clip(model, data, site_ids, gears, pol, c, h_scale=args.height_scale, m_scale=args.mass_scale, s_scale=args.strength_scale)
        ok_cnt += int(r["completed"])
        all_mpjpe.append(r["mpjpe_mm"]); all_lmpjpe.append(r["l_mpjpe_mm"])
        all_head.append(r["head_mm"]); all_yaw.append(r["yaw_deg"])
        all_qacc.append(r["qacc_rms"]); all_sat.append(r["sat_pct"])
        flag = "PASS" if r["completed"] else "FALL"
        print(
            f"  [{c['id']:2d}] {c['category']:<10s} {c['name']:<26s} | {flag} ({r['frames']:3d}/{r['total_frames']:3d}) | "
            f"gMPJPE={r['mpjpe_mm']:5.1f}mm | lMPJPE={r['l_mpjpe_mm']:5.1f}mm | yaw={r['yaw_deg']:4.1f}deg | "
            f"qacc={r['qacc_rms']:5.1f} | sat={r['sat_pct']:4.1f}%"
        )
    print(
        f"--> Overall: {ok_cnt}/{len(selected)} clips completed | "
        f"gMPJPE={np.mean(all_mpjpe):.1f}mm | lMPJPE={np.mean(all_lmpjpe):.1f}mm | PelvisYaw={np.mean(all_yaw):.1f}deg | "
        f"qacc={np.mean(all_qacc):.1f} rad/s^2 | sat={np.mean(all_sat):.1f}%"
    )


if __name__ == "__main__":
    main()
