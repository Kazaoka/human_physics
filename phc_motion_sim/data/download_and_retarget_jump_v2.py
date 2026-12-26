"""Download diverse CMU BVH jump clips (standing vertical, high tuck, broad/long,
running hurdle/leap, and jump-twist/spin) and retarget them into standalone
`data/jump_clips_v2.bin` (magic 'PHC1') WITHOUT modifying `phc_clips.bin` or `jump_clips.bin`.

Source: https://github.com/una-dinosauria/cmu-mocap (CMU Graphics Lab Mocap DB)
"""
from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import urllib.request

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retarget_phc as R

BASE_URL = "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data"

JUMP_CLIPS_V2: list[tuple[str, str, str]] = [
    # Existing core vertical, high, broad, run-leap (subject 16, 13, 49, 118)
    ("016", "16_01", "vert_jump_1"),
    ("016", "16_02", "vert_jump_2"),
    ("016", "16_03", "high_jump_1"),
    ("016", "16_04", "high_jump_2"),
    ("016", "16_05", "broad_jump_1"),
    ("016", "16_06", "broad_jump_2"),
    ("016", "16_07", "broad_jump_3"),
    ("016", "16_09", "broad_jump_4"),
    ("016", "16_10", "broad_jump_5"),
    ("013", "13_10", "reach_jump_13"),
    ("013", "13_11", "broad_jump_13"),
    ("049", "49_02", "hop_bounce_1"),
    ("049", "49_03", "hop_bounce_2"),
    ("049", "49_04", "run_leap_1"),
    ("049", "49_05", "run_leap_2"),
    ("118", "118_01", "jump_118_01"),
    ("118", "118_02", "jump_118_02"),
    ("118", "118_03", "jump_118_03"),
    ("118", "118_04", "jump_118_04"),
    ("118", "118_05", "jump_118_05"),
    ("118", "118_06", "jump_118_06"),
    ("118", "118_07", "jump_118_07"),
    ("118", "118_08", "jump_118_08"),
    ("118", "118_09", "jump_118_09"),
    ("118", "118_10", "jump_118_10"),
    # Twist / spin jumps (Subject 85!)
    ("085", "85_01", "jump_twist_1"),
    ("085", "85_02", "jump_twist_2"),
]


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    root = data_dir.parent
    jump_dir = data_dir / "bvh" / "jump"
    jump_dir.mkdir(parents=True, exist_ok=True)

    ok_files: list[tuple[str, Path]] = []
    for subj, name, label in JUMP_CLIPS_V2:
        dst = jump_dir / f"{name}_{label}.bvh"
        # Reuse existing file with same prefix if already downloaded under legacy name
        legacy = list(jump_dir.glob(f"{name}_*.bvh"))
        if legacy and legacy[0].stat().st_size > 1000:
            ok_files.append((label, legacy[0]))
            continue
        url = f"{BASE_URL}/{subj}/{name}.bvh"
        try:
            urllib.request.urlretrieve(url, dst)
            head = dst.read_text(encoding="utf-8", errors="ignore")[:32]
            if "HIERARCHY" not in head:
                dst.unlink(missing_ok=True)
                raise ValueError(f"Bad header: {head!r}")
            print(f"  [DL] {dst.name} ({dst.stat().st_size // 1024} KB)", flush=True)
            ok_files.append((label, dst))
        except Exception as e:
            print(f"  [FAIL] {url}: {e}", flush=True)

    xml_path = root / "models" / "phc_humanoid.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    site_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in R.KEYPOINT_SITES]
    jnt_limits = np.array([model.jnt_range[j + 1] for j in range(33)], dtype=np.float64)

    r_idx = R.KEYPOINT_SITES.index("r_foot_site") * 3 + 2
    l_idx = R.KEYPOINT_SITES.index("l_foot_site") * 3 + 2

    clips = []
    meta = []
    for label, bf in ok_files:
        c = R.retarget_clip(bf, model, data, site_ids, jnt_limits)
        if c is None:
            print(f"  [SKIP] {bf.name}: too short", flush=True)
            continue
        qp, qv, kp = c["qpos"], c["qvel"], c["kpts"]
        pz = qp[:, 2]
        rfz, lfz = kp[:, r_idx], kp[:, l_idx]
        air_z = np.minimum(rfz, lfz)
        air_frames = int((air_z > 0.12).sum())
        if air_frames < 5:
            print(f"  [SKIP] {bf.name}: air_frames={air_frames}", flush=True)
            continue
        fwd_disp = float(np.linalg.norm(qp[-1, :2] - qp[0, :2]))
        spd_max = float(np.linalg.norm(qv[:, 0:2], axis=1).max())
        vz_max = float(qv[:, 2].max())
        min_fz_max = float(air_z.max())
        yaws = np.unwrap(np.arctan2(2 * (qp[:, 3] * qp[:, 6] + qp[:, 4] * qp[:, 5]),
                                    1 - 2 * (qp[:, 5] ** 2 + qp[:, 6] ** 2)))
        yaw_span = float(np.degrees(yaws.max() - yaws.min()))
        # Classify dominant style cleanly
        if yaw_span >= 120.0:
            style = "SPIN"
        elif spd_max >= 2.8 and fwd_disp >= 2.8:
            style = "HURDLE"
        elif min_fz_max >= 0.48 and fwd_disp < 1.2:
            style = "TUCK"
        elif fwd_disp >= 0.90:
            style = "BROAD"
        else:
            style = "VERTICAL"
        cid = len(clips)
        print(
            f"  [CLIP {cid:2d}] {label:<16s} | {style:<8s} | N={c['num_frames']:3d} | "
            f"pz=[{pz.min():.2f}..{pz.max():.2f}] clr={min_fz_max:.2f}m air={air_frames*20:3d}ms "
            f"disp={fwd_disp:.2f}m vmax={spd_max:.2f} yawSpan={yaw_span:.0f}d",
            flush=True,
        )
        clips.append(c)
        meta.append({
            "id": cid, "label": label, "file": bf.name, "style": style,
            "num_frames": int(c["num_frames"]), "both_air_max": round(min_fz_max, 3),
            "air_ms": air_frames * 20, "disp": round(fwd_disp, 3),
            "v_max": round(spd_max, 3), "vz_max": round(vz_max, 3),
            "yaw_span_deg": round(yaw_span, 1),
        })

    out_bin = data_dir / "jump_clips_v2.bin"
    with out_bin.open("wb") as f:
        f.write(b"PHC1")
        f.write(struct.pack("<IIII", len(clips), 40, 39, len(R.KEYPOINT_SITES) * 3))
        for c in clips:
            f.write(struct.pack("<If", c["num_frames"], float(c["dt"])))
            f.write(c["qpos"].tobytes())
            f.write(c["qvel"].tobytes())
            f.write(c["kpts"].tobytes())
    (data_dir / "jump_clips_v2_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported {len(clips)} diverse jump clips ({out_bin.stat().st_size / 1024:.1f} KB) -> {out_bin}", flush=True)


if __name__ == "__main__":
    main()
