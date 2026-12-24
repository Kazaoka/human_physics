"""Download curated CMU BVH forward-jump, high-jump, and run-leap clips
and retarget them into standalone `data/jump_clips.bin` (magic 'PHC1')
without modifying `data/phc_clips.bin`.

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

JUMP_CLIPS: list[tuple[str, str, str]] = [
    ("016", "16_01", "jump_1"),
    ("016", "16_02", "jump_2"),
    ("016", "16_03", "high_jump_1"),
    ("016", "16_04", "high_jump_2"),
    ("016", "16_05", "forward_jump_1"),
    ("016", "16_06", "forward_jump_2"),
    ("016", "16_07", "forward_jump_3"),
    ("016", "16_09", "forward_jump_4"),
    ("016", "16_10", "forward_jump_5"),
    ("013", "13_11", "forward_jump_13"),
    ("049", "49_04", "run_leap_1"),
    ("049", "49_05", "run_leap_2"),
    ("118", "118_01", "jump_118_1"),
    ("118", "118_02", "jump_118_2"),
]


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    root = data_dir.parent
    jump_dir = data_dir / "bvh" / "jump"
    jump_dir.mkdir(parents=True, exist_ok=True)

    ok_files: list[Path] = []
    for subj, name, label in JUMP_CLIPS:
        dst = jump_dir / f"{name}_{label}.bvh"
        if not (dst.exists() and dst.stat().st_size > 1000):
            url = f"{BASE_URL}/{subj}/{name}.bvh"
            try:
                urllib.request.urlretrieve(url, dst)
                head = dst.read_text(encoding="utf-8", errors="ignore")[:32]
                if "HIERARCHY" not in head:
                    dst.unlink(missing_ok=True)
                    raise ValueError(f"Bad header: {head!r}")
                print(f"  [DL] {dst.name} ({dst.stat().st_size // 1024} KB)")
            except Exception as e:
                print(f"  [FAIL] {url}: {e}")
                continue
        else:
            print(f"  [HAVE] {dst.name} ({dst.stat().st_size // 1024} KB)")
        ok_files.append(dst)

    xml_path = root / "models" / "phc_humanoid.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    site_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in R.KEYPOINT_SITES]
    jnt_limits = np.array([model.jnt_range[j + 1] for j in range(33)], dtype=np.float64)

    r_idx = R.KEYPOINT_SITES.index("r_foot_site") * 3 + 2
    l_idx = R.KEYPOINT_SITES.index("l_foot_site") * 3 + 2

    clips = []
    meta = []
    for bf in sorted(ok_files):
        c = R.retarget_clip(bf, model, data, site_ids, jnt_limits)
        if c is None:
            print(f"  [SKIP] {bf.name}: too short")
            continue
        pz = c["qpos"][:, 2]
        rfz = c["kpts"][:, r_idx]
        lfz = c["kpts"][:, l_idx]
        air_z = np.minimum(rfz, lfz)
        air_frames = int((air_z > 0.12).sum())
        fwd_disp = float(np.linalg.norm(c["qpos"][-1, :2] - c["qpos"][0, :2]))
        spd_max = float(np.linalg.norm(c["qvel"][:, 0:2], axis=1).max())
        # Measure peak vertical velocity & flight apex
        vz_max = float(c["qvel"][:, 2].max())
        min_fz_max = float(air_z.max())
        print(
            f"  [CLIP {len(clips):2d}] {c['name']:<24s} | N={c['num_frames']:3d} ({c['num_frames']*0.02:4.1f}s) | "
            f"pz=[{pz.min():.2f}..{pz.max():.2f}] | both_air_max={min_fz_max:.2f}m ({air_frames:2d}f) | "
            f"disp={fwd_disp:.2f}m | v_max={spd_max:.2f} | vz_max={vz_max:.2f}"
        )
        clips.append(c)
        meta.append({
            "id": len(clips) - 1,
            "name": c["name"],
            "num_frames": c["num_frames"],
            "seconds": round(c["num_frames"] * 0.02, 2),
            "pz_min": round(float(pz.min()), 3),
            "pz_max": round(float(pz.max()), 3),
            "both_air_max": round(min_fz_max, 3),
            "air_frames": air_frames,
            "disp": round(fwd_disp, 3),
            "v_max": round(spd_max, 3),
            "vz_max": round(vz_max, 3),
        })

    out_bin = data_dir / "jump_clips.bin"
    with out_bin.open("wb") as f:
        f.write(b"PHC1")
        f.write(struct.pack("<IIII", len(clips), 40, 39, len(R.KEYPOINT_SITES) * 3))
        for c in clips:
            f.write(struct.pack("<If", c["num_frames"], float(c["dt"])))
            f.write(c["qpos"].tobytes())
            f.write(c["qvel"].tobytes())
            f.write(c["kpts"].tobytes())
    (data_dir / "jump_clips_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported {len(clips)} jump clips ({out_bin.stat().st_size / 1024:.1f} KB) -> {out_bin}")


if __name__ == "__main__":
    main()
