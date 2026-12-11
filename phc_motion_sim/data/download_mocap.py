"""Download curated high-quality Sports, Dance, and Locomotion CMU BVH clips
for pure-physics DeepMimic/PHC motion imitation in phc_motion_sim.

Source: https://github.com/una-dinosauria/cmu-mocap (CMU Graphics Lab Mocap DB)
"""

from __future__ import annotations

from pathlib import Path
import urllib.request

BASE_URL = "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data"

# Verified high-calibration CMU subjects across locomotion, baseball/sports, and dance:
CLIPS: dict[str, list[tuple[str, str, str]]] = {
    "locomotion": [
        ("007", "07_01", "natural_walk_1"),
        ("007", "07_02", "natural_walk_2"),
        ("008", "08_01", "brisk_walk"),
        ("009", "09_01", "athletic_run_1"),
        ("009", "09_02", "athletic_run_2"),
        ("143", "143_01", "sprint"),
        ("143", "143_02", "run_to_stop"),
        ("143", "143_04", "run_figure8"),
    ],
    "sports": [
        ("124", "124_01", "baseball_pitch_1"),
        ("124", "124_02", "baseball_pitch_2"),
        ("124", "124_07", "baseball_swing"),
        ("124", "124_12", "underhand_toss"),
        ("124", "124_13", "fast_pitch"),
        ("083", "83_01",  "lateral_sidestep_r"),
        ("083", "83_19",  "lateral_sidestep_l"),
    ],
    "dance": [
        ("005", "05_02", "dance_ballet_1"),
        ("005", "05_06", "dance_ballet_turn"),
        ("060", "60_01", "dance_salsa_1"),
        ("060", "60_02", "dance_salsa_2"),
        ("061", "61_01", "dance_salsa_3"),
        ("093", "93_01", "dance_modern_1"),
        ("093", "93_02", "dance_modern_2"),
    ],
}


def main() -> None:
    out_root = Path(__file__).resolve().parent / "bvh"
    out_root.mkdir(parents=True, exist_ok=True)
    # Reuse already-downloaded BVH files from baseball_physics_sim when present
    existing_root = Path(__file__).resolve().parent.parent.parent / "baseball_physics_sim" / "data" / "mocap" / "bvh"
    existing_map = {p.name: p for p in existing_root.rglob("*.bvh")} if existing_root.exists() else {}

    ok, fail = 0, 0
    for cat, items in CLIPS.items():
        cat_dir = out_root / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        for subj, name, label in items:
            dst = cat_dir / f"{name}_{label}.bvh"
            if dst.exists() and dst.stat().st_size > 1000:
                ok += 1
                continue
            src_local = existing_map.get(f"{name}.bvh")
            if src_local is not None and src_local.stat().st_size > 1000:
                dst.write_bytes(src_local.read_bytes())
                ok += 1
                print(f"  [LOCAL] {cat}/{dst.name} ({dst.stat().st_size // 1024} KB)")
                continue
            url = f"{BASE_URL}/{subj}/{name}.bvh"
            try:
                urllib.request.urlretrieve(url, dst)
                head = dst.read_text(encoding="utf-8", errors="ignore")[:32]
                if "HIERARCHY" not in head:
                    dst.unlink(missing_ok=True)
                    raise ValueError(f"Bad header: {head!r}")
                ok += 1
                print(f"  [DL]    {cat}/{dst.name} ({dst.stat().st_size // 1024} KB)")
            except Exception as e:
                fail += 1
                print(f"  [FAIL]  {url}: {e}")
    print(f"Ready: {ok} curated Sports/Dance/Locomotion BVH clips ({fail} failed).")


if __name__ == "__main__":
    main()
