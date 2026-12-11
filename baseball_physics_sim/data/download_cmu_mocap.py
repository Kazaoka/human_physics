"""Download curated Carnegie Mellon University (CMU) Motion Capture BVH clips
for AMP (Adversarial Motion Priors) training in baseball_physics_sim.

Source: https://github.com/una-dinosauria/cmu-mocap (CMU Graphics Lab Mocap DB)
License: Free for research & simulation use (http://mocap.cs.cmu.edu/faqs.php)
"""

from __future__ import annotations

from pathlib import Path
import urllib.request

BASE_URL = "https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master/data"

CURATED_CLIPS: dict[str, list[tuple[str, str]]] = {
    "locomotion": [
        ("002", "02_01"), ("002", "02_02"),
        ("007", "07_01"), ("007", "07_02"), ("007", "07_06"),
        ("008", "08_01"), ("008", "08_02"),
        ("009", "09_12"),
        ("016", "16_01"), ("016", "16_02"), ("016", "16_05"), ("016", "16_08"),
        ("016", "16_11"), ("016", "16_13"), ("016", "16_17"),
        ("016", "16_19"), ("016", "16_33"), ("016", "16_35"),
        ("016", "16_36"), ("016", "16_57"),
        ("049", "49_02"), ("049", "49_04"),
        # v10 Agility & Lateral Sidesteps (CMU Subject #83 & #143)
        ("083", "83_01"), ("083", "83_03"), ("083", "83_19"), ("083", "83_20"),
        ("143", "143_02"), ("143", "143_03"),
    ],
    "baserunning": [
        ("002", "02_03"),
        ("009", "09_01"), ("009", "09_02"), ("009", "09_03"),
        ("009", "09_04"), ("009", "09_05"), ("009", "09_06"),
        ("016", "16_37"), ("016", "16_39"), ("016", "16_50"),
        ("016", "16_51"), ("016", "16_53"), ("016", "16_55"),
        ("035", "35_17"), ("035", "35_18"), ("035", "35_19"),
        ("127", "127_06"), ("127", "127_07"),
        # v10 Sprint Start, Run-to-Stop, and Figure-8 Base-Rounding Curve (CMU Subject #143)
        ("143", "143_01"), ("143", "143_02"), ("143", "143_03"), ("143", "143_04"),
    ],
    "baseball": [
        ("124", "124_01"), ("124", "124_02"),
        ("124", "124_07"), ("124", "124_08"),
        ("124", "124_11"), ("124", "124_12"), ("124", "124_13"),
    ],
}


def main() -> None:
    out_root = Path(__file__).resolve().parent / "mocap" / "bvh"
    out_root.mkdir(parents=True, exist_ok=True)
    ok, fail = 0, 0
    for cat, clips in CURATED_CLIPS.items():
        cat_dir = out_root / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        for subj, name in clips:
            dst = cat_dir / f"{name}.bvh"
            if dst.exists() and dst.stat().st_size > 1000:
                ok += 1
                continue
            url = f"{BASE_URL}/{subj}/{name}.bvh"
            try:
                urllib.request.urlretrieve(url, dst)
                head = dst.read_text(encoding="utf-8", errors="ignore")[:32]
                if "HIERARCHY" not in head:
                    dst.unlink(missing_ok=True)
                    raise ValueError(f"Unexpected header: {head!r}")
                ok += 1
                print(f"  [OK] {cat}/{name}.bvh ({dst.stat().st_size // 1024} KB)")
            except Exception as e:
                fail += 1
                print(f"  [FAIL] {url}: {e}")
    print(f"Downloaded/verified {ok} CMU BVH clips ({fail} failed).")


if __name__ == "__main__":
    main()
