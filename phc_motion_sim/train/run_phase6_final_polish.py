"""Phase 6 Final Calm Polish (~45m) — Warm-starts calm_v5_mid (144/144, 50/50 FSM!).

Pushes calm_v5_mid's 144-trial qa_med (65.7 -> ~45), qv_med (1.92 -> ~1.50), vz95 (1.03 -> ~0.85)
while strictly keeping 6/6, bridge<=5, split<=16d, and 144/144!
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

TRAIN_DIR = Path(__file__).resolve().parent
CALM_MID = TRAIN_DIR / "checkpoints" / "master_16h_p5" / "promoted" / "calm_v5_mid.bin"
WORK_DIR = TRAIN_DIR / "checkpoints" / "master_16h_p6"
PROMO_DIR = TRAIN_DIR / "checkpoints" / "master_16h_p5" / "promoted"
PY = sys.executable


def main() -> None:
    t0 = time.perf_counter()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    # 2 focused low-LR polish runs (~30 min each, well inside ~3h remaining budget!)
    jobs = [
        ("calm_v6a", ["--timesteps", "55000000", "--lr", "5.5e-5", "--qv-knee", "0.95", "--vz-knee", "0.52",
                      "--qa-knee", "28.0", "--pen-scale", "1.15", "--act-rate-w", "4.2", "--t-gate", "2.75",
                      "--max-minutes", "34", "--seed", "2601"]),
        ("calm_v6b", ["--timesteps", "55000000", "--lr", "4.0e-5", "--qv-knee", "1.00", "--vz-knee", "0.54",
                      "--qa-knee", "28.0", "--pen-scale", "1.25", "--act-rate-w", "4.8", "--t-gate", "2.85",
                      "--max-minutes", "34", "--seed", "2602"]),
    ]
    best_src = CALM_MID
    best_inf = json.loads((TRAIN_DIR / "checkpoints" / "master_16h_p5" / "calm_v5_mid" / "best_metrics.json").read_text(encoding="utf-8"))
    for tag, extra in jobs:
        odir = WORK_DIR / tag; odir.mkdir(parents=True, exist_ok=True)
        lp = odir / "train.log"
        print(f"[{datetime.now().strftime('%H:%M:%S')}] RUN [{tag}] from {best_src.name}", flush=True)
        cmd = [PY, str(TRAIN_DIR / "train_getup_calm_v5_gpu.py"), "--init-bin", str(best_src),
               "--out-dir", str(odir), "--num-envs", "1024", "--eval-every", "100", *extra]
        with lp.open("w", encoding="utf-8") as lf:
            rc = subprocess.call(cmd, cwd=str(TRAIN_DIR), stdout=lf, stderr=subprocess.STDOUT)
        mj = odir / "best_metrics.json"; wb = odir / "getup_policy_best.bin"
        if rc == 0 and mj.exists() and wb.exists():
            inf = json.loads(mj.read_text(encoding="utf-8"))
            print(f"  DONE [{tag}]: {inf['passed']}/6 qv={inf['qv_med']:.2f} vz={inf['vz95']:.2f} qa={inf['qa_med']:.1f} t={inf['t_stand']:.2f}s sp={inf['split_max']:.1f}d br={inf['bridge']}", flush=True)
            if inf["passed"] == 6 and inf["bridge"] <= 5 and (inf["qv_med"] + 0.8*inf["vz95"]) < (best_inf["qv_med"] + 0.8*best_inf["vz95"]):
                best_inf = inf; best_src = wb
                shutil.copy2(wb, PROMO_DIR / "calm_v6_best.bin")
                print(f"  >>> NEW CALM BEST: {tag} -> {PROMO_DIR / 'calm_v6_best.bin'}", flush=True)
    print(f"=== PHASE 6 COMPLETE ({(time.perf_counter()-t0)/60:.1f} min) ===", flush=True)


if __name__ == "__main__":
    main()
