"""12-Hour Autonomous Training Campaign for PHYSHUMAN:
  Phase 1: GPU Warp IDLE_LOOK_AROUND + WANDER_SLOW (train_idle_gpu.py, ~16M steps)
  Phase 2: 11.7-Hour Alternating GPU+CPU Improvement Loop (run_local_autonomous_loop.py)
           for Track B (Walk/Jog/Run/Turn AMP) & Track A (Pure-Physics Get-Up).
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

TRAIN_DIR = Path(__file__).resolve().parent
CKPT_DIR = TRAIN_DIR / "checkpoints"
STATE_JSON = TRAIN_DIR / "autonomous_run_state.json"
LOG_MD = TRAIN_DIR.parents[1] / "docs" / "AUTONOMOUS_RUN_LOG.md"
PY = sys.executable


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG_MD.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    t_start = time.perf_counter()
    budget_hours = 12.0
    log("=== 12-HOUR PHYSHUMAN AUTONOMOUS TRAINING CAMPAIGN STARTED ===")

    # Reset stale circuit breakers so both GPU & CPU tracks run fresh with full headroom
    if STATE_JSON.exists():
        st = json.loads(STATE_JSON.read_text(encoding="utf-8"))
    else:
        st = {}
    st["a0_fails"] = 0
    st["b0_gpu_fails"] = 0
    st["amp_stalls"] = 0
    st["getup_stalls"] = 0
    st["gpu_turn"] = "amp"
    STATE_JSON.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
    log("Circuit breakers reset (a0_fails=0, b0_gpu_fails=0, amp_stalls=0, getup_stalls=0).")

    # Phase 1: Dedicated IDLE_LOOK_AROUND + WANDER_SLOW GPU policy training
    idle_out = CKPT_DIR / "idle_look_around"
    init_amp = CKPT_DIR / "amp_auto_r84_eq" / "amp_policy.bin"
    log(f"Phase 1: Launching train_idle_gpu.py (16M steps from {init_amp.parent.name})...")
    rc = subprocess.call([
        PY, str(TRAIN_DIR / "train_idle_gpu.py"),
        "--init-bin", str(init_amp),
        "--out-dir", str(idle_out),
        "--nworld", "2048",
        "--total-steps", "50000000",
        "--lr", "2.5e-4",
    ])
    log(f"Phase 1 finished (rc={rc}, elapsed={(time.perf_counter()-t_start)/60:.1f} min).")

    # Phase 2: Remaining time in run_local_autonomous_loop.py (GPU+CPU Track A & Track B)
    elapsed_h = (time.perf_counter() - t_start) / 3600.0
    rem_h = max(0.5, budget_hours - elapsed_h)
    log(f"Phase 2: Launching run_local_autonomous_loop.py --max-hours {rem_h:.2f}...")
    rc2 = subprocess.call([
        PY, str(TRAIN_DIR / "run_local_autonomous_loop.py"),
        "--max-hours", f"{rem_h:.2f}",
    ])
    log(f"Phase 2 finished (rc={rc2}, total_elapsed={(time.perf_counter()-t_start)/3600:.2f} h).")
    log("=== 12-HOUR PHYSHUMAN AUTONOMOUS TRAINING CAMPAIGN COMPLETE ===")


if __name__ == "__main__":
    main()
