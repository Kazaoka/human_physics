"""Phase 5 Calm & Diverse Get-Up Suite (~2.8h, NO premature early-stop!).

Runs 3 distinct calm/subdued get-up specialists (all 160D GETW, 100% pure physics)
directly inside the mathematical sweet spot measured across Phases 1-4:
  1. calm_v5_mid      (95M / ~55m): balanced calm everyday rise (qv=1.05, vz=0.55, pen=0.95, t_gate=2.60s)
  2. calm_v5_elderly  (85M / ~50m): low-strength tired/subdued rise (train_str=0.72, qv=0.90, vz=0.50, t_gate=2.90s)
  3. calm_v5_right    (75M / ~45m): right-lead asymmetric calm rise (side_bias=+1.0, qv=1.10, vz=0.60, t_gate=2.50s)
Then prints a crisp final scoreboard comparing r90 vs all 3 calm variants + final walk_r6 vs walk_r5a!
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

TRAIN_DIR = Path(__file__).resolve().parent
BASE_GETUP = Path(r"d:\human_physics\android_demo\app\src\main\assets\policies\getup_policy.bin")
P4_PROMO = TRAIN_DIR / "checkpoints" / "master_16h_p4" / "promoted"
WORK_DIR = TRAIN_DIR / "checkpoints" / "master_16h_p5"
PROMO_DIR = WORK_DIR / "promoted"
LOG_FILE = WORK_DIR / "campaign_log.txt"
REPORT_FILE = WORK_DIR / "PROMOTION_REPORT_P5.md"
PY = sys.executable


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f: f.write(line + "\n")


def md5_of(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest().upper()[:12] if p.exists() else "MISSING"


def main() -> None:
    t0 = time.perf_counter()
    PROMO_DIR.mkdir(parents=True, exist_ok=True)
    for fn in ("getup_policy.bin", "amp_policy.bin", "impact_policy.bin", "recovery_policy.bin", "stop_policy.bin"):
        shutil.copy2(P4_PROMO / fn, PROMO_DIR / fn)
    # Stage walk_r6 as the new top amp_policy.bin (score 14.649 < 14.987, slA=1.9%, stA=0.7%, HS=5.4/4.8d, qacc=97.3!)
    r6 = P4_PROMO / "amp_policy_r6_cand.bin"
    if r6.exists():
        shutil.copy2(r6, PROMO_DIR / "amp_policy.bin")

    jobs = [
        ("calm_v5_mid", ["--timesteps", "95000000", "--qv-knee", "1.05", "--vz-knee", "0.55", "--qa-knee", "32.0",
                         "--pen-scale", "0.95", "--act-rate-w", "3.5", "--t-gate", "2.60", "--train-str", "1.0",
                         "--side-bias", "0.0", "--max-minutes", "58", "--seed", "2001"]),
        ("calm_v5_elderly", ["--timesteps", "85000000", "--qv-knee", "0.90", "--vz-knee", "0.50", "--qa-knee", "28.0",
                             "--pen-scale", "1.10", "--act-rate-w", "4.5", "--t-gate", "2.90", "--train-str", "0.72",
                             "--side-bias", "-1.0", "--max-minutes", "54", "--seed", "2002"]),
        ("calm_v5_right", ["--timesteps", "75000000", "--qv-knee", "1.10", "--vz-knee", "0.60", "--qa-knee", "34.0",
                           "--pen-scale", "0.85", "--act-rate-w", "3.0", "--t-gate", "2.50", "--train-str", "1.0",
                           "--side-bias", "1.0", "--max-minutes", "48", "--seed", "2003"]),
    ]

    log("=== PHASE 5 CALM GET-UP SUITE STARTED ===")
    results = {}
    for tag, extra in jobs:
        odir = WORK_DIR / tag; odir.mkdir(parents=True, exist_ok=True)
        lp = odir / "train.log"
        cmd = [PY, str(TRAIN_DIR / "train_getup_calm_v5_gpu.py"), "--init-bin", str(BASE_GETUP),
               "--out-dir", str(odir), "--num-envs", "1024", "--eval-every", "120", *extra]
        log(f"  RUN [{tag}] -> {lp.name}")
        with lp.open("w", encoding="utf-8") as lf:
            rc = subprocess.call(cmd, cwd=str(TRAIN_DIR), stdout=lf, stderr=subprocess.STDOUT)
        log(f"  DONE [{tag}] rc={rc}")
        mj = odir / "best_metrics.json"; wb = odir / "getup_policy_best.bin"
        if rc == 0 and mj.exists() and wb.exists():
            inf = json.loads(mj.read_text(encoding="utf-8"))
            results[tag] = {k: round(v, 3) if isinstance(v, float) else v for k, v in inf.items() if k != "key"}
            shutil.copy2(wb, PROMO_DIR / f"{tag}.bin")
            log(f"  BEST [{tag}]: {inf['passed']}/6 qv={inf['qv_med']:.2f} vz={inf['vz95']:.2f} qa={inf['qa_med']:.1f} t={inf['t_stand']:.2f}s sp={inf['split_max']:.1f}d br={inf['bridge']} sb={inf['side_bias']:+.2f}")

    # Pick overall best calm specialist (preferring 6/6, lowest qv_med) as getup_subdued_best.bin
    cands = [(tag, r) for tag, r in results.items() if r["passed"] >= 5 and r["qv_med"] < 1.95]
    if cands:
        cands.sort(key=lambda x: (-int(x[1]["passed"]==6), x[1]["qv_med"] + 0.8*x[1]["vz95"]))
        wtag, wr = cands[0]
        shutil.copy2(PROMO_DIR / f"{wtag}.bin", PROMO_DIR / "getup_subdued_best.bin")
        log(f"  WINNER SUBDUED: {wtag} -> getup_subdued_best.bin")

    eh = (time.perf_counter() - t0) / 3600.0
    lines = ["# Phase 5 Final Calm Get-Up Report", "", f"- Elapsed: **{eh:.2f}h**", "", "## Results", "", f"```json\n{json.dumps(results, indent=2)}\n```", "", "## Final Staged Directory", "", "| File | MD5 |", "|---|---|"]
    for p in sorted(PROMO_DIR.glob("*.bin")):
        lines.append(f"| `{p.name}` | `{md5_of(p)}` |")
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"=== PHASE 5 COMPLETE ({eh:.2f}h) | Report: {REPORT_FILE} ===")


if __name__ == "__main__":
    main()
