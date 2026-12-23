"""Phase 4 Finishing Campaign (~4.0h max) — Zero-Camping Subdued Get-Up Variants + Walk r6 CoT Polish!

We already have:
  - FSM 50/50 (0/50 falls!!), impact=24/24 (fh_arch=0.02s), recovery=32/32 (0.26s), stop=16/16 (0.53m)
  - walk_r5a: slA=0.6%, stA=0.7%, HS=4.9/7.3d, eq=0.0266, spE=0.156 m/s!
  - walk_r5b: slA=1.6%, stA=4.1%, HS=6.2/4.2d, eq=0.0261, CoT=13.87, qacc=105.4!

Phase 4 adds (~11:25 -> 15:25 JST, leaving 3h margin inside 17h!):
  1. getup_subdued_v4 (zero-camping calm specialist, qv_knee=1.00, vz_knee=0.55, calm CMU 0..5!)
  2. getup_subdued_left (zero-camping left-lead asymmetric variant, side_bias=-1.0!)
  3. getup_style_v4 (unified 160D style-conditioned s0 crisp + s1 subdued + side=-1/+1!)
  4. walk_r6 (gentle CoT/qacc polish from walk_r5a keeping slA<2%, stA<2%, HS=4..12d, spE<0.20!)
"""

from __future__ import annotations

import argparse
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
P3_PROMO = TRAIN_DIR / "checkpoints" / "master_16h_p3" / "promoted"
R5A_BIN = TRAIN_DIR / "checkpoints" / "master_16h_p3" / "walk_r5a" / "amp_policy_best.bin"
WORK_DIR = TRAIN_DIR / "checkpoints" / "master_16h_p4"
PROMO_DIR = WORK_DIR / "promoted"
LOG_FILE = WORK_DIR / "campaign_log.txt"
REPORT_FILE = WORK_DIR / "PROMOTION_REPORT_P4.md"
PY = sys.executable


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f: f.write(line + "\n")


def md5_of(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest().upper()[:12] if p.exists() else "MISSING"


def run_oom(cmd, tag, lp):
    lp.parent.mkdir(parents=True, exist_ok=True)
    for nw in ("1024", "512"):
        c = list(cmd)
        if "--num-envs" in c: c[c.index("--num-envs")+1] = nw
        if "--nworld" in c: c[c.index("--nworld")+1] = nw
        log(f"  RUN [{tag}] nw={nw} -> {lp.name}")
        with lp.open("a", encoding="utf-8") as lf:
            rc = subprocess.call(c, cwd=str(TRAIN_DIR), stdout=lf, stderr=subprocess.STDOUT)
        tail = lp.read_text(encoding="utf-8", errors="ignore")[-3000:]
        if rc == 0: log(f"  OK  [{tag}]"); return 0
        if "out of memory" in tail.lower() and nw == "1024": time.sleep(5); continue
        log(f"  FAIL [{tag}] rc={rc}"); return rc
    return 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-hours", type=float, default=4.0)
    args = ap.parse_args()
    t0 = time.perf_counter(); deadline = t0 + args.max_hours * 3600.0
    def rem(): return max(0.0, (deadline - time.perf_counter()) / 60.0)

    PROMO_DIR.mkdir(parents=True, exist_ok=True)
    for f in ("getup_policy.bin", "amp_policy.bin", "impact_policy.bin", "recovery_policy.bin", "stop_policy.bin"):
        shutil.copy2(P3_PROMO / f, PROMO_DIR / f)
    log(f"=== PHASE 4 CAMPAIGN STARTED (budget={args.max_hours:.2f}h) ===")
    summary = {}

    jobs = [
        ("getup_subdued_v4", [PY, str(TRAIN_DIR/"train_getup_v4_gpu.py"), "--mode", "subdued",
         "--init-bin", str(BASE_GETUP), "--out-dir", str(WORK_DIR/"getup_subdued_v4"),
         "--timesteps", "130000000", "--num-envs", "1024", "--lr", "1.0e-4",
         "--qv-knee", "1.00", "--vz-knee", "0.55", "--qa-knee", "30.0",
         "--max-minutes", "65", "--eval-every", "100", "--seed", "1001"], "getup_subdued_v4.bin"),
        ("getup_subdued_left", [PY, str(TRAIN_DIR/"train_getup_v4_gpu.py"), "--mode", "subdued",
         "--init-bin", str(BASE_GETUP), "--out-dir", str(WORK_DIR/"getup_subdued_left"),
         "--timesteps", "110000000", "--num-envs", "1024", "--lr", "1.0e-4",
         "--qv-knee", "1.05", "--vz-knee", "0.58", "--qa-knee", "32.0", "--side-bias", "-1.0",
         "--max-minutes", "55", "--eval-every", "100", "--seed", "1002"], "getup_subdued_left.bin"),
        ("getup_style_v4", [PY, str(TRAIN_DIR/"train_getup_v4_gpu.py"), "--mode", "style",
         "--init-bin", str(BASE_GETUP), "--out-dir", str(WORK_DIR/"getup_style_v4"),
         "--timesteps", "140000000", "--num-envs", "1024", "--lr", "1.1e-4",
         "--qv-knee", "0.95", "--vz-knee", "0.52", "--qa-knee", "28.0",
         "--max-minutes", "70", "--eval-every", "100", "--seed", "1003"], "getup_style_v4.bin"),
    ]
    for tag, cmd, out_name in jobs:
        if rem() < 15.0: break
        odir = WORK_DIR / tag
        if run_oom(cmd, tag, odir / "train.log") == 0 and (odir / "best_metrics.json").exists():
            inf = json.loads((odir / "best_metrics.json").read_text(encoding="utf-8"))
            summary[tag] = dict(
                e0_pass=inf["e0"]["passed"], e0_qv=round(inf["e0"]["qv_med"],2), e0_vz=round(inf["e0"]["vz95"],2), e0_qa=round(inf["e0"]["qa_med"],1), e0_t=round(inf["e0"]["t_stand"],2),
                e1_pass=inf["e1"]["passed"], e1_qv=round(inf["e1"]["qv_med"],2), e1_vz=round(inf["e1"]["vz95"],2), e1_qa=round(inf["e1"]["qa_med"],1), e1_t=round(inf["e1"]["t_stand"],2),
                e1_sp=round(inf["e1"]["split_max"],1), e1_br=inf["e1"]["bridge"], e1_yaw=round(inf["e1"]["yaw_err"],1),
                side=[round(inf["side_m1"],2), round(inf["side_p1"],2)],
            )
            shutil.copy2(odir / "getup_policy_best.bin", PROMO_DIR / out_name)
            log(f"  RESULT [{tag}]: {summary[tag]}")

    # Optional gentle walk r6 CoT/qacc polish from walk_r5a (slA=0.6%, stA=0.7%, spE=0.156!)
    if rem() >= 20.0 and R5A_BIN.exists():
        odir = WORK_DIR / "walk_r6"
        cmd = [PY, str(TRAIN_DIR/"train_walk_sym_r5_gpu.py"), "--init-bin", str(R5A_BIN), "--out-dir", str(odir),
               "--nworld", "1024", "--total-steps", "80000000", "--lr", "1.6e-5", "--sym-w", "3.4", "--amp-w", "0.34",
               "--max-minutes", f"{min(48.0, rem()-5):.1f}", "--eval-every", "140", "--seed", "1601"]
        if run_oom(cmd, "walk_r6", odir / "train.log") == 0 and (odir / "best_metrics.json").exists():
            inf = json.loads((odir / "best_metrics.json").read_text(encoding="utf-8"))
            summary["walk_r6"] = inf
            shutil.copy2(odir / "amp_policy_best.bin", PROMO_DIR / "amp_policy_r6_cand.bin")
            log(f"  RESULT [walk_r6]: {inf}")

    # Also copy r5a explicitly into promoted/ for clean side-by-side comparison with r5b
    if R5A_BIN.exists():
        shutil.copy2(R5A_BIN, PROMO_DIR / "amp_policy_r5a.bin")

    eh = (time.perf_counter() - t0) / 3600.0
    lines = ["# Phase 4 Report", "", f"- Elapsed: **{eh:.2f}h**", "", "## Summary", "", f"```json\n{json.dumps(summary, indent=2)}\n```", "", "## Staged Files", "", "| File | MD5 |", "|---|---|"]
    for p in sorted(PROMO_DIR.glob("*.bin")):
        lines.append(f"| `{p.name}` | `{md5_of(p)}` |")
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"=== PHASE 4 COMPLETE ({eh:.2f}h) | Report: {REPORT_FILE} ===")


if __name__ == "__main__":
    main()
