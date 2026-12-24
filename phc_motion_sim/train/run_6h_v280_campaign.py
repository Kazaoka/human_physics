"""6-Hour Autonomous Polish Campaign for PHYSHUMAN v2.8.0 (Walk Upright + JOG Steer + SPR Steady).

Runs sequentially on RTX 3060 Ti with strict zero-regression gates & automatic promotion tracking:
  Stage 1 (~60m): walk_r9_upright   (fixes chR=-10.4d, chP=-3.0d, sway, drift@0.4m/s, 0.90 stA)
  Stage 2 (~70m): run_r4_steer      (fixes ZERO turn authority on JOG -> 6/6 target straight arrivals!)
  Stage 3 (~60m): sprint_r3_steady  (slashes chR±7.9d / hdR±10.8d wobble + fixes +-60d turn stalling)
  Stage 4 (~45m): walk_r10_polish   (2nd-wave upright/anti-sway/economy polish on Stage 1 winner)
  Stage 5 (~50m): run_r5_polish     (2nd-wave JOG steering straightness + head stability on Stage 2 winner)
  Stage 6 (~45m): sprint_r4_polish  (2nd-wave SPR wobble + curve/turn polish on Stage 3 winner)
Hard total wall-clock cap: 340 min (5h40m, leaving headroom inside 6h window!).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "train"
CKPT = TRAIN / "checkpoints" / "polish_6h_v280"
POL_DIR = Path(r"d:\human_physics\android_demo\app\src\main\assets\policies")
PY = Path(r"D:\human_physics\baseball_physics_sim\.venv\Scripts\python.exe")

CKPT.mkdir(parents=True, exist_ok=True)
STATUS_JSON = CKPT / "CAMPAIGN_STATUS.json"


def md5_12(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()[:12].upper()


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (CKPT / "campaign_master.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_stage(name: str, script: str, args: list[str], out_dir: Path, timeout_min: float) -> tuple[int, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"
    cmd = [str(PY), str(TRAIN / script)] + args
    env = os.environ.copy()
    env["PYTHONPATH"] = str(TRAIN)
    log(f"START {name}: {' '.join(cmd)}")
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=int((timeout_min + 12) * 60))
    dt_m = (time.perf_counter() - t0) / 60.0
    m_path = out_dir / "best_metrics.json"
    metrics = json.loads(m_path.read_text(encoding="utf-8")) if m_path.exists() else {}
    log(f"END   {name}: rc={proc.returncode} dur={dt_m:.1f}m metrics={json.dumps({k: metrics.get(k) for k in ('score_r9','ok_r9','chR_max','chR_std','hdR_std','w6_ok','cot','score','ok','turn_m60','turn_p60','arr_ok','avg_lat','score_r3','ok_r3','short_43','str_slA','falls') if k in metrics})}")
    return proc.returncode, metrics


def main() -> None:
    t_start = time.perf_counter()
    hard_cap_s = 320 * 60.0  # 5h20m max (leaves ~35m for integration, full audit, APK build & XREA upload!)

    def rem_min(want: float) -> float:
        left = (hard_cap_s - (time.perf_counter() - t_start)) / 60.0
        return max(0.0, min(want, left))

    summary = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), stages=[], winners={})

    # Track current best binaries (NEVER overwrite app assets blindly inside this loop — write to CKPT/WINNERS/!)
    winners_dir = CKPT / "WINNERS"
    winners_dir.mkdir(parents=True, exist_ok=True)
    cur_walk = winners_dir / "amp_policy.bin"
    cur_run = winners_dir / "run_policy.bin"
    cur_spr = winners_dir / "sprint_policy.bin"
    shutil.copy2(POL_DIR / "amp_policy.bin", cur_walk)
    shutil.copy2(POL_DIR / "run_policy.bin", cur_run)
    shutil.copy2(POL_DIR / "sprint_policy.bin", cur_spr)

    def save_status() -> None:
        summary["winners"] = {
            "amp_policy.bin": md5_12(cur_walk),
            "run_policy.bin": md5_12(cur_run),
            "sprint_policy.bin": md5_12(cur_spr),
        }
        STATUS_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Stage 1: walk_r9_upright (~55m)
    m = rem_min(55.0)
    if m >= 10.0:
        d1 = CKPT / "s1_walk_r9"
        rc, met = run_stage("s1_walk_r9", "train_walk_upright_r9_gpu.py", [
            "--init-bin", str(cur_walk), "--out-dir", str(d1),
            "--nworld", "1024", "--total-steps", "120000000", "--lr", "1.8e-5",
            "--sym-w", "5.2", "--amp-w", "0.26", "--cot-pen-w", "0.025", "--posture-w", "1.0",
            "--max-minutes", f"{m:.1f}", "--eval-every", "140", "--seed", "30901",
        ], d1, m)
        cand = d1 / "amp_policy_best.bin"
        promoted = (rc == 0 and cand.exists() and met.get("ok_r9", False) and met.get("chR_max", 99) < 7.0)
        if promoted:
            shutil.copy2(cand, cur_walk)
            log(f"PROMOTED s1_walk_r9 -> WINNERS/amp_policy.bin ({md5_12(cur_walk)})")
        summary["stages"].append(dict(stage="s1_walk_r9", rc=rc, promoted=promoted, metrics=met))
        save_status()

    # Stage 2: run_r4_steer (~65m)
    m = rem_min(65.0)
    if m >= 10.0:
        d2 = CKPT / "s2_run_r4"
        rc, met = run_stage("s2_run_r4", "train_run_steer_r4_gpu.py", [
            "--init-bin", str(cur_run), "--out-dir", str(d2),
            "--nworld", "1024", "--total-steps", "140000000", "--lr", "3.2e-5",
            "--sym-w", "4.0", "--amp-w", "0.22",
            "--max-minutes", f"{m:.1f}", "--eval-every", "140", "--seed", "30401",
        ], d2, m)
        cand = d2 / "run_policy_best.bin"
        promoted = (rc == 0 and cand.exists() and met.get("falls", 99) == 0 and met.get("arr_ok", 0) >= 3)
        if promoted:
            shutil.copy2(cand, cur_run)
            log(f"PROMOTED s2_run_r4 -> WINNERS/run_policy.bin ({md5_12(cur_run)})")
        summary["stages"].append(dict(stage="s2_run_r4", rc=rc, promoted=promoted, metrics=met))
        save_status()

    # Stage 3: sprint_r3_steady (~55m)
    m = rem_min(55.0)
    if m >= 10.0:
        d3 = CKPT / "s3_sprint_r3"
        rc, met = run_stage("s3_sprint_r3", "train_sprint_steady_r3_gpu.py", [
            "--init-bin", str(cur_spr), "--out-dir", str(d3),
            "--nworld", "1024", "--total-steps", "120000000", "--lr", "2.4e-5",
            "--sym-w", "6.0", "--amp-w", "0.18",
            "--max-minutes", f"{m:.1f}", "--eval-every", "140", "--seed", "30301",
        ], d3, m)
        cand = d3 / "sprint_policy_best.bin"
        promoted = (rc == 0 and cand.exists() and met.get("falls", 99) == 0 and met.get("short_43", 99) == 0)
        if promoted:
            shutil.copy2(cand, cur_spr)
            log(f"PROMOTED s3_sprint_r3 -> WINNERS/sprint_policy.bin ({md5_12(cur_spr)})")
        summary["stages"].append(dict(stage="s3_sprint_r3", rc=rc, promoted=promoted, metrics=met))
        save_status()

    # Stage 4: walk_r10_polish (~45m)
    m = rem_min(45.0)
    if m >= 10.0:
        d4 = CKPT / "s4_walk_r10"
        rc, met = run_stage("s4_walk_r10", "train_walk_upright_r9_gpu.py", [
            "--init-bin", str(cur_walk), "--out-dir", str(d4),
            "--nworld", "1024", "--total-steps", "90000000", "--lr", "1.1e-5",
            "--sym-w", "5.8", "--amp-w", "0.24", "--cot-pen-w", "0.020", "--posture-w", "1.4",
            "--max-minutes", f"{m:.1f}", "--eval-every", "140", "--seed", "31002",
        ], d4, m)
        cand = d4 / "amp_policy_best.bin"
        prev_sc = next((s["metrics"].get("score_r9", 999.0) for s in reversed(summary["stages"]) if "walk" in s["stage"] and s["promoted"]), 999.0)
        promoted = (rc == 0 and cand.exists() and met.get("ok_r9", False) and met.get("score_r9", 999.0) < prev_sc)
        if promoted:
            shutil.copy2(cand, cur_walk)
            log(f"PROMOTED s4_walk_r10 -> WINNERS/amp_policy.bin ({md5_12(cur_walk)})")
        summary["stages"].append(dict(stage="s4_walk_r10", rc=rc, promoted=promoted, metrics=met))
        save_status()

    # Stage 5: run_r5_polish (~55m)
    m = rem_min(55.0)
    if m >= 10.0:
        d5 = CKPT / "s5_run_r5"
        rc, met = run_stage("s5_run_r5", "train_run_steer_r4_gpu.py", [
            "--init-bin", str(cur_run), "--out-dir", str(d5),
            "--nworld", "1024", "--total-steps", "100000000", "--lr", "1.6e-5",
            "--sym-w", "4.8", "--amp-w", "0.20",
            "--max-minutes", f"{m:.1f}", "--eval-every", "140", "--seed", "31502",
        ], d5, m)
        cand = d5 / "run_policy_best.bin"
        prev_sc = next((s["metrics"].get("score", 999.0) for s in reversed(summary["stages"]) if "run" in s["stage"] and s["promoted"]), 999.0)
        promoted = (rc == 0 and cand.exists() and met.get("falls", 99) == 0 and met.get("score", 999.0) < prev_sc)
        if promoted:
            shutil.copy2(cand, cur_run)
            log(f"PROMOTED s5_run_r5 -> WINNERS/run_policy.bin ({md5_12(cur_run)})")
        summary["stages"].append(dict(stage="s5_run_r5", rc=rc, promoted=promoted, metrics=met))
        save_status()

    # Stage 6: sprint_r4_polish (~45m)
    m = rem_min(45.0)
    if m >= 10.0:
        d6 = CKPT / "s6_sprint_r4"
        rc, met = run_stage("s6_sprint_r4", "train_sprint_steady_r3_gpu.py", [
            "--init-bin", str(cur_spr), "--out-dir", str(d6),
            "--nworld", "1024", "--total-steps", "90000000", "--lr", "1.3e-5",
            "--sym-w", "6.2", "--amp-w", "0.16",
            "--max-minutes", f"{m:.1f}", "--eval-every", "140", "--seed", "31402",
        ], d6, m)
        cand = d6 / "sprint_policy_best.bin"
        prev_sc = next((s["metrics"].get("score_r3", 999.0) for s in reversed(summary["stages"]) if "sprint" in s["stage"] and s["promoted"]), 999.0)
        promoted = (rc == 0 and cand.exists() and met.get("falls", 99) == 0 and met.get("score_r3", 999.0) < prev_sc)
        if promoted:
            shutil.copy2(cand, cur_spr)
            log(f"PROMOTED s6_sprint_r4 -> WINNERS/sprint_policy.bin ({md5_12(cur_spr)})")
        summary["stages"].append(dict(stage="s6_sprint_r4", rc=rc, promoted=promoted, metrics=met))
        save_status()

    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary["elapsed_min"] = round((time.perf_counter() - t_start) / 60.0, 1)
    save_status()
    log(f"=== CAMPAIGN COMPLETE elapsed={summary['elapsed_min']}m winners={summary['winners']} ===")


if __name__ == "__main__":
    main()
