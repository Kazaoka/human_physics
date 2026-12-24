"""Wave 2 Autonomous 4-Hour Campaign for PHYSHUMAN v2.8.0 (Corrected Relative-dyaw Evaluators!).

Builds cleanly on WAVE1_SAVED breakthroughs:
  - WALK: starts from walk_r8b (3FF0C56810B5), fixed W6 cy+dy_c, open-loop 0-drift check, 10% near-zero band, sym_w=6.2
  - JOG:  warm-starts WAVE1 run_s2_best (already 6/6 arrivals, chP=7.7d, chR±1.4d, hdR±1.8d!) -> tame spin, lat<0.40m
  - SPR:  warm-starts WAVE1 sprint_s3_best (already chR±2.29d, hdR±1.19d, dtA<=2.8%, sh43=0!) -> restore v_hi>=4.60, clean +-60d
Hard wall-clock cap: 240 min (4h00m -> finishes ~04:30 JST, leaving ~46m for C++ steering + full audit + APK + XREA!).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "train"
CKPT = TRAIN / "checkpoints" / "wave2_4h_v280"
W1 = TRAIN / "checkpoints" / "polish_6h_v280" / "WAVE1_SAVED"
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
    keys = ('score_r9','ok_r9','chR_max','chR_std','hdR_std','drift_055','w6_ok','w6_lat','cot',
            'score','ok','turn_m60','turn_0','turn_p60','arr_ok','avg_lat','chP_mean',
            'score_r3','ok_r3','short_43','str_slA','v_hi','spE','falls')
    log(f"END   {name}: rc={proc.returncode} dur={dt_m:.1f}m metrics={json.dumps({k: metrics.get(k) for k in keys if k in metrics})}")
    return proc.returncode, metrics


def main() -> None:
    t_start = time.perf_counter()
    hard_cap_s = 240 * 60.0  # 4h00m max

    def rem_min(want: float) -> float:
        left = (hard_cap_s - (time.perf_counter() - t_start)) / 60.0
        return max(0.0, min(want, left))

    winners_dir = CKPT / "WINNERS"
    winners_dir.mkdir(parents=True, exist_ok=True)
    cur_walk = winners_dir / "amp_policy.bin"
    cur_run = winners_dir / "run_policy.bin"
    cur_spr = winners_dir / "sprint_policy.bin"
    shutil.copy2(POL_DIR / "amp_policy.bin", cur_walk)
    shutil.copy2(W1 / "run_s2_best.bin" if (W1 / "run_s2_best.bin").exists() else POL_DIR / "run_policy.bin", cur_run)
    shutil.copy2(W1 / "sprint_s3_best.bin" if (W1 / "sprint_s3_best.bin").exists() else POL_DIR / "sprint_policy.bin", cur_spr)

    summary = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), stages=[], winners={})

    def save_status() -> None:
        summary["winners"] = {
            "amp_policy.bin": md5_12(cur_walk),
            "run_policy.bin": md5_12(cur_run),
            "sprint_policy.bin": md5_12(cur_spr),
        }
        STATUS_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_status()

    # Stage 1: walk_r10_upright (~55m)
    m = rem_min(55.0)
    if m >= 10.0:
        d1 = CKPT / "s1_walk_r10"
        rc, met = run_stage("s1_walk_r10", "train_walk_upright_r9_gpu.py", [
            "--init-bin", str(cur_walk), "--out-dir", str(d1),
            "--nworld", "1024", "--total-steps", "120000000", "--lr", "1.8e-5",
            "--sym-w", "6.2", "--amp-w", "0.24", "--cot-pen-w", "0.022", "--posture-w", "1.1",
            "--max-minutes", f"{m:.1f}", "--eval-every", "140", "--seed", "40101",
        ], d1, m)
        cand = d1 / "amp_policy_best.bin"
        promoted = (rc == 0 and cand.exists() and met.get("ok_r9", False) and met.get("chR_max", 99) < 6.0)
        if promoted:
            shutil.copy2(cand, cur_walk)
            log(f"PROMOTED s1_walk_r10 -> WINNERS/amp_policy.bin ({md5_12(cur_walk)})")
        summary["stages"].append(dict(stage="s1_walk_r10", rc=rc, promoted=promoted, metrics=met))
        save_status()

    # Stage 2: run_r5_steer (~55m, starts from WAVE1 run_s2_best!)
    m = rem_min(55.0)
    if m >= 10.0:
        d2 = CKPT / "s2_run_r5"
        rc, met = run_stage("s2_run_r5", "train_run_steer_r4_gpu.py", [
            "--init-bin", str(cur_run), "--out-dir", str(d2),
            "--nworld", "1024", "--total-steps", "120000000", "--lr", "1.6e-5",
            "--sym-w", "5.0", "--amp-w", "0.20",
            "--max-minutes", f"{m:.1f}", "--eval-every", "140", "--seed", "40201",
        ], d2, m)
        cand = d2 / "run_policy_best.bin"
        promoted = (rc == 0 and cand.exists() and met.get("falls", 99) == 0 and met.get("arr_ok", 0) >= 5)
        if promoted:
            shutil.copy2(cand, cur_run)
            log(f"PROMOTED s2_run_r5 -> WINNERS/run_policy.bin ({md5_12(cur_run)})")
        summary["stages"].append(dict(stage="s2_run_r5", rc=rc, promoted=promoted, metrics=met))
        save_status()

    # Stage 3: sprint_r4_steady (~55m, starts from WAVE1 sprint_s3_best!)
    m = rem_min(55.0)
    if m >= 10.0:
        d3 = CKPT / "s3_sprint_r4"
        rc, met = run_stage("s3_sprint_r4", "train_sprint_steady_r3_gpu.py", [
            "--init-bin", str(cur_spr), "--out-dir", str(d3),
            "--nworld", "1024", "--total-steps", "120000000", "--lr", "1.8e-5",
            "--sym-w", "6.2", "--amp-w", "0.16",
            "--max-minutes", f"{m:.1f}", "--eval-every", "140", "--seed", "40301",
        ], d3, m)
        cand = d3 / "sprint_policy_best.bin"
        promoted = (rc == 0 and cand.exists() and met.get("falls", 99) == 0 and met.get("short_43", 99) == 0)
        if promoted:
            shutil.copy2(cand, cur_spr)
            log(f"PROMOTED s3_sprint_r4 -> WINNERS/sprint_policy.bin ({md5_12(cur_spr)})")
        summary["stages"].append(dict(stage="s3_sprint_r4", rc=rc, promoted=promoted, metrics=met))
        save_status()

    # Stage 4: walk_r11_polish (~40m)
    m = rem_min(40.0)
    if m >= 10.0:
        d4 = CKPT / "s4_walk_r11"
        rc, met = run_stage("s4_walk_r11", "train_walk_upright_r9_gpu.py", [
            "--init-bin", str(cur_walk), "--out-dir", str(d4),
            "--nworld", "1024", "--total-steps", "90000000", "--lr", "1.0e-5",
            "--sym-w", "6.5", "--amp-w", "0.22", "--cot-pen-w", "0.020", "--posture-w", "1.2",
            "--max-minutes", f"{m:.1f}", "--eval-every", "140", "--seed", "40402",
        ], d4, m)
        cand = d4 / "amp_policy_best.bin"
        prev_sc = next((s["metrics"].get("score_r9", 999.0) for s in reversed(summary["stages"]) if "walk" in s["stage"] and s["promoted"]), 999.0)
        promoted = (rc == 0 and cand.exists() and met.get("ok_r9", False) and met.get("score_r9", 999.0) < prev_sc)
        if promoted:
            shutil.copy2(cand, cur_walk)
            log(f"PROMOTED s4_walk_r11 -> WINNERS/amp_policy.bin ({md5_12(cur_walk)})")
        summary["stages"].append(dict(stage="s4_walk_r11", rc=rc, promoted=promoted, metrics=met))
        save_status()

    # Stage 5: run_r6_polish (~35m)
    m = rem_min(35.0)
    if m >= 10.0:
        d5 = CKPT / "s5_run_r6"
        rc, met = run_stage("s5_run_r6", "train_run_steer_r4_gpu.py", [
            "--init-bin", str(cur_run), "--out-dir", str(d5),
            "--nworld", "1024", "--total-steps", "80000000", "--lr", "9.0e-6",
            "--sym-w", "5.5", "--amp-w", "0.18",
            "--max-minutes", f"{m:.1f}", "--eval-every", "140", "--seed", "40502",
        ], d5, m)
        cand = d5 / "run_policy_best.bin"
        prev_sc = next((s["metrics"].get("score", 999.0) for s in reversed(summary["stages"]) if "run" in s["stage"] and s["promoted"]), 999.0)
        promoted = (rc == 0 and cand.exists() and met.get("falls", 99) == 0 and met.get("score", 999.0) < prev_sc)
        if promoted:
            shutil.copy2(cand, cur_run)
            log(f"PROMOTED s5_run_r6 -> WINNERS/run_policy.bin ({md5_12(cur_run)})")
        summary["stages"].append(dict(stage="s5_run_r6", rc=rc, promoted=promoted, metrics=met))
        save_status()

    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary["elapsed_min"] = round((time.perf_counter() - t_start) / 60.0, 1)
    save_status()
    log(f"=== WAVE 2 COMPLETE elapsed={summary['elapsed_min']}m winners={summary['winners']} ===")


if __name__ == "__main__":
    main()
