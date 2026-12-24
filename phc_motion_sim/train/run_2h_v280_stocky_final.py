"""Wave 4 Final Stocky-Hardened 2h10m Campaign for PHYSHUMAN v2.8.0.

REAL phc_humanoid_stocky.xml (hS=0.92, wS=1.18, exact invH=1.0870 obs scaling!) is now live!
  - f1_run_r7_stocky (~25m): warm-starts WAVE3 run_s1_r6_cand (arr=6/6, chR±0.8d, hdR±1.0d, cross=0%, sh=0!)
                             on REAL Stocky -> kills lone Stocky lap fall to 0/6!
  - f2_sprint_r6_st  (~45m): warm-starts WAVE2 spr_s3_r4_cand (v=2.71..4.86, slA=0.9-2.4%, chR±2.5d, hdR±1.7d, sh43=0!)
                             on REAL Stocky + 45% curves + bank_allow=0.26 -> kills Stocky/TallBroad lap falls to 0/6!
  - f3_walk_r12_up   (~40m): warm-starts WAVE3 walk_s2_r11_cand (chR=0.54-0.73d, hdR±1.3d, drift=3.2d/s, sym turns!)
                             with crisp wz_tgt=1.45*dyaw + W6 pivot gain=1.50 -> w6=6/6 + chR<1.5d + drift<5d/s!
  - f4_sprint_r7_pol (~20m): polish f2 winner if time remains.
Hard cap: 130 min (02:13 -> ~04:23 JST, leaving 53 FULL minutes for C++ steering + full audit + APK + XREA + docs!).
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
CKPT = TRAIN / "checkpoints" / "wave4_final_v280"
W2 = TRAIN / "checkpoints" / "wave2_4h_v280" / "WAVE2_SAVED"
W3 = TRAIN / "checkpoints" / "wave3_v280" / "WAVE3_SAVED"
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
    hard_cap_s = 130 * 60.0

    def rem_min(want: float) -> float:
        left = (hard_cap_s - (time.perf_counter() - t_start)) / 60.0
        return max(0.0, min(want, left))

    winners_dir = CKPT / "WINNERS"
    winners_dir.mkdir(parents=True, exist_ok=True)
    cur_walk = winners_dir / "amp_policy.bin"
    cur_run = winners_dir / "run_policy.bin"
    cur_spr = winners_dir / "sprint_policy.bin"
    shutil.copy2(W3 / "walk_s2_r11_cand.bin" if (W3 / "walk_s2_r11_cand.bin").exists() else POL_DIR / "amp_policy.bin", cur_walk)
    shutil.copy2(W3 / "run_s1_r6_cand.bin" if (W3 / "run_s1_r6_cand.bin").exists() else W2 / "run_s2_r5_cand.bin", cur_run)
    shutil.copy2(W2 / "spr_s3_r4_cand.bin", cur_spr)

    summary = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), stages=[], winners={})

    def save_status() -> None:
        summary["winners"] = {
            "amp_policy.bin": md5_12(cur_walk),
            "run_policy.bin": md5_12(cur_run),
            "sprint_policy.bin": md5_12(cur_spr),
        }
        STATUS_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_status()

    # Stage 1: f1_run_r7_stocky (~25m on REAL Stocky XML!)
    m = rem_min(25.0)
    if m >= 8.0:
        d1 = CKPT / "f1_run_r7_stocky"
        rc, met = run_stage("f1_run_r7_stocky", "train_run_steer_r4_gpu.py", [
            "--init-bin", str(cur_run), "--out-dir", str(d1),
            "--nworld", "1024", "--total-steps", "65000000", "--lr", "1.6e-5",
            "--sym-w", "5.2", "--amp-w", "0.20",
            "--max-minutes", f"{m:.1f}", "--eval-every", "100", "--seed", "60101",
        ], d1, m)
        cand = d1 / "run_policy_best.bin"
        promoted = (rc == 0 and cand.exists() and met.get("falls", 99) == 0 and met.get("arr_ok", 0) >= 5)
        if promoted:
            shutil.copy2(cand, cur_run)
            log(f"PROMOTED f1_run_r7_stocky -> WINNERS/run_policy.bin ({md5_12(cur_run)})")
        summary["stages"].append(dict(stage="f1_run_r7_stocky", rc=rc, promoted=promoted, metrics=met))
        save_status()

    # Stage 2: f2_sprint_r6_stocky (~45m on REAL Stocky XML!)
    m = rem_min(45.0)
    if m >= 10.0:
        d2 = CKPT / "f2_sprint_r6_stocky"
        rc, met = run_stage("f2_sprint_r6_stocky", "train_sprint_steady_r3_gpu.py", [
            "--init-bin", str(cur_spr), "--out-dir", str(d2),
            "--nworld", "1024", "--total-steps", "100000000", "--lr", "1.6e-5",
            "--sym-w", "6.2", "--amp-w", "0.16",
            "--max-minutes", f"{m:.1f}", "--eval-every", "100", "--seed", "60201",
        ], d2, m)
        cand = d2 / "sprint_policy_best.bin"
        promoted = (rc == 0 and cand.exists() and met.get("falls", 99) == 0 and met.get("short_43", 99) == 0)
        if promoted:
            shutil.copy2(cand, cur_spr)
            log(f"PROMOTED f2_sprint_r6_stocky -> WINNERS/sprint_policy.bin ({md5_12(cur_spr)})")
        summary["stages"].append(dict(stage="f2_sprint_r6_stocky", rc=rc, promoted=promoted, metrics=met))
        save_status()

    # Stage 3: f3_walk_r12_upright (~40m)
    m = rem_min(40.0)
    if m >= 10.0:
        d3 = CKPT / "f3_walk_r12_upright"
        rc, met = run_stage("f3_walk_r12_upright", "train_walk_upright_r9_gpu.py", [
            "--init-bin", str(cur_walk), "--out-dir", str(d3),
            "--nworld", "1024", "--total-steps", "90000000", "--lr", "1.5e-5",
            "--sym-w", "6.0", "--amp-w", "0.24", "--cot-pen-w", "0.022", "--posture-w", "1.15",
            "--max-minutes", f"{m:.1f}", "--eval-every", "120", "--seed", "60301",
        ], d3, m)
        cand = d3 / "amp_policy_best.bin"
        promoted = (rc == 0 and cand.exists() and met.get("ok_r9", False) and met.get("chR_max", 99) < 6.0)
        if promoted:
            shutil.copy2(cand, cur_walk)
            log(f"PROMOTED f3_walk_r12_upright -> WINNERS/amp_policy.bin ({md5_12(cur_walk)})")
        summary["stages"].append(dict(stage="f3_walk_r12_upright", rc=rc, promoted=promoted, metrics=met))
        save_status()

    # Stage 4: f4_sprint_r7_polish (~20m)
    m = rem_min(20.0)
    if m >= 8.0:
        d4 = CKPT / "f4_sprint_r7_polish"
        rc, met = run_stage("f4_sprint_r7_polish", "train_sprint_steady_r3_gpu.py", [
            "--init-bin", str(cur_spr), "--out-dir", str(d4),
            "--nworld", "1024", "--total-steps", "50000000", "--lr", "8.5e-6",
            "--sym-w", "6.4", "--amp-w", "0.15",
            "--max-minutes", f"{m:.1f}", "--eval-every", "100", "--seed", "60402",
        ], d4, m)
        cand = d4 / "sprint_policy_best.bin"
        prev_sc = next((s["metrics"].get("score_r3", 999.0) for s in reversed(summary["stages"]) if "sprint" in s["stage"] and s["promoted"]), 999.0)
        promoted = (rc == 0 and cand.exists() and met.get("falls", 99) == 0 and met.get("score_r3", 999.0) < prev_sc)
        if promoted:
            shutil.copy2(cand, cur_spr)
            log(f"PROMOTED f4_sprint_r7_polish -> WINNERS/sprint_policy.bin ({md5_12(cur_spr)})")
        summary["stages"].append(dict(stage="f4_sprint_r7_polish", rc=rc, promoted=promoted, metrics=met))
        save_status()

    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    summary["elapsed_min"] = round((time.perf_counter() - t_start) / 60.0, 1)
    save_status()
    log(f"=== WAVE 4 COMPLETE elapsed={summary['elapsed_min']}m winners={summary['winners']} ===")


if __name__ == "__main__":
    main()
