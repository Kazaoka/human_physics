"""Phase 3 Finishing Campaign (~6.0h max) — Locks ALL 5/5 Models to Perfection!

Phase 2 ALREADY achieved:
  - FSM 50-trial = 50/50 (0/50 falls!!), Suite A = 24/24 (0.30s!), B = 10/10, D = 16/16 (1.11s!)
  - impact_policy.bin:   24/24, fh_arch=0.02s, ws_tp=+13.4d, ws_stop=0.92s, rh_stop=0.64s (DONE!)
  - recovery_policy.bin: 24/24 exits, 32/32 kicks, settle_med=0.26s, end_ch=1.3d (DONE!)
  - stop_policy.bin:     16/16 nudges, 0.53m, 0.00m/s, 0.94s, +9.8d (DONE!)

Phase 3 finishes the final 2 prizes inside ~6.0h (leaving ~3h safety margin inside 17h!):
  1. getup_policy.bin (style-conditioned v3, inv_std[155]=4.0, [156]=3.0, zero l2c2 on style!)
  2. getup_subdued_policy.bin (dedicated calm/small-motion 160D specialist using calm CMU 0..5!)
  3. amp_policy.bin (walk r5: fix HS -1.6/-3.5d hyperextension -> +5..+12d & lower spd_err/CoT!)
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
P2_PROMO = TRAIN_DIR / "checkpoints" / "master_16h_p2" / "promoted"
BASE_GETUP = Path(r"d:\human_physics\android_demo\app\src\main\assets\policies\getup_policy.bin")
BASE_WALK = P2_PROMO / "amp_policy.bin"
WORK_DIR = TRAIN_DIR / "checkpoints" / "master_16h_p3"
PROMO_DIR = WORK_DIR / "promoted"
REPORT_FILE = WORK_DIR / "PROMOTION_REPORT_P3.md"
LOG_FILE = WORK_DIR / "campaign_log.txt"
LEGACY_EXITS = Path(r"d:\human_physics\phc_motion_sim\data\getup_exit_states.npz")
PY = sys.executable


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def md5_of(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest().upper()[:12] if p.exists() else "MISSING"


def run_oom_safe(cmd: list[str], nw_flag: str, tag: str, log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt, nw in enumerate(("1024", "512")):
        c = list(cmd); c[c.index(nw_flag) + 1] = nw
        log(f"  RUN [{tag}] {nw_flag}={nw} -> {log_path.name}")
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"\n=== START {tag} ({nw_flag}={nw}) ===\n"); lf.flush()
            rc = subprocess.call(c, cwd=str(TRAIN_DIR), stdout=lf, stderr=subprocess.STDOUT)
        tail = log_path.read_text(encoding="utf-8", errors="ignore")[-4000:]
        if rc == 0:
            log(f"  OK  [{tag}]"); return 0
        if ("out of memory" in tail.lower() or "cudaerrormemoryallocation" in tail.lower()) and attempt == 0:
            log(f"  WARN [{tag}] OOM -> retry 512"); time.sleep(5); continue
        log(f"  FAIL [{tag}] rc={rc}"); return rc
    return 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-hours", type=float, default=6.0)
    args = ap.parse_args()
    t0 = time.perf_counter(); deadline = t0 + args.max_hours * 3600.0
    def rem_min(): return max(0.0, (deadline - time.perf_counter()) / 60.0)

    PROMO_DIR.mkdir(parents=True, exist_ok=True)
    # Carry forward ALL 5 Phase 2 winners (already 50/50 FSM, 0/50 falls!)
    for f in ("getup_policy.bin", "amp_policy.bin", "impact_policy.bin", "recovery_policy.bin", "stop_policy.bin"):
        shutil.copy2(P2_PROMO / f, PROMO_DIR / f)

    log(f"=== PHASE 3 CAMPAIGN STARTED (budget={args.max_hours:.2f}h) ===")
    results = {}

    # 1. Style-conditioned Get-Up v3 (sharp gain inv_std[155]=4.0, [156]=3.0, zero l2c2 on style)
    g_cur = BASE_GETUP
    for rname, cap_m, steps, lr, seed in [("v3a", 85.0, 140_000_000, "1.2e-4", 901), ("v3b", 60.0, 100_000_000, "7.0e-5", 902)]:
        if rem_min() < 15.0: break
        odir = WORK_DIR / f"getup_{rname}"
        cmd = [PY, str(TRAIN_DIR / "train_getup_style_v3_gpu.py"), "--init-bin", str(g_cur), "--out-dir", str(odir),
               "--timesteps", str(steps), "--num-envs", "1024", "--lr", lr, "--max-minutes", f"{min(cap_m, rem_min()-10):.1f}",
               "--eval-every", "100", "--seed", str(seed)]
        if run_oom_safe(cmd, "--num-envs", f"getup_{rname}", odir / "train.log") == 0 and (odir / "best_metrics.json").exists():
            inf = json.loads((odir / "best_metrics.json").read_text(encoding="utf-8"))
            results[f"getup_{rname}"] = inf
            g_cur = odir / "getup_policy_best.bin"
            # Promote to PROMO_DIR if s0>=6/6 & s1>=5/6 & s1 strictly calmer than s0!
            if inf["e0"]["passed"] == 6 and inf["e1"]["passed"] >= 5 and inf["e1"]["qv_med"] < inf["e0"]["qv_med"] * 0.90:
                shutil.copy2(g_cur, PROMO_DIR / "getup_policy.bin")
                log(f"  PROMOTED getup_policy.bin from {rname}: s0 qv={inf['e0']['qv_med']:.2f} -> s1 qv={inf['e1']['qv_med']:.2f} (t={inf['e1']['t_stand']:.2f}s)")

    # 2. Dedicated Subdued / Small-Motion Get-Up Specialist (getup_subdued_policy.bin)
    if rem_min() >= 25.0:
        odir = WORK_DIR / "getup_subdued"
        cmd = [PY, str(TRAIN_DIR / "train_getup_style_v3_gpu.py"), "--subdued-only",
               "--init-bin", str(BASE_GETUP), "--out-dir", str(odir),
               "--timesteps", "140000000", "--num-envs", "1024", "--lr", "1.1e-4",
               "--max-minutes", f"{min(90.0, rem_min()-10):.1f}", "--eval-every", "100", "--seed", "951"]
        if run_oom_safe(cmd, "--num-envs", "getup_subdued", odir / "train.log") == 0 and (odir / "best_metrics.json").exists():
            inf = json.loads((odir / "best_metrics.json").read_text(encoding="utf-8"))
            results["getup_subdued"] = inf
            if inf["e1"]["passed"] >= 5:
                shutil.copy2(odir / "getup_policy_best.bin", PROMO_DIR / "getup_subdued_policy.bin")
                log(f"  STAGED getup_subdued_policy.bin: {inf['e1']['passed']}/6 qv={inf['e1']['qv_med']:.2f} vz={inf['e1']['vz95']:.2f} qa={inf['e1']['qa_med']:.1f} t={inf['e1']['t_stand']:.2f}s side=({inf['side_m1']:+.2f},{inf['side_p1']:+.2f})")

    # 3. Walk r5 polish (fix -1.6/-3.5d hyperextension -> +5..+12d + lower spd_err & CoT!)
    w_cur = BASE_WALK
    w_best_p2 = json.loads((TRAIN_DIR / "checkpoints" / "master_16h_p2" / "walk_r4a" / "best_metrics.json").read_text(encoding="utf-8")) if (TRAIN_DIR / "checkpoints" / "master_16h_p2" / "walk_r4a" / "best_metrics.json").exists() else None
    if w_best_p2 and w_best_p2.get("ok"):
        hr_, hl_ = w_best_p2["hs_r"], w_best_p2["hs_l"]
        w_best = float(w_best_p2["score"]) + 0.35 * (max(0.0, 4.0-hr_) + max(0.0, 4.0-hl_) + max(0.0, hr_-15.0) + max(0.0, hl_-15.0))
    else:
        w_best = 999.0
    for rname, cap_m, steps, lr, seed in [("r5a", 65.0, 95_000_000, "2.4e-5", 1501), ("r5b", 55.0, 80_000_000, "1.5e-5", 1502)]:
        if rem_min() < 15.0: break
        odir = WORK_DIR / f"walk_{rname}"
        cmd = [PY, str(TRAIN_DIR / "train_walk_sym_r5_gpu.py"), "--init-bin", str(w_cur), "--out-dir", str(odir),
               "--nworld", "1024", "--total-steps", str(steps), "--lr", lr, "--sym-w", "3.2", "--amp-w", "0.32",
               "--max-minutes", f"{min(cap_m, rem_min()-8):.1f}", "--eval-every", "140", "--seed", str(seed)]
        if run_oom_safe(cmd, "--nworld", f"walk_{rname}", odir / "train.log") == 0 and (odir / "best_metrics.json").exists():
            inf = json.loads((odir / "best_metrics.json").read_text(encoding="utf-8"))
            results[f"walk_{rname}"] = inf
            if inf.get("ok") and inf["score_r5"] < w_best:
                w_best = inf["score_r5"]; w_cur = odir / "amp_policy_best.bin"
                shutil.copy2(w_cur, PROMO_DIR / "amp_policy.bin")
                log(f"  PROMOTED amp_policy.bin from {rname}: scR5={w_best:.3f} HS={inf['hs_r']}/{inf['hs_l']}d slA={inf['sl_asym']}% stA={inf['st_asym']}% eq={inf['eq_rmse']} spE={inf['spd_err']}")

    # Final 50-trial FSM verification on Phase 3 promoted bundle!
    final_json = WORK_DIR / "promoted_bundle_p3.json"
    subprocess.call([
        PY, str(TRAIN_DIR / "eval_master_bundle.py"), "--mode", "eval-bundle",
        "--getup", str(PROMO_DIR / "getup_policy.bin"), "--amp", str(PROMO_DIR / "amp_policy.bin"),
        "--recovery", str(PROMO_DIR / "recovery_policy.bin"), "--impact", str(PROMO_DIR / "impact_policy.bin"),
        "--stop", str(PROMO_DIR / "stop_policy.bin"), "--exits", str(LEGACY_EXITS), "--out", str(final_json),
    ], cwd=str(TRAIN_DIR))
    fr = json.loads(final_json.read_text(encoding="utf-8")) if final_json.exists() else None
    eh = (time.perf_counter() - t0) / 3600.0
    lines = [
        "# Phase 3 Final Campaign Report", "",
        f"- Elapsed wall-clock: **{eh:.2f} hours**",
        f"- Staged directory: `{PROMO_DIR}`", "",
        "## Staged Files", "",
        "| File | MD5 |", "|---|---|",
    ]
    for fn in sorted(p.name for p in PROMO_DIR.glob("*.bin")):
        lines.append(f"| `{fn}` | `{md5_of(PROMO_DIR / fn)}` |")
    if fr:
        lines.extend(["", "## Final Bundle Summary", "", f"```json\n{json.dumps(fr, indent=2)}\n```"])
    if results:
        lines.extend(["", "## Round Details", "", f"```json\n{json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ('e0','e1')} if 'e0' not in v else {'e0_pass': v['e0']['passed'], 'e0_qv': round(v['e0']['qv_med'],2), 'e0_vz': round(v['e0']['vz95'],2), 'e0_yaw': round(v['e0']['yaw_err'],1), 'e1_pass': v['e1']['passed'], 'e1_qv': round(v['e1']['qv_med'],2), 'e1_vz': round(v['e1']['vz95'],2), 'e1_qa': round(v['e1']['qa_med'],1), 'e1_t': round(v['e1']['t_stand'],2), 'side': [round(v['side_m1'],2), round(v['side_p1'],2)]} for k,v in results.items()}, indent=2)}\n```"])
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"=== PHASE 3 COMPLETE ({eh:.2f}h) | Report: {REPORT_FILE} ===")


if __name__ == "__main__":
    main()
