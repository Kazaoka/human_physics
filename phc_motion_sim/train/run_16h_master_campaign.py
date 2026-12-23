"""16-Hour Unattended Master Autonomous Training Campaign for ALL PHYSHUMAN Models.

Executes a principled, adaptive analyze -> train -> measure -> promote-or-reject loop
locally on RTX 3060 Ti with zero AI-credit burn:
  Track 1 (5.5h): getup_policy.bin    (160D GETW, style_caution obs[155] + style_side obs[156])
                  + fresh GETTING_UP exit-state collection for Track 4!
  Track 2 (3.5h): amp_policy.bin      (149D AMPW, symmetric natural walk + exact speed band)
  Track 3 (2.3h): impact_policy.bin   (149D AMPW, spine-upright hard-impact recovery)
  Track 4 (2.2h): recovery_policy.bin (149D AMPW, post-getup gather + 360-deg balance)
  Track 5 (1.8h): stop_policy.bin     (149D AMPW, calm walk-stop + 16/16 nudge survival)
  Final  (0.2h):  Exact baseline v1.7.2 vs promoted bundle 50-trial FSM + PROMOTION_REPORT.md

Safety guarantees:
  - Hard wall-clock cap (--max-hours 15.8) so everything finishes cleanly inside 17h.
  - NEVER overwrites android_demo/app/src/main/assets/policies/*.bin during unattended run!
    Stages strictly-promoted winners in checkpoints/master_16h/promoted/.
  - Automatic nworld 1024 -> 512 fallback on CUDA OOM.
  - Strict never-regress promotion gates for every single model.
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
BASE_POL_DIR = Path(r"d:\human_physics\android_demo\app\src\main\assets\policies")
R6_BIN = Path(r"d:\human_physics\phc_motion_sim\checkpoints\stumble_spine_r6\amp_policy_best.bin")
LEGACY_EXITS = Path(r"d:\human_physics\phc_motion_sim\data\getup_exit_states.npz")
WORK_DIR = TRAIN_DIR / "checkpoints" / "master_16h"
PROMO_DIR = WORK_DIR / "promoted"
STATE_FILE = WORK_DIR / "campaign_state.json"
LOG_FILE = WORK_DIR / "campaign_log.txt"
REPORT_FILE = WORK_DIR / "PROMOTION_REPORT.md"
PY = sys.executable


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def md5_of(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest().upper()[:12] if p.exists() else "MISSING"


def save_state(st: dict) -> None:
    STATE_FILE.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")


def run_with_oom_fallback(cmd: list[str], nworld_flag: str, tag: str, log_path: Path) -> int:
    """Runs a trainer subprocess, streaming output to log_path, retrying once with nworld=512 on CUDA OOM."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt, nw in enumerate(("1024", "512")):
        c = list(cmd)
        if nworld_flag in c:
            c[c.index(nworld_flag) + 1] = nw
        log(f"  RUN [{tag}] attempt={attempt+1} {nworld_flag}={nw} -> {log_path.name}")
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"\n=== START {tag} (attempt {attempt+1}, {nworld_flag}={nw}) ===\n")
            lf.flush()
            rc = subprocess.call(c, cwd=str(TRAIN_DIR), stdout=lf, stderr=subprocess.STDOUT)
        tail = log_path.read_text(encoding="utf-8", errors="ignore")[-4000:]
        if rc == 0:
            log(f"  OK  [{tag}] finished cleanly.")
            return 0
        if ("out of memory" in tail.lower() or "cudaerrormemoryallocation" in tail.lower()) and attempt == 0:
            log(f"  WARN [{tag}] CUDA OOM at {nworld_flag}=1024 -> retrying with {nworld_flag}=512...")
            time.sleep(5)
            continue
        log(f"  FAIL [{tag}] rc={rc} (see {log_path})")
        return rc
    return 1


def write_report(base_res: dict | None, new_res: dict | None, st: dict, elapsed_h: float) -> None:
    lines = [
        "# 16-Hour Master Autonomous Campaign — Promotion Report",
        "",
        f"- Elapsed wall-clock: **{elapsed_h:.2f} hours**",
        f"- Staging directory: `{PROMO_DIR}`",
        "- `android_demo/app/src/main/assets/policies/*.bin` was **NOT** modified (safe staging).",
        "",
        "## Per-Track Promotion Decisions",
        "",
        "| Model | Baseline MD5 | Promoted? | Winner MD5 | Notes |",
        "|---|---|---|---|---|",
    ]
    for name in ("getup", "amp", "impact", "recovery", "stop"):
        info = st.get("tracks", {}).get(name, {})
        lines.append(
            f"| `{name}_policy.bin` | `{info.get('base_md5', '?')}` | "
            f"**{info.get('promoted', False)}** | `{info.get('best_md5', '?')}` | {info.get('note', '')} |"
        )
    if base_res and new_res:
        lines.extend([
            "",
            "## End-to-End Bundle Comparison (Baseline v1.7.2 vs Staged Bundle)",
            "",
            "| Metric | Baseline v1.7.2 | Staged Bundle |",
            "|---|---:|---:|",
            f"| FSM 50-trial Total | `{base_res['fsm50']['total']}/50` (rf={base_res['fsm50']['total_rf']}) | `{new_res['fsm50']['total']}/50` (rf={new_res['fsm50']['total_rf']}) |",
            f"| Suite A (24 Get-Ups) | `{base_res['fsm50']['A']['ok']}/24` (rf={base_res['fsm50']['A']['rf']}, pp={base_res['fsm50']['A']['pp']}, st={base_res['fsm50']['A']['stum']}s) | `{new_res['fsm50']['A']['ok']}/24` (rf={new_res['fsm50']['A']['rf']}, pp={new_res['fsm50']['A']['pp']}, st={new_res['fsm50']['A']['stum']}s) |",
            f"| Suite B (10 Stand/Drift) | `{base_res['fsm50']['B']['ok']}/10` (rf={base_res['fsm50']['B']['rf']}) | `{new_res['fsm50']['B']['ok']}/10` (rf={new_res['fsm50']['B']['rf']}) |",
            f"| Suite D (16 360° Kicks) | `{base_res['fsm50']['D']['ok']}/16` (rf={base_res['fsm50']['D']['rf']}, pp={base_res['fsm50']['D']['pp']}, st={base_res['fsm50']['D']['stum']}s) | `{new_res['fsm50']['D']['ok']}/16` (rf={new_res['fsm50']['D']['rf']}, pp={new_res['fsm50']['D']['pp']}, st={new_res['fsm50']['D']['stum']}s) |",
            f"| Get-Up `style=0.0` | `{base_res['getup_s0']['passed']}/6` (L={base_res['getup_s0']['left_side_ok']}, qv={base_res['getup_s0']['qv_med']:.2f}, vz={base_res['getup_s0']['vz95']:.2f}, qa={base_res['getup_s0']['qa_rise']:.1f}, split={base_res['getup_s0']['split_max']:.1f}°, lfz={base_res['getup_s0']['low_fz_max']:.2f}m, br={base_res['getup_s0']['bridge']}) | `{new_res['getup_s0']['passed']}/6` (L={new_res['getup_s0']['left_side_ok']}, qv={new_res['getup_s0']['qv_med']:.2f}, vz={new_res['getup_s0']['vz95']:.2f}, qa={new_res['getup_s0']['qa_rise']:.1f}, split={new_res['getup_s0']['split_max']:.1f}°, lfz={new_res['getup_s0']['low_fz_max']:.2f}m, br={new_res['getup_s0']['bridge']}) |",
            f"| Get-Up `style=1.0` (Subdued) | `{base_res['getup_s1']['passed']}/6` (qv={base_res['getup_s1']['qv_med']:.2f}, vz={base_res['getup_s1']['vz95']:.2f}, qa={base_res['getup_s1']['qa_med']:.1f}, t={base_res['getup_s1']['t_stand']:.2f}s) | `{new_res['getup_s1']['passed']}/6` (qv={new_res['getup_s1']['qv_med']:.2f}, vz={new_res['getup_s1']['vz95']:.2f}, qa={new_res['getup_s1']['qa_med']:.1f}, t={new_res['getup_s1']['t_stand']:.2f}s) |",
            f"| Get-Up `side=(-1,+1)` bias | `{base_res['getup_side']}` | `{new_res['getup_side']}` |",
            f"| Walk 1.4 (`slA/stA/HSd/eq/qa/CoT`) | `{base_res['walk'].get('sl_asym')}% / {base_res['walk'].get('st_asym')}% / {base_res['walk'].get('hs_diff')}° / {base_res['walk'].get('eq_rmse')} / {base_res['walk'].get('qacc')} / {base_res['walk'].get('cot')}` | `{new_res['walk'].get('sl_asym')}% / {new_res['walk'].get('st_asym')}% / {new_res['walk'].get('hs_diff')}° / {new_res['walk'].get('eq_rmse')} / {new_res['walk'].get('qacc')} / {new_res['walk'].get('cot')}` |",
            f"| Walk Speed Sweep | `{base_res['walk'].get('sweep')}` | `{new_res['walk'].get('sweep')}` |",
            f"| Impact (`surv/ws_tp/fh_arch/end_h`) | `{base_res['impact']['surv']}/24, +{base_res['impact']['ws_tp']}°, arch={base_res['impact']['fh_arch']}s, end={base_res['impact']['ws_end_h']}/{base_res['impact']['rh_end_h']}/{base_res['impact']['fh_end_h']}` | `{new_res['impact']['surv']}/24, +{new_res['impact']['ws_tp']}°, arch={new_res['impact']['fh_arch']}s, end={new_res['impact']['ws_end_h']}/{new_res['impact']['rh_end_h']}/{new_res['impact']['fh_end_h']}` |",
            f"| Recovery (`ex/maxCh/endCh/kicks`) | `{base_res['recovery']['ex_surv']}/{base_res['recovery']['ex_n']}, {base_res['recovery']['max_ch']}°/{base_res['recovery']['end_ch']}°, {base_res['recovery']['kick_surv']}/32` | `{new_res['recovery']['ex_surv']}/{new_res['recovery']['ex_n']}, {new_res['recovery']['max_ch']}°/{new_res['recovery']['end_ch']}°, {new_res['recovery']['kick_surv']}/32` |",
            f"| Stop (`nudges/ws_d/ws_h/ws_tp`) | `{base_res['stop']['nudge_surv']}/16, {base_res['stop']['ws_dist']}m, {base_res['stop']['ws_end_h']}m/s, +{base_res['stop']['ws_tp']}°` | `{new_res['stop']['nudge_surv']}/16, {new_res['stop']['ws_dist']}m, {new_res['stop']['ws_end_h']}m/s, +{new_res['stop']['ws_tp']}°` |",
        ])
    lines.extend([
        "",
        "## Deployment Notes",
        "- To adopt promoted models into `android_demo`, copy the desired `*.bin` files from `promoted/` into `d:\\human_physics\\android_demo\\app\\src\\main\\assets\\policies\\`.",
        "- If `getup_policy.bin` was promoted with `obs_inv_std[155] == 1.0`, update `MuJoCoSimulationCore.cpp` to set `obs[155]` (`style_caution ∈ [0.0, 1.0]`) and `obs[156]` (`style_side ∈ {-1.0, 0.0, +1.0}`) per fall (leaving `0.0` remains 100% backward-compatible).",
    ])
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def g_style_score(ev0: dict, ev1: dict, side_m1: float, side_p1: float) -> tuple:
    calm_gain = (ev0["qv_med"] - ev1["qv_med"]) + 0.8 * (ev0["vz95"] - ev1["vz95"])
    is_genuinely_calmer = int(ev1["qv_med"] <= ev0["qv_med"] * 0.90 and ev1["vz95"] <= ev0["vz95"] * 0.92)
    div_ok = int(abs(side_p1 - side_m1) >= 0.08)
    s0_good = int(ev0["passed"] == 6 and ev0["bridge"] <= 5 and ev0["split_max"] <= 20.0 and ev0["low_fz_max"] <= 0.46)
    s1_good = int(ev1["passed"] >= 5 and ev1["bridge"] <= 5)
    numeric = (
        -0.025 * ev0["qa_rise"] - 0.030 * ev1["qa_med"] - 1.50 * ev1["qv_med"] - 1.80 * ev1["vz95"]
        - 0.04 * ev0["split_max"] - 3.50 * max(0.0, ev0["low_fz_max"] - 0.42) - 0.02 * ev0["yaw_err"]
        + 0.60 * min(1.0, max(-0.5, calm_gain)) + 0.25 * min(0.8, abs(side_p1 - side_m1))
        + 0.20 * ev0["both_load"] + 0.20 * ev1["both_load"]
    )
    return (int(ev0["passed"] >= 5), s0_good, int(ev0["passed"] == 6), s1_good, int(ev1["passed"] == 6), is_genuinely_calmer, div_ok, round(numeric, 4))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-hours", type=float, default=15.8)
    args = ap.parse_args()

    t0 = time.perf_counter()
    deadline = t0 + args.max_hours * 3600.0
    PROMO_DIR.mkdir(parents=True, exist_ok=True)

    # Always seed promoted/ with exact current v1.7.2 baseline copies so comparison & rollback are airtight
    base_files = {
        "getup": BASE_POL_DIR / "getup_policy.bin",
        "amp": BASE_POL_DIR / "amp_policy.bin",
        "impact": R6_BIN if R6_BIN.exists() else (BASE_POL_DIR / "impact_policy.bin"),
        "recovery": BASE_POL_DIR / "recovery_policy.bin",
        "stop": BASE_POL_DIR / "stop_policy.bin",
    }
    for k, src in base_files.items():
        shutil.copy2(src, PROMO_DIR / f"{k}_policy.bin")

    st = {"started": datetime.now().isoformat(), "max_hours": args.max_hours, "tracks": {}}
    for k, src in base_files.items():
        st["tracks"][k] = {"base_md5": md5_of(src), "best_md5": md5_of(src), "promoted": False, "note": "baseline"}
    save_state(st)

    def rem_min() -> float:
        return max(0.0, (deadline - time.perf_counter()) / 60.0)

    log(f"=== 16-HOUR MASTER CAMPAIGN STARTED (budget={args.max_hours:.2f}h) ===")

    # Record baseline bundle metrics once upfront
    base_json = WORK_DIR / "baseline_bundle.json"
    log("Measuring baseline v1.7.2 bundle...")
    rc_b = subprocess.call([
        PY, str(TRAIN_DIR / "eval_master_bundle.py"), "--mode", "eval-bundle",
        "--getup", str(base_files["getup"]), "--amp", str(base_files["amp"]),
        "--recovery", str(base_files["recovery"]), "--impact", str(base_files["impact"]),
        "--stop", str(base_files["stop"]), "--exits", str(LEGACY_EXITS),
        "--out", str(base_json),
    ], cwd=str(TRAIN_DIR))
    base_res = json.loads(base_json.read_text(encoding="utf-8")) if (rc_b == 0 and base_json.exists()) else None

    # =========================================================================
    # TRACK 1: getup_policy.bin (cap ~5.5h -> 3 adaptive rounds)
    # =========================================================================
    log("--- TRACK 1: Style-Conditioned Subdued & Diverse Get-Up (160D GETW) ---")
    g_cur = base_files["getup"]
    g_best_key = (
        g_style_score(
            base_res["getup_s0"], base_res["getup_s1"],
            base_res["getup_side"]["m1"], base_res["getup_side"]["p1"],
        )
        if base_res else None
    )
    g_rounds = [
        ("r1a", 125.0, 140_000_000, "1.3e-4", "1.5e-5", "0.18", "0.05", "1.0", "0.60", False, 701),
        ("r1b", 115.0, 130_000_000, "9.0e-5", "1.2e-5", "0.15", "0.045", "1.4", "0.72", False, 702),
        ("r1c",  90.0, 100_000_000, "6.0e-5", "1.0e-5", "0.12", "0.04",  "1.5", "0.75", True,  703),
    ]
    prev_getup_mj = None
    for rname, cap_m, steps, lr, mlr, s0, s1, cscale, camp, use_dr, seed in g_rounds:
        if rem_min() < 20.0:
            break
        cap = min(cap_m, rem_min() - 15.0)
        # Adaptive tightening from previous round's measured style=1.0 tempo!
        if rname != "r1a" and prev_getup_mj and prev_getup_mj.exists():
            prev_m = json.loads(prev_getup_mj.read_text(encoding="utf-8"))
            if prev_m["e1"]["qv_med"] > 1.35:
                cscale = "1.75"; camp = "0.80"
                log(f"  [ADAPT] {rname}: s1 qv_med={prev_m['e1']['qv_med']:.2f}>1.35 -> calm_scale={cscale}, calm_amp={camp}")
        odir = WORK_DIR / f"getup_{rname}"
        cmd = [
            PY, str(TRAIN_DIR / "train_getup_style_gpu.py"),
            "--init-bin", str(g_cur), "--out-dir", str(odir),
            "--timesteps", str(steps), "--num-envs", "1024",
            "--lr", lr, "--min-lr", mlr, "--std-start", s0, "--std-end", s1,
            "--calm-scale", cscale, "--calm-amp-weight", camp,
            "--max-minutes", f"{cap:.1f}", "--eval-every", "80", "--seed", str(seed),
        ]
        if use_dr:
            cmd.append("--use-dr")
        rc = run_with_oom_fallback(cmd, "--num-envs", f"getup_{rname}", odir / "train.log")
        mj = odir / "best_metrics.json"
        wb = odir / "getup_policy_best.bin"
        prev_getup_mj = mj if mj.exists() else prev_getup_mj
        if rc == 0 and mj.exists() and wb.exists():
            info = json.loads(mj.read_text(encoding="utf-8"))
            key = tuple(info["key"])
            if g_best_key is None or key > g_best_key:
                g_best_key = key
                shutil.copy2(wb, PROMO_DIR / "getup_policy.bin")
                g_cur = PROMO_DIR / "getup_policy.bin"
                st["tracks"]["getup"].update(best_md5=md5_of(g_cur), promoted=True, note=f"{rname}: s0={info['e0']['passed']}/6 s1={info['e1']['passed']}/6 qv={info['e0']['qv_med']:.2f}->{info['e1']['qv_med']:.2f}")
                save_state(st)

    # Collect fresh GETTING_UP exit states from winning getup policy for Track 4!
    fresh_exits = WORK_DIR / "getup_exit_states_fresh.npz"
    subprocess.call([
        PY, str(TRAIN_DIR / "eval_master_bundle.py"), "--mode", "collect-exits",
        "--getup", str(PROMO_DIR / "getup_policy.bin"), "--out", str(fresh_exits),
    ], cwd=str(TRAIN_DIR))
    exits_for_rec = fresh_exits if fresh_exits.exists() else LEGACY_EXITS

    # =========================================================================
    # TRACK 2: amp_policy.bin (cap ~3.5h -> 2 rounds)
    # =========================================================================
    log("--- TRACK 2: Symmetric Natural Human Walking (149D AMPW) ---")
    w_cur = base_files["amp"]
    w_best = base_res["walk"]["score"] if (base_res and base_res["walk"].get("ok")) else 999.0
    for rname, cap_m, steps, lr, sym_w, amp_w, seed in [
        ("r3a", 110.0, 90_000_000, "3.2e-5", "2.8", "0.30", 1203),
        ("r3b",  95.0, 80_000_000, "2.0e-5", "4.2", "0.26", 1204),
    ]:
        if rem_min() < 20.0:
            break
        cap = min(cap_m, rem_min() - 15.0)
        odir = WORK_DIR / f"walk_{rname}"
        cmd = [
            PY, str(TRAIN_DIR / "train_walk_sym_r3_gpu.py"),
            "--init-bin", str(w_cur), "--out-dir", str(odir),
            "--nworld", "1024", "--total-steps", str(steps),
            "--lr", lr, "--sym-w", sym_w, "--amp-w", amp_w,
            "--max-minutes", f"{cap:.1f}", "--eval-every", "140", "--seed", str(seed),
        ]
        rc = run_with_oom_fallback(cmd, "--nworld", f"walk_{rname}", odir / "train.log")
        mj = odir / "best_metrics.json"; wb = odir / "amp_policy_best.bin"
        if rc == 0 and mj.exists() and wb.exists():
            info = json.loads(mj.read_text(encoding="utf-8"))
            if info.get("ok") and info["score"] < w_best:
                w_best = info["score"]
                shutil.copy2(wb, PROMO_DIR / "amp_policy.bin")
                w_cur = PROMO_DIR / "amp_policy.bin"
                st["tracks"]["amp"].update(best_md5=md5_of(w_cur), promoted=True, note=f"{rname}: score={w_best:.2f} slA={info.get('sl_asym')}% stA={info.get('st_asym')}% eq={info.get('eq_rmse')}")
                save_state(st)

    # =========================================================================
    # TRACK 3: impact_policy.bin (cap ~2.3h -> 2 rounds)
    # =========================================================================
    log("--- TRACK 3: Spine-Upright Hard-Impact Recovery (149D AMPW) ---")
    i_cur = base_files["impact"]
    i_best = None
    if base_res:
        ev = base_res["impact"]
        i_best = (int(ev["surv"]>=24), int(ev["ws_end_h"]<0.18 and ev["rh_end_h"]<0.18 and ev["fh_end_h"]<0.18),
                  int(ev["fh_min_tp"]>-20 and ev["fh_end_tp"]<10 and ev["ws_tp"]<14.5), -ev["fh_arch"], -ev["ws_tp"], -ev["ws_stop"])
    for rname, cap_m, steps, lr, spine_w, stop_w, amp_w, seed in [
        ("r7a", 75.0, 65_000_000, "2.5e-5", "0.34", "0.36", "0.05", 3101),
        ("r7b", 60.0, 55_000_000, "1.8e-5", "0.38", "0.40", "0.04", 3102),
    ]:
        if rem_min() < 18.0:
            break
        cap = min(cap_m, rem_min() - 12.0)
        odir = WORK_DIR / f"impact_{rname}"
        cmd = [
            PY, str(TRAIN_DIR / "train_specialists_16h_gpu.py"), "--mode", "impact",
            "--init-bin", str(i_cur), "--getup-exits", str(exits_for_rec), "--out-dir", str(odir),
            "--nworld", "1024", "--total-steps", str(steps), "--lr", lr,
            "--spine-w", spine_w, "--stop-w", stop_w, "--amp-w", amp_w, "--sym-w", "0.28",
            "--max-minutes", f"{cap:.1f}", "--eval-every", "120", "--seed", str(seed),
        ]
        rc = run_with_oom_fallback(cmd, "--nworld", f"impact_{rname}", odir / "train.log")
        mj = odir / "best_metrics.json"; wb = odir / "amp_policy_best.bin"
        if rc == 0 and mj.exists() and wb.exists():
            ev = json.loads(mj.read_text(encoding="utf-8"))
            sc = (int(ev["surv"]>=24), int(ev["ws_end_h"]<0.18 and ev["rh_end_h"]<0.18 and ev["fh_end_h"]<0.18),
                  int(ev["fh_min_tp"]>-20 and ev["fh_end_tp"]<10 and ev["ws_tp"]<14.5), -ev["fh_arch"], -ev["ws_tp"], -ev["ws_stop"])
            if i_best is None or sc > i_best:
                i_best = sc
                shutil.copy2(wb, PROMO_DIR / "impact_policy.bin")
                i_cur = PROMO_DIR / "impact_policy.bin"
                st["tracks"]["impact"].update(best_md5=md5_of(i_cur), promoted=True, note=f"{rname}: surv={ev['surv']}/24 arch={ev['fh_arch']}s ws_tp={ev['ws_tp']}d")
                save_state(st)

    # =========================================================================
    # TRACK 4: recovery_policy.bin (cap ~2.2h -> 2 rounds)
    # =========================================================================
    log("--- TRACK 4: Post-Getup Gather & Omnidirectional Recovery (149D AMPW) ---")
    r_cur = base_files["recovery"]
    r_best = None
    if base_res:
        ev = base_res["recovery"]
        r_best = (int(ev["ex_surv"]>=ev["ex_n"]), int(ev["kick_surv"]>=24), ev["kick_surv"], -ev["max_ch"], -ev["end_ch"], -ev["settle_med"])
    for rname, cap_m, steps, lr, spine_w, stop_w, seed in [
        ("r2a", 70.0, 60_000_000, "2.6e-5", "0.28", "0.30", 4101),
        ("r2b", 60.0, 55_000_000, "1.8e-5", "0.32", "0.34", 4102),
    ]:
        if rem_min() < 16.0:
            break
        cap = min(cap_m, rem_min() - 12.0)
        odir = WORK_DIR / f"recovery_{rname}"
        cmd = [
            PY, str(TRAIN_DIR / "train_specialists_16h_gpu.py"), "--mode", "recovery",
            "--init-bin", str(r_cur), "--getup-exits", str(exits_for_rec), "--out-dir", str(odir),
            "--nworld", "1024", "--total-steps", str(steps), "--lr", lr,
            "--spine-w", spine_w, "--stop-w", stop_w, "--amp-w", "0.05", "--sym-w", "0.30",
            "--max-minutes", f"{cap:.1f}", "--eval-every", "120", "--seed", str(seed),
        ]
        rc = run_with_oom_fallback(cmd, "--nworld", f"recovery_{rname}", odir / "train.log")
        mj = odir / "best_metrics.json"; wb = odir / "amp_policy_best.bin"
        if rc == 0 and mj.exists() and wb.exists():
            ev = json.loads(mj.read_text(encoding="utf-8"))
            sc = (int(ev["ex_surv"]>=ev["ex_n"]), int(ev["kick_surv"]>=24), ev["kick_surv"], -ev["max_ch"], -ev["end_ch"], -ev["settle_med"])
            if r_best is None or sc > r_best:
                r_best = sc
                shutil.copy2(wb, PROMO_DIR / "recovery_policy.bin")
                r_cur = PROMO_DIR / "recovery_policy.bin"
                st["tracks"]["recovery"].update(best_md5=md5_of(r_cur), promoted=True, note=f"{rname}: ex={ev['ex_surv']}/{ev['ex_n']} ch={ev['max_ch']}/{ev['end_ch']}d kick={ev['kick_surv']}/32")
                save_state(st)

    # =========================================================================
    # TRACK 5: stop_policy.bin (cap ~1.8h -> 2 rounds)
    # =========================================================================
    log("--- TRACK 5: Calm Walk-Stop & Nudge-Resistant Braking (149D AMPW) ---")
    s_cur = base_files["stop"]
    s_best = None
    if base_res:
        ev = base_res["stop"]
        calm = int((not ev["ws_fell"]) and ev["ws_end_h"] <= 0.08 and ev["ws_dist"] <= 1.20 and ev["ws_tp"] <= 12.0)
        s_best = (int(ev["nudge_surv"]>=14), calm, ev["nudge_surv"], -ev["ws_end_h"], -ev["ws_dist"], -ev["ws_tp"])
    for rname, cap_m, steps, lr, spine_w, stop_w, seed in [
        ("r2a", 55.0, 50_000_000, "2.8e-5", "0.26", "0.36", 5101),
        ("r2b", 50.0, 45_000_000, "1.8e-5", "0.28", "0.40", 5102),
    ]:
        if rem_min() < 12.0:
            break
        cap = min(cap_m, rem_min() - 8.0)
        odir = WORK_DIR / f"stop_{rname}"
        cmd = [
            PY, str(TRAIN_DIR / "train_specialists_16h_gpu.py"), "--mode", "stop",
            "--init-bin", str(s_cur), "--getup-exits", str(exits_for_rec), "--out-dir", str(odir),
            "--nworld", "1024", "--total-steps", str(steps), "--lr", lr,
            "--spine-w", spine_w, "--stop-w", stop_w, "--amp-w", "0.04", "--sym-w", "0.30",
            "--max-minutes", f"{cap:.1f}", "--eval-every", "120", "--seed", str(seed),
        ]
        rc = run_with_oom_fallback(cmd, "--nworld", f"stop_{rname}", odir / "train.log")
        mj = odir / "best_metrics.json"; wb = odir / "amp_policy_best.bin"
        if rc == 0 and mj.exists() and wb.exists():
            ev = json.loads(mj.read_text(encoding="utf-8"))
            calm = int((not ev["ws_fell"]) and ev["ws_end_h"] <= 0.08 and ev["ws_dist"] <= 1.20 and ev["ws_tp"] <= 12.0)
            sc = (int(ev["nudge_surv"]>=14), calm, ev["nudge_surv"], -ev["ws_end_h"], -ev["ws_dist"], -ev["ws_tp"])
            if s_best is None or sc > s_best:
                s_best = sc
                shutil.copy2(wb, PROMO_DIR / "stop_policy.bin")
                s_cur = PROMO_DIR / "stop_policy.bin"
                st["tracks"]["stop"].update(best_md5=md5_of(s_cur), promoted=True, note=f"{rname}: nudges={ev['nudge_surv']}/16 ws={ev['ws_dist']}m/{ev['ws_end_h']}m/s/+{ev['ws_tp']}d")
                save_state(st)

    # =========================================================================
    # FINAL BUNDLE EVALUATION & REPORT
    # =========================================================================
    log("--- FINAL: End-to-End 50-Trial Bundle Verification & Report ---")
    new_json = WORK_DIR / "promoted_bundle.json"
    rc_n = subprocess.call([
        PY, str(TRAIN_DIR / "eval_master_bundle.py"), "--mode", "eval-bundle",
        "--getup", str(PROMO_DIR / "getup_policy.bin"), "--amp", str(PROMO_DIR / "amp_policy.bin"),
        "--recovery", str(PROMO_DIR / "recovery_policy.bin"), "--impact", str(PROMO_DIR / "impact_policy.bin"),
        "--stop", str(PROMO_DIR / "stop_policy.bin"), "--exits", str(LEGACY_EXITS),
        "--out", str(new_json),
    ], cwd=str(TRAIN_DIR))
    new_res = json.loads(new_json.read_text(encoding="utf-8")) if (rc_n == 0 and new_json.exists()) else None
    elapsed_h = (time.perf_counter() - t0) / 3600.0
    st["completed"] = datetime.now().isoformat()
    st["elapsed_hours"] = round(elapsed_h, 3)
    save_state(st)
    write_report(base_res, new_res, st, elapsed_h)
    log(f"=== 16-HOUR MASTER CAMPAIGN COMPLETE ({elapsed_h:.2f}h) | Report: {REPORT_FILE} ===")


if __name__ == "__main__":
    main()
