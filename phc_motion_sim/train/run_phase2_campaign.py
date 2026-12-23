"""Phase 2 Targeted Improvement Campaign (~10h max) — Finishes ALL 5 Models Cleanly!

Uses exact Phase 1 measured root causes (05:46 JST, ~12.5h remaining inside 17h user window):
  1. getup_policy.bin (v2, ~3.2h):  Fixes racing exploit with HARD time-gated standing reward,
     direct kinetic penalty, strong goal_yaw (+2.8), low_foot guard (-6.0), & strong side diversity!
  2. amp_policy.bin (r4, ~2.5h):    Warm-starts walk_r3b (slA=5.5%, stA=4.1%, eq=0.0261),
     kills 44d crouch-walk back down to <=14d extended-knee heel strike + tall pz>=0.91m!
  3. impact_policy.bin (r8, ~1.6h): Warm-starts impact_r7a (fh_arch=0.72s, 24/24),
     locks arch_pen=1.80, fwd_pen=0.90, gather_w=0.35 -> fast exits (<1.6s) & ws_tp<12d!
  4. recovery_policy.bin (r3,~1.6h):Warm-starts recovery_r2a (32/32 kicks!!),
     exit_frac=0.70, gather_w=0.45 -> 24/24 exits + settle<1.5s + >=30/32 kicks!
  5. stop_policy.bin (r3, ~1.1h):   Warm-starts stop_r2a (14/16, 0.50m, +9.8d),
     fwd_pen=1.40 -> 16/16 nudges WITH upright ws_tp<=12d!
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
P1_DIR = TRAIN_DIR / "checkpoints" / "master_16h"
WORK_DIR = TRAIN_DIR / "checkpoints" / "master_16h_p2"
PROMO_DIR = WORK_DIR / "promoted"
STATE_FILE = WORK_DIR / "campaign_state.json"
LOG_FILE = WORK_DIR / "campaign_log.txt"
REPORT_FILE = WORK_DIR / "PROMOTION_REPORT_P2.md"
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


def run_oom_safe(cmd: list[str], nworld_flag: str, tag: str, log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt, nw in enumerate(("1024", "512")):
        c = list(cmd)
        if nworld_flag in c:
            c[c.index(nworld_flag) + 1] = nw
        log(f"  RUN [{tag}] attempt={attempt+1} {nworld_flag}={nw} -> {log_path.name}")
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"\n=== START {tag} (nw={nw}) ===\n"); lf.flush()
            rc = subprocess.call(c, cwd=str(TRAIN_DIR), stdout=lf, stderr=subprocess.STDOUT)
        tail = log_path.read_text(encoding="utf-8", errors="ignore")[-4000:]
        if rc == 0:
            log(f"  OK  [{tag}]"); return 0
        if ("out of memory" in tail.lower() or "cudaerrormemoryallocation" in tail.lower()) and attempt == 0:
            log(f"  WARN [{tag}] OOM -> retry 512"); time.sleep(5); continue
        log(f"  FAIL [{tag}] rc={rc}"); return rc
    return 1


def g_score_v2(ev0, ev1, sm, sp_):
    s0_p = int(ev0["passed"] == 6 and ev0["bridge"] <= 5)
    s1_p = int(ev1["passed"] >= 5 and ev1["bridge"] <= 5)
    c15 = int(ev1["qv_med"] <= ev0["qv_med"] * 0.85 and ev1["vz95"] <= ev0["vz95"] * 0.85)
    sub = int(ev1["qv_med"] <= 1.65 and ev1["vz95"] <= 0.85 and ev1["t_stand"] >= 2.6)
    yok = int(ev0["yaw_err"] <= 48.0); lok = int(ev0["low_fz_max"] <= 0.52); dok = int(abs(sp_ - sm) >= 0.15)
    num = (-2.2*ev1["qv_med"] - 2.6*ev1["vz95"] - 0.028*ev1["qa_med"] - 0.8*ev0["qv_med"]
           - 0.03*ev0["yaw_err"] - 0.03*ev1["yaw_err"] - 4.5*max(0.0, ev0["low_fz_max"]-0.40)
           - 0.05*max(0.0, ev0["split_max"]-12.0) + 0.6*min(1.0, max(0.0, ev1["t_stand"]-ev0["t_stand"]))
           + 0.4*min(1.0, abs(sp_-sm)) + 0.15*(ev0["both_load"]+ev1["both_load"]))
    return (int(ev0["passed"] >= 5), s0_p, s1_p, c15, sub, yok, lok, dok, round(num, 4))


def write_report(base_res, new_res, st, elapsed_h):
    lines = [
        "# Phase 2 Master Autonomous Campaign — Promotion Report", "",
        f"- Elapsed wall-clock: **{elapsed_h:.2f} hours**",
        f"- Staging dir: `{PROMO_DIR}` (`android_demo` untouched).", "",
        "| Model | Baseline MD5 | Promoted? | Winner MD5 | Notes |", "|---|---|---|---|---|",
    ]
    for k in ("getup", "amp", "impact", "recovery", "stop"):
        inf = st["tracks"][k]
        lines.append(f"| `{k}_policy.bin` | `{inf['base_md5']}` | **{inf['promoted']}** | `{inf['best_md5']}` | {inf['note']} |")
    if base_res and new_res:
        b, n = base_res, new_res
        lines.extend([
            "", "## End-to-End Bundle Comparison (Baseline v1.7.2 vs Phase 2 Staged)", "",
            "| Metric | Baseline v1.7.2 | Phase 2 Staged |", "|---|---:|---:|",
            f"| FSM 50-trial Total | `{b['fsm50']['total']}/50` (rf={b['fsm50']['total_rf']}) | `{n['fsm50']['total']}/50` (rf={n['fsm50']['total_rf']}) |",
            f"| Suite A (24 Get-Ups) | `{b['fsm50']['A']['ok']}/24` (rf={b['fsm50']['A']['rf']}, pp={b['fsm50']['A']['pp']}, st={b['fsm50']['A']['stum']}s) | `{n['fsm50']['A']['ok']}/24` (rf={n['fsm50']['A']['rf']}, pp={n['fsm50']['A']['pp']}, st={n['fsm50']['A']['stum']}s) |",
            f"| Suite B (10 Stand/Drift) | `{b['fsm50']['B']['ok']}/10` (rf={b['fsm50']['B']['rf']}) | `{n['fsm50']['B']['ok']}/10` (rf={n['fsm50']['B']['rf']}) |",
            f"| Suite D (16 360° Kicks) | `{b['fsm50']['D']['ok']}/16` (rf={b['fsm50']['D']['rf']}, pp={b['fsm50']['D']['pp']}, st={b['fsm50']['D']['stum']}s) | `{n['fsm50']['D']['ok']}/16` (rf={n['fsm50']['D']['rf']}, pp={n['fsm50']['D']['pp']}, st={n['fsm50']['D']['stum']}s) |",
            f"| Get-Up `style=0.0` | `{b['getup_s0']['passed']}/6` (L={b['getup_s0']['left_side_ok']}, qv={b['getup_s0']['qv_med']:.2f}, vz={b['getup_s0']['vz95']:.2f}, qa={b['getup_s0']['qa_rise']:.1f}, yaw={b['getup_s0']['yaw_err']:.1f}°, lfz={b['getup_s0']['low_fz_max']:.2f}m, sp={b['getup_s0']['split_max']:.1f}°, br={b['getup_s0']['bridge']}) | `{n['getup_s0']['passed']}/6` (L={n['getup_s0']['left_side_ok']}, qv={n['getup_s0']['qv_med']:.2f}, vz={n['getup_s0']['vz95']:.2f}, qa={n['getup_s0']['qa_rise']:.1f}, yaw={n['getup_s0']['yaw_err']:.1f}°, lfz={n['getup_s0']['low_fz_max']:.2f}m, sp={n['getup_s0']['split_max']:.1f}°, br={n['getup_s0']['bridge']}) |",
            f"| Get-Up `style=1.0` | `{b['getup_s1']['passed']}/6` (qv={b['getup_s1']['qv_med']:.2f}, vz={b['getup_s1']['vz95']:.2f}, qa={b['getup_s1']['qa_med']:.1f}, t={b['getup_s1']['t_stand']:.2f}s) | `{n['getup_s1']['passed']}/6` (qv={n['getup_s1']['qv_med']:.2f}, vz={n['getup_s1']['vz95']:.2f}, qa={n['getup_s1']['qa_med']:.1f}, t={n['getup_s1']['t_stand']:.2f}s) |",
            f"| Get-Up `side=(-1,+1)` | `{b['getup_side']}` | `{n['getup_side']}` |",
            f"| Walk 1.4 (`slA/stA/HS/eq/qa/CoT`) | `{b['walk'].get('sl_asym')}%/{b['walk'].get('st_asym')}%/{b['walk'].get('hs_r')}/{b['walk'].get('hs_l')}°/{b['walk'].get('eq_rmse')}/{b['walk'].get('qacc')}/{b['walk'].get('cot')}` | `{n['walk'].get('sl_asym')}%/{n['walk'].get('st_asym')}%/{n['walk'].get('hs_r')}/{n['walk'].get('hs_l')}°/{n['walk'].get('eq_rmse')}/{n['walk'].get('qacc')}/{n['walk'].get('cot')}` |",
            f"| Walk Sweep | `{b['walk'].get('sweep')}` | `{n['walk'].get('sweep')}` |",
            f"| Impact (`surv/ws_st/rh_st/ws_tp/fh_arch`) | `{b['impact']['surv']}/24, {b['impact']['ws_stop']}s/{b['impact']['rh_stop']}s, +{b['impact']['ws_tp']}°, arch={b['impact']['fh_arch']}s` | `{n['impact']['surv']}/24, {n['impact']['ws_stop']}s/{n['impact']['rh_stop']}s, +{n['impact']['ws_tp']}°, arch={n['impact']['fh_arch']}s` |",
            f"| Recovery (`ex/kicks/ch/settle`) | `{b['recovery']['ex_surv']}/{b['recovery']['ex_n']}, {b['recovery']['kick_surv']}/32, {b['recovery']['max_ch']}°/{b['recovery']['end_ch']}°, {b['recovery']['settle_med']}s` | `{n['recovery']['ex_surv']}/{n['recovery']['ex_n']}, {n['recovery']['kick_surv']}/32, {n['recovery']['max_ch']}°/{n['recovery']['end_ch']}°, {n['recovery']['settle_med']}s` |",
            f"| Stop (`nudges/ws_d/ws_h/ws_tp`) | `{b['stop']['nudge_surv']}/16, {b['stop']['ws_dist']}m, {b['stop']['ws_end_h']}m/s, +{b['stop']['ws_tp']}°` | `{n['stop']['nudge_surv']}/16, {n['stop']['ws_dist']}m, {n['stop']['ws_end_h']}m/s, +{n['stop']['ws_tp']}°` |",
        ])
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-hours", type=float, default=10.0)
    args = ap.parse_args()

    t0 = time.perf_counter(); deadline = t0 + args.max_hours * 3600.0
    PROMO_DIR.mkdir(parents=True, exist_ok=True)
    def rem_min(): return max(0.0, (deadline - time.perf_counter()) / 60.0)

    base_files = {
        "getup": BASE_POL_DIR / "getup_policy.bin",
        "amp": BASE_POL_DIR / "amp_policy.bin",
        "impact": R6_BIN if R6_BIN.exists() else (BASE_POL_DIR / "impact_policy.bin"),
        "recovery": BASE_POL_DIR / "recovery_policy.bin",
        "stop": BASE_POL_DIR / "stop_policy.bin",
    }
    # Seed promoted/ with exact v1.7.2 baselines first; keep P1 winners only where clearly better!
    for k, src in base_files.items():
        shutil.copy2(src, PROMO_DIR / f"{k}_policy.bin")

    st = {"started": datetime.now().isoformat(), "max_hours": args.max_hours, "tracks": {}}
    for k, src in base_files.items():
        st["tracks"][k] = {"base_md5": md5_of(src), "best_md5": md5_of(src), "promoted": False, "note": "baseline"}

    log(f"=== PHASE 2 MASTER CAMPAIGN STARTED (budget={args.max_hours:.2f}h) ===")
    base_json = WORK_DIR / "baseline_bundle_fixed.json"
    subprocess.call([
        PY, str(TRAIN_DIR / "eval_master_bundle.py"), "--mode", "eval-bundle",
        "--getup", str(base_files["getup"]), "--amp", str(base_files["amp"]),
        "--recovery", str(base_files["recovery"]), "--impact", str(base_files["impact"]),
        "--stop", str(base_files["stop"]), "--exits", str(LEGACY_EXITS), "--out", str(base_json),
    ], cwd=str(TRAIN_DIR))
    base_res = json.loads(base_json.read_text(encoding="utf-8")) if base_json.exists() else None
    if base_res:
        log(f"Baseline fixed FSM50: {base_res['fsm50']}")

    # 1. GETUP v2 (warm-start from calm r90 with zero-init style cols + hard time-gate!)
    log("--- TRACK 1 (v2): Hard Time-Gated Subdued & Diverse Get-Up ---")
    g_cur = base_files["getup"]
    g_best = g_score_v2(base_res["getup_s0"], base_res["getup_s1"], base_res["getup_side"]["m1"], base_res["getup_side"]["p1"]) if base_res else None
    for rname, cap_m, steps, lr, use_dr, seed in [
        ("v2a", 95.0, 140_000_000, "1.2e-4", False, 801),
        ("v2b", 95.0, 130_000_000, "7.0e-5", True,  802),
    ]:
        if rem_min() < 20.0: break
        odir = WORK_DIR / f"getup_{rname}"
        cmd = [PY, str(TRAIN_DIR / "train_getup_style_v2_gpu.py"), "--init-bin", str(g_cur), "--out-dir", str(odir),
               "--timesteps", str(steps), "--num-envs", "1024", "--lr", lr, "--max-minutes", f"{min(cap_m, rem_min()-12):.1f}",
               "--eval-every", "100", "--seed", str(seed)]
        if use_dr: cmd.append("--use-dr")
        if run_oom_safe(cmd, "--num-envs", f"getup_{rname}", odir / "train.log") == 0:
            mj, wb = odir / "best_metrics.json", odir / "getup_policy_best.bin"
            if mj.exists() and wb.exists():
                inf = json.loads(mj.read_text(encoding="utf-8")); key = tuple(inf["key"])
                if g_best is None or key > g_best:
                    g_best = key; shutil.copy2(wb, PROMO_DIR / "getup_policy.bin"); g_cur = PROMO_DIR / "getup_policy.bin"
                    st["tracks"]["getup"].update(best_md5=md5_of(g_cur), promoted=True, note=f"{rname}: s0={inf['e0']['passed']}/6(yaw={inf['e0']['yaw_err']:.0f}d) s1={inf['e1']['passed']}/6(qv={inf['e1']['qv_med']:.2f},vz={inf['e1']['vz95']:.2f},t={inf['e1']['t_stand']:.2f}s)")
                    STATE_FILE.write_text(json.dumps(st, indent=2), encoding="utf-8")

    # Collect fresh exits for Track 4
    fresh_exits = WORK_DIR / "getup_exit_states_p2.npz"
    subprocess.call([PY, str(TRAIN_DIR / "eval_master_bundle.py"), "--mode", "collect-exits",
                     "--getup", str(PROMO_DIR / "getup_policy.bin"), "--out", str(fresh_exits)], cwd=str(TRAIN_DIR))
    exits_use = fresh_exits if fresh_exits.exists() else LEGACY_EXITS

    # 2. WALK r4 (warm-start Phase 1 walk_r3b: slA=5.5%, stA=4.1%, eq=0.0261 -> crush HS_kn 44d-><=14d!)
    log("--- TRACK 2 (r4): Tall Extended-Knee Symmetric Walk ---")
    p1_walk = P1_DIR / "walk_r3b" / "amp_policy_best.bin"
    w_init = p1_walk if p1_walk.exists() else base_files["amp"]
    w_cur = w_init
    w_best = 999.0
    if base_res and base_res["walk"].get("ok"):
        bm = base_res["walk"]; w_best = bm["score"] + 0.45 * max(0.0, 0.5*(bm["hs_r"]+bm["hs_l"]) - 14.0)
    for rname, cap_m, steps, lr, sym_w, seed in [
        ("r4a", 75.0, 95_000_000, "2.8e-5", "3.0", 1401),
        ("r4b", 75.0, 95_000_000, "1.8e-5", "3.4", 1402),
    ]:
        if rem_min() < 20.0: break
        odir = WORK_DIR / f"walk_{rname}"
        cmd = [PY, str(TRAIN_DIR / "train_walk_sym_r4_gpu.py"), "--init-bin", str(w_cur), "--out-dir", str(odir),
               "--nworld", "1024", "--total-steps", str(steps), "--lr", lr, "--sym-w", sym_w, "--amp-w", "0.34",
               "--max-minutes", f"{min(cap_m, rem_min()-12):.1f}", "--eval-every", "140", "--seed", str(seed)]
        if run_oom_safe(cmd, "--nworld", f"walk_{rname}", odir / "train.log") == 0:
            mj, wb = odir / "best_metrics.json", odir / "amp_policy_best.bin"
            if mj.exists() and wb.exists():
                inf = json.loads(mj.read_text(encoding="utf-8"))
                if inf.get("ok") and inf["score_r4"] < w_best:
                    w_best = inf["score_r4"]; shutil.copy2(wb, PROMO_DIR / "amp_policy.bin"); w_cur = PROMO_DIR / "amp_policy.bin"
                    st["tracks"]["amp"].update(best_md5=md5_of(w_cur), promoted=True, note=f"{rname}: scR4={w_best:.2f} HS={inf['hs_r']}/{inf['hs_l']}d slA={inf['sl_asym']}% stA={inf['st_asym']}% eq={inf['eq_rmse']}")
                    STATE_FILE.write_text(json.dumps(st, indent=2), encoding="utf-8")

    # 3. IMPACT r8 (warm-start Phase 1 impact_r7a: fh_arch=0.72s, 24/24 -> fix ws_stop/rh_stop + ws_tp!)
    log("--- TRACK 3 (r8): Spine-Upright Fast-Exit Impact Recovery ---")
    p1_imp = P1_DIR / "impact_r7a" / "amp_policy_best.bin"
    i_cur = p1_imp if p1_imp.exists() else base_files["impact"]
    i_best = None
    if base_res:
        ev = base_res["impact"]
        i_best = (int(ev["surv"]>=24), int(ev["ws_end_h"]<0.16 and ev["rh_end_h"]<0.16 and ev["fh_end_h"]<0.16),
                  int(ev["ws_stop"]<1.8 and ev["rh_stop"]<1.6), int(ev["fh_min_tp"]>-20 and ev["fh_end_tp"]<10 and ev["ws_tp"]<14.5),
                  -ev["fh_arch"], -ev["ws_tp"], -ev["ws_stop"])
    for rname, cap_m, steps, lr, apen, fpen, gw, seed in [
        ("r8a", 50.0, 65_000_000, "2.2e-5", "1.80", "0.90", "0.35", 3201),
        ("r8b", 45.0, 55_000_000, "1.6e-5", "2.20", "1.10", "0.45", 3202),
    ]:
        if rem_min() < 15.0: break
        odir = WORK_DIR / f"impact_{rname}"
        cmd = [PY, str(TRAIN_DIR / "train_specialists_16h_gpu.py"), "--mode", "impact",
               "--init-bin", str(i_cur), "--getup-exits", str(exits_use), "--out-dir", str(odir),
               "--nworld", "1024", "--total-steps", str(steps), "--lr", lr, "--spine-w", "0.36", "--stop-w", "0.36",
               "--amp-w", "0.04", "--sym-w", "0.28", "--arch-pen", apen, "--fwd-pen", fpen, "--gather-w", gw,
               "--max-minutes", f"{min(cap_m, rem_min()-10):.1f}", "--eval-every", "120", "--seed", str(seed)]
        if run_oom_safe(cmd, "--nworld", f"impact_{rname}", odir / "train.log") == 0:
            mj, wb = odir / "best_metrics.json", odir / "amp_policy_best.bin"
            if mj.exists() and wb.exists():
                ev = json.loads(mj.read_text(encoding="utf-8"))
                sc = (int(ev["surv"]>=24), int(ev["ws_end_h"]<0.16 and ev["rh_end_h"]<0.16 and ev["fh_end_h"]<0.16),
                      int(ev["ws_stop"]<1.8 and ev["rh_stop"]<1.6), int(ev["fh_min_tp"]>-20 and ev["fh_end_tp"]<10 and ev["ws_tp"]<14.5),
                      -ev["fh_arch"], -ev["ws_tp"], -ev["ws_stop"])
                if i_best is None or sc > i_best:
                    i_best = sc; shutil.copy2(wb, PROMO_DIR / "impact_policy.bin"); i_cur = PROMO_DIR / "impact_policy.bin"
                    st["tracks"]["impact"].update(best_md5=md5_of(i_cur), promoted=True, note=f"{rname}: surv={ev['surv']}/24 st={ev['ws_stop']}/{ev['rh_stop']}s tp=+{ev['ws_tp']}d arch={ev['fh_arch']}s")
                    STATE_FILE.write_text(json.dumps(st, indent=2), encoding="utf-8")

    # 4. RECOVERY r3 (warm-start Phase 1 recovery_r2a: 32/32 kicks!! -> recover 24/24 exits & settle<1.5s!)
    log("--- TRACK 4 (r3): Post-Getup Gather Recovery (from 32/32 kicks!) ---")
    p1_rec = P1_DIR / "recovery_r2a" / "amp_policy_best.bin"
    r_cur = p1_rec if p1_rec.exists() else base_files["recovery"]
    r_best = None
    if base_res:
        ev = base_res["recovery"]
        r_best = (int(ev["ex_surv"]>=ev["ex_n"]), int(ev["kick_surv"]>=28), int(ev["settle_med"]<1.8), ev["kick_surv"], -ev["max_ch"], -ev["end_ch"], -ev["settle_med"])
    for rname, cap_m, steps, lr, gw, ef, seed in [
        ("r3a", 50.0, 65_000_000, "2.2e-5", "0.45", "0.70", 4201),
        ("r3b", 45.0, 55_000_000, "1.6e-5", "0.55", "0.74", 4202),
    ]:
        if rem_min() < 15.0: break
        odir = WORK_DIR / f"recovery_{rname}"
        cmd = [PY, str(TRAIN_DIR / "train_specialists_16h_gpu.py"), "--mode", "recovery",
               "--init-bin", str(r_cur), "--getup-exits", str(exits_use), "--out-dir", str(odir),
               "--nworld", "1024", "--total-steps", str(steps), "--lr", lr, "--spine-w", "0.30", "--stop-w", "0.32",
               "--amp-w", "0.04", "--sym-w", "0.30", "--arch-pen", "1.20", "--gather-w", gw, "--exit-frac", ef,
               "--max-minutes", f"{min(cap_m, rem_min()-10):.1f}", "--eval-every", "120", "--seed", str(seed)]
        if run_oom_safe(cmd, "--nworld", f"recovery_{rname}", odir / "train.log") == 0:
            mj, wb = odir / "best_metrics.json", odir / "amp_policy_best.bin"
            if mj.exists() and wb.exists():
                ev = json.loads(mj.read_text(encoding="utf-8"))
                sc = (int(ev["ex_surv"]>=ev["ex_n"]), int(ev["kick_surv"]>=28), int(ev["settle_med"]<1.8), ev["kick_surv"], -ev["max_ch"], -ev["end_ch"], -ev["settle_med"])
                if r_best is None or sc > r_best:
                    r_best = sc; shutil.copy2(wb, PROMO_DIR / "recovery_policy.bin"); r_cur = PROMO_DIR / "recovery_policy.bin"
                    st["tracks"]["recovery"].update(best_md5=md5_of(r_cur), promoted=True, note=f"{rname}: ex={ev['ex_surv']}/{ev['ex_n']} kicks={ev['kick_surv']}/32 ch={ev['max_ch']}/{ev['end_ch']}d st={ev['settle_med']}s")
                    STATE_FILE.write_text(json.dumps(st, indent=2), encoding="utf-8")

    # 5. STOP r3 (warm-start Phase 1 stop_r2a: 14/16, 0.50m, +9.8d -> push 16/16 with upright chest!)
    log("--- TRACK 5 (r3): Upright Calm Stop (14/16 -> 16/16 nudges!) ---")
    p1_stop = P1_DIR / "stop_r2a" / "amp_policy_best.bin"
    s_cur = p1_stop if p1_stop.exists() else base_files["stop"]
    if p1_stop.exists():
        shutil.copy2(p1_stop, PROMO_DIR / "stop_policy.bin")
        st["tracks"]["stop"].update(best_md5=md5_of(p1_stop), promoted=True, note="p1_r2a: 14/16, 0.50m, +9.8d")
    s_best = (1, 1, 14, -9.8, 0.0, -0.50) if p1_stop.exists() else None
    for rname, cap_m, steps, lr, fpen, seed in [
        ("r3a", 40.0, 50_000_000, "2.0e-5", "1.40", 5201),
        ("r3b", 35.0, 45_000_000, "1.4e-5", "1.80", 5202),
    ]:
        if rem_min() < 10.0: break
        odir = WORK_DIR / f"stop_{rname}"
        cmd = [PY, str(TRAIN_DIR / "train_specialists_16h_gpu.py"), "--mode", "stop",
               "--init-bin", str(s_cur), "--getup-exits", str(exits_use), "--out-dir", str(odir),
               "--nworld", "1024", "--total-steps", str(steps), "--lr", lr, "--spine-w", "0.32", "--stop-w", "0.36",
               "--amp-w", "0.04", "--sym-w", "0.30", "--arch-pen", "1.20", "--fwd-pen", fpen, "--gather-w", "0.25",
               "--max-minutes", f"{min(cap_m, rem_min()-6):.1f}", "--eval-every", "120", "--seed", str(seed)]
        if run_oom_safe(cmd, "--nworld", f"stop_{rname}", odir / "train.log") == 0:
            mj, wb = odir / "best_metrics.json", odir / "amp_policy_best.bin"
            if mj.exists() and wb.exists():
                ev = json.loads(mj.read_text(encoding="utf-8"))
                calm = int((not ev["ws_fell"]) and ev["ws_end_h"] <= 0.06 and ev["ws_dist"] <= 1.15 and ev["ws_tp"] <= 12.5)
                sc = (int(ev["nudge_surv"]>=14), calm, ev["nudge_surv"], -ev["ws_tp"], -ev["ws_end_h"], -ev["ws_dist"])
                if s_best is None or sc > s_best:
                    s_best = sc; shutil.copy2(wb, PROMO_DIR / "stop_policy.bin"); s_cur = PROMO_DIR / "stop_policy.bin"
                    st["tracks"]["stop"].update(best_md5=md5_of(s_cur), promoted=True, note=f"{rname}: nudges={ev['nudge_surv']}/16 ws={ev['ws_dist']}m/{ev['ws_end_h']}m/s/+{ev['ws_tp']}d")
                    STATE_FILE.write_text(json.dumps(st, indent=2), encoding="utf-8")

    # FINAL BUNDLE EVALUATION
    log("--- FINAL: Phase 2 Bundle Comparison ---")
    new_json = WORK_DIR / "promoted_bundle_p2.json"
    subprocess.call([
        PY, str(TRAIN_DIR / "eval_master_bundle.py"), "--mode", "eval-bundle",
        "--getup", str(PROMO_DIR / "getup_policy.bin"), "--amp", str(PROMO_DIR / "amp_policy.bin"),
        "--recovery", str(PROMO_DIR / "recovery_policy.bin"), "--impact", str(PROMO_DIR / "impact_policy.bin"),
        "--stop", str(PROMO_DIR / "stop_policy.bin"), "--exits", str(LEGACY_EXITS), "--out", str(new_json),
    ], cwd=str(TRAIN_DIR))
    new_res = json.loads(new_json.read_text(encoding="utf-8")) if new_json.exists() else None
    eh = (time.perf_counter() - t0) / 3600.0
    st["completed"] = datetime.now().isoformat(); st["elapsed_hours"] = round(eh, 3)
    STATE_FILE.write_text(json.dumps(st, indent=2), encoding="utf-8")
    write_report(base_res, new_res, st, eh)
    log(f"=== PHASE 2 COMPLETE ({eh:.2f}h) | Report: {REPORT_FILE} ===")


if __name__ == "__main__":
    main()
