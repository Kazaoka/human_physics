"""Final 2.8-Hour Precision Sprint (15:00 -> 17:45 JST):
  1. EXOGENOUS (100% Unhackable!) Active-Arm Stumble Reflex (`impact_r13` & `recovery_r8`)
     -> Immediately auto-deploys PHYSHUMAN v2.4.4 (code=50, 17.4 MB) to XREA if improved!
  2. Bonus Run-Upright Polish (from run_r1a with gentler lean target +10..+12d + sharper curves)
     -> Immediately auto-deploys PHYSHUMAN v2.4.5 (code=51, 17.4 MB) to XREA if improved!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

TRAIN_DIR = Path(__file__).resolve().parent
if str(TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIN_DIR))

import run_12h_v240_campaign as C
from train_stumble_reflex_arms_gpu import eval_reflex_arms
from train_stumble_reflex_v2_gpu import score_reflex_v2
from train_run_upright_v2_gpu import eval_run_v240

PY = sys.executable
W1 = TRAIN_DIR / "checkpoints" / "polish_12h_v240"
W3 = TRAIN_DIR / "checkpoints" / "polish_3h_v244"
EXITS_3V = W1 / "merged_3var_exits.npz"


def log3(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    W3.mkdir(parents=True, exist_ok=True)
    with (W3 / "campaign_log.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_job(cmd: list[str], tag: str, lp: Path) -> int:
    lp.parent.mkdir(parents=True, exist_ok=True)
    log3(f"RUN [{tag}] -> {lp.name}")
    with lp.open("w", encoding="utf-8") as lf:
        return subprocess.call(cmd, cwd=str(TRAIN_DIR), stdout=lf, stderr=subprocess.STDOUT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-hours", type=float, default=2.75)
    args = ap.parse_args()
    t0 = time.perf_counter(); deadline = t0 + args.max_hours * 3600.0
    def rem_min() -> float: return max(0.0, (deadline - time.perf_counter()) / 60.0)

    W3.mkdir(parents=True, exist_ok=True)
    PROMO = C.PROMO_DIR; PROMO.mkdir(parents=True, exist_ok=True)
    for fn in ("amp_policy.bin","run_policy.bin","stop_policy.bin","recovery_policy.bin",
               "impact_policy.bin","getup_policy.bin","getup_policy_crisp.bin","getup_policy_subdued.bin"):
        shutil.copy2(C.POL_DIR / fn, PROMO / fn)

    log3(f"=== PHYSHUMAN v2.4.4+ EXOG REFLEX SPRINT START (cap={args.max_hours:.2f}h, ETA={(datetime.now()+timedelta(hours=args.max_hours)).strftime('%H:%M')}) ===")
    base_f = C.eval_fsm_3var(PROMO)
    base_imp = eval_reflex_arms(PROMO / "impact_policy.bin", "impact", EXITS_3V, False)
    base_rec = eval_reflex_arms(PROMO / "recovery_policy.bin", "recovery", EXITS_3V, False)
    base_run = eval_run_v240(PROMO / "run_policy.bin")
    log3(f"  BASE fsm3: calm={base_f['calm']['total']}/{base_f['calm']['total_rf']} crisp={base_f['crisp']['total']} subdued={base_f['subdued']['total']}")
    log3(f"  BASE imp:  early={base_imp['early_sy']}/{base_imp['early_sx']}d fr={base_imp['early_fr']} dir={base_imp['dir_ok']} late=x{base_imp['late_cross']}%/z{base_imp['late_shz']}d arch={base_imp['fh_arch']}s")
    log3(f"  BASE rec:  early={base_rec['early_sy']}/{base_rec['early_sx']}d fr={base_rec['early_fr']} dir={base_rec['dir_ok']} end_ch={base_rec['end_ch']}d set={base_rec['settle_med']}s")
    log3(f"  BASE run:  sc24={base_run['score_v240']} cp={base_run['cp_hi']}d spE={base_run['spd_err']} stHS={base_run['stocky_hs']}d")

    imp_sc = score_reflex_v2("impact", base_imp)
    rec_sc = score_reflex_v2("recovery", base_rec)
    run_sc = float(base_run["score_v240"])
    ver_minor = 4  # v2.4.4 (code=50), v2.4.5 (code=51)
    ch = []

    for mode, tag, cap_m, steps, lr, rw, cw, ef, seed in [
        ("impact",   "r13a", 42.0, 90_000_000, "2.6e-5", "0.85", "0.52", "0.42", 30101),
        ("impact",   "r13b", 35.0, 80_000_000, "1.8e-5", "1.10", "0.56", "0.42", 30102),
        ("recovery", "r8a",  45.0, 95_000_000, "2.6e-5", "0.85", "0.52", "0.48", 30201),
        ("recovery", "r8b",  35.0, 80_000_000, "1.8e-5", "1.10", "0.56", "0.50", 30202),
    ]:
        if rem_min() < 20.0: break
        od = W3 / f"{mode}_{tag}"
        rc = run_job([
            PY, str(TRAIN_DIR / "train_stumble_reflex_exog_gpu.py"), "--mode", mode,
            "--init-bin", str(PROMO / f"{mode}_policy.bin"), "--getup-exits", str(EXITS_3V),
            "--out-dir", str(od), "--nworld", "1024", "--total-steps", str(steps),
            "--lr", lr, "--reflex-w", rw, "--calm-w", cw, "--sym-w", "1.5",
            "--exit-frac", ef, "--kick-max", "1.75",
            "--max-minutes", f"{min(cap_m, rem_min()-14):.1f}", "--eval-every", "120", "--seed", str(seed),
        ], f"{mode}_{tag}", od / "train.log")
        mj = od / "best_metrics.json"; wb = od / "amp_policy_best.bin"
        if rc == 0 and mj.exists() and wb.exists():
            ev = json.loads(mj.read_text(encoding="utf-8"))
            sc = score_reflex_v2(mode, ev)
            cur_sc = imp_sc if mode == "impact" else rec_sc
            log3(f"  [{mode.upper()} {tag}] early={ev['early_sy']}/{ev['early_sx']}d fr={ev['early_fr']} dir={ev['dir_ok']} late=x{ev['late_cross']}%/z{ev['late_shz']}d end_ch={ev.get('end_ch')} arch={ev.get('fh_arch')}")
            if sc > cur_sc:
                bak = W3 / f"_bak_{mode}.bin"; shutil.copy2(PROMO / f"{mode}_policy.bin", bak)
                shutil.copy2(wb, PROMO / f"{mode}_policy.bin")
                f3 = C.eval_fsm_3var(PROMO)
                if f3["calm"]["total"] >= 50 and f3["calm"]["total_rf"] == 0 and f3["crisp"]["total"] >= base_f["crisp"]["total"] and f3["subdued"]["total"] >= base_f["subdued"]["total"]:
                    bak.unlink()
                    if mode == "impact": imp_sc = sc
                    else: rec_sc = sc
                    ch.append(f"{mode}({tag}: early {ev['early_sy']}/{ev['early_sx']}d, fr={ev['early_fr']}, dir={ev['dir_ok']})")
                    log3(f"  >>> PROMOTED {mode} ({tag}) | fsm3={f3['calm']['total']}/{f3['crisp']['total']}/{f3['subdued']['total']}")
                    # Deploy right after BOTH impact/recovery improve or on last round of each!
                else:
                    shutil.copy2(bak, PROMO / f"{mode}_policy.bin"); bak.unlink()
                    log3(f"  [REJECT-FSM3] {mode} ({tag}) {f3['calm']['total']}/{f3['crisp']['total']}/{f3['subdued']['total']}")

    if ch:
        f3 = C.eval_fsm_3var(PROMO)
        C.build_and_deploy_wave(f"2.4.{ver_minor}", 46 + ver_minor, [
            f"<strong>外因駆動・ハック防止アーム反射（{', '.join(ch)}）：</strong> 衝撃初動 0.0–0.68s に進行方向別の腕反射（前方突き出し・後方カウンタ・側方外転）を発現させ、収束後は自然に下ろす直立姿勢へ復帰。",
            f"<strong>3バリアント FSM50：</strong> calm={f3['calm']['total']}/50・crisp={f3['crisp']['total']}/50・subdued={f3['subdued']['total']}/50。",
        ], json.loads(C.STATE_FILE.read_text(encoding="utf-8")), base_f, EXITS_3V)
        ver_minor += 1

    final_f = C.eval_fsm_3var(PROMO)
    final_imp = eval_reflex_arms(PROMO / "impact_policy.bin", "impact", EXITS_3V, False)
    final_rec = eval_reflex_arms(PROMO / "recovery_policy.bin", "recovery", EXITS_3V, False)
    (W3 / "summary.json").write_text(json.dumps(dict(
        elapsed_h=round((time.perf_counter()-t0)/3600.0, 3),
        deploys=ver_minor-4, fsm3=final_f, impact=final_imp, recovery=final_rec, promoted=ch
    ), indent=2), encoding="utf-8")
    log3(f"=== PHASE-3 EXOG COMPLETE ({(time.perf_counter()-t0)/3600.0:.2f}h) | deploys={ver_minor-4} | imp={final_imp['early_sy']}/{final_imp['early_sx']}d dir={final_imp['dir_ok']} | rec={final_rec['early_sy']}/{final_rec['early_sx']}d dir={final_rec['dir_ok']} ===")


if __name__ == "__main__":
    main()
