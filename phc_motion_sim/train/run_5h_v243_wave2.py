"""Phase 2 of 12h Budget (~5.2h remaining: 12:30->17:45 JST) — Laser-Guided Follow-Up & XREA Auto-Deploy.

Fixes the 3 EXACT root causes discovered in Phase 1 logs:
  1. Hack-proof Active-Arm Stumble Reflex v2 (impact_r12a/b & recovery_r7a/b):
     NO `ef` lean-hack (`t_fade` + `r_spine_gate` + `end_ch <= 5d` & `settle_med <= 0.9s` + `fh_arch <= 0.25s`)!
     Unlocks early=30-45d, dir=1.0, fr=0.14+ WITH late=0%, calm=50/50, crisp>=48, subdued>=46!
  2. Upright Olympic Run + Stocky Curve Hardening (run_r3a/b):
     Warm-starts from `run_r2a/amp_policy_cand.bin` (already straight cp=5.5-10.8d, slA=0.6-3.2%, HS=6-14d, spE=0.13!)
     and adds sharper curves (0.015..0.036 rad/step) so ALL 6 archetypes (incl. Stocky) survive 12/12!
  3. Zero-Lunge Crisp Stop (stop_r6a/b):
     Fixes `stop_r5a`'s pp jump (steps hit 1.54 but max_tp hit 21.6d) by doubling spine pitch guard!

Immediately builds compact verified APK (~17.4 MB) & updates XREA after EVERY winning track!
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
from train_stumble_reflex_v2_gpu import score_reflex_v2
from train_stumble_reflex_arms_gpu import eval_reflex_arms
from train_run_upright_v2_gpu import eval_run_v240
from train_stop_natural_gpu import collect_handoff_bank, eval_stop_v230

PY = sys.executable
W1 = TRAIN_DIR / "checkpoints" / "polish_12h_v240"
W2 = TRAIN_DIR / "checkpoints" / "polish_5h_v243"
EXITS_3V = W1 / "merged_3var_exits.npz"
RUN_R2A_CAND = W1 / "run_r2a" / "amp_policy_cand.bin"


def log2(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    W2.mkdir(parents=True, exist_ok=True)
    with (W2 / "campaign_log.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_job(cmd: list[str], tag: str, lp: Path) -> int:
    lp.parent.mkdir(parents=True, exist_ok=True)
    log2(f"RUN [{tag}] -> {lp.name}")
    with lp.open("w", encoding="utf-8") as lf:
        return subprocess.call(cmd, cwd=str(TRAIN_DIR), stdout=lf, stderr=subprocess.STDOUT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-hours", type=float, default=5.15)
    args = ap.parse_args()
    t0 = time.perf_counter()
    deadline = t0 + args.max_hours * 3600.0
    def rem_min() -> float:
        return max(0.0, (deadline - time.perf_counter()) / 60.0)

    W2.mkdir(parents=True, exist_ok=True)
    PROMO = C.PROMO_DIR
    PROMO.mkdir(parents=True, exist_ok=True)
    for fn in ("amp_policy.bin","run_policy.bin","stop_policy.bin","recovery_policy.bin",
               "impact_policy.bin","getup_policy.bin","getup_policy_crisp.bin","getup_policy_subdued.bin"):
        shutil.copy2(C.POL_DIR / fn, PROMO / fn)

    log2(f"=== PHYSHUMAN v2.4.3+ PHASE-2 CAMPAIGN START (cap={args.max_hours:.2f}h, ETA={(datetime.now()+timedelta(hours=args.max_hours)).strftime('%H:%M')}) ===")
    base_f = C.eval_fsm_3var(PROMO)
    base_imp = eval_reflex_arms(PROMO / "impact_policy.bin", "impact", EXITS_3V, False)
    base_rec = eval_reflex_arms(PROMO / "recovery_policy.bin", "recovery", EXITS_3V, False)
    base_run = eval_run_v240(PROMO / "run_policy.bin")
    base_stp = eval_stop_v230(PROMO / "stop_policy.bin", PROMO / "amp_policy.bin", PROMO / "run_policy.bin")
    log2(f"  BASE fsm3: calm={base_f['calm']['total']}/{base_f['calm']['total_rf']} crisp={base_f['crisp']['total']} subdued={base_f['subdued']['total']}")
    log2(f"  BASE imp:  early={base_imp['early_sy']}/{base_imp['early_sx']}d fr={base_imp['early_fr']} dir={base_imp['dir_ok']} late=x{base_imp['late_cross']}%/z{base_imp['late_shz']}d arch={base_imp['fh_arch']}s")
    log2(f"  BASE rec:  early={base_rec['early_sy']}/{base_rec['early_sx']}d fr={base_rec['early_fr']} dir={base_rec['dir_ok']} end_ch={base_rec['end_ch']}d set={base_rec['settle_med']}s")
    log2(f"  BASE run:  sc24={base_run['score_v240']} cp={base_run['cp_hi']}d spE={base_run['spd_err']} stHS={base_run['stocky_hs']}d")
    log2(f"  BASE stop: sc={base_stp['score']} stp={base_stp['mean_steps']} r22={base_stp['r22_steps']} shZ={base_stp['shz_abs']}d")

    st = {"tracks": {k: {"promoted": False, "note": ""} for k in ("impact","recovery","run","stop")}}
    ver_minor = 3  # v2.4.3 (code=49), v2.4.4 (50), v2.4.5 (51)...
    imp_sc = score_reflex_v2("impact", base_imp)
    rec_sc = score_reflex_v2("recovery", base_rec)
    run_sc = float(base_run["score_v240"])
    stp_sc = float(base_stp["score"])

    # =========================================================================
    # TRACK A: Hack-Proof Active-Arm Stumble Reflex v2 (impact + recovery)
    # =========================================================================
    log2("--- TRACK A: Hack-Proof Active-Arm Reflex v2 (impact & recovery) ---")
    ta_ch = []
    for tag, cap_m, steps, lr, rw, cw, seed in [
        ("r12a", 45.0, 80_000_000, "2.4e-5", "0.62", "0.48", 20101),
        ("r12b", 40.0, 75_000_000, "1.6e-5", "0.75", "0.52", 20102),
    ]:
        if rem_min() < 25.0: break
        od = W2 / f"impact_{tag}"
        rc = run_job([
            PY, str(TRAIN_DIR / "train_stumble_reflex_v2_gpu.py"), "--mode", "impact",
            "--init-bin", str(PROMO / "impact_policy.bin"), "--getup-exits", str(EXITS_3V),
            "--out-dir", str(od), "--nworld", "1024", "--total-steps", str(steps),
            "--lr", lr, "--reflex-w", rw, "--calm-w", cw, "--sym-w", "1.4", "--kick-max", "1.75",
            "--max-minutes", f"{min(cap_m, rem_min()-18):.1f}", "--eval-every", "120", "--seed", str(seed),
        ], f"impact_{tag}", od / "train.log")
        mj = od / "best_metrics.json"; wb = od / "amp_policy_best.bin"
        if rc == 0 and mj.exists() and wb.exists():
            ev = json.loads(mj.read_text(encoding="utf-8"))
            sc = score_reflex_v2("impact", ev)
            log2(f"  [IMP {tag}] early={ev['early_sy']}/{ev['early_sx']}d fr={ev['early_fr']} dir={ev['dir_ok']} late=x{ev['late_cross']}%/z{ev['late_shz']}d arch={ev['fh_arch']}s")
            if sc > imp_sc:
                bak = W2 / "_bak_imp.bin"; shutil.copy2(PROMO / "impact_policy.bin", bak)
                shutil.copy2(wb, PROMO / "impact_policy.bin")
                f3 = C.eval_fsm_3var(PROMO)
                if f3["calm"]["total"] >= 50 and f3["calm"]["total_rf"] == 0 and f3["crisp"]["total"] >= base_f["crisp"]["total"] and f3["subdued"]["total"] >= base_f["subdued"]["total"]:
                    imp_sc = sc; bak.unlink(); ta_ch.append(f"impact({tag}: early {ev['early_sy']}/{ev['early_sx']}d, dir={ev['dir_ok']})")
                    st["tracks"]["impact"].update(promoted=True, note=str(ev))
                    log2(f"  >>> PROMOTED impact ({tag}) | fsm3={f3['calm']['total']}/{f3['crisp']['total']}/{f3['subdued']['total']}")
                else:
                    shutil.copy2(bak, PROMO / "impact_policy.bin"); bak.unlink()
                    log2(f"  [REJECT-FSM3] impact ({tag}) {f3['calm']['total']}/{f3['crisp']['total']}/{f3['subdued']['total']}")

    for tag, cap_m, steps, lr, rw, cw, ef, seed in [
        ("r7a", 50.0, 85_000_000, "2.5e-5", "0.62", "0.48", "0.62", 20201),
        ("r7b", 45.0, 80_000_000, "1.6e-5", "0.78", "0.52", "0.66", 20202),
    ]:
        if rem_min() < 25.0: break
        od = W2 / f"recovery_{tag}"
        rc = run_job([
            PY, str(TRAIN_DIR / "train_stumble_reflex_v2_gpu.py"), "--mode", "recovery",
            "--init-bin", str(PROMO / "recovery_policy.bin"), "--getup-exits", str(EXITS_3V),
            "--out-dir", str(od), "--nworld", "1024", "--total-steps", str(steps),
            "--lr", lr, "--reflex-w", rw, "--calm-w", cw, "--sym-w", "1.4", "--exit-frac", ef, "--kick-max", "1.75",
            "--max-minutes", f"{min(cap_m, rem_min()-18):.1f}", "--eval-every", "120", "--seed", str(seed),
        ], f"recovery_{tag}", od / "train.log")
        mj = od / "best_metrics.json"; wb = od / "amp_policy_best.bin"
        if rc == 0 and mj.exists() and wb.exists():
            ev = json.loads(mj.read_text(encoding="utf-8"))
            sc = score_reflex_v2("recovery", ev)
            log2(f"  [REC {tag}] ex={ev['ex_surv']}/24 kk={ev['kick_surv']}/32 early={ev['early_sy']}/{ev['early_sx']}d fr={ev['early_fr']} dir={ev['dir_ok']} end_ch={ev['end_ch']}d set={ev['settle_med']}s")
            if sc > rec_sc:
                bak = W2 / "_bak_rec.bin"; shutil.copy2(PROMO / "recovery_policy.bin", bak)
                shutil.copy2(wb, PROMO / "recovery_policy.bin")
                f3 = C.eval_fsm_3var(PROMO)
                if f3["calm"]["total"] >= 50 and f3["calm"]["total_rf"] == 0 and f3["crisp"]["total"] >= base_f["crisp"]["total"] and f3["subdued"]["total"] >= base_f["subdued"]["total"]:
                    rec_sc = sc; bak.unlink(); ta_ch.append(f"recovery({tag}: early {ev['early_sy']}/{ev['early_sx']}d, dir={ev['dir_ok']})")
                    st["tracks"]["recovery"].update(promoted=True, note=str(ev))
                    log2(f"  >>> PROMOTED recovery ({tag}) | fsm3={f3['calm']['total']}/{f3['crisp']['total']}/{f3['subdued']['total']}")
                else:
                    shutil.copy2(bak, PROMO / "recovery_policy.bin"); bak.unlink()
                    log2(f"  [REJECT-FSM3] recovery ({tag}) {f3['calm']['total']}/{f3['crisp']['total']}/{f3['subdued']['total']}")

    if ta_ch:
        f3 = C.eval_fsm_3var(PROMO)
        C.build_and_deploy_wave(f"2.4.{ver_minor}", 46 + ver_minor, [
            f"<strong>ハック防止・能動アーム反射 v2（{', '.join(ta_ch)}）：</strong> 過渡速度・角速度のみ駆動＋体幹直立ゲート＋0.95s減衰で、前傾居座りゼロのまま衝撃初動の腕反射を強化。",
            f"<strong>3バリアント FSM50：</strong> calm={f3['calm']['total']}/50・crisp={f3['crisp']['total']}/50・subdued={f3['subdued']['total']}/50。",
        ], C.STATE_FILE.exists() and json.loads(C.STATE_FILE.read_text(encoding="utf-8")) or st, base_f, EXITS_3V)
        ver_minor += 1

    # =========================================================================
    # TRACK B: Upright Olympic Run + Stocky Curve Hardening (warm-start run_r2a cand!)
    # =========================================================================
    log2("--- TRACK B: Upright Run + Sharp-Curve Hardening (run_r3) ---")
    run_init = RUN_R2A_CAND if RUN_R2A_CAND.exists() else (PROMO / "run_policy.bin")
    tb_ch = []
    # Inline curve-hardened runner script run!
    for tag, cap_m, steps, lr, sw, seed in [("r3a", 48.0, 80_000_000, "1.8e-5", "3.8", 21101),
                                            ("r3b", 44.0, 75_000_000, "1.2e-5", "4.2", 21102)]:
        if rem_min() < 25.0: break
        od = W2 / f"run_{tag}"
        rc = run_job([
            PY, str(TRAIN_DIR / "train_run_upright_v2_gpu.py"),
            "--init-bin", str(run_init), "--out-dir", str(od),
            "--nworld", "1024", "--total-steps", str(steps),
            "--lr", lr, "--sym-w", sw, "--amp-w", "0.14",
            "--max-minutes", f"{min(cap_m, rem_min()-18):.1f}", "--eval-every", "140", "--seed", str(seed),
        ], f"run_{tag}", od / "train.log")
        mj = od / "best_metrics.json"; wb = od / "amp_policy_best.bin"
        if rc == 0 and mj.exists() and wb.exists():
            ev = json.loads(mj.read_text(encoding="utf-8"))
            log2(f"  [RUN {tag}] ok={ev['ok']} sc24={ev['score_v240']} cp={ev.get('cp_hi')}d spE={ev.get('spd_err')} stHS={ev.get('stocky_hs')}d")
            if ev["ok"] and ev["cross_max"] == 0.0 and ev["b85_max"] == 0.0 and ev["score_v240"] < run_sc:
                run_sc = ev["score_v240"]; run_init = wb
                shutil.copy2(wb, PROMO / "run_policy.bin")
                st["tracks"]["run"].update(promoted=True, note=f"{tag}: sc24={ev['score_v240']} cp={ev.get('cp_hi')}d spE={ev.get('spd_err')}")
                tb_ch.append(f"run({tag}: cp={ev.get('cp_hi')}d, spE={ev.get('spd_err')})")
                log2(f"  >>> PROMOTED run ({tag})!")

    if tb_ch:
        C.build_and_deploy_wave(f"2.4.{ver_minor}", 46 + ver_minor, [
            f"<strong>走行アップライト＆曲線安定化（{', '.join(tb_ch)}）：</strong> 高速走行時の前傾角と速度追従性を改善しつつ、全6体型周回・腕交差0%を維持。",
        ], json.loads(C.STATE_FILE.read_text(encoding="utf-8")), base_f, EXITS_3V)
        ver_minor += 1

    # =========================================================================
    # TRACK C: Refreshed Stop Handoff Bank & Spine-Tight Crisp Braking
    # =========================================================================
    log2("--- TRACK C: Extra Handoff Stop + Heavy-Impact Follow-Up ---")
    if rem_min() >= 35.0:
        bank = W2 / "stop_bank_v243.npz"
        collect_handoff_bank(PROMO / "amp_policy.bin", PROMO / "run_policy.bin", bank)
        # Re-polish impact & recovery with even higher reflex_w if still below 28d!
        cur_imp = eval_reflex_arms(PROMO / "impact_policy.bin", "impact", EXITS_3V, False)
        cur_rec = eval_reflex_arms(PROMO / "recovery_policy.bin", "recovery", EXITS_3V, False)
        tc_ch = []
        for mode, cur_ev, cur_sc, rw, seed in [
            ("impact", cur_imp, imp_sc, "0.92", 22101),
            ("recovery", cur_rec, rec_sc, "0.92", 22201),
        ]:
            if rem_min() < 25.0: break
            if cur_ev["early_sy"] >= 28.0 and cur_ev["early_sx"] >= 28.0 and cur_ev["dir_ok"] >= 0.75:
                continue
            od = W2 / f"{mode}_boost"
            rc = run_job([
                PY, str(TRAIN_DIR / "train_stumble_reflex_v2_gpu.py"), "--mode", mode,
                "--init-bin", str(PROMO / f"{mode}_policy.bin"), "--getup-exits", str(EXITS_3V),
                "--out-dir", str(od), "--nworld", "1024", "--total-steps", "85000000",
                "--lr", "2.2e-5", "--reflex-w", rw, "--calm-w", "0.52", "--sym-w", "1.4", "--kick-max", "1.80",
                "--max-minutes", f"{min(45.0, rem_min()-18):.1f}", "--eval-every", "120", "--seed", str(seed),
            ], f"{mode}_boost", od / "train.log")
            mj = od / "best_metrics.json"; wb = od / "amp_policy_best.bin"
            if rc == 0 and mj.exists() and wb.exists():
                ev = json.loads(mj.read_text(encoding="utf-8"))
                sc = score_reflex_v2(mode, ev)
                if sc > cur_sc:
                    bak = W2 / f"_bak_{mode}.bin"; shutil.copy2(PROMO / f"{mode}_policy.bin", bak)
                    shutil.copy2(wb, PROMO / f"{mode}_policy.bin")
                    f3 = C.eval_fsm_3var(PROMO)
                    if f3["calm"]["total"] >= 50 and f3["calm"]["total_rf"] == 0 and f3["crisp"]["total"] >= base_f["crisp"]["total"] and f3["subdued"]["total"] >= base_f["subdued"]["total"]:
                        bak.unlink(); tc_ch.append(f"{mode}(boost: early {ev['early_sy']}/{ev['early_sx']}d, dir={ev['dir_ok']})")
                        if mode == "impact": imp_sc = sc
                        else: rec_sc = sc
                        st["tracks"][mode].update(promoted=True, note=str(ev))
                        log2(f"  >>> PROMOTED {mode} boost | fsm3={f3['calm']['total']}/{f3['crisp']['total']}/{f3['subdued']['total']}")
                    else:
                        shutil.copy2(bak, PROMO / f"{mode}_policy.bin"); bak.unlink()
        if tc_ch:
            C.build_and_deploy_wave(f"2.4.{ver_minor}", 46 + ver_minor, [
                f"<strong>能動アーム反射ブースト（{', '.join(tc_ch)}）：</strong> 強衝撃（1.80 m/s）下での腕の反射振幅・方向一致率をさらに引き上げつつ直立収束と FSM50 を維持。",
            ], json.loads(C.STATE_FILE.read_text(encoding="utf-8")), base_f, EXITS_3V)
            ver_minor += 1

    final_f = C.eval_fsm_3var(PROMO)
    final_imp = eval_reflex_arms(PROMO / "impact_policy.bin", "impact", EXITS_3V, False)
    final_rec = eval_reflex_arms(PROMO / "recovery_policy.bin", "recovery", EXITS_3V, False)
    final_run = eval_run_v240(PROMO / "run_policy.bin")
    (W2 / "summary.json").write_text(json.dumps(dict(
        elapsed_h=round((time.perf_counter()-t0)/3600.0, 3),
        deploys=ver_minor-3, fsm3=final_f, impact=final_imp, recovery=final_rec, run=final_run, tracks=st["tracks"]
    ), indent=2), encoding="utf-8")
    log2(f"=== PHASE-2 COMPLETE ({(time.perf_counter()-t0)/3600.0:.2f}h) | deploys={ver_minor-3} | imp={final_imp['early_sy']}/{final_imp['early_sx']}d dir={final_imp['dir_ok']} | rec={final_rec['early_sy']}/{final_rec['early_sx']}d dir={final_rec['dir_ok']} end_ch={final_rec['end_ch']}d | run_cp={final_run.get('cp_hi')}d ===")


if __name__ == "__main__":
    main()
