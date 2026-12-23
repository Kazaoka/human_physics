r"""Zero-AI-Credit 12-Hour Local Autonomous Multi-Stage Training & Pareto-Gate Orchestrator (CPU + GPU).

Runs completely on the local PC (RTX 3060 Ti GPU Warp 4.1 + Multi-Core CPU MuJoCo 4.1.0) for N rounds or H hours,
making deterministic, science-backed branching decisions after every stage using zero-blind-spot objective evaluators:
  - Track A (Get-Up Pure Physics):         pareto_gate_getup.py + audit_getup_biomechanics.py + audit_naturalness.py
  - Track B (Walk/Jog/Run/Turn Pure AMP):  pareto_gate.py       + audit_biomechanics.py

Every stage records a structured handover report to:
  - d:\human_physics\docs\AUTONOMOUS_RUN_LOG.md    (human + next-AI readable chronological report)
  - phc_motion_sim\train\autonomous_run_state.json (machine-readable state for resume / next AI)

12-Hour Alternating Macro-Cycle & Decision Trees (With Strict Circuit Breakers):
  [Track B — Walk/Jog/Run/Turn Zero-Limp Straight-Knee AMP]
    - Case B0 (GPU_AMP_EQUIVARIANT):
        Triggered when:
          (a) champion fails eq_ok (eq_rmse > 0.030, legCyc > 4.5d, or pelvZCyc > 5.0mm), OR
          (b) champion fails speed_ok (Walk < 1.15, Jog < 2.00, Run < 2.85 m/s, or lat_drift > 0.06 m/s), OR
          (c) CPU-ES stalled >= 3 rounds while Walk ic_knee_mean > 18 deg or soft_total > 12.0 (macro-cycle GPU jump).
        Warm-start source:
          * amp_v45_eq/amp_policy.bin (verified eq=0.0023, legCyc=0.4d, full speed 1.35/2.53/3.19) if current fails eq_ok/speed_ok
          * current champion otherwise (fine-tuning GPU jump with lower lr/std)
        Executes: train_amp_mc_gpu.py (45M, sym_weight=25, Straight-Knee Stance Economy + Muscle Physiology + Live CPU-Val)
                  -> immediately followed by 15s distill_equivariant.py --mode amp --init-bin (exact mirror projection!)
                  -> pareto_gate.py --promote.
        Circuit breaker: b0_gpu_fails >= 4 -> SKIP.
    - Case B1 (CPU_ES_AMP):
        Equivariance-locked & speed-locked CPU-ES (train_amp_cpu_es.py) with symptom-driven focus
        (symmetry_turn / knee_economy / smooth_power / balanced) and head -> last2 escalation + patience=5.
        Automatically runs 15s distill_equivariant.py snap-back after CPU-ES so mirror equivariance NEVER drifts!
        Circuit breaker: amp_stalls >= 3 (and GPU macro-cycle exhausted) or soft_total <= 5.0 -> SKIP.

  [Track A — Pure-Physics Human Get-Up]
    - Case A0 (GPU_GETUP_NATURAL):
        Triggered when total_bridge > 5 OR not lift_ok OR not posture_ok
        (Anti-Scorpion lowFz <= 0.42m, Soft-Knee knMin >= 0.5d, Symmetric Stand splitMax <= 16d, Goal-Yaw yawE <= 45d).
        Executes: train_getup_human_gpu.py (65M, assist-end-frac=0.35, Anti-Scorpion + Soft-Knee + Symmetric Stand
                  + Goal-Yaw + Muscle Physiology + Live CPU Gate). Uses single-stage 160D getup_policy.bin directly!
        Circuit breaker: a0_fails >= 4 -> fallback to CPU_ES_GETUP (posture_clean) or SKIP.
    - Case A1 (CPU_ES_GETUP):
        Symptom-driven CPU-ES (posture_clean / calm_muscle / sole_balance / zero_bridge / balanced)
        with head -> last2 escalation + patience=5.
        Circuit breaker: getup_stalls >= 3 or converged (posture_ok & lift_ok & soft <= 1.0 & qacc <= 50) -> SKIP.

  [Single-GPU Mutex + Parallel CPU+GPU Scheduling]
    - Never runs Track A GPU and Track B GPU simultaneously (alternates via state["gpu_turn"]).
    - Whenever one track uses GPU and the other uses CPU-ES, BOTH run concurrently (GPU + 10 CPU workers)!
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
TRAIN_DIR = ROOT / "train"
CKPT_DIR = TRAIN_DIR / "checkpoints"
PY_EXE = sys.executable

CHAMP_GETUP_JSON = TRAIN_DIR / "champion_getup.json"
CHAMP_AMP_JSON = TRAIN_DIR / "champion_amp.json"
STATE_JSON = TRAIN_DIR / "autonomous_run_state.json"
LOG_MD = REPO_ROOT / "docs" / "AUTONOMOUS_RUN_LOG.md"
SILVER_BULLET_AMP = CKPT_DIR / "amp_v45_eq" / "amp_policy.bin"


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_json(path: Path, default: dict) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return dict(default)


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def append_md(text: str) -> None:
    LOG_MD.parent.mkdir(parents=True, exist_ok=True)
    if not LOG_MD.exists():
        LOG_MD.write_text(
            "# Local Autonomous Training & Decision Log (For Next AI & User Handover)\n\n"
            "This file is automatically maintained by `phc_motion_sim/train/run_local_autonomous_loop.py`.\n"
            "Each entry records: the exact pre-defined decision rule triggered, command executed, "
            "before/after objective metrics, Pareto Gate verdict, and recommended next step.\n\n---\n",
            encoding="utf-8",
        )
    with LOG_MD.open("a", encoding="utf-8") as f:
        f.write(text)


def run_cmd(cmd: list[str], log_file: Path | None = None) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.perf_counter() - t0
    out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text(out, encoding="utf-8")
    return proc.returncode, out, dt


def eval_getup_gate(cand_bin: Path, promote: bool = False) -> tuple[bool, dict, str]:
    cmd = [PY_EXE, str(TRAIN_DIR / "pareto_gate_getup.py"), "--cand", str(cand_bin)]
    if promote:
        cmd.append("--promote")
    rc, out, _ = run_cmd(cmd)
    accepted = (rc == 0) and ("==> ACCEPT" in out)
    info = {"accepted": accepted, "rc": rc}
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("CAND "):
            info["cand_line"] = s
        elif s.startswith("--> X-RAY SUMMARY:"):
            info["xray_line"] = s
        elif s.startswith("--> GET-UP SUMMARY:"):
            info["nat_line"] = s
    return accepted, info, out


def eval_amp_gate(cand_bin: Path, promote: bool = False) -> tuple[bool, dict, str]:
    cmd = [PY_EXE, str(TRAIN_DIR / "pareto_gate.py"), "--cand", str(cand_bin)]
    if promote:
        cmd.append("--promote")
    rc, out, _ = run_cmd(cmd)
    accepted = (rc == 0) and ("==> ACCEPT" in out)
    info = {"accepted": accepted, "rc": rc}
    for line in out.splitlines():
        s = line.strip()
        if "soft_total=" in s and Path(cand_bin).parent.name in s:
            info["cand_line"] = s
        elif "gain " in s or "UPGRADE" in s or "ACCEPT first" in s:
            info["gain_line"] = s
    return accepted, info, out


def run_amp_distill(src_bin: Path, out_dir: Path, epochs: int = 40) -> tuple[int, float]:
    cmd = [
        PY_EXE, str(TRAIN_DIR / "distill_equivariant.py"),
        "--mode", "amp",
        "--init-bin", str(src_bin),
        "--out-dir", str(out_dir),
        "--epochs", str(epochs),
    ]
    rc, _out, dt = run_cmd(cmd, out_dir / "distill.log")
    return rc, dt


def _diagnose_getup_focus(champ: dict) -> tuple[str, str]:
    raw = champ.get("raw", {})
    qacc = float(raw.get("qacc", 0.0))
    qa_rise = float(champ.get("qa_rise", 0.0))
    unflat = float(raw.get("unflat", 0.0))
    unfull = float(raw.get("unfull", 0.0))
    bangs = float(raw.get("bangs", 0.0))
    low_fz = float(champ.get("max_low_foot_z", 0.0))
    min_kn = float(champ.get("min_end_knee", 5.0))
    split_max = float(champ.get("max_end_hip_split", 0.0))
    yaw_e = float(champ.get("yaw_err_deg", 0.0))
    if (not champ.get("posture_ok", True)) or low_fz > 0.34 or min_kn < 2.0 or split_max > 12.0 or yaw_e > 30.0:
        return (
            "posture_clean",
            f"lowFz={low_fz:.2f}m/knMin={min_kn:+.1f}d/split={split_max:.1f}d/yawE={yaw_e:.1f}d -> Anti-Scorpion + Soft-Knee + Symmetric Stand focus",
        )
    if qacc > 56.0 or qa_rise > 60.0:
        return "calm_muscle", f"qacc={qacc:.1f}/qa_rise={qa_rise:.1f} dominant -> Uno-Kawato RFD + Hill F-V + Power economy"
    if unflat > 4.5 or unfull > 7.5 or bangs > 3.2:
        return "sole_balance", f"unflat={unflat:.1f}/unfull={unfull:.1f}/bangs={bangs:.1f} dominant -> Quiet full-sole focus"
    return "balanced", "all sub-metrics balanced -> holistic muscle-economy & posture polish"


def _diagnose_amp_focus(champ: dict) -> tuple[str, str]:
    speeds = champ.get("speeds", {})
    crouch_z = 0.0
    smooth_z = 0.0
    limp_z = float(champ.get("turn", {}).get("sum", 0.0))
    limp_keys = (
        "eq_rmse", "leg_cyc_rmse", "arm_cyc_rmse", "pelvis_z_cyc_mm",
        "ic_knee_diff", "step_len_asym", "knee_mean_diff", "step_time_asym",
        "pelvis_roll_bias", "pelvis_z_asym_mm", "chest_roll_bias", "spine_yaw_bias",
        "foot_fwd_asym_cm", "ankle_mean_diff", "sh_abd_diff",
    )
    for sp_d in speeds.values():
        z = sp_d.get("z", {})
        crouch_z += float(z.get("ic_knee_mean", 0.0))
        smooth_z += float(z.get("qacc", 0.0)) + float(z.get("hf_pct", 0.0))
        limp_z += sum(float(z.get(k, 0.0)) for k in limp_keys)
    diag = f"crouchZ={crouch_z:.2f}, smoothZ={smooth_z:.2f}, limpTurnZ={limp_z:.2f}"
    if limp_z >= max(crouch_z, smooth_z) and limp_z > 2.0:
        return "symmetry_turn", f"{diag} -> Mirror-equivariance & turning symmetry focus"
    if crouch_z >= smooth_z and crouch_z > 1.5:
        return "knee_economy", f"{diag} -> Crowninshield quad-fatigue + CoT + straight-knee pendulum focus"
    if smooth_z > 1.5:
        return "smooth_power", f"{diag} -> Uno-Kawato Min Torque-Change + Hill F-V + qacc focus"
    return "balanced", f"{diag} -> Holistic biomechanics & CoT focus"


def decide_getup_action(champ: dict, state: dict) -> tuple[str, str, dict]:
    """Symptom-driven biomechanical decision tree for Track A (Get-Up) with GPU Natural-Posture + CPU-ES."""
    stalls = int(state.get("getup_stalls", 0))
    a0_fails = int(state.get("a0_fails", 0))
    sigma = float(state.get("getup_sigma", 0.0024))
    lr = float(state.get("getup_lr", 0.0008))
    seed = int(state.get("next_seed", 3001))
    soft = float(champ.get("soft_total", 99.0))
    lift_ok = bool(champ.get("lift_ok", False))
    posture_ok = bool(champ.get("posture_ok", False))
    total_bridge = int(champ.get("total_bridge", 999))
    m30 = int(champ.get("morph30", 0))
    qacc = float(champ.get("raw", {}).get("qacc", 999.0))
    qa_rise = float(champ.get("qa_rise", 999.0))

    # Case A0: Structural failure (bridge > 5, lift_ok=False, or posture_ok=False: Scorpion kick / hyperextended knees / split stand / yaw spin)
    if (total_bridge > 5) or (not lift_ok) or (not posture_ok):
        if a0_fails < 4:
            amp_w = [0.70, 0.55, 0.85, 0.65][a0_fails % 4]
            reason = (
                f"Case A0 (Visual Posture/Bridge Upgrade Needed: br={total_bridge}, lift_ok={lift_ok}, posture_ok={posture_ok} "
                f"[lowFz={champ.get('max_low_foot_z', 9.9):.2f}m, knMin={champ.get('min_end_knee', -9.9):+.1f}d, "
                f"split={champ.get('max_end_hip_split', 99):.1f}d, yawE={champ.get('yaw_err_deg', 999):.1f}d], GPU attempt {a0_fails+1}/4): "
                f"Training 90M GPU Human-GetUp PPO (Anti-Scorpion + Soft-Knee + Symmetric Stand + Both-Feet Squat RSI + Goal-Yaw + Muscle Physiology, amp_w={amp_w}, seed={seed})."
            )
            return "GPU_GETUP_NATURAL", reason, {"seed": seed, "timesteps": 65_000_000, "amp_weight": amp_w}
        if stalls >= 3:
            return (
                "SKIP",
                f"Case A0/A4 CIRCUIT BREAKER (a0_fails={a0_fails}/4 & CPU-ES stalls={stalls}/3): Skipping Track A cleanly.",
                {},
            )
        layers = "head" if stalls == 0 else "last2"
        reason = (
            f"Case A0-Fallback (a0_fails={a0_fails} reached; trying CPU-ES --focus posture_clean --layers {layers}, stalls={stalls}/3)."
        )
        return "CPU_ES_GETUP", reason, {
            "target_stage": "stage2", "focus": "posture_clean", "layers": layers,
            "sigma": sigma, "lr": lr, "gens": 140, "patience": 5, "seed": seed,
        }

    # Case A5: Fully converged on ALL hard + soft + visual posture gates!
    if lift_ok and posture_ok and m30 == 30 and soft <= 1.00 and qacc <= 50.0 and qa_rise <= 52.0:
        return (
            "SKIP",
            f"Case A5 (CONVERGED: soft={soft:.2f}, qacc={qacc:.1f}, qa_rise={qa_rise:.1f}, lift_ok=True, posture_ok=True, m30=30/30): Skipping Track A.",
            {},
        )

    if stalls >= 3:
        return (
            "SKIP",
            f"Case A4 CIRCUIT BREAKER / PLATEAU (stalls={stalls} at soft={soft:.2f}, lift_ok={lift_ok}, posture_ok={posture_ok}): Skipping Track A.",
            {},
        )

    layers = "head" if stalls == 0 else "last2"
    sig_use = sigma if stalls == 0 else (min(0.0032, max(0.0018, sigma * 1.15)) if stalls == 1 else max(0.0012, sigma * 0.85))
    lr_use = lr if stalls == 0 else (max(0.0005, lr * 0.90) if stalls == 1 else max(0.00035, lr * 0.70))

    if m30 < 30:
        reason = f"Case A2 (morph30={m30}/30, stalls={stalls}): Morphology-guarded CPU ES [--focus balanced, --layers {layers}, sigma={sig_use:.4f}]."
        return "CPU_ES_GETUP", reason, {
            "target_stage": "stage2", "focus": "balanced", "layers": layers,
            "sigma": sig_use, "lr": lr_use, "gens": 140, "patience": 5, "seed": seed,
        }

    focus, diag_str = _diagnose_getup_focus(champ)
    if stalls == 2:
        focus = "balanced"
        diag_str = "2nd-stall multi-objective last2 shake"
    reason = (
        f"Case A1 (lift_ok=True, posture_ok=True, m30=30/30, soft={soft:.2f}, stalls={stalls} -> layers={layers}, focus={focus}): "
        f"{diag_str} (sigma={sig_use:.4f}, lr={lr_use:.4f}, patience=5)."
    )
    return "CPU_ES_GETUP", reason, {
        "target_stage": "stage2", "focus": focus, "layers": layers,
        "sigma": sig_use, "lr": lr_use, "gens": 140, "patience": 5, "seed": seed,
    }


def decide_amp_action(champ: dict, state: dict) -> tuple[str, str, dict]:
    """Symptom-driven biomechanical decision tree for Track B (Walk/Jog/Run/Turn) with GPU Equivariant + Distill + CPU-ES."""
    stalls = int(state.get("amp_stalls", 0))
    b0_fails = int(state.get("b0_gpu_fails", 0))
    soft = float(champ.get("soft_total", 99.0))
    eq_ok = bool(champ.get("eq_ok", False))
    speed_ok = bool(champ.get("speed_ok", False))
    walk_ic_kn = float(champ.get("speeds", {}).get("Walk", {}).get("raw", {}).get("ic_knee_mean", 50.0))
    sigma = float(state.get("amp_sigma", 0.0014))
    lr = float(state.get("amp_lr", 0.00055))
    seed = int(state.get("next_seed", 3001)) + 50

    # Case B0-A: Champion fails eq_ok (visual limp!) or speed_ok (speed cheating / crabbing!) -> GPU Equivariant PPO from silver bullet!
    if (not eq_ok) or (not speed_ok):
        if b0_fails >= 4:
            return (
                "SKIP",
                f"Case B0 CIRCUIT BREAKER ({b0_fails}/4 GPU_AMP_EQUIVARIANT attempts failed while eq_ok={eq_ok}, speed_ok={speed_ok}): Skipping Track B.",
                {},
            )
        init_bin = SILVER_BULLET_AMP if SILVER_BULLET_AMP.exists() else Path(champ.get("bin", ""))
        lr_gpu = [5.5e-5, 4.0e-5, 6.5e-5, 3.5e-5][b0_fails % 4]
        std_s = [0.080, 0.065, 0.090, 0.055][b0_fails % 4]
        reason = (
            f"Case B0 (Zero-Limp & Full-Speed Hard Gate Failed: eq_ok={eq_ok} [eq={champ.get('max_eq_rmse', 1.0):.4f}, "
            f"legCyc={champ.get('max_leg_cyc_rmse', 99):.1f}d, pelvZ={champ.get('max_pelvis_z_cyc_mm', 99):.1f}mm], "
            f"speed_ok={speed_ok}, GPU attempt {b0_fails+1}/4): "
            f"Warm-starting 45M 4-Critic GPU AMP from {init_bin.parent.name} (sym_weight=25, Straight-Knee Stance Economy + Muscle Physiology) + 15s Exact Mirror Distill."
        )
        return "GPU_AMP_EQUIVARIANT", reason, {
            "init_bin": str(init_bin), "timesteps": 45_000_000, "lr": lr_gpu, "std_start": std_s, "seed": seed,
        }

    # Converged!
    if soft <= 5.0 and walk_ic_kn <= 18.0:
        return (
            "SKIP",
            f"Case B4 (CONVERGED: eq_ok=True, speed_ok=True, soft={soft:.2f}, walk_ic_kn={walk_ic_kn:.1f}d): Skipping Track B.",
            {},
        )

    # Case B0-B: CPU-ES stalled >= 3 rounds, still significant room to straighten knee / lower soft -> Macro-cycle GPU jump from current champion!
    if stalls >= 3:
        if b0_fails < 4 and (walk_ic_kn > 18.0 or soft > 12.0):
            init_bin = Path(champ["bin"])
            reason = (
                f"Case B0-MacroJump (CPU-ES stalled {stalls} rounds at soft={soft:.2f}, walk_ic_kn={walk_ic_kn:.1f}d; GPU jump {b0_fails+1}/4): "
                f"45M 4-Critic GPU AMP fine-tune from {init_bin.parent.name} (sym_weight=25, lr=4.0e-5, std=0.055) + 15s Exact Mirror Distill."
            )
            return "GPU_AMP_EQUIVARIANT", reason, {
                "init_bin": str(init_bin), "timesteps": 45_000_000, "lr": 4.0e-5, "std_start": 0.055, "seed": seed,
            }
        return (
            "SKIP",
            f"Case B4 CIRCUIT BREAKER / PLATEAU (stalls={stalls}, b0_fails={b0_fails}, soft={soft:.2f}): Skipping Track B.",
            {},
        )

    focus, diag_str = _diagnose_amp_focus(champ)
    layers = "head" if stalls == 0 else "last2"
    if stalls == 2:
        focus = "smooth_power" if focus == "knee_economy" else "knee_economy"
        diag_str = f"2nd-stall alternate focus ({focus}) with last2 unfreeze"
    sig_use = sigma if stalls == 0 else (min(0.0020, max(0.0012, sigma * 1.15)) if stalls == 1 else max(0.0008, sigma * 0.85))
    lr_use = lr if stalls == 0 else (max(0.00035, lr * 0.90) if stalls == 1 else max(0.00022, lr * 0.70))

    reason = (
        f"Case B1 (eq_ok=True, speed_ok=True, soft={soft:.2f}, stalls={stalls} -> layers={layers}, focus={focus}): "
        f"{diag_str} (sigma={sig_use:.4f}, lr={lr_use:.4f}, patience=5 + 15s mirror snap-back)."
    )
    return "CPU_ES_AMP", reason, {
        "focus": focus, "layers": layers, "sigma": sig_use, "lr": lr_use, "gens": 160, "patience": 5, "seed": seed,
    }


def _build_amp_cpu_cmd(champ_bin: Path, out_dir: Path, cfg: dict, workers: int) -> list[str]:
    return [
        PY_EXE, str(TRAIN_DIR / "train_amp_cpu_es.py"),
        "--base-bin", str(champ_bin),
        "--out-dir", str(out_dir),
        "--generations", str(cfg["gens"]),
        "--pop-pairs", str(min(12, workers)),
        "--workers", str(min(12, workers)),
        "--sigma", f"{cfg['sigma']:.5f}",
        "--lr", f"{cfg['lr']:.5f}",
        "--focus", str(cfg.get("focus", "balanced")),
        "--layers", str(cfg.get("layers", "head")),
        "--patience", str(cfg.get("patience", 5)),
        "--seed", str(cfg["seed"]),
    ]


def _build_getup_cpu_cmd(champ_bin: Path, out_dir: Path, cfg: dict, workers: int) -> list[str]:
    return [
        PY_EXE, str(TRAIN_DIR / "train_getup_cpu_es.py"),
        "--base-bin", str(champ_bin),
        "--out-dir", str(out_dir),
        "--target-stage", str(cfg.get("target_stage", "stage2")),
        "--focus", str(cfg.get("focus", "balanced")),
        "--layers", str(cfg.get("layers", "head")),
        "--patience", str(cfg.get("patience", 5)),
        "--generations", str(cfg["gens"]),
        "--pop-pairs", str(workers),
        "--workers", str(workers),
        "--sigma", f"{cfg['sigma']:.5f}",
        "--lr", f"{cfg['lr']:.5f}",
        "--seed", str(cfg["seed"]),
    ]


def _build_getup_gpu_cmd(out_dir: Path, cfg: dict) -> list[str]:
    return [
        PY_EXE, str(TRAIN_DIR / "train_getup_human_gpu.py"),
        "--num-envs", "2048",
        "--timesteps", str(cfg["timesteps"]),
        "--assist-start", "660.0",
        "--assist-end-frac", "0.35",
        "--rsi-start", "0.35",
        "--rsi-end", "0.15",
        "--std-start", "0.28",
        "--std-end", "0.055",
        "--lr", "2.0e-4",
        "--min-lr", "2.0e-5",
        "--amp-weight", f"{cfg.get('amp_weight', 0.70):.2f}",
        "--l2c2-weight", "0.25",
        "--use-dr",
        "--out-dir", str(out_dir),
        "--seed", str(cfg["seed"]),
    ]


def _build_amp_gpu_cmd(out_dir: Path, cfg: dict) -> list[str]:
    return [
        PY_EXE, str(TRAIN_DIR / "train_amp_mc_gpu.py"),
        "--init-bin", str(cfg["init_bin"]),
        "--num-envs", "1024",
        "--timesteps", str(cfg["timesteps"]),
        "--lr", f"{cfg.get('lr', 5.5e-5):.2e}",
        "--min-lr", "1.0e-5",
        "--std-start", f"{cfg.get('std_start', 0.08):.4f}",
        "--std-end", "0.020",
        "--sym-weight", "25.0",
        "--critic-warmup", "40",
        "--out-dir", str(out_dir),
        "--seed", str(cfg["seed"]),
    ]


def _sync_live_copy(src_bin: Path, live_name: str) -> None:
    if not src_bin.exists():
        return
    dst_dir = CKPT_DIR / live_name
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_bin, dst_dir / src_bin.name)


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-AI-Credit 12-Hour Local Autonomous Multi-Stage Loop (CPU + GPU).")
    p.add_argument("--rounds", type=int, default=30, help="Maximum autonomous rounds to execute")
    p.add_argument("--max-hours", type=float, default=12.0, help="Hard wall-clock time budget in hours")
    p.add_argument("--workers", type=int, default=12, help="CPU worker count for solo ES (parallel CPU+GPU uses 10)")
    p.add_argument("--dry-run", action="store_true", help="Print planned decision for current champions without training")
    args = p.parse_args()

    state = load_json(
        STATE_JSON,
        {
            "round_idx": 0,
            "getup_stalls": 0,
            "getup_sigma": 0.0024,
            "getup_lr": 0.0008,
            "amp_stalls": 0,
            "amp_sigma": 0.0014,
            "amp_lr": 0.00055,
            "a0_fails": 0,
            "b0_gpu_fails": 0,
            "gpu_turn": "amp",
            "next_seed": 3001,
            "history": [],
        },
    )
    champ_g = load_json(CHAMP_GETUP_JSON, {})
    champ_a = load_json(CHAMP_AMP_JSON, {})

    g_act, g_reason, g_cfg = decide_getup_action(champ_g, state)
    a_act, a_reason, a_cfg = decide_amp_action(champ_a, state)

    print("=== LOCAL AUTONOMOUS LOOP STATUS (12H CPU+GPU EDITION) ===", flush=True)
    print(
        f"  Current Get-Up Champion: {Path(champ_g.get('bin', 'none')).parent.name} | "
        f"std6={champ_g.get('std6')}/6 morph30={champ_g.get('morph30')}/30 soft={champ_g.get('soft_total')} "
        f"lift_ok={champ_g.get('lift_ok')} posture_ok={champ_g.get('posture_ok')}",
        flush=True,
    )
    print(f"  -> Planned Get-Up Action: {g_act} | {g_reason}", flush=True)
    print(
        f"  Current AMP Champion:    {Path(champ_a.get('bin', 'none')).parent.name} | "
        f"soft={champ_a.get('soft_total')} morph={champ_a.get('morph')}/7 push={champ_a.get('push')}/8 "
        f"eq_ok={champ_a.get('eq_ok')} speed_ok={champ_a.get('speed_ok')}",
        flush=True,
    )
    print(f"  -> Planned AMP Action:    {a_act} | {a_reason}", flush=True)
    if g_act.startswith("GPU_") and a_act.startswith("GPU_"):
        print(f"  -> Single-GPU Mutex: Both tracks want GPU -> gpu_turn='{state.get('gpu_turn', 'amp')}' executes first this round, then alternates!", flush=True)
    elif (g_act.startswith("GPU_") and a_act.startswith("CPU_")) or (a_act.startswith("GPU_") and g_act.startswith("CPU_")):
        print("  -> Parallel CPU+GPU Mode: One GPU track + one CPU-ES track will run CONCURRENTLY!", flush=True)

    if args.dry_run:
        print("Dry-run complete (no training executed).", flush=True)
        return

    t_global = time.perf_counter()
    deadline = t_global + args.max_hours * 3600.0
    append_md(
        f"\n## Autonomous Session Started: {now_str()} (max_rounds={args.rounds}, max_hours={args.max_hours:.1f}h, workers={args.workers})\n"
        f"- Initial Get-Up Champion: `{Path(champ_g.get('bin', 'none')).parent.name}` "
        f"(`soft_total={champ_g.get('soft_total')}`, `lift_ok={champ_g.get('lift_ok')}`, `posture_ok={champ_g.get('posture_ok')}`, `morph30={champ_g.get('morph30')}/30`)\n"
        f"- Initial AMP Champion: `{Path(champ_a.get('bin', 'none')).parent.name}` "
        f"(`soft_total={champ_a.get('soft_total')}`, `eq_ok={champ_a.get('eq_ok')}`, `speed_ok={champ_a.get('speed_ok')}`, `morph={champ_a.get('morph')}/7`, `push={champ_a.get('push')}/8`)\n"
    )

    for _ in range(args.rounds):
        if time.perf_counter() >= deadline:
            print(f"[{now_str()}] Time budget ({args.max_hours:.1f}h) reached. Stopping cleanly.", flush=True)
            break

        state["round_idx"] = int(state.get("round_idx", 0)) + 1
        r_idx = state["round_idx"]
        champ_g = load_json(CHAMP_GETUP_JSON, {})
        champ_a = load_json(CHAMP_AMP_JSON, {})

        g_act, g_reason, g_cfg = decide_getup_action(champ_g, state)
        a_act, a_reason, a_cfg = decide_amp_action(champ_a, state)

        # Single-GPU Mutex: never launch Track A GPU and Track B GPU simultaneously!
        g_is_gpu = g_act.startswith("GPU_")
        a_is_gpu = a_act.startswith("GPU_")
        if g_is_gpu and a_is_gpu:
            turn = str(state.get("gpu_turn", "amp"))
            if turn == "amp":
                g_act, g_reason = "DEFER_GPU", f"Deferred (Single-GPU Mutex: Track B GPU runs in Round {r_idx}, Track A GPU runs next round)"
                g_is_gpu = False
                state["gpu_turn"] = "getup"
            else:
                a_act, a_reason = "DEFER_GPU", f"Deferred (Single-GPU Mutex: Track A GPU runs in Round {r_idx}, Track B GPU runs next round)"
                a_is_gpu = False
                state["gpu_turn"] = "amp"

        print(f"\n================ ROUND {r_idx} ({now_str()}) ================", flush=True)
        print(f"  [Track A GetUp] {g_act}: {g_reason}", flush=True)
        print(f"  [Track B AMP]   {a_act}: {a_reason}", flush=True)

        if g_act in ("SKIP", "DEFER_GPU") and a_act in ("SKIP", "DEFER_GPU"):
            print("  [Circuit Breaker / Converged] Both Track A and Track B are SKIP. Exiting cleanly!", flush=True)
            break

        g_out_dir = CKPT_DIR / f"getup_auto_r{r_idx:02d}"
        a_out_dir = CKPT_DIR / f"amp_auto_r{r_idx:02d}"
        a_raw_dir = CKPT_DIR / f"amp_gpu_raw_r{r_idx:02d}"

        bg_proc = None
        bg_track = None
        bg_t0 = 0.0
        g_dt, a_dt = 0.0, 0.0
        g_cand: Path | None = None
        a_cand_list: list[Path] = []

        # Case 1: Track B uses GPU (optionally in parallel with Track A CPU-ES!)
        if a_is_gpu:
            if g_act == "CPU_ES_GETUP":
                g_out_dir.mkdir(parents=True, exist_ok=True)
                g_cmd = _build_getup_cpu_cmd(Path(champ_g["bin"]), g_out_dir, g_cfg, workers=min(10, args.workers))
                print(f"  [Parallel CPU+GPU] Launching Get-Up CPU-ES ({g_out_dir.name}) alongside Track B GPU AMP!", flush=True)
                bg_t0 = time.perf_counter()
                bg_proc = subprocess.Popen(g_cmd, stdout=(g_out_dir / "train.log").open("w", encoding="utf-8"), stderr=subprocess.STDOUT)
                bg_track = "getup"

            a_raw_dir.mkdir(parents=True, exist_ok=True)
            rc_a, _out_a, a_dt = run_cmd(_build_amp_gpu_cmd(a_raw_dir, a_cfg), a_raw_dir / "train.log")
            raw_bin = a_raw_dir / "amp_policy.bin"
            if rc_a == 0 and raw_bin.exists():
                print(f"  [Track B Post-GPU] Running 15s Exact Mirror Distillation -> {a_out_dir.name}...", flush=True)
                rc_d, dt_d = run_amp_distill(raw_bin, a_out_dir, epochs=40)
                a_dt += dt_d
                if rc_d == 0 and (a_out_dir / "amp_policy.bin").exists():
                    a_cand_list.append(a_out_dir / "amp_policy.bin")
                a_cand_list.append(raw_bin)
            if bg_proc is not None:
                bg_proc.wait()
                g_dt = time.perf_counter() - bg_t0
                g_cand = g_out_dir / "getup_policy.bin"

        # Case 2: Track A uses GPU (optionally in parallel with Track B CPU-ES!)
        elif g_is_gpu:
            if a_act == "CPU_ES_AMP":
                a_out_dir.mkdir(parents=True, exist_ok=True)
                a_cmd = _build_amp_cpu_cmd(Path(champ_a["bin"]), a_out_dir, a_cfg, workers=min(10, args.workers))
                print(f"  [Parallel CPU+GPU] Launching AMP CPU-ES ({a_out_dir.name}) alongside Track A GPU Get-Up!", flush=True)
                bg_t0 = time.perf_counter()
                bg_proc = subprocess.Popen(a_cmd, stdout=(a_out_dir / "train.log").open("w", encoding="utf-8"), stderr=subprocess.STDOUT)
                bg_track = "amp"

            g_out_dir.mkdir(parents=True, exist_ok=True)
            rc_g, _out_g, g_dt = run_cmd(_build_getup_gpu_cmd(g_out_dir, g_cfg), g_out_dir / "train.log")
            if rc_g == 0 and (g_out_dir / "getup_policy.bin").exists():
                g_cand = g_out_dir / "getup_policy.bin"

            if bg_proc is not None:
                bg_proc.wait()
                a_dt = time.perf_counter() - bg_t0
                if (a_out_dir / "amp_policy.bin").exists():
                    a_cand_list.append(a_out_dir / "amp_policy.bin")
                    # GPU is now free: snap-project exact mirror equivariance in 15s!
                    eq_dir = CKPT_DIR / f"amp_auto_r{r_idx:02d}_eq"
                    rc_d, dt_d = run_amp_distill(a_out_dir / "amp_policy.bin", eq_dir, epochs=40)
                    a_dt += dt_d
                    if rc_d == 0 and (eq_dir / "amp_policy.bin").exists():
                        a_cand_list.append(eq_dir / "amp_policy.bin")

        # Case 3: CPU-only round (sequential at full args.workers so CPU cores never thrash)
        else:
            if g_act == "CPU_ES_GETUP":
                g_out_dir.mkdir(parents=True, exist_ok=True)
                rc_g, _out_g, g_dt = run_cmd(_build_getup_cpu_cmd(Path(champ_g["bin"]), g_out_dir, g_cfg, args.workers), g_out_dir / "train.log")
                if rc_g == 0 and (g_out_dir / "getup_policy.bin").exists():
                    g_cand = g_out_dir / "getup_policy.bin"
            if a_act == "CPU_ES_AMP" and time.perf_counter() < deadline:
                a_out_dir.mkdir(parents=True, exist_ok=True)
                rc_a, _out_a, a_dt = run_cmd(_build_amp_cpu_cmd(Path(champ_a["bin"]), a_out_dir, a_cfg, args.workers), a_out_dir / "train.log")
                if rc_a == 0 and (a_out_dir / "amp_policy.bin").exists():
                    a_cand_list.append(a_out_dir / "amp_policy.bin")
                    eq_dir = CKPT_DIR / f"amp_auto_r{r_idx:02d}_eq"
                    rc_d, dt_d = run_amp_distill(a_out_dir / "amp_policy.bin", eq_dir, epochs=40)
                    a_dt += dt_d
                    if rc_d == 0 and (eq_dir / "amp_policy.bin").exists():
                        a_cand_list.append(eq_dir / "amp_policy.bin")

        # ---- Evaluate Track A on strict Pareto Gate ----
        g_verdict = "SKIP"
        if g_act not in ("SKIP", "DEFER_GPU"):
            g_verdict = "ERROR"
            g_info: dict = {}
            if g_cand is not None and g_cand.exists():
                acc, g_info, _ = eval_getup_gate(g_cand, promote=True)
                g_verdict = "ACCEPT" if acc else "REJECT"
                if acc:
                    _sync_live_copy(g_cand, "champion_getup_live")
                    state["getup_stalls"] = 0
                    state["a0_fails"] = 0
                    state["getup_sigma"] = max(0.0012, float(state.get("getup_sigma", 0.0024)) * 0.88)
                    state["getup_lr"] = max(0.0004, float(state.get("getup_lr", 0.0008)) * 0.88)
                else:
                    if g_act == "GPU_GETUP_NATURAL":
                        state["a0_fails"] = int(state.get("a0_fails", 0)) + 1
                    else:
                        state["getup_stalls"] = int(state.get("getup_stalls", 0)) + 1
                        state["getup_sigma"] = max(0.0012, float(state.get("getup_sigma", 0.0024)) * 0.80)
            else:
                if g_act == "GPU_GETUP_NATURAL":
                    state["a0_fails"] = int(state.get("a0_fails", 0)) + 1
                else:
                    state["getup_stalls"] = int(state.get("getup_stalls", 0)) + 1

            append_md(
                f"\n### Round {r_idx} — Track A Get-Up ({now_str()}, {g_dt/60:.1f} min) -> **{g_verdict}**\n"
                f"- **Decision Rule**: `{g_act}` — {g_reason}\n"
                f"- **Candidate**: `{g_out_dir.name}`\n"
                f"- **Naturalness**: `{g_info.get('nat_line', 'N/A')}`\n"
                f"- **Lift X-Ray**: `{g_info.get('xray_line', 'N/A')}`\n"
                f"- **Gate Line**: `{g_info.get('cand_line', 'N/A')}`\n"
                f"- **Next State**: `a0_fails={state.get('a0_fails', 0)}`, `getup_stalls={state.get('getup_stalls', 0)}`, `next_sigma={state.get('getup_sigma', 0.0024):.4f}`\n"
            )

        # ---- Evaluate Track B on strict Pareto Gate (distilled & raw; best promoted wins!) ----
        a_verdict = "SKIP"
        if a_act not in ("SKIP", "DEFER_GPU"):
            a_verdict = "REJECT"
            best_a_info: dict = {}
            promoted_any = False
            winner_name = a_out_dir.name
            for cand_p in a_cand_list:
                if not cand_p.exists():
                    continue
                acc_a, info_a, _ = eval_amp_gate(cand_p, promote=True)
                if not best_a_info:
                    best_a_info = info_a
                    winner_name = cand_p.parent.name
                if acc_a:
                    promoted_any = True
                    best_a_info = info_a
                    winner_name = cand_p.parent.name
                    _sync_live_copy(cand_p, "champion_amp_live")
            if promoted_any:
                a_verdict = "ACCEPT"
                state["amp_stalls"] = 0
                state["b0_gpu_fails"] = 0
                state["amp_sigma"] = max(0.0005, float(state.get("amp_sigma", 0.0014)) * 0.85)
                state["amp_lr"] = max(0.00018, float(state.get("amp_lr", 0.00055)) * 0.85)
            else:
                if a_act == "GPU_AMP_EQUIVARIANT":
                    state["b0_gpu_fails"] = int(state.get("b0_gpu_fails", 0)) + 1
                else:
                    state["amp_stalls"] = int(state.get("amp_stalls", 0)) + 1
                    state["amp_sigma"] = max(0.0005, float(state.get("amp_sigma", 0.0014)) * 0.78)

            append_md(
                f"\n### Round {r_idx} — Track B Walk/Jog/Run AMP ({now_str()}, {a_dt/60:.1f} min) -> **{a_verdict}**\n"
                f"- **Decision Rule**: `{a_act}` — {a_reason}\n"
                f"- **Candidate**: `{winner_name}`\n"
                f"- **Gate**: `{best_a_info.get('cand_line', 'N/A')}` | `{best_a_info.get('gain_line', '')}`\n"
                f"- **Next State**: `b0_gpu_fails={state.get('b0_gpu_fails', 0)}`, `amp_stalls={state.get('amp_stalls', 0)}`, `next_sigma={state.get('amp_sigma', 0.0014):.4f}`\n"
            )

        state["next_seed"] = int(state.get("next_seed", 3001)) + 100
        state.setdefault("history", []).append({
            "round": r_idx,
            "time": now_str(),
            "getup_action": g_act,
            "getup_verdict": g_verdict,
            "amp_action": a_act,
            "amp_verdict": a_verdict,
        })
        save_json(STATE_JSON, state)

    final_g = load_json(CHAMP_GETUP_JSON, {})
    final_a = load_json(CHAMP_AMP_JSON, {})
    append_md(
        f"\n## Autonomous Session Ended: {now_str()} (elapsed={(time.perf_counter()-t_global)/60:.1f} min)\n"
        f"- **Final Get-Up Champion**: `{Path(final_g.get('bin', 'none')).parent.name}` "
        f"(`std6={final_g.get('std6')}/6`, `morph30={final_g.get('morph30')}/30`, `soft_total={final_g.get('soft_total')}`, "
        f"`lift_ok={final_g.get('lift_ok')}`, `posture_ok={final_g.get('posture_ok')}`, "
        f"`lowFz={final_g.get('max_low_foot_z')}m`, `knMin={final_g.get('min_end_knee')}d`, `split={final_g.get('max_end_hip_split')}d`, `yawE={final_g.get('yaw_err_deg')}d`)\n"
        f"- **Final AMP Champion**: `{Path(final_a.get('bin', 'none')).parent.name}` "
        f"(`soft_total={final_a.get('soft_total')}`, `eq_ok={final_a.get('eq_ok')}`, `speed_ok={final_a.get('speed_ok')}`, "
        f"`eq={final_a.get('max_eq_rmse')}`, `legCyc={final_a.get('max_leg_cyc_rmse')}d`, `morph={final_a.get('morph')}/7`, `push={final_a.get('push')}/8`)\n\n---\n"
    )
    print(f"\n=== LOCAL AUTONOMOUS LOOP COMPLETE ({(time.perf_counter()-t_global)/60:.1f} min) ===", flush=True)
    print(f"  Handover log saved -> {LOG_MD}", flush=True)
    print(f"  State JSON saved   -> {STATE_JSON}", flush=True)


if __name__ == "__main__":
    main()
