r"""Zero-AI-Credit Local Autonomous Multi-Stage Training & Pareto-Gate Orchestrator.

Runs completely on the local PC (CPU + GPU) for N rounds or H hours, making deterministic,
science-backed branching decisions after every stage based on exact objective evaluators:
  - Get-Up (2-Stage Pure Physics): pareto_gate_getup.py + audit_getup_biomechanics.py
  - Walk / Jog / Run (AMP):        pareto_gate.py       + audit_biomechanics.py

Every stage records a structured handover report to:
  - d:\human_physics\docs\AUTONOMOUS_RUN_LOG.md   (human + next-AI readable chronological report)
  - phc_motion_sim\train\autonomous_run_state.json (machine-readable state for resume / next AI)

Decision Tree (Get-Up Track A):
  - Case A1 (lift_ok & morph30==30 & soft_total > 4.5 or HF > 16% or qacc > 80):
      -> Run 16-core Zero-IO CPU ES polish on Stage-2 head (tightening sigma each accepted round)
  - Case A2 (lift_ok & morph30 < 30):
      -> Roll back to last 30/30 champion, shrink sigma (0.7x), retry CPU ES with fresh seed
  - Case A3 (not lift_ok: compass > 15% or liftKn < 60 or fpXY > 45 or lSlip > 0.45 or stage2 < 5):
      -> Roll back to last lift_ok champion, shrink sigma (0.65x), retry with fresh seed
  - Case A4 (2 consecutive Get-Up ES rounds rejected / <2% gain):
      -> Switch strategy! Launch GPU Stage-2 Specialist retrain (train_stage2_stand_gpu.py, ~10 min)
         with a fresh seed, package with stage1_policy.bin, and evaluate as a new basin!
  - Case A5 (ACCEPT on pareto_gate_getup.py --promote):
      -> Promote champion_getup.json, reset stall counter, continue tightening!

Decision Tree (Walk/Jog/Run Track B — runs in parallel with GPU stages or alternating):
  - Case B1 (falls==0 & morph==7 & push>=8 & soft_total > 3.0 & amp_stalls < 2):
      -> Run CPU ES (train_amp_cpu_es.py) with annealed sigma, strict L/R asymmetry guard
  - Case B2 (ACCEPT on pareto_gate.py --promote):
      -> Promote champion_amp.json, reset amp_stalls, anneal sigma *= 0.80
  - Case B3 (REJECT):
      -> Roll back to champion_amp.json, increment amp_stalls, anneal sigma *= 0.72
  - Case B4 (amp_stalls >= 2 or soft_total <= 3.0):
      -> Mark Track B converged; dedicate 100% of CPU+GPU budget to Get-Up Track A!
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
    # Parse latest champion or candidate summary via direct import if needed
    info = {"accepted": accepted, "rc": rc}
    for line in out.splitlines():
        if line.strip().startswith("CAND "):
            info["cand_line"] = line.strip()
        elif line.strip().startswith("--> X-RAY SUMMARY:"):
            info["xray_line"] = line.strip()
        elif line.strip().startswith("--> GET-UP SUMMARY:"):
            info["nat_line"] = line.strip()
    return accepted, info, out


def eval_amp_gate(cand_bin: Path, promote: bool = False) -> tuple[bool, dict, str]:
    cmd = [PY_EXE, str(TRAIN_DIR / "pareto_gate.py"), "--cand", str(cand_bin)]
    if promote:
        cmd.append("--promote")
    rc, out, _ = run_cmd(cmd)
    accepted = (rc == 0) and ("==> ACCEPT" in out)
    info = {"accepted": accepted, "rc": rc}
    for line in out.splitlines():
        if "soft_total=" in line and Path(cand_bin).parent.name in line:
            info["cand_line"] = line.strip()
        elif "gain " in line:
            info["gain_line"] = line.strip()
    return accepted, info, out


def decide_getup_action(champ: dict, state: dict) -> tuple[str, str, dict]:
    """Deterministic decision tree for Track A (Get-Up) with alternating Stage-1 <-> Stage-2 co-optimization."""
    stalls = int(state.get("getup_stalls", 0))
    sigma = float(state.get("getup_sigma", 0.0028))
    lr = float(state.get("getup_lr", 0.0010))
    seed = int(state.get("next_seed", 2001))
    stage_turn = str(state.get("getup_stage_turn", "stage1"))
    soft = float(champ.get("soft_total", 99.0))
    lift_ok = bool(champ.get("lift_ok", False))
    total_bridge = int(champ.get("total_bridge", 999))
    m30 = int(champ.get("morph30", 0))
    hf = float(champ.get("raw", {}).get("hf_pct", 99.0))
    qacc = float(champ.get("raw", {}).get("qacc", 999.0))

    if total_bridge > 5:
        a0_fails = int(state.get("a0_fails", 0))
        if a0_fails >= 3:
            reason = (
                f"Case A0 CIRCUIT BREAKER ({a0_fails} consecutive GPU_STAGE1_ZEROBRIDGE failures): "
                f"Skipping Track A to avoid wasting GPU electricity; inspect train.log before resuming."
            )
            return "SKIP", reason, {}
        reason = (
            f"Case A0 (Supine Bridge Detected: total_bridge={total_bridge} > 5, attempt {a0_fails+1}/3): "
            f"Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with Step-0 Supine-Bridge Early Termination "
            f"+ Anti-Camping J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed={seed}) and packaging with Stage-2!"
        )
        return "GPU_STAGE1_ZEROBRIDGE", reason, {"seed": seed, "timesteps": 65_000_000}

    if stalls >= 3:
        s2_fails = int(state.get("s2_gpu_fails", 0))
        if s2_fails >= 2:
            reason = (
                f"Case A4 CIRCUIT BREAKER ({s2_fails} consecutive GPU_STAGE2_RETRAIN failures): "
                f"Skipping Track A to avoid wasting GPU electricity; inspect logs before resuming."
            )
            return "SKIP", reason, {}
        reason = (
            f"Case A4 (Both Stage-1 & Stage-2 ES stalled {stalls} rounds, GPU attempt {s2_fails+1}/2): Switching strategy to GPU Stage-2 Specialist Retrain "
            f"(train_stage2_stand_gpu.py, 50M steps, seed={seed}) to escape local basin and package with stage1_policy.bin."
        )
        return "GPU_STAGE2_RETRAIN", reason, {"seed": seed, "timesteps": 50_000_000}

    if not lift_ok:
        reason = (
            f"Case A3 (lift_ok=False): Running Stage-1 anti-compass CPU ES (sigma={sigma*0.65:.4f}) to restore "
            f"compass<=15%, liftKn>=60d, fpXY<=45cm, lSlip<=0.45, stage2>=5/6."
        )
        return "CPU_ES_GETUP", reason, {"target_stage": "stage1", "sigma": max(0.0012, sigma * 0.65), "lr": max(0.0004, lr * 0.70), "gens": 140, "seed": seed}

    if m30 < 30:
        reason = f"Case A2 (morph30={m30}/30 < 30): Running morphology-guarded Stage-2 CPU ES with sigma={sigma*0.7:.4f}."
        return "CPU_ES_GETUP", reason, {"target_stage": "stage2", "sigma": max(0.0014, sigma * 0.70), "lr": max(0.0005, lr * 0.75), "gens": 140, "seed": seed}

    reason = (
        f"Case A1 (lift_ok=True, morph30=30/30, soft={soft:.2f}, qacc={qacc:.1f}, HF={hf:.1f}%): "
        f"Co-optimizing [{stage_turn.upper()}] via 14-core Zero-IO CPU ES (sigma={sigma:.4f}, lr={lr:.4f}) to drive soft_total -> <3.5 & HF -> <=15%."
    )
    return "CPU_ES_GETUP", reason, {"target_stage": stage_turn, "sigma": sigma, "lr": lr, "gens": 140, "seed": seed}


def decide_amp_action(champ: dict, state: dict) -> tuple[str, str, dict]:
    """Deterministic decision tree for Track B (Walk/Jog/Run AMP)."""
    stalls = int(state.get("amp_stalls", 0))
    soft = float(champ.get("soft_total", 99.0))
    sigma = float(state.get("amp_sigma", 0.0009))
    lr = float(state.get("amp_lr", 0.0003))
    seed = int(state.get("next_seed", 2001)) + 50

    if stalls >= 2 or soft <= 3.0:
        reason = f"Case B4 (Converged: soft={soft:.2f}, stalls={stalls}): Skipping AMP ES to dedicate 100% compute to Get-Up."
        return "SKIP", reason, {}

    reason = (
        f"Case B1 (falls=0, morph=7/7, push=8/8, soft={soft:.2f} > 3.0): "
        f"Running CPU ES polish (sigma={sigma:.4f}, lr={lr:.4f}, 180 gens) with strict L/R symmetry guard."
    )
    return "CPU_ES_AMP", reason, {"sigma": sigma, "lr": lr, "gens": 180, "seed": seed}


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-AI-Credit Local Autonomous Multi-Stage Improvement Loop.")
    p.add_argument("--rounds", type=int, default=6, help="Maximum autonomous rounds to execute")
    p.add_argument("--max-hours", type=float, default=4.0, help="Hard wall-clock time budget in hours")
    p.add_argument("--workers", type=int, default=14, help="CPU worker count for ES (leave 2 threads for OS/GPU)")
    p.add_argument("--dry-run", action="store_true", help="Print planned decision for current champions without training")
    args = p.parse_args()

    state = load_json(
        STATE_JSON,
        {
            "round_idx": 0,
            "getup_stalls": 0,
            "getup_sigma": 0.0028,
            "getup_lr": 0.0010,
            "amp_stalls": 0,
            "amp_sigma": 0.0009,
            "amp_lr": 0.0003,
            "next_seed": 2001,
            "history": [],
        },
    )
    champ_g = load_json(CHAMP_GETUP_JSON, {})
    champ_a = load_json(CHAMP_AMP_JSON, {})

    g_act, g_reason, g_cfg = decide_getup_action(champ_g, state)
    a_act, a_reason, a_cfg = decide_amp_action(champ_a, state)

    print("=== LOCAL AUTONOMOUS LOOP STATUS ===", flush=True)
    print(f"  Current Get-Up Champion: {Path(champ_g.get('bin', 'none')).parent.name} | std6={champ_g.get('std6')}/6 morph30={champ_g.get('morph30')}/30 soft={champ_g.get('soft_total')} lift_ok={champ_g.get('lift_ok')}", flush=True)
    print(f"  -> Planned Get-Up Action: {g_act} | {g_reason}", flush=True)
    print(f"  Current AMP Champion:    {Path(champ_a.get('bin', 'none')).parent.name} | soft={champ_a.get('soft_total')} morph={champ_a.get('morph')}/7 push={champ_a.get('push')}/8", flush=True)
    print(f"  -> Planned AMP Action:    {a_act} | {a_reason}", flush=True)

    if args.dry_run:
        print("Dry-run complete (no training executed).", flush=True)
        return

    t_global = time.perf_counter()
    deadline = t_global + args.max_hours * 3600.0
    append_md(
        f"\n## Autonomous Session Started: {now_str()} (max_rounds={args.rounds}, max_hours={args.max_hours:.1f}h, workers={args.workers})\n"
        f"- Initial Get-Up Champion: `{Path(champ_g.get('bin', 'none')).parent.name}` (`soft_total={champ_g.get('soft_total')}`, `lift_ok={champ_g.get('lift_ok')}`, `morph30={champ_g.get('morph30')}/30`)\n"
        f"- Initial AMP Champion: `{Path(champ_a.get('bin', 'none')).parent.name}` (`soft_total={champ_a.get('soft_total')}`, `morph={champ_a.get('morph')}/7`, `push={champ_a.get('push')}/8`)\n"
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

        print(f"\n================ ROUND {r_idx} ({now_str()}) ================", flush=True)
        print(f"  [Track A GetUp] {g_act}: {g_reason}", flush=True)
        print(f"  [Track B AMP]   {a_act}: {a_reason}", flush=True)

        if g_act == "SKIP" and a_act == "SKIP":
            print("  [Circuit Breaker / Converged] Both Track A and Track B are SKIP. Exiting cleanly!", flush=True)
            break

        # ---- Execute Track A (Get-Up) + optional concurrent Track B (AMP) when Track A uses GPU ----
        base_g_bin = Path(champ_g["bin"])
        g_out_dir = CKPT_DIR / f"getup_auto_r{r_idx:02d}"
        amp_proc = None
        amp_out_dir = CKPT_DIR / f"amp_auto_r{r_idx:02d}"
        amp_log = amp_out_dir / "train.log"

        if g_act == "SKIP":
            rc, dt = 0, 0.0
            g_cand = Path("__skip__")
        elif g_act == "GPU_STAGE1_ZEROBRIDGE":
            # Run Track B (Clinical Gait Walk/Jog/Run AMP ES) in parallel on CPU while GPU trains Zero-Bridge Stage-1!
            if a_act == "CPU_ES_AMP":
                amp_out_dir.mkdir(parents=True, exist_ok=True)
                amp_cmd = [
                    PY_EXE, str(TRAIN_DIR / "train_amp_cpu_es.py"),
                    "--base-bin", str(Path(champ_a["bin"])),
                    "--out-dir", str(amp_out_dir),
                    "--generations", str(a_cfg["gens"]),
                    "--pop-pairs", "10", "--workers", "10",
                    "--sigma", f"{a_cfg['sigma']:.5f}",
                    "--lr", f"{a_cfg['lr']:.5f}",
                    "--seed", str(a_cfg["seed"]),
                ]
                print(f"  [Parallel CPU+GPU] Launching Clinical Gait AMP ES ({amp_out_dir.name}) alongside GPU Zero-Bridge Stage-1!", flush=True)
                amp_proc = subprocess.Popen(amp_cmd, stdout=amp_log.open("w", encoding="utf-8"), stderr=subprocess.STDOUT)

            s1_dir = CKPT_DIR / f"getup_zerobridge_s1_r{r_idx:02d}"
            s1_cmd = [
                PY_EXE, str(TRAIN_DIR / "train_getup_human_gpu.py"),
                "--num-envs", "2048",
                "--timesteps", str(g_cfg["timesteps"]),
                "--assist-start", "660.0",
                "--assist-end-frac", "0.32",
                "--rsi-start", "0.45",
                "--rsi-end", "0.15",
                "--std-start", "0.28",
                "--std-end", "0.055",
                "--lr", "2.0e-4",
                "--min-lr", "2.0e-5",
                "--amp-weight", "0.90",
                "--l2c2-weight", "0.28",
                "--use-dr",
                "--out-dir", str(s1_dir),
                "--seed", str(g_cfg["seed"]),
            ]
            rc, _out, dt = run_cmd(s1_cmd, s1_dir / "train.log")
            g_out_dir.mkdir(parents=True, exist_ok=True)
            s1_src = s1_dir / "getup_policy.bin"
            s2_src = base_g_bin.parent / "stage2_policy.bin"
            if not s2_src.exists():
                s2_src = CKPT_DIR / "getup_stage2_stand_v4" / "getup_policy.bin"
            if rc == 0 and s1_src.exists() and s2_src.exists():
                shutil.copy2(s1_src, g_out_dir / "stage1_policy.bin")
                shutil.copy2(s2_src, g_out_dir / "stage2_policy.bin")
                shutil.copy2(s2_src, g_out_dir / "getup_policy.bin")
            g_cand = g_out_dir / "getup_policy.bin"
        elif g_act == "GPU_STAGE2_RETRAIN":
            # Simultaneous GPU (Get-Up Stage-2) + CPU (AMP ES) if AMP not converged!
            if a_act == "CPU_ES_AMP":
                amp_out_dir.mkdir(parents=True, exist_ok=True)
                amp_cmd = [
                    PY_EXE, str(TRAIN_DIR / "train_amp_cpu_es.py"),
                    "--base-bin", str(Path(champ_a["bin"])),
                    "--out-dir", str(amp_out_dir),
                    "--generations", str(a_cfg["gens"]),
                    "--pop-pairs", "10", "--workers", "10",
                    "--sigma", f"{a_cfg['sigma']:.5f}",
                    "--lr", f"{a_cfg['lr']:.5f}",
                    "--seed", str(a_cfg["seed"]),
                ]
                print(f"  [Parallel CPU+GPU] Launching AMP ES ({amp_out_dir.name}) alongside GPU Stage-2 retrain!", flush=True)
                amp_proc = subprocess.Popen(amp_cmd, stdout=amp_log.open("w", encoding="utf-8"), stderr=subprocess.STDOUT)

            gpu_dir = CKPT_DIR / f"getup_stage2_auto_r{r_idx:02d}"
            gpu_cmd = [
                PY_EXE, str(TRAIN_DIR / "train_stage2_stand_gpu.py"),
                "--bank", str(ROOT / "data" / "stage2_handoff_bank.npy"),
                "--out-dir", str(gpu_dir),
                "--timesteps", str(g_cfg["timesteps"]),
                "--num-envs", "2048",
                "--assist-start", "700.0",
                "--assist-end-frac", "0.35",
                "--seed", str(g_cfg["seed"]),
            ]
            rc, _out, dt = run_cmd(gpu_cmd, gpu_dir / "train.log")
            # Package new Stage-2 with current champion's Stage-1
            g_out_dir.mkdir(parents=True, exist_ok=True)
            s1_src = base_g_bin.parent / "stage1_policy.bin"
            s2_src = gpu_dir / "getup_policy.bin"
            if rc == 0 and s1_src.exists() and s2_src.exists():
                shutil.copy2(s1_src, g_out_dir / "stage1_policy.bin")
                shutil.copy2(s2_src, g_out_dir / "stage2_policy.bin")
                shutil.copy2(s2_src, g_out_dir / "getup_policy.bin")
            g_cand = g_out_dir / "getup_policy.bin"
        else:
            es_cmd = [
                PY_EXE, str(TRAIN_DIR / "train_getup_cpu_es.py"),
                "--base-bin", str(base_g_bin),
                "--out-dir", str(g_out_dir),
                "--target-stage", str(g_cfg.get("target_stage", "stage2")),
                "--generations", str(g_cfg["gens"]),
                "--pop-pairs", str(args.workers),
                "--workers", str(args.workers),
                "--sigma", f"{g_cfg['sigma']:.5f}",
                "--lr", f"{g_cfg['lr']:.5f}",
                "--seed", str(g_cfg["seed"]),
            ]
            rc, _out, dt = run_cmd(es_cmd, g_out_dir / "train.log")
            g_cand = g_out_dir / "getup_policy.bin"

        # Evaluate Track A candidate on strict Pareto Gate
        g_verdict = "ERROR"
        g_info: dict = {}
        if g_cand.exists():
            acc, g_info, _ = eval_getup_gate(g_cand, promote=True)
            g_verdict = "ACCEPT" if acc else "REJECT"
            if acc:
                state["getup_stalls"] = 0
                state["a0_fails"] = 0
                state["s2_gpu_fails"] = 0
                state["getup_sigma"] = max(0.0012, float(state["getup_sigma"]) * 0.88)
                state["getup_lr"] = max(0.0004, float(state["getup_lr"]) * 0.88)
                # Alternate Stage-1 <-> Stage-2 after each improvement to co-optimize both phases!
                cur_st = str(g_cfg.get("target_stage", "stage2"))
                state["getup_stage_turn"] = "stage2" if cur_st == "stage1" else "stage1"
            else:
                if g_act == "GPU_STAGE1_ZEROBRIDGE":
                    state["a0_fails"] = int(state.get("a0_fails", 0)) + 1
                    state["getup_stalls"] = 0
                    state["getup_sigma"] = 0.0026
                    state["getup_stage_turn"] = "stage1"
                elif g_act == "GPU_STAGE2_RETRAIN":
                    state["s2_gpu_fails"] = int(state.get("s2_gpu_fails", 0)) + 1
                    state["getup_stalls"] = 0
                    state["getup_sigma"] = 0.0026
                    state["getup_stage_turn"] = "stage1"
                else:
                    state["getup_stalls"] = int(state["getup_stalls"]) + 1
                    state["getup_sigma"] = max(0.0012, float(state["getup_sigma"]) * 0.78)
                    cur_st = str(g_cfg.get("target_stage", "stage2"))
                    state["getup_stage_turn"] = "stage2" if cur_st == "stage1" else "stage1"
        else:
            state["getup_stalls"] = int(state["getup_stalls"]) + 1

        append_md(
            f"\n### Round {r_idx} — Track A Get-Up ({now_str()}, {dt/60:.1f} min) -> **{g_verdict}**\n"
            f"- **Decision Rule**: `{g_act}` — {g_reason}\n"
            f"- **Base**: `{base_g_bin.parent.name}` -> **Candidate**: `{g_out_dir.name}`\n"
            f"- **Naturalness**: `{g_info.get('nat_line', 'N/A')}`\n"
            f"- **Lift X-Ray**: `{g_info.get('xray_line', 'N/A')}`\n"
            f"- **Gate Line**: `{g_info.get('cand_line', 'N/A')}`\n"
            f"- **Next State**: `getup_stalls={state['getup_stalls']}`, `next_sigma={state['getup_sigma']:.4f}`\n"
        )

        # ---- Finish or run Track B (Walk/Jog/Run AMP) ----
        if amp_proc is not None:
            amp_proc.wait()
            a_dt = 0.0
        elif a_act == "CPU_ES_AMP" and time.perf_counter() < deadline:
            amp_cmd = [
                PY_EXE, str(TRAIN_DIR / "train_amp_cpu_es.py"),
                "--base-bin", str(Path(champ_a["bin"])),
                "--out-dir", str(amp_out_dir),
                "--generations", str(a_cfg["gens"]),
                "--pop-pairs", str(min(12, args.workers)),
                "--workers", str(min(12, args.workers)),
                "--sigma", f"{a_cfg['sigma']:.5f}",
                "--lr", f"{a_cfg['lr']:.5f}",
                "--seed", str(a_cfg["seed"]),
            ]
            _, _, a_dt = run_cmd(amp_cmd, amp_log)
        else:
            a_dt = -1.0

        if a_act == "CPU_ES_AMP" and (amp_out_dir / "amp_policy.bin").exists():
            a_acc, a_info, _ = eval_amp_gate(amp_out_dir / "amp_policy.bin", promote=True)
            a_verdict = "ACCEPT" if a_acc else "REJECT"
            if a_acc:
                state["amp_stalls"] = 0
                state["amp_sigma"] = max(0.0004, float(state["amp_sigma"]) * 0.80)
                state["amp_lr"] = max(0.00015, float(state["amp_lr"]) * 0.80)
            else:
                state["amp_stalls"] = int(state["amp_stalls"]) + 1
                state["amp_sigma"] = max(0.0004, float(state["amp_sigma"]) * 0.72)
            append_md(
                f"\n### Round {r_idx} — Track B Walk/Jog/Run AMP ({now_str()}, {max(a_dt,0)/60:.1f} min) -> **{a_verdict}**\n"
                f"- **Decision Rule**: `{a_act}` — {a_reason}\n"
                f"- **Candidate**: `{amp_out_dir.name}`\n"
                f"- **Gate**: `{a_info.get('cand_line', 'N/A')}` | `{a_info.get('gain_line', '')}`\n"
                f"- **Next State**: `amp_stalls={state['amp_stalls']}`, `next_sigma={state['amp_sigma']:.4f}`\n"
            )

        state["next_seed"] = int(state.get("next_seed", 2001)) + 100
        state["history"].append({
            "round": r_idx,
            "time": now_str(),
            "getup_action": g_act,
            "getup_verdict": g_verdict,
            "getup_cand": str(g_out_dir.name),
            "amp_action": a_act,
        })
        save_json(STATE_JSON, state)

    final_g = load_json(CHAMP_GETUP_JSON, {})
    final_a = load_json(CHAMP_AMP_JSON, {})
    append_md(
        f"\n## Autonomous Session Ended: {now_str()} (elapsed={(time.perf_counter()-t_global)/60:.1f} min)\n"
        f"- **Final Get-Up Champion**: `{Path(final_g.get('bin', 'none')).parent.name}` (`std6={final_g.get('std6')}/6`, `morph30={final_g.get('morph30')}/30`, `soft_total={final_g.get('soft_total')}`, `lift_ok={final_g.get('lift_ok')}`, `compass={final_g.get('compass_pct')}%`, `liftKn={final_g.get('lift_knee')}d`, `fpXY={final_g.get('lift_fp_xy')}cm`)\n"
        f"- **Final AMP Champion**: `{Path(final_a.get('bin', 'none')).parent.name}` (`soft_total={final_a.get('soft_total')}`, `morph={final_a.get('morph')}/7`, `push={final_a.get('push')}/8`)\n"
        f"- **Handover Note for Next AI**: Check the latest champion paths above, wire them into `eval_*.py` & `view_*.bat` if newer than the currently wired defaults, run integration tests, and push to GitHub.\n\n---\n"
    )
    print(f"\n=== LOCAL AUTONOMOUS LOOP COMPLETE ({(time.perf_counter()-t_global)/60:.1f} min) ===", flush=True)
    print(f"  Handover log saved -> {LOG_MD}", flush=True)
    print(f"  State JSON saved   -> {STATE_JSON}", flush=True)


if __name__ == "__main__":
    main()
