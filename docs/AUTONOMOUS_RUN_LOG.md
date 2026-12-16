# Local Autonomous Training & Decision Log (For Next AI & User Handover)

This file is automatically maintained by `phc_motion_sim/train/run_local_autonomous_loop.py`
(launched via `phc_motion_sim/run_local_autonomous_loop.bat`, zero AI credit consumption).

## How the Next AI Should Read This File
1. Read `phc_motion_sim/train/autonomous_run_state.json` and the latest session summary at the bottom of this file.
2. Check `phc_motion_sim/train/champion_getup.json` and `phc_motion_sim/train/champion_amp.json` for any newly auto-promoted champions.
3. If a newer champion was promoted (`getup_auto_rXX` or `amp_auto_rXX`), wire it into `eval_*.py` & `view_*.bat`, whitelist it in `.gitignore`, run integration tests, and push to GitHub.

## Current Baseline Before First Local Autonomous Session (2026-12-17)
- **Get-Up Champion**: `getup_2stage_v2` (`std6=6/6`, `morph30=30/30`, `soft_total=8.39`, `lift_ok=True`, `stage2=6/6`, `compass=9.4%`, `liftKn=79.8d`, `fpXY=38.4cm`, `lSlip=0.31`)
- **Walk/Jog/Run Champion**: `amp_es_v54` (`falls=0`, `morph=7/7`, `push=8/8`, `soft_total=4.88`, `L/R Asym=0.1–1.4%`, ZERO `[ALERT]` regions)

---
