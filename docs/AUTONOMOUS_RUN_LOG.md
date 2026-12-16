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

## Autonomous Session Started: 2026-12-17 02:35:13 (max_rounds=8, max_hours=4.0h, workers=14)
- Initial Get-Up Champion: `getup_2stage_v2` (`soft_total=8.38941935438043`, `lift_ok=True`, `morph30=30/30`)
- Initial AMP Champion: `amp_es_v54` (`soft_total=4.877319117970215`, `morph=7/7`, `push=8/8`)

### Round 1 — Track A Get-Up (2026-12-17 02:51:11, 15.8 min) -> **ACCEPT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A1 (lift_ok=True, morph30=30/30, soft=8.39, qacc=102.8, HF=20.5%): Running 16-core Zero-IO CPU ES polish on Stage-2 head (sigma=0.0028, lr=0.0010) to drive soft_total -> <4.5 & HF -> <=15%.
- **Base**: `getup_2stage_v2` -> **Candidate**: `getup_auto_r01`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=92.9% full_sole=90.4% tilt=7.5d | bangs=4.8 slip=0.17 | qacc=94.8 (<=65) rev=1.62/s (<=1.2) HF=20.0% (<=15%) | pz=0.91m kn=-4.2d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=74.9d (CMU 127d) | compass=12.5% (CMU 0%) | fpXY=41.8cm (CMU 28cm) | lSlip=0.34 (CMU 0.28) | stage2=6/6 | qa_rise=121.9 | bridge=181`
- **Gate Line**: `CAND  (getup_auto_r01): std6=6/6 morph30=30/30 soft_total=5.97 | lift_ok=True (comp=12.5% liftKn=74.9d fpXY=41.8cm lSlip=0.34 s2=6/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0024`

### Round 1 — Track B Walk/Jog/Run AMP (2026-12-17 02:57:12, 5.9 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (falls=0, morph=7/7, push=8/8, soft=4.88 > 3.0): Running CPU ES polish (sigma=0.0009, lr=0.0003, 180 gens) with strict L/R symmetry guard.
- **Candidate**: `amp_auto_r01`
- **Gate**: `amp_auto_r01: falls=0 morph=7/7 push=8/8 soft_total=4.88` | `- SOFT: gain 0.0% < 3%`
- **Next State**: `amp_stalls=1`, `next_sigma=0.0006`

### Round 2 — Track A Get-Up (2026-12-17 03:12:45, 15.4 min) -> **ACCEPT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A1 (lift_ok=True, morph30=30/30, soft=5.97, qacc=94.8, HF=20.0%): Running 16-core Zero-IO CPU ES polish on Stage-2 head (sigma=0.0024, lr=0.0008) to drive soft_total -> <4.5 & HF -> <=15%.
- **Base**: `getup_auto_r01` -> **Candidate**: `getup_auto_r02`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=93.0% full_sole=90.5% tilt=7.7d | bangs=4.8 slip=0.16 | qacc=93.3 (<=65) rev=1.54/s (<=1.2) HF=19.8% (<=15%) | pz=0.91m kn=-4.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=74.5d (CMU 127d) | compass=13.2% (CMU 0%) | fpXY=41.8cm (CMU 28cm) | lSlip=0.33 (CMU 0.28) | stage2=6/6 | qa_rise=120.7 | bridge=206`
- **Gate Line**: `CAND  (getup_auto_r02): std6=6/6 morph30=30/30 soft_total=5.61 | lift_ok=True (comp=13.2% liftKn=74.5d fpXY=41.8cm lSlip=0.33 s2=6/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0020`

### Round 2 — Track B Walk/Jog/Run AMP (2026-12-17 03:18:47, 5.9 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (falls=0, morph=7/7, push=8/8, soft=4.88 > 3.0): Running CPU ES polish (sigma=0.0006, lr=0.0003, 180 gens) with strict L/R symmetry guard.
- **Candidate**: `amp_auto_r02`
- **Gate**: `amp_auto_r02: falls=0 morph=7/7 push=8/8 soft_total=4.84` | `- SOFT: gain 0.8% < 3%`
- **Next State**: `amp_stalls=2`, `next_sigma=0.0005`

### Round 3 — Track A Get-Up (2026-12-17 03:33:27, 14.5 min) -> **ACCEPT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A1 (lift_ok=True, morph30=30/30, soft=5.61, qacc=93.3, HF=19.8%): Running 16-core Zero-IO CPU ES polish on Stage-2 head (sigma=0.0020, lr=0.0007) to drive soft_total -> <4.5 & HF -> <=15%.
- **Base**: `getup_auto_r02` -> **Candidate**: `getup_auto_r03`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=93.3% full_sole=90.6% tilt=7.8d | bangs=4.7 slip=0.15 | qacc=92.8 (<=65) rev=1.54/s (<=1.2) HF=19.8% (<=15%) | pz=0.91m kn=-4.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=74.5d (CMU 127d) | compass=12.9% (CMU 0%) | fpXY=41.7cm (CMU 28cm) | lSlip=0.32 (CMU 0.28) | stage2=6/6 | qa_rise=118.9 | bridge=188`
- **Gate Line**: `CAND  (getup_auto_r03): std6=6/6 morph30=30/30 soft_total=5.41 | lift_ok=True (comp=12.9% liftKn=74.5d fpXY=41.7cm lSlip=0.32 s2=6/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0017`

### Round 4 — Track A Get-Up (2026-12-17 03:47:46, 14.2 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A1 (lift_ok=True, morph30=30/30, soft=5.41, qacc=92.8, HF=19.8%): Running 16-core Zero-IO CPU ES polish on Stage-2 head (sigma=0.0017, lr=0.0006) to drive soft_total -> <4.5 & HF -> <=15%.
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r04`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=93.3% full_sole=90.6% tilt=7.8d | bangs=4.7 slip=0.15 | qacc=92.8 (<=65) rev=1.53/s (<=1.2) HF=19.7% (<=15%) | pz=0.91m kn=-4.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=73.0d (CMU 127d) | compass=14.8% (CMU 0%) | fpXY=42.8cm (CMU 28cm) | lSlip=0.32 (CMU 0.28) | stage2=6/6 | qa_rise=120.9 | bridge=225`
- **Gate Line**: `CAND  (getup_auto_r04): std6=6/6 morph30=30/30 soft_total=5.36 | lift_ok=True (comp=14.8% liftKn=73.0d fpXY=42.8cm lSlip=0.32 s2=6/6)`
- **Next State**: `getup_stalls=1`, `next_sigma=0.0012`

### Round 5 — Track A Get-Up (2026-12-17 04:01:58, 14.1 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A1 (lift_ok=True, morph30=30/30, soft=5.41, qacc=92.8, HF=19.8%): Running 16-core Zero-IO CPU ES polish on Stage-2 head (sigma=0.0012, lr=0.0006) to drive soft_total -> <4.5 & HF -> <=15%.
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r05`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=83.2% full_sole=68.5% tilt=12.0d | bangs=4.5 slip=0.28 | qacc=98.1 (<=65) rev=1.82/s (<=1.2) HF=16.0% (<=15%) | pz=0.91m kn=-4.1d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 5/6 | liftKn=89.7d (CMU 127d) | compass=25.2% (CMU 0%) | fpXY=40.3cm (CMU 28cm) | lSlip=0.73 (CMU 0.28) | stage2=5/6 | qa_rise=122.5 | bridge=376`
- **Gate Line**: `CAND  (getup_auto_r05): std6=6/6 morph30=30/30 soft_total=11.65 | lift_ok=False (comp=25.2% liftKn=89.7d fpXY=40.3cm lSlip=0.73 s2=5/6)`
- **Next State**: `getup_stalls=2`, `next_sigma=0.0012`

### Round 6 — Track A Get-Up (2026-12-17 04:12:14, 10.1 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE2_RETRAIN` — Case A4 (ES Stalled 2 rounds): Switching strategy to GPU Stage-2 Specialist Retrain (train_stage2_stand_gpu.py, 50M steps, seed=2501) to escape local basin and package with stage1_policy.bin.
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r06`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=93.3% full_sole=90.7% tilt=7.8d | bangs=4.7 slip=0.18 | qacc=95.4 (<=65) rev=1.76/s (<=1.2) HF=20.1% (<=15%) | pz=0.90m kn=-0.2d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 4/6 | liftKn=71.5d (CMU 127d) | compass=14.2% (CMU 0%) | fpXY=45.5cm (CMU 28cm) | lSlip=0.37 (CMU 0.28) | stage2=6/6 | qa_rise=127.5 | bridge=253`
- **Gate Line**: `CAND  (getup_auto_r06): std6=6/6 morph30=30/30 soft_total=6.24 | lift_ok=False (comp=14.2% liftKn=71.5d fpXY=45.5cm lSlip=0.37 s2=6/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0024`

### Round 7 — Track A Get-Up (2026-12-17 04:26:49, 14.4 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A1 (lift_ok=True, morph30=30/30, soft=5.41, qacc=92.8, HF=19.8%): Running 16-core Zero-IO CPU ES polish on Stage-2 head (sigma=0.0024, lr=0.0006) to drive soft_total -> <4.5 & HF -> <=15%.
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r07`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=93.3% full_sole=90.7% tilt=7.5d | bangs=4.7 slip=0.15 | qacc=92.6 (<=65) rev=1.54/s (<=1.2) HF=19.8% (<=15%) | pz=0.91m kn=-4.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=74.4d (CMU 127d) | compass=13.8% (CMU 0%) | fpXY=41.9cm (CMU 28cm) | lSlip=0.32 (CMU 0.28) | stage2=6/6 | qa_rise=117.8 | bridge=217`
- **Gate Line**: `CAND  (getup_auto_r07): std6=6/6 morph30=30/30 soft_total=5.40 | lift_ok=True (comp=13.8% liftKn=74.4d fpXY=41.9cm lSlip=0.32 s2=6/6)`
- **Next State**: `getup_stalls=1`, `next_sigma=0.0017`

### Round 8 — Track A Get-Up (2026-12-17 04:41:19, 14.4 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A1 (lift_ok=True, morph30=30/30, soft=5.41, qacc=92.8, HF=19.8%): Running 16-core Zero-IO CPU ES polish on Stage-2 head (sigma=0.0017, lr=0.0006) to drive soft_total -> <4.5 & HF -> <=15%.
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r08`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=83.2% full_sole=68.5% tilt=12.0d | bangs=4.5 slip=0.28 | qacc=98.1 (<=65) rev=1.82/s (<=1.2) HF=16.0% (<=15%) | pz=0.91m kn=-4.1d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 5/6 | liftKn=89.7d (CMU 127d) | compass=25.2% (CMU 0%) | fpXY=40.3cm (CMU 28cm) | lSlip=0.73 (CMU 0.28) | stage2=5/6 | qa_rise=122.5 | bridge=376`
- **Gate Line**: `CAND  (getup_auto_r08): std6=6/6 morph30=30/30 soft_total=11.65 | lift_ok=False (comp=25.2% liftKn=89.7d fpXY=40.3cm lSlip=0.73 s2=5/6)`
- **Next State**: `getup_stalls=2`, `next_sigma=0.0012`

## Autonomous Session Ended: 2026-12-17 04:41:19 (elapsed=126.1 min)
- **Final Get-Up Champion**: `getup_auto_r03` (`std6=6/6`, `morph30=30/30`, `soft_total=5.405805217846274`, `lift_ok=True`, `compass=12.923013842424195%`, `liftKn=74.46864254758866d`, `fpXY=41.66204254269674cm`)
- **Final AMP Champion**: `amp_es_v54` (`soft_total=4.877319117970215`, `morph=7/7`, `push=8/8`)
- **Handover Note for Next AI**: Check the latest champion paths above, wire them into `eval_*.py` & `view_*.bat` if newer than the currently wired defaults, run integration tests, and push to GitHub.

---
