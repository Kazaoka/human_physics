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

## Autonomous Session Started: 2026-12-17 06:28:45 (max_rounds=30, max_hours=10.0h, workers=14)
- Initial Get-Up Champion: `getup_auto_r03` (`soft_total=5.405805217846274`, `lift_ok=True`, `morph30=30/30`)
- Initial AMP Champion: `amp_es_v54` (`soft_total=4.877319117970215`, `morph=7/7`, `push=8/8`)

## Autonomous Session Started: 2026-12-17 06:42:30 (max_rounds=30, max_hours=10.0h, workers=14)
- Initial Get-Up Champion: `getup_auto_r03` (`soft_total=5.405805217846274`, `lift_ok=True`, `morph30=30/30`)
- Initial AMP Champion: `amp_es_v54` (`soft_total=4.877319117970215`, `morph=7/7`, `push=8/8`)

## Autonomous Session Started: 2026-12-17 07:09:34 (max_rounds=30, max_hours=10.0h, workers=14)
- Initial Get-Up Champion: `getup_auto_r03` (`soft_total=5.405805217846274`, `lift_ok=True`, `morph30=30/30`)
- Initial AMP Champion: `amp_es_v54` (`soft_total=26.665228892758424`, `morph=7/7`, `push=8/8`)

## Autonomous Session Started: 2026-12-17 07:11:16 (max_rounds=30, max_hours=10.0h, workers=14)
- Initial Get-Up Champion: `getup_auto_r03` (`soft_total=5.405805217846274`, `lift_ok=True`, `morph30=30/30`)
- Initial AMP Champion: `amp_es_v54` (`soft_total=26.665228892758424`, `morph=7/7`, `push=8/8`)

### Round 9 — Track A Get-Up (2026-12-17 07:31:31, 20.1 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=2801) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r09`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=7.6% full_sole=2.5% tilt=80.6d | bangs=1.8 slip=8.48 | qacc=48.9 (<=65) rev=0.94/s (<=1.2) HF=60.1% (<=15%) | pz=0.12m kn=12.4d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=0.2d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=95.4cm (CMU 28cm) | lSlip=8.36 (CMU 0.28) | stage2=0/6 | qa_rise=22.5 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r09): std6=0/6 morph30=0/30 soft_total=134.16 | lift_ok=False (br=0 comp=100.0% liftKn=0.2d fpXY=95.4cm lSlip=8.36 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 9 — Track B Walk/Jog/Run AMP (2026-12-17 07:31:38, 0.0 min) -> **ACCEPT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (falls=0, morph=7/7, push=8/8, soft=26.67 > 3.0): Running CPU ES polish (sigma=0.0018, lr=0.0006, 180 gens) with strict L/R symmetry guard.
- **Candidate**: `amp_auto_r09`
- **Gate**: `amp_auto_r09: falls=0 morph=7/7 push=8/8 soft_total=12.06` | `- soft_total 26.67 -> 12.06 (gain +54.8%)`
- **Next State**: `amp_stalls=0`, `next_sigma=0.0014`

### Round 10 — Track A Get-Up (2026-12-17 07:52:10, 20.4 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=2901) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r10`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=1.4% full_sole=2.9% tilt=85.3d | bangs=0.5 slip=8.39 | qacc=44.0 (<=65) rev=0.66/s (<=1.2) HF=64.8% (<=15%) | pz=0.10m kn=5.4d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=7.1d (CMU 127d) | compass=92.3% (CMU 0%) | fpXY=95.3cm (CMU 28cm) | lSlip=8.51 (CMU 0.28) | stage2=0/6 | qa_rise=14.1 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r10): std6=0/6 morph30=0/30 soft_total=136.15 | lift_ok=False (br=0 comp=92.3% liftKn=7.1d fpXY=95.3cm lSlip=8.51 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 10 — Track B Walk/Jog/Run AMP (2026-12-17 07:52:17, 0.0 min) -> **ACCEPT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (falls=0, morph=7/7, push=8/8, soft=12.06 > 3.0): Running CPU ES polish (sigma=0.0014, lr=0.0005, 180 gens) with strict L/R symmetry guard.
- **Candidate**: `amp_auto_r10`
- **Gate**: `amp_auto_r10: falls=0 morph=7/7 push=8/8 soft_total=9.98` | `- soft_total 12.06 -> 9.98 (gain +17.3%)`
- **Next State**: `amp_stalls=0`, `next_sigma=0.0012`

### Round 11 — Track A Get-Up (2026-12-17 08:12:44, 20.3 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=3001) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r11`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=86.1d | bangs=3.5 slip=8.39 | qacc=47.1 (<=65) rev=0.99/s (<=1.2) HF=46.4% (<=15%) | pz=0.13m kn=15.3d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.9d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=94.6cm (CMU 28cm) | lSlip=9.90 (CMU 0.28) | stage2=0/6 | qa_rise=19.9 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r11): std6=0/6 morph30=0/30 soft_total=133.48 | lift_ok=False (br=0 comp=100.0% liftKn=-0.9d fpXY=94.6cm lSlip=9.90 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 11 — Track B Walk/Jog/Run AMP (2026-12-17 08:12:51, 0.0 min) -> **ACCEPT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (falls=0, morph=7/7, push=8/8, soft=9.98 > 3.0): Running CPU ES polish (sigma=0.0012, lr=0.0004, 180 gens) with strict L/R symmetry guard.
- **Candidate**: `amp_auto_r11`
- **Gate**: `amp_auto_r11: falls=0 morph=7/7 push=8/8 soft_total=9.46` | `- soft_total 9.98 -> 9.46 (gain +5.3%)`
- **Next State**: `amp_stalls=0`, `next_sigma=0.0009`

### Round 12 — Track A Get-Up (2026-12-17 08:33:10, 20.2 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=3101) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r12`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=86.4d | bangs=1.3 slip=8.37 | qacc=44.8 (<=65) rev=0.72/s (<=1.2) HF=62.8% (<=15%) | pz=0.12m kn=22.4d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.9d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=95.5cm (CMU 28cm) | lSlip=8.47 (CMU 0.28) | stage2=0/6 | qa_rise=16.2 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r12): std6=0/6 morph30=0/30 soft_total=136.33 | lift_ok=False (br=0 comp=100.0% liftKn=-0.9d fpXY=95.5cm lSlip=8.47 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 12 — Track B Walk/Jog/Run AMP (2026-12-17 08:33:17, 0.0 min) -> **ACCEPT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (falls=0, morph=7/7, push=8/8, soft=9.46 > 3.0): Running CPU ES polish (sigma=0.0009, lr=0.0003, 180 gens) with strict L/R symmetry guard.
- **Candidate**: `amp_auto_r12`
- **Gate**: `amp_auto_r12: falls=0 morph=7/7 push=8/8 soft_total=8.07` | `- soft_total 9.46 -> 8.07 (gain +14.7%)`
- **Next State**: `amp_stalls=0`, `next_sigma=0.0007`

### Round 13 — Track A Get-Up (2026-12-17 08:53:07, 19.7 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=3201) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r13`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=6.8% full_sole=6.0% tilt=81.1d | bangs=1.2 slip=8.30 | qacc=47.6 (<=65) rev=0.75/s (<=1.2) HF=59.8% (<=15%) | pz=0.16m kn=28.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=12.3d (CMU 127d) | compass=84.4% (CMU 0%) | fpXY=96.1cm (CMU 28cm) | lSlip=8.30 (CMU 0.28) | stage2=0/6 | qa_rise=16.3 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r13): std6=0/6 morph30=0/30 soft_total=132.12 | lift_ok=False (br=0 comp=84.4% liftKn=12.3d fpXY=96.1cm lSlip=8.30 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 13 — Track B Walk/Jog/Run AMP (2026-12-17 08:53:15, 0.0 min) -> **ACCEPT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (falls=0, morph=7/7, push=8/8, soft=8.07 > 3.0): Running CPU ES polish (sigma=0.0007, lr=0.0002, 180 gens) with strict L/R symmetry guard.
- **Candidate**: `amp_auto_r13`
- **Gate**: `amp_auto_r13: falls=0 morph=7/7 push=8/8 soft_total=7.13` | `- soft_total 8.07 -> 7.13 (gain +11.7%)`
- **Next State**: `amp_stalls=0`, `next_sigma=0.0006`

### Round 14 — Track A Get-Up (2026-12-17 09:13:31, 20.2 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=3301) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r14`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=3.6% full_sole=1.2% tilt=85.6d | bangs=1.5 slip=8.34 | qacc=52.9 (<=65) rev=1.12/s (<=1.2) HF=23.7% (<=15%) | pz=0.18m kn=12.3d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.7d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=95.6cm (CMU 28cm) | lSlip=8.26 (CMU 0.28) | stage2=0/6 | qa_rise=23.2 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r14): std6=0/6 morph30=0/30 soft_total=127.59 | lift_ok=False (br=0 comp=100.0% liftKn=-0.7d fpXY=95.6cm lSlip=8.26 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 14 — Track B Walk/Jog/Run AMP (2026-12-17 09:13:39, 0.0 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (falls=0, morph=7/7, push=8/8, soft=7.13 > 3.0): Running CPU ES polish (sigma=0.0006, lr=0.0002, 180 gens) with strict L/R symmetry guard.
- **Candidate**: `amp_auto_r14`
- **Gate**: `amp_auto_r14: falls=0 morph=7/7 push=8/8 soft_total=7.13` | `- SOFT: gain 0.0% < 3%`
- **Next State**: `amp_stalls=1`, `next_sigma=0.0004`

### Round 15 — Track A Get-Up (2026-12-17 09:33:45, 20.0 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=3401) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r15`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=74.2d | bangs=1.7 slip=5.28 | qacc=60.3 (<=65) rev=1.49/s (<=1.2) HF=50.8% (<=15%) | pz=0.19m kn=9.2d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.4d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=90.4cm (CMU 28cm) | lSlip=8.32 (CMU 0.28) | stage2=0/6 | qa_rise=33.3 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r15): std6=0/6 morph30=0/30 soft_total=101.83 | lift_ok=False (br=0 comp=100.0% liftKn=-0.4d fpXY=90.4cm lSlip=8.32 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 15 — Track B Walk/Jog/Run AMP (2026-12-17 09:33:52, 0.0 min) -> **ACCEPT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (falls=0, morph=7/7, push=8/8, soft=7.13 > 3.0): Running CPU ES polish (sigma=0.0004, lr=0.0002, 180 gens) with strict L/R symmetry guard.
- **Candidate**: `amp_auto_r15`
- **Gate**: `amp_auto_r15: falls=0 morph=7/7 push=8/8 soft_total=6.84` | `- soft_total 7.13 -> 6.84 (gain +4.0%)`
- **Next State**: `amp_stalls=0`, `next_sigma=0.0004`

### Round 16 — Track A Get-Up (2026-12-17 09:53:51, 19.8 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=3501) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r16`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=86.7d | bangs=0.8 slip=8.43 | qacc=41.0 (<=65) rev=0.66/s (<=1.2) HF=58.8% (<=15%) | pz=0.09m kn=12.5d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-1.0d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=94.1cm (CMU 28cm) | lSlip=8.32 (CMU 0.28) | stage2=0/6 | qa_rise=12.7 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r16): std6=0/6 morph30=0/30 soft_total=136.09 | lift_ok=False (br=0 comp=100.0% liftKn=-1.0d fpXY=94.1cm lSlip=8.32 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 16 — Track B Walk/Jog/Run AMP (2026-12-17 09:53:58, 0.0 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (falls=0, morph=7/7, push=8/8, soft=6.84 > 3.0): Running CPU ES polish (sigma=0.0004, lr=0.0002, 180 gens) with strict L/R symmetry guard.
- **Candidate**: `amp_auto_r16`
- **Gate**: `amp_auto_r16: falls=0 morph=7/7 push=8/8 soft_total=6.84` | `- SOFT: gain 0.0% < 3%`
- **Next State**: `amp_stalls=1`, `next_sigma=0.0004`

### Round 17 — Track A Get-Up (2026-12-17 10:14:05, 20.0 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=3601) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r17`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=87.4d | bangs=0.5 slip=8.69 | qacc=43.0 (<=65) rev=0.77/s (<=1.2) HF=63.0% (<=15%) | pz=0.09m kn=22.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.9d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=97.1cm (CMU 28cm) | lSlip=9.90 (CMU 0.28) | stage2=0/6 | qa_rise=17.1 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r17): std6=0/6 morph30=0/30 soft_total=139.71 | lift_ok=False (br=0 comp=100.0% liftKn=-0.9d fpXY=97.1cm lSlip=9.90 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 17 — Track B Walk/Jog/Run AMP (2026-12-17 10:14:12, 0.0 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (falls=0, morph=7/7, push=8/8, soft=6.84 > 3.0): Running CPU ES polish (sigma=0.0004, lr=0.0002, 180 gens) with strict L/R symmetry guard.
- **Candidate**: `amp_auto_r17`
- **Gate**: `amp_auto_r17: falls=0 morph=7/7 push=8/8 soft_total=6.84` | `- SOFT: gain 0.0% < 3%`
- **Next State**: `amp_stalls=2`, `next_sigma=0.0004`

### Round 18 — Track A Get-Up (2026-12-17 10:31:42, 17.4 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=3701) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r18`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=1.3% tilt=85.4d | bangs=2.3 slip=8.29 | qacc=41.7 (<=65) rev=0.89/s (<=1.2) HF=58.2% (<=15%) | pz=0.12m kn=4.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=2.1d (CMU 127d) | compass=98.1% (CMU 0%) | fpXY=96.4cm (CMU 28cm) | lSlip=8.30 (CMU 0.28) | stage2=0/6 | qa_rise=15.6 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r18): std6=0/6 morph30=0/30 soft_total=134.14 | lift_ok=False (br=0 comp=98.1% liftKn=2.1d fpXY=96.4cm lSlip=8.30 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 19 — Track A Get-Up (2026-12-17 10:48:45, 16.9 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=3801) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r19`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=86.8d | bangs=0.7 slip=8.37 | qacc=46.0 (<=65) rev=0.68/s (<=1.2) HF=55.0% (<=15%) | pz=0.12m kn=10.1d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=0.3d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=94.8cm (CMU 28cm) | lSlip=8.29 (CMU 0.28) | stage2=0/6 | qa_rise=15.8 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r19): std6=0/6 morph30=0/30 soft_total=134.94 | lift_ok=False (br=0 comp=100.0% liftKn=0.3d fpXY=94.8cm lSlip=8.29 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 20 — Track A Get-Up (2026-12-17 11:06:22, 17.5 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=3901) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r20`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=3.0% full_sole=6.1% tilt=83.5d | bangs=1.5 slip=8.38 | qacc=47.4 (<=65) rev=0.76/s (<=1.2) HF=53.7% (<=15%) | pz=0.11m kn=11.4d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=6.1d (CMU 127d) | compass=95.1% (CMU 0%) | fpXY=95.1cm (CMU 28cm) | lSlip=8.31 (CMU 0.28) | stage2=0/6 | qa_rise=18.1 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r20): std6=0/6 morph30=0/30 soft_total=133.00 | lift_ok=False (br=0 comp=95.1% liftKn=6.1d fpXY=95.1cm lSlip=8.31 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 21 — Track A Get-Up (2026-12-17 11:24:22, 17.9 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=4001) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r21`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=4.2% tilt=84.8d | bangs=1.3 slip=8.45 | qacc=44.9 (<=65) rev=0.75/s (<=1.2) HF=68.8% (<=15%) | pz=0.10m kn=21.6d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=17.9d (CMU 127d) | compass=84.0% (CMU 0%) | fpXY=89.6cm (CMU 28cm) | lSlip=8.36 (CMU 0.28) | stage2=1/6 | qa_rise=17.2 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r21): std6=0/6 morph30=0/30 soft_total=137.66 | lift_ok=False (br=0 comp=84.0% liftKn=17.9d fpXY=89.6cm lSlip=8.36 s2=1/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 22 — Track A Get-Up (2026-12-17 11:42:17, 17.8 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=4101) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r22`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=88.9d | bangs=1.3 slip=8.47 | qacc=41.0 (<=65) rev=0.79/s (<=1.2) HF=59.2% (<=15%) | pz=0.13m kn=5.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=7.1d (CMU 127d) | compass=94.4% (CMU 0%) | fpXY=97.9cm (CMU 28cm) | lSlip=9.90 (CMU 0.28) | stage2=0/6 | qa_rise=15.8 | bridge=3`
- **Gate Line**: `CAND  (getup_auto_r22): std6=0/6 morph30=0/30 soft_total=136.96 | lift_ok=False (br=3 comp=94.4% liftKn=7.1d fpXY=97.9cm lSlip=9.90 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 23 — Track A Get-Up (2026-12-17 12:00:23, 18.0 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=4201) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r23`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=12.5% full_sole=8.3% tilt=77.3d | bangs=1.5 slip=8.37 | qacc=47.7 (<=65) rev=0.78/s (<=1.2) HF=55.7% (<=15%) | pz=0.13m kn=12.5d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=11.4d (CMU 127d) | compass=86.3% (CMU 0%) | fpXY=96.0cm (CMU 28cm) | lSlip=8.43 (CMU 0.28) | stage2=0/6 | qa_rise=18.3 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r23): std6=0/6 morph30=0/30 soft_total=129.89 | lift_ok=False (br=0 comp=86.3% liftKn=11.4d fpXY=96.0cm lSlip=8.43 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 24 — Track A Get-Up (2026-12-17 12:18:02, 17.5 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=4301) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r24`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=88.9d | bangs=0.7 slip=8.51 | qacc=38.9 (<=65) rev=0.63/s (<=1.2) HF=66.9% (<=15%) | pz=0.09m kn=11.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=8.4d (CMU 127d) | compass=88.9% (CMU 0%) | fpXY=90.7cm (CMU 28cm) | lSlip=9.90 (CMU 0.28) | stage2=0/6 | qa_rise=12.4 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r24): std6=0/6 morph30=0/30 soft_total=138.90 | lift_ok=False (br=0 comp=88.9% liftKn=8.4d fpXY=90.7cm lSlip=9.90 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 25 — Track A Get-Up (2026-12-17 12:36:23, 18.2 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=4401) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r25`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=6.0% full_sole=2.4% tilt=82.0d | bangs=1.7 slip=8.54 | qacc=45.2 (<=65) rev=0.80/s (<=1.2) HF=59.4% (<=15%) | pz=0.13m kn=11.2d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=2.5d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=96.1cm (CMU 28cm) | lSlip=8.30 (CMU 0.28) | stage2=0/6 | qa_rise=18.5 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r25): std6=0/6 morph30=0/30 soft_total=135.13 | lift_ok=False (br=0 comp=100.0% liftKn=2.5d fpXY=96.1cm lSlip=8.30 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 26 — Track A Get-Up (2026-12-17 12:53:38, 17.1 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=4501) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r26`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=84.4d | bangs=2.7 slip=8.29 | qacc=40.4 (<=65) rev=1.01/s (<=1.2) HF=57.1% (<=15%) | pz=0.13m kn=3.8d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=8.5d (CMU 127d) | compass=83.3% (CMU 0%) | fpXY=87.0cm (CMU 28cm) | lSlip=9.90 (CMU 0.28) | stage2=0/6 | qa_rise=17.1 | bridge=2`
- **Gate Line**: `CAND  (getup_auto_r26): std6=0/6 morph30=0/30 soft_total=133.86 | lift_ok=False (br=2 comp=83.3% liftKn=8.5d fpXY=87.0cm lSlip=9.90 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 27 — Track A Get-Up (2026-12-17 13:10:53, 17.1 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=4601) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r27`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=88.4d | bangs=1.0 slip=8.33 | qacc=45.4 (<=65) rev=0.85/s (<=1.2) HF=69.9% (<=15%) | pz=0.09m kn=11.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.9d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=88.2cm (CMU 28cm) | lSlip=9.90 (CMU 0.28) | stage2=0/6 | qa_rise=17.4 | bridge=1`
- **Gate Line**: `CAND  (getup_auto_r27): std6=0/6 morph30=0/30 soft_total=137.85 | lift_ok=False (br=1 comp=100.0% liftKn=-0.9d fpXY=88.2cm lSlip=9.90 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 28 — Track A Get-Up (2026-12-17 13:28:31, 17.5 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=4701) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r28`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=86.5d | bangs=1.5 slip=8.50 | qacc=44.1 (<=65) rev=0.71/s (<=1.2) HF=55.5% (<=15%) | pz=0.11m kn=14.2d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.7d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=96.5cm (CMU 28cm) | lSlip=8.43 (CMU 0.28) | stage2=0/6 | qa_rise=16.2 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r28): std6=0/6 morph30=0/30 soft_total=136.22 | lift_ok=False (br=0 comp=100.0% liftKn=-0.7d fpXY=96.5cm lSlip=8.43 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

## Autonomous Session Started: 2026-12-17 13:38:49 (max_rounds=30, max_hours=10.0h, workers=14)
- Initial Get-Up Champion: `getup_auto_r03` (`soft_total=5.405805217846274`, `lift_ok=True`, `morph30=30/30`)
- Initial AMP Champion: `amp_auto_r15` (`soft_total=6.843770165425605`, `morph=7/7`, `push=8/8`)

## Autonomous Session Started: 2026-12-17 13:40:15 (max_rounds=30, max_hours=10.0h, workers=14)
- Initial Get-Up Champion: `getup_auto_r03` (`soft_total=5.405805217846274`, `lift_ok=True`, `morph30=30/30`)
- Initial AMP Champion: `amp_auto_r15` (`soft_total=6.843770165425605`, `morph=7/7`, `push=8/8`)

## Autonomous Session Started: 2026-12-17 13:41:52 (max_rounds=30, max_hours=10.0h, workers=14)
- Initial Get-Up Champion: `getup_auto_r03` (`soft_total=5.405805217846274`, `lift_ok=True`, `morph30=30/30`)
- Initial AMP Champion: `amp_auto_r15` (`soft_total=6.843770165425605`, `morph=7/7`, `push=8/8`)

### Round 29 — Track A Get-Up (2026-12-17 13:59:54, 17.9 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=4801) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r29`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=85.7d | bangs=2.0 slip=8.94 | qacc=50.8 (<=65) rev=0.97/s (<=1.2) HF=55.4% (<=15%) | pz=0.14m kn=3.7d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=7.9d (CMU 127d) | compass=88.1% (CMU 0%) | fpXY=96.5cm (CMU 28cm) | lSlip=9.90 (CMU 0.28) | stage2=0/6 | qa_rise=19.7 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r29): std6=0/6 morph30=0/30 soft_total=140.66 | lift_ok=False (br=0 comp=88.1% liftKn=7.9d fpXY=96.5cm lSlip=9.90 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 30 — Track A Get-Up (2026-12-17 14:17:10, 17.1 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=4901) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r30`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=85.2d | bangs=1.0 slip=8.34 | qacc=44.9 (<=65) rev=0.72/s (<=1.2) HF=57.8% (<=15%) | pz=0.11m kn=5.8d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.6d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=96.5cm (CMU 28cm) | lSlip=9.90 (CMU 0.28) | stage2=0/6 | qa_rise=14.4 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r30): std6=0/6 morph30=0/30 soft_total=134.81 | lift_ok=False (br=0 comp=100.0% liftKn=-0.6d fpXY=96.5cm lSlip=9.90 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 31 — Track A Get-Up (2026-12-17 14:34:19, 17.0 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=5001) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r31`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=90.0d | bangs=0.7 slip=9.90 | qacc=42.2 (<=65) rev=0.62/s (<=1.2) HF=53.8% (<=15%) | pz=0.13m kn=1.4d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=0.2d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=91.8cm (CMU 28cm) | lSlip=9.90 (CMU 0.28) | stage2=0/6 | qa_rise=14.6 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r31): std6=0/6 morph30=0/30 soft_total=150.49 | lift_ok=False (br=0 comp=100.0% liftKn=0.2d fpXY=91.8cm lSlip=9.90 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 32 — Track A Get-Up (2026-12-17 14:51:46, 17.3 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=5101) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r32`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=86.4d | bangs=1.3 slip=8.28 | qacc=42.0 (<=65) rev=0.67/s (<=1.2) HF=55.3% (<=15%) | pz=0.12m kn=8.7d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=5.2d (CMU 127d) | compass=88.9% (CMU 0%) | fpXY=95.4cm (CMU 28cm) | lSlip=8.29 (CMU 0.28) | stage2=0/6 | qa_rise=17.5 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r32): std6=0/6 morph30=0/30 soft_total=133.87 | lift_ok=False (br=0 comp=88.9% liftKn=5.2d fpXY=95.4cm lSlip=8.29 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 33 — Track A Get-Up (2026-12-17 15:09:47, 17.9 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=5201) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r33`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=1.9% tilt=89.6d | bangs=0.5 slip=6.95 | qacc=40.4 (<=65) rev=0.78/s (<=1.2) HF=48.7% (<=15%) | pz=0.21m kn=16.7d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=3.0d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=96.6cm (CMU 28cm) | lSlip=8.46 (CMU 0.28) | stage2=0/6 | qa_rise=17.7 | bridge=4`
- **Gate Line**: `CAND  (getup_auto_r33): std6=0/6 morph30=0/30 soft_total=119.65 | lift_ok=False (br=4 comp=100.0% liftKn=3.0d fpXY=96.6cm lSlip=8.46 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 34 — Track A Get-Up (2026-12-17 15:27:43, 17.8 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=5301) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r34`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=86.5d | bangs=1.0 slip=8.41 | qacc=49.0 (<=65) rev=0.80/s (<=1.2) HF=66.9% (<=15%) | pz=0.09m kn=4.6d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=12.2d (CMU 127d) | compass=91.0% (CMU 0%) | fpXY=91.6cm (CMU 28cm) | lSlip=8.34 (CMU 0.28) | stage2=1/6 | qa_rise=18.8 | bridge=1`
- **Gate Line**: `CAND  (getup_auto_r34): std6=0/6 morph30=0/30 soft_total=137.74 | lift_ok=False (br=1 comp=91.0% liftKn=12.2d fpXY=91.6cm lSlip=8.34 s2=1/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 35 — Track A Get-Up (2026-12-17 15:45:22, 17.5 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=5401) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r35`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=83.4d | bangs=1.0 slip=6.90 | qacc=48.3 (<=65) rev=0.86/s (<=1.2) HF=53.7% (<=15%) | pz=0.12m kn=7.6d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.7d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=94.1cm (CMU 28cm) | lSlip=8.42 (CMU 0.28) | stage2=0/6 | qa_rise=19.8 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r35): std6=0/6 morph30=0/30 soft_total=119.39 | lift_ok=False (br=0 comp=100.0% liftKn=-0.7d fpXY=94.1cm lSlip=8.42 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 36 — Track A Get-Up (2026-12-17 16:02:41, 17.2 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=5501) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r36`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=4.0% full_sole=0.0% tilt=83.1d | bangs=2.2 slip=8.33 | qacc=49.1 (<=65) rev=1.02/s (<=1.2) HF=55.3% (<=15%) | pz=0.10m kn=44.2d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.9d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=95.6cm (CMU 28cm) | lSlip=8.42 (CMU 0.28) | stage2=0/6 | qa_rise=18.3 | bridge=2`
- **Gate Line**: `CAND  (getup_auto_r36): std6=0/6 morph30=0/30 soft_total=133.13 | lift_ok=False (br=2 comp=100.0% liftKn=-0.9d fpXY=95.6cm lSlip=8.42 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 37 — Track A Get-Up (2026-12-17 16:19:53, 17.1 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=5601) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r37`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=11.6% full_sole=7.1% tilt=79.0d | bangs=3.2 slip=8.37 | qacc=44.5 (<=65) rev=0.72/s (<=1.2) HF=61.4% (<=15%) | pz=0.10m kn=26.3d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=17.1d (CMU 127d) | compass=83.3% (CMU 0%) | fpXY=91.3cm (CMU 28cm) | lSlip=8.37 (CMU 0.28) | stage2=1/6 | qa_rise=16.0 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r37): std6=0/6 morph30=0/30 soft_total=131.59 | lift_ok=False (br=0 comp=83.3% liftKn=17.1d fpXY=91.3cm lSlip=8.37 s2=1/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 38 — Track A Get-Up (2026-12-17 16:37:20, 17.3 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=5701) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r38`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=87.7d | bangs=1.2 slip=8.47 | qacc=44.8 (<=65) rev=0.69/s (<=1.2) HF=66.7% (<=15%) | pz=0.09m kn=10.6d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.8d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=95.8cm (CMU 28cm) | lSlip=8.38 (CMU 0.28) | stage2=0/6 | qa_rise=16.3 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r38): std6=0/6 morph30=0/30 soft_total=138.43 | lift_ok=False (br=0 comp=100.0% liftKn=-0.8d fpXY=95.8cm lSlip=8.38 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 39 — Track A Get-Up (2026-12-17 16:54:22, 16.9 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=5801) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r39`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=86.9d | bangs=0.5 slip=8.47 | qacc=42.2 (<=65) rev=0.77/s (<=1.2) HF=71.0% (<=15%) | pz=0.11m kn=2.8d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.5d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=88.6cm (CMU 28cm) | lSlip=9.90 (CMU 0.28) | stage2=0/6 | qa_rise=13.9 | bridge=2`
- **Gate Line**: `CAND  (getup_auto_r39): std6=0/6 morph30=0/30 soft_total=138.96 | lift_ok=False (br=2 comp=100.0% liftKn=-0.5d fpXY=88.6cm lSlip=9.90 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 40 — Track A Get-Up (2026-12-17 17:11:56, 17.4 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=5901) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r40`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=1.7% full_sole=1.7% tilt=83.3d | bangs=2.3 slip=8.51 | qacc=43.5 (<=65) rev=0.80/s (<=1.2) HF=55.9% (<=15%) | pz=0.10m kn=34.5d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.7d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=95.1cm (CMU 28cm) | lSlip=8.66 (CMU 0.28) | stage2=0/6 | qa_rise=15.8 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r40): std6=0/6 morph30=0/30 soft_total=135.18 | lift_ok=False (br=0 comp=100.0% liftKn=-0.7d fpXY=95.1cm lSlip=8.66 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 41 — Track A Get-Up (2026-12-17 17:29:31, 17.4 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=6001) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r41`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=4.2% full_sole=0.0% tilt=82.6d | bangs=0.7 slip=8.48 | qacc=54.0 (<=65) rev=0.93/s (<=1.2) HF=46.6% (<=15%) | pz=0.11m kn=7.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-1.0d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=95.5cm (CMU 28cm) | lSlip=8.43 (CMU 0.28) | stage2=0/6 | qa_rise=21.3 | bridge=3`
- **Gate Line**: `CAND  (getup_auto_r41): std6=0/6 morph30=0/30 soft_total=133.02 | lift_ok=False (br=3 comp=100.0% liftKn=-1.0d fpXY=95.5cm lSlip=8.43 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 42 — Track A Get-Up (2026-12-17 17:46:36, 17.0 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=6101) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r42`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=3.3% tilt=72.3d | bangs=1.0 slip=5.31 | qacc=50.7 (<=65) rev=0.97/s (<=1.2) HF=53.2% (<=15%) | pz=0.18m kn=8.6d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=0.9d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=93.8cm (CMU 28cm) | lSlip=5.13 (CMU 0.28) | stage2=0/6 | qa_rise=22.3 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r42): std6=0/6 morph30=0/30 soft_total=100.96 | lift_ok=False (br=0 comp=100.0% liftKn=0.9d fpXY=93.8cm lSlip=5.13 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 43 — Track A Get-Up (2026-12-17 18:04:09, 17.4 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=6201) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r43`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=2.5% full_sole=1.5% tilt=83.3d | bangs=2.7 slip=8.35 | qacc=46.9 (<=65) rev=0.84/s (<=1.2) HF=53.3% (<=15%) | pz=0.15m kn=10.9d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.7d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=96.9cm (CMU 28cm) | lSlip=8.33 (CMU 0.28) | stage2=0/6 | qa_rise=15.2 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r43): std6=0/6 morph30=0/30 soft_total=133.04 | lift_ok=False (br=0 comp=100.0% liftKn=-0.7d fpXY=96.9cm lSlip=8.33 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 44 — Track A Get-Up (2026-12-17 18:21:40, 17.3 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=6301) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r44`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=88.7d | bangs=2.3 slip=8.36 | qacc=49.5 (<=65) rev=0.81/s (<=1.2) HF=61.2% (<=15%) | pz=0.10m kn=20.4d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-1.0d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=95.7cm (CMU 28cm) | lSlip=8.40 (CMU 0.28) | stage2=0/6 | qa_rise=22.3 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r44): std6=0/6 morph30=0/30 soft_total=136.58 | lift_ok=False (br=0 comp=100.0% liftKn=-1.0d fpXY=95.7cm lSlip=8.40 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 45 — Track A Get-Up (2026-12-17 18:39:11, 17.4 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=6401) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r45`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=10.0% full_sole=6.7% tilt=75.7d | bangs=2.3 slip=3.98 | qacc=73.0 (<=65) rev=1.40/s (<=1.2) HF=37.1% (<=15%) | pz=0.17m kn=-1.1d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.9d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=93.2cm (CMU 28cm) | lSlip=8.47 (CMU 0.28) | stage2=0/6 | qa_rise=30.0 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r45): std6=0/6 morph30=0/30 soft_total=84.04 | lift_ok=False (br=0 comp=100.0% liftKn=-0.9d fpXY=93.2cm lSlip=8.47 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 46 — Track A Get-Up (2026-12-17 18:56:59, 17.7 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=6501) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r46`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=85.9d | bangs=1.2 slip=5.49 | qacc=50.2 (<=65) rev=0.98/s (<=1.2) HF=45.6% (<=15%) | pz=0.10m kn=10.1d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=9.5d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=93.2cm (CMU 28cm) | lSlip=5.45 (CMU 0.28) | stage2=0/6 | qa_rise=23.2 | bridge=4`
- **Gate Line**: `CAND  (getup_auto_r46): std6=0/6 morph30=0/30 soft_total=104.20 | lift_ok=False (br=4 comp=100.0% liftKn=9.5d fpXY=93.2cm lSlip=5.45 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 47 — Track A Get-Up (2026-12-17 19:14:10, 17.1 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=6601) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r47`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=1.3% full_sole=2.6% tilt=85.8d | bangs=1.8 slip=8.38 | qacc=47.3 (<=65) rev=0.86/s (<=1.2) HF=53.8% (<=15%) | pz=0.15m kn=35.9d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=5.9d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=97.1cm (CMU 28cm) | lSlip=8.47 (CMU 0.28) | stage2=0/6 | qa_rise=19.2 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r47): std6=0/6 morph30=0/30 soft_total=134.15 | lift_ok=False (br=0 comp=100.0% liftKn=5.9d fpXY=97.1cm lSlip=8.47 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 48 — Track A Get-Up (2026-12-17 19:31:31, 17.2 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=6701) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r48`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.2% tilt=82.9d | bangs=3.5 slip=5.50 | qacc=64.6 (<=65) rev=1.28/s (<=1.2) HF=32.1% (<=15%) | pz=0.15m kn=24.3d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=4.8d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=93.8cm (CMU 28cm) | lSlip=9.90 (CMU 0.28) | stage2=0/6 | qa_rise=26.2 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r48): std6=0/6 morph30=0/30 soft_total=101.95 | lift_ok=False (br=0 comp=100.0% liftKn=4.8d fpXY=93.8cm lSlip=9.90 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 49 — Track A Get-Up (2026-12-17 19:49:28, 17.8 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=6801) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r49`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=8.3% full_sole=0.0% tilt=79.1d | bangs=0.7 slip=8.57 | qacc=50.3 (<=65) rev=0.68/s (<=1.2) HF=67.1% (<=15%) | pz=0.10m kn=5.9d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.8d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=94.4cm (CMU 28cm) | lSlip=8.58 (CMU 0.28) | stage2=0/6 | qa_rise=13.5 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r49): std6=0/6 morph30=0/30 soft_total=136.30 | lift_ok=False (br=0 comp=100.0% liftKn=-0.8d fpXY=94.4cm lSlip=8.58 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 50 — Track A Get-Up (2026-12-17 20:06:31, 16.9 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=6901) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r50`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=84.2d | bangs=1.7 slip=8.35 | qacc=44.8 (<=65) rev=0.73/s (<=1.2) HF=51.8% (<=15%) | pz=0.11m kn=27.9d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.9d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=87.1cm (CMU 28cm) | lSlip=9.90 (CMU 0.28) | stage2=0/6 | qa_rise=16.5 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r50): std6=0/6 morph30=0/30 soft_total=133.47 | lift_ok=False (br=0 comp=100.0% liftKn=-0.9d fpXY=87.1cm lSlip=9.90 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 51 — Track A Get-Up (2026-12-17 20:23:56, 17.3 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=7001) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r51`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=82.4d | bangs=1.0 slip=7.00 | qacc=46.6 (<=65) rev=0.87/s (<=1.2) HF=56.6% (<=15%) | pz=0.10m kn=12.6d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=14.9d (CMU 127d) | compass=83.3% (CMU 0%) | fpXY=88.3cm (CMU 28cm) | lSlip=8.34 (CMU 0.28) | stage2=1/6 | qa_rise=20.7 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r51): std6=0/6 morph30=0/30 soft_total=120.66 | lift_ok=False (br=0 comp=83.3% liftKn=14.9d fpXY=88.3cm lSlip=8.34 s2=1/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 52 — Track A Get-Up (2026-12-17 20:41:52, 17.8 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=7101) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r52`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=13.9% full_sole=8.3% tilt=78.1d | bangs=1.5 slip=8.37 | qacc=46.4 (<=65) rev=0.70/s (<=1.2) HF=57.8% (<=15%) | pz=0.13m kn=6.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=16.9d (CMU 127d) | compass=83.3% (CMU 0%) | fpXY=91.7cm (CMU 28cm) | lSlip=8.46 (CMU 0.28) | stage2=0/6 | qa_rise=14.9 | bridge=1`
- **Gate Line**: `CAND  (getup_auto_r52): std6=0/6 morph30=0/30 soft_total=130.19 | lift_ok=False (br=1 comp=83.3% liftKn=16.9d fpXY=91.7cm lSlip=8.46 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 53 — Track A Get-Up (2026-12-17 20:59:08, 17.1 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=7201) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r53`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=90.6d | bangs=0.8 slip=8.69 | qacc=58.5 (<=65) rev=1.18/s (<=1.2) HF=23.9% (<=15%) | pz=0.11m kn=10.2d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.6d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=94.8cm (CMU 28cm) | lSlip=9.90 (CMU 0.28) | stage2=0/6 | qa_rise=23.6 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r53): std6=0/6 morph30=0/30 soft_total=133.14 | lift_ok=False (br=0 comp=100.0% liftKn=-0.6d fpXY=94.8cm lSlip=9.90 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 54 — Track A Get-Up (2026-12-17 21:16:14, 17.0 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=7301) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r54`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=87.2d | bangs=0.3 slip=8.43 | qacc=45.4 (<=65) rev=1.04/s (<=1.2) HF=30.2% (<=15%) | pz=0.17m kn=11.4d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=18.7d (CMU 127d) | compass=83.3% (CMU 0%) | fpXY=90.6cm (CMU 28cm) | lSlip=8.38 (CMU 0.28) | stage2=0/6 | qa_rise=22.5 | bridge=5`
- **Gate Line**: `CAND  (getup_auto_r54): std6=0/6 morph30=0/30 soft_total=130.60 | lift_ok=False (br=5 comp=83.3% liftKn=18.7d fpXY=90.6cm lSlip=8.38 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

### Round 55 — Track A Get-Up (2026-12-17 21:33:52, 17.5 min) -> **REJECT**
- **Decision Rule**: `GPU_STAGE1_ZEROBRIDGE` — Case A0 (Supine Bridge Detected: total_bridge=999 > 5): Training brand-new ZERO-BRIDGE Stage-1 on GPU (train_getup_human_gpu.py with DeepMimic/PHC Supine-Bridge Early Termination + J-STAGE Roll->On-Elbow/On-Hand->Half-Kneel, 65M steps, seed=7401) and packaging with Stage-2!
- **Base**: `getup_auto_r03` -> **Candidate**: `getup_auto_r55`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=0.0% full_sole=0.0% tilt=90.0d | bangs=0.3 slip=9.90 | qacc=49.5 (<=65) rev=0.88/s (<=1.2) HF=61.6% (<=15%) | pz=0.10m kn=11.6d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=-0.9d (CMU 127d) | compass=100.0% (CMU 0%) | fpXY=92.6cm (CMU 28cm) | lSlip=9.90 (CMU 0.28) | stage2=0/6 | qa_rise=12.9 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r55): std6=0/6 morph30=0/30 soft_total=152.32 | lift_ok=False (br=0 comp=100.0% liftKn=-0.9d fpXY=92.6cm lSlip=9.90 s2=0/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0026`

## Autonomous Session Started: 2026-12-18 00:54:39 (max_rounds=40, max_hours=5.0h, workers=12)
- Initial Get-Up Champion: `getup_zerobridge_es_v1` (`soft_total=2.888186527821233`, `lift_ok=True`, `morph30=30/30`)
- Initial AMP Champion: `amp_zerolimp_v4` (`soft_total=19.51353475403868`, `morph=7/7`, `push=8/8`)

## Autonomous Session Started: 2026-12-18 00:57:00 (max_rounds=40, max_hours=5.0h, workers=10)
- Initial Get-Up Champion: `getup_zerobridge_es_v1` (`soft_total=2.888186527821233`, `lift_ok=True`, `morph30=30/30`)
- Initial AMP Champion: `amp_zerolimp_v4` (`soft_total=19.51353475403868`, `morph=7/7`, `push=8/8`)

### Round 56 — Track A Get-Up (2026-12-18 01:13:40, 16.5 min) -> **ACCEPT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A1 (lift_ok=True, m30=30/30, soft=2.89, stalls=0 -> layers=head, focus=calm_muscle): qacc=76.5/qa_rise=110.0 dominant -> Uno-Kawato RFD + Hill F-V + Power economy (sigma=0.0022, lr=0.0008, patience=5).
- **Base**: `getup_zerobridge_es_v1` -> **Candidate**: `getup_auto_r56`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=94.6% full_sole=92.1% tilt=4.9d | bangs=3.3 slip=0.12 | qacc=70.6 (<=65) rev=1.07/s (<=1.2) HF=12.9% (<=15%) | pz=0.89m kn=1.2d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=110.2d (CMU 127d) | compass=2.9% (CMU 0%) | fpXY=39.0cm (CMU 28cm) | lSlip=0.35 (CMU 0.28) | stage2=6/6 | qa_rise=92.4 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r56): std6=6/6 morph30=30/30 soft_total=2.15 | lift_ok=True (br=0 comp=2.9% liftKn=110.2d fpXY=39.0cm lSlip=0.35 s2=6/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0019`

### Round 56 — Track B Walk/Jog/Run AMP (2026-12-18 01:18:41, 4.9 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (falls=0, morph=7/7, push=8/8, soft=19.51, stalls=0 -> layers=head, focus=knee_economy): crouchZ=4.62, smoothZ=4.59, limpTurnZ=1.59 -> Crowninshield quad-fatigue + CoT + straight-knee pendulum focus (sigma=0.0016, lr=0.0006, patience=5).
- **Candidate**: `amp_auto_r56`
- **Gate**: `amp_auto_r56: falls=0 morph=7/7 push=8/8 soft_total=19.51` | `- SOFT: gain 0.0% < 3%`
- **Next State**: `amp_stalls=1`, `next_sigma=0.0012`

### Round 57 — Track A Get-Up (2026-12-18 01:24:53, 6.1 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A1 (lift_ok=True, m30=30/30, soft=2.15, stalls=0 -> layers=head, focus=calm_muscle): qacc=70.6/qa_rise=92.4 dominant -> Uno-Kawato RFD + Hill F-V + Power economy (sigma=0.0019, lr=0.0007, patience=5).
- **Base**: `getup_auto_r56` -> **Candidate**: `getup_auto_r57`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=94.6% full_sole=92.1% tilt=4.9d | bangs=3.3 slip=0.12 | qacc=70.6 (<=65) rev=1.07/s (<=1.2) HF=12.9% (<=15%) | pz=0.89m kn=1.2d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=110.2d (CMU 127d) | compass=2.9% (CMU 0%) | fpXY=39.0cm (CMU 28cm) | lSlip=0.35 (CMU 0.28) | stage2=6/6 | qa_rise=92.4 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r57): std6=6/6 morph30=30/30 soft_total=2.15 | lift_ok=True (br=0 comp=2.9% liftKn=110.2d fpXY=39.0cm lSlip=0.35 s2=6/6)`
- **Next State**: `getup_stalls=1`, `next_sigma=0.0015`

### Round 57 — Track B Walk/Jog/Run AMP (2026-12-18 01:29:57, 4.9 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (falls=0, morph=7/7, push=8/8, soft=19.51, stalls=1 -> layers=last2, focus=knee_economy): crouchZ=4.62, smoothZ=4.59, limpTurnZ=1.59 -> Crowninshield quad-fatigue + CoT + straight-knee pendulum focus (sigma=0.0014, lr=0.0005, patience=5).
- **Candidate**: `amp_auto_r57`
- **Gate**: `amp_auto_r57: falls=0 morph=7/7 push=8/8 soft_total=19.51` | `- SOFT: gain 0.0% < 3%`
- **Next State**: `amp_stalls=2`, `next_sigma=0.0008`

### Round 58 — Track A Get-Up (2026-12-18 01:36:18, 6.2 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A1 (lift_ok=True, m30=30/30, soft=2.15, stalls=1 -> layers=last2, focus=calm_muscle): qacc=70.6/qa_rise=92.4 dominant -> Uno-Kawato RFD + Hill F-V + Power economy (sigma=0.0018, lr=0.0006, patience=5).
- **Base**: `getup_auto_r56` -> **Candidate**: `getup_auto_r58`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=94.6% full_sole=92.1% tilt=4.9d | bangs=3.3 slip=0.12 | qacc=70.6 (<=65) rev=1.07/s (<=1.2) HF=12.9% (<=15%) | pz=0.89m kn=1.2d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=110.2d (CMU 127d) | compass=2.9% (CMU 0%) | fpXY=39.0cm (CMU 28cm) | lSlip=0.35 (CMU 0.28) | stage2=6/6 | qa_rise=92.4 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r58): std6=6/6 morph30=30/30 soft_total=2.15 | lift_ok=True (br=0 comp=2.9% liftKn=110.2d fpXY=39.0cm lSlip=0.35 s2=6/6)`
- **Next State**: `getup_stalls=2`, `next_sigma=0.0012`

### Round 58 — Track B Walk/Jog/Run AMP (2026-12-18 01:48:15, 11.8 min) -> **ACCEPT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (falls=0, morph=7/7, push=8/8, soft=19.51, stalls=2 -> layers=last2, focus=smooth_power): 2nd-stall alternate focus (smooth_power) with last2 unfreeze (sigma=0.0010, lr=0.0004, patience=5).
- **Candidate**: `amp_auto_r58`
- **Gate**: `amp_auto_r58: falls=0 morph=7/7 push=8/8 soft_total=15.06` | `- soft_total 19.51 -> 15.06 (gain +22.8%)`
- **Next State**: `amp_stalls=0`, `next_sigma=0.0007`

### Round 59 — Track A Get-Up (2026-12-18 02:05:35, 17.2 min) -> **ACCEPT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A1 (lift_ok=True, m30=30/30, soft=2.15, stalls=2 -> layers=last2, focus=balanced): 2nd-stall multi-objective last2 shake (sigma=0.0012, lr=0.0005, patience=5).
- **Base**: `getup_auto_r56` -> **Candidate**: `getup_auto_r59`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=95.0% full_sole=92.8% tilt=5.2d | bangs=3.3 slip=0.11 | qacc=69.4 (<=65) rev=1.10/s (<=1.2) HF=13.1% (<=15%) | pz=0.89m kn=-0.1d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=112.8d (CMU 127d) | compass=2.7% (CMU 0%) | fpXY=38.5cm (CMU 28cm) | lSlip=0.36 (CMU 0.28) | stage2=6/6 | qa_rise=86.0 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r59): std6=6/6 morph30=30/30 soft_total=2.02 | lift_ok=True (br=0 comp=2.7% liftKn=112.8d fpXY=38.5cm lSlip=0.36 s2=6/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0012`

### Round 59 — Track B Walk/Jog/Run AMP (2026-12-18 02:10:38, 4.9 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (falls=0, morph=7/7, push=8/8, soft=15.06, stalls=0 -> layers=head, focus=knee_economy): crouchZ=3.73, smoothZ=3.71, limpTurnZ=0.10 -> Crowninshield quad-fatigue + CoT + straight-knee pendulum focus (sigma=0.0007, lr=0.0005, patience=5).
- **Candidate**: `amp_auto_r59`
- **Gate**: `amp_auto_r59: falls=0 morph=7/7 push=8/8 soft_total=15.06` | `- SOFT: gain 0.0% < 3%`
- **Next State**: `amp_stalls=1`, `next_sigma=0.0005`

### Round 60 — Track A Get-Up (2026-12-18 02:27:47, 17.0 min) -> **ACCEPT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A1 (lift_ok=True, m30=30/30, soft=2.02, stalls=0 -> layers=head, focus=calm_muscle): qacc=69.4/qa_rise=86.0 dominant -> Uno-Kawato RFD + Hill F-V + Power economy (sigma=0.0012, lr=0.0006, patience=5).
- **Base**: `getup_auto_r59` -> **Candidate**: `getup_auto_r60`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=95.0% full_sole=92.7% tilt=5.2d | bangs=3.3 slip=0.11 | qacc=65.2 (<=65) rev=1.04/s (<=1.2) HF=12.1% (<=15%) | pz=0.89m kn=-2.5d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=112.0d (CMU 127d) | compass=2.0% (CMU 0%) | fpXY=39.0cm (CMU 28cm) | lSlip=0.31 (CMU 0.28) | stage2=6/6 | qa_rise=79.2 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r60): std6=6/6 morph30=30/30 soft_total=1.85 | lift_ok=True (br=0 comp=2.0% liftKn=112.0d fpXY=39.0cm lSlip=0.31 s2=6/6)`
- **Next State**: `getup_stalls=0`, `next_sigma=0.0012`

### Round 60 — Track B Walk/Jog/Run AMP (2026-12-18 02:32:52, 4.9 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (falls=0, morph=7/7, push=8/8, soft=15.06, stalls=1 -> layers=last2, focus=knee_economy): crouchZ=3.73, smoothZ=3.71, limpTurnZ=0.10 -> Crowninshield quad-fatigue + CoT + straight-knee pendulum focus (sigma=0.0014, lr=0.0004, patience=5).
- **Candidate**: `amp_auto_r60`
- **Gate**: `amp_auto_r60: falls=0 morph=7/7 push=8/8 soft_total=15.06` | `- SOFT: gain 0.0% < 3%`
- **Next State**: `amp_stalls=2`, `next_sigma=0.0004`

### Round 61 — Track A Get-Up (2026-12-18 02:39:11, 6.2 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A1 (lift_ok=True, m30=30/30, soft=1.85, stalls=0 -> layers=head, focus=calm_muscle): qacc=65.2/qa_rise=79.2 dominant -> Uno-Kawato RFD + Hill F-V + Power economy (sigma=0.0012, lr=0.0005, patience=5).
- **Base**: `getup_auto_r60` -> **Candidate**: `getup_auto_r61`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=95.0% full_sole=92.7% tilt=5.2d | bangs=3.3 slip=0.11 | qacc=65.2 (<=65) rev=1.04/s (<=1.2) HF=12.1% (<=15%) | pz=0.89m kn=-2.5d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=112.0d (CMU 127d) | compass=2.0% (CMU 0%) | fpXY=39.0cm (CMU 28cm) | lSlip=0.31 (CMU 0.28) | stage2=6/6 | qa_rise=79.2 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r61): std6=6/6 morph30=30/30 soft_total=1.85 | lift_ok=True (br=0 comp=2.0% liftKn=112.0d fpXY=39.0cm lSlip=0.31 s2=6/6)`
- **Next State**: `getup_stalls=1`, `next_sigma=0.0012`

### Round 61 — Track B Walk/Jog/Run AMP (2026-12-18 02:44:19, 5.0 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (falls=0, morph=7/7, push=8/8, soft=15.06, stalls=2 -> layers=last2, focus=smooth_power): 2nd-stall alternate focus (smooth_power) with last2 unfreeze (sigma=0.0010, lr=0.0003, patience=5).
- **Candidate**: `amp_auto_r61`
- **Gate**: `amp_auto_r61: falls=0 morph=7/7 push=8/8 soft_total=15.06` | `- SOFT: gain 0.0% < 3%`
- **Next State**: `amp_stalls=3`, `next_sigma=0.0004`

### Round 62 — Track A Get-Up (2026-12-18 02:50:41, 6.2 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A1 (lift_ok=True, m30=30/30, soft=1.85, stalls=1 -> layers=last2, focus=calm_muscle): qacc=65.2/qa_rise=79.2 dominant -> Uno-Kawato RFD + Hill F-V + Power economy (sigma=0.0018, lr=0.0005, patience=5).
- **Base**: `getup_auto_r60` -> **Candidate**: `getup_auto_r62`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=95.0% full_sole=92.7% tilt=5.2d | bangs=3.3 slip=0.11 | qacc=65.2 (<=65) rev=1.04/s (<=1.2) HF=12.1% (<=15%) | pz=0.89m kn=-2.5d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=112.0d (CMU 127d) | compass=2.0% (CMU 0%) | fpXY=39.0cm (CMU 28cm) | lSlip=0.31 (CMU 0.28) | stage2=6/6 | qa_rise=79.2 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r62): std6=6/6 morph30=30/30 soft_total=1.85 | lift_ok=True (br=0 comp=2.0% liftKn=112.0d fpXY=39.0cm lSlip=0.31 s2=6/6)`
- **Next State**: `getup_stalls=2`, `next_sigma=0.0012`

### Round 63 — Track A Get-Up (2026-12-18 02:57:12, 6.4 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A1 (lift_ok=True, m30=30/30, soft=1.85, stalls=2 -> layers=last2, focus=balanced): 2nd-stall multi-objective last2 shake (sigma=0.0012, lr=0.0004, patience=5).
- **Base**: `getup_auto_r60` -> **Candidate**: `getup_auto_r63`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=95.0% full_sole=92.7% tilt=5.2d | bangs=3.3 slip=0.11 | qacc=65.2 (<=65) rev=1.04/s (<=1.2) HF=12.1% (<=15%) | pz=0.89m kn=-2.5d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=112.0d (CMU 127d) | compass=2.0% (CMU 0%) | fpXY=39.0cm (CMU 28cm) | lSlip=0.31 (CMU 0.28) | stage2=6/6 | qa_rise=79.2 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r63): std6=6/6 morph30=30/30 soft_total=1.85 | lift_ok=True (br=0 comp=2.0% liftKn=112.0d fpXY=39.0cm lSlip=0.31 s2=6/6)`
- **Next State**: `getup_stalls=3`, `next_sigma=0.0012`

## Autonomous Session Ended: 2026-12-18 02:57:12 (elapsed=120.2 min)
- **Final Get-Up Champion**: `getup_auto_r60` (`std6=6/6`, `morph30=30/30`, `soft_total=1.8530164741476474`, `lift_ok=True`, `compass=1.9607843137254901%`, `liftKn=112.0462750915194d`, `fpXY=38.98877307350725cm`)
- **Final AMP Champion**: `amp_auto_r58` (`soft_total=15.063431886404082`, `morph=7/7`, `push=8/8`)
- **Handover Note for Next AI**: Check the latest champion paths above, wire them into `eval_*.py` & `view_*.bat` if newer than the currently wired defaults, run integration tests, and push to GitHub.

---

## Autonomous Session Started: 2026-12-18 06:42:11 (max_rounds=30, max_hours=12.0h, workers=12)
- Initial Get-Up Champion: `getup_muscle_es_v2` (`soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `morph30=30/30`)
- Initial AMP Champion: `amp_muscle_es_v3` (`soft_total=81.33027861221201`, `eq_ok=False`, `speed_ok=False`, `morph=7/7`, `push=8/8`)

### Round 64 — Track B Walk/Jog/Run AMP (2026-12-18 07:14:33, 32.1 min) -> **REJECT**
- **Decision Rule**: `GPU_AMP_EQUIVARIANT` — Case B0 (Zero-Limp & Full-Speed Hard Gate Failed: eq_ok=False [eq=0.1675, legCyc=7.2d, pelvZ=10.7mm], speed_ok=False, GPU attempt 1/4): Warm-starting 45M 4-Critic GPU AMP from amp_v45_eq (sym_weight=25, Straight-Knee Stance Economy + Muscle Physiology) + 15s Exact Mirror Distill.
- **Candidate**: `amp_auto_r64`
- **Gate**: `amp_auto_r64: falls=0 morph=6/7 push=8/8 eq_ok=True speed_ok=False soft_total=68.31` | ``
- **Next State**: `b0_gpu_fails=1`, `amp_stalls=0`, `next_sigma=0.0014`

### Round 65 — Track A Get-Up (2026-12-18 07:33:27, 18.8 min) -> **REJECT**
- **Decision Rule**: `GPU_GETUP_NATURAL` — Case A0 (Visual Posture/Bridge Upgrade Needed: br=0, lift_ok=True, posture_ok=False [lowFz=1.05m, knMin=-4.3d, split=33.2d, yawE=89.0d], GPU attempt 1/4): Training 65M GPU Human-GetUp PPO (Anti-Scorpion + Soft-Knee + Symmetric Stand + Goal-Yaw + Muscle Physiology, amp_w=0.7, seed=9101).
- **Candidate**: `getup_auto_r65`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=93.8% full_sole=92.5% tilt=11.1d | bangs=4.3 slip=0.19 | qacc=91.0 (<=65) rev=1.07/s HF=27.7% | lowFzMax=1.21m knMin=+6.8d splitMax=17.4d yawE=83.8d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=76.7d (CMU 127d) | compass=3.0% | fpXY=30.6cm | lowFzMax=1.20m (<=0.42) | endKnMin=+4.9d (>=0.5) | splitMax=17.4d (<=16) | yawErr=94.0d (max 148.4d) | qa_rise=37.3 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r65): std6=0/6 morph30=0/30 soft_total=20.09 | lift_ok=True (br=0 comp=3.0% liftKn=76.7d fpXY=30.6cm s2=6/6) | posture_ok=False (lowFz=1.21m knMin=+4.9d splitMax=17.4d yawE=83.8d)`
- **Next State**: `a0_fails=1`, `getup_stalls=0`, `next_sigma=0.0024`

### Round 66 — Track B Walk/Jog/Run AMP (2026-12-18 08:05:37, 31.9 min) -> **REJECT**
- **Decision Rule**: `GPU_AMP_EQUIVARIANT` — Case B0 (Zero-Limp & Full-Speed Hard Gate Failed: eq_ok=False [eq=0.1675, legCyc=7.2d, pelvZ=10.7mm], speed_ok=False, GPU attempt 2/4): Warm-starting 45M 4-Critic GPU AMP from amp_v45_eq (sym_weight=25, Straight-Knee Stance Economy + Muscle Physiology) + 15s Exact Mirror Distill.
- **Candidate**: `amp_auto_r66`
- **Gate**: `amp_auto_r66: falls=0 morph=4/7 push=8/8 eq_ok=False speed_ok=False soft_total=85.69` | ``
- **Next State**: `b0_gpu_fails=2`, `amp_stalls=0`, `next_sigma=0.0014`

### Round 67 — Track A Get-Up (2026-12-18 08:24:38, 18.9 min) -> **REJECT**
- **Decision Rule**: `GPU_GETUP_NATURAL` — Case A0 (Visual Posture/Bridge Upgrade Needed: br=0, lift_ok=True, posture_ok=False [lowFz=1.05m, knMin=-4.3d, split=33.2d, yawE=89.0d], GPU attempt 2/4): Training 65M GPU Human-GetUp PPO (Anti-Scorpion + Soft-Knee + Symmetric Stand + Goal-Yaw + Muscle Physiology, amp_w=0.55, seed=9301).
- **Candidate**: `getup_auto_r67`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=91.3% full_sole=90.1% tilt=7.6d | bangs=6.5 slip=0.23 | qacc=92.8 (<=65) rev=1.22/s HF=20.8% | lowFzMax=1.41m knMin=+3.9d splitMax=4.4d yawE=58.7d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=74.8d (CMU 127d) | compass=4.4% | fpXY=52.3cm | lowFzMax=1.47m (<=0.42) | endKnMin=+3.6d (>=0.5) | splitMax=4.2d (<=16) | yawErr=65.9d (max 148.6d) | qa_rise=176.9 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r67): std6=6/6 morph30=30/30 soft_total=19.77 | lift_ok=False (br=0 comp=4.4% liftKn=74.8d fpXY=52.3cm s2=0/6) | posture_ok=False (lowFz=1.47m knMin=+3.6d splitMax=4.4d yawE=58.7d)`
- **Next State**: `a0_fails=2`, `getup_stalls=0`, `next_sigma=0.0024`

### Round 68 — Track B Walk/Jog/Run AMP (2026-12-18 08:56:56, 32.1 min) -> **REJECT**
- **Decision Rule**: `GPU_AMP_EQUIVARIANT` — Case B0 (Zero-Limp & Full-Speed Hard Gate Failed: eq_ok=False [eq=0.1675, legCyc=7.2d, pelvZ=10.7mm], speed_ok=False, GPU attempt 3/4): Warm-starting 45M 4-Critic GPU AMP from amp_v45_eq (sym_weight=25, Straight-Knee Stance Economy + Muscle Physiology) + 15s Exact Mirror Distill.
- **Candidate**: `amp_auto_r68`
- **Gate**: `amp_auto_r68: falls=0 morph=5/7 push=8/8 eq_ok=True speed_ok=True soft_total=61.69` | ``
- **Next State**: `b0_gpu_fails=3`, `amp_stalls=0`, `next_sigma=0.0014`

### Round 69 — Track A Get-Up (2026-12-18 09:15:44, 18.7 min) -> **REJECT**
- **Decision Rule**: `GPU_GETUP_NATURAL` — Case A0 (Visual Posture/Bridge Upgrade Needed: br=0, lift_ok=True, posture_ok=False [lowFz=1.05m, knMin=-4.3d, split=33.2d, yawE=89.0d], GPU attempt 3/4): Training 65M GPU Human-GetUp PPO (Anti-Scorpion + Soft-Knee + Symmetric Stand + Goal-Yaw + Muscle Physiology, amp_w=0.85, seed=9501).
- **Candidate**: `getup_auto_r69`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=91.2% full_sole=90.0% tilt=7.4d | bangs=6.3 slip=0.17 | qacc=96.5 (<=65) rev=1.27/s HF=22.7% | lowFzMax=0.75m knMin=+9.9d splitMax=4.4d yawE=90.6d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 5/6 | liftKn=50.6d (CMU 127d) | compass=54.1% | fpXY=59.1cm | lowFzMax=0.61m (<=0.42) | endKnMin=+10.3d (>=0.5) | splitMax=16.4d (<=16) | yawErr=72.4d (max 133.7d) | qa_rise=172.7 | bridge=1`
- **Gate Line**: `CAND  (getup_auto_r69): std6=6/6 morph30=30/30 soft_total=14.73 | lift_ok=False (br=1 comp=54.1% liftKn=50.6d fpXY=59.1cm s2=1/6) | posture_ok=False (lowFz=0.75m knMin=+9.9d splitMax=16.4d yawE=90.6d)`
- **Next State**: `a0_fails=3`, `getup_stalls=0`, `next_sigma=0.0024`

### Round 70 — Track B Walk/Jog/Run AMP (2026-12-18 09:48:09, 32.2 min) -> **REJECT**
- **Decision Rule**: `GPU_AMP_EQUIVARIANT` — Case B0 (Zero-Limp & Full-Speed Hard Gate Failed: eq_ok=False [eq=0.1675, legCyc=7.2d, pelvZ=10.7mm], speed_ok=False, GPU attempt 4/4): Warm-starting 45M 4-Critic GPU AMP from amp_v45_eq (sym_weight=25, Straight-Knee Stance Economy + Muscle Physiology) + 15s Exact Mirror Distill.
- **Candidate**: `amp_auto_r70`
- **Gate**: `amp_auto_r70: falls=0 morph=5/7 push=8/8 eq_ok=True speed_ok=False soft_total=56.91` | ``
- **Next State**: `b0_gpu_fails=4`, `amp_stalls=0`, `next_sigma=0.0014`

### Round 71 — Track A Get-Up (2026-12-18 10:08:03, 19.8 min) -> **REJECT**
- **Decision Rule**: `GPU_GETUP_NATURAL` — Case A0 (Visual Posture/Bridge Upgrade Needed: br=0, lift_ok=True, posture_ok=False [lowFz=1.05m, knMin=-4.3d, split=33.2d, yawE=89.0d], GPU attempt 4/4): Training 65M GPU Human-GetUp PPO (Anti-Scorpion + Soft-Knee + Symmetric Stand + Goal-Yaw + Muscle Physiology, amp_w=0.65, seed=9701).
- **Candidate**: `getup_auto_r71`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=91.2% full_sole=89.5% tilt=9.1d | bangs=3.7 slip=0.12 | qacc=78.0 (<=65) rev=0.89/s HF=16.7% | lowFzMax=0.89m knMin=+3.9d splitMax=13.0d yawE=95.4d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=97.1d (CMU 127d) | compass=12.2% | fpXY=38.2cm | lowFzMax=0.97m (<=0.42) | endKnMin=+3.5d (>=0.5) | splitMax=13.4d (<=16) | yawErr=88.4d (max 162.0d) | qa_rise=151.8 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r71): std6=6/6 morph30=30/30 soft_total=14.29 | lift_ok=False (br=0 comp=12.2% liftKn=97.1d fpXY=38.2cm s2=6/6) | posture_ok=False (lowFz=0.97m knMin=+3.5d splitMax=13.4d yawE=95.4d)`
- **Next State**: `a0_fails=4`, `getup_stalls=0`, `next_sigma=0.0024`

### Round 72 — Track A Get-Up (2026-12-18 10:13:18, 5.1 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A0-Fallback (a0_fails=4 reached; trying CPU-ES --focus posture_clean --layers head, stalls=0/3).
- **Candidate**: `getup_auto_r72`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=95.0% full_sole=93.2% tilt=6.5d | bangs=3.0 slip=0.06 | qacc=51.6 (<=65) rev=0.80/s HF=12.8% | lowFzMax=1.05m knMin=-4.3d splitMax=32.4d yawE=89.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=109.7d (CMU 127d) | compass=0.0% | fpXY=12.5cm | lowFzMax=0.83m (<=0.42) | endKnMin=-4.3d (>=0.5) | splitMax=33.2d (<=16) | yawErr=97.9d (max 178.9d) | qa_rise=49.3 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r72): std6=6/6 morph30=30/30 soft_total=21.22 | lift_ok=True (br=0 comp=0.0% liftKn=109.7d fpXY=12.5cm s2=6/6) | posture_ok=False (lowFz=1.05m knMin=-4.3d splitMax=33.2d yawE=89.0d)`
- **Next State**: `a0_fails=4`, `getup_stalls=1`, `next_sigma=0.0019`

### Round 73 — Track A Get-Up (2026-12-18 10:18:10, 4.7 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A0-Fallback (a0_fails=4 reached; trying CPU-ES --focus posture_clean --layers last2, stalls=1/3).
- **Candidate**: `getup_auto_r73`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=95.0% full_sole=93.2% tilt=6.5d | bangs=3.0 slip=0.06 | qacc=51.6 (<=65) rev=0.80/s HF=12.8% | lowFzMax=1.05m knMin=-4.3d splitMax=32.4d yawE=89.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=109.7d (CMU 127d) | compass=0.0% | fpXY=12.5cm | lowFzMax=0.83m (<=0.42) | endKnMin=-4.3d (>=0.5) | splitMax=33.2d (<=16) | yawErr=97.9d (max 178.9d) | qa_rise=49.3 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r73): std6=6/6 morph30=30/30 soft_total=21.22 | lift_ok=True (br=0 comp=0.0% liftKn=109.7d fpXY=12.5cm s2=6/6) | posture_ok=False (lowFz=1.05m knMin=-4.3d splitMax=33.2d yawE=89.0d)`
- **Next State**: `a0_fails=4`, `getup_stalls=2`, `next_sigma=0.0015`

### Round 74 — Track A Get-Up (2026-12-18 10:25:16, 7.0 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A0-Fallback (a0_fails=4 reached; trying CPU-ES --focus posture_clean --layers last2, stalls=2/3).
- **Candidate**: `getup_auto_r74`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=95.1% full_sole=91.1% tilt=7.0d | bangs=3.3 slip=0.09 | qacc=54.5 (<=65) rev=0.83/s HF=12.9% | lowFzMax=0.79m knMin=-4.3d splitMax=31.5d yawE=75.7d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=105.8d (CMU 127d) | compass=0.0% | fpXY=20.8cm | lowFzMax=0.76m (<=0.42) | endKnMin=-4.3d (>=0.5) | splitMax=32.0d (<=16) | yawErr=75.2d (max 175.9d) | qa_rise=74.1 | bridge=1`
- **Gate Line**: `CAND  (getup_auto_r74): std6=6/6 morph30=30/30 soft_total=18.12 | lift_ok=True (br=1 comp=0.0% liftKn=105.8d fpXY=20.8cm s2=6/6) | posture_ok=False (lowFz=0.79m knMin=-4.3d splitMax=32.0d yawE=75.7d)`
- **Next State**: `a0_fails=4`, `getup_stalls=3`, `next_sigma=0.0012`

## Autonomous Session Ended: 2026-12-18 10:25:16 (elapsed=223.1 min)
- **Final Get-Up Champion**: `getup_muscle_es_v2` (`std6=6/6`, `morph30=30/30`, `soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `lowFz=1.0513398461077865m`, `knMin=-4.340899395776012d`, `split=33.205043674488955d`, `yawE=88.97894787102202d`)
- **Final AMP Champion**: `amp_muscle_es_v3` (`soft_total=81.33027861221201`, `eq_ok=False`, `speed_ok=False`, `eq=0.1675003629290403`, `legCyc=7.160878490757278d`, `morph=7/7`, `push=8/8`)

---

## Autonomous Session Started: 2026-12-18 18:55:02 (max_rounds=30, max_hours=1.0h, workers=12)
- Initial Get-Up Champion: `getup_muscle_es_v2` (`soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `morph30=30/30`)
- Initial AMP Champion: `amp_muscle_es_v3` (`soft_total=81.33027861221201`, `eq_ok=False`, `speed_ok=False`, `morph=7/7`, `push=8/8`)

### Round 76 — Track B Walk/Jog/Run AMP (2026-12-18 19:26:55, 31.7 min) -> **REJECT**
- **Decision Rule**: `GPU_AMP_EQUIVARIANT` — Case B0 (Zero-Limp & Full-Speed Hard Gate Failed: eq_ok=False [eq=0.1675, legCyc=7.2d, pelvZ=10.7mm], speed_ok=False, GPU attempt 1/4): Warm-starting 45M 4-Critic GPU AMP from amp_v45_eq (sym_weight=25, Straight-Knee Stance Economy + Muscle Physiology) + 15s Exact Mirror Distill.
- **Candidate**: `amp_auto_r76`
- **Gate**: `amp_auto_r76: falls=0 morph=4/7 push=8/8 eq_ok=False speed_ok=False soft_total=71.81` | ``
- **Next State**: `b0_gpu_fails=1`, `amp_stalls=0`, `next_sigma=0.0014`

### Round 77 — Track A Get-Up (2026-12-18 19:46:55, 19.9 min) -> **REJECT**
- **Decision Rule**: `GPU_GETUP_NATURAL` — Case A0 (Visual Posture/Bridge Upgrade Needed: br=0, lift_ok=True, posture_ok=False [lowFz=1.05m, knMin=-4.3d, split=33.2d, yawE=89.0d], GPU attempt 1/4): Training 65M GPU Human-GetUp PPO (Anti-Scorpion + Soft-Knee + Symmetric Stand + Goal-Yaw + Muscle Physiology, amp_w=0.7, seed=10101).
- **Candidate**: `getup_auto_r77`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=86.1% full_sole=83.7% tilt=19.6d | bangs=2.7 slip=0.16 | qacc=77.9 (<=65) rev=1.04/s HF=17.3% | lowFzMax=1.07m knMin=+7.7d splitMax=42.1d yawE=95.3d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=81.3d (CMU 127d) | compass=0.0% | fpXY=34.1cm | lowFzMax=1.00m (<=0.42) | endKnMin=+8.0d (>=0.5) | splitMax=41.4d (<=16) | yawErr=73.5d (max 162.5d) | qa_rise=28.4 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r77): std6=0/6 morph30=0/30 soft_total=25.24 | lift_ok=True (br=0 comp=0.0% liftKn=81.3d fpXY=34.1cm s2=6/6) | posture_ok=False (lowFz=1.07m knMin=+7.7d splitMax=42.1d yawE=95.3d)`
- **Next State**: `a0_fails=1`, `getup_stalls=0`, `next_sigma=0.0024`

### Round 78 — Track B Walk/Jog/Run AMP (2026-12-18 20:18:22, 31.2 min) -> **REJECT**
- **Decision Rule**: `GPU_AMP_EQUIVARIANT` — Case B0 (Zero-Limp & Full-Speed Hard Gate Failed: eq_ok=False [eq=0.1675, legCyc=7.2d, pelvZ=10.7mm], speed_ok=False, GPU attempt 2/4): Warm-starting 45M 4-Critic GPU AMP from amp_v45_eq (sym_weight=25, Straight-Knee Stance Economy + Muscle Physiology) + 15s Exact Mirror Distill.
- **Candidate**: `amp_auto_r78`
- **Gate**: `amp_auto_r78: falls=0 morph=3/7 push=8/8 eq_ok=False speed_ok=False soft_total=105.75` | ``
- **Next State**: `b0_gpu_fails=2`, `amp_stalls=0`, `next_sigma=0.0014`

## Autonomous Session Ended: 2026-12-18 20:18:22 (elapsed=83.3 min)
- **Final Get-Up Champion**: `getup_muscle_es_v2` (`std6=6/6`, `morph30=30/30`, `soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `lowFz=1.0513398461077865m`, `knMin=-4.340899395776012d`, `split=33.205043674488955d`, `yawE=88.97894787102202d`)
- **Final AMP Champion**: `amp_muscle_es_v3` (`soft_total=81.33027861221201`, `eq_ok=False`, `speed_ok=False`, `eq=0.1675003629290403`, `legCyc=7.160878490757278d`, `morph=7/7`, `push=8/8`)

---

## Autonomous Session Started: 2026-12-18 23:40:02 (max_rounds=4, max_hours=0.2h, workers=12)
- Initial Get-Up Champion: `getup_muscle_es_v2` (`soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `morph30=30/30`)
- Initial AMP Champion: `amp_v45_eq` (`soft_total=31.774191785127915`, `eq_ok=True`, `speed_ok=True`, `morph=7/7`, `push=8/8`)

### Round 79 — Track A Get-Up (2026-12-19 00:03:06, 22.6 min) -> **REJECT**
- **Decision Rule**: `GPU_GETUP_NATURAL` — Case A0 (Visual Posture/Bridge Upgrade Needed: br=0, lift_ok=True, posture_ok=False [lowFz=1.05m, knMin=-4.3d, split=33.2d, yawE=89.0d], GPU attempt 1/4): Training 65M GPU Human-GetUp PPO (Anti-Scorpion + Soft-Knee + Symmetric Stand + Goal-Yaw + Muscle Physiology, amp_w=0.7, seed=11001).
- **Candidate**: `getup_auto_r79`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=56.6% full_sole=51.6% tilt=41.8d | bangs=3.3 slip=3.44 | qacc=81.3 (<=65) rev=1.49/s HF=29.9% | lowFzMax=1.36m knMin=-3.3d splitMax=32.9d yawE=53.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=47.2d (CMU 127d) | compass=34.9% | fpXY=49.8cm | lowFzMax=1.37m (<=0.42) | endKnMin=-3.3d (>=0.5) | splitMax=32.8d (<=16) | yawErr=49.0d (max 109.5d) | qa_rise=43.4 | bridge=17`
- **Gate Line**: `CAND  (getup_auto_r79): std6=0/6 morph30=0/30 soft_total=73.27 | lift_ok=False (br=17 comp=34.9% liftKn=47.2d fpXY=49.8cm s2=4/6) | posture_ok=False (lowFz=1.37m knMin=-3.3d splitMax=32.9d yawE=53.0d)`
- **Next State**: `a0_fails=1`, `getup_stalls=0`, `next_sigma=0.0024`

### Round 79 — Track B Walk/Jog/Run AMP (2026-12-19 00:03:22, 22.9 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (eq_ok=True, speed_ok=True, soft=31.77, stalls=0 -> layers=head, focus=knee_economy): crouchZ=9.41, smoothZ=6.70, limpTurnZ=1.69 -> Crowninshield quad-fatigue + CoT + straight-knee pendulum focus (sigma=0.0014, lr=0.0006, patience=5 + 15s mirror snap-back).
- **Candidate**: `amp_auto_r79`
- **Gate**: `amp_auto_r79: falls=0 morph=7/7 push=8/8 eq_ok=True speed_ok=True soft_total=31.77` | `- SOFT: gain 0.0% < 3%`
- **Next State**: `b0_gpu_fails=0`, `amp_stalls=1`, `next_sigma=0.0011`

## Autonomous Session Ended: 2026-12-19 00:03:22 (elapsed=23.3 min)
- **Final Get-Up Champion**: `getup_muscle_es_v2` (`std6=6/6`, `morph30=30/30`, `soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `lowFz=1.0513398461077865m`, `knMin=-4.340899395776012d`, `split=33.205043674488955d`, `yawE=88.97894787102202d`)
- **Final AMP Champion**: `amp_v45_eq` (`soft_total=31.774191785127915`, `eq_ok=True`, `speed_ok=True`, `eq=0.003594396797636125`, `legCyc=1.018155641895827d`, `morph=7/7`, `push=8/8`)

---

## Autonomous Session Started: 2026-12-19 00:12:00 (max_rounds=4, max_hours=0.2h, workers=12)
- Initial Get-Up Champion: `getup_muscle_es_v2` (`soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `morph30=30/30`)
- Initial AMP Champion: `amp_v45_eq` (`soft_total=31.774191785127915`, `eq_ok=True`, `speed_ok=True`, `morph=7/7`, `push=8/8`)

### Round 80 — Track A Get-Up (2026-12-19 00:35:05, 22.6 min) -> **REJECT**
- **Decision Rule**: `GPU_GETUP_NATURAL` — Case A0 (Visual Posture/Bridge Upgrade Needed: br=0, lift_ok=True, posture_ok=False [lowFz=1.05m, knMin=-4.3d, split=33.2d, yawE=89.0d], GPU attempt 2/4): Training 65M GPU Human-GetUp PPO (Anti-Scorpion + Soft-Knee + Symmetric Stand + Goal-Yaw + Muscle Physiology, amp_w=0.55, seed=11101).
- **Candidate**: `getup_auto_r80`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=67.0% full_sole=67.5% tilt=24.1d | bangs=7.0 slip=0.50 | qacc=119.6 (<=65) rev=2.74/s HF=25.2% | lowFzMax=1.19m knMin=-2.7d splitMax=19.1d yawE=78.5d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=50.2d (CMU 127d) | compass=32.4% | fpXY=46.3cm | lowFzMax=1.28m (<=0.42) | endKnMin=-3.8d (>=0.5) | splitMax=19.3d (<=16) | yawErr=83.0d (max 141.0d) | qa_rise=78.0 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r80): std6=0/6 morph30=3/30 soft_total=39.16 | lift_ok=False (br=0 comp=32.4% liftKn=50.2d fpXY=46.3cm s2=6/6) | posture_ok=False (lowFz=1.28m knMin=-3.8d splitMax=19.3d yawE=78.5d)`
- **Next State**: `a0_fails=2`, `getup_stalls=0`, `next_sigma=0.0024`

### Round 80 — Track B Walk/Jog/Run AMP (2026-12-19 00:35:21, 23.0 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (eq_ok=True, speed_ok=True, soft=31.77, stalls=1 -> layers=last2, focus=knee_economy): crouchZ=9.41, smoothZ=6.70, limpTurnZ=1.69 -> Crowninshield quad-fatigue + CoT + straight-knee pendulum focus (sigma=0.0013, lr=0.0005, patience=5 + 15s mirror snap-back).
- **Candidate**: `amp_auto_r80`
- **Gate**: `amp_auto_r80: falls=0 morph=7/7 push=8/8 eq_ok=True speed_ok=True soft_total=31.77` | `- SOFT: gain 0.0% < 3%`
- **Next State**: `b0_gpu_fails=0`, `amp_stalls=2`, `next_sigma=0.0009`

## Autonomous Session Ended: 2026-12-19 00:35:21 (elapsed=23.3 min)
- **Final Get-Up Champion**: `getup_muscle_es_v2` (`std6=6/6`, `morph30=30/30`, `soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `lowFz=1.0513398461077865m`, `knMin=-4.340899395776012d`, `split=33.205043674488955d`, `yawE=88.97894787102202d`)
- **Final AMP Champion**: `amp_v45_eq` (`soft_total=31.774191785127915`, `eq_ok=True`, `speed_ok=True`, `eq=0.003594396797636125`, `legCyc=1.018155641895827d`, `morph=7/7`, `push=8/8`)

---

## Autonomous Session Started: 2026-12-19 07:10:28 (max_rounds=1, max_hours=1.0h, workers=12)
- Initial Get-Up Champion: `getup_muscle_es_v2` (`soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `morph30=30/30`)
- Initial AMP Champion: `amp_v45_eq` (`soft_total=31.774191785127915`, `eq_ok=True`, `speed_ok=True`, `morph=7/7`, `push=8/8`)

### Round 81 — Track A Get-Up (2026-12-19 07:32:49, 21.9 min) -> **REJECT**
- **Decision Rule**: `GPU_GETUP_NATURAL` — Case A0 (Visual Posture/Bridge Upgrade Needed: br=0, lift_ok=True, posture_ok=False [lowFz=1.05m, knMin=-4.3d, split=33.2d, yawE=89.0d], GPU attempt 1/4): Training 65M GPU Human-GetUp PPO (Anti-Scorpion + Soft-Knee + Symmetric Stand + Goal-Yaw + Muscle Physiology, amp_w=0.7, seed=12001).
- **Candidate**: `getup_auto_r81`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=45.6% full_sole=44.6% tilt=46.5d | bangs=2.3 slip=3.72 | qacc=66.2 (<=65) rev=0.89/s HF=26.3% | lowFzMax=0.59m knMin=-4.2d splitMax=75.1d yawE=99.3d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=60.0d (CMU 127d) | compass=18.2% | fpXY=32.1cm | lowFzMax=1.08m (<=0.42) | endKnMin=-4.0d (>=0.5) | splitMax=75.0d (<=16) | yawErr=84.1d (max 178.7d) | bothLoad=5/6 | qa_rise=28.4 | bridge=5`
- **Gate Line**: `CAND  (getup_auto_r81): std6=0/6 morph30=0/30 soft_total=79.85 | lift_ok=False (br=5 comp=18.2% liftKn=60.0d fpXY=32.1cm s2=3/6) | posture_ok=False (lowFz=1.08m knMin=-4.2d splitMax=75.1d yawE=99.3d)`
- **Next State**: `a0_fails=1`, `getup_stalls=0`, `next_sigma=0.0024`

### Round 81 — Track B Walk/Jog/Run AMP (2026-12-19 07:33:04, 22.2 min) -> **ACCEPT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (eq_ok=True, speed_ok=True, soft=31.77, stalls=0 -> layers=head, focus=knee_economy): crouchZ=9.41, smoothZ=6.70, limpTurnZ=1.69 -> Crowninshield quad-fatigue + CoT + straight-knee pendulum focus (sigma=0.0020, lr=0.0008, patience=5 + 15s mirror snap-back).
- **Candidate**: `amp_auto_r81_eq`
- **Gate**: `amp_auto_r81_eq: falls=0 morph=7/7 push=8/8 eq_ok=True speed_ok=True soft_total=22.68` | `- soft_total 31.77 -> 22.68 (gain +28.6%)`
- **Next State**: `b0_gpu_fails=0`, `amp_stalls=0`, `next_sigma=0.0017`

## Autonomous Session Ended: 2026-12-19 07:33:04 (elapsed=22.6 min)
- **Final Get-Up Champion**: `getup_muscle_es_v2` (`std6=6/6`, `morph30=30/30`, `soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `lowFz=1.0513398461077865m`, `knMin=-4.340899395776012d`, `split=33.205043674488955d`, `yawE=88.97894787102202d`)
- **Final AMP Champion**: `amp_auto_r81_eq` (`soft_total=22.676533359292502`, `eq_ok=True`, `speed_ok=True`, `eq=0.0024390189100370148`, `legCyc=0.767132378299584d`, `morph=7/7`, `push=8/8`)

---

## Autonomous Session Started: 2026-12-19 07:34:29 (max_rounds=1, max_hours=1.0h, workers=12)
- Initial Get-Up Champion: `getup_muscle_es_v2` (`soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `morph30=30/30`)
- Initial AMP Champion: `amp_auto_r81_eq` (`soft_total=22.676533359292502`, `eq_ok=True`, `speed_ok=True`, `morph=7/7`, `push=8/8`)

### Round 82 — Track A Get-Up (2026-12-19 07:56:11, 21.2 min) -> **REJECT**
- **Decision Rule**: `GPU_GETUP_NATURAL` — Case A0 (Visual Posture/Bridge Upgrade Needed: br=0, lift_ok=True, posture_ok=False [lowFz=1.05m, knMin=-4.3d, split=33.2d, yawE=89.0d], GPU attempt 1/4): Training 65M GPU Human-GetUp PPO (Anti-Scorpion + Soft-Knee + Symmetric Stand + Goal-Yaw + Muscle Physiology, amp_w=0.7, seed=12101).
- **Candidate**: `getup_auto_r82`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=69.2% full_sole=50.0% tilt=27.1d | bangs=9.0 slip=0.48 | qacc=113.5 (<=65) rev=2.52/s HF=23.1% | lowFzMax=1.14m knMin=+26.3d splitMax=17.6d yawE=102.4d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=74.4d (CMU 127d) | compass=10.0% | fpXY=25.0cm | lowFzMax=1.21m (<=0.42) | endKnMin=-2.0d (>=0.5) | splitMax=41.6d (<=16) | yawErr=83.1d (max 148.5d) | bothLoad=6/6 | qa_rise=66.8 | bridge=1`
- **Gate Line**: `CAND  (getup_auto_r82): std6=0/6 morph30=0/30 soft_total=40.48 | lift_ok=True (br=1 comp=10.0% liftKn=74.4d fpXY=25.0cm s2=6/6) | posture_ok=False (lowFz=1.21m knMin=-2.0d splitMax=41.6d yawE=102.4d)`
- **Next State**: `a0_fails=1`, `getup_stalls=0`, `next_sigma=0.0024`

### Round 82 — Track B Walk/Jog/Run AMP (2026-12-19 07:56:26, 21.6 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (eq_ok=True, speed_ok=True, soft=22.68, stalls=0 -> layers=head, focus=knee_economy): crouchZ=7.20, smoothZ=5.47, limpTurnZ=1.04 -> Crowninshield quad-fatigue + CoT + straight-knee pendulum focus (sigma=0.0017, lr=0.0006, patience=5 + 15s mirror snap-back).
- **Candidate**: `amp_auto_r82`
- **Gate**: `amp_auto_r82: falls=0 morph=7/7 push=8/8 eq_ok=True speed_ok=True soft_total=22.68` | `- SOFT: gain 0.0% < 3%`
- **Next State**: `b0_gpu_fails=0`, `amp_stalls=1`, `next_sigma=0.0013`

## Autonomous Session Ended: 2026-12-19 07:56:26 (elapsed=22.0 min)
- **Final Get-Up Champion**: `getup_muscle_es_v2` (`std6=6/6`, `morph30=30/30`, `soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `lowFz=1.0513398461077865m`, `knMin=-4.340899395776012d`, `split=33.205043674488955d`, `yawE=88.97894787102202d`)
- **Final AMP Champion**: `amp_auto_r81_eq` (`soft_total=22.676533359292502`, `eq_ok=True`, `speed_ok=True`, `eq=0.0024390189100370148`, `legCyc=0.767132378299584d`, `morph=7/7`, `push=8/8`)

---

## Autonomous Session Started: 2026-12-19 08:10:58 (max_rounds=1, max_hours=1.0h, workers=12)
- Initial Get-Up Champion: `getup_muscle_es_v2` (`soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `morph30=30/30`)
- Initial AMP Champion: `amp_auto_r81_eq` (`soft_total=36.67292872897243`, `eq_ok=True`, `speed_ok=True`, `morph=7/7`, `push=8/8`)

### Round 83 — Track A Get-Up (2026-12-19 08:32:51, 21.4 min) -> **REJECT**
- **Decision Rule**: `GPU_GETUP_NATURAL` — Case A0 (Visual Posture/Bridge Upgrade Needed: br=0, lift_ok=True, posture_ok=False [lowFz=1.05m, knMin=-4.3d, split=33.2d, yawE=89.0d], GPU attempt 1/4): Training 65M GPU Human-GetUp PPO (Anti-Scorpion + Soft-Knee + Symmetric Stand + Goal-Yaw + Muscle Physiology, amp_w=0.7, seed=12201).
- **Candidate**: `getup_auto_r83`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=83.8% full_sole=79.2% tilt=16.5d | bangs=7.7 slip=0.30 | qacc=129.7 (<=65) rev=2.41/s HF=29.6% | lowFzMax=1.25m knMin=+0.5d splitMax=42.1d yawE=95.6d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=65.3d (CMU 127d) | compass=7.5% | fpXY=22.7cm | lowFzMax=1.21m (<=0.42) | endKnMin=+11.6d (>=0.5) | splitMax=27.7d (<=16) | yawErr=60.7d (max 100.1d) | bothLoad=6/6 | qa_rise=84.8 | bridge=3`
- **Gate Line**: `CAND  (getup_auto_r83): std6=0/6 morph30=0/30 soft_total=35.13 | lift_ok=True (br=3 comp=7.5% liftKn=65.3d fpXY=22.7cm s2=6/6) | posture_ok=False (lowFz=1.25m knMin=+0.5d splitMax=42.1d yawE=95.6d)`
- **Next State**: `a0_fails=1`, `getup_stalls=0`, `next_sigma=0.0024`

### Round 83 — Track B Walk/Jog/Run AMP (2026-12-19 08:33:06, 21.7 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (eq_ok=True, speed_ok=True, soft=36.67, stalls=0 -> layers=head, focus=knee_economy): crouchZ=7.20, smoothZ=5.47, limpTurnZ=1.04 -> Crowninshield quad-fatigue + CoT + straight-knee pendulum focus (sigma=0.0018, lr=0.0007, patience=5 + 15s mirror snap-back).
- **Candidate**: `amp_auto_r83`
- **Gate**: `amp_auto_r83: falls=0 morph=7/7 push=8/8 eq_ok=False speed_ok=False soft_total=59.78` | `- SOFT: gain -63.0% < 3%`
- **Next State**: `b0_gpu_fails=0`, `amp_stalls=1`, `next_sigma=0.0014`

## Autonomous Session Ended: 2026-12-19 08:33:06 (elapsed=22.1 min)
- **Final Get-Up Champion**: `getup_muscle_es_v2` (`std6=6/6`, `morph30=30/30`, `soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `lowFz=1.0513398461077865m`, `knMin=-4.340899395776012d`, `split=33.205043674488955d`, `yawE=88.97894787102202d`)
- **Final AMP Champion**: `amp_auto_r81_eq` (`soft_total=36.67292872897243`, `eq_ok=True`, `speed_ok=True`, `eq=0.0024390189100370148`, `legCyc=0.767132378299584d`, `morph=7/7`, `push=8/8`)

---

## Autonomous Session Started: 2026-12-19 09:49:55 (max_rounds=1, max_hours=1.5h, workers=12)
- Initial Get-Up Champion: `getup_muscle_es_v2` (`soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `morph30=30/30`)
- Initial AMP Champion: `amp_auto_r81_eq` (`soft_total=36.67292872897243`, `eq_ok=True`, `speed_ok=True`, `morph=7/7`, `push=8/8`)

### Round 84 — Track A Get-Up (2026-12-19 10:28:07, 37.7 min) -> **REJECT**
- **Decision Rule**: `GPU_GETUP_NATURAL` — Case A0 (Visual Posture/Bridge Upgrade Needed: br=0, lift_ok=True, posture_ok=False [lowFz=1.05m, knMin=-4.3d, split=33.2d, yawE=89.0d], GPU attempt 1/4): Training 90M GPU Human-GetUp PPO (Anti-Scorpion + Soft-Knee + Symmetric Stand + Both-Feet Squat RSI + Goal-Yaw + Muscle Physiology, amp_w=0.7, seed=12301).
- **Candidate**: `getup_auto_r84`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=59.3% full_sole=43.4% tilt=34.9d | bangs=2.0 slip=1.79 | qacc=50.5 (<=65) rev=0.65/s HF=26.5% | lowFzMax=1.03m knMin=-4.7d splitMax=3.2d yawE=62.4d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=4.5d (CMU 127d) | compass=100.0% | fpXY=78.2cm | lowFzMax=1.08m (<=0.42) | endKnMin=-4.7d (>=0.5) | splitMax=3.5d (<=16) | yawErr=67.2d (max 135.3d) | bothLoad=0/6 | qa_rise=20.1 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r84): std6=0/6 morph30=0/30 soft_total=50.94 | lift_ok=False (br=0 comp=100.0% liftKn=4.5d fpXY=78.2cm s2=0/6) | posture_ok=False (lowFz=1.08m knMin=-4.7d splitMax=3.5d yawE=62.4d)`
- **Next State**: `a0_fails=1`, `getup_stalls=0`, `next_sigma=0.0024`

### Round 84 — Track B Walk/Jog/Run AMP (2026-12-19 10:28:23, 38.1 min) -> **ACCEPT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (eq_ok=True, speed_ok=True, soft=36.67, stalls=0 -> layers=head, focus=knee_economy): crouchZ=7.20, smoothZ=5.47, limpTurnZ=1.04 -> Crowninshield quad-fatigue + CoT + straight-knee pendulum focus (sigma=0.0020, lr=0.0008, patience=5 + 15s mirror snap-back).
- **Candidate**: `amp_auto_r84_eq`
- **Gate**: `amp_auto_r84_eq: falls=0 morph=7/7 push=8/8 eq_ok=True speed_ok=True soft_total=18.43` | `- soft_total 36.67 -> 18.43 (gain +49.7%)`
- **Next State**: `b0_gpu_fails=0`, `amp_stalls=0`, `next_sigma=0.0017`

## Autonomous Session Ended: 2026-12-19 10:28:23 (elapsed=38.5 min)
- **Final Get-Up Champion**: `getup_muscle_es_v2` (`std6=6/6`, `morph30=30/30`, `soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `lowFz=1.0513398461077865m`, `knMin=-4.340899395776012d`, `split=33.205043674488955d`, `yawE=88.97894787102202d`)
- **Final AMP Champion**: `amp_auto_r84_eq` (`soft_total=18.43128257794031`, `eq_ok=True`, `speed_ok=True`, `eq=0.0029730229843594803`, `legCyc=0.6994977129708343d`, `morph=7/7`, `push=8/8`)

---

## Autonomous Session Started: 2026-12-19 10:37:12 (max_rounds=1, max_hours=1.0h, workers=12)
- Initial Get-Up Champion: `getup_muscle_es_v2` (`soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `morph30=30/30`)
- Initial AMP Champion: `amp_auto_r84_eq` (`soft_total=18.43128257794031`, `eq_ok=True`, `speed_ok=True`, `morph=7/7`, `push=8/8`)

### Round 85 — Track A Get-Up (2026-12-19 11:01:54, 24.2 min) -> **REJECT**
- **Decision Rule**: `GPU_GETUP_NATURAL` — Case A0 (Visual Posture/Bridge Upgrade Needed: br=0, lift_ok=True, posture_ok=False [lowFz=1.05m, knMin=-4.3d, split=33.2d, yawE=89.0d], GPU attempt 2/4): Training 90M GPU Human-GetUp PPO (Anti-Scorpion + Soft-Knee + Symmetric Stand + Both-Feet Squat RSI + Goal-Yaw + Muscle Physiology, amp_w=0.55, seed=12401).
- **Candidate**: `getup_auto_r85`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=94.3% full_sole=90.9% tilt=6.2d | bangs=3.7 slip=0.13 | qacc=77.1 (<=65) rev=0.85/s HF=14.7% | lowFzMax=0.94m knMin=+4.8d splitMax=9.3d yawE=74.1d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=117.7d (CMU 127d) | compass=1.9% | fpXY=33.9cm | lowFzMax=1.00m (<=0.42) | endKnMin=+3.2d (>=0.5) | splitMax=9.1d (<=16) | yawErr=83.5d (max 153.8d) | bothLoad=6/6 | qa_rise=120.2 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r85): std6=6/6 morph30=30/30 soft_total=11.68 | lift_ok=True (br=0 comp=1.9% liftKn=117.7d fpXY=33.9cm s2=6/6) | posture_ok=False (lowFz=1.00m knMin=+3.2d splitMax=9.3d yawE=74.1d)`
- **Next State**: `a0_fails=2`, `getup_stalls=0`, `next_sigma=0.0024`

### Round 85 — Track B Walk/Jog/Run AMP (2026-12-19 11:02:09, 24.6 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (eq_ok=True, speed_ok=True, soft=18.43, stalls=0 -> layers=head, focus=smooth_power): crouchZ=0.91, smoothZ=4.59, limpTurnZ=0.27 -> Uno-Kawato Min Torque-Change + Hill F-V + qacc focus (sigma=0.0017, lr=0.0006, patience=5 + 15s mirror snap-back).
- **Candidate**: `amp_auto_r85`
- **Gate**: `amp_auto_r85: falls=0 morph=7/7 push=8/8 eq_ok=True speed_ok=True soft_total=18.43` | `- SOFT: gain 0.0% < 3%`
- **Next State**: `b0_gpu_fails=0`, `amp_stalls=1`, `next_sigma=0.0013`

## Autonomous Session Ended: 2026-12-19 11:02:10 (elapsed=25.0 min)
- **Final Get-Up Champion**: `getup_muscle_es_v2` (`std6=6/6`, `morph30=30/30`, `soft_total=21.22153110545043`, `lift_ok=True`, `posture_ok=False`, `lowFz=1.0513398461077865m`, `knMin=-4.340899395776012d`, `split=33.205043674488955d`, `yawE=88.97894787102202d`)
- **Final AMP Champion**: `amp_auto_r84_eq` (`soft_total=18.43128257794031`, `eq_ok=True`, `speed_ok=True`, `eq=0.0029730229843594803`, `legCyc=0.6994977129708343d`, `morph=7/7`, `push=8/8`)

---

## Autonomous Session Started: 2026-12-19 11:11:47 (max_rounds=1, max_hours=1.0h, workers=12)
- Initial Get-Up Champion: `getup_auto_r85` (`soft_total=11.679668091151804`, `lift_ok=True`, `posture_ok=False`, `morph30=30/30`)
- Initial AMP Champion: `amp_auto_r84_eq` (`soft_total=18.43128257794031`, `eq_ok=True`, `speed_ok=True`, `morph=7/7`, `push=8/8`)

### Round 86 — Track A Get-Up (2026-12-19 11:25:09, 4.7 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A0-Fallback (a0_fails=4 reached; trying CPU-ES --focus posture_clean --layers head, stalls=0/3).
- **Candidate**: `getup_auto_r86`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=94.3% full_sole=90.9% tilt=6.2d | bangs=3.7 slip=0.13 | qacc=77.1 (<=65) rev=0.85/s HF=14.7% | lowFzMax=0.94m knMin=+4.8d splitMax=9.3d yawE=74.1d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=117.7d (CMU 127d) | compass=1.9% | fpXY=33.9cm | lowFzMax=1.00m (<=0.42) | endKnMin=+3.2d (>=0.5) | splitMax=9.1d (<=16) | yawErr=83.5d (max 153.8d) | bothLoad=6/6 | qa_rise=120.2 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r86): std6=6/6 morph30=30/30 soft_total=11.68 | lift_ok=True (br=0 comp=1.9% liftKn=117.7d fpXY=33.9cm s2=6/6) | posture_ok=False (lowFz=1.00m knMin=+3.2d splitMax=9.3d yawE=74.1d)`
- **Next State**: `a0_fails=4`, `getup_stalls=1`, `next_sigma=0.0018`

### Round 86 — Track B Walk/Jog/Run AMP (2026-12-19 11:25:25, 8.5 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (eq_ok=True, speed_ok=True, soft=18.43, stalls=1 -> layers=last2, focus=smooth_power): crouchZ=0.91, smoothZ=4.59, limpTurnZ=0.27 -> Uno-Kawato Min Torque-Change + Hill F-V + qacc focus (sigma=0.0018, lr=0.0005, patience=5 + 15s mirror snap-back).
- **Candidate**: `amp_auto_r86`
- **Gate**: `amp_auto_r86: falls=0 morph=7/7 push=8/8 eq_ok=False speed_ok=False soft_total=56.67` | `- SOFT: gain -207.4% < 3%`
- **Next State**: `b0_gpu_fails=0`, `amp_stalls=2`, `next_sigma=0.0012`

## Autonomous Session Ended: 2026-12-19 11:25:25 (elapsed=13.6 min)
- **Final Get-Up Champion**: `getup_auto_r85` (`std6=6/6`, `morph30=30/30`, `soft_total=11.679668091151804`, `lift_ok=True`, `posture_ok=False`, `lowFz=0.9956481617195603m`, `knMin=3.241885557011592d`, `split=9.302511153466344d`, `yawE=74.0702114569802d`)
- **Final AMP Champion**: `amp_auto_r84_eq` (`soft_total=18.43128257794031`, `eq_ok=True`, `speed_ok=True`, `eq=0.0029730229843594803`, `legCyc=0.6994977129708343d`, `morph=7/7`, `push=8/8`)

---

## Autonomous Session Started: 2026-12-19 11:33:33 (max_rounds=1, max_hours=1.0h, workers=12)
- Initial Get-Up Champion: `getup_auto_r85` (`soft_total=11.679668091151804`, `lift_ok=True`, `posture_ok=False`, `morph30=30/30`)
- Initial AMP Champion: `amp_auto_r84_eq` (`soft_total=18.43128257794031`, `eq_ok=True`, `speed_ok=True`, `morph=7/7`, `push=8/8`)

### Round 87 — Track A Get-Up (2026-12-19 11:44:26, 4.7 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A0-Fallback (a0_fails=4 reached; trying CPU-ES --focus posture_clean --layers last2, stalls=1/3).
- **Candidate**: `getup_auto_r87`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=94.3% full_sole=90.9% tilt=6.2d | bangs=3.7 slip=0.13 | qacc=77.1 (<=65) rev=0.85/s HF=14.7% | lowFzMax=0.94m knMin=+4.8d splitMax=9.3d yawE=74.1d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=117.7d (CMU 127d) | compass=1.9% | fpXY=33.9cm | lowFzMax=1.00m (<=0.42) | endKnMin=+3.2d (>=0.5) | splitMax=9.1d (<=16) | yawErr=83.5d (max 153.8d) | bothLoad=6/6 | qa_rise=120.2 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r87): std6=6/6 morph30=30/30 soft_total=11.68 | lift_ok=True (br=0 comp=1.9% liftKn=117.7d fpXY=33.9cm s2=6/6) | posture_ok=False (lowFz=1.00m knMin=+3.2d splitMax=9.3d yawE=74.1d)`
- **Next State**: `a0_fails=4`, `getup_stalls=2`, `next_sigma=0.0014`

### Round 87 — Track B Walk/Jog/Run AMP (2026-12-19 11:44:41, 6.1 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (eq_ok=True, speed_ok=True, soft=18.43, stalls=2 -> layers=last2, focus=knee_economy): 2nd-stall alternate focus (knee_economy) with last2 unfreeze (sigma=0.0011, lr=0.0004, patience=5 + 15s mirror snap-back).
- **Candidate**: `amp_auto_r87`
- **Gate**: `amp_auto_r87: falls=0 morph=7/7 push=8/8 eq_ok=True speed_ok=True soft_total=18.43` | `- SOFT: gain 0.0% < 3%`
- **Next State**: `b0_gpu_fails=0`, `amp_stalls=3`, `next_sigma=0.0010`

## Autonomous Session Ended: 2026-12-19 11:44:41 (elapsed=11.1 min)
- **Final Get-Up Champion**: `getup_auto_r85` (`std6=6/6`, `morph30=30/30`, `soft_total=11.679668091151804`, `lift_ok=True`, `posture_ok=False`, `lowFz=0.9956481617195603m`, `knMin=3.241885557011592d`, `split=9.302511153466344d`, `yawE=74.0702114569802d`)
- **Final AMP Champion**: `amp_auto_r84_eq` (`soft_total=18.43128257794031`, `eq_ok=True`, `speed_ok=True`, `eq=0.0029730229843594803`, `legCyc=0.6994977129708343d`, `morph=7/7`, `push=8/8`)

---
[2026-12-19 21:36:32] === 12-HOUR PHYSHUMAN AUTONOMOUS TRAINING CAMPAIGN STARTED ===
[2026-12-19 21:36:32] Circuit breakers reset (a0_fails=0, b0_gpu_fails=0, amp_stalls=0, getup_stalls=0).
[2026-12-19 21:36:32] Phase 1: Launching train_idle_gpu.py (16M steps from amp_auto_r84_eq)...
[2026-12-19 21:36:38] Phase 1 finished (rc=1, elapsed=0.1 min).
[2026-12-19 21:36:38] Phase 2: Launching run_local_autonomous_loop.py --hours 12.00...
[2026-12-19 21:36:38] Phase 2 finished (rc=2, total_elapsed=0.00 h).
[2026-12-19 21:36:38] === 12-HOUR PHYSHUMAN AUTONOMOUS TRAINING CAMPAIGN COMPLETE ===
[2026-12-19 21:36:56] === 12-HOUR PHYSHUMAN AUTONOMOUS TRAINING CAMPAIGN STARTED ===
[2026-12-19 21:36:56] Circuit breakers reset (a0_fails=0, b0_gpu_fails=0, amp_stalls=0, getup_stalls=0).
[2026-12-19 21:36:56] Phase 1: Launching train_idle_gpu.py (16M steps from amp_auto_r84_eq)...
[2026-12-19 21:40:20] Phase 1 finished (rc=0, elapsed=3.4 min).
[2026-12-19 21:40:20] Phase 2: Launching run_local_autonomous_loop.py --max-hours 11.94...

## Autonomous Session Started: 2026-12-19 21:40:21 (max_rounds=30, max_hours=11.9h, workers=12)
- Initial Get-Up Champion: `getup_posture_es_r90` (`soft_total=5.8531590134901235`, `lift_ok=False`, `posture_ok=False`, `morph30=30/30`)
- Initial AMP Champion: `amp_auto_r84_eq` (`soft_total=36.47172703370727`, `eq_ok=True`, `speed_ok=True`, `morph=7/7`, `push=8/8`)
[2026-12-19 21:40:40] === 12-HOUR PHYSHUMAN AUTONOMOUS TRAINING CAMPAIGN STARTED ===
[2026-12-19 21:40:40] Circuit breakers reset (a0_fails=0, b0_gpu_fails=0, amp_stalls=0, getup_stalls=0).
[2026-12-19 21:40:40] Phase 1: Launching train_idle_gpu.py (16M steps from amp_auto_r84_eq)...
[2026-12-19 21:51:53] Phase 1 finished (rc=0, elapsed=11.2 min).
[2026-12-19 21:51:53] Phase 2: Launching run_local_autonomous_loop.py --max-hours 11.81...

## Autonomous Session Started: 2026-12-19 21:51:53 (max_rounds=30, max_hours=11.8h, workers=12)
- Initial Get-Up Champion: `getup_posture_es_r90` (`soft_total=5.8531590134901235`, `lift_ok=False`, `posture_ok=False`, `morph30=30/30`)
- Initial AMP Champion: `amp_auto_r84_eq` (`soft_total=36.47172703370727`, `eq_ok=True`, `speed_ok=True`, `morph=7/7`, `push=8/8`)

### Round 88 — Track A Get-Up (2026-12-19 22:21:49, 29.5 min) -> **REJECT**
- **Decision Rule**: `GPU_GETUP_NATURAL` — Case A0 (Visual Posture/Bridge Upgrade Needed: br=2, lift_ok=False, posture_ok=False [lowFz=0.70m, knMin=+3.5d, split=63.6d, yawE=38.0d], GPU attempt 1/4): Training 90M GPU Human-GetUp PPO (Anti-Scorpion + Soft-Knee + Symmetric Stand + Both-Feet Squat RSI + Goal-Yaw + Muscle Physiology, amp_w=0.7, seed=12701).
- **Candidate**: `getup_auto_r88`
- **Naturalness**: `--> GET-UP SUMMARY: 5/6 | flat=84.4% full_sole=62.1% tilt=15.4d | bangs=7.3 slip=0.30 | qacc=115.1 (<=65) rev=1.75/s HF=23.1% | lowFzMax=1.29m knMin=-3.1d splitMax=14.3d yawE=77.7d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=44.8d (CMU 127d) | compass=63.0% | fpXY=67.9cm | lowFzMax=1.16m (<=0.42) | endKnMin=-3.1d (>=0.5) | splitMax=13.9d (<=16) | yawErr=73.8d (max 133.0d) | bothLoad=0/6 | qa_rise=118.9 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r88): std6=5/6 morph30=14/30 soft_total=31.84 | lift_ok=False (br=0 comp=63.0% liftKn=44.8d fpXY=67.9cm s2=0/6) | posture_ok=False (lowFz=1.29m knMin=-3.1d splitMax=14.3d yawE=77.7d)`
- **Next State**: `a0_fails=1`, `getup_stalls=0`, `next_sigma=0.0014`

### Round 88 — Track B Walk/Jog/Run AMP (2026-12-19 22:22:04, 29.8 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (eq_ok=True, speed_ok=True, soft=36.47, stalls=0 -> layers=head, focus=smooth_power): crouchZ=0.91, smoothZ=4.59, limpTurnZ=0.27 -> Uno-Kawato Min Torque-Change + Hill F-V + qacc focus (sigma=0.0010, lr=0.0006, patience=5 + 15s mirror snap-back).
- **Candidate**: `amp_auto_r88`
- **Gate**: `amp_auto_r88: falls=0 morph=5/7 push=8/8 eq_ok=False speed_ok=False soft_total=165.72` | `- SOFT: gain -354.4% < 3%`
- **Next State**: `b0_gpu_fails=0`, `amp_stalls=1`, `next_sigma=0.0008`

### Round 89 — Track A Get-Up (2026-12-19 22:51:52, 29.4 min) -> **REJECT**
- **Decision Rule**: `GPU_GETUP_NATURAL` — Case A0 (Visual Posture/Bridge Upgrade Needed: br=2, lift_ok=False, posture_ok=False [lowFz=0.70m, knMin=+3.5d, split=63.6d, yawE=38.0d], GPU attempt 2/4): Training 90M GPU Human-GetUp PPO (Anti-Scorpion + Soft-Knee + Symmetric Stand + Both-Feet Squat RSI + Goal-Yaw + Muscle Physiology, amp_w=0.55, seed=12801).
- **Candidate**: `getup_auto_r89`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=91.4% full_sole=91.0% tilt=6.2d | bangs=3.5 slip=0.13 | qacc=75.9 (<=65) rev=0.79/s HF=27.6% | lowFzMax=1.31m knMin=+3.5d splitMax=2.4d yawE=67.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 6/6 | liftKn=57.8d (CMU 127d) | compass=24.1% | fpXY=66.6cm | lowFzMax=1.29m (<=0.42) | endKnMin=+3.9d (>=0.5) | splitMax=2.3d (<=16) | yawErr=72.8d (max 144.0d) | bothLoad=0/6 | qa_rise=140.6 | bridge=0`
- **Gate Line**: `CAND  (getup_auto_r89): std6=6/6 morph30=30/30 soft_total=18.01 | lift_ok=False (br=0 comp=24.1% liftKn=57.8d fpXY=66.6cm s2=0/6) | posture_ok=False (lowFz=1.31m knMin=+3.5d splitMax=2.4d yawE=67.0d)`
- **Next State**: `a0_fails=2`, `getup_stalls=0`, `next_sigma=0.0014`

### Round 89 — Track B Walk/Jog/Run AMP (2026-12-19 22:52:07, 29.7 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (eq_ok=True, speed_ok=True, soft=36.47, stalls=1 -> layers=last2, focus=smooth_power): crouchZ=0.91, smoothZ=4.59, limpTurnZ=0.27 -> Uno-Kawato Min Torque-Change + Hill F-V + qacc focus (sigma=0.0012, lr=0.0005, patience=5 + 15s mirror snap-back).
- **Candidate**: `amp_auto_r89`
- **Gate**: `amp_auto_r89: falls=1 morph=7/7 push=8/8 eq_ok=False speed_ok=False soft_total=225.30` | `- SOFT: gain -517.8% < 3%`
- **Next State**: `b0_gpu_fails=0`, `amp_stalls=2`, `next_sigma=0.0006`

### Round 90 — Track A Get-Up (2026-12-19 23:15:20, 22.8 min) -> **REJECT**
- **Decision Rule**: `GPU_GETUP_NATURAL` — Case A0 (Visual Posture/Bridge Upgrade Needed: br=2, lift_ok=False, posture_ok=False [lowFz=0.70m, knMin=+3.5d, split=63.6d, yawE=38.0d], GPU attempt 3/4): Training 90M GPU Human-GetUp PPO (Anti-Scorpion + Soft-Knee + Symmetric Stand + Both-Feet Squat RSI + Goal-Yaw + Muscle Physiology, amp_w=0.85, seed=12901).
- **Candidate**: `getup_auto_r90`
- **Naturalness**: `--> GET-UP SUMMARY: 4/6 | flat=62.1% full_sole=61.8% tilt=33.7d | bangs=2.5 slip=1.78 | qacc=66.4 (<=65) rev=0.82/s HF=21.8% | lowFzMax=1.21m knMin=-4.8d splitMax=22.0d yawE=117.1d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=34.8d (CMU 127d) | compass=68.5% | fpXY=82.0cm | lowFzMax=1.10m (<=0.42) | endKnMin=-4.6d (>=0.5) | splitMax=17.1d (<=16) | yawErr=108.0d (max 172.7d) | bothLoad=0/6 | qa_rise=39.8 | bridge=25`
- **Gate Line**: `CAND  (getup_auto_r90): std6=4/6 morph30=20/30 soft_total=49.55 | lift_ok=False (br=25 comp=68.5% liftKn=34.8d fpXY=82.0cm s2=0/6) | posture_ok=False (lowFz=1.21m knMin=-4.8d splitMax=22.0d yawE=117.1d)`
- **Next State**: `a0_fails=3`, `getup_stalls=0`, `next_sigma=0.0014`

### Round 90 — Track B Walk/Jog/Run AMP (2026-12-19 23:15:35, 23.1 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_AMP` — Case B1 (eq_ok=True, speed_ok=True, soft=36.47, stalls=2 -> layers=last2, focus=knee_economy): 2nd-stall alternate focus (knee_economy) with last2 unfreeze (sigma=0.0008, lr=0.0004, patience=5 + 15s mirror snap-back).
- **Candidate**: `amp_auto_r90`
- **Gate**: `amp_auto_r90: falls=0 morph=7/7 push=8/8 eq_ok=True speed_ok=True soft_total=36.47` | `- SOFT: gain 0.0% < 3%`
- **Next State**: `b0_gpu_fails=0`, `amp_stalls=3`, `next_sigma=0.0005`

### Round 91 — Track B Walk/Jog/Run AMP (2026-12-19 23:47:36, 31.8 min) -> **REJECT**
- **Decision Rule**: `GPU_AMP_EQUIVARIANT` — Case B0-MacroJump (CPU-ES stalled 3 rounds at soft=36.47, walk_ic_kn=21.6d; GPU jump 1/4): 45M 4-Critic GPU AMP fine-tune from amp_auto_r84_eq (sym_weight=25, lr=4.0e-5, std=0.055) + 15s Exact Mirror Distill.
- **Candidate**: `amp_auto_r91`
- **Gate**: `amp_auto_r91: falls=0 morph=3/7 push=8/8 eq_ok=True speed_ok=False soft_total=108.96` | `- SOFT: gain -198.8% < 3%`
- **Next State**: `b0_gpu_fails=1`, `amp_stalls=3`, `next_sigma=0.0005`

### Round 92 — Track A Get-Up (2026-12-20 00:07:12, 19.5 min) -> **REJECT**
- **Decision Rule**: `GPU_GETUP_NATURAL` — Case A0 (Visual Posture/Bridge Upgrade Needed: br=2, lift_ok=False, posture_ok=False [lowFz=0.70m, knMin=+3.5d, split=63.6d, yawE=38.0d], GPU attempt 4/4): Training 90M GPU Human-GetUp PPO (Anti-Scorpion + Soft-Knee + Symmetric Stand + Both-Feet Squat RSI + Goal-Yaw + Muscle Physiology, amp_w=0.65, seed=13101).
- **Candidate**: `getup_auto_r92`
- **Naturalness**: `--> GET-UP SUMMARY: 0/6 | flat=51.5% full_sole=50.4% tilt=44.8d | bangs=2.8 slip=3.38 | qacc=55.8 (<=65) rev=1.34/s HF=20.3% | lowFzMax=1.38m knMin=-3.8d splitMax=48.9d yawE=106.3d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 0/6 | liftKn=47.1d (CMU 127d) | compass=34.9% | fpXY=61.4cm | lowFzMax=1.48m (<=0.42) | endKnMin=-3.8d (>=0.5) | splitMax=53.0d (<=16) | yawErr=91.0d (max 176.1d) | bothLoad=1/6 | qa_rise=33.1 | bridge=1`
- **Gate Line**: `CAND  (getup_auto_r92): std6=0/6 morph30=0/30 soft_total=80.03 | lift_ok=False (br=1 comp=34.9% liftKn=47.1d fpXY=61.4cm s2=4/6) | posture_ok=False (lowFz=1.48m knMin=-3.8d splitMax=53.0d yawE=106.3d)`
- **Next State**: `a0_fails=4`, `getup_stalls=0`, `next_sigma=0.0014`

### Round 93 — Track A Get-Up (2026-12-20 00:38:58, 31.7 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A0-Fallback (a0_fails=4 reached; trying CPU-ES --focus posture_clean --layers head, stalls=0/3).
- **Candidate**: `getup_auto_r93`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=95.1% full_sole=92.0% tilt=6.8d | bangs=3.2 slip=0.13 | qacc=75.8 (<=65) rev=0.88/s HF=13.6% | lowFzMax=0.57m knMin=+4.1d splitMax=8.7d yawE=38.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 5/6 | liftKn=117.1d (CMU 127d) | compass=2.7% | fpXY=33.7cm | lowFzMax=0.70m (<=0.42) | endKnMin=+3.5d (>=0.5) | splitMax=63.6d (<=16) | yawErr=44.4d (max 95.3d) | bothLoad=6/6 | qa_rise=119.0 | bridge=2`
- **Gate Line**: `CAND  (getup_auto_r93): std6=6/6 morph30=30/30 soft_total=5.85 | lift_ok=False (br=2 comp=2.7% liftKn=117.1d fpXY=33.7cm s2=6/6) | posture_ok=False (lowFz=0.70m knMin=+3.5d splitMax=63.6d yawE=38.0d)`
- **Next State**: `a0_fails=4`, `getup_stalls=1`, `next_sigma=0.0012`

### Round 93 — Track B Walk/Jog/Run AMP (2026-12-20 00:39:11, 31.7 min) -> **REJECT**
- **Decision Rule**: `GPU_AMP_EQUIVARIANT` — Case B0-MacroJump (CPU-ES stalled 3 rounds at soft=36.47, walk_ic_kn=21.6d; GPU jump 2/4): 45M 4-Critic GPU AMP fine-tune from amp_auto_r84_eq (sym_weight=25, lr=4.0e-5, std=0.055) + 15s Exact Mirror Distill.
- **Candidate**: `amp_auto_r93`
- **Gate**: `amp_auto_r93: falls=0 morph=3/7 push=8/8 eq_ok=False speed_ok=False soft_total=176.03` | `- SOFT: gain -382.6% < 3%`
- **Next State**: `b0_gpu_fails=2`, `amp_stalls=3`, `next_sigma=0.0005`

### Round 94 — Track A Get-Up (2026-12-20 01:10:47, 31.5 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A0-Fallback (a0_fails=4 reached; trying CPU-ES --focus posture_clean --layers last2, stalls=1/3).
- **Candidate**: `getup_auto_r94`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=95.1% full_sole=92.0% tilt=6.8d | bangs=3.2 slip=0.13 | qacc=75.8 (<=65) rev=0.88/s HF=13.6% | lowFzMax=0.57m knMin=+4.1d splitMax=8.7d yawE=38.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 5/6 | liftKn=117.1d (CMU 127d) | compass=2.7% | fpXY=33.7cm | lowFzMax=0.70m (<=0.42) | endKnMin=+3.5d (>=0.5) | splitMax=63.6d (<=16) | yawErr=44.4d (max 95.3d) | bothLoad=6/6 | qa_rise=119.0 | bridge=2`
- **Gate Line**: `CAND  (getup_auto_r94): std6=6/6 morph30=30/30 soft_total=5.85 | lift_ok=False (br=2 comp=2.7% liftKn=117.1d fpXY=33.7cm s2=6/6) | posture_ok=False (lowFz=0.70m knMin=+3.5d splitMax=63.6d yawE=38.0d)`
- **Next State**: `a0_fails=4`, `getup_stalls=2`, `next_sigma=0.0012`

### Round 94 — Track B Walk/Jog/Run AMP (2026-12-20 01:10:59, 31.5 min) -> **REJECT**
- **Decision Rule**: `GPU_AMP_EQUIVARIANT` — Case B0-MacroJump (CPU-ES stalled 3 rounds at soft=36.47, walk_ic_kn=21.6d; GPU jump 3/4): 45M 4-Critic GPU AMP fine-tune from amp_auto_r84_eq (sym_weight=25, lr=4.0e-5, std=0.055) + 15s Exact Mirror Distill.
- **Candidate**: `amp_auto_r94`
- **Gate**: `amp_auto_r94: falls=0 morph=3/7 push=7/8 eq_ok=False speed_ok=False soft_total=112.29` | `- SOFT: gain -207.9% < 3%`
- **Next State**: `b0_gpu_fails=3`, `amp_stalls=3`, `next_sigma=0.0005`

### Round 95 — Track A Get-Up (2026-12-20 01:43:05, 32.0 min) -> **REJECT**
- **Decision Rule**: `CPU_ES_GETUP` — Case A0-Fallback (a0_fails=4 reached; trying CPU-ES --focus posture_clean --layers last2, stalls=2/3).
- **Candidate**: `getup_auto_r95`
- **Naturalness**: `--> GET-UP SUMMARY: 6/6 | flat=95.1% full_sole=92.0% tilt=6.8d | bangs=3.2 slip=0.13 | qacc=75.8 (<=65) rev=0.88/s HF=13.6% | lowFzMax=0.57m knMin=+4.1d splitMax=8.7d yawE=38.0d`
- **Lift X-Ray**: `--> X-RAY SUMMARY: 5/6 | liftKn=117.1d (CMU 127d) | compass=2.7% | fpXY=33.7cm | lowFzMax=0.70m (<=0.42) | endKnMin=+3.5d (>=0.5) | splitMax=63.6d (<=16) | yawErr=44.4d (max 95.3d) | bothLoad=6/6 | qa_rise=119.0 | bridge=2`
- **Gate Line**: `CAND  (getup_auto_r95): std6=6/6 morph30=30/30 soft_total=5.85 | lift_ok=False (br=2 comp=2.7% liftKn=117.1d fpXY=33.7cm s2=6/6) | posture_ok=False (lowFz=0.70m knMin=+3.5d splitMax=63.6d yawE=38.0d)`
- **Next State**: `a0_fails=4`, `getup_stalls=3`, `next_sigma=0.0012`

### Round 95 — Track B Walk/Jog/Run AMP (2026-12-20 01:43:17, 32.0 min) -> **REJECT**
- **Decision Rule**: `GPU_AMP_EQUIVARIANT` — Case B0-MacroJump (CPU-ES stalled 3 rounds at soft=36.47, walk_ic_kn=21.6d; GPU jump 4/4): 45M 4-Critic GPU AMP fine-tune from amp_auto_r84_eq (sym_weight=25, lr=4.0e-5, std=0.055) + 15s Exact Mirror Distill.
- **Candidate**: `amp_auto_r95`
- **Gate**: `amp_auto_r95: falls=2 morph=2/7 push=8/8 eq_ok=False speed_ok=False soft_total=204.77` | `- SOFT: gain -461.4% < 3%`
- **Next State**: `b0_gpu_fails=4`, `amp_stalls=3`, `next_sigma=0.0005`

## Autonomous Session Ended: 2026-12-20 01:43:17 (elapsed=231.4 min)
- **Final Get-Up Champion**: `getup_posture_es_r90` (`std6=6/6`, `morph30=30/30`, `soft_total=5.8531590134901235`, `lift_ok=False`, `posture_ok=False`, `lowFz=0.7019334275351014m`, `knMin=3.504555314583885d`, `split=63.590269472251606d`, `yawE=37.99044479837007d`)
- **Final AMP Champion**: `amp_auto_r84_eq` (`soft_total=36.47172703370727`, `eq_ok=True`, `speed_ok=True`, `eq=0.0029730229843594803`, `legCyc=0.6994977129708343d`, `morph=7/7`, `push=8/8`)

---
[2026-12-20 01:43:17] Phase 2 finished (rc=0, total_elapsed=4.04 h).
[2026-12-20 01:43:17] === 12-HOUR PHYSHUMAN AUTONOMOUS TRAINING CAMPAIGN COMPLETE ===
