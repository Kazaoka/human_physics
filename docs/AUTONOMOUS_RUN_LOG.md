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
