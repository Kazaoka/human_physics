# Pure-Physics Human & 5-Layer Team Sports AI Simulator (`phc_motion_sim`)

100% pure-physics humanoid motor foundation & complete **5-Layer Cognitive-to-Muscle Sports AI platform** built on **MuJoCo `implicitfast` physiological muscle actuators**, **GPU-Native MuJoCo Warp 4.1 (`395,906 fps` raw physics / `77k E18k fps` end-to-end zero-copy CUDA training on RTX 3060 Ti = up to `2.8×` faster than 16-thread C++ AVX2!)**, **native C++17 AVX2-4row multi-threaded simulation (`41,000 E3,000 fps`)**, and **BF16/TF32 GPU PPO + LSGAN AMP**.

- **Zero physics cheating**: No external root forces, no kinematic overrides, no animation playback, no hand-written gait rules.
- **Zero tremor**: MuJoCo `integrator="implicitfast"` + 33 critically-damped `<position>` actuators (strict physiological `forcerange`) + 200 Hz 1st-order physiological muscle activation filter ($\tau_m = 35\text{ ms}$) reduced joint-acceleration chatter by **50 E0ÁE* (`3,607 ↁE40 E0 rad/s²`) and actuator saturation from **`39.6% ↁE0.0%`**.
- **Full Terrain, Body, Muscle & Disturbance Resilience**: Verified across **5 human body/strength profiles** (Petite `1.60m/55kg/0.80×` to TallLean `1.96m/78kg`, HeavyPow `1.85m/98kg/1.25×`, LowStr `0.75×`), **uneven bumps (2 E.2 cm)**, **4° uphill & 4°ÁE° compound slopes**, **slippery turf (`friction = 0.55`)**, **180N lateral torso shoves**, and **physical rigid field obstacles**.

---

## Complete 5-Layer Sports AI Architecture (ALL 5 LAYERS VERIFIED!)

| Layer | Role | Status | Implementation |
| :--- | :--- | :---: | :--- |
| **Layer 5** | Live Game Rules, Possession & Goal Scoring | **Verified (2v1 & 2v2!)** | `eval_2v2_sports_match.py` (132-DOF 2-ended futsal arena) & `eval_full_5layer_match.py` (99-DOF 2v1) |
| **Layer 4** | Multi-Player Team Tactics & Role Assignment | **Verified** | Dual-team dynamic Attack/Sweeper + Wing Support (`0.35s` hysteresis, body-aware ETA) |
| **Layer 3** | Single-Player Role & Trajectory Prediction | **Verified** | Behind-ball strike alignment, open-wing support, and goal-line sweeper coverage |
| **Layer 2** | Athletic Motion Planning & Obstacle Avoidance | **Verified** | Forward-corridor avoidance around rigid cones, walls, teammates & opponents |
| **Layer 1** | Pure-Physics Muscle Control (Skills + Resilient AMP + Universal Get-Up) | **Verified (v11–v12 / AMP v13 / GetUp v7)** | `phc_vec_env.dll`, `amp_vec_env.dll`, `getup_vec_env.dll`, `phc_humanoid.xml` (`implicitfast`) |

---

## Verified Quantitative Benchmarks

### 1. Phase 5+: Full 5-Layer 2v2 Pure-Physics Arena Match + Live Hand-Assisted Get-Up (`4 ÁE33-DOF = 132 Active Joints!`)
Four physically distinct athletes (**Blue B1: Petite Agile `1.60m`**, **Blue B2: Tall Athletic `1.92m`** vs **Red R1: Heavy Power `1.85m/98kg/1.25×`**, **Red R2: Standard Wing `1.78m`**) competing simultaneously with **automatic Fall ↁEHand-Assisted Get-Up (`getup_natural_v7`) ↁESeamless Return to Sprint (`amp_resilient_v13`)**:
- **Ball Contest & Live Scoreboard**: **Blue Touch `100.0%`** | **Red Touch `100.0%`** | **Score: `Blue 2 - 1 Red`** (3 real physical goals!)
- **Resilience & Smoothness**: **No-Fall Survival `75 E8%`** (`B1: 88%, B2: 88%, R1: 75%, R2: 75%`) + **`4` live in-game hand-assisted get-ups** | **Team Separation `1.36 m`** | **`sat = 0.26%`**!

### 2. CMU-Calibrated Plantar Foot-Rocker Locomotion (`amp_rocker_v31_eq`) & Ultra-Calm Zero-Flailing Get-Up (`getup_fresh_v16`)
- **Objective Human-Calibrated Auditor (`train/audit_naturalness.py`)**: Directly measures Real Human CMU Mocap ground truth alongside every policy across 3-point plantar foot-rocker contact (`heel`, `ball-of-foot / 母指球`, `toe`), speed-dependent `ChestPitch` (`Walk 1.4 / Jog 2.4 / Run 3.4 m/s`), and joint-flailing smoothness (`qacc_rms`, velocity reversals/sec `rev_hz`, high-frequency energy `HF > 3 Hz`, `p95_vel`).
- **Ultra-Calm Zero-Flailing Pure-Physics Get-Up (`getup_fresh_v16`, trained FROM SCRATCH with Multiplicative Calmness Factor `calm_mult` + 5-Body DR, STRICTLY `0.0 N` external force!)**: **`30 / 30 = 100.0%` PASS** (`Standard 6/6`, `Petite 6/6`, `TallLean 6/6`, `HeavyPow 6/6`, `LowStr 6/6`)  Everified by `train/audit_naturalness.py`:
  - **Calm, deliberate rise**: **`rev = 1.13/s`** (5/6 poses `0.73 E.95/s`  Ecalmer than Real Human CMU `1.57/s`!), **`qacc = 99.5 rad/s²`** (5/6 poses `78.6 E3.8`), **`slip = 0.23 m/s`** (5/6 poses `0.17 E.18 m/s`), **`flat = 94.5%`**, **`full_sole = 90.4%`** (5/6 poses `93.1 E4.8%`), **`foot_tilt = 9.8°`** (`LeftSide 3.8°` / `RightSide 5.7°`), **zero back-bridge (`0.00 m` on 5/6 poses, Supine `0.17 m`)**, relaxed upright finish (`end_pz = 0.92 m`, `end_knee = -3.2°`), and **18s Live Tackle Sequence PASS (`150N trip` + `280N shove` + `520N knockdown -> hand-assisted get-up -> sprint 31.8m`, `sat = 0.38%`)**!
- **Zero-Blind-Spot Biomechanical Auditor (`train/audit_biomechanics.py`)**: Automatically compares ALL 9 anatomical body regions + VOR/VCR head gaze stabilization (`HeadYaw/Pitch/Roll`), `ThoraxTwist`, `StepWidth`, `SwingClear`, `ArmLegAntiPhase`, and 3-point plantar rocker against Real Human CMU Mocap, automatically ranking the Top-4 most non-human body regions to eliminate blind spots.
- **Candidate (NOT the default): `amp_gaze_v37_eq`** (VOR/VCR gaze lock + adaptive AMP). Big naturalness gains (Walk/Jog/Run `HeadYaw max = 7.2/5.7/4.2��`, Run `qacc 243.8 -> 169.9`, `7/7` morph suite), but it is **REJECTED by `train/pareto_gate.py`** because 8-direction 220 N push robustness fell to `3/8` (champion `amp_rocker_v31_eq`: `8/8`). Kept in `checkpoints/` for comparison only.
- **Pareto gate (`train/pareto_gate.py`, `train/pareto_gate_getup.py`)**: every candidate is scored on one fixed battery vs the recorded champion. HARD: no fall, `7/7` morph suite, push `>= 7/8`; get-up `30/30`. SOFT: CMU-distance of 11 gait metrics, no per-metric regression. Candidates `amp_gaze_v37/v38`, `amp_clean_v39/v40` were all rejected (push 3/8, 5/8, 6/8, 0/8). Current champions: `amp_rocker_v31_eq` + `getup_fresh_v16`. Open problem: gaining naturalness without losing push recovery.

### 3. Multi-Skill Live Baseball Play (`AMP Resilient v13` Fielding ↁEDouble-Support Plant ↁE`PHC Universal v11` Overhand Throw!)
- **Rolling Ball Fielding**: **`100.0%` Catch (6/6)** | **Overhand Throw to 1st Base (`12m`)**: **`100.0%` Throw (6/6)** | **Zero-Fall Survival**: **`100.0%` (6/6)** | **`0.63 m`** mean accuracy | **`sat = 0.06%`**!

### 4. Phase 1 (v6–v12): Zero-Tremor Full-Body Motor Skills (Frame 0, Zero RSI)
- **Dance Specialist (`phc_dance_v11`)**: **NEW ALL-TIME RECORD `4/6 PASS`**  EBallet 1 (`55.8 mm`), **Full 18.6s Salsa 1 (`932/932`, `gMPJPE = 93.1 mm, lMPJPE = 68.6 mm`)**, **Full 17.5s Salsa 2 (`874/874 PASS!`, `gMPJPE = 88.9 mm, lMPJPE = 59.1 mm, sat = 0.0%`)**, Modern Dance (`620/620`, `yaw = 2.8°`, `sat = 0.0%`), plus Salsa 3 nearly doubled to `475/932` (`9.5s`) | **`sat = 0.1%`**.
- **Locomotion Specialist (`phc_locomotion_v11`)**: **6/8 PASS across ALL 5 body types**  EALL-TIME RECORD **`gMPJPE = 71.2 mm`**, Natural Walk **`10.8 mm / yaw = 0.5° / sat = 0.0%`**, Runs **`26.7 E0.1 mm`**, **6.6 m/s Sprint `gMPJPE = 92.7 mm` (sub-100 mm!)**.
- **Sports Specialist (`phc_sports_v6`)**: **7/7 = `100%` PASS across ALL 5 body types (`35/35`)** | `gMPJPE = 42.3 mm` | `lMPJPE = 37.2 mm` | `PelvisYaw = 1.9°` | `qacc = 40.6` | **`sat = 0.0%`**.
- **Universal 21-Clip Single Network (`phc_universal_v11` / `v12`, `768ÁE12`)**: **ALL-TIME RECORD `16/21 PASS`** (**7/7 Sports + 6/8 Locomotion + 3/6 Dance incl. full 18.6s Salsa 1** in ONE neural network!) | `v11`: **`gMPJPE = 84.9 mm, lMPJPE = 47.5 mm, PelvisYaw = 2.6°, sat = 0.0%` on all 6 Dance + 7 Sports**; `v12`: broke through all 5 remaining hard-clip barriers (`Ballet Turn 91/367`, `Salsa 2 803/874`, `Salsa 3 290/932`).

### 5. GPU-Native MuJoCo Warp 4.1 Training Platform (RTX 3060 Ti 8 GB, Zero-Copy CUDA)
- **Raw GPU Physics (`phc_humanoid.xml`, 4 substeps, CUDA Graph)**: **`395,906` control fps (`1.58M` physics steps/s = `7,918ÁERT`, `8.8×` CPU)** for **4,096 parallel humanoids** in just **`1.74 GB` VRAM**.
- **GPU Hand-Assisted Get-Up (`train/train_getup_gpu.py`, `getup_gpu_v8`)**: **`118,426` end-to-end training fps (`2,369ÁERT`, `2.8×` 16-thread C++ AVX2 CPU)**  E45M steps in `6m 29s` ↁE**`29/30 (96.7%)`** verified zero-modification transfer to CPU MuJoCo 4.1.0.
- **GPU Stumble-Proof AMP (`train/train_amp_gpu.py`, `amp_gpu_v14`)**: **`76,500 E0,100` end-to-end training fps (`1,530 E,603ÁERT`, `1.8×` CPU)**  E60M steps in `13m 05s` ↁE**`7/7 (100%)`** CPU morph-suite PASS (`Petite v_err = 0.47 m/s` new record, `sat = 0.1 E.5%`) & **`6/8` PASS** on 8-direction 650N compass stumble test!
- **CPU + GPU Hybrid Parallel AMP (`train/train_amp_hybrid.py`, `amp_hybrid_v17`)**: Overlaps **1,024 GPU Warp humanoids + 384 16-thread C++17 AVX2 multi-morphology/terrain humanoids** concurrently (`1,408` envs total) at **`50,500 E4,300` combined fps (`1,010 E,086ÁERT`)**  E**+19 E8% faster** than 1,024-env GPU-only while injecting full 5-body + uneven-terrain + slope diversity into every PPO batch (`7/7` PASS, `2v2 Score: Blue 2 - 0 Red`)!

---

## Interactive 3D Viewer Launchers (Double-Click to Watch)

- **`view_getup_recovery.bat`**  E**【NEW】Universal Pure-Physics Hand-Assisted Get-Up & Run Recovery** (Prone / Supine / Left-Side / Right-Side / All-Fours / Crouch ↁEHand-Assisted Push-Up ↁESeamless Sprint! 30/30 = 100% PASS)
- **`view_2v2_sports_match.bat`**  E**Phase 5+ Full 5-Layer 2v2 Pure-Physics Arena Match + Live Get-Up** (4 Athletes = 132 Active Joints, Dual Goals, **Live Fall→GetUp→Resume**!)
- **`view_baseball_live_play.bat`**  E**Multi-Skill Live Baseball Play** (Autonomous AMP Fielding ↁEDouble-Support Plant ↁEPure-Physics PHC Throw to 1st Base!)
- **`view_5layer_sports_match.bat`**  E**Phase 5 Full 5-Layer 2v1 Pure-Physics Sports Match** (3 Athletes = 99 Active Joints, Live Rules & Goals!)
- **`view_team_sports.bat`**  E**Phase 4 Multi-Player Cooperative Team Arena** (2 Athletes = 66 Active Joints, Obstacles & Role Coordination)
- **`view_sports_hierarchy.bat`**  E**Phase 3 Single-Player Hierarchical Sports Athlete** (Ball Prediction + Obstacle Avoidance)
- **`view_amp_autonomous.bat`**  E**Phase 2+ Autonomous AMP Foot-Rocker Hybrid v31** (Walk `heelOnly 3.5%, ballZ 4.4mm, ChestPitch +2.7°`, Jog `heelOnly 6.3%, full 54.9%, ChestPitch +7.4°`, Run `ChestPitch +9.8°`, **8/8 220N Push + 7/7 Morph PASS!**)
- **`view_phc_universal.bat`**  E**Universal v11** (Single `768ÁE12` network: **16/21 PASS**, `47.5 mm lMPJPE`, `0.0% sat` on all Sports & Dance!)
- **`view_phc_sports.bat`**  E**Sports v6** (7/7 100% PASS, `sat = 0.0%`)
- **`view_phc_locomotion.bat`**  E**Locomotion v11** (**`71.2 mm` gMPJPE**, 10.8mm/0.5° Natural Walk, **92.7mm 6.6m/s Sprint**)
- **`view_phc_dance.bat`**  E**Dance v11** (**NEW RECORD `4/6 PASS`!** Ballet `55.8 mm`, Full 18.6s Salsa 1 `93.1 mm`, **Full 17.5s Salsa 2 `874/874` `sat = 0.0%`**, Modern Dance!)
- **`view_phc_body_variations.bat`**  EInteractive selector comparing Petite / TallLean / HeavyPow / LowStr with the same `v11` policy
