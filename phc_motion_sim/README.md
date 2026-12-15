# Pure-Physics Human & 5-Layer Team Sports AI Simulator (`phc_motion_sim`)

100% pure-physics humanoid motor foundation & complete **5-Layer Cognitive-to-Muscle Sports AI platform** built on **MuJoCo `implicitfast` physiological muscle actuators**, **GPU-Native MuJoCo Warp 4.1 (`395,906 fps` raw physics / `77k窶・18k fps` end-to-end zero-copy CUDA training on RTX 3060 Ti = up to `2.8ﾃ輿 faster than 16-thread C++ AVX2!)**, **native C++17 AVX2-4row multi-threaded simulation (`41,000窶・3,000 fps`)**, and **BF16/TF32 GPU PPO + LSGAN AMP**.

- **Zero physics cheating**: No external root forces, no kinematic overrides, no animation playback, no hand-written gait rules.
- **Zero tremor**: MuJoCo `integrator="implicitfast"` + 33 critically-damped `<position>` actuators (strict physiological `forcerange`) + 200 Hz 1st-order physiological muscle activation filter ($\tau_m = 35\text{ ms}$) reduced joint-acceleration chatter by **50窶・0ﾃ・* (`3,607 竊・40窶・0 rad/sﾂｲ`) and actuator saturation from **`39.6% 竊・0.0%`**.
- **Full Terrain, Body, Muscle & Disturbance Resilience**: Verified across **5 human body/strength profiles** (Petite `1.60m/55kg/0.80ﾃ輿 to TallLean `1.96m/78kg`, HeavyPow `1.85m/98kg/1.25ﾃ輿, LowStr `0.75ﾃ輿), **uneven bumps (2窶・.2 cm)**, **4ﾂｰ uphill & 4ﾂｰﾃ・ﾂｰ compound slopes**, **slippery turf (`friction = 0.55`)**, **180N lateral torso shoves**, and **physical rigid field obstacles**.

---

## Complete 5-Layer Sports AI Architecture (ALL 5 LAYERS VERIFIED!)

| Layer | Role | Status | Implementation |
| :--- | :--- | :---: | :--- |
| **Layer 5** | Live Game Rules, Possession & Goal Scoring | **Verified (2v1 & 2v2!)** | `eval_2v2_sports_match.py` (132-DOF 2-ended futsal arena) & `eval_full_5layer_match.py` (99-DOF 2v1) |
| **Layer 4** | Multi-Player Team Tactics & Role Assignment | **Verified** | Dual-team dynamic Attack/Sweeper + Wing Support (`0.35s` hysteresis, body-aware ETA) |
| **Layer 3** | Single-Player Role & Trajectory Prediction | **Verified** | Behind-ball strike alignment, open-wing support, and goal-line sweeper coverage |
| **Layer 2** | Athletic Motion Planning & Obstacle Avoidance | **Verified** | Forward-corridor avoidance around rigid cones, walls, teammates & opponents |
| **Layer 1** | Pure-Physics Muscle Control (Skills + Resilient AMP + Universal Get-Up) | **Verified (v11窶砺12 / AMP v13 / GetUp v7)** | `phc_vec_env.dll`, `amp_vec_env.dll`, `getup_vec_env.dll`, `phc_humanoid.xml` (`implicitfast`) |

---

## Verified Quantitative Benchmarks

### 1. Phase 5+: Full 5-Layer 2v2 Pure-Physics Arena Match + Live Hand-Assisted Get-Up (`4 ﾃ・33-DOF = 132 Active Joints!`)
Four physically distinct athletes (**Blue B1: Petite Agile `1.60m`**, **Blue B2: Tall Athletic `1.92m`** vs **Red R1: Heavy Power `1.85m/98kg/1.25ﾃ輿**, **Red R2: Standard Wing `1.78m`**) competing simultaneously with **automatic Fall 竊・Hand-Assisted Get-Up (`getup_natural_v7`) 竊・Seamless Return to Sprint (`amp_resilient_v13`)**:
- **Ball Contest & Live Scoreboard**: **Blue Touch `100.0%`** | **Red Touch `100.0%`** | **Score: `Blue 2 - 1 Red`** (3 real physical goals!)
- **Resilience & Smoothness**: **No-Fall Survival `75窶・8%`** (`B1: 88%, B2: 88%, R1: 75%, R2: 75%`) + **`4` live in-game hand-assisted get-ups** | **Team Separation `1.36 m`** | **`sat = 0.26%`**!

### 2. CMU-Calibrated Plantar Foot-Rocker Locomotion (`amp_rocker_v31_eq`) & Ultra-Calm Zero-Flailing Get-Up (`getup_fresh_v16`)
- **Objective Human-Calibrated Auditor (`train/audit_naturalness.py`)**: Directly measures Real Human CMU Mocap ground truth alongside every policy across 3-point plantar foot-rocker contact (`heel`, `ball-of-foot / 豈肴欠逅チ, `toe`), speed-dependent `ChestPitch` (`Walk 1.4 / Jog 2.4 / Run 3.4 m/s`), and joint-flailing smoothness (`qacc_rms`, velocity reversals/sec `rev_hz`, high-frequency energy `HF > 3 Hz`, `p95_vel`).
- **Ultra-Calm Zero-Flailing Pure-Physics Get-Up (`getup_fresh_v16`, trained FROM SCRATCH with Multiplicative Calmness Factor `calm_mult` + 5-Body DR, STRICTLY `0.0 N` external force!)**: **`30 / 30 = 100.0%` PASS** (`Standard 6/6`, `Petite 6/6`, `TallLean 6/6`, `HeavyPow 6/6`, `LowStr 6/6`) 窶・verified by `train/audit_naturalness.py`:
  - **Calm, deliberate rise**: **`rev = 1.13/s`** (5/6 poses `0.73窶・.95/s` 窶・calmer than Real Human CMU `1.57/s`!), **`qacc = 99.5 rad/sﾂｲ`** (5/6 poses `78.6窶・3.8`), **`slip = 0.23 m/s`** (5/6 poses `0.17窶・.18 m/s`), **`flat = 94.5%`**, **`full_sole = 90.4%`** (5/6 poses `93.1窶・4.8%`), **`foot_tilt = 9.8ﾂｰ`** (`LeftSide 3.8ﾂｰ` / `RightSide 5.7ﾂｰ`), **zero back-bridge (`0.00 m` on 5/6 poses, Supine `0.17 m`)**, relaxed upright finish (`end_pz = 0.92 m`, `end_knee = -3.2ﾂｰ`), and **18s Live Tackle Sequence PASS (`150N trip` + `280N shove` + `520N knockdown -> hand-assisted get-up -> sprint 31.8m`, `sat = 0.38%`)**!
- **Zero-Blind-Spot Biomechanical Auditor (`train/audit_biomechanics.py`)**: Automatically compares ALL 9 anatomical body regions + VOR/VCR head gaze stabilization (`HeadYaw/Pitch/Roll`), `ThoraxTwist`, `StepWidth`, `SwingClear`, `ArmLegAntiPhase`, and 3-point plantar rocker against Real Human CMU Mocap, automatically ranking the Top-4 most non-human body regions to eliminate blind spots.
- **Pareto-Gate Accepted Walk/Jog/Run Champion (`amp_v42_hybrid`, Clean-Ref Adaptive AMP + VOR/VCR Forward Gaze + Runner-Arm Inertia Flexion + Natural Swing Clearance + 16T C++ AVX2 Terrain/Morph + 1,024-Env GPU Warp)**: **`ACCEPT`** on `train/pareto_gate.py` (`falls=0`, `morph=7/7`, **`push=8/8`** at 0/180/260/340 N, **`soft_total: 48.00 → 33.79 (+29.6% gain, ZERO soft regressions!)`**):
  - **Walk 1.4 m/s**: `HeadYaw std = 3.4° (max 7.6°)` (steadier than CMU `5.1°/11.2°`), `HeadRoll = 3.7°`, `ThoraxTwist = 4.6°`, `SwingClear = 172.9 mm` (down from `207.4 mm`), `heelOnly = 5.2%`, `qacc = 83.1`, **ZERO `[ALERT]` body regions!**
  - **Jog 2.4 m/s**: `HeadYaw std = 2.5° (max 5.4°)`, `HeadRoll = 5.1°`, `ThoraxTwist = 11.7°` (down from `19.9°`), `StepW = 16.8 cm` (down from `26.8 cm`), `heelOnly = 6.0%`, `slip = 0.18 m/s`, `qacc = 152.7`!
  - **Run 3.4 m/s**: `HeadYaw std = 6.3° (max 13.7°)` (down from `21.3°`), `ChestPitch = +11.8°`, `ThoraxTwist = 16.5°` (down from `27.6°`), `StepW = 11.9 cm` (CMU `10.6 cm`), `full = 38.9%` (CMU `40.8%`), `toeOff = 24.3%` (CMU `24.5%`), **ZERO `[ALERT]` body regions!**
  - **Full Integration Records (`amp_v42_hybrid` + `getup_fresh_v16`)**: **18s Tackle Sequence** stays upright through `150N trip + 280N shove + 520N tackle` (`Dist = 34.8 m, sat = 0.23%`); **2v2 132-DOF Match** `Blue 1 - 1 Red`, `BlueTouch 100%`, `RedTouch 100%`, **`SurvNoFall = [100%, 88%, 88%, 100%]`**, `qacc = 126.5, sat = 0.25%`; **Live Baseball Play** **`Catch 100% (6/6) / Throw 100% (6/6) / Surv 100% (6/6) / MeanDist1B = 0.65 m, sat = 0.14%`**!

### 3. Multi-Skill Live Baseball Play (`AMP Resilient v13` Fielding 竊・Double-Support Plant 竊・`PHC Universal v11` Overhand Throw!)
- **Rolling Ball Fielding**: **`100.0%` Catch (6/6)** | **Overhand Throw to 1st Base (`12m`)**: **`100.0%` Throw (6/6)** | **Zero-Fall Survival**: **`100.0%` (6/6)** | **`0.63 m`** mean accuracy | **`sat = 0.06%`**!

### 4. Phase 1 (v6窶砺12): Zero-Tremor Full-Body Motor Skills (Frame 0, Zero RSI)
- **Dance Specialist (`phc_dance_v11`)**: **NEW ALL-TIME RECORD `4/6 PASS`** 窶・Ballet 1 (`55.8 mm`), **Full 18.6s Salsa 1 (`932/932`, `gMPJPE = 93.1 mm, lMPJPE = 68.6 mm`)**, **Full 17.5s Salsa 2 (`874/874 PASS!`, `gMPJPE = 88.9 mm, lMPJPE = 59.1 mm, sat = 0.0%`)**, Modern Dance (`620/620`, `yaw = 2.8ﾂｰ`, `sat = 0.0%`), plus Salsa 3 nearly doubled to `475/932` (`9.5s`) | **`sat = 0.1%`**.
- **Locomotion Specialist (`phc_locomotion_v11`)**: **6/8 PASS across ALL 5 body types** 窶・ALL-TIME RECORD **`gMPJPE = 71.2 mm`**, Natural Walk **`10.8 mm / yaw = 0.5ﾂｰ / sat = 0.0%`**, Runs **`26.7窶・0.1 mm`**, **6.6 m/s Sprint `gMPJPE = 92.7 mm` (sub-100 mm!)**.
- **Sports Specialist (`phc_sports_v6`)**: **7/7 = `100%` PASS across ALL 5 body types (`35/35`)** | `gMPJPE = 42.3 mm` | `lMPJPE = 37.2 mm` | `PelvisYaw = 1.9ﾂｰ` | `qacc = 40.6` | **`sat = 0.0%`**.
- **Universal 21-Clip Single Network (`phc_universal_v11` / `v12`, `768ﾃ・12`)**: **ALL-TIME RECORD `16/21 PASS`** (**7/7 Sports + 6/8 Locomotion + 3/6 Dance incl. full 18.6s Salsa 1** in ONE neural network!) | `v11`: **`gMPJPE = 84.9 mm, lMPJPE = 47.5 mm, PelvisYaw = 2.6ﾂｰ, sat = 0.0%` on all 6 Dance + 7 Sports**; `v12`: broke through all 5 remaining hard-clip barriers (`Ballet Turn 91/367`, `Salsa 2 803/874`, `Salsa 3 290/932`).

### 5. GPU-Native MuJoCo Warp 4.1 Training Platform (RTX 3060 Ti 8 GB, Zero-Copy CUDA)
- **Raw GPU Physics (`phc_humanoid.xml`, 4 substeps, CUDA Graph)**: **`395,906` control fps (`1.58M` physics steps/s = `7,918ﾃ・RT`, `8.8ﾃ輿 CPU)** for **4,096 parallel humanoids** in just **`1.74 GB` VRAM**.
- **GPU Hand-Assisted Get-Up (`train/train_getup_gpu.py`, `getup_gpu_v8`)**: **`118,426` end-to-end training fps (`2,369ﾃ・RT`, `2.8ﾃ輿 16-thread C++ AVX2 CPU)** 窶・45M steps in `6m 29s` 竊・**`29/30 (96.7%)`** verified zero-modification transfer to CPU MuJoCo 4.1.0.
- **GPU Stumble-Proof AMP (`train/train_amp_gpu.py`, `amp_gpu_v14`)**: **`76,500窶・0,100` end-to-end training fps (`1,530窶・,603ﾃ・RT`, `1.8ﾃ輿 CPU)** 窶・60M steps in `13m 05s` 竊・**`7/7 (100%)`** CPU morph-suite PASS (`Petite v_err = 0.47 m/s` new record, `sat = 0.1窶・.5%`) & **`6/8` PASS** on 8-direction 650N compass stumble test!
- **CPU + GPU Hybrid Parallel AMP (`train/train_amp_hybrid.py`, `amp_hybrid_v17`)**: Overlaps **1,024 GPU Warp humanoids + 384 16-thread C++17 AVX2 multi-morphology/terrain humanoids** concurrently (`1,408` envs total) at **`50,500窶・4,300` combined fps (`1,010窶・,086ﾃ・RT`)** 窶・**+19窶・8% faster** than 1,024-env GPU-only while injecting full 5-body + uneven-terrain + slope diversity into every PPO batch (`7/7` PASS, `2v2 Score: Blue 2 - 0 Red`)!

---

## Interactive 3D Viewer Launchers (Double-Click to Watch)

- **`view_getup_recovery.bat`** 窶・**縲侵EW縲繕niversal Pure-Physics Hand-Assisted Get-Up & Run Recovery** (Prone / Supine / Left-Side / Right-Side / All-Fours / Crouch 竊・Hand-Assisted Push-Up 竊・Seamless Sprint! 30/30 = 100% PASS)
- **`view_2v2_sports_match.bat`** 窶・**Phase 5+ Full 5-Layer 2v2 Pure-Physics Arena Match + Live Get-Up** (4 Athletes = 132 Active Joints, Dual Goals, **Live Fall竊竪etUp竊坦esume**!)
- **`view_baseball_live_play.bat`** 窶・**Multi-Skill Live Baseball Play** (Autonomous AMP Fielding 竊・Double-Support Plant 竊・Pure-Physics PHC Throw to 1st Base!)
- **`view_5layer_sports_match.bat`** 窶・**Phase 5 Full 5-Layer 2v1 Pure-Physics Sports Match** (3 Athletes = 99 Active Joints, Live Rules & Goals!)
- **`view_team_sports.bat`** 窶・**Phase 4 Multi-Player Cooperative Team Arena** (2 Athletes = 66 Active Joints, Obstacles & Role Coordination)
- **`view_sports_hierarchy.bat`** 窶・**Phase 3 Single-Player Hierarchical Sports Athlete** (Ball Prediction + Obstacle Avoidance)
- **`view_amp_autonomous.bat`** 窶・**Phase 2+ Autonomous AMP Foot-Rocker Hybrid v31** (Walk `heelOnly 3.5%, ballZ 4.4mm, ChestPitch +2.7ﾂｰ`, Jog `heelOnly 6.3%, full 54.9%, ChestPitch +7.4ﾂｰ`, Run `ChestPitch +9.8ﾂｰ`, **8/8 220N Push + 7/7 Morph PASS!**)
- **`view_phc_universal.bat`** 窶・**Universal v11** (Single `768ﾃ・12` network: **16/21 PASS**, `47.5 mm lMPJPE`, `0.0% sat` on all Sports & Dance!)
- **`view_phc_sports.bat`** 窶・**Sports v6** (7/7 100% PASS, `sat = 0.0%`)
- **`view_phc_locomotion.bat`** 窶・**Locomotion v11** (**`71.2 mm` gMPJPE**, 10.8mm/0.5ﾂｰ Natural Walk, **92.7mm 6.6m/s Sprint**)
- **`view_phc_dance.bat`** 窶・**Dance v11** (**NEW RECORD `4/6 PASS`!** Ballet `55.8 mm`, Full 18.6s Salsa 1 `93.1 mm`, **Full 17.5s Salsa 2 `874/874` `sat = 0.0%`**, Modern Dance!)
- **`view_phc_body_variations.bat`** 窶・Interactive selector comparing Petite / TallLean / HeavyPow / LowStr with the same `v11` policy
