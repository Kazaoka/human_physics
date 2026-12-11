# Pure-Physics Human & Sports AI Simulator (`phc_motion_sim`)

100% pure-physics humanoid motor foundation & hierarchical sports AI platform built on **MuJoCo `implicitfast` physiological muscle actuators**, **native C++17 AVX2-4row multi-threaded simulation (`40,000–53,000 fps` = `800–1,060× real-time`)**, and **RTX 3060 Ti BF16/TF32 GPU PPO + LSGAN AMP**.

- **Zero physics cheating**: No external root forces, no kinematic overrides, no animation playback, no hand-written gait rules.
- **Zero tremor**: MuJoCo `integrator="implicitfast"` + 33 critically-damped `<position>` actuators (strict physiological `forcerange`) + 200 Hz 1st-order physiological muscle activation filter ($\tau_m = 35\text{ ms}$) reduced joint-acceleration chatter by **50–90×** (`3,607 → 40–77 rad/s²`) and actuator saturation from **`39.6% → 0.0%`**.
- **Body, Muscle & Terrain Generalization**: Verified across **5 human body/strength profiles** (Petite `1.60m/55kg/0.80×` to TallLean `1.96m/78kg` & HeavyPow `1.85m/98kg/1.25×` & LowStr `0.75×`), **slippery turf (`friction = 0.55`)**, **180N lateral torso shoves**, and **physical rigid field obstacles**.

---

## 5-Layer Sports AI Architecture Progress

| Layer | Role | Status | Implementation |
| :--- | :--- | :---: | :--- |
| **Layer 5** | Situation & Game Rules (multi-agent, full rules) | Planned | Extends Layer 3 `SituationRoleEngine` |
| **Layer 4** | Team Strategy & Tactics | Planned | Multi-agent coordination over Layer 3 |
| **Layer 3** | Single-Player Role & Trajectory Prediction | **Prototype Verified** | `SituationRoleEngine` in `train/eval_sports_hierarchy.py` (body-aware intercept prediction) |
| **Layer 2** | Athletic Motion Planning & Obstacle Avoidance | **Verified** | `AthleticMotionPlanner` (forward-corridor obstacle avoidance + turn-speed modulation) |
| **Layer 1** | Pure-Physics Muscle Control (Skills + Autonomous AMP) | **Verified (v7 / AMP v4)** | `phc_vec_env.dll` (`v7`), `amp_vec_env.dll` (`AMP v4`), `phc_humanoid.xml` (`implicitfast`) |

---

## Verified Quantitative Benchmarks

### 1. Phase 3: End-to-End Hierarchical Sports Athlete (`Layers 3 → 2 → 1`, 8 Physical Ball Plays + 3 Rigid Obstacles)
ZERO mocap playback. The athlete perceives a real rolling MuJoCo ball, plans an obstacle-free intercept path adapted to its own body/strength, and executes purely via Layer-1 AMP muscles:

| Human Body / Terrain Profile | Ball Interception | Survival | Mean Time | Foot Slip | `qacc` RMS | Saturation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard (1.78m, 74kg, 1.00×)** | **87.5%** | 87.5% | 3.03 s | 0.32 m/s | 149.3 | **0.2%** |
| **Petite (1.60m, 55kg, 0.80×)** | **100.0%** | **100.0%** | **2.99 s** | **0.25 m/s** | **106.1** | **0.0%** |
| **TallLean (1.96m, 78kg, 0.95×)** | 62.5% | 87.5% | 2.54 s | 0.30 m/s | 119.9 | **0.0%** |
| **HeavyPow (1.85m, 98kg, 1.25×)** | **87.5%** | 87.5% | 3.53 s | 0.31 m/s | 137.3 | **0.0%** |
| **LowStr (1.78m, 74kg, 0.75×)** | **87.5%** | 87.5% | 3.16 s | 0.30 m/s | **107.0** | **0.3%** |
| **Slippery Turf (`fric = 0.55`)** | **75.0%** | 87.5% | **2.34 s** | 0.33 m/s | 136.2 | **0.1%** |

*(Without obstacles: **100.0% survival across all 48/48 plays** and **75%–100% interception**.)*

### 2. Phase 2: Autonomous AMP Free-Roam (`amp_locomotion_v4` — 7/7 = 100% PASS, ZERO Mocap Tracing)
20-second autonomous free-roam (`Walk → Turn 90° → Accelerate → Turn 120° → Decelerate/Stop`):
- **All 7 scenarios (`Standard`, `Petite`, `TallLean`, `HeavyPow`, `LowStr`, `Slippery fric=0.55`, `Push180N` 2× lateral shoves)**: **20.0/20.0s 100% PASS**, steady-state heading error **`0.1°–1.2°`**, stance foot slip **`0.24–0.27 m/s`**, `qacc = 111–143 rad/s²`, **saturation = `0.0–0.3%`**.

### 3. Phase 1 (v6/v7): Zero-Tremor Full-Body Motor Skills (Frame 0, Zero RSI)
- **Sports Specialist (`phc_sports_v6`)**: **7/7 = 100% PASS across ALL 5 body types (35/35)** — Baseball Pitch 1 & 2, Fast Pitch, Batting Swing, Underhand Toss, Sidesteps R/L. Mean: `gMPJPE = 42.3 mm`, `lMPJPE = 37.2 mm`, `PelvisYaw = 1.9°`, `qacc = 40.6 rad/s²`, **`sat = 0.0%`**.
- **Locomotion Specialist (`phc_locomotion_v7`)**: **6/8 PASS across ALL 5 body types** — Walks at **`lMPJPE = 11.8–17.0 mm, yaw = 0.8–1.0°, sat = 0.0%`**; Petite overall `lMPJPE = 29.7 mm`; 6.6 m/s Sprint PASS.
- **Dance Specialist (`phc_dance_v6`)**: Ballet 1 (9.3s) **PASS** (`gMPJPE = 62.0 mm, qacc = 42.8, sat = 0.0%`); **`0.0%` saturation** across all 6 dance clips.
- **Universal 21-Clip Policy (`phc_universal_v7`, `768×512`)**: Single network mastering **7/7 Sports + 5/8 Locomotion (12/21 PASS)** across all 5 body types (`lMPJPE = 58.1 mm, PelvisYaw = 3.1°, qacc = 101.4, sat = 0.2%`).

---

## Interactive 3D Viewer Launchers (Double-Click to Watch)

- **`view_sports_hierarchy.bat`** — **Phase 3 Hierarchical Sports Athlete** (Layer 3 Ball Prediction → Layer 2 Obstacle Avoidance → Layer 1 Pure-Physics AMP Muscles)
- **`view_amp_autonomous.bat`** — **Phase 2 Autonomous AMP** (20s Free Walk, 90°/120° Turns, Run — zero mocap tracing)
- **`view_phc_sports.bat`** — **Sports v6** (7/7 100% PASS: Baseball Pitch, Batting Swing, Toss, Sidesteps, `sat = 0.0%`)
- **`view_phc_locomotion.bat`** — **Locomotion v7** (Walk `11.8mm`, Brisk Walk, Run, 6.6m/s Sprint)
- **`view_phc_dance.bat`** — **Dance v6** (Ballet, Ballet Turn, Salsa, Modern Dance, `sat = 0.0%`)
- **`view_phc_universal.bat`** — **Universal v7** (Single `768×512` network across all 21 clips)
- **`view_phc_body_variations.bat`** — Interactive selector comparing Petite / TallLean / HeavyPow / LowStr with the same policy
