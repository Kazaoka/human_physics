# Pure-Physics Human & Team Sports AI Simulator (`phc_motion_sim`)

100% pure-physics humanoid motor foundation & hierarchical multi-player sports AI platform built on **MuJoCo `implicitfast` physiological muscle actuators**, **native C++17 AVX2-4row multi-threaded simulation (`41,000–53,000 fps` = `820–1,060× real-time`)**, and **RTX 3060 Ti BF16/TF32 GPU PPO + LSGAN AMP**.

- **Zero physics cheating**: No external root forces, no kinematic overrides, no animation playback, no hand-written gait rules.
- **Zero tremor**: MuJoCo `integrator="implicitfast"` + 33 critically-damped `<position>` actuators (strict physiological `forcerange`) + 200 Hz 1st-order physiological muscle activation filter ($\tau_m = 35\text{ ms}$) reduced joint-acceleration chatter by **50–90×** (`3,607 → 40–80 rad/s²`) and actuator saturation from **`39.6% → 0.0%`**.
- **Full Terrain, Body, Muscle & Disturbance Resilience**: Verified across **5 human body/strength profiles** (Petite `1.60m/55kg/0.80×` to TallLean `1.96m/78kg` & HeavyPow `1.85m/98kg/1.25×` & LowStr `0.75×`), **uneven bumps (2–3.2 cm)**, **4° uphill & 4°×3° compound slopes**, **slippery turf (`friction = 0.55`)**, **180N lateral torso shoves**, and **physical rigid field obstacles**.

---

## 5-Layer Sports AI Architecture Progress

| Layer | Role | Status | Implementation |
| :--- | :--- | :---: | :--- |
| **Layer 5** | Full Game Rules & Match Tactics | Next | Extends Layer 4 team engine with scoring/rules |
| **Layer 4** | Multi-Player Team Coordination | **Verified** | `TeamStrategyCoordinator` (`eval_team_sports.py`, body-aware ETA role assignment + hysteresis) |
| **Layer 3** | Single-Player Role & Trajectory Prediction | **Verified** | `SituationRoleEngine` (`eval_sports_hierarchy.py` / `eval_team_sports.py`) |
| **Layer 2** | Athletic Motion Planning & Obstacle Avoidance | **Verified** | Forward-corridor avoidance around rigid cones + teammate |
| **Layer 1** | Pure-Physics Muscle Control (Skills + Terrain AMP) | **Verified (v7/v8 + AMP v6)** | `phc_vec_env.dll`, `amp_vec_env.dll`, `phc_humanoid.xml` (`implicitfast`) |

---

## Verified Quantitative Benchmarks

### 1. Phase 4: Multi-Player Cooperative Team Sports (`Layers 4 → 3 → 2 → 1`, 2× 33-DOF Pure Physics = 66 Joints!)
Two physically distinct athletes (**P1: Petite Agile `1.60m/55kg/0.80×`** + **P2: Tall Athletic `1.92m/88kg/1.15×`**) sharing ONE Layer-1 pure-physics policy (`amp_terrain_v6`) in the same MuJoCo world with 3 physical obstacle cones and a real rolling ball:
- **Team Ball Interception**: **83.3% (5/6 plays)** — P1 intercepted left/cross plays, P2 intercepted right/deep plays dynamically!
- **Survival**: P2 (Tall) **`100.0%`**, P1 (Petite) `83.3%`
- **Zero Teammate Collisions**: Minimum teammate separation across all 6 plays = **`1.95 m`**
- **Muscle Smoothness**: `qacc = 141.3 rad/s²`, **saturation = `0.24%`**

### 2. Phase 2+: Terrain, Slope, Friction & Push-Proof Autonomous AMP (`amp_terrain_v6` / `amp_locomotion_v5`)
**10 / 10 Scenarios = 100.0% PASS (20.0 / 20.0s, ZERO Mocap Tracing)**:
- `amp_terrain_v6` (elevation-invariant height + `±5°` slope training):
  - **Flat**, **Uneven Bumps (28 bumps, 2–3.2 cm)**, **4° Uphill Slope**, **4°×3° Compound Slope**, **Standard**, **Petite**, **TallLean**, **HeavyPow**, **LowStr**, **Slippery (`fric=0.55`)**, **Push (`180N` 2× shoves)**: **ALL 100% PASS (20.0/20s)** at `yaw = 9.5°–12.9°`, **saturation = `0.0–0.3%`**!
- `amp_locomotion_v5` (4-Bucket Speed-Balanced Stand/Walk/Run/Sprint):
  - **7/7 PASS**, `yaw = 10.9°–12.2°`, stance foot slip = **`0.18–0.21 m/s`**, `qacc = 102–131 rad/s²`, **saturation = `0.0–0.4%`**.

### 3. Phase 1 (v6–v8): Zero-Tremor Full-Body Motor Skills (Frame 0, Zero RSI)
- **Universal 21-Clip Single Network (`phc_universal_v8`, `768×512`)**: **15/21 PASS** (**7/7 Sports + 6/8 Locomotion + 2/6 Dance** in ONE single neural network!) | `gMPJPE = 93.5 mm` | `lMPJPE = 55.6 mm` | `PelvisYaw = 3.2°` | `qacc = 108.0` | **`sat = 0.3%`**.
- **Sports Specialist (`phc_sports_v6`)**: **7/7 = 100% PASS across ALL 5 body types (`35/35`)** | `gMPJPE = 42.3 mm` | `lMPJPE = 37.2 mm` | `PelvisYaw = 1.9°` | `qacc = 40.6` | **`sat = 0.0%`**.
- **Locomotion Specialist (`phc_locomotion_v7`)**: **6/8 PASS across ALL 5 body types** | Walks **`lMPJPE = 11.8–17.0 mm, yaw = 0.8–1.0°, sat = 0.0%`**; Petite mean `lMPJPE = 29.7 mm`.
- **Dance Specialist (`phc_dance_v7`)**: **2/6 PASS across ALL 5 body types** (Ballet 1 `9.3s` + Modern Dance `12.4s`, Salsa 2 `775/874` = `15.5s`!) | `qacc = 80.9` | **`sat = 0.1%`**.

---

## Interactive 3D Viewer Launchers (Double-Click to Watch)

- **`view_team_sports.bat`** — **Phase 4 Multi-Player Team Sports Arena** (Layer 4 Team → Layer 3 Role → Layer 2 Obstacles → Layer 1 2× 33-DOF Pure-Physics Athletes!)
- **`view_sports_hierarchy.bat`** — **Phase 3 Single-Player Hierarchical Sports Athlete** (Ball Prediction + Obstacle Avoidance)
- **`view_amp_autonomous.bat`** — **Phase 2+ Autonomous AMP v6** (20s Free Walk, 90°/120° Turns, Run — zero mocap tracing)
- **`view_phc_universal.bat`** — **Universal v8** (Single `768×512` network: 15/21 PASS across Sports, Locomotion, and Dance)
- **`view_phc_sports.bat`** — **Sports v6** (7/7 100% PASS: Baseball Pitch, Batting Swing, Toss, Sidesteps, `sat = 0.0%`)
- **`view_phc_locomotion.bat`** — **Locomotion v7** (Walk `11.8mm`, Brisk Walk, Run, 6.6m/s Sprint)
- **`view_phc_dance.bat`** — **Dance v7** (Ballet, Modern Dance, Salsa, `sat = 0.1%`)
- **`view_phc_body_variations.bat`** — Interactive selector comparing Petite / TallLean / HeavyPow / LowStr with the same policy
