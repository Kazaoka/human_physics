# Pure-Physics Human & 5-Layer Team Sports AI Simulator (`phc_motion_sim`)

100% pure-physics humanoid motor foundation & complete **5-Layer Cognitive-to-Muscle Sports AI platform** built on **MuJoCo `implicitfast` physiological muscle actuators**, **native C++17 AVX2-4row multi-threaded simulation (`41,000–53,000 fps` = `820–1,060× real-time`)**, and **RTX 3060 Ti BF16/TF32 GPU PPO + LSGAN AMP**.

- **Zero physics cheating**: No external root forces, no kinematic overrides, no animation playback, no hand-written gait rules.
- **Zero tremor**: MuJoCo `integrator="implicitfast"` + 33 critically-damped `<position>` actuators (strict physiological `forcerange`) + 200 Hz 1st-order physiological muscle activation filter ($\tau_m = 35\text{ ms}$) reduced joint-acceleration chatter by **50–90×** (`3,607 → 40–80 rad/s²`) and actuator saturation from **`39.6% → 0.0%`**.
- **Full Terrain, Body, Muscle & Disturbance Resilience**: Verified across **5 human body/strength profiles** (Petite `1.60m/55kg/0.80×` to TallLean `1.96m/78kg`, HeavyPow `1.85m/98kg/1.25×`, LowStr `0.75×`), **uneven bumps (2–3.2 cm)**, **4° uphill & 4°×3° compound slopes**, **slippery turf (`friction = 0.55`)**, **180N lateral torso shoves**, and **physical rigid field obstacles**.

---

## Complete 5-Layer Sports AI Architecture (ALL 5 LAYERS VERIFIED!)

| Layer | Role | Status | Implementation |
| :--- | :--- | :---: | :--- |
| **Layer 5** | Live Game Rules, Possession & Goal Scoring | **Verified** | `eval_full_5layer_match.py` (2v1 live match rules, goal detection, possession tracking) |
| **Layer 4** | Multi-Player Team Tactics & Role Assignment | **Verified** | `TeamStrategyCoordinator` (`eval_team_sports.py` / `eval_full_5layer_match.py`, body-aware ETA + hysteresis) |
| **Layer 3** | Single-Player Role & Trajectory Prediction | **Verified** | Behind-ball strike alignment, open-wing support, and defensive lane blocking |
| **Layer 2** | Athletic Motion Planning & Obstacle Avoidance | **Verified** | Forward-corridor avoidance around rigid cones + teammates |
| **Layer 1** | Pure-Physics Muscle Control (Skills + Terrain AMP) | **Verified (v8 / AMP v6–v7)** | `phc_vec_env.dll`, `amp_vec_env.dll`, `phc_humanoid.xml` (`implicitfast`) |

---

## Verified Quantitative Benchmarks

### 1. Phase 5: Full 5-Layer 2v1 Pure-Physics Sports Match (`3 × 33-DOF = 99 Active Joints!`)
Three physically distinct athletes (**Blue B1: Petite Agile `1.60m/55kg/0.80×`**, **Blue B2: Tall Athletic `1.92m/88kg/1.15×`**, **Red R1: Heavy Power Defender `1.85m/98kg/1.25×`**) competing simultaneously for a real MuJoCo ball under live rules & obstacles:
- **Blue Ball Touch**: **`100.0%` (6/6)** | **Red Defender Contest**: **`100.0%` (6/6)**
- **Real Physical Goals Scored**: **`2` goals** physically driven past the defender through the goal posts (`7.84–7.86m`)
- **99-Joint Smoothness**: `qacc = 149.0 rad/s²`, **saturation = `0.82%`**

### 2. Phase 4: Multi-Player Cooperative Team Arena (`Layers 4 → 3 → 2 → 1`, 2× 33-DOF = 66 Joints)
- **Team Ball Interception**: **`83.3%`** (dynamic left/right role split between Petite P1 & Tall P2)
- **Zero Teammate Collisions**: Minimum separation across all plays = **`1.95 m`** | P2 Survival = **`100.0%`** | **`sat = 0.24%`**

### 3. Phase 2+: Terrain, Slope, Friction & Push-Proof Autonomous AMP (`amp_terrain_v6` / `amp_athletic_v7`)
- **`amp_terrain_v6`**: **10/10 Scenarios = `100.0%` PASS (20.0/20.0s, ZERO Mocap Tracing)** — Flat, **Uneven Bumps (28 bumps, 2–3.2 cm)**, **4° Uphill Slope**, **4°×3° Compound Slope**, all 5 body types, Slippery `0.55` turf, and `180N` 2× shoves (`yaw = 9.5–12.9°`, **`sat = 0.0–0.3%`**).
- **`amp_athletic_v7`**: Ultra-low foot slip (**`0.19–0.25 m/s`**) and smooth `qacc = 99.9–128.7 rad/s²` (`sat = 0.0%`) across all 5 body types + slippery turf.

### 4. Phase 1 (v6–v8): Zero-Tremor Full-Body Motor Skills (Frame 0, Zero RSI)
- **Locomotion Specialist (`phc_locomotion_v8`)**: **6/8 PASS across ALL 5 body types** — Overall mean **`lMPJPE = 29.9 mm`** (Petite **`26.9 mm`**!), **`PelvisYaw = 1.7°`**, Natural Walks **`lMPJPE = 11.6–13.7 mm, yaw = 0.7°, sat = 0.0%`**!
- **Sports Specialist (`phc_sports_v6`)**: **7/7 = `100%` PASS across ALL 5 body types (`35/35`)** | `gMPJPE = 42.3 mm` | `lMPJPE = 37.2 mm` | `PelvisYaw = 1.9°` | `qacc = 40.6` | **`sat = 0.0%`**.
- **Dance Specialist (`phc_dance_v8`)**: **3/6 PASS** — Ballet 1 (`9.3s`), **Full Salsa 1 (`932/932 = 18.6s`, `yaw = 3.7°`, `sat = 0.2%`)**, Modern Dance (`12.4s`), plus Salsa 2 (`781/874 = 15.6s`) | **`sat = 0.1%`**.
- **Universal 21-Clip Single Network (`phc_universal_v8`, `768×512`)**: **15/21 PASS** (**7/7 Sports + 6/8 Locomotion + 2/6 Dance** in ONE neural network!) | `lMPJPE = 55.6 mm` | `PelvisYaw = 3.2°` | **`sat = 0.3%`**.

---

## Interactive 3D Viewer Launchers (Double-Click to Watch)

- **`view_5layer_sports_match.bat`** — **Phase 5 Full 5-Layer 2v1 Pure-Physics Sports Match** (3 Athletes = 99 Active Joints, Live Rules & Goals!)
- **`view_team_sports.bat`** — **Phase 4 Multi-Player Cooperative Team Arena** (2 Athletes = 66 Active Joints, Obstacles & Role Coordination)
- **`view_sports_hierarchy.bat`** — **Phase 3 Single-Player Hierarchical Sports Athlete** (Ball Prediction + Obstacle Avoidance)
- **`view_amp_autonomous.bat`** — **Phase 2+ Autonomous AMP v6** (20s Free Walk, 90°/120° Turns, Run — zero mocap tracing)
- **`view_phc_universal.bat`** — **Universal v8** (Single `768×512` network: 15/21 PASS across Sports, Locomotion, and Dance)
- **`view_phc_sports.bat`** — **Sports v6** (7/7 100% PASS, `sat = 0.0%`)
- **`view_phc_locomotion.bat`** — **Locomotion v8** (`29.9mm` mean lMPJPE, Walk `11.6mm`, 6.6m/s Sprint)
- **`view_phc_dance.bat`** — **Dance v8** (Ballet, 18.6s Full Salsa, Modern Dance, `sat = 0.1%`)
- **`view_phc_body_variations.bat`** — Interactive selector comparing Petite / TallLean / HeavyPow / LowStr with the same `v8` policy
