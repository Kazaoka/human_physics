# Biomechanics & Physics-Based Humanoid Control Reference Guide

This document synthesizes the scientific datasets and peer-reviewed literature provided by the user so that **every training reward, early-termination rule, and Pareto Gate** in `phc_motion_sim` is grounded in real human biomechanics rather than ad-hoc heuristics.

---

## 1. Commercial-Friendly Motion & Physics Datasets
1. **AddBiomechanics Dataset** (CC BY 4.0 — COM, GRF, joint torques, skeletal kinematics): `https://addbiomechanics.org/download_data.html`
2. **CMU Graphics Lab Motion Capture Database** (Free for all uses — 2,500+ motions incl. Subject #140 *Getting Up From Ground* Trials 01–04, 08–09 and Subject #111 Trials 06–08, already embedded in `data/getup_clips.bin` & `data/phc_clips.bin`): `https://mocap.cs.cmu.edu/`
3. **KIT Whole-Body Human Motion Database** (GFDL — humanoid-control whole-body motions): `https://motion-database.humanoids.kit.edu/`
4. **SimTK / OpenSim Datasets** (CC BY 4.0 / Apache 2.0 — musculoskeletal models & joint torque/ROM parameters): `https://simtk.org/`

## 2. Core Scientific Literature & Direct Implementation Mapping
1. **PubMed Central (PMC) — VanSant (1988, 1990), *Rising from a Supine Position to Erect Stance*** (`nih.gov`):
   - **Key Law**: Humans rise from supine via coordinated upper-extremity, axial, and lower-extremity developmental sequences—passing through **half-kneeling** (one foot flat on floor + opposite knee down) or asymmetric crouch/squat, followed by a controlled **forward-and-upward weight shift over the plantigrade front foot**.
   - **Direct Code Mapping**: `stage2` single-foot plant + weight-shift detector (`d_foot_pelvis_xy <= 0.35m`, `knee >= 55°`, `foot_z < 0.095m`) in `audit_getup_biomechanics.py` and `eval_getup_recovery.py`.
2. **J-STAGE — Japanese Physical Therapy & Biomechanics Floor-to-Stand Analysis（起居動作分析）** (`https://www.jstage.jst.go.jp/`):
   - **Key Law (BOS / COM / Lever Chain)**: Rising from supine (背臥位) is a 4-phase mechanical chain of **Base of Support (BOS)** and **Center of Mass (COM)** transitions:
     1. **Phase 1 — Roll / Axial Rotation（寝返り → 側臥位）**: Rotate trunk laterally onto the side using arm reach & leg counterweight rather than lifting the pelvis face-up.
     2. **Phase 2 — On-Elbow → On-Hand（オンエルボー → オンハンド）**: Lower arm pushes the floor to widen BOS (`side hip + forearm/hand`), lifting **head & chest FIRST (`chest_z > pelvis_z + 0.14m`)** while pelvis stays low (`pz < 0.35m`).
     3. **Phase 3 — Quadruped / Half-Kneeling & Weight Shift（四つ這い・片膝立ち・片足重心移動）**: Tuck foot under COM (`fpXY < 38cm`, `knee > 60°`) with grounded plantar support (`lSlip < 0.35 m/s`).
     4. **Phase 4 — Controlled Vertical Extension（立位）**: Extend knee/hip over the planted foot to calm erect stance.
   - **Critical Prohibition**: **Supine Back-Bridge (`R[2,0] > 0.30` while `pz > 0.26m` and `chest_z < pz + 0.12m`) is anatomically invalid** and must be strictly `0` (or `<= 5` transient frames).
3. **DeepMimic (Peng et al., arXiv)** & **PHC: Perpetual Humanoid Control (Luo et al., arXiv:2305.06456)**:
   - **Key Law**: **Early Termination (ET)** on anatomically invalid states is far more effective than soft penalties because terminating an episode zeros all future return.
   - **Direct Code Mapping**: Hard **Supine-Bridge Early Termination** in `train_getup_human_gpu.py` (`bridge_streak >= 4` -> `done = 1`, `rew = 0`), mathematically preventing any policy from exploiting a supine back-bridge.
4. **AMP: Adversarial Motion Priors (Peng et al., arXiv)** & **ASE: Adversarial Skill Embeddings (Peng et al., arXiv)**:
   - **Key Law**: Style discriminator over real human transition clips (`getup_clips.bin`) shapes natural whole-body coordination while allowing goal-directed task freedom without frame-locked animation playback.
5. **HoST: Humanoid Standing-up Control (Huang et al., RSS / arXiv:2502.08378)**:
   - **Key Law**: Curriculum assistance force (`680N -> 0.0N`) + multi-stage reward shaping + smoothness regularization for pure-physics standing up from arbitrary fallen poses.

---

## 3. Mandatory Pareto Gate Hard Constraints (`pareto_gate_getup.py`)
Every Get-Up champion MUST pass ALL 7 hard gates at **100% pure physics (`0.0 N` external force)**:
1. `std6 == 6/6` (Supine, Prone, LeftSide, RightSide, AllFours, CrouchStumble)
2. `morph30 == 30/30` (5 morphologies × 6 poses)
3. **`total_bridge <= 5`** (ZERO supine back-bridge — J-STAGE / VanSant law!)
4. **`compass_pct <= 15.0%`** (NO straight-leg compass snap during `0.35–0.72m` lift!)
5. **`lift_knee >= 60.0°`** (Deep knee flexion during lift; CMU `117°–138°`)
6. **`lift_fp_xy <= 45.0 cm`** & **`lift_slip <= 0.45 m/s`** (Feet planted under COM without dragging)
7. **`stage2_poses >= 5/6`** (Genuine single-foot weight-shift phase traversed)


---

## 4. Clinical Gait Biomechanics Laws for Walk / Jog / Run (Perry / PMC / J-STAGE / AddBiomechanics)
1. **Initial Contact (Heel Strike, 0–2% Gait Cycle) — Near-Extended Front Knee**:
   - Real human Initial Contact knee flexion is **`0°–10°`** (nearly extended for stable heel-rocker weight acceptance), followed by controlled eccentric **Loading Response flexion (`~15°–20°`)** for shock absorption.
   - Over-flexed heel-strike (`> 25°–50°`, crouch gait) is clinically pathological and visually unnatural.
   - **Code Mapping**: `ic_knee_mean <= 14.0°` in `audit_biomechanics.py`, `pareto_gate.py`, and `train_amp_cpu_es.py`.
2. **True Bilateral Gait Symmetry (Eliminating Limp / びっこ)**:
   - Peak-to-peak amplitude (`ptp`) alone CANNOT detect a limp (a limb bent `10°` more on average can have `0%` `ptp` asymmetry!).
   - Must enforce **all 3 clinical symmetry criteria**:
     1. **Step-Length Asymmetry (`step_len_asym <= 5.0%`)**: Right-foot-forward vs Left-foot-forward stride distance in travel frame.
     2. **Initial-Contact Knee L/R Difference (`ic_knee_diff <= 5.0°`)**: Both legs must strike the ground with matching knee extension.
     3. **Mean Knee Angle L/R Offset (`knee_mean_diff <= 3.0°`)**: Eliminates persistent single-side crouch/limp bias.
