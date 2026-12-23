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
2. **True Bilateral Gait Symmetry (Eliminating Limp / びっこ — Antalgic + Trendelenburg + Turning)**:
   - Peak-to-peak amplitude (`ptp`) alone CANNOT detect a limp, and even `step_len_asym` + `ic_knee_diff` + `knee_mean_diff` alone have a dangerous blind spot: ES can equalize `rf_x - lf_x` at heel strike while introducing a **Trendelenburg limp** (pelvis roll `-3°`, unilateral hip drop `-12.7mm`, compensatory chest roll `+5.4°`, spine yaw twist `+7.8°`), **forward reach asymmetry** (`13.0cm`), **antalgic step-time asymmetry** (`12.5%`), **unilateral ankle/shoulder bias** (`14°–26°`), and **catastrophic turning limp** (`155.7%` right-turn step-length asymmetry).
   - Must enforce **all 11 clinical zero-limp criteria** across Walk (`1.4`), Jog (`2.4`), Run (`3.4`), and Turning Choreography (`audit_biomechanics.py`, `pareto_gate.py`, `train_amp_cpu_es.py`):
     1. **Step-Length Asymmetry (`step_len_asym <= 5.0%`)**: Right vs Left stride distance in travel frame.
     2. **Initial-Contact Knee L/R Difference (`ic_knee_diff <= 5.0°`)**: Both legs strike with matching knee extension.
     3. **Mean Knee Angle L/R Offset (`knee_mean_diff <= 3.0°`)**: Eliminates persistent single-side crouch/limp bias.
     4. **Antalgic Step-Time Asymmetry (`step_time_asym <= 4.0%`)**: Equal Left vs Right step durations.
     5. **Trendelenburg Pelvis Roll Bias (`pelvis_roll_bias <= 1.2°`)**: Zero chronic one-sided pelvic tilt.
     6. **Unilateral Hip-Drop / Pelvis-Z Asymmetry (`pelvis_z_asym_mm <= 3.0 mm`)**: Equal pelvis height on Left vs Right single-leg stance.
     7. **Compensatory Trunk Lean (`chest_roll_bias <= 1.8°`)** & **Spine Yaw Twist (`spine_yaw_bias <= 2.5°`)**: Symmetric upright torso without crab-walking.
     8. **Forward Foot Reach Asymmetry (`foot_fwd_asym_cm <= 3.5 cm`)**: Equal `p95` forward foot reach relative to pelvis for Left vs Right legs.
     9. **Ankle Pitch L/R Bias (`ankle_mean_diff <= 4.0°`)**: Eliminates unilateral drop-foot / equinus bias.
     10. **Shoulder Abduction L/R Bias (`sh_abd_diff <= 6.0°`)**: Eliminates one arm glued to torso while the other flares out.
     11. **Turning Choreography Symmetry (`turn_soft_z`)**: Left 90° walk turn (`1.6 m/s`) and Right 120° run turn (`3.0 m/s`) must maintain `StepLenAsym <= 10%`, `StepTimeAsym <= 10%`, and `PelvRollBias <= 3.5°`.


---

## 5. Human Musculoskeletal Limits, Energetic Economy & Adaptive Local Training Playbook

Natural human motion emerges directly from **finite physiological muscle limits and energetic rationality**, not kinematic imitation alone. Every evaluator and trainer (`muscle_biomech.py`, `audit_biomechanics.py`, `audit_naturalness.py`, `train_amp_cpu_es.py`, `train_getup_cpu_es.py`, `train_getup_human_gpu.py`, `run_local_autonomous_loop.py`) now shares five peer-reviewed physiological laws:

1. **Asymmetric Human Isometric Peak Torque Envelopes (Anderson et al. 2007; Rajagopal et al. 2016 OpenSim; Winter 2009)**:
   - Real muscles are strongly asymmetric by agonist/antagonist PCSA: **Ankle plantarflexion (`~155 Nm`) vs dorsiflexion (`~48 Nm`)**, **Knee extension (`~230 Nm`) vs flexion (`~135 Nm`)**, **Hip extension (`~250 Nm`) vs flexion (`~170 Nm`)**, **Trunk extension (`~230 Nm`) vs flexion (`~160 Nm`)**, **Elbow flexion (`~75 Nm`) vs extension (`~55 Nm`)**.
   - Direct Code Mapping: `TAU_POS_MAX[33]`, `TAU_NEG_MAX[33]`, and `ankle_df_excess` in `phc_motion_sim/train/muscle_biomech.py`.
2. **Hill Force-Velocity Dynamic Torque Ceiling (Hill 1938; Zajac 1989)**:
   - Concentric shortening ($\tau \cdot \dot{q} > 0$) loses torque capacity hyperbolically as velocity approaches $\omega_{\max}$: $\tau_{\text{FV}} = \tau_{\text{iso}} \cdot \frac{1 - v_r}{1 + 2.5 v_r}$.
   - Eccentric braking ($\tau \cdot \dot{q} < 0$) increases capacity up to `1.35x` isometric.
   - Direct Code Mapping: `fv_excess` (`mean(max(0, |tau|/tau_FV - 0.85)^2)`) and `peak_util` (`p99`) prevent superhuman `2.0–2.5x` explosive rising snaps and high-speed ankle/knee whips.
3. **Crowninshield & Brand (1981) Muscle Endurance / Cubic Fatigue Law**:
   - Minimizing $\sum_i (|\tau_i| / \tau_{\text{FV},i})^3$ heavily penalizes localized single-muscle overload. Because a crouched knee (`35°`) demands ~`3x` quadriceps torque (`27x` cubic fatigue!) compared to near-straight stance (`5–10°`), cubic fatigue naturally drives human straight-knee weight acceptance.
4. **Margaria (1968) / Kuo (2005) / Falisse et al. (2019) Metabolic Cost of Transport (CoT)**:
   - Concentric mechanical work costs ~`4.8x` more metabolic energy than eccentric braking ($\eta_+ = 0.25$ vs $\eta_- = 1.20$). Minimizing $\text{CoT} = \text{MetabolicPower} / (m \cdot v)$ (human walking `~3.5–4.5 J/(kg·m)`, running `~4.5–5.5`) selects passive pendular leg swing and inverted-pendulum stance vaulting.
5. **Uno, Kawato & Suzuki (1989) Minimum Torque-Change & Rate of Force Development (RFD)**:
   - Muscle force cannot jump instantaneously due to calcium activation/deactivation kinetics (`~10–15 ms` on, `~40–50 ms` off). Minimizing $\text{RMS}((\Delta \tau / \Delta t) / \tau_{\text{iso}})$ directly slashes robotic `qacc` and `qa_rise` toward CMU human ground truth (`21.7–33.4 rad/s²`).

### Symptom-Driven Adaptive Decision Matrix (`run_local_autonomous_loop.py`)

| Track | Observed Symptom | Auto-Diagnosed Focus (`--focus`) | Escalation Ladder (`--layers` & Strategy) | Circuit Breaker |
|---|---|---|---|---|
| **Track B (Walk/Jog/Run/Turn)** | `limpTurnZ` dominant (`> 2.0`) | `symmetry_turn` | `stalls=0`: `head` (`w2,b2`) -> `stalls=1`: `last2` (`w1+w2` unfreeze + 2-morph guard!) -> `stalls=2`: `last2` + alternate focus (`smooth_power <-> knee_economy`) | `stalls >= 3` or `soft <= 4.0` -> `SKIP` |
| **Track B** | `ic_knee_mean` (`crouchZ > 1.5`) dominant | `knee_economy` (`KnExtF3` + `CoT` + straight-knee) | Same `head -> last2 -> alt-focus` escalation + `--patience 5` early-stop | Same |
| **Track B** | `qacc + hf` (`smoothZ > 1.5`) dominant | `smooth_power` (`RFD` + `Hill F-V` + `qacc`) | Same `head -> last2 -> alt-focus` escalation + `--patience 5` early-stop | Same |
| **Track A (Get-Up)** | `total_bridge > 5` | `GPU_STAGE1_ZEROBRIDGE` (Hill F-V + Fatigue + RFD + Step-0 ET) | 65M GPU Warp PPO | `a0_fails >= 3` -> `SKIP` |
| **Track A** | `lift_ok=False` (`br/comp/fpXY/lSlip/s2`) | `zero_bridge` | `stalls=0`: `head` -> `stalls>=1`: `last2` | `stalls >= 3` -> `SKIP` |
| **Track A** | `lift_ok=True`, `qacc > 60` or `qa_rise > 65` | `calm_muscle` (`RFD` + `Hill F-V` + `MetP` + `qa_rise`) | `stalls=0`: `head` -> `stalls=1`: `last2` -> `stalls=2`: `last2 balanced` | `stalls >= 3` or (`soft<=1.2 & qacc<=55 & qa_rise<=60`) -> `SKIP` |
| **Track A** | `lift_ok=True`, `unflat/unfull/bangs` dominant | `sole_balance` | Same `head -> last2` escalation | Same |

---

## 6. 2026-12-18 視覚フォレンジック監査による死角撤去＆12時間 CPU+GPU 設計

目視確認（`view_amp_autonomous.bat` / `view_getup_recovery.bat`）で露見した「旧メトリクスでは隠れていた視覚的破綻」に対し、以下のゼロ死角メトリクス・ハードゲート・報酬・学習パイプラインを追加した：

### 6.1 Track B（歩行・走行）のびっこ完全撲滅（`eq_ok` + `speed_ok`）
- **原因**: `amp_muscle_es_v3` は CPU-ES の非対称重み摂動により、ポリシー鏡面誤差 `eq_rmse = 0.1675`（対称蒸留モデル `amp_v45_eq` の約60倍）、半周期シフト波形誤差 `hip_z = 19.7°`（内股/外股びっこ）、`arm_cyc = 14.7°`、`pelvis_z_cyc = 10.7 mm` を抱え、さらに `qacc` を下げるため走行速度を `1.99 m/s`（目標 `3.4`）へサボりつつ `0.10 m/s` 横流れしていた。また `audit_biomechanics.py` の `t==0` 偽接地イベント（mid-stance 開始を初回ヒールストライクと誤認）も修正した。
- **新ハードゲート (`pareto_gate.py`)**:
  - `eq_ok`: `max_eq_rmse <= 0.030`, `max_leg_cyc_rmse <= 4.5°`, `max_pelvis_z_cyc_mm <= 5.0 mm`
  - `speed_ok`: `Walk >= 1.15`, `Jog >= 2.00`, `Run >= 2.85 m/s`, `lat_drift_ms <= 0.06 m/s`
- **学習パイプライン**: `amp_v45_eq/amp_policy.bin`（`eq_ok=True, speed_ok=True` 実証済み）から `train_amp_mc_gpu.py --init-bin`（45M, `sym_weight=25.0`, 直線膝立脚報酬 `r_straight_knee`, ゼロ横流れ `r_lat`, 250 iter毎 Live CPU検証）→ **`distill_equivariant.py --mode amp --init-bin`（15秒完全鏡面射影）** → 鏡面・速度ロック付き `train_amp_cpu_es.py` ＋事後15秒鏡面スナップバック。

### 6.2 Track A（起き上がり）の視覚姿勢品質改善（`posture_ok`）
- **原因**: (1) `eval_getup_recovery.py` の `eval_live_tackle_sequence` が160Dゼロブリッジポリシーに旧 `roll_to_prone_v2` を誤って割り込ませていた（修正済み）、(2) 低い姿勢（`pz < 0.55 m`）で足を高く跳ね上げるサソリ蹴り（`lowFz = 0.67–1.05 m`）、(3) 立位での膝過伸展ロック（`-4.3°`）、(4) `33.2°` の前後開脚立位固定、(5) `goal_yaw=0°` に対する `89°–179.6°` の逆向きスピン。
- **新ハードゲート (`pareto_gate_getup.py`)**:
  - `posture_ok`: `max_low_foot_z <= 0.42 m`, `min_end_knee >= 0.5°`, `max_end_hip_split <= 16.0°`, `yaw_err_deg <= 45.0°`（最大 `<= 85.0°`）
- **学習パイプライン**: `train_getup_human_gpu.py`（65M, `--assist-end-frac 0.35`, 反サソリ低足ゲート・`+8°` ソフトニー立位＆過伸展ペナルティ・左右対称立位・目標ヨー角規律強化）を単一160Dポリシーとして直接学習し、`train_getup_cpu_es.py --focus posture_clean` で仕上げる。

---

## 7. 2026-12-23 追加知見（14.88時間キャンペーン & 経験則プレイブック）

成功・失敗・**後日発見された欠点**の全履歴は [`docs/TRAINING_PLAYBOOK_LESSONS.md`](./TRAINING_PLAYBOOK_LESSONS.md) に体系化した。本リファレンスに関連する物理・報酬上の主要発見は以下の3点：

1. **両側 `+8°` ヒールストライク膝バンド（`train_walk_sym_r5_gpu.py` / `walk_r6`）**: 対称化のみ（`walk_r3b`）は `44.1°/43.2°` クラウチ歩行へ逃げ、片側 `HS>14°` 罰のみ（`walk_r4a`）は `-1.6°/-3.5°` 過伸展へ突き抜けた。`<+3°` 過伸展・`>+15°` 過屈曲の両側バンド＋`pz>=0.905`＋`sym_w=3.2–3.4` で `HS=5.4/4.8° (diff 0.6°), StepLenAsym=1.9%, StepTimeAsym=0.7%, HeadYaw=4.3/9.4°, FVexc p99=0.97×` に到達した。
2. **ゼロ・キャンピング地味起き上がりレシピ（`train_getup_calm_v5_gpu.py` / `calm_v5`, `subdued_v6`）**: 加算静止ボーナス `r_quiet` は床キャンプ（`0/6, qv=0.02`）を起こし、弱乗算ゲートは立位ジャックポットに負けた。`r_quiet=0`・較正済み運動超過罰（`qv_knee=0.95–1.05, vz_knee=0.52–0.55, qa_knee=28–32`）・直接 action-rate 罰（`act_rate_w=3.5–4.2`）・`t_gate=2.60–2.75s`・穏やか CMU クリップ `0..5` で `144/144` 成功と `qa_med 85.2→65.7 (v5) / 45.6 (v6)` を両立した。
3. **脊椎直立＝胸ピッチ制御（`train_specialists_16h_gpu.py` / `impact_r8`）**: 骨盤 `up_z` だけでは後方エビ反り（`fh_arch=2.06s`）を防げない。`arch_pen=1.80`（胸ピッチ負を罰）と足寄せ `gather_w=0.35` の併用で `fh_arch=0.02s`・`24/24` 生存・`0.00 m/s` 停止を同時達成した。


