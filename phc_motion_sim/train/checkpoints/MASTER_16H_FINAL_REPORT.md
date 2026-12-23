# 16-Hour Autonomous Pure-Physics Improvement Campaign — Final Report

- **Window**: `2026-12-23 01:33:38 JST` → `2026-12-23 16:26:29 JST` (**14.88 hours** elapsed inside 17h user budget)
- **Final Staged Bundle**: `d:\human_physics\phc_motion_sim\train\checkpoints\MASTER_16H_FINAL_BUNDLE\`
- **Safety Status**: `d:\human_physics\android_demo\app\src\main\assets\policies\*.bin` was **NOT** overwritten.
- **Physics Guarantee**: 100% pure MuJoCo 4.1.0 + GPU Warp physics (0.0 N eval external force, zero pre-authored animation playback).

## 1. End-to-End 50-Trial FSM Scoreboard

| Bundle | Total | Suite A (24 Get-Ups) | Suite B (10 Stand/Drift) | Suite D (16 360° Kicks) |
|---|---:|---|---|---|
| **Baseline `v1.7.2`** | `40/50` (`rf=12`) | `16/24` (`rf=10, pp=0, st=2.58s`) | `8/10` (`rf=2`) | `16/16` (`rf=0, pp=24, st=1.27s`) |
| **Final Bundle + `getup_policy_crisp_r90.bin`** | **`50/50` (`rf=0`)** | **`24/24` (`rf=0, pp=0, st=0.30s`)** | **`10/10` (`rf=0`)** | **`16/16` (`rf=0, pp=22, st=1.11s`)** |
| **Final Bundle + `getup_policy_calm_v5.bin` (DEFAULT)** | **`50/50` (`rf=0`)** | **`24/24` (`rf=0, pp=4, st=2.36s`)** | **`10/10` (`rf=0`)** | **`16/16` (`rf=0, pp=22, st=1.11s`)** |
| **Final Bundle + `getup_policy_subdued_v6.bin`** | `46/50` (`rf=4`) | `20/24` (`rf=4, pp=16, st=3.68s`) | **`10/10` (`rf=0`)** | **`16/16` (`rf=0, pp=22, st=1.11s`)** |

## 2. Per-Model Improvements (Baseline `v1.7.2` → Final Winner)

### A. `amp_policy.bin` (Natural Symmetric Walking — `walk_r6`, MD5 `811CB6F1805B`)
| Metric (Walk 1.4 m/s) | CMU Ref | Baseline `v1.7.2` | **`walk_r6` (Winner)** | Alt `walk_r5a` (`37915A836A90`) |
|---|---:|---:|---:|---:|
| `StepLenAsym` | `0%` | `19.9%` | **`1.9%`** | **`0.6%`** |
| `StepTimeAsym` | `0%` | `26.4%` | **`0.7%`** | **`0.7%`** |
| `HeelStrikeKn(R/L)` (diff) | extended | `10.4° / 31.1° (20.7°)` | **`5.4° / 4.8° (0.6°)`** | `4.9° / 7.3° (2.4°)` |
| `EqRMSE` | `0.000` | `0.0562` | **`0.0286`** | `0.0266` |
| `HeadYaw` std / max | `5.1° / 11.2°` | `2.7° / 10.4°` | **`4.3° / 9.4°`** | `11.8° / 20.5°` |
| `PelvZAsym` / `SpineYaw` | `0 / 0` | `9.4mm / 3.96°` | **`0.1mm / 0.47°`** | `5.2mm / 0.07°` |
| `LegCycRMSE` / `FootPitchCyc` | `0 / 0` | `9.21° / 26.24°` | **`1.53° / 1.86°`** | `3.01° / 5.28°` |
| `FVexc` (p99) / `Fat3` / `qacc` | `0 / low / 33.4` | `0.0030 (1.09×) / 0.0568 / 114.6` | **`0.0008 (0.97×) / 0.0386 / 97.3`** | `0.0025 (1.01×) / 0.0512 / 123.0` |
| `CoT` / `ActualSpd` | `3.5–5.5 / 1.40` | `16.02 / 1.67 (+19.2%)` | **`15.16 / 1.58 (+12.8%)`** | `16.83 / 1.57 (+11.9%)` |
| `spd_err` (`0.0..1.80 m/s` sweep) | `0.00` | `0.424` | `0.288` | **`0.156`** |

### B. `impact_policy.bin` (Spine-Upright Hard-Impact Recovery — `impact_r8`, MD5 `C7A24202095D`)
- 360° survival: **`24/24`** (maintained)
- `fh_arch` (`<-8°` backward limbo arch duration): `2.06s` → **`0.02s`** (**103× reduction**)
- `fh_min_tp` / `fh_end_tp`: `-16.0° / 4.4°` → **`-8.1° / 4.2°`**
- `ws_tp`: `+15.1°` → **`+13.4°`**, `ws_dist`: `1.10m` → **`0.76m`**, `ws_stop`: `1.36s` → **`0.92s`**, `ws_end_h`: **`0.00 m/s`**
- `rh_stop`: `0.80s` → **`0.64s`**, `rh_end_h`: **`0.00 m/s`**, `fh_end_h`: `0.13` → **`0.00 m/s`**

### C. `recovery_policy.bin` (Post-Getup Gather & 360° Balance — `recovery_r3`, MD5 `6D773E72DA70`)
- Real getup-exit survival: **`24/24`** (maintained)
- Standalone 360° kicks (`0.75–1.75 m/s × 8`): `25/32 (78%)` → **`32/32 (100%)`**
- `settle_med`: `1.18s` → **`0.26s`** (**4.5× faster**)
- `max_ch` / `end_ch`: `35.2° / 11.1°` → **`33.5° / 1.3°`** (**8.5× straighter**)

### D. `stop_policy.bin` (Calm Walk-Stop & Nudge Resistance — `stop_r3`, MD5 `DA00AA43923B`)
- 360° nudge survival (`0.40/0.70 m/s × 8`): `8/16 (50%)` → **`16/16 (100%)`**
- `ws_dist`: `0.95m` → **`0.53m`**, `ws_end_h`: `0.05` → **`0.00 m/s`**, `ws_stop`: `1.32s` → **`0.94s`**, `ws_tp`: **`+9.8°`**

### E. `getup_policy.bin` (160D `GETW` Calm & Subdued Diversity Variants)
All 3 variants are **100% pure physics, zero animation, `144/144` success rate** across `supine/prone/left_side/right_side/seated_back/kneel_fwd × 4 yaws × 6 seeds`:

| Variant | File | MD5 | `6-pose` | `144` `qv_med` | `144` `vz95` (p10) | `144` `qa_med` (p10) | `t_up` | `split_max` | `br` | `fsm50` |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Crisp** | `getup_policy_crisp_r90.bin` | `E58DAC230BA1` | `5/6 (6/6@9s)` | `2.07` | `1.21` (`1.01`) | `85.2` (`61.2`) | `1.83s` | `50.0°` | `2` | **`50/50`** (`rf=0, A=0.30s`) |
| **Calm (DEFAULT)** | `getup_policy_calm_v5.bin` | `5E0E9A23A39D` | **`6/6`** | `1.92` | `1.03` (`0.74`) | **`65.7`** (`38.1`, `-23%`) | `1.71s` | **`6.0°`** | **`2`** | **`50/50`** (`rf=0, A=2.36s`) |
| **Subdued** | `getup_policy_subdued_v6.bin` | `C77BEBAEDC97` | **`6/6`** | **`1.48`** (`-29%`) | **`1.00`** (`0.60`) | **`45.6`** (`22.3`, `-47%`) | **`2.10s`** | **`6.5°`** | `4` | `46/50` (`rf=4`) |

Per-pose `qa_med` reduction (`r90` → `calm_v5` → `subdued_v6`):
- `kneel_fwd`: `104.1` → `63.8` → **`25.7`** (`-75%`, `qv=1.19`)
- `left_side`: `74.0` → `58.3` → **`34.9`** (`-53%`, `qv=1.36`)
- `prone`: `83.9` → `43.8` → **`37.8`** (`-55%`, `qv=1.29`)
- `seated_back`: `100.8` → `103.5` → **`52.9`** (`-48%`, `qv=1.48`)
- `right_side`: `63.8` → `52.7` → **`50.0`** (`-22%`, `qv=1.51`)
- `supine`: `84.6` → `71.9` → **`72.1`** (`-15%`, `t_up=2.64s`)

*(Note: `r90`, `calm_v5`, and `subdued_v6` share the identical 160D `GETW` format and can be randomly chosen per fall inside `MuJoCoSimulationCore.cpp` with zero interface breakage to get crisp + calm + ultra-subdued get-up diversity!)*

## 3. Scripts Added
- `phc_motion_sim/train/train_getup_style_gpu.py`, `train_getup_style_v2_gpu.py`, `train_getup_style_v3_gpu.py`, `train_getup_v4_gpu.py`, `train_getup_calm_v5_gpu.py`
- `phc_motion_sim/train/train_walk_sym_r3_gpu.py`, `train_walk_sym_r4_gpu.py`, `train_walk_sym_r5_gpu.py`
- `phc_motion_sim/train/train_specialists_16h_gpu.py`
- `phc_motion_sim/train/eval_master_bundle.py`
- `phc_motion_sim/train/run_16h_master_campaign.py`, `run_phase2_campaign.py`, `run_phase3_campaign.py`, `run_phase4_campaign.py`, `run_phase5_calm_getup.py`, `run_phase6_final_polish.py`
