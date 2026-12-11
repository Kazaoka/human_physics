# プロジェクト仕様書：物理ベース野球シミュレーション（MuJoCo + 強化学習）

## 1. 目的と方針
- 従来の手作業によるC++制御則（PDゲイン・状態遷移の手動調整）から脱却し、**「身体構造・能力値・疲労」を入力条件とする強化学習（PPO）で動きの重みデータを学習させる方式（Contextual / Goal-Conditioned RL）**へ移行する。
- **学習環境（開発PC）**: Windows / 13th Gen Core i5 / NVIDIA RTX 3060 Ti (VRAM 8GB) / Python 3.12 + PyTorch (CUDA) + MuJoCo + Gymnasium + Stable-Baselines3（将来的に MJX GPU 並列へ拡張可能）
- **実行環境（本番・スマホ / PC / WebAssembly）**: C++ (`libmujoco`) + 学習済み重み配列（外部AIフレームワーク不要）。フィールド上 15〜20人（選手・走者・審判）をリアルタイム物理演算で同時稼働。目標総データサイズ：約 3.5〜6.5 MB（7モジュール合計）。

---

## 2. システムアーキテクチャ（完全分業）

### 2.1 学習フェーズ（Python / 開発PCのみ）
1,000人分の選手データ（体格・各部筋力・反応速度・疲労特性）と動的な疲労度（`fatigue_level`）を Observation として与え、単一の共通ポリシーに個体差とバテ方を学習させる。

役割別の **7モジュール** に分割学習し、最終的に C++ ヘッダ (`.h`) / バイナリ (`.bin`) 配列としてエクスポートする：
1. `locomotion`: 基本移動・姿勢制御（構え・ジョグ・帰還）
2. `pitching`: 投手・投球動作
3. `batting`: 打者・打撃動作
4. `catching`: 捕手・キャッチング
5. `fielding`: 内野・外野守備（構え→追跡→捕球→チラ見判断→投球予備動作→投球 or キャンセル）
6. `baserunning`: 走塁・スライディング
7. `umpire`: 審判・リアクション

### 2.2 実行フェーズ（C++ / 実機）
- **上位司令塔（試合状況AI：10〜20 Hz）**:
  連続値コマンドを出力：
  - `target_pos_xy` (2D): 目標移動座標または送球先方向
  - `gaze_dir_xy` (2D): 視線方向（チラ見・打球追跡・塁確認）
  - `throw_intent` (`0.0〜1.0`): 投球意図（0=保持/キャンセル、0.5=予備動作・牽制、1.0=全力送球）
  - `relax_level` (`0.0〜1.0`): リラックス度（0=最大緊張/全力、1=脱力/待機）
- **下位ポリシー（物理制御器：100〜200 Hz）**:
  `mjData`（`qpos`, `qvel`）＋ 反応遅延リングバッファ（選手固有の `reaction_delay_ms`）＋ 選手スペック ＋ 疲労度から MLP 推論で関節トルク（または目標位置オフセット）を算出し、`mj_step` を進める。
- **LOD 制御（20人同時稼働向け）**:
  カメラ距離・ボール距離・プレイ関与度に応じて `LOD0 (Full 200Hz)` / `LOD1 (100Hz)` / `LOD2 (50Hz 簡易制御)` に動的切替。

---

## 3. ディレクトリ構成

```text
baseball_physics_sim/
├── PROJECT_SPEC.md                 # 本設計ドキュメント
├── requirements.txt                # Python学習環境依存パッケージ
├── data/
│   ├── generate_players.py         # 1,000人サンプル選手データ生成スクリプト
│   └── synthetic_players_1000.csv  # 生成された1,000人データ
├── models/
│   ├── base_humanoid.xml           # 選手体格パラメータを注入するベースMJCF骨格
│   └── model_builder.py            # CSV選手パラメータから個別MJCF XMLを動的生成
├── train/
│   ├── env_fielding_transition.py  # 守備・捕球→チラ見→投球/キャンセル学習環境
│   ├── train_ppo.py                # PPO学習スクリプト（CPU並列 / 将来MJX対応）
│   └── export_weights.py           # PyTorch/SB3重みをC++配列(.h / .bin)へ書き出し
└── runtime_cpp/
    ├── policy_inference.h          # 外部依存なしの純粋C++ MLP推論器（FP32 / INT8対応）
    ├── sim_manager.cpp             # 20人同時mjData管理・マルチスレッド更新・LOD制御
    └── CMakeLists.txt              # C++ランタイムビルド設定（libmujocoリンク/スタンドアロンテスト両対応）
```

---

## 4. 骨格・制御・データサイズ設計（Phase 1 基準）

### 4.1 ベースヒューマノイド骨格 (`base_humanoid.xml`)
- **ルート自由度**: `freejoint`（位置 3 + クォータニオン 4 = 7 `qpos` / 6 `qvel`）
- **関節自由度（21 関節 / 21 アクチュエータ）**:
  - 体幹（3 DOF）: `abdomen_z`（回旋）, `abdomen_y`（前傾/後屈）, `abdomen_x`（側屈）
  - 頭部（2 DOF）: `neck_yaw`（チラ見・視線左右）, `neck_pitch`（上下）
  - 右腕・投球腕（4 DOF）: `r_shoulder_y`, `r_shoulder_x`, `r_shoulder_z`, `r_elbow`
  - 左腕・グラブ腕（4 DOF）: `l_shoulder_y`, `l_shoulder_x`, `l_shoulder_z`, `l_elbow`
  - 右脚（4 DOF）: `r_hip_y`, `r_hip_x`, `r_knee`, `r_ankle_y`
  - 左脚（4 DOF）: `l_hip_y`, `l_hip_x`, `l_knee`, `l_ankle_y`
- **体格パラメータ注入**:
  身長（`height_m`）、体重（`weight_kg`）、リーチ比（`arm_length_ratio`）、脚長比（`leg_length_ratio`）、肩幅比（`shoulder_width_ratio`）、各部位筋力係数（`arm_strength`, `core_strength`, `leg_strength`）から各リンク長・半径・質量・アクチュエータ `gear`（最大トルク）を自動スケール。

### 4.2 MLP ネットワーク規模とサイズ見積もり
- 入力（Observation）: 約 `84` 次元
  - 固有感覚: ルート姿勢/速度（10）、関節角度/角速度（42）
  - 上位コマンド（反応遅延適用後）: ボール相対位置/速度（6）、ターゲット座標（2）、視線方向（2）、`throw_intent`（1）、`relax_level`（1）、保持状態フラグ（1）
  - 選手スペック & 疲労条件（19）: 体格・筋力・反応速度・疲労特性・現在疲労度・前回行動など
- 隠れ層: `256 -> 256`（Tanh または SiLU）
- 出力（Action）: `21` 次元（各関節の正規化トルク指令 `[-1, 1]`）
- **パラメータ数（1モジュールあたり）**:
  `84×256 + 256 + 256×256 + 256 + 256×21 + 21 = 92,949` パラメータ
  - FP32: 約 `372 KB` / モジュール → 7モジュール合計 **約 2.6 MB**
  - FP16 / INT8 量子化時: 7モジュール合計 **約 0.7〜1.3 MB**（目標 3.5〜6.5 MB の範囲内に余裕をもって収まる）

---

## 5. 実装・学習の到達状況（v5: 32-DOF / 39-Act / 115-Obs ＋ 5フレーム時系列 AMP ＋ 足底パッド ＋ 遷移学習、2026-12-09 時点）

### 5.1 v5 アーキテクチャ（人間・プロアスリート水準への到達）
1. **32-DOF 運動連鎖骨格＋足底軟部組織パッド＋物理バット慣性**（[base_humanoid.xml](models/base_humanoid.xml) / [model_builder.py](models/model_builder.py)）:
   - **2段背骨（腰椎 `abdomen` ＋ 胸椎 `chest`）** による X-Factor 捻転差、**左右手首（`r_wrist_y`, `l_wrist_y`）**、つま先 MTP 関節、股関節回旋、視覚的目＆キャップ。
   - 足底・つま先へ生理的な足底パッド粘弾性（`solref="0.022 0.88"`, `solimp="0.86 0.95 0.006"`）を実装。
   - 打撃モジュールでは `r_hand` へ **0.88kg・0.84m の物理メープルバット慣性** を装着。
2. **CMU 46クリップ＋5フレーム時系列 AMP（0.16秒窓・175次元）**（[download_cmu_mocap.py](data/download_cmu_mocap.py) / [retarget_mocap.py](data/retarget_mocap.py) / [train_fast_ppo.py](train/train_fast_ppo.py)）:
   - CMU Graphics Lab Mocap DB より歩行・ジョグ・スプリント・90°カット・急停止・ジャンプ着地・野球投球・野球打撃の **46クリップ** を取得・リターゲティング（`amp_locomotion`: 8,532窓、`amp_fielding`: 11,087窓、`amp_baserunning`: 2,024窓 等）。
   - GPU 上の 5フレーム時系列 Discriminator（`[p_{t-16}, p_{t-12}, p_{t-8}, p_{t-4}, p_t]`、LSGAN＋R1 GP=15.0）でリズム・タメ・運動連鎖を学習（**本番 C++ ランタイム負荷ゼロ**）。
3. **APA（+0.35s 先読み）＋二関節筋＋可変インピーダンス＋Hill MTG＋クロスモジュール遷移**（[fast_vec_env.cpp](runtime_cpp/fast_vec_env.cpp) / [sim_manager.cpp](runtime_cpp/sim_manager.cpp)）:
   - 7部位の動的筋剛性トーン（`0.50x〜1.48x`、非対称活性化 `15ms/45ms`）、ハムストリングス＆腓腹筋の二関節筋結合、Hill 力‐速度曲線（伸張性 `1.35x` 衝撃吸収）、空中予期着地（つま先底屈準備）を実装。
   - **捕手専用ロー・スクワット基準姿勢（`kCatcherQpos`）**、**走塁 30% 走行開始＋ベース回り内傾バンク**、**守備 30% 移動中スタート遷移** を導入。

### 5.2 学習済み v5 全7モジュール決定論的ベンチマーク（64選手平均・探索ノイズなし）
| モジュール | 決定論的ベンチマーク（64選手・探索ノイズなし） | C++ バイナリ (`BPP1`) |
|---|---|---:|
| 1. `locomotion`（歩行・静止・カット・着地） | 10選手×3条件（疲労0.1/0.7/25cmドロップ着地）**30/30（100%）完走**、`vel_err=0.165〜0.194m/s`、**頭ブレ `3.1〜4.1°`**、**左右対称性 `94.4〜95.3%`**、X-Factor `10.7〜17.8°` | `413.1 KB` |
| 2. `baserunning`（走塁スプリント・ベース回り） | **`no_fall=89.3%`**（v4: 76.4%→89.3%）, `surv=4.71s/5.00s`, `rew=1062.3`（30%走行開始含む） | `413.1 KB` |
| 3. `fielding`（内外野守備：移動中開始→捕球→送球） | **`catch=76.1%`**（30%移動中開始含む；標準 `view_demo.bat` 環境では **Fresh 捕球100.0%・送球70.0% / Fatigued 捕球90.0%**） | `413.1 KB` |
| 4. `pitching`（投手：X-Factor・手首・5フレームAMP） | **`pitch=100.0%`**, **`no_fall=96.9%`**, `surv=2.39s/2.40s`, `rew=876.6` | `413.1 KB` |
| 5. `batting`（打者：0.88kg物理バット・5フレームAMP） | **`hit=93.0%`**, **`no_fall=96.1%`**, `surv=2.20s/2.20s`, `rew=656.9` | `413.1 KB` |
| 6. `catching`（捕手：専用ロー・スクワット捕球→送球） | **`catch=97.7%`**, **`no_fall=82.0%`**（v4: 38.3%→82.0%）, `surv=2.36s/2.40s`, `rew=468.1` | `413.1 KB` |
| 7. `umpire`（審判：構え・視線・判定） | **`no_fall=92.2%`**, **`pose_err=0.87`**（歴代最高精度）, `surv=4.87s/5.00s`, `rew=1403.9` | `413.1 KB` |

- **全 7 モジュール合計サイズ**: **`2.824 MB`（`2,891.5 KB`）**（目標 `3.5〜6.5 MB` 以内）
- **C++ 実物理ランタイム実測**（[sim_manager.cpp](runtime_cpp/sim_manager.cpp)、MSVC `/O2 /W4 /arch:AVX2` **警告ゼロ**）:
  - 全 7 モジュール `.bin`（v5: `115-Obs / 39-Act`）同時ロード・ビット一致 (`max_abs_diff = 0.000000`)
  - **`mujoco.dll` 実物理 `mj_step` ＋ 7モジュール v5 推論 ＋ 二関節筋 ＋ 可変インピーダンス ＋ Hill F-V ＋ APA ＋ LOD（20人同時 × 1,000フレーム = 10秒）**: **`370.0 ms`（`0.370 ms / frame` — 100Hz リアルタイムの 27.03 倍速！）**
  - 20人全員の物理状態が有限・発散ゼロを検証済み

### 5.3 全7モジュール 3D ビューワー確認用ランチャー（ユーザー手動起動用）
- [view_locomotion.bat](view_locomotion.bat): 基本移動・鋭角カット・X-Factor・つま先確認
- [view_demo.bat](view_demo.bat): 守備遷移（弾道捕球→チラ見→送球／キャンセル）
- [view_pitching.bat](view_pitching.bat): 投手（2段背骨 X-Factor＋手首スナップ＋CMU 投球 AMP）
- [view_batting.bat](view_batting.bat): 打者（0.88kg 物理バット＋CMU 打撃 AMP）
- [view_catching.bat](view_catching.bat): 捕手（専用ロー・スクワット＋捕球→送球）
- [view_baserunning.bat](view_baserunning.bat): 走塁（全力スプリント＋ベース回り内傾バンク）
- [view_umpire.bat](view_umpire.bat): 審判（構え・視線追従・ストライク／アウト／セーフコール）

---

## 6. v6 → v7 → v8 → v9 進化の到達状況（全方向アジリティ・フルプレイ多様化・ソフト着地、2026-12-10 時点）

### 6.1 主な物理・学習アーキテクチャ強化（v6〜v9）
1. **ソフト着地コンプライアンス＆足滑り防止（Anti-Foot-Skating）**:
   - 接地足（`z < 0.018 m`）の水平スリップ速度ペナルティ（`0.08 * slip_sq`）と着地衝撃ピーク抑制（`0.35*dvz^2 + 0.90*max(0, dvz-0.12)^2`）、空中での足首底屈・筋剛性緩和（フィードフォワード予期着地）を導入。
   - 7部位筋剛性トーン範囲を **`[0.42..1.54]`**（`0.98 + 0.56 * raw_s`）へ最適化し、静止→歩出の膝折れを防ぎつつ **平地着地衝撃 `1.5g〜2.6g`（平均 `1.9g`）** を達成。
2. **全方向アスリート移動（v7 Omnidirectional Athletics）**:
   - 前進（歩行/ジョグ/ラン）・鋭角カットに加え、**横シャッフル（内野守備/リードオフ）**・**バックペダル（外野後退）**・**コマンド方向ストライド投影** を導入。40試行バイオメカニクス評価（平地 Fresh / 平地 Fatigued / 25cm ドロップ着地 / 全方向アジリティ `Run→Backpedal→L/R Shuffle→Stop`）を整備。
3. **野球フルプレイ多様化＆運動連鎖強化（v8〜v9）**:
   - **守備 (`fielding`)**: 35% 低ゴロ（`z ∈ [0.24, 0.56] m`）・40% ライナー・25% 高フライ（`z ∈ [1.18, 1.50] m`）＋ 40% 全方向移動中スタート ＋ 送球時体幹・肩の運動連鎖フォロー報酬。
   - **投球 (`pitching`)**: ステップ脚接地時のフロントレッグ・ブレース報酬 ＋ 腰椎/胸椎 X-Factor 捻転差強化。
   - **打撃 (`batting`)**: MLB 準拠の拡張ストライクゾーン（`y ∈ ±0.24 m`, `z ∈ [0.66, 1.20] m`）＋ 手首スナップ加算 ＋ 接触報酬・フォロー報酬の最適化（バットホバー問題の解消）。
   - **捕手 (`catching`)**: 75% ストライクゾーンフレーミング ＋ 25% 低ワンバウンド/ダート投球ブロッキング（動的ロー・クラウチ対応）。
   - **走塁 (`baserunning`)**: リードオフ横シャッフル ＋ 全力スプリント ＋ ベース回り内傾カーブ ＋ 塁前急減速ストップ（`+0.50 s` APA 先読み）。

### 6.2 最終チャンピオン全 7 モジュール決定論的ベンチマーク（64選手・探索ノイズなし）
| モジュール | 採用チャンピオン | 決定論的ベンチマーク（64選手・探索ノイズなし） | C++ バイナリ (`BPP1`) |
|---|---|---|---:|
| 1. `locomotion` | `v7_omni` | **40試行バイオメカニクス 38/40（95.0%）完走**（Fresh 平地 **10/10** `peakG 1.5〜2.6g`, Fatigued **9/10**, 25cmドロップ着地 **10/10**, 全方向アジリティ **9/10**、`sym 93.7〜99.9%`） | `413.1 KB` |
| 2. `baserunning` | `v9` | **`rew=1257.0`**（v5: 1062.3→1257.0）, `vel_err=0.86`, `no_fall=76.6%`（リードオフ・ベース回りカーブ・急停止含む） | `413.1 KB` |
| 3. `fielding` | `v8.1` | **`catch=93.2%`**（v5: 76.1%→93.2%）, **`throw=63.7%`**（非キャンセル送球の **98.0%** 完了；ゴロ/ライナー/フライ＋40%移動開始；`eval_visualize.py` で **Fresh 100% / Fatigued 100% 捕球**） | `413.1 KB` |
| 4. `pitching` | `v8.1` | **`pitch=100.0%`**, **`no_fall=96.1%`**, **`rew=1103.3`**（v5: 876.6→1103.3；フロントレッグ・ブレース＋X-Factor） | `413.1 KB` |
| 5. `batting` | `v8.2` | **`hit=98.4%`**（v5: 93.0%→98.4%）, **`no_fall=99.2%`**, `surv=2.20s/2.20s`, **`rew=1007.4`**（0.88kg物理バット・拡張ストライクゾーン全域） | `413.1 KB` |
| 6. `catching` | `v9` | **`catch=96.1%`**, **`no_fall=96.9%`**（v5: 82.0%→96.9%）, `surv=2.39s/2.40s`（25% 低ダート投球ブロッキング含む） | `413.1 KB` |
| 7. `umpire` | `v8` | **`no_fall=99.2%`**（v5: 92.2%→99.2%）, `surv=4.99s/5.00s`, **`rew=1666.4`** | `413.1 KB` |

- **全 7 モジュール合計サイズ**: **`2.824 MB`（`2,891.5 KB`）**（目標 `3.5〜6.5 MB` 以内）
- **C++17 実物理ランタイム最終検証**（[sim_manager.cpp](runtime_cpp/sim_manager.cpp)、MSVC `/O2 /EHsc /std:c++17 /arch:AVX2 /W4` **警告ゼロ**）:
  - `Loaded 7/7 BPP1 modules | Total size: 2.824 MB (2891.492 KB)`
  - `Header vs .bin max_abs_diff: 0.000000`
  - **20人同時 MuJoCo 実物理 × 1,000フレーム（10秒）**: **`347.298 ms`（`0.347 ms / frame` — 100Hz リアルタイムの 28.79 倍速！）**
  - 全 20 エージェント有限・発散ゼロ検証済み、全 5 `eval_showcase.py` ヘッドレス検証 **5/5**、`eval_visualize.py` 守備ヘッドレス検証 **Fresh 100% / Fatigued 100%** 確認済み。

---

## 7. v10 → v11 最新研究導入と到達状況（非対称 Actor-Critic・CMU #83/#143・Net2WiderNet `384×256`、2026-12-10 最終版）

### 7.1 調査・厳選して取り入れた最新技術＆データ
1. **CMU Mocap 追加11クリップ（計 57 クリップ・失敗ゼロ）**（[download_cmu_mocap.py](data/download_cmu_mocap.py) / [retarget_mocap.py](data/retarget_mocap.py)）:
   - **Subject `#83`（左右サイドステップ `83_01/03/19/20`）**、**Subject `#143`（Run / Run-to-Stop / Start-to-Run / Figure-8 カーブ走 `143_01..04`）**、**Subject `#124_13`（アンダースロー速球）** を追加取得。
   - 5フレーム時系列 AMP データセットを拡充：`amp_locomotion` `10,752` 窓（+26%）、`amp_baserunning` `3,319` 窓（+64%）、`amp_fielding` `13,307` 窓（+20%）。
2. **非対称 Actor-Critic（AAC: 24次元特権物理 Critic）**（[fast_vec_env.cpp](runtime_cpp/fast_vec_env.cpp) / [train_fast_ppo.py](train/train_fast_ppo.py)）:
   - 学習時のみ GPU 上の `384×384` LayerNorm+SiLU Critic へ「遅延ゼロの真値コマンド(14)・足/つま先接地高さ＆接触フラグ(6)・重心角運動量(3)・次コマンド/着地カウントダウン(1)」の **24次元特権状態** を入力（**本番 C++ `.bin` のサイズ・推論負荷ゼロ**）。
   - CPU ロールアウトから Critic 推論を分離したことで学習スループットが **`76k〜85k fps`** へさらに高速化。
3. **Froude 速度適応型連続歩行位相（Continuous Gait Phase）＆ 重心角運動量（CAM）正則化**:
   - 固定周期クロックを廃止し、指令速度に応じた連続位相積分 `freq(v) = 1.10 + 0.30·clamp(v, 0, 3.5) Hz` へ移行（加減速時の位相ジャンプを解消）。
   - 上半身（腕）と下半身（脚）のヨー角運動量バランスを正則化し、切り返し・シャッフル時の自然な腕振りと体幹安定化を促進。
4. **関数保存型ネットワーク拡張（Net2WiderNet `256×256 → 384×256`）**:
   - 容量飽和を起こしていた主要3モジュール（`locomotion`, `baserunning`, `fielding`）の Actor 第1層を `384` 次元へ関数保存拡張（`599.1 KB` / モジュール）。`BPP1` ヘッダの動的次元読み込みにより `policy_inference.h` / `sim_manager.cpp` は無変更で混在稼働。

### 7.2 v11 最終チャンピオン全 7 モジュール決定論的ベンチマーク（64選手・探索ノイズなし）
| モジュール | 構成・採用版 | 決定論的ベンチマーク（64選手・探索ノイズなし） | C++ バイナリ (`BPP1`) |
|---|---|---|---:|
| 1. `locomotion` | `384×256` `v11_384` | **64選手全方向 `no_fall=80.8%`**（`surv=4.64s/5.00s`、`rew=1487.1`）、40試行バイオメカニクス **Fresh 10/10** (`vel_err 0.15m/s`, `jit 0.049`)・**25cmドロップ 9/10** (`peakG 11.1〜13.5g`)・全方向アジリティ **7/10** | `599.1 KB` |
| 2. `baserunning` | `384×256` `v11_384` | **`rew=1159.2`**、`vel_err=0.88`、`no_fall=71.9%`（連続速度適応位相＋Figure-8 カーブ走＋リードオフ＋急停止） | `599.1 KB` |
| 3. `fielding` | `384×256` `v11_384` | **歴代最高 `catch=94.3%`**、`throw=63.2%`（非キャンセル送球の **97.2%**；[eval_visualize.py](train/eval_visualize.py) で **Fresh 100% (`rew=1402.7`) / Fatigued 100% (`rew=1505.5`)**） | `599.1 KB` |
| 4. `pitching` | `256×256` `v10_1` | **`pitch=100.0%`**, **`no_fall=96.1%`**, `surv=2.38s/2.40s`, `rew=1085.3`（AAC＋フロントレッグ・ブレース＋X-Factor） | `413.1 KB` |
| 5. `batting` | `256×256` `v8.2` | **`hit=98.4%`**, **`no_fall=99.2%`**, `surv=2.20s/2.20s`, **`rew=1007.4`**（0.88kg物理バット・拡張ゾーン全域） | `413.1 KB` |
| 6. `catching` | `256×256` `v9` | **`catch=96.1%`**, **`no_fall=96.9%`**, `surv=2.39s/2.40s`（25% 低ダート投球ブロッキング含む） | `413.1 KB` |
| 7. `umpire` | `256×256` `v8` | **`no_fall=99.2%`**, `surv=4.99s/5.00s`, **`rew=1666.4`** | `413.1 KB` |

- **全 7 モジュール合計サイズ**: **`3.369 MB`（`3,449.5 KB`）**（目標 `3.5〜6.5 MB` 以内）
- **純粋 C++17 実物理ランタイム最終検証**（[sim_manager.cpp](runtime_cpp/sim_manager.cpp)、MSVC `/O2 /EHsc /std:c++17 /arch:AVX2 /W4` **警告ゼロ**）:
  - `Loaded 7/7 BPP1 modules | Total size: 3.369 MB (3449.492 KB)`、`Header vs .bin max_abs_diff: 0.000000`
  - **20人同時 MuJoCo 実物理 × 1,000フレーム（10秒）**: **`418.156 ms`（`0.418 ms / frame` — 100Hz リアルタイムの 23.92 倍速！）**、全 20 エージェント有限・発散ゼロ検証済み。
  - 全 5 種目ヘッドレスショーケース **5/5**、`eval_visualize.py` 守備 **Fresh 100% / Fatigued 100%** 確認済み。
