# PHC Motion Sim & PHYSHUMAN — 引き継ぎドキュメント（PHC_HANDOVER.md）

最終更新: **2026-12-23** / **`PHYSHUMAN v2.2.0` (`versionCode=44`) 省電力・発熱低減最適化 Pixel 9a 実機検証＆公開済み**

---

## 1. 最重要ルール・不変条件
1. **100%純粋物理シミュレーション**: 評価時外力 `0.0 N`、アニメーションデータ再生禁止（MuJoCo 4.1.0 + GPU Warp 1.20.1 / RTX 3060 Ti）。Android 実機も `libmujoco` の物理演算＋ニューラル推論（`GETW` / `AMPW`）のみで駆動。
2. **作業スコープ**: 親ディレクトリの C++ シミュレータ（`src/`, `tests/`, `web/`, `CMakeLists.txt`）には触らない。対象は `phc_motion_sim/`, `android_demo/`, `.gitignore`, `docs/{TRAINING_PLAYBOOK_LESSONS,PHC_HANDOVER,BIOMECHANICS_REFERENCES,DEVELOPMENT_HISTORY,AUTONOMOUS_RUN_LOG}.md`。
3. **Python環境**: `d:\human_physics\baseball_physics_sim\.venv\Scripts\python.exe`
4. **`--viewer` 起動禁止**: エージェントから `--viewer` 付きコマンドを実行するとチャットが停止するため厳禁。評価はすべてヘッドレス実行で行う。
5. **過去の失敗・評価死角を先に確認する**: 学習・報酬変更・ゲート修正の前に必ず **[`docs/TRAINING_PLAYBOOK_LESSONS.md`](./TRAINING_PLAYBOOK_LESSONS.md)**（逆引きプレイブック）と [`docs/BIOMECHANICS_REFERENCES.md`](./BIOMECHANICS_REFERENCES.md) を参照する。

---

## 2. 現行リリース状態（`PHYSHUMAN v2.2.0`）

- **公開 APK**: `d:\human_physics\android_demo\dist\web\app\physhuman\PHYSHUMAN.apk`（`18,295,661 bytes`, `17.45 MB`, `versionCode=44`, `minSdk=29`, `targetSdk=35`, Release ARM64-v8a, `-O3 -flto=thin -fno-math-errno`, v3 署名 OK, `zipalign -c -P 16 4` OK, `resources.arsc` `ZIP_STORED`, `MISSING_VS_V210=NONE`）
- **公開 HTML**: `d:\human_physics\android_demo\dist\web\app\physhuman\index.html`
- **XREA 配備先**: `s601.xrea.com` `/public_html/app/physhuman/`
- **実機テスト状態（Pixel 9a `5B041JEBF23789`）**: 6体 `RUN` 2分連続運転でも **60.0 FPS** 安定、**BIG `77→48℃` / MID `77→47℃` / LITTLE `65→47℃` / G3D `59→46℃` / soc_therm `46.8→38.9℃`**（CPUクロックも `0.70–1.22 GHz` 帯へ低下）。`[-]` / `[+]` / ボール3発でのスリープ⇄起床（`nv_awake: 117/195/234/252`）・`XRAY`・画質完全維持を確認済み。
- **v2.2.0 主な最適化（動作・画質不変）**:
  - **MuJoCo 4.1.0 原生アイランドスリープ**: `<flag sleep='enable'/>` + `sleep='init'` + `WakeTree` / `SleepTree` / `SyncSleepArrays()`。待機個体・ボールを `mj_forward` / `mj_kinematics` 後に1ツリー自己サイクル睡眠させ、実計算 DOF を `1536 → 117（3体）/ 234（6体）` へ削減。
  - **CPU/推論最適化**: `MlpPolicy.cpp` に4行ブロック NEON GEMV（入力 `x` 共有で L1/L2 読込 1/4）＋高精度 NEON `FastExpNeon` / `SiLUNeon`、`CMakeLists.txt` に `-flto=thin -fno-math-errno`、`main.cpp` 外周ループ `120Hz → 60Hz`（物理 `200Hz` / 方策 `50Hz` 不変）＋ゼロコピー `PublishSwap`/`TakeLatest`＋不変 `gravity`/`lockedAgentId` のロック回避。
  - **GPU 最適化**: `kShadowSize 2048 → 1024`（`ortho [-4.5, 4.5]` で同一 `8.79mm/texel`）、4タップ bilinear ハードウェア PCF（`pbr_skin.frag`/`pbr_xray.frag`）、`pow` 乗算展開、1/4 解像度 Bloom ＋ 5タップバイリニアガウシアン（`post_blur.frag`）、PBR 3アトラスへの 3段ハードウェアミップマップ（`1024→512→256`、`VulkanContext::CreateImage`）、死滅時 `ParticleSystem` compute/barrier/draw スキップ。
- **v2.1.0 主な変更点（継承・本格 PBR マテリアル化）**:
  - `assets/models/human_normal.bin`（`HPT1` `1024×1024 UNORM` OpenGL tangent-space）：服 4K 実法線（`male_casualsuit02_normal.png`, gain `1.15`）＋ 髪 2K 実法線（`short02_normal.png`）＋ 靴 Sobel マイクロ法線（`strength=2.6`）＋ 肌ハイパス微細法線（`strength=1.4`）＋ 瞳/眉フラット。
  - `assets/models/human_orm.bin`（`HPT1` `1024×1024 UNORM`, `R=AO / G=Roughness / B=Metallic`）：服 2K 実 AO（`0.30 + 0.70*ao`）＋ 質感別 Roughness（瞳 `0.06`, 唇 `0.30`, ロゴ/革靴 `0.40–0.44`, 肌 `0.44–0.58`, 髪 `0.48–0.70`, 布/デニム `0.76–0.92`）。
  - `VulkanRenderer.{h,cpp}` に `uploadTex` 共通化・`binding=5`（`normalAtlas`）・`binding=6`（`ormAtlas`）追加、`poolSizes` `20 -> 24`。
  - `pbr_skin.frag` に `dFdx/dFdy` タンジェント空間法線摂動（`mapN.y = -mapN.y` で top-left UV 整合）＋ `orm` 読み込み＋ AO 連動アンビエント＆Roughness 連動 IBL 近似を実装。
- **v2.0.0 主な変更点（継承）**:
  - **MPFB2 / MakeHuman（CC0）リアル人体モデル統合**:
    - 編集用 `.blend`: `android_demo/tools/mpfb_human_base.blend`（Blender 5.2 LTS / MPFB 2.0.18、`game_engine` リグ、`feet_on_ground=False`）
    - エクスポータ: `android_demo/tools/export_mpfb_human.py`（Blender `from_pydata` でシェイプキー除外後に `DECIMATE`、全パーツ最大辺 `<=0.107m` 断言、`hair`/`eyebrows` のアルファ保持）
    - バイナリ形式: `assets/models/human_mesh.bin`（`HPM1`、`976,156 B`、84B `SkinnedVertex` w/ UV、`invBind[16]`）、`assets/models/human_atlas.bin`（`HPT1`、`4,194,316 B`、`1024×1024 RGBA8` SRGB、シャツ部のみ無彩色化して6色ティント対応）
    - シェーダー: `pbr_skin.{vert,frag}` に `location=6 inUV`、`binding=4 sampler2D albedoAtlas`、および `if (texSample.a < 0.35) discard;`（前髪・眉毛の自然な透過切り抜き）を追加。
    - ライセンス表記: `THIRD_PARTY_NOTICES.txt` および公開 HTML に MakeHuman / MPFB2 CC0 1.0 を追記。
  - **水平面基準 `TILT` 重力修正**: `SensorHandler` 初期値を `{0, 0, -9.81}` に変更し、`VulkanContext::CurrentTransform()` と `main.cpp` の `devToScreen` で `ROTATE_90/180/270` とカメラ Yaw を正しく合成。画面上向き水平置きで真下重力 `(0, -9.81, 0)` となるよう修正（背面タップ衝撃ベクトルも同一変換を適用）。
- **v1.9.0 主な変更点（継承）**:
  - カメラ注視点を固定 `(0, 0.85, 0)` から「選択個体（未選択時は全員重心）」へ滑らかに追従＋自律移動範囲を縮小（`wander r<=1.75m`, `fence r>2.25m`, `tap<=2.50m`）
  - 回転アスペクト比修正（`VulkanContext::SwapchainNeedsRecreate` 毎フレーム監視＋`IDENTITY` preTransform 下の `win` vs `curExt` 向き不一致検知＋`OUT_OF_DATE` 再生成）
  - スリープ/復帰修正（`simPaused` + `simResumeReset` + 50 ms Catch-up 上限、`InputHandler::ResetTouches`、`SensorHandler::OnResume` 状態リセット＆滞留イベント破棄＋600 ms スパイク抑止）
  - `GATH` 全員中央集合ボタン（32体まで同心リング配置へ移動/走行）
  - `RUN` 走行モードトグル＋`run_policy.bin`（`amp_pro_v10`, MD5 `68E8834409B0`, 6/6体型円周走行確認済み）
  - スタック起き上がり自動切替（4秒未起立で `calm_v5 → crisp_r90 → subdued_v6` と `yawShift +90°/+180°/-90°` へ切替＋モーター緩和）
  - 6種の体型アーキタイプ（`h=0.88–1.10, w=0.88–1.18, 42–90 kg`、`MuJoCo` 実ジオメトリ/質量/慣性/減衰/筋力＋GPUスキニング＋シャツ色＋高さ正規化観測）
  - ボール同時上限 `12 → 48`（`life=10s`＋上限時LRUリサイクル）

### アクティブポリシー一覧（`android_demo/app/src/main/assets/policies/`）
元バンドル: `d:\human_physics\phc_motion_sim\train\checkpoints\MASTER_16H_FINAL_BUNDLE\`（最終レポート: [`MASTER_16H_FINAL_REPORT.md`](../phc_motion_sim/train/checkpoints/MASTER_16H_FINAL_REPORT.md)）

| ファイル | 由来モデル | MD5（先頭12桁） | 役割・主な verified 指標（vs `v1.7.2`） |
|---|---|---|---|
| `amp_policy.bin` | `walk_r6` | `811CB6F1805B` | 歩行 0.0–1.85 m/s。`StepLenAsym 19.9%→1.9%`, `StepTimeAsym 26.4%→0.7%`, `HS R/L 10.4/31.1°→5.4/4.8° (diff 0.6°)`, `EqRMSE 0.0562→0.0286`, `HeadYaw 4.3/9.4°`, `PelvZAsym 9.4→0.1mm`, `SpineYaw 3.96→0.47°`, `LegCycRMSE 9.21→1.53°`, `FootPitchCyc 26.24→1.86°`, `FVexc p99 1.09×→0.97×`, `qacc 114.6→97.3`, `CoT 16.02→15.16` |
| `run_policy.bin` | `amp_pro_v10` | `68E8834409B0` | `RUN` 連続周回・スプリント専用。6/6 体型（42–90 kg）円周走行 `OK`（`mean_v=2.26 m/s`）、`roll3.0`: `v=2.95, slA=4.0%, stA=2.7%, HeadYaw=3.2°`, `ramp2.8`: `OK (2.84 m/s)` |
| `impact_policy.bin` | `impact_r8` | `C7A24202095D` | 被弾・強衝撃回復。`24/24` 生存、`fh_arch 2.06→0.02s`, `ws_tp +15.1→+13.4°`, `ws_dist 1.10→0.76m`, `ws_stop 1.36→0.92s`, `rh_stop 0.80→0.64s`, `end_h=0.00` |
| `recovery_policy.bin` | `recovery_r3` | `6D773E72DA70` | 起立後足寄せ・360°バランス。`24/24 exits`, kicks `25/32→32/32`, `settle_med 1.18→0.26s`, `end_ch 11.1→1.3°` |
| `stop_policy.bin` | `stop_r3` | `DA00AA43923B` | 歩行停止・軽押耐性。nudges `8/16→16/16`, `ws_dist 0.95→0.53m`, `ws_end_h 0.05→0.00`, `ws_stop 1.32→0.94s`, `ws_tp=+9.8°` |
| `getup_policy.bin` | `calm_v5`（**既定 45%**） | `5E0E9A23A39D` | 160D `GETW`。`6/6, 144/144, qv_med=1.92, vz95=1.03, qa_med=65.7 (-23%), split=6.0°, br=2, fsm50=50/50 (rf=0, A=2.36s)` |
| `getup_policy_crisp.bin` | `crisp_r90`（**25%**） | `E58DAC230BA1` | 160D `GETW`。`5/6 (6/6@9s), 144/144, qv_med=2.07, vz95=1.21, qa_med=85.2, split=50.0°, br=2, fsm50=50/50 (rf=0, A=0.30s)` |
| `getup_policy_subdued.bin` | `subdued_v6`（**30%**） | `C77BEBAEDC97` | 160D `GETW`。`6/6, 144/144, qv_med=1.48 (-29%), vz95=1.00, qa_med=45.6 (-47%, p10 22.3 vs CMU 21.7), split=6.5°, br=4, fsm50=46/50 (rf=4)` |

- **3バリアント起き上がり切替（`MuJoCoSimulationCore.cpp`）**: 転倒ごとに `45% calm_v5 / 25% crisp_r90 / 30% subdued_v6` を選択。連続再転倒（`getupRetryCount >= 1`）時は自動で `50/50 calm_v5 / crisp_r90` へフォールバック。
- **退避バックアップ**: `v1.7.2` 等は `*_bak.bin` として保存（APK 梱包対象外）。`idle_policy.bin`（`371096480E0B`）は未使用レガシー。
- **物理設定不変条件**: `MuJoCoSimulationCore.cpp:303` の `<geom name='floor' type='plane' ... priority='1' friction='1.0 0.01 0.001'/>` は ICE 低摩擦（`0.05`）を有効化するため必須。

### 50試行 FSM 結合ベンチマーク結果（`eval_master_bundle.py`）
| バンドル | Total | Suite A（24 Get-Ups） | Suite B（10 Stand/Drift） | Suite D（16 360° Kicks） |
|---|---:|---|---|---|
| Baseline `v1.7.2` | `40/50 (rf=12)` | `16/24 (rf=10, pp=0, st=2.58s)` | `8/10 (rf=2)` | `16/16 (rf=0, pp=24, st=1.27s)` |
| Final + `crisp_r90` | **`50/50 (rf=0)`** | **`24/24 (rf=0, pp=0, st=0.30s)`** | **`10/10 (rf=0)`** | **`16/16 (rf=0, pp=22, st=1.11s)`** |
| Final + `calm_v5` (既定) | **`50/50 (rf=0)`** | **`24/24 (rf=0, pp=4, st=2.36s)`** | **`10/10 (rf=0)`** | **`16/16 (rf=0, pp=22, st=1.11s)`** |
| Final + `subdued_v6` | `46/50 (rf=4)` | `20/24 (rf=4, pp=16, st=3.68s)` | **`10/10 (rf=0)`** | **`16/16 (rf=0, pp=22, st=1.11s)`** |

---

## 3. コマンド早見表
```powershell
# 5ポリシー結合評価（50試行 FSM + 各種単体ベンチ）
d:\human_physics\baseball_physics_sim\.venv\Scripts\python.exe d:\human_physics\phc_motion_sim\train\eval_master_bundle.py `
  --mode eval-bundle `
  --getup d:\human_physics\android_demo\app\src\main\assets\policies\getup_policy.bin `
  --amp d:\human_physics\android_demo\app\src\main\assets\policies\amp_policy.bin `
  --recovery d:\human_physics\android_demo\app\src\main\assets\policies\recovery_policy.bin `
  --impact d:\human_physics\android_demo\app\src\main\assets\policies\impact_policy.bin `
  --stop d:\human_physics\android_demo\app\src\main\assets\policies\stop_policy.bin `
  --out d:\human_physics\phc_motion_sim\train\checkpoints\tmp_eval.json

# 歩行・ジョグ・走行のゼロ死角バイオメカニクス監査（ヘッドレス）
d:\human_physics\baseball_physics_sim\.venv\Scripts\python.exe d:\human_physics\phc_motion_sim\train\audit_biomechanics.py `
  --amp d:\human_physics\android_demo\app\src\main\assets\policies\amp_policy.bin

# 起き上がりの X-Ray & 視覚姿勢監査（ヘッドレス）
d:\human_physics\baseball_physics_sim\.venv\Scripts\python.exe d:\human_physics\phc_motion_sim\train\audit_getup_biomechanics.py `
  --bin d:\human_physics\android_demo\app\src\main\assets\policies\getup_policy.bin

# 既存 CPU+GPU 自律学習ループ計画確認（学習は開始しない）
d:\human_physics\baseball_physics_sim\.venv\Scripts\python.exe d:\human_physics\phc_motion_sim\train\run_local_autonomous_loop.py --dry-run
```

---

## 4. 次期優先タスク
1. **`subdued_v6` と `recovery` の完全結合（`46/50 → 50/50`）** または `obs[155:157]` 1モデル統合への再挑戦（詳細は [`TRAINING_PLAYBOOK_LESSONS.md`](./TRAINING_PLAYBOOK_LESSONS.md) §6）。
2. **`run_policy.bin` の膝屈曲改善**: 現行 `amp_pro_v10` は `6/6` 体型安定・`HeadYaw=3.2°`・`slA=4.0%` だが接地膝角は深め（`47.7/51.5°`）。さらに自然化するなら伸展接地＋`ramp` 安定を両立したラン専用学習を行う。
3. **複数バリエーションのリアル人体モデル展開**: `export_mpfb_human.py` を拡張して女性体型・別衣装/髪型バリエーションを切替可能にできる（現行は `mpfb_human_base.blend` 1メッシュを6体型スケール＆6色シャツティントで共用）。
