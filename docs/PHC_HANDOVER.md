# PHC Motion Sim & PHYSHUMAN — 引き継ぎドキュメント（PHC_HANDOVER.md）

最終更新: **2026-12-27** / **`PHYSHUMAN v2.15.1` (`versionCode=67`) 紫体型 `Stocky` 起き上がり硬直・長期ダウン根本解消（`crisp` `24/48→46/48`・`subdued` `27/48→48/48`・救済12通り巡回・32体 `JOG/SPR→WALK` 全員起立 `getup=0`・XREA公開済・Pixel 9a 未接続）**

---

## 1. 最重要ルール・不変条件
1. **100%純粋物理シミュレーション**: 評価時外力 `0.0 N`、アニメーションデータ再生禁止（MuJoCo 4.1.0 + GPU Warp 1.20.1 / RTX 3060 Ti）。Android 実機も `libmujoco` の物理演算＋ニューラル推論（`GETW` / `AMPW`）のみで駆動。
2. **作業スコープ**: 親ディレクトリの C++ シミュレータ（`src/`, `tests/`, `web/`, `CMakeLists.txt`）には触らない。対象は `phc_motion_sim/`, `android_demo/`, `.gitignore`, `docs/{TRAINING_PLAYBOOK_LESSONS,PHC_HANDOVER,BIOMECHANICS_REFERENCES,DEVELOPMENT_HISTORY,AUTONOMOUS_RUN_LOG}.md`。
3. **Python環境**: `d:\human_physics\baseball_physics_sim\.venv\Scripts\python.exe`
4. **`--viewer` 起動禁止**: エージェントから `--viewer` 付きコマンドを実行するとチャットが停止するため厳禁。評価はすべてヘッドレス実行で行う。
5. **過去の失敗・評価死角を先に確認する**: 学習・報酬変更・ゲート修正の前に必ず **[`docs/TRAINING_PLAYBOOK_LESSONS.md`](./TRAINING_PLAYBOOK_LESSONS.md)**（逆引きプレイブック）と [`docs/BIOMECHANICS_REFERENCES.md`](./BIOMECHANICS_REFERENCES.md) を参照する。

---

## 2. 現行リリース状態（`PHYSHUMAN v2.15.1`）

- **公開 APK**: `d:\human_physics\android_demo\dist\web\app\physhuman\PHYSHUMAN.apk`（`29,715,544 bytes`, `28.34 MB`, `versionCode=67`, `versionName=2.15.1`, `minSdk=29`, `targetSdk=35`, Release ARM64-v8a, `libhuman_physics_demo.so = 1,174,512 B` SHA256 `74e2372843cd884d`, v3 署名 OK, `zipalign -c -P 16 4` OK, `SIGNED_ENTRIES=41`, `MISSING_VS_V2150=NONE`, `ADDED=[]`, `BAK_LEAK=0`, `getup_policy.bin` **`5E0E9A23A39D`** / `getup_policy_crisp.bin` **`06536DD2F141`** / `getup_policy_subdued.bin` **`E81ADBBCC3A8`** / `jump_policy.bin` **`3A1CF8CB4C78`**）
- **公開 HTML**: `d:\human_physics\android_demo\dist\web\app\physhuman\index.html`（`v2.15.1`, `46,939 B`, `tech.html` への導線維持）、`tech.html`（`80,967 B`, 初心者向け図解技術解説ページ：SVG図8枚＋実写切り抜き10枚計 `270.4 KB`）
- **v2.15.1 主な更新点（PC WebGL2・Android Vulkan 共通反映）**:
  - **紫体型 `Stocky`（`arch4`, `hS=0.92, wS=1.18, wS/hS=1.283`, `88.39kg`）の起き上がり硬直・長期ダウン根本解消**:
    - **計測原因**: トルク不足ではなく（`+21%` 増力でも `crisp=6/12 / subdued=7/12` のまま）、`wS/hS=1.283` の太く短い部位による分布外 OOD ＋床/自己干渉で `l_hip_y=+57°, l_knee=+150°, r_elbow=-148°` に静的ロックしていた。さらに `MuJoCoSimulationCore.cpp` のスタック救済が `getupSwitchCount >= 4` で `var=1`（`crisp`＝`Stocky` 最弱 50% 失敗）へ永久固定していたため、32体 `JOG 120s → WALK 25s` で `arch4` のみ **96回** 切替・`a11=22.25s / a29=24.98s` 倒れ続けていた。
    - **対策**: ① `MuJoCoSimulationCore.cpp` の `var=1` 永久固定を撤廃し、常に全3種×4方向 `yawShift` の **12通り（`gcd(3,4)==1`）** を巡回。② `phc_motion_sim/train/train_getup_stocky_harden_gpu.py`（完全 FP32・`invH=1/0.92`・critic 40反復ウォームアップ・仰向け/座り後傾/横潰れ/硬直姿勢注入）で **`crisp`** (`06536DD2F141`: `STK 24/48→46/48, OTH 59/60, STD6=6/6 br=0, fsm50=50/50 rf=0`) と **`subdued`** (`calm_v5` ベース `E81ADBBCC3A8`: `STK 27/48→48/48, OTH 60/60, STD6=6/6 br=3, fsm50=48/50 rf=0`) を硬化。`calm` (`5E0E9A23A39D`) は `45/48, 60/60, 50/50 rf=0` の現行版を維持（`stocky_calm_v2151` は `fsm50=48/50` のため不採用）。旧3バイナリは `phc_motion_sim/train/checkpoints/*_v2150_bak.bin` に退避。
    - **検証結果**: 6体型×3ポリシー×12姿勢で失敗 **`12/216 → 1/216 (99.5%)`・`Stocky 36/36 (100%)`**。全3ポリシーで `fsm50 total_rf=0`。32体 `JOG 120s → WALK 25s` で `arch4` スタック切替 **`96→56 (-42%)`**（全体 `333→273`）、`WALK +20s` で **`getup=0`・`ge2s_by_arch=[0,0,0,0,0,0]`・`Stocky` 最大ダウン `24.98s→4.68s`**。32体 `SPR 120s → WALK 25s` でも **`WALK +20s` `getup=0`・全員起立**を確認。
- **v2.15.0 主な更新点（継承・PC WebGL2・Android Vulkan 共通反映）**:
  - **`XMAS` サンタ帽のすかすか修正** (`VulkanRenderer.cpp`・`renderer.js`): 旧 `AppendSantaHatCone` のワインディング反転（法線が内側向き）と、`v2.14.5` 実測 `Head`  bounds（`y=0.18..0.22: cz=+0.035, rx=0.091, rz=0.111`）に対する後方 `6.6cm` ギャップを解消。3次ベジェ曲線（`p0=[0,0.194,0.035]..p3=[0.165,0.235,-0.075], tiltX=-0.10`）＋パラレルトランスポート＋両端キャップ封止（Python 監査 **`1120/1120` 100% 外向き CCW, `bad_rings={}`**）・密着ブリム（`rx=0.096, rz=0.119, tubeR=0.022`）・ポンポン（`r=0.031`）へ刷新。全角度目視検証済。
  - **`NWYR`（お正月）モード追加** (`InputHandler.{h,cpp}`, `OverlayUI.{h,cpp}`, `main.cpp`, `pbr_skin.frag`, `pbr_xray.frag`, `VulkanRenderer.{h,cpp}`, `pc_demo/CMakeLists.txt`, `pc_demo/web/{index.html,styles.css,app.js,renderer.js}`):
    - `XMAS` と排他切替・`ICE` 両立・`XRAY`（`>=0.55`）で自動非表示。既存 `SceneUBO::xmas_params.z` を流用しディスクリプタ/UBOレイアウト変更ゼロ。PC 版は **`NWYR` ボタン / `N` キー**、Android 版は **`OverlayUI` 朱金 `NWYR` ボタン**（横 `{0.270,0.055,0.405,0.145}` / 縦 `{0.74,0.190,0.97,0.245}`）。
    - **着物＋羽織（100%独自プロシージャル C++20/GLSL・追加アセットゼロ）**: 丸い肩ドーム（`t=0.72` 3乗減衰 `AppendShoulderHaoriShell`）で筒状襟と肩突き抜けを排除し、曲面追従5分割 `右前` 白半衿＆着物V襟・専用 `nwyrKimonoPelvis_` 股/腰ラップ（ジーンズ覗きゼロ）・黒紺オープン羽織（金縁パイピング＋曲げ羽織紐＋背中丸家紋）・朱帯＆金帯締め＆角帯結び・閉端肩キャップ付き袖袂・膝オーバーラップ袴風ドレープ・白足袋＆朱鼻緒を実装。
    - **お正月背景・演出**: 初日の出（インディゴ→桜桃→黄金グラデーション空＋太陽ディスク `[0,2.15,-18.5]`）・朱塗り鳥居（`z=-6.8m`、笠木・額束・しめ縄・紙垂3本）・門松6基（竹斜め切り・松・紅白梅）・HDR 発光提灯4基・石畳＋朱縁参道（`pbr_skin/pbr_xray`）・`double` 正方向ラップの金箔/桜桃/朱/白コンフェティ 260枚（`snowVB_` 再利用4色バッチ描画）。
- **v2.14.5 主な更新点（継承・PC WebGL2・Android Vulkan 共通反映）**:
  - **もみあげ以外の髪の後方ズレ修正** (`export_mpfb_with_fc3.py` → `human_mesh.bin` **`2,069,440 B`, `19,939` 頂点 / `32,794` 三角形**): `ShoHirano_Hair` が `cy = 0.5*(ey + skull_y_back) + 0.006` と過大 `ry_back/lift` により、頭蓋骨・もみあげに対して後頭部で `+23mm`・襟足（`z=0.68m`）で `+34mm` 後方にズレていた原因を解消。実測の頭蓋骨真の前後端（`y_front=-0.141m, y_back=+0.051m`）へ再アンカーし、滑らかな連続クリアランス・V字分け目黒帯収納・径方向オフセット分離（Z-fighting ゼロ）・首 S カーブに沿う襟足ドレープ（`z=0.75: back +0.0764→+0.0667, front -0.1489→-0.1560`, `z=0.68: +0.0654→+0.0533`）を適用。Blender 11アングル＋ライブ WebGL2（サンタ帽フィット含）で目視確認済。
- **v2.14.4 主な更新点（継承・PC WebGL2・Android Vulkan 共通反映）**:
  - **おでこ凹み・張り出し根絶** (`export_mpfb_with_fc3.py`): `w_face` タックの上端が `z=0.746..0.770m` まで及び MPFB 眉上を `+14mm` 引き込んでいた原因（＋中央値比較の不具合）を特定・修正。眉上より下（`z=0.720..0.738m`）で `w_face` を終了させ、外側 `p10` 比較による滑らかな C1 オフセット（`fh_dy=+3.59mm`）で **`FC3=-0.1421..-0.1405` vs `MPFB=-0.1400..-0.1414`（差 `<= 0.9mm`）** の連続曲面へ復元。
  - **3D測地距離ベースの境界ぼかし（Dijkstra mm 距離）**: `FC3_Face` 最終 3D 頂点・耳座標・境界をもとに **えら/顎下/首裏は `18mm` で肌色（`ref_rgb`）へ**、**額上端は `10mm`（眉毛保護）で肌色へ**、**もみあげ領域は `16mm` で黒髪色（`[21,22,26]`）へ** ぼかし（ノーマル/ラフネス同時平滑化＋境界外背景色別埋め＋鼻孔/耳たぶ誤マスク除外）。境界エッジは `1.1mm` 内側収納＋`4` パス平滑化＋`883` 頂点の MPFB 法線ブレンドを実施。
  - **もみあげ3Dメッシュ重ね密着** (`human_mesh.bin` **`2,069,440 B`, `19,939` 頂点 / `32,794` 三角形**): 実測耳前サーフェス（耳珠より前方 `y < ear_y - 0.015`）に密着しテクスチャのもみあげ部分に重なる左右9束のテーパード黒髪もみあげメッシュを追加。Blender 11アングル（`close_fore/left/right` 含）＋ `fc3_feather_debug.png` ＋ ライブ WebGL2（通常/サンタ）で目視確認済。
- **v2.14.3 主な更新点（継承・PC WebGL2・Android Vulkan 共通反映）**:
  - **FC3 顔テクスチャの光源陰影除去（Intrinsic De-Lighting）** (`export_mpfb_with_fc3.py`): 顎下・首側（`-25〜-32%`）および耳周囲（`-46〜-55%`）に焼き付いていた強い方向光陰影・黄褐色かぶりを、目・眉・唇・鼻孔・暗髪保護マスク付き2パス正規化畳み込み（`rad_il=36/1024`, per-channel `gain<=2.65`, strength `0.94`）＋暖色シャドウ色度中和で除去し、自然なスタジオアルベド（`ref_rgb=[203.2, 135.9, 109.7]`）へ均質化。
  - **首・額・手の肌色再統一 ＆ MPFB 短髪ノイズ除去**: `fc_face` を `skin` より先に生成して `fc_delit_ref` を直渡しし、MPFB の首・額・手・手首を陰影除去後の顔色へ統一。さらに MPFB 頭部/首裏 UV 島に焼き付いていた赤褐色の短髪（丸刈り）ノイズを完全消去し、顎・額境界のフラッシュ密着も最適化。
  - **もみあげ・耳の位置合わせ3Dなじませ ＆ 襟足 +8cm 延長** (`human_mesh.bin` **`2,029,012 B`, `19,530` 頂点 / `32,288` 三角形**): 実測耳座標（`r_ear_bl`/`l_ear_bl`）の頬〜耳前サーフェスに密着し、根元を横髪下に隠したアルファフェザーもみあげ束（`v_start=0.66`, 左右3束）を追加。襟足を約 `+8cm`（`z ≈ 0.575m`）延長し、首裏クリアランスと滑らかな `Head/Chest` ウェイト（`0.645..0.560m`, 最大36% Chest）で襟・サンタファーとの貫通ゼロを Blender 8アングル＋WebGL2 で目視確認済。
- **v2.14.2 主な更新点（継承・PC WebGL2・Android Vulkan 共通反映）**:
  - **首・後頭部の歪み根本修正** (`export_mpfb_with_fc3.py`): `smoothstep(0.012, -0.025, h_co[:,1])` の `edge0 > edge1` 逆順バグにより前面ではなく後頭部・首裏（`y > +0.012`）が `+2.6〜+4.4cm` 後方へ押し出されていた問題を修正（`MPFB skull bounds: y_back +0.086→+0.042, neck_y_back +0.054→+0.018`）。全8方向（`front/34/left/right/back/back34/top34/full`）で自然な人の頭部・首シルエットへ復元し、額上端シュリンクラップと顎下 `-1.8mm` 収納も整備。
  - **6:4 センターパート流し前髪・黒地＋黄色メッシュヘア刷新** (`human_mesh.bin` **`1,959,184 B`, `18,820` 頂点 / `31,439` 三角形**): 3列アトラス構成（黒ベースシェル・黒カード75%・非対称黄色メッシュカード25%）＋ `+2.2mm` 階層オフセット分離で Z-fighting と縞模様を完全排除し、参考写真に沿った自然な額V字分け目・耳見せ・襟足テーパーを Blender 8アングル＋WebGL2 で目視確認済。
- **v2.14.1 主な更新点（継承・PC WebGL2・Android Vulkan 共通反映）**:
  - **FC3 実写顔の位置・目元（寄り目・曇り）補正** (`export_mpfb_with_fc3.py --res 2048 --deploy` → `human_mesh.bin` **`1,973,200 B`, `18,973` 頂点 / `31,536` 三角形** + 2K PBR 3アトラス各 `16,777,228 B`):
    - 原因特定: `pupil()` 初期シード `(545,300)` / `(708,412)` が実虹彩中心 `(570.0,312.2)` / `(722.7,414.9)` から **`-22px` / `-12px` 内側へズレていた**ため `R_raw_to_head`・`eye_sep (7.074→6.807cm)` が歪み、フラッシュ曇り除去とアイリス補正が右目（画面左）を外していた。また `z_shift=0.0` で顎が `+2.3..4.0cm` 高く、`y_shift=-0.008` で `+1.3cm` 前方に出ており、MPFB 額削除と顎タック不足により額の穴・二重顎が生じていた。
    - 修正: 実測中心シード＋ニュートラル暗色虹彩マスク・`z_shift=-0.010m / y_shift=+0.002m / scale_mul=1.06`・穏やかな外側緩和ワープ（`0.9px/512px`）＋暗エスプレッソ虹彩＆深瞳孔＋極小キャッチライト・MPFB 額完全水密維持＋顎/頬強タック（`y+0.044, z+0.028`）・シュリンクラップ最大変位クランプ（`1.4cm`）・前髪先端の額突き抜け除去を実装。Blender 5.2 6アングル＆瞳拡大図＆ライブ WebGL2 で目視確認済。
  - **クリスマス衣装（サンタ）＆ツリー雪化粧刷新** (`pc_demo/web/renderer.js`・`android_demo/native/src/gfx/VulkanRenderer.{h,cpp}` 完全同期): `human_mesh.bin` の実測ボーンローカル寸法（`Head z_mid=+0.004`, `Chest-Spine=+0.17m`, `Spine front z=+0.129`, `Pelvis y=0`）に合わせ、垂れサンタ帽（`p2=[0.176,0.212,-0.114]`）・密着ブリム＆ポンポン・`Spine/Chest` 途切れゼロの連続白前立て・食い込みゼロの黒革ベルト・中空4辺ゴールドバックル＋ピン・密着裾・左右対称手首/足首カフ（`santaCuffR/L`, `santaBootCuffR/L`）へ再設計。ツリーの厚い白帯を先端寄りの繊細な雪キャップ（`1.52..1.97 / 2.30..2.77 / 2.96..3.51`）へ改善。
  - **Android 統合**: 上記2K PBR アトラス・修正済み FC3 顔・サンタ衣装・`jump_policy.bin`（`jump_diverse_v4`）を `PHYSHUMAN_v2141.apk` (`30.16 MB`, `versionCode=61`) へ完全統合・監査済み。
- **XREA 配備先**: `s601.xrea.com` `/public_html/app/physhuman/`（`PHYSHUMAN.apk` `29,715,544 B` / `index.html` `46,939 B` / `tech.html` `80,967 B` / `images/*.jpg` 10枚 計 `276,844 B` — すべてリモートバイト数一致 `match=True`・HTTP `200` 確認済み）
- **実機テスト状態**: Pixel 9a 未接続のため `v2.3.0`〜`v2.15.1` の実機目視・FPS/発熱計測は未実施（`v2.2.0` までの発熱低減＆60 FPS は確認済み）。
- **v2.14.0 主な更新点（継承・4項目すべて実測検証＆ゼロ退行確認済み）**:
  - **開脚→狭脚の専用ニューラル単一歩（`narrow_policy.bin` = `narrow_v5_std`, MD5 `B797CF50481D`, 149D `AMPW`）**: `v2.13.0` の解析 2相コントローラは純粋横開脚 (`footFwd<=0.18, hSpd<0.20, 0.14s`) に限定され、実アプリ斜め開脚 `3/20`・ボール被弾後 `0/9` でしか発火しなかった。純粋物理2D単一歩教師（691クリーン軌跡＋左右鏡面拡張＝152,020フレーム）で BC 初期化 (`narrow_bc.bin`) → 反サバイバル周回タイムアウト付き完全 FP32 GPU PPO (`narrow_v4_std` → `narrow_v5_std`, `train_narrow_v3_gpu.py` / `train_narrow_v5_gpu.py`) を学習し、`MuJoCoSimulationCore.{h,cpp}` へ両足接地＋`0.30s` 両脚 50/50 安定ホールド出口（`calm=0.30, |XCoM|<=0.065, hSpd<0.14`）＆ `latScale = 1 + 0.35*(wS-1)` で統合。**実測: 20斜め・横開脚 `fired 3/20→19/20, 1step 15/20 (Standard 5/5, Stocky 4/4, falls=0/20, mean_slip=7.4cm, mean_pk=9.1cm, IMP bounce 0/20)` / Suite 2 `7/8 (falls=0/8)` / ボール被弾後32試行 `fired 0/9→6/9 (falls=0/32)` / Suite 1 起立72試行 `fired=33/72, refalls=3/72, idle_breaks=2`（ゼロ退行）**。
  - **多彩・低ステップ停止（`stop_policy.bin` = `stop_v6_stk`, MD5 `722196CBAF08`）＆ 強化 APA 歩き出し**: `train_stop_diverse_gpu.py`（`stop_handoff_bank_v2140.npz` 4,860状態、`obs[148]` 3スタイル条件 `{0.0 Crisp-Plant, 0.5 Deep-Knee Lunge, 1.0 Quarter-Turn Check-Stop}`＋`obs[145:147]` チェック旋回角＋大胆制動歩幅ボーナス＋`<=0.30m` 移動小幅ステップ罰＋速度連動上体/腕自由度）で完全 FP32 2段階（`Standard → Stocky`）再学習し、`BeginCalmStop` を全5停止入口へ統一実装。**実測: 実アプリ16停止（`WANDER_PGT/TARGET_175/CURVE_JOG/CURVE_SPR` × 4体型）で `falls 1/16→0/16, mean_mv 3.40→2.50 (-26%), sh30 -50%, tiny15 -53%`、3スタイル×16＝全48停止で `falls=0/48, ns=0/48`, `Check(1.0) endYaw=+27.3°`, `eval_stop_clean 16/16 nudges / ws_dist=0.34m / ws_stop=0.60s`**。強化 `APA_GI`（`0.22s*max(1,wS)`, 脊椎ロール符号 `+rT` 修正, 対側腕予動 `±0.13*u`, `walkRamp=0.45`）は **全8件無転倒・離地 `0.70→0.49s`・`Stocky` APA `0.5→2.7cm (5.4×)`・初歩幅 `0.24→0.40m`**。
  - **首すくみ根本修正＆6体型 AIST 実測ベース部位別プロポーション** (`export_mpfb_with_fc3.py`, `SimulationBridge.h`, `MuJoCoSimulationCore.cpp`, `VulkanRenderer.cpp`): 実機で `spine_03` が `+7.3cm`・`upperarm` が `+3.1cm` 上へズレていた `inv_bind` 不整合を `inv_bind[bi] = translate(-BIND_POS_VK[bi])` で完全解消し、`Human` と `Suit` へ同一なで肩＆首延長（`+1.5cm`, 襟貫通ゼロ）を適用。`AgentRenderData::archetypeIndex` と `VulkanRenderer::computeBoneScale()` により6体型すべてへ部位別 AIST スケーリング（頭部等方 `0.94–1.04` で膨張頭/卵頭解消、`Athletic` 真の V テーパー、軸方向 `heightScale` 維持で関節/靴離脱ゼロ）を導入（XMAS サンタ衣装にも連動）。
  - **平野紫耀風センターパート・マッシュウルフヘア（3D 立体メッシュ＋専用 PBR）** (`export_mpfb_with_fc3.py` → `human_{mesh,atlas,normal,orm}.bin`): 滑らかな頭頂部・5.5:4.5 分けカーテンバング・耳上マッシュボリューム・羽根襟足ネオウルフを連続シェル＋30本の薄曲面ウィスプ（サテンマット暗褐色 `rough=0.60–0.78`, `12,344` 頂点 / `20,272` 三角形 / `1,281,196 B`, max edge `<= 0.1071m`, MPFB 耳内側収納で穴ゼロ）で造形し、Blender 6アングル目視確認（v1〜v5 修正）後に配備。
  - **全回帰確認ゼロ退行**: `TILT FF2` `4/4 PASS`、5段階シーケンス `4/4` 無転倒完走、`JOG (145.87)` / `SPR (233.05)` ゼロ退行、3バリアント `FSM50` (`calm=50/50 rf=0, crisp=48/50 rf=0, subdued=46/50 rf=4`) 完全維持。
- **PC版（`pc_demo/` — `PHYSHUMAN PC v2.15.1` + `Cache-Control: no-store`・描画高品質化＆5種ジャンプ・`NWYR`・`Stocky`硬化対応）**:
  - **構成**: ウィンドウレス C++20 ネイティブサーバー `pc_demo/build/Release/physhuman_pc.exe`（`PHYSHUMAN_VERSION="2.15.1"`, `/SUBSYSTEM:WINDOWS /ENTRY:mainCRTStartup`, `mujoco.dll` Apache-2.0 843シンボル `gen_mujoco_lib.py`）＋外部CDN完全ゼロの純 WebGL2（GLSL ES 3.00）ブラウザクライアント `pc_demo/web/`。`WsServer.cpp` の `/assets/` を `Cache-Control: no-store` へ変更し、`index.html` / `renderer.js` へ `?v=2.15.1` + `fetch(..., { cache: 'no-store' })` を追加したため、再起動時に古い1時間キャッシュが残らず必ず最新 `human_*.bin`（`2,069,440 B`）を読み込みます。`android_demo/native/src/physics/{MlpPolicy,MuJoCoSimulationCore}.{h,cpp}` へ `#ifdef __ANDROID__` 互換シムを追加し、Android `v2.15.1` と同一の MuJoCo 4.1.0 + 全12ポリシー + `human_*.bin` をフォークなしで共有。
  - **スケルタルメッシュ＆WebGL2描画高品質化**:
    - `android_demo/tools/export_mpfb_with_fc3.py --res 2048 --deploy`（`human_mesh.bin` **`1,909,684 B`**, `18,374` 頂点 / `30,436` 三角形, max edge `<=0.0812m`; `2048×2048` PBR 3アトラス `human_{atlas,normal,orm}.bin` 各 `16,777,228 B`）: MakeHuman オレンジ肩線・背面円形ロゴ・青ヨーク輝度段差を除去し均一な杢コットンニット＋マット襟へ刷新。FC3 顔は `neck_cut_z=-13.4` で顎・前首を維持し下端ネック・耳裏のみ MPFB 首へシュリンクラップ、口唇 ORM 光沢マスクを縮小（`ed_len*0.23, rough=0.48`）、瞳孔/虹彩のみウェット角膜化（`0.08`）。平野紫耀風ヘアを連続シェル＋2層アルファフェザーウィスプ（`3,961` 頂点）へ刷新。
    - `pc_demo/web/{math.js,renderer.js}`: LBS → **Dual-Quaternion Skinning (DQS)** + 6体型非等方スケール逆法線変換、**Kajiya-Kay 2ローブ異方性ヘアシェーディング**、**Charlie/ベルベット布地グレージングシーン**、**3点スタジオ照明＋HDRソフトボックスIBL**、**9タップ回転Vogel-diskソフトPCF影**、**無限スタジオホライゾン（64×64m 床アルファフェード）＋単一パス FXAA**。
  - **多彩・高品質純粋物理ジャンプ（単一 149D `AMPW` `jump_policy.bin` = `jump_diverse_v4`, MD5 **`3A1CF8CB4C78A9833C3756C8D0698324`**, 旧 `v2.14.0` は `jump_policy_v2140_bak.bin` 退避）**:
    - 独立データセット `phc_motion_sim/data/jump_clips_v2.bin`（`3,258.3 KB`, 27 CMU クリップ中バック転等 `c25/c26` を除いた直立24クリップ使用）から、未使用スロット `obs[142:145]` 条件付けの5種ジャンプ（`0 HURDLE [0,0,0]`, `1 VERTICAL [1,0,0]`, `2 TUCK [0,1,0]`, `3 BROAD [0,0,1]`, `4 SPIN180 [1,1,0]`）を完全 FP32 GPU PPO（`v3` 29.5M → `v4` ウォームスタート 1.5M, `best sc=283.5`）で学習。
    - **全6体型正規化実機 FSM マトリクス**: `HURDLE` **`10/18 → 11/18`**（`WALK 6/6=100%`, `TallBroad 3/3`）、新規4静止ジャンプ **`23/24 (95.8%)`** 無転倒着地（足裏高さ `0.51–0.74m`, 膝タック `118–130°`, 空中スピン `105–303°`）。外力 `0.0 N`・アニメーションゼロ。
    - `TriggerJump(agentId, style=-1)` を `SimulationBridge.h` / `MuJoCoSimulationCore.{h,cpp}` / `pc_demo/src/main.cpp` へ接続し、PC UI に **`JUMP ▾`（`J` キー）＋ `position-area` アンカー付き種別ポップオーバー（`AUTO/HURDLE/VERT/TUCK/BROAD/SPIN`）** を追加。
  - **起動＆ブラウザ連動終了**: `pc_demo/run_physhuman_pc.bat`（`127.0.0.1:8090..8113` 自動探索＋既定ブラウザ起動、`policies/`・`*_bak` HTTP `403` 遮断、`"PHS1"` バイナリ WebSocket 60 Hz 配信／内部 200 Hz 物理・50 Hz 推論）。`pagehide`/`beforeunload` の `POST /api/bye`（猶予 `1.5s`）・切断猶予（`3.0s`、F5リロード許容）・初回未接続タイムアウト（`30.0s`）で確実に自動終了。
  - **検証済み**: Win64 Release (`physhuman_pc.exe`) & Android ARM64 (`libhuman_physics_demo.so`) ビルド OK、ヘッドレス HTTP/WS/`PHS1`/セキュリティ/3種自動終了テスト OK、独立ヘッドレス Edge（SwiftShader WebGL2）全モード・全5ジャンプ空中撮影検査 OK（JS/シェーダー/404エラーゼロ）。なお Android APK 再梱包・XREA 更新は次回実機/APK 発行時に実施（`human_*.bin` 2K 化に伴う APK 容量確認を含む）。
- **v2.13.0 主な更新点（継承・100%純粋物理：起立後揺れ解消・単一歩幅寄せ基盤・APA歩き出し・PGT/`stop_v5_stk`停止）**:
  - **起立後バランス揺れ＆トコトコ解消** (`MuJoCoSimulationCore.cpp`): `STUMBLE → IDLE` 出口へ Hof (2005) Capture Point ゲート（`|XCoM_f| <= 0.090, |XCoM_l| <= 0.090`）＋胸直立ゲート（`chestUpZ > 0.945`）を追加。水平直立 `IDLE_PD`（`!tilted` のみ、`TILT FF2` は完全ビット一致維持）へ Horak–Nashner 矢状面股関節戦略＋前進時足首補償フェードを追加し、`IDLE` `tooWide` ヒステリシスを `0.36/0.26 → 0.38/0.28` へ拡大。**72試行起立テスト（Suite 1）: `idle_breaks 10 → 2 (-80%)`, `refalls = 3/72`（ゼロ増加）**。
  - **開脚→狭脚の自然な単一歩幅寄せ** (`MuJoCoSimulationCore.{h,cpp}`): `recovery_policy.bin` への RL 微調整（`recovery_v5`/`v5b`）は軸足引きずり（`24–42cm`）と起立出口悪化（`ex_mv 4.7→21.6`）のため不採用とし、`recovery_r4a` を無傷で維持。代わって純粋 MuJoCo `<position>` 駆動の2相コントローラ（Phase 1: ピタゴラス拘束を解く支持膝屈曲＋実測ヤコビアン片脚重心移動＋`0.18s` ランプ＋タイムアウト時安全中断 / Phase 2: リフト先行・フルード則 `t_sw = 0.29*sqrt(hS)` 1歩スイングアーク→`IDLE_PD` 50/50 均等化）を実装。**Suite 2（4体型×`0.46/0.56m` = 8試行）: `8/8 (100%)` 単一歩収束（`1.04〜1.56s` vs 旧 `3.40〜9.90s`、`end_fLat=0.22〜0.32m`、`falls=0`、遊脚完全免荷 `min_rf_bw=0.0%`、軸足ズレ `0.5〜7.3cm`）**。
  - **自然な歩き出し（APA 予測的姿勢制御）** (`MuJoCoSimulationCore.{h,cpp}`): `IDLE → WALK` 遷移時に `0.20s * max(1, wS)` の純粋物理 APA（支持側への重心移動＋遊脚膝アンロック）を経て `ampPolicy_`（`walkRamp=0.35`）へ接続。**Suite 3A（4体型×`0.90/1.25` = 8試行）: `apa_sign_ok 6/8 → 8/8 (100%)`、`first_step 4.2〜5.6cm → 37.1〜53.8cm`、`apa_lift_t 0.60〜0.72s → 0.44〜0.52s`、`init_qacc -25〜-45%`**。
  - **自然な停止（`stop_policy.bin` = `stop_v5_stk`, MD5 `B9E5506BE9C5` ＋ PGT）**: 床擦り微小スライド罰＋XCoM 収束＋両側体幹ピッチ制限＋脱力腕報酬で完全 FP32 2段階（`Standard 6.5m → Stocky 4.8m`、`train_stop_pgt_gpu.py`、`stop_handoff_bank_v2130.npz`）再学習（旧 `stop_r4a` は `phc_motion_sim/train/checkpoints/stop_policy_v2120_bak.bin` 退避）。穏やかな停止時は前庭腕反射を抑制（`tilt > 0.22` のみ許可）し、`JOG` 停止前 `0.14s` プレ減速＋目標 `0.55m` 手前 PGT 減速を導入。**Suite 3B（4体型×`WALK 0.90/1.25 / JOG 2.25` = 12試行）: 総ステップ `80 → 44 (-45%)`、`WALK` 微小シャッフル `-69%`、`JOG` 微小シャッフル `-94%`（計1回）、最悪後反り `-26.2° → -8.7°`、全12ケース肩外転低減、`falls=0`, `bounces 1→0`, `shuf_esc=0`, 360° 軽押 `16/16`, `cross=0.0%`**。
  - **全回帰確認ゼロ退行**: `TILT FF2` 4方向 PASS（`FWD 10°/BACK 8°/LEFT 10°/RIGHT 10°`）、実 `v2.13.0` FSM 5段階シーケンス（`IDLE→JOG→SPR→RUN減速→JOG`）**全4体型（Stocky含む）`4/4` 無転倒完走**、`JOG/SPR` バイオメカニクス不変、`FSM50` `Suite B 10/10 / Suite D 16/16 (rf=0)`。
- **v2.12.0 主な更新点（継承・`IDLE→JOG→SPR→RUN減速→JOG` トコトコ解消 ＆ `JOG/SPR` 腕振り・体幹刷新）**:
  - **C++ FSM 修正** (`MuJoCoSimulationCore.cpp`): `SetLocomotionMode(1/2)` で残留 `hardImpact`/`postGetup`/`sprintDecelTimer`/`wideStanceHold`/`shufStreak`/`shufEscalate` をクリア、`JOG` 目標/集合ランプ下限 `1.25→1.65 m/s`・周回下限 `1.30→1.75 m/s`、外周（`r > lapRadius+0.6m`）からの内向きスパイラル復帰＋`fenceR: 3.80→5.20m` で `SPR→RUN→JOG` 時の急な `(0,0)` U ターンを排除。
  - **学習パイプライン根本バグ 3 件修正**: ①`phc_clips.bin` の `c12/c13` に速度バケット 0（立ち止まり/歩行相当、`c13` 肘最大 `-34.8°`）が 62% 混入→純粋走行 **`c9..c10` (`JOG`) / `c9..c11` (`SPR`)** のみへ限定、②ロールアウトの `env.reset_mask(done)` 漏れ修正、③**`std=0.05 × bfloat16` による PPO 比率誤差（平均 `9.3%` / 最大 `63.7%`）→ 完全 FP32 化**。併せて `out_dir` 相対パス解決バグ（`parents[1]`→`parent`）を修正。
  - **`run_policy.bin` (`jog_biomech_r12_std`, MD5 `C0D40D1D...`, 旧 `159FE94E...` は `run_policy_v2111_bak.bin`)**: `score 404.42 → 145.87 (-63.9%)`, `falls=0`, `t6=6/6 (lat 0.718→0.477m)`, `laps=5/6` (`Stocky` のみ `t=5.9s` 転倒), `laps_sh_dt 21→0`, `sh_dt 12→1`, `turn90 5/6→6/6`, `turn_ok=False→True (-75.4/-3.3/+75.4°/s)`, `el_mean -59.0° (ROM 8.1°) → -84.5° (ROM 34.4°, fwd=-97.2°/bak=-66.8°)`, `shY -20..+25 → -20..+53°`, `rhX -0.05 → -0.24m`, `cross 20.0% → 2.4%`, `chR/hdR 3.2/5.0° → 2.1/2.2°`。
  - **`sprint_policy.bin` (`spr_biomech_r12_std`, MD5 `C96F6B6B...`, 旧 `8745C58D...` は `sprint_policy_v2111_bak.bin`)**: `score 258.93 → 233.05 (-10.0%)`, `falls=0`, `t6=6/6 (lat 0.698→0.445m)`, `laps=5/6`, `std_v=4.08 m/s`, `stk_slA 1.9→0.3%`, `stk_dtA 4.5→1.5%`, `abdZ 73.5→65.8°`, `chZ 38.6→35.5°`, `el_mean -80.7° (ROM 7.4°) → -86.2° (ROM 12.6°, fwd=-86.9°/bak=-79.6°)`, `chR 3.8→3.0°`, `chP 9.7→7.0°`, `cross=2.4%`。
  - **再現シーケンス検証** (`verify_v2120_sequence.py`: `IDLE 2s → JOG 8s → SPR 8s → RUN減速 6s → JOG 12s`): 初期3体（`Standard`/`TallLean`/`Petite`）が `2/3 → 3/3` 無転倒（旧 `TallLean JOG_2` 転倒解消）、`JOG_1/JOG_2` 計 155 歩で **`le30=0 / le50=0`**（`JOG_2` `dt25=0`）、`Stocky JOG_1` も **`le30 2→0 / le50 8→0 / slA 70.7%→3.7%`**。`Standard SPR` は **`abdZ 74.2→81.6° / chZ 45.3→46.4° / el_rom 15.4→23.4° (fwd=-87.0°/bak=-74.7°) / rhX +0.01→-0.04m / cross 0.0%`**。
- **v2.11.1 主な更新点（継承）**:
  - `VulkanRenderer.cpp:1565`: 雪の Y 座標計算 `std::fmod(sd.ry - simT * sd.spd + 700.0f, 7.0f)` が 10.6〜21.2 分で負になり床下に消えていた不具合を、`double` 演算＋正方向ラップ（`wy < 0.0` 時に `+7.0`）へ修正（`0..1e9 s` で `sy ∈ [0.15, 7.15)` 確認済）。
- **v2.11.0 主な更新点（継承・CPU/GPU 最適化 ＆ `Stocky` ジャンプ2段跳び解消）**:
  - **CPU / 推論最適化**:
    - `MlpPolicy.cpp`: NEON 4-wide 観測正規化、8-wide アンロール `Linear4`＋レジスタ完結 `vpaddq_f32` 水平加算（スタックスピル削除）、2段ニュートン法 `SiLUNeon` 逆数近似（`vrecpeq_f32`＋2×`vrecpsq_f32`）。
    - `CMakeLists.txt`: Release へ `-ffp-contract=fast -fvisibility=hidden` を追加（`ANativeActivity_onCreate` 維持、`.so` `-8,976 B`）。
    - `MuJoCoSimulationCore.cpp`: `WriteSnapshot` を完全ゼロアロケーション再利用バッファ化（`memcpy`、`agents`/`balls` 再割当排除）。
    - `OverlayUI.{h,cpp}`: 状態変化時のみ再構築・VB 転送するダーティキャッシュ（`Init`/`Shutdown` 時の `cacheValid_`/`cachedVertCount_` リセット修正済）。
  - **GPU / 描画最適化**:
    - `pbr_xray.frag` (`.spv` `12,132 B`): `sss < -0.5` HDR 発光バイパスを関数先頭へ移動し、オーナメント・スター・雪片 381 個の不要な PCF シャドウ・GGX・SSS 計算を全スキップ。
    - `post_composite.frag` (`.spv` `4,016 B`): スロー周辺減光の `length()` を `dot(sd, sd) * 2.6`（`sqrt` レス）へ置換。
    - `VulkanRenderer.{h,cpp}`: サンタ白ファー同ボーン結合（`13→11` draw/人）、背景モミの木 11 本ワールドバッチ（定常 `xb>=0.99f` で `33→3` draw）、オーナメント 110 個の 8 バッチ化（4色×2位相、`110→8` draw）、雪シード `snowSeeds_[kSnowCount]` 事前計算（毎フレーム `780 sin + 780 floor` 削除）。
  - **ジャンプ自律再学習検証 & 頂点検出ゲート修正**:
    - `train_jump_v2_gpu.py`（`Stocky` 6.5m → `Standard` 6.5m、各 `16M` ステップ）は、新規ランダム初期化の `critic` / `AmpDiscriminator` が収束済み `jump_v1` を直後から破壊（`Stocky` it=420 で `14/18` 到達も `clr=5/18` に低下、`Std` `4/18`）したため不採用とし、`jump_v1`（`71CF181ABEBC`）を維持。
    - 18ケース（6体型 × 3モード）の足裏高曲線を実測し、初期しゃがみ込みが全ケース `<=0.15*hS`（`t<=0.16s`）である一方、`WALK Stocky` の実離陸頂点が `0.32s / 0.35*hS`（着地 `0.56s`）で従来ゲート `0.44s` をすり抜けて**2段跳び→1.04s タイムアウト転倒**していた原因を特定。`jumpTimer >= 0.30f && mfz > 0.20f * hS` へ修正（**`WALK` 着地生存 `5/6 → 6/6 (avg_clr=0.64m, c5)`**, **`JOG 6/6 (0.49m, c2)`**, **`SPR 2/6 (0.50m, c3)`**）。
- **v2.10.0 主な更新点（継承・純粋物理ジャンプ `jump_policy.bin` ＆ 6歩以上の `<=30cm` 小股歩き解消）**:
  - **純粋物理ジャンプ学習 & 倒れた人への跳躍連携** (`jump_policy.bin`, MD5 **`71CF181ABEBC`**, `1,426,752 B`):
    - CMU 実モーション 14 クリップ（`16_01..10`, `13_11`, `49_04..05`, `118_01..02`）を `data/download_and_retarget_jump.py` で独立した `data/jump_clips.bin`（`1,040.3 KB`, `phc_clips.bin` 不変）へリターゲット。
    - `train/train_jump_gpu.py`（149D `AMPW`、ミラー拡張＋空中フレーム 3x オーバーサンプリング＋35% RSI/65% 実歩行〜走行状態＋ワンショット `best_clear` 報酬）を RTX 3060 Ti で `39.3M` ステップ（`44,051 FPS`, 14.9m）学習。
    - `MuJoCoSimulationCore.{h,cpp}` で追加障害物を置かず、倒れた／起立中の他個体（`other.inGetup || qpos.z < 0.55*hS`）に接近した際 **50% の確率** で迂回（`SOCIAL_AVOIDANCE`）せずジャンプを試行。**頂点後着地検出（`jumpTimer >= 0.44f && mfz > 0.14f*hS` → `mfz < 0.06f*hS || jumpTimer >= 1.04f`）** で2段ジャンプ化を防止。超えられるか転ぶかは 100% 純粋物理（外力ゼロ）。
    - 実測（全 6 体型 × 3 モード）: **`WALK`: クリア `6/6` (`>=0.25m@0.9m`), `avg_clr=0.66m`, `td=0.85s`, `disp=1.43m`, 着地生存 `5/6`** / **`JOG`: 着地生存 `6/6`, `avg_clr=0.49m`, `td=0.58s`** / **`SPR`: 着地生存 `2/6`, `avg_clr=0.48m`**。
  - **6歩以上続く `<=30cm` トコトコ歩きの根本修正** (`MuJoCoSimulationCore.{h,cpp}`):
    - 全 6 ポリシー × 全 6 体型 × 外乱/傾斜/全方向横断スキャンで、21 件すべての発生源が **`walk`/`jog`/`spr` ではなく `stop_policy.bin`（`8/36` 件, max 7歩）・`recovery_policy.bin`（`2/36` 件, max 11歩）** と特定（`impact_policy.bin` は **`0/36` 件・転倒 0**）。
    - `STUMBLE` 中に実リフト着地ステップ `<=0.30m` が **2 歩連続** したら `impact_policy.bin` へ切替（`shufEscalate`、ピンポン防止ガード `allowWideHo = (!shufEscalate || hSpd < 0.12)` 付）。
    - 検証: **`stop ge6: 8/36 → 0/36 (max 7→3歩, <=30cm 139→80)`**, **`rec ge6: 2/36 → 0/36 (max 11→4歩, <=30cm 110→63)`**, 通常 `WALK 0.90/1.35/1.85`/`JOG 2.35`/`SPR 4.30 → STOP` は全 **`6/6`** 維持（`WALK` は `escs=0`・時間完全不変）。3 バリアント基準 `FSM50`: **`50/50 (rf=0)`**。
- **v2.9.0 主な更新点（継承・クリスマスモード `XMAS` ＆ `WALK` 急旋回小股修正）**:
  - **100%独自プロシージャル C++20 クリスマス演出（外部アセット・ライセンス追加ゼロ）**:
    - `XMAS` ボタン追加（縦: `{0.74, 0.125, 0.97, 0.180}`, 横: `{0.415, 0.055, 0.550, 0.145}` — 縦横ともに重なりなし）。
    - **冬の夕暮れ環境＆HDR発光バイパス**: `SceneUBO::xmas_params` を全5シェーダーへ追加し、インディゴ夜空クリア色・月光にきらめく雪原床（`ICE` モードと両立）・暖色キーライトへ滑らかに遷移。`pbr_xray.frag` に `sss < -0.5` の無照明 HDR 発光パスを追加し、既存 Bloom でオーナメント・頂上スター・雪結晶が柔らかく発光（遷移途中も `albedo * xb` + 固定 `sss < -0.5` で破綻なし）。
    - **体型カラー連動サンタ衣装（`human_mesh.bin` 各ボーン実寸フィット）**: 既存シャツカラー `a.shirtColor` を赤の代わりにサンタ帽本体へ反映し（`pbr_skin` 胴体シャツも同色で連動）、**二次ベジェ曲線**で顎上〜頭頂（`y=0.392`）〜先端ポンポン中心（`{0.130, 0.262, -0.076}`）に 0.0mm 誤差で密着する垂れ帽＋チルト整合白ファー縁（`fwd={0,-sn,cs}`）、白ファー襟・胸部曲面追従前立て・腰前立て・黒革ベルト＆金バックル・コート裾・手首＆ブーツカフを装着（`XRAY` 重畳時は `xrayBlend < 0.55f` で自動非表示）。
    - **背景ツリー＆降雪**: プレイ範囲外（`r=6.2..10.4m`）へ雪化粧モミの木11本（中央背面 `{0,0,-7.2}` に大型ヒーローツリー）＋110個の点滅 HDR オーナメント＋回転スター（弾性床 `earthquakeVisualOffset` 追従）と、`cameraTarget` 周囲 `14×7×14m` をループする260個のビルボードボケ雪（1ドローコール）を追加。
  - **`WALK` 急旋回時の稀なトコトコ歩き（小股）修正** (`MuJoCoSimulationCore.cpp:1548–1553`): 実測で直進 `WALK` は小股 `0%` なのに対し、`Stocky (hS=0.92, wS=1.18)` の急旋回（`±60–90°`）×高速歩行（`1.00–1.35 m/s`）時のみ短周期ステップ（`dt<0.30s` が `4.9–12.3%`, 検証 `8/136=5.9%`）が発生。`W6` 操舵へ `|errB| ∈ [0.25..0.65]` で `0.85 m/s` へ滑らかに抑える `turnCap` を導入（ポリシー変更なし）。結果: **急旋回短ステップ `8/136 (5.9%) → 0/128 (0.0%)`**、全4体型 `W6` 到達 **`8/8 (100%)`・`short_dt=0, short_sl=0`・横ズレ完全不変**。
- **v2.8.0 主な更新点（継承・6時間自律改善・3大不具合解消・ゼロ回帰検証済み）**:
  - **`WALK` 上体傾き＆揺れ解消** (`amp_policy.bin` = `walk_r12_upright`, MD5 **`F2AD4E6E8C00`**): 旧 `walk_r8b` が骨盤 `up_z` のみ監視し胸のワールドロール/ピッチ・角速度揺れを見ていなかったため生じていた **`chR=-10.82° (±3.59°)`・`chP=-3.05° (±4.70°)`・`hdR±5.50°`・`drift=18.83°/s`** を、ワールド座標系 `trunk_roll`/`trunk_pitch`/`head_roll`/`head_pitch`/`pelv_roll`＋脊椎角速度ダンピング＋`0.00..0.40 m/s` 帯＋`W6` ピボットゲイン改善（`gain=1.50, thr=0.38`）で解消。結果: **`sc9=133.81 → 20.74`, `chR_max=1.38°`（全6体型 `0.55–1.35 m/s` で `-0.2°〜-1.4°`）, `chP=+1.2°〜+2.1°`, `hdR±0.6°〜±1.6°`, `drift=2.45°/s`, `slA=1.9%`, `stA=0.0%`, `hs=8.9/7.1°`, `eq_rmse=0.0208`, `cross=0.0%`, `W6=8/8 (avg_lat=0.542m)`**。
  - **`JOG` 目標直進操舵＆低揺れ化** (`run_policy.bin` = `jog_tall`, MD5 **`159FE94E991A`** + `MuJoCoSimulationCore.cpp`): 従来の `useRunPolicy` は `MOVE_TO_USER_TARGET` 直接方位制御の対象外だったため目標到達 `0/6` だった。`MOVE_TO_USER_TARGET` へ直接方位＋`0.45*velYaw` ブレンド（`gain=1.15`, 到達 `0.38m`/`0.42m`）を追加し、実 `phc_humanoid_stocky.xml` (`hS=0.92, wS=1.18`) → 実 `phc_humanoid_tall.xml` (`hS=1.10, wS=0.88`) 硬化を実施。結果: **`sc=401.85 → 6.33`, 目標到達 `0/6 → 6/6 (avg_lat=0.276m)`, 旋回 `-96.4 / -3.0 / +122.0°/s`, 全6体型20秒周回 `6/6`・小股 `0`, `chP=+6.1°〜+7.2°`（旧 `+14.6°`）, `|chR|max=1.2°`, `hdR_std=0.8°〜2.1°`, `cross=0.0%`**。
  - **`SPR` 逆転旋回解消＆頭部/体幹揺れ大幅低減** (`sprint_policy.bin` = `spr_tall`, MD5 **`8745C58DA791`** + `MuJoCoSimulationCore.cpp`): 旧 `sprint_r2` の `+60°/+90°` 逆転旋回（`-34.1 / -27.7°/s`）と大ロール揺れ（`chR±7.73°, hdR±10.55°`）を、物理バンク許容（`0.26 rad`）・45%カーブ・ワールド座標系アンチウォブル＋実 `Stocky`/`TallLean` XML 硬化と `MOVE_TO_USER_TARGET` 操舵（`gain=1.10`, 到達 `0.48m`/`0.52m`）で解消。結果: **`sc3=184.80 → 10.08`, 旋回 `-98.1 / +104.1°/s`, 目標到達＆停止 `6/6 (avg_lat=0.502m)`, 全6体型20秒周回＆停止 `6/6`, `|chR|max=0.3° (std 2.1°–3.5°)`, `hdR_std=0.9°〜1.7°`（最大10倍安定）, `spE=0.11`, `v_hi=4.60`, `short_43=0`, `str_slA=3.2%`, `str_dtA=0.9%`, `cross=0.0%`**。
  - **旧バイナリ退避**: `v2.7.0` の3ポリシーは `*_v270_bak.bin` に退避（APK 梱包対象外）。3バリアント `FSM50`: **`calm=50/50 (rf=0)`, `crisp=48/50 (rf=0)`, `subdued=46/50 (rf=4)`**（退行ゼロ）。
- **v2.7.0 主な更新点（継承・5項目すべて実装・実測検証済み）**:
  - **`GATH` 中央集合修正** (`MuJoCoSimulationCore.cpp`): 従来の `ringN=3..6` 半径 `0.72m` に対し `SOCIAL_AVOIDANCE`（半径 `1.15m` / 重み `1.35`）が互いに外へ弾き飛ばしていたバグを修正。集合中は `avoidRad=0.62m, avoidWt=0.25`, リング半径 `0.88/1.48/2.05m`, `gatherTimer=15.0s` とし `W6` 直進制御と併用。6体同時集合 **`0/6 → 6/6`**（最終半径 `0.57–0.65m`）。
  - **`WALK` 目標旋回→直進（`W6`）** (`MuJoCoSimulationCore.{h,cpp}`): `a.targetYaw` を `1.85 rad/s` で徐々に回す旧制御が周回ループを生んでいた原因（`LEFT/RIGHT/BACK` すべて未到達）を特定。さらに `walk_r8b` が `spd=0.4, |dy|>=45°` で `±90°/s` スピンする特性を実測し、直接ボディ誤差 `errB` + ピボットヒステリシス（`exit=0.48, enter=0.95`, `piv_spd=0.75, k=0.70`）+ 速度方向ブレンド（`0.5*velYaw`, `walk_k=2.4`）を実装。8方向テスト **`8/8 (100%)`**（`FWD 2.20s/0.10m`, `RIGHT 2.32s/0.13m`, `FAR_R 3.22s/0.08m`, `LEFT 2.74s/0.47m`、`OLD_v230` の `6/8` も上回る）。
  - **`JOG`・`SPR` 小股ステッピング解消**:
    - **`JOG` (`run_r1a`)**: 狭い `r=1.55m` 周回（`0.40G`）で `short=4/18 (0.16s/0.47m)` の小股乱れが出ていたため、レーンを **`r=2.65/2.90/3.15m`**（`v_cmd=2.25/2.45/2.65`, `lookAhead=0.52`, `fenceR=3.80`, `main.cpp` カメラ `±3.6/3.0m`）へ拡大。全3レーン **`short = 0/60`**。
    - **`SPR` (`sprint_r2`, MD5 `CC7313FBF1A0`)**: `sprint_r1c` は直線 `4.30 m/s` でも **`sl=0.84/1.24m (slA=41.0%), dt=0.20/0.28s (dtA=31.5%), short=9/16`** の非対称ハッチを起こしていたため、`train_sprint_r2_gpu.py`（`sym_w=6.0`・`s_dur<0.31s` / `s_len<lt-0.20m` 直接床ペナルティ・左右交互接地非対称ペナルティ）で 26 分 GPU 再学習。`it=360` で **直線 `4.30 m/s`: `sl=1.44–1.48m, dt=0.32–0.34s, min_sl=1.28m, min_dt=0.30s, short=0/11, slA=0.7%, dtA=2.7%, cross=0.0%`、`4.80 m/s`: `slA=0.1%`、全6体型20秒周回 `6/6`（`TallBroad 5.43 m/s`, `TallLean 5.30 m/s`）、段階減速停止 `4/6 → 6/6`**（旧 `sprint_r1c` は `sprint_policy_v260_bak.bin` 退避）。
  - **`TILT` 直立耐久強化（`FF2`）** (`MuJoCoSimulationCore.cpp`): 水平時 `gMag<=0.02` では `v2.6.0` と完全ビット一致（`FSM50` / `IMP_72` 退行ゼロ）。傾斜時は見かけ重力 `(gF, gL)` に対して膝屈曲＋足首（`8.0*gF/-6.0*gL`）・股関節（`1.2*gF/2.2*gL`）・体幹（`-0.70*gF/0.70*gL`）の前庭フィードフォワードを駆動し、直立耐傾斜角を **`FWD/BACK/LEFT/RIGHT: 2/2/4/4° → 8/8/10/10°`（`4×–5×`）** へ強化。
  - **FaceCapture `#3` HighQuality リアル顔統合** (`android_demo/tools/export_mpfb_with_fc3.py`): `\\TRUENAS\smb\FaceCapture\#3\HighQuality\mesh_uv.obj` から黒いネット帽・シャツ切れ端・極端な裏毛を幾何的に除去し、おでこ・両耳・首を含む顔メッシュ（`2,741` 頂点 / `4,399` 三角形）を MPFB2 素体・`short02` 髪へ隙間なく統合（計 **`10,813` 頂点 / `18,340` 三角形, `human_mesh.bin = 1,129,408 B`**）。不要な MPFB `eyes`/`eyebrows` 領域を **`512×512` 専用 `fc_face` タイル** へ再割当して `1024×1024` アトラス容量据え置き（追加 VRAM ゼロ）、MPFB 手/首肌トーン一致・口元限定リップ光沢（`0.34`）・両瞳ウェット角膜（`0.07`）・自然なマット肌（`0.48–0.64`）を Blender 6アングル＋ORM/Normal 目視確認後に配備。
- **v2.6.0 主な更新点（継承・開脚固まり解消＆3段階移動モード `RUN / JOG / SPR`）**:
  - **開脚立ち固まり解消** (`MuJoCoSimulationCore.cpp`): 実測で `impact_r12a` が **`15/72 (20.8%)`** のキック後に足を開いたまま静止（`fL=0.34–0.78m, v=0.00`）して `STUMBLE` に閉じ込められる原因を特定。直立静止かつ開脚が `0.45s` 継続した場合に足寄せ特化 `recoveryPolicy_`（`REC`）へ自動ハンドオフする処理＋`latScale = max(0.95, wS)`（`TallLean` の狭すぎる `0.28m` 判定補正）を実装。
    - 結果: **`IMP_72: 57/72 → 72/72 (100%)`**, `WIDE_STOP: 5/6 → 6/6`, `WIDE_IMP: 3/6 → 6/6`, 正確 C++ 再現 3バリアント FSM50 **`calm=50/0, crisp=48/0, subdued=46/4`（退行ゼロ）**。
  - **3段階移動モード `RUN` → `JOG` → `SPR`** (`SimulationBridge.h`, `MuJoCoSimulationCore.{h,cpp}`, `OverlayUI.{h,cpp}`, `VulkanRenderer.{h,cpp}`, `main.cpp`):
    - 従来の `RUN`（`run_r1a`, `2.45–3.05 m/s`, `r=1.55–1.99m`）を **`JOG`**（琥珀色）としてそのまま維持。
    - 新規学習 **`sprint_policy.bin`**（`sprint_r1c`, `DED4B7DAE1F4`, CMU `clips 9..13` `3.5–6.6 m/s` ＋ `Stocky` 実XML仕上げ）を **`SPR`**（朱色・`r=4.2–5.0m`, `3.80–4.30×hS`）として追加。直線 **`4.37 m/s`（`slA=0.4–3.1%`, `air=51–56%`, `rom=48.8/48.7°`, `cross=0.0%`）**、全 6 体型 20 秒連続周回 **`6/6` 無転倒**（`TallBroad 4.22 m/s`, `TallLean 3.78 m/s`）、**`0.50s` 段階減速（`2.0×hS`）→ `stop_r4a` 停止 `6/6` 無転倒**（`TallLean 4.89 m/s → 1.92s`）。`SPR` 時はカメラ追従クランプ（`±5.2m`）とシャドウ正射影範囲（`±5.5m`＋注視点追従）も自動拡大。
- **v2.5.0 主な更新点（継承・前庭・脊髄アーム反射）**:
  - **C++ 前庭・脊髄アーム反射** (`MuJoCoSimulationCore.cpp:1446–1480`): `STUMBLE && !inGetup` 時のみ、身長正規化した並進速度 `(vFwdN, vLatN)`・体幹傾き `(pTilt, rTilt)`・角速度 `(wF, wL)` から MuJoCo の実筋アクチュエータ（肩Y/X/Z・肘、`rawAct[9..12, 14..17]`）を駆動。`hardImpact`/`postGetup` 時は `baseGain=0.55`、穏やかな停止（`stopPolicy_`）時は `baseGain=0.28`、安静直立・歩行時は厳密に `0.0`（外力ゼロ・アニメーションゼロ）。
  - **実測改善（vs `v2.4.3`）**:
    - 方向正答率 `dir`: 標準 `0.00 → 1.00`（6体型: `IMP 0.04 → 1.00`, `REC 0.09 → 1.00`）
    - 初動（`0–0.70s`）肩角度: 6体型 `IMP shY 11.4→17.4° / shX 18.6→25.4°`（標準 `10.1→18.6° / 17.2→26.7°`）、`REC shY 14.9→19.1° / shX 18.6→28.2°`（標準 `15.8→20.4° / 18.0→28.1°`）
    - 肩肘ピーク筋力比（標準40方向 `0.75–1.95 m/s`）: `IMP 0.583→0.319 (-45%)` / `REC 0.745→0.345 (-54%)`、`40/40` 全生存
    - 6体型 `1.45*hS` 4方向: `IMP 24/24` / `REC 23/24`（退行ゼロ、`LATE cross=0.0%`）
    - 6体型 `WALK/RUN→STOP`（`stop_gain=0.35`）: `24/24`, `LATE cross 5.5% → 2.3%`, `dist=0.68m`, `st=0.86s`
    - 3バリアント `FSM50`: **`calm=50/50 (rf=0)`, `crisp=50/50 (rf=0)`, `subdued=46/50 (rf=4)`**
- **v2.4.0 → v2.4.3 主な更新点（継承・3波自律研磨 8.8h・XREA 4回逐次公開）**:
  - **`v2.4.0` (code=46)**: `impact_r10a`（`early=10.3/14.6°`, `dir=0.25`, `late x=0.0%/z=2.0°`）。
  - **`v2.4.1` (code=47)**: **`walk_r8b`**（`amp_policy.bin`, `3FF0C56810B5`）— **`CoT 19.36 → 13.05 (-32.6%)`**, `slA 3.8% → 0.5%`, `stA 4.2% → 1.7%`, `0.55 m/s: slA 10.9→6.7%, stA 11.1→0.0%`, `1.75 m/s: slA 1.9→0.6%, b55=0.0%`（旧 `walk_r7a` は `*_v230_bak.bin` 退避）。
  - **`v2.4.2` (code=48)**: `impact_r11_adapt`（`late shZ 31.8→4.2°, cross 5.0→0.0%, b55 17.5→0.0%, dir=0.50`、但し `fh_arch=1.28s`）。
  - **`v2.4.3` (code=49)**: **`impact_r12a`**（`impact_policy.bin`, `8A21F02810CF`）— **`fh_arch 1.28s → 0.16s`**, `surv=24/24`, `ws_stop=0.86s`, `ws_tp=10.6°`, `fh_min_tp=-10.1°`, `late x=0.0%/b55=0.0%/z=4.4°`（`r13a/b` / `recovery_r8a/b` の外生窓 RL は昇格なし）。
  - **`.so` 圧縮修正**: `lib*.so` を `ZIP_DEFLATED` 格納に戻し、APK を `22.3 MB → 17.4 MB (18,295,661 B)` へ軽量化。
- **v2.3.0 主な更新点（継承・`run_18h_polish_campaign.py` 4h11m 完了＋FSM修正）**:
  - **C++ FSM 到達停止修正** (`MuJoCoSimulationCore.cpp:1071, 1518`): `MOVE_TO_USER_TARGET` 距離 `<0.30m` 到達時に `IDLE` へ直行していたバグを `STUMBLE (hardImpact=false)` → `stopPolicy_` 経由へ修正＋接近最低速度 `1.35 → 0.90 m/s`（`WALK 1.35 m/s` でピンポン `pp=22 → 0`、停止距離 `1.74m → 0.63m`）。
  - **走行 `run_policy.bin` 全面刷新** (`run_r1a`, `C67807C1EA23`): 対称 `walk_r6` 起点＋`shZ` 内旋中立化 CMU 6–13＋速度連動肘/肩バンド＋逆位相腕振り＋周回旋回学習。`score 220.41 → 7.38 (-96.7%)`, **`cross 87.6% → 0.0%`**, **`add 66.9% → 0.0%`**, **`bent85 90.7% → 0.0%`**, `slA 38.1% → 6.3%`, `slN 0.75 → 0.86`, `min_rom 17.1° → 29.8°`, `HS 36–51° → 8.4–19.5°`, `falls=0/12`（全6体型周回含む）。
  - **腕交差修正 `recovery_policy.bin`** (`recovery_r4a`, `9BC4781874FC`): 起立出口 **`cross_ex 100.0% → 0.0%`, `bent55_ex 100.0% → 0.0%`, `add_ex 100.0% → 0.0%`, `minHD 0.10 → 0.46`**, キック **`cross_kk 50.5% → 0.0%`**（`24/24 exits, 32/32 kicks, end_ch 1.3° → 0.2°, settle_med 0.28s` 維持）。
  - **歩行/走行停止 `stop_policy.bin`** (`stop_r4a`, `4C4EF9EADBEB`): 実 `walk`/`run` 中途ハンドオフバンク学習。`score 70.93 → 44.88`, `steps 3.79 → 2.33`（`WALK 0.90: 1.8歩/0.35m/0.56s`, `1.35: 2.4歩/0.63m/0.78s`, `RUN 2.25: 4.6歩/1.69m/1.22s`, `Stocky 1.35: pp 4→0, tp +19°→+10.9°`）, `shZ 27.7° → 2.4°`, `16/16` nudges。
  - **歩行微研磨 `amp_policy.bin`** (`walk_r7a`, `E7C11CD56EA3`): `0.55 m/s` (`v 0.95→0.78, slA 18.0→10.9%, stA 15.0→11.1%`), `0.90 m/s` (`v 1.18→1.03, stA 19.1→13.6%`), `1.75 m/s` (`stA 3.7→0.3%, bent55 20.4→0.0%`), `eq_rmse 0.0286→0.0249`, `qacc 97.3→94.8`, `spd_err 0.288→0.169`。
  - **`impact_policy.bin` 自動ロールバック**: `impact_r9a` は `cross=0.0%, shZ=2.1°` を達成したが結合 `fsm50` が `50/50 → 49/50 (rf=1)` となったため自動検知して `impact_r8`（`C7A24202095D`）へ戻し、**最終 `fsm50 = 50/50 (rf=0)`** を維持。
- **v2.2.0 主な最適化（継承・動作・画質不変）**:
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
| `amp_policy.bin` | `walk_r12_upright` | `F2AD4E6E8C00` | 歩行 0.0–1.85 m/s。`sc9=20.74, chR_max=1.38° (全6体型 -0.2°〜-1.4°), chP=+1.2°〜+2.1°, hdR±0.6°〜±1.6°, drift=2.45°/s, slA=1.9%, stA=0.0%, hs=8.9/7.1°, eq_rmse=0.0208, qacc=101.5, cross=0.0%, W6=8/8`（旧 `walk_r8b` は `amp_policy_v270_bak.bin`） |
| `run_policy.bin` | `jog_biomech_r12_std` | `C0D40D1D14FD` | **`JOG`** 小走り・腕振り＆体幹刷新。`score 145.87, falls=0, t6=6/6 (lat=0.477m), laps_sh_dt=0, turn90=6/6, turn_ok=True, el=-84.5° (ROM 34.4°, fwd=-97.2°/bak=-66.8°), cross=2.4%` |
| `sprint_policy.bin` | `spr_biomech_r12_std` | `C96F6B6B0165` | **`SPR`** 全力疾走・腕振り刷新。`score 233.05, falls=0, t6=6/6 (lat=0.445m), std_v=4.08 m/s, el=-86.2° (ROM 12.6°), abdZ=65.8°, chZ=35.5°, cross=2.4%` |
| `jump_policy.bin` | `jump_diverse_v4` | `3A1CF8CB4C78` | **5種ジャンプ**（`HURDLE/VERT/TUCK/BROAD/SPIN180`、単一149D `obs[142:145]`）。`HURDLE WALK 6/6`・新規4静止ジャンプ無転倒着地 `23/24 (95.8%)` |
| `impact_policy.bin` | `impact_r12a` | `8A21F02810CF` | 被弾・強衝撃回復。`24/24` 生存、`fh_arch 1.28→0.16s`, `ws_stop=0.86s`, `ws_tp=+10.6°`, `fh_min_tp=-10.1°`, `late=x0.0%/b55=0.0%/z4.4°`（＋`v2.5.0` 前庭アーム反射で `dir 0.00→1.00`, `pk_fr -45%`） |
| `recovery_policy.bin` | `recovery_r4a` | `9BC4781874FC` | 起立後足寄せ・360°バランス。`23/24` (3var) / `24/24` (legacy) exits, `32/32 kicks, settle_med=0.28–0.32s, end_ch=0.2–0.5°`, `cross_ex/b55_ex/add_ex/cross_kk=0.0%`, `minHD=0.46`（＋`v2.5.0` 前庭アーム反射で `dir 0.00→1.00`, `pk_fr -54%`） |
| `narrow_policy.bin` | `narrow_v5_std` | `B797CF50481D` | **開脚→狭脚単一歩幅寄せ**（149D）。20斜め・横開脚 `fired 3/20→19/20, 1step 15/20, falls=0/20` |
| `stop_policy.bin` | `stop_v6_stk` | `722196CBAF08` | **3スタイル歩行/走行停止**（`obs[148]`：端正 / 深い膝 / 30°チェックストップ）。実アプリ16停止 `falls 1/16→0/16, mean_mv 3.40→2.50 (-26%), tiny15 -53%`、全48停止 `falls=0/48` |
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
1. **`PHYSHUMAN v2.6.0` Pixel 9a 実機目視確認**: 開脚立ち固まりが解消されて `IDLE` へ自然復帰すること、`RUN / JOG / SPR` 3段階切替（特に `SPR` 全力疾走と停止減速、追従カメラ・影）、ボール被弾時の前庭アーム反射、3バリアント起き上がりを確認する。
2. **`subdued_v6` の `CrouchStumble` 4件改善（`46/50 → 50/50`）**: 現状の `4` 失敗はすべて `CrouchStumble` 開始 `0.08s` での過大初速（`vF=+2.97 m/s, vL=-1.72 m/s`）による `rf=1`。他 5 床姿勢は 100% だが、CrouchStumble 時の初速抑制で完全 `50/50` が狙える。
3. **`walk_r8b` の `0.90 m/s` スタンス非対称（`stA=17.4%`）**: `walk_r9a`（15分・`cot_pen_w=0.065, sym_w=5.8`）では `cot` 過圧縮で `HS` が `10→17°`・`slA=58.4%` へ悪化し早期停止（`walk_r8b` の収束を確認済み）。再挑戦時は `cot_pen_w` を `0.045` 以下に抑え `0.90 m/s` 単独帯域の `stA` 罰を追加する。
4. **`run_r1a` の `Stocky` 旋回耐性を保った直立化・速度追従改善**: `run_r2a/r2b/w5/r3a/r3b` は直線 `spE=0.08–0.13` / `cp=7.7–13.1°` と大幅改善したが、全候補が `Stocky` 円周旋回（`r=1.55m`）で転倒したため `run_r1a` を維持中。
5. **単一 160D 起き上がり統合 & 複数体型/衣装 MPFB2 メッシュ展開**（詳細は [`TRAINING_PLAYBOOK_LESSONS.md`](./TRAINING_PLAYBOOK_LESSONS.md) §6）。
