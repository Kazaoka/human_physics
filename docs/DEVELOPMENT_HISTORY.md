# ユーザー指示・開発変遷ログ（DEVELOPMENT_HISTORY.md）

本プロジェクト（`F:\human_physics`）はローカル環境のみで開発されており Git 履歴を持たないため、初期立ち上げ（2026-11-11）からの**ユーザー指示・疑問・不具合報告と、それに対する設計判断・実装内容の変遷**を本ファイルに時系列で記録する。

> **運用ルール**: 今後のセッションでも、機能追加・仕様変更・UI変更・バグ修正・重要な設計回答を行った際は、必ず本ファイル末尾に新しいセクションを追記してから `backup_project.bat --no-pause` を実行すること。

---

## Phase 0 〜 Phase 9：人間物理シミュレーター基盤構築（2026-11-11）

- **初期ユーザー指示**:
  - 外部物理ライブラリ・外部Webライブラリ・アニメーションデータを一切使わず、身体構造・関節可動域・質量／慣性・筋トルク・床接触摩擦のみから全身運動を生成する C++20 + WebGL + WebSocket シミュレーターを段階的（Phase 0〜Phase 9）に構築する。
- **実装内容**:
  - **Phase 0〜1**: CMake 構成、自作JSON・Logger・Config、120 Hz 固定ステップ `SimulationController`、WinSock2 HTTP/WebSocket サーバー、WebGL 3Dデバッグレンダラ（30 Hz スナップショット補間）。
  - **Phase 2A〜2F**: 3D数学（`Vec3`, `Mat3`, `Quaternion`）、`RigidBody` 落下と床クーロン摩擦（`FloorContactSolver`）、偏心荷重トルク（`Cross(r, F)`）、1-DOF `RevoluteJoint`（陰的ダンピングPDモーター＋制限角度）、片脚3関節接地、下半身重心（COM）と2D凸包支持多角形（`computeSupportPolygonAndLoads`）。
  - **Phase 3〜9**: 16剛体・15関節の `FullBodyStandScenario` による35秒以上の自立立位と横押し外乱からの無踏み出し回復、「目（0s）→ 頭（0.10s）→ 胸（0.20s）」の時間差視線追従、2リンク＋手首の右腕IKと保持判定（`< 0.025 m`）、5サブフェーズ単一歩、連続歩行と到着後安定化、実行時パラメータ更新、決定論的コマンド記録・再生。

---

## Phase A 〜 Phase I：階層型認知エージェントと障害物・移動目標対応（2026-11-11〜11-12）

- **ユーザー指示（最終目標の再定義）**:
  - 座標の直接カンニングを禁止し、「知覚（FOV・遮蔽）→ 世界モデル（速度推定・不確実性）→ 作戦計画（コスト評価・先読み迎撃・障害物迂回）→ 全身制御 → 関節トルク」の階層型認知パイプラインを構築する。
- **ユーザーからの観察・改善指示と対応**:
  1. **「移動時に移動方向を向かず、後方ターゲットに対しても後ろ向き・横向きに歩いてしまう」**
     - その場旋回ステップ（Turn-in-Place）を導入し、大きな角度差があるときは足を踏み替えて全身の向き（`bodyYawRad_`）を回頭させるよう修正。
  2. **「足の着地予定を示す水色の長方形が、足の向きに合わせて回転していない」**
     - `nextFootTargetYawRadians` をスナップショットに出力し、`web/debug_renderer.js` で着地予定枠とつま先ティックを回転描画するよう修正。
  3. **「膝くらいの低い位置（Z=0.45m）にターゲットを置くと、近づいた後に手を伸ばさず周囲を回り始める」**
     - 静止目標に対する不要な立ち位置上書きを止め、`crouchDepthMeters_`（膝・股関節屈曲＋上体前傾によるしゃがみリーチ）を実装。

---

## Phase J ＆ 人間らしい動作・UI・配布環境の洗練（2026-11-12〜11-18 / 〜v0.1.21）

- **Phase J（個人差プロファイル `HumanProfile` の導入）**:
  - 体格・セグメント質量・慣性テンソル・角度／角速度依存の筋力曲線・関節可動域・運動スキルを一般化した `HumanProfile` と9種の初期プリセット、および `PhysicalCapabilityFeedback`（筋力飽和度や片脚支持余力の作戦プランナへの還流）を実装（プロファイル名による条件分岐を禁止し物理値から行動差を創発）。
- **UI整理と一般向け解説ガイドの作成**:
  - **指示**: 「UI要素が増えすぎてわかりにくくなったため重要でないものを整理したい」「ランダム連続デモボタンが欲しい」「一般人に仕組みがわかる図解入りHTML『左手で触りたいおじさんの作り方』を作ってほしい」
  - **対応**: 初期テスト用表示を隠し、主要4セクション＋テレメトリ9項目に整理。`set_random_demo`（到達または見送りごとに次のランダム3D目標へ自動遷移）と、SVG図解＋実画面スクリーンショット入りの `web/guide.html` を作成。
- **10連続ランダムターゲット調査と到達率改善**:
  - **指示**: 「最大10回ランダムテストを回し、あきらめた原因を調べて改善してほしい」「歩幅をもっと人間らしく広くし、肘が横に張る動きを直したい」
  - **対応**: 原点依存バイアス・高所ターゲットの3D球面スタンドオフ・筋力限界内のしゃがみ深さ制限を修正して `10/10` 到達を達成。さらにコンパス歩容の大股ストライドと、脇の下に自然に収まる2段階前腕整列IKを実装。
- **Windowsインストーラー化とデスクトップアプリ体験（〜v0.1.10）**:
  - **指示**: 「別PCで動くインストーラーと自動バージョン更新仕組みを作って」「起動時にブラウザが自動で開き、閉じたら自動終了するデスクトップアプリのようにしたい」「ブラウザを閉じても終了しないことがある」
  - **対応**: `/MT` 静的リンク、`VERSION` ＋ `installer/build_installer.ps1`（Inno Setup 連携）、専用アイコン、多重起動時の既存サーバータブオープン、および外部プロセスの誤接続に影響されない 1 Hz ハートビート＋`client_bye` 生存監視を実装。
- **3D回転ボックス描画と Walk / Jog / Run・全身協調ディテール（v0.1.10〜v0.1.21）**:
  - **指示と対応の積み重ね**:
    1. *「頭や上半身の箱が回転して見えない」* → 全16剛体の3軸姿勢フレーム（`center`, `axes`, `halfExtents`）出力と `pushOrientedBox` 描画へ刷新。
    2. *「歩行速度を滑らかにし、急ぐ時は小走り（Jog）や走り（Run）もしたい」* → 連続巡航速度制御、SLIP膝バネ、および仮想支持力 `0 N` の純放物線空中期を持つ `Walk` / `Jog` / `Run` を実装。
    3. *「足が伸び切った時に骨軸まわりにクルクル回る／前傾や膝伸展が足りない」* → 大腿・下腿の骨軸ツイスト整列トルクと走行・減速前傾を導入。
    4. *「骨盤と肩の逆位相回転、腕の後方引き、しゃがみ・立ち上がりの腕の予備動作（APA）、引き戻しのない素早いリーチ、高所での肘逆折れ防止、旋回しながらの1歩目発進を入れたい」* → すべて物理制御として実装し、逆折れフレーム `0` を検証。
    5. *「ターゲット接近時に視線が見失うことがある／頭がブルブル震えることがある」* → 位置積分直後の **前庭動眼反射（VOR）視線再計算** と、脊椎・首関節の `setPointConstraintOnly(true)` 3D姿勢制御化により視線誤差 `< 0.00001°`・チャタリング `0` を達成。
    6. *「極端にせっかちな人と、極端にのんびりした人のプリセットを追加して」* → `BehaviorProfile::paceScale` を導入し、`ExtremelyImpatient` と `ExtremelyLaidBack` を追加（全11種）。

---

## 犬（わんこ）モード新設・4リンク指行性化・日本語UI全面対応（2026-11-18〜11-19 / v0.1.22〜v0.1.27）

- **v0.1.22：犬クラス（`DogQuadrupedScenario`）の新設とキャラクター切替統合**
  - **指示**: 「人間とは別に、片方の前足でターゲットに触れる犬の動きをシミュレートしたい。このツールを拡張する案Aで進めたい」
  - **対応**: `DogQuadrupedScenario`、`SimulationController` の `CharacterSpecies`（`set_species` WebSocketコマンド）、および WebUI 先頭の「人間（おじさん）⇄ 犬（わんこ）」切替を実装。前足を上げる前に残る足の支持多角形へ重心を移す予備動作と、高さに応じた3姿勢＋上限超過時の見送りを構築。
- **v0.1.23：本物の犬の自然な動きへ近づける段階的改善（Phase D1〜D5）**
  - **指示**: 「現在の犬の動きを本当の犬の自然な動きにもっと近づける計画を立て、実装まで進めてほしい」
  - **対応**: ①前肢後方エルボー・後肢前方スタイフル＆手首スナップ、②速度リップルのない連続位相オシレータ（4拍子Walk・対角Trot・放物線空中期付きGallop）、③旋回時の3分割脊椎C字しなり（最大約16°）と向心バンク内傾、④お尻高めのプレイバウ・腰を落とすお座り＆弧を描くお手・左前足を胸前に畳む後足立ち、⑤VOR視線・約8°の首かしげ・感情＆慣性連動テール・移動ターゲット＆障害物迂回（`setup_final_scenario`）の犬モード統合を実装。
- **v0.1.24：「かかとが接地しすぎ」問題の解消（4リンク指行性・22剛体化）**
  - **指示**: 「犬の時にかかとが接地しすぎだと感じたがどうか？ → それを踏まえて改善してほしい」
  - **対応**: 従来の全長 `12.8 cm` の水平足裏ボックスを廃止し、各脚を `上腕/大腿 -> 前腕/下腿 -> パスターン/中足骨 -> コンパクト肉球パッド(5.6 cm)` の **4リンク（計22剛体・21関節）** へ拡張。立位・Walk・Trot・Gallop・プレイバウでは丸い肉球のみで接地して**かかと（飛節：Hock）が床から約 `13.5 cm` 空中に浮き**、お座り・後足2本立ちの時のみ飛節を床へ下ろして広い支持基底（余裕 `~6.7 cm`）を作る指行性⇄蹠行性切り替えを実現。
- **v0.1.25：UIの日本語話者向け全面ローカライズと解説ガイド再構築**
  - **指示**: 「UIを日本語話者向けに変更して、解説ガイドの中身も現在の実装に合わせて作り直してほしい」
  - **対応**: `web/index.html`, `web/app.js`, `web/debug_renderer.js`, `web/style.css` の全見出し・ボタン・11種プロファイル・ツールバー・9項目ステータス・応答表示を自然な日本語へ統一。`web/guide.html` も人間16剛体＋犬22剛体（指行性SVG図解入り）・11種個性・総合シナリオ対応へ全面刷新。
- **v0.1.26：ガイド文字色修正 ＆ せっかち設定時の犬の沈み込み・転倒・不自然な起き上がり修正**
  - **指示**: 「ガイドの強調文字が背景と混ざって読めない。また犬モードでせっかちにすると胴体が沈み込みすぎ、稀に倒れ、倒れた時も足が床についたまま体が強引に起き上がるのが不自然」
  - **対応**: ① `web/guide.html` の濃紺ヒーロー背景上の `<strong>` を高コントラスト色（`#fde047`）に修正。②遊脚追従速度上限を `6.2 m/s` に引き上げ `referenceCenter_` を実重心から `8.5 cm` 以内に結合して高速走行時の脚遅れによる胴体沈み込みを根絶。③旋回時の遠心横転防止速度上限（$v|\dot{\psi}| \le 2.65\text{ m/s}^2$）を導入。④接地足の水平ピン留め力を撤廃して実床摩擦に委ね、強い横押しや傾き時には浮かせた前足を即座に下ろして胴体真下へ足を踏み替える **Catch-Step リカバリー**を実装（10連続Impatientストレステスト `10/10` 達成）。
- **v0.1.27：犬の頭部・マズル分離と目の視認性改善 ＋ 引き継ぎドキュメント整備**
  - **指示**: 「わんこの目の位置がわかりにくいので、マズルを分けて描くなど頭の形を変えて目の位置がわかるようにしたい」「ローカル専用でGit履歴もないため、`SPECIFICATION.md` 等の引き継ぎ用ファイルを作ってバックアップZIPに含め、今後のやりとりも反映されるようにしてほしい」
  - **対応**: ①犬の頭部を `Head`（頭蓋部）＋クリーム色の `Muzzle`（マズル）＋黒い `Nose`（鼻先）＋立ち耳 `Ear` ＋麻呂眉 `Brow` ＋黒目＆視線追従ハイライト `EyeBall` / `EyePupil` に分割し、額段前面の非遮蔽位置に視線原点を配置。② `docs/SPECIFICATION.md`, `docs/DEVELOPMENT_HISTORY.md`, `docs/HANDOVER.md` およびワークスペース常駐指示 `AGENTS.md` を作成し、バックアップZIPに同梱＆今後の変更時に自動更新される運用を確立。

---

## v0.1.28：犬種・体型プロファイル（大型犬・小型犬・ダックスフント・ブルドッグ等）の実装（2026-11-19）

- **ユーザー指示・背景**:
  - 「わんこのプロファイルに体型の違いを加えたい。例えば、大型犬、小型犬、ダックスフント、ブルドッグは各部の大きさ、重さ、力の強さが違い、これらが動きにどんな影響を及ぼすかをシミュレートしたい」
- **原因・設計判断**:
  - 犬種名によるハードコード分岐を行わず、`DogProfile` 構造体に体幹長・幅・胸深・頭蓋／マズル寸法・耳形状（立ち耳／垂れ耳）・4リンク脚セグメント長・スタンス幅・部位別質量・部位別筋力倍率を定義し、物理法則（フルード数スケーリング $v \propto \sqrt{L}, f \propto 1/\sqrt{L}$、横転安定コーン $a_{\text{lat}} \propto W/H$、前躯質量比と胴長／脚長比に基づく後足立ち可否・上限角、実接触支持多角形による重心移動判定）から行動差を創発させる設計とした。
- **主な変更ファイルと内容**:
  - `src/sim/dog_quadruped.hpp` / `src/sim/dog_quadruped.cpp`：`DogProfile` と9種の犬プリセット（`StandardDog`, `LargeDog`, `SmallDog`, `Dachshund`, `Bulldog`, `ExtremelyImpatient`, `ExtremelyLaidBack`, `StrongSymmetric`, `WeakSymmetric`）およびカスタム `HumanProfile` からの連続変換を実装。体格に応じた複合頭部（長吻・短吻・垂れ耳）と `coatStyle` 出力を追加。
  - `src/sim/simulation_controller.hpp` / `src/sim/simulation_controller.cpp`：`applyDogProfilePreset`、犬種体格に応じたランダム目標Z範囲・総合シナリオ高さ・フルード速度連携を実装。
  - `web/index.html`, `web/app.js`, `web/debug_renderer.js`, `web/guide.html`：犬モード時の9種プロファイル動的切替、5種類の犬種別毛色パレット（柴・ゴールデン・トイ・ブラック＆タン・ブルドッグ黒マスク）、体高・体長・体重・最高到達高のリアルタイム表示、解説ガイド第5章の犬種比較解説を追加。
  - `tests/test_physics.cpp`：`testDogBreedProfiles()` を新設し、5犬種間の体高・体長・前重心比・走行最高速度・70N横押し変位・高所到達可否（`z=0.98m` での大型犬／標準犬の成功と小型犬／ブルドッグの見送り、`z=0.79m` でのダックスフントのミーアキャット立ち成功と小型犬の見送り）を自動検証。
- **検証結果**:
  - 全3 CTestスイート（`Phase0UnitAndIntegrationTests`, `Phase2AMathUnitTests`, `Phase2BRigidBodyDropTests`）および `testDogBreedProfiles` が 100% PASS。WebGL 実画面にてダックスフント・ブルドッグ等の3D外観と動作を確認。

---

## 今後の追記テンプレート

```markdown
## vX.Y.Z：<変更タイトル>（YYYY-MM-DD）
- **ユーザー指示・背景**: ...
- **原因・設計判断**: ...
- **主な変更ファイルと内容**: ...
- **検証結果**: ...
```

## 2026-12-13 ? phc_motion_sim: Pareto gate, rejected candidates, default correction
- User intent: autonomously find non-flagged unnatural motion (e.g. head yaw swaying while walking), research human gait/get-up science, and stop local reward patches from breaking other behaviour.
- Added (phc_motion_sim/train): audit_biomechanics.py (CMU-referenced head/gaze, twist, step width, swing clearance, 9-region deviation), pareto_gate.py / pareto_gate_getup.py (fixed battery, HARD: no fall, 7/7 morph, push>=7/8, getup 30/30; SOFT: CMU distance, no regression), train_amp_mc_gpu.py / train_getup_mc_gpu.py (multi-critic, experimental, not adopted), train_amp.py clean-reference option.
- Findings: AMP reference set included a figure-8 turning clip (large head yaw) and baseball clips; discriminator collapsed (D(r/f) ~ +0.84/-0.90). VOR-gaze candidates cut HeadYaw 3-8x but lost 220N push robustness.
- Gate results: amp_gaze_v37_eq push 3/8, v38 5/8, clean_v39 6/8, clean_v40 0/8 -> all REJECTED. Champion stays amp_rocker_v31_eq (8/8) + getup_fresh_v16 (30/30).
- Correction: commit 1c3765a had wrongly set amp_gaze_v37_eq as default (it fails the gate). Defaults reverted to amp_rocker_v31_eq in viewers/eval scripts; README corrected.
- Unresolved: swing_clear metric reads ~200 mm vs CMU ~60 mm and did not respond to a clearance penalty, so the metric definition itself needs verification before trusting it.
- Version: C++ simulator VERSION unchanged (this work is in phc_motion_sim only).

## 2026-12-16 ? phc_motion_sim: Fixed push-test control rate, Pareto-Gate ACCEPT of amp_v42_hybrid (+29.6%)
- Root-cause findings:
  1. Fixed pareto_gate.py push_test bug (was running range(10) = 20 Hz / alpha=0.14 instead of simulator's 50 Hz PHYSICS_SUBSTEPS=4 / MUSCLE_ALPHA=0.125). Under exact simulator constants, v31/v37/v39/v40 all pass 8/8 up to 340-1000 N (no push regression).
  2. Verified swing_clear_mm metric against CMU foot-min-z distributions (CMU >=40mm mean 102.2mm vs policy 206.2mm); fixed pen_swing from tiny quadratic (~0.029) to linear 10cm scale.
  3. Identified exact Run.region_dev bottleneck: elbows stayed at -63 deg during Run vs CMU -99 deg (natural runner's arm-inertia flexion). Added steady-gated speed-proportional elbow flexion + --clean-ref pre-calibrated discriminator.
- Gate results:
  - amp_v42_hybrid: pareto_gate.py ==> ACCEPT (falls=0, morph=7/7, push=8/8, soft_total 48.00 -> 33.79 = +29.6% gain, ZERO soft regressions, ZERO [ALERT] regions at Walk & Run!).
  - getup_mc_v21: REJECT (stand=1.8% under fresh multi-critic warmup) -> retained getup_fresh_v16 (30/30, soft_total=5.81).
- Integration records (amp_v42_hybrid + getup_fresh_v16):
  - 18s Tackle Sequence: Stayed upright through 150N trip + 280N shove + 520N tackle (Dist=34.8m, sat=0.23%).
  - 2v2 132-DOF Match: Blue 1 - 1 Red, Blue/RedTouch 100%, SurvNoFall=[100%, 88%, 88%, 100%], qacc=126.5, sat=0.25%.
  - Live Baseball Play: Catch 100% (6/6), Throw 100% (6/6), Surv 100% (6/6), MeanDist1B=0.65m, sat=0.14%.
- Modified files: .gitignore, phc_motion_sim/README.md, phc_motion_sim/view_amp_autonomous.bat, phc_motion_sim/train/{pareto_gate.py,audit_biomechanics.py,audit_naturalness.py,eval_amp.py,eval_getup_recovery.py,eval_2v2_sports_match.py,eval_baseball_live_play.py,train_amp_gpu.py,train_amp_hybrid.py,champion_amp.json}, checkpoints/amp_v42_hybrid/amp_policy.bin.


### 2026-12-16 (02:05–06:00 JST) — 4-Hour Autonomous Improvement Loop: `amp_v45_hybrid` Pareto-Gate Champion (`soft_total: 48.00 → 33.79 → 20.76`, `-56.8%` vs baseline)
- **User Intent**: Run a continuous 4-hour pure-physics autonomous improvement loop gated strictly by zero-blind-spot Pareto gates (`pareto_gate.py`, `pareto_gate_getup.py`) with zero animation playback and zero physics cheating.
- **Walk/Jog/Run AMP Breakthrough (`amp_v45_hybrid` — ACCEPT)**:
  - Replaced ineffective centimeter-scale quadratic penalties on `StepW` / `SwingClear` with `steady`-gated linear 10cm scaling (`clamp((x - cap)/0.10, 0, 1.5)`), added clean straightaway-filtered CMU reference (`--clean-ref`, clips 6..13) with pre-calibrated discriminator, and tightened `smooth_mult_g` / `qacc_tgt_g` in `train_amp_gpu.py` & `train_amp_hybrid.py`.
  - Progression on `pareto_gate.py`: `amp_rocker_v31_eq` (`48.00`) → `amp_v42_hybrid` (`33.79`, `+29.6%`) → `amp_v43_eq` (`27.34`, `+19.1%`) → **`amp_v45_hybrid` (`20.76`, `+24.1%` over `v43_eq`, `-56.8%` vs `v31`)** with `falls=0`, `morph=7/7`, `push=8/8` (up to `340N`), **ZERO `[ALERT]` body regions** on Jog & Run (`Run`: `Shoulders 0.65, Hips 0.60, Elbows 0.53, Ankles 0.41`), `Walk StepW=11.0cm`, `SwingClear=95.0mm`, `HeadYaw std=2.9°`, `Run SwingClear=95.2mm` (CMU `94.5mm`), `toeOff=24.8%` (CMU `24.5%`).
  - Follow-ups `amp_v46/v47/v48/v49_hybrid` were strictly REJECTed by `pareto_gate.py` (`24.29 / 26.17 / 31.03 / 25.36`), preserving `amp_v45_hybrid` (`20.76`) as champion.
- **Get-Up Exploration (`getup_v22..v26`)**:
  - Identified two key failure modes when fine-tuning `getup_fresh_v16` on GPU: (1) enforcing `--sym-weight > 0` on mirror-symmetric floor poses (`Supine/Prone/AllFours`) mathematically forbids asymmetric leg-tuck/roll strategies, and (2) decaying `std < 0.035` clips PPO surrogate gradients while `l2c2` flattens the actor. Because `v22..v26` did not beat `getup_fresh_v16` on CPU MuJoCo `pareto_gate_getup.py`, **`getup_fresh_v16`** (`std6=6/6`, `morph30=30/30`, `soft_total=5.81`) remains the strictly Gate-Accepted Get-Up champion.
- **Integration Verification (`amp_v45_hybrid` + `getup_fresh_v16`)**:
  - `eval_getup_recovery.py --tackle-test`: `150N Foot-Trip StayedUp=True | 280N Shove StayedUp=True | 520N Tackle Knockdown=False | Dist=33.8m | end_pz=0.92m | sat=0.08%`.
  - `eval_2v2_sports_match.py` (132 active DOF): `BlueTouch=87.5% | RedTouch=100.0% | Score: Blue 2 - 0 Red | LiveGetUps=7 | sat=0.51%`.
  - `eval_baseball_live_play.py`: `Catch=100.0% (6/6) | Throw=100.0% (6/6) | Surv=100.0% (6/6) | MeanDist1B=0.59m | sat=0.25%`.
- **Modified files**: `.gitignore`, `docs/DEVELOPMENT_HISTORY.md`, `phc_motion_sim/view_amp_autonomous.bat`, `phc_motion_sim/train/{train_amp_gpu.py,train_amp_hybrid.py,train_getup_goal_gpu.py,eval_amp.py,eval_getup_recovery.py,eval_2v2_sports_match.py,eval_baseball_live_play.py,audit_naturalness.py,audit_biomechanics.py,champion_amp.json}`, `phc_motion_sim/train/checkpoints/amp_v45_hybrid/amp_policy.bin`.


### 2026-12-16 (06:03–13:45 JST) — 8-Hour Autonomous Get-Up Redesign: `getup_es_v21` Pareto-Gate Champion (`soft_total: 5.81 → 2.39`, `-58.9%`, `qa_rise: 163.9 → 98.7`, `minMaxKnee: 50.7° → 108.7°`, `bridge: 57 → 0`)
- **User Intent**: Spend 8 hours autonomously rethinking and improving pure-physics humanoid get-up from first principles to achieve genuinely human-like rising motion.
- **Root-Cause X-Ray Diagnosis (`audit_getup_biomechanics.py`)**:
  - Diagnosed 4 structural failure modes in `getup_fresh_v16`: (1) robotic `1.1–1.3s` spring-launch (`qa_rise = 163.9`, `p95v_rise = 7.72 rad/s` vs CMU `21.7 / 2.15`), (2) straight-leg `50.7°` pike on `ProneFaceDown` & `AllFours`, (3) `CrouchStumble` backward bridge (`57` frames), and (4) GPU Warp vs CPU MuJoCo 4.1.0 multi-contact solver sim2sim gap.
- **Two-Stage Architecture Breakthrough**:
  - **Stage 1 (`train_getup_human_gpu.py`)**: Built a human-tempo, half-kneel/3-point-plantar-sole, chest-first, anti-arm-windmill GPU trainer with live CPU MuJoCo 4.1.0 `6/6 + 30/30` checkpoint gating → promoted **`getup_human_v12`** (`soft_total: 5.81 → 4.89`, `minMaxKnee: 50.7° → 119.7°`, `bridge: 57 → 4`, `6/6`, `30/30`).
  - **Stage 2 (`train_getup_cpu_es.py` — 16-Core Direct CPU MuJoCo 4.1.0 OpenAI-ES, ZERO Sim2Sim Gap)**: Directly optimized the exact non-differentiable CPU MuJoCo 4.1.0 naturalness + biomechanical X-ray objective across 16 parallel CPU cores with hard `6/6` on BOTH `audit_naturalness` AND `audit_getup_biomechanics` (`goal_yaw=0`) + `30/30` multi-morph verification → promoted **`getup_es_v18`** (`soft_total = 2.40`) → **`getup_es_v21`** (**`soft_total = 2.39`**, **`-58.9%`** vs `v16`!).
- **Final Verified Metrics (`getup_es_v21`, 100% pure physics `0.0 N` external force)**:
  - `std6 = 6/6`, `xr = 6/6`, `morph30 = 30/30`.
  - **7 of 8 Pareto-Gate soft metrics at ideal `z = 0.00`**: `flat = 96.1%`, `full_sole = 93.4%`, `foot_tilt = 7.4°`, `bangs = 2.7`, `slip = 0.15`, `rev_hz = 1.09/s`, **`HF > 3Hz = 13.9%`** (beats real human CMU `17.8%`!).
  - **Human-tempo rising & anatomy**: `t_stand = 1.92–2.88s` across all 5 floor poses (`Supine 1.92s, Prone 2.18s, RightSide 2.36s, AllFours 2.58s, LeftSide 2.88s`), `qa_rise = 98.7` (`-40%` vs `163.9`), `qa_stand = 14.5`, **`minMaxKnee = 108.7°`** (`108.7°–127.9°` across all 6 poses), **`bridge = 0`**, active hand support (`48–106` steps).
  - Integration (`amp_v45_hybrid` + `getup_es_v21`): `eval_2v2_sports_match.py` (`LiveGetUps=7`, `Blue 1-0 Red`, `RedTouch=100%`, `BlueTouch=87.5%`), `eval_baseball_live_play.py` (`Catch=100%`, `Throw=100%`, `Surv=100%`), `eval_getup_recovery.py --tackle-test` (`150N/280N/520N StayedUp=True`, `Dist=33.8m`).
- **Modified/Added files**: `.gitignore`, `docs/DEVELOPMENT_HISTORY.md`, `phc_motion_sim/train/{audit_getup_biomechanics.py,train_getup_human_gpu.py,train_getup_imitation_gpu.py,train_getup_cpu_es.py,audit_naturalness.py,eval_getup_recovery.py,eval_2v2_sports_match.py,eval_baseball_live_play.py,champion_getup.json}`, `phc_motion_sim/train/checkpoints/getup_es_v21/getup_policy.bin`.


### 2026-12-16 (19:06–20:05 JST) — Dual 16-Core Direct CPU ES Breakthrough: `getup_es_v22` (`soft_total: 2.39 → 2.26`, `qa_rise: 98.7 → 75.3`) + `amp_es_v51` (`soft_total: 20.76 → 10.46`, `-49.6%`, L/R Asym `0.2–2.1%`)
- **User Intent**: Further improve ALL motions — centered on Get-Up, plus Walk/Jog/Run — maintaining 100% pure MuJoCo physics (`0.0 N` external force) and strict Pareto-gate non-regression.
- **Root-Cause & Architecture Upgrades**:
  1. **Get-Up (`train_getup_cpu_es.py` → `getup_es_v22`)**: Added 4 worst-case morphology guards (`Weak 0.75x RightSide/Supine`, `Heavy 1.32x Prone`, `Small LeftSide`) directly inside the 16-core CPU MuJoCo 4.1.0 OpenAI-ES fitness loop + tuned `qa_rise` / `p95v_rise` / `minMaxKnee` weights so ES optimizes rising calmness without ever sacrificing `30/30` multi-morph generalization.
  2. **Walk / Jog / Run (`train_amp_cpu_es.py` → `amp_es_v51`)**: Built a new 16-core Direct CPU MuJoCo 4.1.0 OpenAI-ES trainer for autonomous locomotion (`OBS=149D`, `ACT=33D`) targeting the exact `pareto_gate.py` & `audit_biomechanics.py` CMU biomechanics objective, guarded by explicit L/R symmetry (`hip_asym`, `knee_asym`, `arm_asym`, `stance_ratio`, `maxAsym <= 10%`) and single-metric non-regression constraints.
- **Final Verified Metrics (100% Pure Physics `0.0 N` External Force)**:
  - **Get-Up Champion `getup_es_v22` (`pareto_gate_getup.py --promote` ACCEPT)**:
    - `std6 = 6/6`, `xr = 6/6`, `morph30 = 30/30`.
    - **`soft_total = 2.26`** (`-5.6%` vs `getup_es_v21` `2.39`; **`-61.1%`** vs `getup_fresh_v16` `5.81`).
    - **`qa_rise = 75.3`** (vs `v21` `98.7`, `v16` `163.9`), **`p95v_rise = 4.81 rad/s`** (vs `v21` `5.59`), `t_stand = 2.44–3.30s` across all 5 floor poses, `minMaxKnee = 94.8°`, `bridge = 0`, `HF > 3Hz = 12.8%` (every pose `<15%`, beating CMU `17.8%`), `flat = 95.6%`, `full_sole = 92.1%`, `tilt = 6.9°`, `rev = 1.08/s`, `qacc = 78.1`.
  - **Walk / Jog / Run Champion `amp_es_v51` (`pareto_gate.py --promote` ACCEPT)**:
    - `falls = 0`, `morph = 7/7`, `push = 8/8` (260N 8-dir), **ZERO `[ALERT]` body regions**.
    - **`soft_total = 10.46`** (**`-49.6%`** vs `amp_v45_hybrid` `20.76`; **`-78.2%`** vs `amp_rocker_v31_eq` `48.00`!).
    - **Walk 1.4 m/s** (`sum = 3.46` vs `5.74`): `HeadYaw std=3.7°`, `ThoraxTwist=8.9°` (CMU `9.2°`), `ArmLegAntiPhase=+0.94` (CMU `+0.93`), `StepW=7.3cm` (CMU `6.1cm`), **`L/R Asym = 1.0/0.3/0.6%`**, `qacc=63.0`, `HF=9.1%`.
    - **Jog 2.4 m/s** (`sum = 4.00` vs `6.27`): `HeadYaw std=4.3°`, `ChestPitch=+10.3°`, `ThoraxTwist=7.9°` (CMU `7.8°`), `StepW=8.5cm` (CMU `9.7cm`), **`L/R Asym = 0.9/0.4/0.5%`**, `qacc=115.0`, `HF=13.3%`.
    - **Run 3.4 m/s** (`sum = 3.00` vs `8.74`): `HeadYaw std=4.4°`, `ChestPitch=+13.2°`, **`ThoraxTwist=6.2°` (CMU `6.2°` exact!)**, `StepW=11.4cm` (CMU `10.6cm`), **`L/R Asym = 0.2/2.1/2.1%`**, `qacc=124.8`, `HF=14.9%`.
  - **Integration Suite (`amp_es_v51` + `getup_es_v22`)**:
    - `eval_getup_recovery.py --tackle-test`: `150N Foot-Trip StayedUp=True | 280N Shove StayedUp=True | 520N Tackle Knockdown=True -> HandGetUp&Resume=True (hands=True) | Dist=25.2m | sat=0.99%`.
    - `eval_2v2_sports_match.py` (132 DOF): `BlueTouch=100.0% | RedTouch=100.0% | LiveGetUps=2 | TeamSep=1.20m | qacc=123.0 | sat=0.64%`.
    - `eval_baseball_live_play.py`: `Catch=100.0% (6/6) | Throw=100.0% (6/6) | Surv=83.3% | MeanDist1B=0.63m | qacc=92.0 | sat=0.49%`.
- **Modified/Added files**: `.gitignore`, `docs/DEVELOPMENT_HISTORY.md`, `phc_motion_sim/view_amp_autonomous.bat`, `phc_motion_sim/train/{train_getup_cpu_es.py,train_amp_cpu_es.py,eval_amp.py,eval_getup_recovery.py,eval_2v2_sports_match.py,eval_baseball_live_play.py,audit_biomechanics.py,audit_getup_biomechanics.py,audit_naturalness.py,champion_getup.json,champion_amp.json}`, `phc_motion_sim/train/checkpoints/getup_es_v22/getup_policy.bin`, `phc_motion_sim/train/checkpoints/amp_es_v51/amp_policy.bin`.


### 2026-12-16 (19:57–20:32 JST) — Zero-I/O CPU+GPU Full-Utilization Pipeline (`CPU 90–96%` + `GPU 91–95%`) & New Get-Up Champion `getup_es_v23` (`soft_total: 2.26 → 2.11`, `-6.4%`, `qacc: 78.1 → 74.5`, `HF: 12.8% → 12.4%`)
- **User Intent**: Eliminate low CPU & GPU utilization during training and run full simultaneous CPU+GPU training (Option 2) to further improve motion quality.
- **Performance & Architecture Fixes**:
  - Eliminated all per-candidate disk I/O and XML re-parsing in `train_getup_cpu_es.py` by adding in-memory `pol: dict` + cached `model/data` support to `audit_naturalness.py` and `audit_getup_biomechanics.py`.
  - Fixed BLAS thread oversubscription (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`) in `train_getup_cpu_es.py` & `train_amp_cpu_es.py`, and parallelized `eval_morph30` across the worker pool.
  - Added `--init-bin` + 25-iter critic warmup to `train_getup_human_gpu.py`.
  - Verified simultaneous **CPU 90.0–95.7%** (i5-13400F 12-worker zero-I/O ES) + **GPU 91–95%** (RTX 3060 Ti 4096+2048 env Warp PPO, `5.1/8.2 GB VRAM`, `59°C`).
- **Final Verified Metrics (`getup_es_v23`, `pareto_gate_getup.py --promote` ACCEPT)**:
  - `std6 = 6/6`, `xr = 6/6`, `morph30 = 30/30` (100% pure physics `0.0 N`).
  - **`soft_total = 2.11`** (`-6.4%` vs `getup_es_v22` `2.26`; **`-63.7%`** vs `getup_fresh_v16` `5.81`).
  - **`qacc = 74.5`** (vs `v22` `78.1`), **`HF > 3Hz = 12.4%`** (SupineFaceUp **`10.5%`**), `rev = 1.06/s`, `flat = 95.7%`, `full_sole = 93.4%`, `tilt = 6.7°`, `bangs = 2.7`, `minMaxKnee = 94.2°`, `bridge = 0`, `t_stand = 2.28–3.04s`.
  - Integration (`amp_es_v51` + `getup_es_v23`): `tackle-test` (`150N/280N StayedUp=True`, `520N HandGetUp&Resume=True`, `Dist=25.4m`, `qacc=124.5`), `2v2_match` (`LiveGetUps=3`, `qacc=120.5`), `baseball` (`Catch=100%`, `Throw=83.3%`, `qacc=88.4`).
- **Modified/Added files**: `.gitignore`, `docs/DEVELOPMENT_HISTORY.md`, `phc_motion_sim/train/{audit_getup_biomechanics.py,audit_naturalness.py,train_getup_cpu_es.py,train_amp_cpu_es.py,train_getup_human_gpu.py,eval_getup_recovery.py,eval_2v2_sports_match.py,eval_baseball_live_play.py,champion_getup.json}`, `phc_motion_sim/train/checkpoints/getup_es_v23/getup_policy.bin`.


### 2026-12-16 (20:38–21:56 JST) — Compass-Stand-Up X-Ray Fix (`audit_getup_biomechanics.py` + `pareto_gate_getup.py`), 4-Stage Single-Foot Weight-Shift RSI (`getup_rsi_v2_gpu`), and Walk/Jog/Run Champion `amp_es_v54` (`soft_total: 10.46 → 4.88`, `-89.8%` vs `v31`)
- **User Insight & Root-Cause Discovery**:
  - User spotted that `getup_es_v22/v23` still used a compass-folding stand-up and asked whether the evaluator was actually judging human motion correctly, noting that real humans pass through a single-foot weight-shift stage.
  - Lift-phase (`0.35m <= pz <= 0.72m`) X-ray proved our old evaluator was blind to compass rising: Real Human CMU (9 clips) has `liftKnee = 117°–138°`, `compass(<45°) = 0.0%`, `foot→pelvisXY = 18–39 cm`, `liftSlip = 0.08–0.28 m/s`, `stage2 = 9/9`; whereas `getup_es_v22/v23` had `liftKnee = -0.9°`, `compass = 95.8%`, `foot→pelvisXY = 78.3 cm`, `liftSlip = 1.00 m/s`, `stage2 = 0/6` (hidden behind 3–4s of post-standing averaging).
- **Fixes Implemented**:
  - Upgraded `audit_getup_biomechanics.py` & `pareto_gate_getup.py` with a mandatory lift-phase hard gate (`compass <= 15%`, `liftKnee >= 60°`, `fpXY <= 45cm`, `liftSlip <= 0.45m/s`, `stage2 >= 5/6`) — verified to `REJECT` `getup_es_v23`.
  - Upgraded `train_getup_human_gpu.py` with 4-stage sequential single-foot weight-shift gating (`stage2_steps`, `stage2_done`) + Real-Human CMU Stage-2 RSI bank (`0.38 <= pz <= 0.60m`). Initial 80M-step run `getup_rsi_v2_gpu` reached `6/6` with `lift` duration `0.58–1.06s` (vs `0.18s`), `liftKn = 34.0°`, `fpXY = 54.0cm`, `compass = 61.3%` (still rapidly improving at Step 80M → continuing in `getup_rsi_v3_gpu`).
  - Promoted **`amp_es_v54`** (`pareto_gate.py --promote` ACCEPT): **`soft_total = 4.88`** (`-53.3%` vs `v51` `10.46`; **`-89.8%`** vs `v31` `48.00`), `falls = 0`, `morph = 7/7`, `push = 8/8`, **ZERO `[ALERT]` regions**, **`L/R Asym = 0.1–1.4%`**, Walk `StepW = 6.1cm` (CMU `6.1cm` exact), Run `ChestPitch = +14.9°` (CMU `+14.8°`), `ThoraxTwist = 6.1°` (CMU `6.2°`), `qacc = 90.9`.
- **Modified/Added files**: `.gitignore`, `docs/DEVELOPMENT_HISTORY.md`, `phc_motion_sim/view_amp_autonomous.bat`, `phc_motion_sim/train/{audit_getup_biomechanics.py,pareto_gate_getup.py,train_getup_human_gpu.py,eval_amp.py,audit_biomechanics.py,audit_naturalness.py,eval_getup_recovery.py,eval_2v2_sports_match.py,eval_baseball_live_play.py,champion_amp.json}`, `phc_motion_sim/train/checkpoints/amp_es_v54/amp_policy.bin`.


### 2026-12-16 (22:40–01:05 JST) — 2-Stage Pure-Physics Hierarchical Get-Up Breakthrough: `getup_2stage_v2` (`pareto_gate_getup.py --promote` ACCEPT, `6/6`, `30/30`, `stage2=6/6`, `compass: 95.8% → 9.4%`, `liftKn: -0.9° → 79.8°`, `fpXY: 78.3cm → 38.4cm`, `lSlip: 1.00 → 0.31`)
- **User Insight & Architectural Breakthrough**:
  - Following the user's insight ("立ち上がる時片足に重心を移す姿勢を経由するはず。段階を考慮すべきかも" / "You can take more time if it increases improvement probability"), 160M-step training confirmed that a monolithic MLP suffers gradient interference between Stage 1→2 (deep knee-tucked single-foot weight shift) and Stage 2→4 (standing upright).
  - Implemented a **100% pure-physics (`0.0 N` external force) 2-Stage Hierarchical Controller** (`infer_getw_staged` in `eval_getup_recovery.py`):
    1. **Stage 1 Specialist (`stage1_policy.bin` from `getup_staged_200m_b`)**: Moves all 6 fallen postures calmly into a deep single-foot weight-shift crouch (`liftKn = 84.7°`, `fpXY = 18.9cm`, `lSlip = 0.10`, `comp = 2.8%`, `stage2 = 6/6`).
    2. **Stage 2 Specialist (`train_stage2_stand_gpu.py` → `getup_stage2_stand_v4`, `stand_ok = 98.4%` at `0.0 N`)**: Dedicated stand-up specialist trained from 1,618 Stage-1 handoff + CMU Stage-2 states with natural forward torso lean (removing false `hip_first` crouch penalty) and DR across all 5 body morphologies.
    3. **16-Core Anti-Compass CPU ES Polish (`getup_2stage_v2`)** + automatic Stage-2→Stage-1 physical stumble-reset (`pz < 0.36*hs` or `up_z < 0.25`) achieving `30/30` multi-morphology.
- **Final Verified Metrics (`getup_2stage_v2`, `pareto_gate_getup.py --promote` ACCEPT, 100% Pure Physics `0.0 N`)**:
  - `std6 = 6/6`, `morph30 = 30/30`, **`lift_ok = True`** (ALL 5 strict anti-compass hard gates passed!):
    - **`stage2 = 6/6`** (19–28 frames = `0.38–0.56s` single-foot weight shift per pose; old `0/6`).
    - **`compass_pct = 9.4%`** (old `95.8%`; Supine `7.2%`, LeftSide `4.2%`, RightSide `0.0%`).
    - **`lift_knee = 79.8°`** (`68.8°–90.0°`; old `-0.9°`).
    - **`foot→pelvisXY = 38.4 cm`** (`27.9–47.1 cm`; old `78.3 cm`).
    - **`lift_slip = 0.31 m/s`** (CMU `0.28 m/s`; old `1.00 m/s`), `lift` duration `0.82–2.50s` (old `0.18s`).
  - Integration (`amp_es_v54` + `getup_2stage_v2`): `tackle-test` (`150N/280N StayedUp=True`, `520N HandGetUp&Resume=True`, `Dist=16.5m`, `end_pz=0.90m`), `2v2_match` (`LiveGetUps=4`, `sat=0.23%`), `baseball` (`Catch=100%`, `MeanDist1B=0.63m`).
- **Modified/Added files**: `.gitignore`, `docs/DEVELOPMENT_HISTORY.md`, `phc_motion_sim/train/{train_stage2_stand_gpu.py,train_getup_human_gpu.py,train_getup_cpu_es.py,eval_getup_recovery.py,audit_getup_biomechanics.py,audit_naturalness.py,eval_2v2_sports_match.py,eval_baseball_live_play.py,champion_getup.json}`, `phc_motion_sim/train/checkpoints/getup_2stage_v2/{getup_policy.bin,stage1_policy.bin,stage2_policy.bin}`.


### 2026-12-17 (00:40 JST) — Zero-AI-Credit Local Autonomous Multi-Stage Training Orchestrator (`run_local_autonomous_loop.py` + `.bat` + `docs/AUTONOMOUS_RUN_LOG.md`)
- **User Intent**: Save AI credits by pre-defining multi-step branching decisions for local-PC-only autonomous training and recording full execution history/metrics for the next AI session.
- **Implemented**:
  - `phc_motion_sim/train/run_local_autonomous_loop.py` + `phc_motion_sim/run_local_autonomous_loop.bat`: Runs up to N rounds / H hours locally on CPU + GPU with deterministic branching rules across Get-Up Track A (`Case A1` calmness CPU ES polish, `Case A2` morph30 hardening, `Case A3` anti-compass rollback, `Case A4` GPU Stage-2 Specialist retrain on 2-round ES stall + parallel AMP ES, `Case A5` auto-promotion) and Walk/Jog/Run Track B (`Case B1–B4` annealed CPU ES + convergence detection).
  - Automatic structured handover logging to `docs/AUTONOMOUS_RUN_LOG.md` and `phc_motion_sim/train/autonomous_run_state.json`.
  - Verified with `--dry-run` (zero errors; accurately selects `Case A1` for `getup_2stage_v2` and `Case B1` for `amp_es_v54`).
- **Modified/Added files**: `phc_motion_sim/train/run_local_autonomous_loop.py`, `phc_motion_sim/run_local_autonomous_loop.bat`, `docs/AUTONOMOUS_RUN_LOG.md`, `docs/DEVELOPMENT_HISTORY.md`.


### 2026-12-17 (06:26 JST) — Wire Overnight Auto-Promoted Champion `getup_auto_r03` (`soft_total: 8.39 → 5.41`, `-35.6%`, `full_sole=90.6%`) & Upgrade Local Autonomous Loop with Stage-1 ↔ Stage-2 Co-Optimization (10h Run)
- **Overnight Local Autonomous Run Results (`02:35–04:41 JST`, 8 rounds, 0 AI credits)**:
  - Auto-promoted **`getup_auto_r03`** across 3 consecutive `ACCEPT` rounds (`8.39 → 5.97 → 5.61 → 5.41`, **`-35.6%`**), maintaining `std6 = 6/6`, `morph30 = 30/30`, `lift_ok = True` (`stage2 = 6/6`, `compass = 12.9%`, `liftKn = 74.5°`, `fpXY = 41.7cm`, `lSlip = 0.32`), `full_sole = 90.6%` (`z=0.00`), `foot_tilt = 7.8°` (`z=0.00`), `slip = 0.15`, `qacc = 92.8`, `rev = 1.54/s`, `HF = 19.8%`.
  - Integration (`amp_es_v54` + `getup_auto_r03`): `tackle-test` (`150N/280N StayedUp=True`, `520N HandGetUp&Resume=True`, `Dist=18.9m`), `2v2_match` (`LiveGetUps=6`, `qacc=121.3`, `sat=0.23%`), `baseball` (`Catch=100%`, `MeanDist1B=0.63m`).
- **Upgrades for Next 10-Hour Local Run**:
  - Added `--target-stage {stage1,stage2}` to `train_getup_cpu_es.py` (and fixed initial 2-stage checkpoint preservation so rejected rounds never degrade to single-stage).
  - Updated `run_local_autonomous_loop.py` & `run_local_autonomous_loop.bat` (`--rounds 30 --max-hours 10.0 --workers 14`) to alternate Stage-1 and Stage-2 ES co-optimization (`stage1 ↔ stage2`) with automatic GPU Stage-2 retrain on 3-round stall.
- **Modified/Added files**: `.gitignore`, `docs/DEVELOPMENT_HISTORY.md`, `docs/AUTONOMOUS_RUN_LOG.md`, `phc_motion_sim/run_local_autonomous_loop.bat`, `phc_motion_sim/train/{train_getup_cpu_es.py,run_local_autonomous_loop.py,eval_getup_recovery.py,eval_2v2_sports_match.py,eval_baseball_live_play.py,audit_getup_biomechanics.py,audit_naturalness.py,champion_getup.json,autonomous_run_state.json}`, `phc_motion_sim/train/checkpoints/getup_auto_r03/{getup_policy.bin,stage1_policy.bin,stage2_policy.bin}`.


### 2026-12-17 (06:42 JST) — Scientific Literature Integration (PMC/VanSant, J-STAGE 起居動作, DeepMimic/PHC/AMP/HoST, CMU/KIT/AddBiomechanics/SimTK) & Zero-Bridge Hard Gate + Early Termination
- **User Insight**: Identified that current 2-stage get-up (`getup_auto_r03`) still exhibited supine back-bridging (`bridge = 188` frames) because the basic biomechanics of human rising were not strictly enforced, and provided 10 authoritative biomechanics datasets & literature links.
- **Literature-Backed Engineering Upgrades**:
  - Created `docs/BIOMECHANICS_REFERENCES.md` mapping VanSant (PMC), J-STAGE BOS/COM floor-to-stand phase chain (寝返り→側臥位→オンエルボー→オンハンド→片膝立ち→立位), DeepMimic/PHC Early Termination, AMP/ASE, HoST, and CMU/KIT/AddBiomechanics/SimTK directly to simulator rules.
  - Enforced **`total_bridge <= 5`** as a mandatory hard gate inside `pareto_gate_getup.py` (verified to `REJECT` `getup_auto_r03` with `br=188`).
  - Added **DeepMimic/PHC Supine-Bridge Early Termination** (`bridge_streak >= 4` -> `done=1, rew=0`) + **J-STAGE Phase 1→2 Roll-off-back & Chest-Lead shaping** to `train_getup_human_gpu.py`, and increased ES bridge penalty (`1.50 * br`) in `train_getup_cpu_es.py`.
  - Added **Case A0 (`GPU_STAGE1_ZEROBRIDGE`)** to `run_local_autonomous_loop.py` so the 10-hour local loop immediately trains a brand-new zero-bridge Stage-1 policy on GPU, packages it with Stage-2, and then co-optimizes Stage-1 ↔ Stage-2 under the strict `br <= 5` + anti-compass Pareto Gate.
- **Modified/Added files**: `docs/BIOMECHANICS_REFERENCES.md`, `docs/DEVELOPMENT_HISTORY.md`, `phc_motion_sim/train/{pareto_gate_getup.py,train_getup_human_gpu.py,train_getup_cpu_es.py,run_local_autonomous_loop.py}`.


### 2026-12-17 (07:10 JST) — Clinical Gait Biomechanics Integration (Perry / PMC / J-STAGE / AddBiomechanics) for Walk / Jog / Run
- **User Insight**: Identified that `amp_es_v54` Walk had an unnaturally over-flexed front knee at heel-strike and visible L/R limping that our old `ptp`-only asymmetry metric completely missed.
- **Quantitative Clinical Gait Diagnosis (`amp_es_v54`)**:
  - Walk `1.4 m/s`: `HeelStrikeKnee(R/L) = 51.8° / 27.0°` (`ic_knee_mean = 42.9°` vs Perry normal `0°–10°`; `ic_knee_diff = 21.4°`), `step_len_asym = 31.8%`, `knee_mean_diff = 10.5°`.
  - Jog `2.4 m/s`: `step_len_asym = 18.1%`, `ic_knee_mean = 24.0°`, `knee_mean_diff = 5.9°`.
  - Run `3.4 m/s`: `ic_knee_mean = 22.5°`, `step_len_asym = 9.0%`, `ic_knee_diff = 8.8°`.
- **Implemented Across Evaluator, Pareto Gate, Trainer & 10h Local Loop**:
  - Added Section 4 to `docs/BIOMECHANICS_REFERENCES.md` (Perry Initial Contact / Loading Response & bilateral symmetry laws).
  - Upgraded `audit_biomechanics.py`, `pareto_gate.py`, and `train_amp_cpu_es.py` with `ic_knee_mean <= 14°`, `ic_knee_diff <= 5°`, `step_len_asym <= 5%`, `knee_mean_diff <= 3°` (re-baselined `champion_amp.json` to `soft_total = 26.67` under the new clinical gate).
  - Enabled parallel CPU+GPU execution in `run_local_autonomous_loop.py` so Track B (Clinical Gait Walk/Jog/Run ES, 10 CPU workers) runs simultaneously with GPU Track A (Zero-Bridge Stage-1 Get-Up) during the 10-hour local session.
- **Modified files**: `docs/BIOMECHANICS_REFERENCES.md`, `docs/DEVELOPMENT_HISTORY.md`, `phc_motion_sim/train/{audit_biomechanics.py,pareto_gate.py,train_amp_cpu_es.py,run_local_autonomous_loop.py,champion_amp.json}`.


### 2026-12-17 (21:42 JST) — Promoted & Wired Clinical Gait Locomotion Champion `amp_auto_r15` (-74.4% Soft Penalty, Limp Eliminated)
- **Autonomous Overnight/Daytime Result**: Track B (`train_amp_cpu_es.py` under Perry/J-STAGE clinical gait metrics) achieved **6 consecutive Pareto-Gate `ACCEPT` promotions** (`amp_es_v54` `26.67` -> `r09` `12.06` -> `r10` `9.98` -> `r11` `9.46` -> `r12` `8.07` -> `r13` `7.13` -> **`amp_auto_r15` `6.84`**, `-74.4%`), with `falls=0`, `morph=7/7`, `push=8/8`, and **ZERO `[ALERT]` regions**.
- **Verified Clinical Gait Improvements (`amp_es_v54` -> `amp_auto_r15`)**:
  - **Walk (`1.4 m/s`)**: `step_len_asym` `31.8% -> 2.2%`, `ic_knee_diff` `21.4° -> 1.1°`, `knee_mean_diff` `10.5° -> 0.5°`, `ic_knee_mean` `42.9° -> 18.4°`, `HeadYaw std=5.3°` (CMU `5.1°`), `ThoraxTwist=9.1°` (CMU `9.2°`), `HF=8.5%`.
  - **Jog (`2.4 m/s`)**: `ic_knee_mean` `24.0° -> 10.1°`, `ic_knee_diff` `0.4°`, `step_len_asym` `18.1% -> 0.7%`, `ChestPitch=+14.1°` (CMU `+14.5°`).
  - **Run (`3.4 m/s`)**: `ic_knee_mean` `22.5° -> 10.0°`, `ic_knee_diff` `0.6°`, `step_len_asym` `9.0% -> 1.1%`, `full=40.5%` (CMU `40.8%`), `heelOnly=11.8%` (CMU `12.0%`).
- **Wired Across All Viewers & Evals**: Updated `view_amp_autonomous.bat`, `eval_amp.py`, `audit_biomechanics.py`, `audit_naturalness.py`, `eval_2v2_sports_match.py`, `eval_baseball_live_play.py`, `eval_getup_recovery.py`, and `.gitignore`.
- **Modified files**: `.gitignore`, `docs/DEVELOPMENT_HISTORY.md`, `phc_motion_sim/view_amp_autonomous.bat`, `phc_motion_sim/train/{eval_amp.py,audit_biomechanics.py,audit_naturalness.py,eval_2v2_sports_match.py,eval_baseball_live_play.py,eval_getup_recovery.py}`, `phc_motion_sim/train/checkpoints/{champion_amp.json,amp_auto_r15/*}`.


### 2026-12-17 (21:58 JST) — Fixed Zero-Bridge Get-Up Collapse (`min=0.0` Reward Dead-Zone + Floor-Camping + Supine Spotter Pull) & Added 3-Strike Circuit Breaker
- **Root Cause Diagnosis (Rounds 9–55 `0/6` `pz=0.10–0.17m` Collapse)**:
  1. Subtractive penalties (`pen_pike=5.0 + pen_bridge=7.1 + pen_sm`) exceeded `pos_rew * tempo_mult` for `pz > 0.35m`, creating a `clamp(..., min=0.0)` dead zone where standing with assist earned `rew=0.3` while lying flat at `pz=0.20m` earned `rew=78.8` (260x higher!).
  2. `r_roll_off_back` paid `+0.85/step` while `pz < 0.42m` (floor-camping exploit), and `bridge_term` turned on abruptly at `assist_n <= 10.0` after the HoST spotter belt had already pulled face-up supine bodies upward.
  3. `run_local_autonomous_loop.py` reset `getup_stalls=0` on every `GPU_STAGE1_ZEROBRIDGE` reject, causing 47 consecutive identical GPU retries.
- **Verified Fixes**:
  - `train_getup_human_gpu.py`: Switched to **DeepMimic/HoST multiplicative quality gating** (`pos_rew * tempo_mult * pike_mult * clean_mult`), zeroed floor-resting height reward (`pz - 0.24`, `head_z - 0.28`, `chest_z - 0.24`), replaced per-step `r_roll_off_back` with a ONE-TIME `+8.0` roll-off-back unlock bonus, gated HoST spotter assist to `(m6_pre < 0.25) | (pz_pre > 0.50)`, enabled `bridge_term` (`streak >= 10`) from step 0, and lowered `r_sole` foot-plant ramp to `pz = 0.32m` with stronger `r_stand`.
  - **20M-Step GPU Smoke Verification (`getup_zerobridge_verify2`)**: Broke out of the `pz=0.10m` floor collapse immediately — achieved **zero bridge on Supine/Prone/LeftSide/AllFours (`br=0/0/0/0`, total=10)**, **`liftKn=114.8°`** (CMU `127°`), **`compass=2.5%`**, and **`qa_rise=58.5`** (half of `getup_auto_r03`'s `118.9`) up to deep-knee crouch (`pz=0.45m`) in just 5 minutes.
  - `run_local_autonomous_loop.py`: Added `a0_fails` 3-strike circuit breaker (halts Track A after 3 consecutive `GPU_STAGE1_ZEROBRIDGE` failures instead of burning GPU electricity) and `--assist-end-frac 0.32`.
- **Modified files**: `docs/DEVELOPMENT_HISTORY.md`, `phc_motion_sim/train/{train_getup_human_gpu.py,run_local_autonomous_loop.py}`.
