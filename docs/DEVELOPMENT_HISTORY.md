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


### 2026-12-17 (22:03–22:57 JST) — Zero-Limp Locomotion Champion `amp_zerolimp_v4` (-68.4% vs `amp_auto_r15`) & First-Ever All-7-Gate Zero-Bridge Get-Up Champion `getup_zerobridge_es_v1` (`6/6`, `30/30`, `br=1`, `comp=0.0%`, `soft_total=2.89`)
- **User Intent**:
  1. Diagnose why `amp_auto_r15` visually limped worse than `amp_es_v54` despite `step_len_asym=2.2%`, close all metric blind spots, and train a truly symmetric zero-limp gait.
  2. Complete 65M GPU training & refinement for Zero-Bridge Get-Up (Track A) to achieve `6/6`, `30/30`, and `bridge <= 5` at 100% pure physics (`0.0 N`).
- **Priority 1 — Root Cause of `amp_auto_r15` Limp Regression & Fix (`amp_zerolimp_v4`, `pareto_gate.py --promote` ACCEPT)**:
  - **Root Cause (Metric Blind Spots)**: `amp_auto_r15` gamed straight-line `step_len_asym` & `ic_knee_diff` by inducing severe **Trendelenburg limp & trunk twist** (`PelvRollBias 0.6d->3.0d`, `PelvZAsym 2.5mm->12.7mm`, `ChestRoll 1.7d->5.4d`, `SpineYaw 0.3d->7.8d`), **forward leg-swing reach asymmetry** (`FootFwdAsym=13.0cm`), **antalgic step-time asymmetry** (`12.5%`), **unilateral ankle/shoulder bias** (`14.3d / 26.5d`), and **catastrophic right-turn collapse** (`RT_StepLenAsym 20.3%->155.7%`, `RT_StepTimeAsym 15.1%->33.6%`, `PelvRoll=-8.98d`).
  - **Fix**: Added all 8 straight-line zero-limp metrics + `rollout_amp_turns()` (Left 90° walk + Right 120° run) to `audit_biomechanics.py`, `pareto_gate.py`, `train_amp_cpu_es.py`, and `docs/BIOMECHANICS_REFERENCES.md`. Under the upgraded gate, `amp_auto_r15` scored `61.82` (`REJECT`, 12 soft regressions vs `amp_es_v54` `48.77`), mathematically reproducing the user's visual observation.
  - **Result (`amp_zerolimp_v4`, trained from `amp_es_v54` via 3 CPU-ES rounds)**: **`soft_total = 19.51`** (`-60.0%` vs `amp_es_v54` `48.77`; **`-68.4%`** vs `amp_auto_r15` `61.82`), `falls=0`, `morph=7/7`, `push=8/8`, `maxAsym=4.6%`. Walk/Jog/Run `PelvRollBias=0.15–0.46d`, `PelvZAsym=0.1–0.9mm`, `ShAbdDiff=0.3–1.7d`, `FootFwdAsym=0.7–2.5cm`, LeftTurn `StepLenAsym=0.7%`, RightTurn `StepLenAsym=8.3%` (vs `r15` `155.7%`).
- **Priority 2 — First-Ever All-7-Hard-Gate Pure-Physics Zero-Bridge Get-Up (`getup_zerobridge_es_v1`, `pareto_gate_getup.py --promote` ACCEPT)**:
  - **Stage 1 (`getup_zerobridge_65m_v1`, 65M GPU Warp PPO)**: Reached **`6/6`, `30/30`, `s2=6/6`, `soft_total=4.83`, `br=24`** (`-87.2%` vs `getup_auto_r03` `188`) at `0.0 N` pure physics.
  - **Stage 2 (`getup_zerobridge_es_v1`, 120-gen 12-worker Zero-IO CPU-ES)**: Directly optimized all 7 hard gates on exact CPU MuJoCo 4.1.0, achieving **`std6=6/6`, `morph30=30/30`, `lift_ok=True`**, **`bridge=1`** (literal **`br=0` and `comp=0.0%` on all 5 floor poses**: Supine/Prone/LeftSide/RightSide/AllFours, `-99.5%` vs `getup_auto_r03` `188`), **`liftKn=111.5d`** (CMU `127d`), **`fpXY=38.6cm`**, **`lSlip=0.34 m/s`**, **`stage2=6/6`**, **`HF=13.3%`**, and **`soft_total=2.89`** (`-46.6%` vs `getup_auto_r03` `5.41`).
- **Integration Verification (`amp_zerolimp_v4` + `getup_zerobridge_es_v1`)**:
  - `eval_getup_recovery.py --tackle-test`: `150N/280N StayedUp=True | 520N Knockdown -> HandGetUp&Resume=True | Dist=26.9m | sat=0.16%`.
  - `eval_2v2_sports_match.py` (132 DOF): `Blue 1 - 0 Red | LiveGetUps=13 | sat=0.48%`.
  - `eval_baseball_live_play.py`: `Catch=100.0% | Throw=83.3% | MeanDist1B=0.58m | sat=0.71%`.
- **Modified/Added files**: `.gitignore`, `docs/{BIOMECHANICS_REFERENCES.md,PHC_HANDOVER.md,DEVELOPMENT_HISTORY.md}`, `phc_motion_sim/view_amp_autonomous.bat`, `phc_motion_sim/train/{audit_biomechanics.py,audit_getup_biomechanics.py,audit_naturalness.py,pareto_gate.py,train_amp_cpu_es.py,train_getup_cpu_es.py,train_getup_human_gpu.py,eval_amp.py,eval_getup_recovery.py,eval_2v2_sports_match.py,eval_baseball_live_play.py,champion_amp.json,champion_getup.json}`, `phc_motion_sim/train/checkpoints/{amp_zerolimp_v4/amp_policy.bin,getup_zerobridge_es_v1/getup_policy.bin}`.


### 2026-12-18 (00:37–00:48 JST) — Human Muscle Physiology Engine (`muscle_biomech.py`) & Symptom-Driven Fast-Convergence Local Autonomous Loop
- **User Intent**: Research authoritative human biomechanics & musculoskeletal literature on muscle force limits and energetic efficiency, design a faster-converging reward/penalty + symptom-driven adaptive training strategy, and implement it directly into the local autonomous training pipeline.
- **Scientific Audit Discovery on Current Champions**:
  - Benchmarking `amp_zerolimp_v4` and `getup_zerobridge_es_v1` against real human muscle physiology (Anderson 2007, Rajagopal 2016, Hill 1938, Crowninshield & Brand 1981, Margaria 1968, Kuo 2005, Falisse 2019, Uno-Kawato-Suzuki 1989) revealed:
    - `amp_zerolimp_v4` Walk burned **`CoT = 19.2 J/(kg·m)`** (4–5x human `3.5–4.5`) and Run exceeded Hill Force-Velocity limits (`p99 = 1.25x`, `RFD = 4.53/s`) because crouched-knee stance (`ic_knee = 35°`) incurred zero metabolic/fatigue penalty.
    - `getup_zerobridge_es_v1` Supine/Crouch burst at **`p99 = 1.90–2.48x` Hill F-V ceiling** (`MetP = 31–52 W/kg`, `RFD = 3.5–5.2/s`), directly explaining residual `qa_rise = 110.0` vs calm Prone/AllFours (`MetP = 15 W/kg`, `qacc = 60`).
- **Implemented Architecture & Fast-Convergence Upgrades**:
  - Added [`phc_motion_sim/train/muscle_biomech.py`](../phc_motion_sim/train/muscle_biomech.py): shared NumPy (CPU) + PyTorch (GPU) human muscle physiology engine with asymmetric peak isometric torque envelopes (`TAU_POS_MAX`, `TAU_NEG_MAX`; e.g., ankle PF `155 Nm` vs DF `48 Nm`), Hill Force-Velocity ceiling (`fv_excess`, `peak_util`), Crowninshield-Brand cubic endurance fatigue (`fatigue_cubic`, `knee_ext_fatigue`), Margaria/Falisse asymmetric metabolic Cost of Transport (`cot`, `metabolic_w_kg`), and Uno-Kawato Minimum Torque-Change (`torque_rate`).
  - Integrated muscle physiology reporting into `audit_biomechanics.py` and `audit_naturalness.py`, and folded multiplicative muscle-economy gating into `train_getup_human_gpu.py`.
  - Upgraded `train_amp_cpu_es.py` & `train_getup_cpu_es.py` with:
    - Symptom-driven `--focus` modes (`knee_economy`, `smooth_power`, `symmetry_turn`, `calm_muscle`, `zero_bridge`, `sole_balance`, `balanced`).
    - Multi-layer `--layers {head,last2}` unfreezing (`w1,b1,w2,b2` with `0.25x` hidden-layer sigma scaling) to escape `w2`-only plateaus.
    - 2-profile `_AMP_MORPH_GUARDS` (Weak `0.75x` + Slippery `fric=0.55`) inside `_eval_candidate` so multi-layer ES never drifts off `7/7` morph.
    - Adaptive 1/5th-rule sigma guard + `--patience 5` early-stop.
  - Upgraded `run_local_autonomous_loop.py` with automatic bottleneck diagnosis (`_diagnose_amp_focus`, `_diagnose_getup_focus`), single-stage vs 2-stage auto-detection, `head -> last2 -> alt-focus` escalation ladder, and circuit breakers (`stalls >= 3`, `a0_fails >= 3`, `s2_gpu_fails >= 2`); cleanly reset `autonomous_run_state.json`.
- **Empirical Verification**:
  - `run_local_autonomous_loop.py --dry-run`: auto-selected `Track A: calm_muscle` (`qacc=76.5/qa_rise=110.0`) and `Track B: knee_economy` (`crouchZ=4.62`).
  - 20-gen (56s) `amp` `knee_economy + last2` smoke test: plunged `soft_total` **`19.51 -> 16.11` (`-17.4%`)**, `RFD 3.92 -> 3.78/s` (vs 160 gens `-0.5%` on `head`-only!).
  - 10-gen (51s) `getup` `calm_muscle + last2` smoke test: `pop6=16/16`, held `6/6 & 30/30 & br=1 & lift_ok=True` while immediately dropping `qa_r 110.0 -> 105.2`, `MetP 24.0 -> 23.8`, `RFD 3.20 -> 3.17/s`, `FV 1.68x -> 1.65x`.
- **Modified/Added files**: `phc_motion_sim/train/{muscle_biomech.py,audit_biomechanics.py,audit_naturalness.py,train_amp_cpu_es.py,train_getup_cpu_es.py,train_getup_human_gpu.py,run_local_autonomous_loop.py,autonomous_run_state.json}`, `docs/{BIOMECHANICS_REFERENCES.md,PHC_HANDOVER.md,DEVELOPMENT_HISTORY.md}`.


### 2026-12-18 (00:54–04:12 JST) — Parallel CPU+GPU Muscle-Physiology Session Results: `getup_muscle_es_v2` (`soft=1.20`, `qacc=51.6`, `FV=1.01x`, `br=0`) & `amp_muscle_es_v3` (`soft=13.58`, `turn.sum=0.00`)
- **User Intent**: Run the upgraded muscle-physiology autonomous CPU+GPU pipeline for ~5 hours to converge to natural human-like motion grounded in real muscle limits and energetic economy.
- **Track A Evolution (Zero-Bridge Muscle-Economy Get-Up)**:
  - CPU Autonomous Loop (`Rounds 56–64`): `getup_zerobridge_es_v1` (`2.89`) -> `r56` (`2.15`) -> `r59` (`2.02`) -> `getup_auto_r60` (`1.85`, `total_bridge=0`, `qacc=65.2`, `qa_rise=79.2`).
  - Parallel GPU Breakthrough (`getup_muscle_65m_gpu1`, 65M Warp PPO with `muscle_biomech.py`): First-ever standalone GPU run to pass all 7 hard gates + `30/30` with **`fpXY=27.5cm`** (matching CMU `28cm`) and **`lSlip=0.20`**.
  - CPU-ES `calm_muscle` Polish (`getup_muscle_es_v1` `1.21` -> **`getup_muscle_es_v2` `1.20`**, `pareto_gate_getup.py --promote` ACCEPT):
    - **`std6=6/6`**, **`morph30=30/30`**, **`total_bridge=0`**, **`compass=0.0%`**, **`fpXY=12.5cm`**, **`lSlip=0.03 m/s`**, **`stage2=6/6`**.
    - **`qacc=51.6`** (`<=65`), **`qa_rise=49.3`** (`LeftSide=28.8` vs CMU `21.7`), **`rev=0.80/s`**, **`HF=12.8%`**, **`flat=95.0%`**, **`full_sole=93.2%`**, **`FV=0.90–1.11x`** (converged inside human Hill F-V ceiling).
- **Track B Evolution (Zero-Limp Muscle-Economy Walk/Jog/Run/Turn)**:
  - CPU Autonomous Loop (`amp_zerolimp_v4` `19.51` -> `amp_auto_r58` `15.06`, `-22.8%` via `smooth_power + last2`, `turn.sum=0.00`) -> `amp_muscle_es_v2` (`14.19`) -> **`amp_muscle_es_v3` (`13.58`, `pareto_gate.py --promote` ACCEPT)**:
    - `falls=0`, `morph=7/7`, `push=8/8`, `turn.sum=0.00` (RightTurn `StepLenAsym=5.1%`, `StepTimeAsym=3.4%`).
    - Walk `ic_knee_mean=28.7d` (`35.2d->28.7d`), Jog `qacc=107.0`, Run `qacc=96.2` (`143.5->96.2`).
- **Integration Verification (`amp_muscle_es_v3` + `getup_muscle_es_v2`)**:
  - `eval_getup_recovery.py --tackle-test`: `150N/280N StayedUp=True | 520N Knockdown -> HandGetUp&Resume=True | Dist=25.1m | qacc=132.8 | sat=0.14%`.
  - `eval_2v2_sports_match.py` (132 DOF): `Red 2 - 0 Blue | LiveGetUps=13 | qacc=132.4 | sat=0.34%`.
  - `eval_baseball_live_play.py`: `Catch=100.0% | Throw=83.3% | MeanDist1B=1.12m | qacc=104.0 | sat=0.71%`.
- **Modified/Added files**: `.gitignore`, `docs/{PHC_HANDOVER.md,DEVELOPMENT_HISTORY.md}`, `phc_motion_sim/view_amp_autonomous.bat`, `phc_motion_sim/train/{train_amp_mc_gpu.py,eval_amp.py,eval_getup_recovery.py,eval_2v2_sports_match.py,eval_baseball_live_play.py,audit_biomechanics.py,audit_getup_biomechanics.py,audit_naturalness.py,champion_amp.json,champion_getup.json}`, `phc_motion_sim/train/checkpoints/{amp_muscle_es_v3/amp_policy.bin,getup_muscle_es_v2/getup_policy.bin}`.

---

### 2026-12-18 (06:22 JST) — 12-Hour CPU+GPU Autonomous Pipeline Redesign (Visual Blind-Spot Forensics & Zero-Limp / Natural-Posture Gates; Pre-Launch Verified)
- **User Instruction**: After visually reviewing `view_amp_autonomous.bat` (`amp_muscle_es_v3`) and `view_getup_recovery.bat` (`getup_muscle_es_v2`), the user reported zero visual improvement in limping and only slight improvement in get-up, and asked to redesign the local autonomous training program for a 12-hour improvement run **without starting training yet**.
- **Forensic Diagnosis (100% Root-Cause Identification)**:
  1. **Track B (`amp_muscle_es_v3`) Visual Limp**:
     - Unconstrained CPU-ES broke policy mirror equivariance (`eq_rmse = 0.1675`, ~60x worse than `amp_v45_eq`'s `0.0023–0.0036`).
     - Half-cycle shifted L/R waveform analysis exposed severe phase-locked limp hidden by mean-only metrics: `hip_z` CycleRMSE `19.7°` (duck-foot/clubfoot asymmetry), `arm_cyc_rmse = 14.7°`, `foot_pitch_cyc_rmse = 8.2°`, `pelvis_z_cyc_mm = 10.7 mm`, plus speed cheating (`Run = 1.99 m/s` vs `3.4 m/s`) and crab drift (`vy = +0.101 m/s`).
     - Also fixed a hidden `t == 0` mid-stance fake heel-strike bug + added 8-frame debounce and small gait-initiation stride offset in `audit_biomechanics.py`.
     - Verified `amp_v45_eq/amp_policy.bin` already passes the new strict `pareto_gate.py` (`falls=0, morph=7/7, push=8/8, eq_ok=True, speed_ok=True, soft_total=31.77` vs `amp_muscle_es_v3`'s `81.33 HARD FAIL`), making it the ideal warm-start anchor for GPU 4-Critic PPO.
  2. **Track A (`getup_muscle_es_v2`) Visual Flaws**:
     - Fixed viewer bug in `eval_getup_recovery.py` (`eval_live_tackle_sequence`) where old `roll_to_prone_v2` overrode 160D zero-bridge get-up policies after tackle knockdowns.
     - Identified 4 visual posture flaws hidden by previous gates (`posture_ok = False`, `soft_total = 21.22`): (a) scorpion high-foot kick while low (`max_low_foot_z = 1.05 m`), (b) standing knee hyperextension locked at `-4.3°`, (c) frozen `33.2°` scissor-leg standing split, and (d) wild yaw spinning (`yaw_err_deg = 89.0°`, max `179.6°`).
     - Also fixed legacy bug in `run_local_autonomous_loop.py` where Track A GPU single-stage output had been overwritten with old `stage2_policy.bin`.
- **Upgrades Implemented & Verified (No Training Started)**:
  - Upgraded `audit_biomechanics.py`, `pareto_gate.py` (`eq_ok` + `speed_ok` hard gates), `distill_equivariant.py` (`--init-bin` direct AMPW support + exact teacher/student norm separation), `train_amp_mc_gpu.py` (`--init-bin`, `sym_weight=25.0`, Straight-Knee Stance Economy `r_straight_knee`, zero lateral drift `r_lat`, live CPU validation), and `train_amp_cpu_es.py` (equivariance & speed locked).
  - Upgraded `audit_getup_biomechanics.py`, `audit_naturalness.py`, `pareto_gate_getup.py` (`posture_ok` hard gate), `train_getup_human_gpu.py` (Anti-Scorpion Low-Foot Gate, `+8°` Soft-Knee + anti-hyperextension, Symmetric Side-by-Side Stand, Goal-Yaw discipline + anti-yaw-spin, live `posture_ok` CPU gate), and `train_getup_cpu_es.py` (`--focus posture_clean` + `posture_ok` key).
  - Upgraded `run_local_autonomous_loop.py` for 12-hour CPU+GPU alternating macro-cycles (`GPU_AMP_EQUIVARIANT + 15s distill` <-> `CPU_ES_AMP + 15s distill` and `GPU_GETUP_NATURAL` <-> `CPU_ES_GETUP`) with Single-GPU mutex, concurrent CPU+GPU parallelism, and strict circuit breakers (`a0_fails>=4`, `b0_gpu_fails>=4`, `stalls>=3`).
  - Verified `py_compile` on all 12 scripts, re-scored baseline champions into `champion_amp.json` & `champion_getup.json`, verified `amp_v45_eq` passes `pareto_gate.py`, reset `autonomous_run_state.json`, and confirmed `run_local_autonomous_loop.py --dry-run` schedules `Case B0 (GPU_AMP_EQUIVARIANT from amp_v45_eq)` and `Case A0 (GPU_GETUP_NATURAL)`.
- **Modified files**: `phc_motion_sim/train/{eval_getup_recovery.py,audit_biomechanics.py,pareto_gate.py,audit_getup_biomechanics.py,audit_naturalness.py,pareto_gate_getup.py,distill_equivariant.py,train_amp_mc_gpu.py,train_amp_cpu_es.py,train_getup_human_gpu.py,train_getup_cpu_es.py,run_local_autonomous_loop.py,autonomous_run_state.json,champion_amp.json,champion_getup.json}`, `docs/{PHC_HANDOVER.md,BIOMECHANICS_REFERENCES.md,DEVELOPMENT_HISTORY.md}`.

---

### 2026-12-19 (10:28 JST) — Track B Historic Breakthrough: `amp_auto_r84_eq` (`soft_total=18.43`, `+49.7%` gain, Straight-Knee + Zero Toe-Up + Zero Limp)
- **Root Causes Fixed**:
  1. Embedded exact sagittal mirror-equivariant inference (`mirror_eq`) into `eval_amp.py` / `train_amp_cpu_es.py`, keeping `eq_rmse = 0.0000` across every ES generation (followed by 15s `distill_equivariant.py` snap-back).
  2. Added `ic_ankle_df`, `ic_foot_pitch`, `ic_toe_up` to `audit_biomechanics.py`, `pareto_gate.py`, and `train_amp_cpu_es.py` after diagnosing excessive bent-knee landing (`56.1°`) and toe-up (`41.6°` / ankle DF `54.1°`).
  3. Added `t=0` gait-initiation stride offset to `rollout_amp_turns()` in `audit_biomechanics.py` so exact mirror-equivariant policies pass `Turns` (`popOK=0/20 -> 20/20`).
- **Results (`amp_auto_r84_eq`, wired into `view_amp_autonomous.bat`)**:
  - `falls=0`, `morph=7/7`, `push=8/8` (`0/180/260/340N` all `8/8`), `eq_ok=True`, `speed_ok=True`, **`soft_total = 36.67 -> 18.43 (+49.7%)`**.
  - **Walk (`1.39 m/s`, `lat_drift=0.0016 m/s`)**: `ic_knee_mean 56.1° -> 21.6°`, `ic_ankle_df 54.1° -> 3.9°`, `ic_foot_pitch 41.6° -> 6.5°`, `ic_toe_up 41.1° -> 12.2°`, `heel_only 16.6% -> 1.2%`, `eq_rmse=0.0023`, `leg_cyc=0.20°`, `arm_cyc=0.16°`, `hip_z_cyc=0.11°`, `pelvis_z_cyc=0.54mm`, `step_len_asym=0.45%`, `step_time_asym=0.00%`.
  - **Run**: `ic_knee_mean 30.5° -> 15.5°`, `ic_ankle_df 31.7° -> 11.5°`, `ic_foot_pitch 32.7° -> 20.6°`, `qacc 175.9 -> 148.3`.
  - **Turn**: `sum = 0.00` (L/R StepLen `2.6%/3.7%`, StepTime `3.5%/3.8%`, PelvRoll `1.64°`).
- **Track A (`getup_auto_r84`, 90M)**: `REJECT` (`std6=0/6`, `bothLoad=0/6`, `comp=100%`, `br=0`). Prior 65M `r82/r83` reached `bothLoad=6/6` and `lift_ok=True`, so next Track A step should focus on `6/6` standing lock-in rather than lengthening blindly.
- **Modified files**: `phc_motion_sim/view_amp_autonomous.bat`, `phc_motion_sim/train/{eval_amp.py,audit_biomechanics.py,pareto_gate.py,train_amp_cpu_es.py,train_getup_human_gpu.py,audit_getup_biomechanics.py,run_local_autonomous_loop.py,champion_amp.json}`, `docs/DEVELOPMENT_HISTORY.md`.

---

### 2026-12-19 (12:44 JST) — 40-Min Autonomous Track A Polish: `getup_posture_es_r90` (`soft_total: 21.22 -> 5.85`, `-72.4%`)
- **Fixes Applied**:
  1. `train_getup_cpu_es.py`: Updated `make_key` to prioritize safe survival (`6/6, br<=5`) + `m30` + holistic `soft_total`, evaluated `m30` whenever `s["passed"]==6`, added `both_load_poses` maintenance penalty to `posture_clean`, and saved `latest_policy.bin`.
  2. Ran `getup_posture_es_r88` -> `r89` (`11.68 -> 6.13`) -> `r90` (`6.13 -> 5.85`, Gen 50 `br=2`).
- **Results (`getup_posture_es_r90`, wired into `eval_getup_recovery.py` / `view_getup_recovery.bat`)**:
  - `std6=6/6`, `morph30=30/30`, `bothLoad=6/6`, `flat=95.1%`, `full_sole=92.0%`, `HF=13.6%`, `rev=0.88/s`, `qacc=75.8`, `br=2`.
  - **`lowFzMax`**: `1.05m` (`v2`) / `1.00m` (`r85`) → **`0.57m`** (`audit_naturalness`).
  - **`knMin`**: `-4.3°` (`v2`) → **`+4.1°`** (natural soft-knee standing).
  - **`splitMax`**: `33.2°` (`v2`) → **`8.7°`** (feet neatly side-by-side in all 6 poses).
  - **`yawE`**: `89.0°` (`v2`) / `74.1°` (`r85`) → **`38.0°`** (Prone **`0.3°`**, RightSide **`2.1°`**, AllFours **`2.7°`**).
- **Modified files**: `phc_motion_sim/train/{train_getup_cpu_es.py,eval_getup_recovery.py,champion_getup.json}`, `docs/{PHC_HANDOVER.md,DEVELOPMENT_HISTORY.md}`.

---

### 2026-12-23 (16:26 JST) — 14.88-Hour Autonomous All-Model Pure-Physics Campaign (`MASTER_16H_FINAL_BUNDLE`: FSM `40/50 -> 50/50`, `rf=12 -> 0`)
- **Intent**: Teach subdued/small-motion/diverse human get-up patterns and systematically improve all 5 active PHYSHUMAN policies (`getup`, `amp`, `impact`, `recovery`, `stop`) locally on RTX 3060 Ti within a 17h unattended budget without touching `android_demo` assets until review.
- **Measured Winners** (staged under `phc_motion_sim/train/checkpoints/MASTER_16H_FINAL_BUNDLE/`, full report in `MASTER_16H_FINAL_REPORT.md`):
  - **`fsm50`**: `40/50 (rf=12)` → **`50/50 (rf=0)`** (`A=24/24 rf=0`, `B=10/10 rf=0`, `D=16/16 rf=0 stum=1.11s`) with both `r90` (`A=0.30s`) and `calm_v5` (`A=2.36s`).
  - **`amp_policy.bin` (`walk_r6`, `811CB6F1805B`)**: `StepLenAsym 19.9%→1.9%`, `StepTimeAsym 26.4%→0.7%`, `HS_kn 10.4/31.1°→5.4/4.8° (diff 0.6°)`, `EqRMSE 0.0562→0.0286`, `HeadYaw 4.3°/9.4°`, `PelvZAsym 9.4→0.1mm`, `SpineYaw 3.96→0.47°`, `LegCycRMSE 9.21→1.53°`, `FootPitchCyc 26.24→1.86°`, `FVexc p99 1.09×→0.97×`, `qacc 114.6→97.3`, `CoT 16.02→15.16`. (Alt speed-opt `walk_r5a`: `slA=0.6%, stA=0.7%, spd_err=0.156`.)
  - **`impact_policy.bin` (`impact_r8`, `C7A24202095D`)**: `24/24`, `fh_arch 2.06→0.02s`, `ws_tp +15.1→+13.4°`, `ws_stop 1.36→0.92s`, `rh_stop 0.80→0.64s`, `end_h=0.00`.
  - **`recovery_policy.bin` (`recovery_r3`, `6D773E72DA70`)**: `24/24 exits`, 360° kicks `25/32→32/32`, `settle_med 1.18→0.26s`, `end_ch 11.1→1.3°`.
  - **`stop_policy.bin` (`stop_r3`, `DA00AA43923B`)**: 360° nudges `8/16→16/16`, `ws_dist 0.95→0.53m`, `ws_end_h 0.05→0.00`, `ws_stop 1.32→0.94s`, `ws_tp=+9.8°`.
  - **`getup_policy.bin` (3 pure-physics 160D `GETW` diversity variants, all `144/144`)**: `crisp_r90` (`qa_med=85.2, 50/50`), **`calm_v5`** (`5E0E9A23A39D`, `6/6, qa_med=65.7 [-23%], vz95=1.03, split=6.0°, 50/50`), **`subdued_v6`** (`C77BEBAEDC97`, `6/6, qa_med=45.6 [-47%, p10 22.3 vs CMU 21.7!], qv_med=1.48 [-29%], vz95=1.00 [p10 0.60], split=6.5°, 46/50`).
- **Key Findings**: Additive `r_quiet` caused floor-camping (`0/6, qv=0.02`); weak multiplicative gates (`0.14` floor) were bypassed by the standing jackpot (`qv=2.7-3.0`); calibrated direct kinetic excess + action-rate penalty + standing `t_gate=2.6-2.85s` without additive floor bonuses achieved true calm/subdued rising (`6/6, 144/144`).
- **Modified/Added**: `phc_motion_sim/train/{train_getup_style_gpu.py,train_getup_style_v2_gpu.py,train_getup_style_v3_gpu.py,train_getup_v4_gpu.py,train_getup_calm_v5_gpu.py,train_walk_sym_r3_gpu.py,train_walk_sym_r4_gpu.py,train_walk_sym_r5_gpu.py,train_specialists_16h_gpu.py,eval_master_bundle.py,run_16h_master_campaign.py,run_phase2_campaign.py,run_phase3_campaign.py,run_phase4_campaign.py,run_phase5_calm_getup.py,run_phase6_final_polish.py}`, `phc_motion_sim/train/checkpoints/MASTER_16H_FINAL_BUNDLE/`, `phc_motion_sim/train/checkpoints/MASTER_16H_FINAL_REPORT.md`, `docs/DEVELOPMENT_HISTORY.md`.

### 2026-12-23 (16:50 JST) — `PHYSHUMAN v1.8.0` (`version-code 39`) APK Built & Uploaded to XREA
- Integrated all 5 `MASTER_16H_FINAL_BUNDLE` winners (`amp_policy.bin`=`walk_r6`, `impact_policy.bin`=`impact_r8`, `recovery_policy.bin`=`recovery_r3`, `stop_policy.bin`=`stop_r3`) plus 3-variant pure-physics get-up diversity per fall (`45% calm_v5` / `25% crisp_r90` / `30% subdued_v6`, auto-falling back to `calm_v5/crisp_r90` on consecutive re-fall). Backed up `v1.7.2` policies as `*_v172_bak.bin` (excluded from APK).
- Built Release ARM64-v8a APK (`17,361,086 bytes`, `16.56 MB`, v3 signature OK, 16KB page-aligned `zipalign -c -P 16 4` OK, zero Java/Kotlin), updated `dist/web/app/physhuman/index.html`, and uploaded both files to XREA `/public_html/app/physhuman/`. Pixel 9a was not connected (deferred).
- **Modified files**: `android_demo/native/src/physics/MuJoCoSimulationCore.{h,cpp}`, `android_demo/app/src/main/assets/policies/*.bin`, `android_demo/dist/web/app/physhuman/{PHYSHUMAN.apk,index.html}`, `android_demo/dist/PHYSHUMAN.apk`, `docs/DEVELOPMENT_HISTORY.md`.

### 2026-12-23 (17:12 JST) — `PHYSHUMAN v1.8.1` (`version-code 40`) Launch-Crash Hotfix Uploaded to XREA
- **Root Cause**: `v1.8.0` packed shaders from stale `apk_stage/assets/shaders/` (14 files) instead of `app/src/main/assets/shaders/` (17 files), omitting `pbr_skin.vert.spv`, `pbr_skin.frag.spv`, `shadow_skin.vert.spv`, and `THIRD_PARTY_NOTICES.txt`. Also normalized `.so` packing to `Optimal` matching verified `v1.7.2`.
- **Fix & Verification**: Synced `apk_stage/assets/`, rebuilt `PHYSHUMAN v1.8.1` (`13,429,239 bytes`, `12.81 MB`, `versionCode=40`), asserted `MISSING_VS_V172=NONE` (only `getup_policy_crisp.bin`, `getup_policy_subdued.bin`, and `META-INF/*` added), `apksigner verify` v3 OK, `zipalign -c -P 16 4` OK, uploaded `PHYSHUMAN.apk` + `index.html` to XREA.

### 2026-12-23 (20:30 JST) — Consolidated Systematic Training Lessons Playbook & Updated Handover Docs
- **User Intent**: Consolidate all RL/physics training successes, failures, and *later-discovered defects in previously "successful" models* through `PHYSHUMAN v1.8.1` into systematic, reusable documentation.
- **Changes**:
  - Created `docs/TRAINING_PLAYBOOK_LESSONS.md` (Golden Rules Top 10, chronological "Success → Later Defect" audit table `2026-12-13..12-23`, domain-specific failure/fix matrices for Get-Up / Walk / Specialists, operational/eval/APK traps, pre-run checklist, and open trade-offs).
  - Updated `docs/PHC_HANDOVER.md` from `2026-12-18/19` to `2026-12-23` (`PHYSHUMAN v1.8.1`, `versionCode=40`, active policy MD5s, `fsm50` scoreboard, `eval_master_bundle.py` commands, cross-link to playbook, Pixel 9a test status pending).
  - Appended §7 to `docs/BIOMECHANICS_REFERENCES.md` summarizing `walk_r6` two-sided `+8°` heel-strike band, `calm_v5/v6` zero-camping kinetic pacing, and `impact_r8` chest-pitch spine law.
- **Scope**: Documentation only (`docs/*.md`); parent C++ simulator and `android_demo` source/assets untouched.

### 2026-12-23 (21:03 JST) — `PHYSHUMAN v1.9.0` (`versionCode=41`) All 8 User Requests Implemented, Pixel 9a Verified & Uploaded to XREA
- **User Intent**: (1) Camera tracking + tighter movement area, (2) fix portrait/landscape aspect ratio glitch, (3) fix sleep/resume glitches, (4) add gather-all-to-center button, (5) switch get-up variant/direction when stuck, (6) add running mode, (7) diverse human body types, (8) increase ball pool limit.
- **Implemented**:
  - Tightened stage bounds (`wander r<=1.75m`, `fence r>2.25m`, `tap<=2.50m`) and added smooth camera tracking (`userSelectedAgentId` or active centroid) in `MuJoCoSimulationCore.cpp` / `main.cpp`.
  - Fixed rotation aspect ratio by adding `VulkanContext::SwapchainNeedsRecreate` (every-frame check), matching logical `ANativeWindow` orientation when `caps.currentExtent` lags behind (`win=1080x2424` vs `curExt=2424x1080` verified live on Pixel 9a!), and flagging `OUT_OF_DATE`.
  - Fixed sleep/resume lifecycle (`simPaused`, `simResumeReset`, 50ms catch-up cap, `InputHandler::ResetTouches`, `SensorHandler::OnResume` state reset + queue drain + 600ms spike mute).
  - Added `GATH` button (`GatherAllToCenter`, concentric rings up to 32 agents) and `RUN` toggle (`run_policy.bin` = `amp_pro_v10`, MD5 `68E8834409B0`, verified `6/6` body types circle-run `2.26 m/s`) with `G/H/N/U` glyphs in `OverlayUI`.
  - Added stuck get-up auto-switch (`4.0s` timeout cycles `calm_v5/crisp_r90/subdued_v6` + `yawShift +90°/+180°/-90°` + motor relax; verified live on Pixel 9a `a4: var 2->0 yawShift=90d` -> `up=1.00` in `1.48s`).
  - Added 6 real-scaled human body archetypes (`h=0.88–1.10, w=0.88–1.18, 42–90 kg`, proportional mass/inertia/damping/armature/actuator scaling, shirt colors, height-normalized `GETW`/`AMPW` obs, matching GPU skinning scale; `6/6` walk/run/getup verified in MuJoCo 4.1.0).
  - Increased `kMaxBalls` `12 -> 48` (`life=10.0s` + LRU recycling).
  - Fixed APK packaging to use Python `zipfile.ZIP_STORED` for `resources.arsc` (fixing PS5.1 `NoCompression` `-124` error) and stripped `libmujoco.so` (`56.6 MB -> 5.64 MB`, final APK `14,760,515 bytes`, `14.08 MB`, `MISSING_VS_V181=NONE`).
- **Verification**: Installed & tested live on Pixel 9a (`5B041JEBF23789`) — 60 FPS, `300.0 inf/s` (6 agents), all 6 body archetypes, `RUN` laps, 15 rapid balls, `GATH`, stuck get-up rescue, portrait/landscape resize, and post-sleep wake all passed; screenshots inspected. Uploaded APK + `index.html` to XREA.





### 2026-12-23 (23:30 JST) — `PHYSHUMAN v2.0.0` (`versionCode=42`) Realistic MPFB2/MakeHuman Model + Horizontal `TILT` Gravity Fix, Pixel 9a Verified & Uploaded to XREA
- **User Intent**: (1) Change `TILT` gravity baseline so a flat face-up phone yields straight-down gravity; (2) build & integrate a realistic human model using Blender 5.2 LTS + MPFB + MakeHuman CC0 assets.
- **Implemented**:
  - **Horizontal `TILT` baseline**: Defaulted `SensorHandler::filteredGravity_` to `{0, 0, -9.81}` (device `-Z` = down), exposed `VulkanContext::CurrentTransform()`, and mapped both gravity and back-tap impulses through `devToScreen` (`ROTATE_90/180/270`) + camera Yaw in `main.cpp`. Verified live on Pixel 9a (`TILT` ON while flat keeps all 3 agents upright with zero sideways drift).
  - **MPFB2 / MakeHuman (CC0) human asset pipeline**: Created `android_demo/tools/export_mpfb_human.py` & editable `android_demo/tools/mpfb_human_base.blend` (Blender 5.2 LTS, MPFB 2.0.18, `game_engine` rig, `feet_on_ground=False`). Exported `human_mesh.bin` (`HPM1`, `9,265 verts / 16,405 tris`, `976,156 B`, max edge `0.107m`) & `human_atlas.bin` (`HPT1`, `1024x1024 RGBA8 SRGB`, `4,194,316 B`, shirt desaturated for 6-color per-agent tinting, real alpha kept for hair bangs & eyebrows).
  - **Root causes caught & fixed during live Pixel 9a testing**:
    1. Blender 5.2 `DECIMATE` on `me.copy()` with unapplied MPFB2 shape keys exploded `skin` triangles (`max_edge=1.885m`, 5,306 broken tris). Fixed by building a shape-key-free mesh via `from_pydata` + `foreach_get/set` UV copy before `DECIMATE`, plus `--python-exit-code 1` and per-part `max_edge` assertions.
    2. Compositing `short02` hair (60% transparent) & `eyebrow002` (94% transparent) onto dark `[34,26,22]` produced a black band across the forehead. Fixed by preserving real alpha in `HPT1` (inpainting low-alpha RGB with mean hair/brow color) and adding `if (texSample.a < 0.35) discard;` in `pbr_skin.frag`.
    3. Added `--min-sdk-version 29 --target-sdk-version 35` to `aapt2 link` and excluded `*_bak.bin` policies from APK packing (`16,751,320 bytes`, `15.98 MB`, `MISSING_VS_V190=NONE`).
  - **C++/GLSL**: Updated `SkinnedHumanMesh.{h,cpp}` (`uv[2]`, 84B stride, `HPM1`/`HPT1` loaders), `VulkanRenderer.{h,cpp}` (`SRGB` atlas upload, `binding=4`, `location=6`, pool size `16->20`), `pbr_skin.{vert,frag}`, `THIRD_PARTY_NOTICES.txt`.
- **Verification**: Installed & verified live on Pixel 9a (`5B041JEBF23789`) — `60 FPS`, `150 inf/s` (3 agents) / `300 inf/s` (6 agents), realistic face/eyes/eyebrows/wispy bangs/logo shirt tinting/jeans/sneakers, `RUN`, `XRAY`, and horizontal `TILT` all confirmed in screenshots. Uploaded `PHYSHUMAN.apk` + `index.html` to XREA `/public_html/app/physhuman/`.

### 2026-12-23 (23:40 JST) — `PHYSHUMAN v2.1.0` (`versionCode=43`) Full PBR Materials (Normal + ORM Atlases), Pixel 9a Verified & Uploaded to XREA
- **User Intent**: Upgrade the realistic MPFB2/MakeHuman human shader from albedo-only to full PBR with Normal, Roughness, AO, and Metallic maps, then update Pixel 9a and XREA.
- **Implemented**:
  - `android_demo/tools/export_mpfb_human.py`: Added `human_normal.bin` (`1024x1024 UNORM` OpenGL tangent-space: real 4K `male_casualsuit02_normal.png` gain `1.15`, real 2K `short02_normal.png`, Sobel micro-normal `strength=2.6` for shoes, high-pass `strength=1.4` for skin, flat for eyes/brows) and `human_orm.bin` (`R=AO, G=Roughness, B=Metallic`: real 2K `male_casualsuit02_ao.png` remapped `0.30+0.70*ao`, per-material roughness `0.06` eyes, `0.30` lips, `0.40-0.44` leather/logo, `0.44-0.58` skin, `0.48-0.70` hair, `0.76-0.92` knit cloth/denim). Saved previews `normal_preview.png` / `orm_preview.png`.
  - `android_demo/native/src/gfx/VulkanRenderer.{h,cpp}`: Factored `uploadTex` helper, loaded `humanNormalImg_` / `humanOrmImg_` as `VK_FORMAT_R8G8B8A8_UNORM` (with neutral 1x1 fallbacks), added bindings `5` & `6` to `skinDSL_`/`skinDS_`, bumped descriptor pool `COMBINED_IMAGE_SAMPLER` `20 -> 24`, destroyed in `Shutdown`.
  - `android_demo/native/shaders/pbr_skin.frag`: Added Christian Schuler `dFdx/dFdy` cotangent-frame normal perturbation (`mapN.y = -mapN.y` matching top-left UV `+v` down), `orm` sampling, AO-occluded hemisphere diffuse + roughness-attenuated specular IBL approximation, and geometric-normal SSS wrap.
- **Verification**: Built `PHYSHUMAN_v210.apk` (`18,295,661 B`, `17.45 MB`, `MISSING_VS_V200=NONE`, `v3` signed, `zipalign -c -P 16 4` OK), verified live on Pixel 9a (3 & 6 agents, `60 FPS`, crisp denim creases / knit matte cloth / hair strand specular / leather sneakers / glossy eyes & lips / `XRAY`). Uploaded `PHYSHUMAN.apk` + `index.html` to XREA.

### 2026-12-23 (23:59 JST) — `PHYSHUMAN v2.2.0` (`versionCode=44`) Zero-Behavior-Change CPU/GPU Thermal Optimization, Pixel 9a Verified & Uploaded to XREA
- **User Intent**: Prevent Pixel 9a overheating by thoroughly reducing CPU and GPU load purely through optimization without changing physics behavior or visual quality.
- **CPU Optimizations**:
  - **MuJoCo 4.1.0 native island sleeping** (`MuJoCoSimulationCore.{h,cpp}`): Enabled `<flag sleep='enable'/>` and `sleep='init'`, implemented `WakeTree`, `SleepTree`, and public-API `SyncSleepArrays()`. Synced `mj_forward`/`mj_kinematics` before sleeping parked bodies so `mj_kinematics1` never wakes them on `qpos`/`xpos` mismatch. Verified live `nv_awake`: `1536 -> 117` (3 agents), `195` (5), `234` (6), `252` (6 + 3 balls), instant clean wake/sleep on `[-]`/`[+]`/`ThrowBallAtAgent`.
  - **NEON 4-row blocked MLP & fast SiLU** (`MlpPolicy.cpp`): Shared input vector across 4 output rows (4x lower L1/L2 traffic) + IEEE-754 range-reduced degree-5 Horner `FastExpNeon` / `SiLUNeon` eliminating scalar `std::exp()`.
  - **Build & Loop**: Added `-O3 -flto=thin -fno-math-errno` (`CMakeLists.txt`), changed outer `simThread` tick `120 Hz -> 60 Hz` (inner `200 Hz` physics & `50 Hz` policy unchanged), replaced deep-copy `SnapshotBuffer` with zero-alloc vector `swap`, cached unchanged `gravity` and `lockedAgentId` to skip redundant mutex locks.
- **GPU Optimizations**:
  - Tight `1024x1024` shadow map (`ortho [-4.5, 4.5]`, identical `8.79mm/texel`, 4x less shadow BW), removed dead `shadowPipe_` bind, 4-tap bilinear hardware PCF (`pbr_skin.frag`, `pbr_xray.frag`), multiply-chain Fresnel/rim replacing `pow`.
  - Quarter-res bloom (`ext/4`) with exact 5-tap hardware-bilinear Gaussian (`post_blur.frag`).
  - Hardware 3-level mipmaps (`1024->512->256`) on all 3 PBR atlases (`VulkanContext::CreateImage` + `vkCmdBlitImage`).
  - Idle `ParticleSystem` skip (skips compute dispatch, barrier, and 4,096-vert draw when all particles are dead).
- **Measured Thermal & Power Impact (Pixel 9a, 6 running agents, 60.0 FPS locked, 2+ min)**:
  - `BIG`: `77.0 -> 48.0 C` (`-29 C`), `MID`: `77.0 -> 47.0 C` (`-30 C`), `LITTLE`: `65.0 -> 47.0 C` (`-18 C`), `G3D`: `59.0 -> 46.0 C` (`-13 C`), `soc_therm`: `46.8 -> 38.9 C` (`-7.9 C`); CPU clocks dropped to `0.70-1.22 GHz`.
  - Uploaded `PHYSHUMAN.apk` (`18,295,661 B`, `MISSING_VS_V210=NONE`) + `index.html` to XREA.

### 2026-12-24 (04:35 JST) — `PHYSHUMAN v2.3.0` (`versionCode=45`) Autonomous Motion Polish (Run, Stop, Recovery Arms, Slow Walk + FSM Fix) & XREA Deploy
- **User Intent**: Diagnose and fix (1) occasional limp arms & short mincing run strides, (2) bent/crossed arms while standing, and (3) weak walk-to-stop; run an unattended local ~18h campaign (low AI credit usage), auto-verify, and update XREA only if improved without regressions (Pixel 9a disconnected).
- **Root Causes Measured (`diagnose_v220_issues.py`, all 6 body archetypes)**:
  1. Legacy `run_policy.bin` (`amp_pro_v10`, 2026-12-12): `slA=28.4–38.1%`, left arm limp (`ROM=40.9/17.1d`), short mincing steps (`0.63–0.74m, cad=3.3–4.1/s`), deep landing knees (`36–51d`), elbows `-75..-100d`, `cross=46.7–87.6%` (`add=66.9%`); CMU clips 9–13 also carried retargeted `shZ=+35/-43d` internal rotation.
  2. `recovery_policy.bin` (`recovery_r3`): stood with arms folded/crossed across chest **`100.0%`** of `getup_exit_states` (`bent85=100%, add=100%, shX=+22.5/-29.4d, el=-78.2/-94.8d, minHD=0.10`) and **`50.5%`** on 360° kicks (`IDLE PD` itself clean: `cross=0%, el=-10.1d, minHD=0.46`). `impact_r8` had `shZ=+26.1/-26.6d`, `stop_r3` rest had `shZ=+28.5/+4.2d`.
  3. `MuJoCoSimulationCore.cpp:1071, 1518` bypassed `stopPolicy_` and jumped straight from `MOVE_TO_USER_TARGET` to `IDLE` (`pp=15–22`, `1.74m` overshoot @ `1.35 m/s`); `stop_r3` took `2.9–4.5` extra walk steps (`6.8` from RUN).
- **Implemented & Trained (`run_18h_polish_campaign.py`, 4h11m early-stop convergence)**:
  - **C++ FSM Fix**: Routed both `MOVE_TO_USER_TARGET` arrival checks through `STUMBLE (hardImpact=false)` -> `stopPolicy_` and lowered walk-approach min speed `1.35 -> 0.90 m/s`; rebuilt & stripped `libhuman_physics_demo_v230.so` (`1,076,416 B`).
  - **`run_policy.bin` -> `run_r1a` (`C67807C1EA23`)**: `score 220.41 -> 7.38 (-96.7%)`, `falls=0/12` (all 6 archetypes circle-lap), **`cross=0.0%, add=0.0%, b85=0.0%`**, `slA_max=6.3%`, `slN=0.86`, `min_rom=29.8d`, `HS=8.4–19.5d`.
  - **`recovery_policy.bin` -> `recovery_r4a` (`9BC4781874FC`)**: **`cross_ex 100.0%->0.0%, bent55_ex 100.0%->0.0%, add_ex 100.0%->0.0%, cross_kk 50.5%->0.0%, minHD 0.10->0.46`** (`ex=24/24, kk=32/32, end_ch=0.2d, settle_med=0.28s`).
  - **`stop_policy.bin` -> `stop_r4a` (`4C4EF9EADBEB`)**: Trained from real `walk`/`run` mid-gait handoff bank (`stop_handoff_bank.npz`). `score 70.93 -> 44.88`, `mean_steps 3.79 -> 2.33` (`WALK 0.90: 1.8 stp/0.35m/0.56s`, `1.35: 2.4 stp/0.63m/0.78s`, `RUN 2.25: 4.6 stp/1.69m/1.22s`, `Stocky 1.35: pp 4->0, tp +19->+10.9d`), `shZ 27.7->2.4d`, `nudges=16/16`.
  - **`amp_policy.bin` -> `walk_r7a` (`E7C11CD56EA3`)**: Slow-stroll polish (`0.55: v 0.95->0.78, slA 18.0->10.9%, stA 15.0->11.1%`; `0.90: v 1.18->1.03, stA 19.1->13.6%`; `1.75: bent55 20.4->0.0%, stA 3.7->0.3%`; `eq_rmse 0.0286->0.0249, qacc 97.3->94.8, spd_err 0.288->0.169`).
  - **`impact_policy.bin` auto-rollback**: `impact_r9a` (`cross=0.0%, shZ=2.1d`) dropped `fsm50` `50/50 -> 49/50 (rf=1)` and was automatically reverted to `impact_r8` (`C7A24202095D`), keeping **`fsm50 = 50/50 (rf=0)`**.
- **Packaging & XREA Deploy**: Fixed `aapt2 link` manifest path to `apk_stage/AndroidManifest.xml` and set `JAVA_HOME=C:\Program Files\Android\Android Studio\jbr`. Built & verified `PHYSHUMAN_v230.apk` (`22,256,493 B`, `versionCode=45`, `targetSdk=35`, `resources.arsc` `ZIP_STORED`, `MISSING_VS_V220=NONE`, 16K `zipalign`, `apksigner` v3). Uploaded `PHYSHUMAN.apk` (`22,256,493 B`, `match=True`) + `index.html` (`11,659 B`, `match=True`) to XREA `/public_html/app/physhuman/`. Old active policies preserved as `*_v220_bak.bin`.
- **Modified/Added files**: `android_demo/native/src/physics/MuJoCoSimulationCore.cpp`, `android_demo/app/src/main/assets/policies/{run,stop,recovery,amp}_policy.bin`, `android_demo/dist/PHYSHUMAN_v230.apk`, `android_demo/dist/web/app/physhuman/{PHYSHUMAN.apk,index.html}`, `phc_motion_sim/train/{diagnose_v220_issues.py,train_run_natural_gpu.py,train_stop_natural_gpu.py,train_specialists_arms_gpu.py,train_walk_polish_r7_gpu.py,run_18h_polish_campaign.py}`, `docs/{PHC_HANDOVER,TRAINING_PLAYBOOK_LESSONS,DEVELOPMENT_HISTORY}.md`.

### 2026-12-24 (06:07–16:33 JST) — `PHYSHUMAN v2.4.0 → v2.4.3 → v2.5.0` (`versionCode=46..50`) 12h Autonomous Polish & Pure-Physics Vestibular Arm Counterbalance Reflex, XREA Deployed
- **User Intent**: Fix passive/limp arms during stumbles (real humans actively swing/outstretch their arms when stumbling) and continue autonomous local polishing up to ~12h with low AI credit usage; deploy verified improvements incrementally to XREA (Pixel 9a disconnected).
- **Phase 1–2 Multi-Wave Local GPU Campaigns (`v2.4.0 → v2.4.3`, `8.8h`, all `18,295,661 B / 17.4 MB`, `lib*.so` `ZIP_DEFLATED`, `resources.arsc` `ZIP_STORED`)**:
  - **`v2.4.0` (code=46, `07:49`)**: Promoted `impact_r10a` (`early=10.3/14.6d, dir=0.25, late=x0.0%/b0.0%/z2.0d`).
  - **`v2.4.1` (code=47, `09:27`)**: Promoted **`walk_r8b` (`3FF0C56810B5`)** — **`CoT 19.36 → 13.05 (-32.6%)`**, `slA 3.8% → 0.5%`, `stA 4.2% → 1.7%`, `0.55 m/s: slA 10.9→6.7%, stA 11.1→0.0%`, `1.75 m/s: slA 1.9→0.6%, b55=0.0%` (`walk_r7a` backed up as `*_v230_bak.bin`).
  - **`v2.4.2` (code=48, `10:45`)**: Promoted `impact_r11_adapt` (`late shZ 31.8→4.2d, cross 5.0→0.0%, b55 17.5→0.0%, dir=0.50`, but `fh_arch=1.28s`).
  - **`v2.4.3` (code=49, `13:39`)**: Promoted **`impact_r12a` (`8A21F02810CF`)** — **`fh_arch 1.28s → 0.16s`**, `surv=24/24, ws_stop=0.86s, ws_tp=10.6d, fh_min_tp=-10.1d, late=x0.0%/b55=0.0%/z4.4d`.
  - **Rejected & Lessons Logged**: All 3 RL arm-reflex reward formulations (`v1` `ef` chest-lean hack `+23.3d/-36d`, `v2` `vxy` pelvis-tilt hack `end_ch=23.4d` + `t_fade` clock bug, `v3` exogenous `0.68s/4.80s=14%` window dilution leaving `early=9–12/15–18d, dir=0.0`) were rejected by strict gates. `run_r2a/r2b/w5/r3a/r3b` improved straight running (`spE 0.358→0.083–0.132, cp 7.7–13.1d`) but all failed `Stocky` on tight circle laps (`r=1.55m`), so `run_r1a` (`6/6` at `cmd=2.35..3.05`) stayed active.
- **`v2.5.0` (code=50, `16:32`) — Pure-Physics Vestibular/Spinal Arm Counterbalance Reflex (`MuJoCoSimulationCore.cpp:1446–1480`)**:
  - **Design**: During `STUMBLE && !inGetup`, height-normalized `(vFwdN, vLatN)`, torso tilt `(pTilt, rTilt)`, and heading-frame angular velocity `(wF, wL)` drive real MuJoCo `forcelimited` `<position>` shoulder/elbow actuators (`rawAct[9..12, 14..17]`: counter-pitch `shY`, lateral outrigger `shX`, neutral `shZ=0`, natural elbow bend `el`). Strictly zero external force, zero animation, and **strictly `0.0` contribution when calmly standing or walking**.
  - **Gain Selection Across All 6 Body Archetypes**: Higher gains (`g=0.90`, `split_80_50_75`) caused `Stocky@90/270` reaction-torque falls (`lSx=+51.2d`), whereas unified **`g=0.55`** (`0.28` on calm `!hardImpact` stops) achieved strict zero regression:
    - Standard 40-kick (`0.75–1.95 m/s`): `IMP 40/40`, `REC 40/40`, peak arm actuator force **`0.583→0.319 (-45%)` / `0.745→0.345 (-54%)`**, peak `qacc 376→200 / 480→209`.
    - 6-Archetype `1.45*hS` 4-dir: `IMP 24/24` / `REC 23/24`, **`dir 0.04/0.09 → 1.00/1.00`** (Std `0.00→1.00`), `EARLY shY 11.4→17.4d / 14.9→19.1d`, `shX 18.6→25.4d / 18.6→28.2d`, `LATE cross=0.0%`.
    - 6-Archetype `WALK/RUN→STOP`: `24/24`, `LATE cross 5.5% → 2.3%`, `dist=0.68m, st=0.86s`.
    - 3-Variant `FSM50`: **`calm=50/50 (rf=0)`, `crisp=50/50 (rf=0)`, `subdued=46/50 (rf=4)`**.
  - **Build & XREA Verification**: Rebuilt & stripped `libhuman_physics_demo_v250.so` (`1,077,184 B`, SHA-256 `41b12e3dba4d352c`), packed `PHYSHUMAN_v250.apk` (`18,295,661 B`, `17.4 MB`, `versionCode=50`, `MISSING_VS_V220=NONE`, `arsc=ZIP_STORED`, `lib*.so=ZIP_DEFLATED`, `zipalign -c -P 16 4`, `apksigner verify`), confirmed internal SHA-256 & policy MD5s (`amp=3FF0C56810B5`, `imp=8A21F02810CF`), uploaded `PHYSHUMAN.apk` (`match=True`) + `index.html` (`12,916 B`, `match=True`) to XREA.
- **Diagnostics Logged**: `subdued_v6` `46/50 (rf=4)` passes all 5 real floor poses 100%; all 4 failures occur on `CrouchStumble` launching at `t=0.08s` with `vF=+2.97 m/s, vL=-1.72 m/s`. Follow-up `walk_r9a` (15m, `cot_pen_w=0.065, sym_w=5.8, lr=9e-6`) early-stopped at it=1440 (`HS 10→17.1d, slA 58.4%`, best remained `walk_r8b scR8=16.782, cot=13.05`), confirming `walk_r8b` convergence.
- **Modified/Added files**: `android_demo/native/src/physics/MuJoCoSimulationCore.cpp`, `android_demo/app/src/main/assets/policies/{amp,impact}_policy.bin`, `android_demo/apk_stage/libhuman_physics_demo_v250.so`, `android_demo/dist/PHYSHUMAN_v250.apk`, `android_demo/dist/web/app/physhuman/{PHYSHUMAN.apk,index.html}`, `phc_motion_sim/train/{test_vestibular_arm_reflex.py,run_12h_v240_campaign.py,train_walk_economy_r8_gpu.py}`, `phc_motion_sim/train/checkpoints/polish_12h_v240/XREA_DEPLOY_HISTORY.json`, `docs/{PHC_HANDOVER,TRAINING_PLAYBOOK_LESSONS,DEVELOPMENT_HISTORY}.md`.

### 2026-12-24 (18:56–20:06 JST) — `PHYSHUMAN v2.6.0` (`versionCode=51`) Fixed Wide-Stance Freeze (`IMP → REC` Auto-Handoff) + Added Full-Out `SPR` Sprint Mode (Preserving `JOG`), XREA Deployed
- **User Intent**: (1) Agents frequently froze in a wide-legged standing posture instead of naturally returning to quiet standing; (2) keep current `RUN` as a jog (`JOG`) and add a full-out sprint (`SPR`).
- **Root Cause Measured**:
  - `impact_r12a` balanced completely upright & stationary (`hSpd=0.00 m/s`) with wide feet (`fL=0.34–0.78m, fF=0.33–0.40m`) on **`15/72 (20.8%)`** of 6-archetype kicks (and `3/3` direct `lat_*` wide stances), never handing off to foot-gathering specialist `recovery_r4a` (`12/12` on wide stances!).
  - `TallLean (wS=0.88)` had `feetOk = 0.32×0.88 = 0.28m`, narrower than normal shoulder-width standing.
- **Implemented & Trained**:
  - **Wide-Stance Auto-Handoff (`MuJoCoSimulationCore.cpp`)**: When `!postGetup && !feetOk && upZ>0.86 && pz>0.79*hS && hSpd<0.25 && aSpd<1.0 && |eF/eL|<=0.12` persists for `>=0.45s`, hand off to `recoveryPolicy_` + `latScale = max(0.95, wS)`. Verified **`IMP_72: 57/72 → 72/72 (100%)`**, **`WIDE_STOP: 5/6 → 6/6`**, **`WIDE_IMP: 3/6 → 6/6`**, exact C++ 3-variant `FSM50`: **`calm=50/0, crisp=48/0, subdued=46/4`** (zero regression).
  - **3-Stage Locomotion (`RUN / JOG / SPR`)**: Added `SetLocomotionMode(int)` (`SimulationBridge.h`), `OverlayUI` `J`/`P` glyphs (`RUN` off / `JOG` amber = unchanged `run_r1a` / `SPR` crimson-orange = new `sprint_policy.bin`), wider camera tracking clamps (`±5.2m`/`±4.4m`) & shadow ortho (`±5.5m` following `camTarget`) in `SPR`.
  - **Dedicated Full-Out Sprint Policy (`train_sprint_natural_gpu.py`, CMU clips `9..13` `3.5–6.6 m/s`)**: `sprint_r1a` (`4.82 m/s`, `spE=0.052`, `slA=2.0–4.1%`) → `sprint_r1b` (`10/11`, `4.84 m/s`, `slA=2.4%`) → **`sprint_r1c`** (14m `phc_humanoid_stocky.xml` hardening with 6-arch gate, MD5 **`DED4B7DAE1F4`**): **`falls=0` (11/11)**, straight `2.14–4.37 m/s` (`slA=0.4–3.1%, air=51–56%, rom=48.8/48.7d, cross=0.0%`), **6/6 20-second track laps (`r=4.2–5.0m`, `TallBroad 4.22 m/s`)**, and **`0.50s` staged `2.0×hS` sprint decel → `stop_r4a`: `6/6` zero falls** (`TallLean 4.89 m/s → 1.92s`).
- **Build & XREA Verification**: Rebuilt & stripped `libhuman_physics_demo_v260.so` (`1,081,256 B`, SHA-256 `ce405eb2eb147e6d`), packed `PHYSHUMAN_v260.apk` (`19,618,748 B`, `18.7 MB`, `versionCode=51`, `versionName=2.6.0`, `MISSING_VS_V220=NONE`, `arsc=ZIP_STORED`, `lib*.so=ZIP_DEFLATED`, `zipalign -c -P 16 4`, `apksigner verify`), confirmed `sprint_policy.bin` MD5 `DED4B7DAE1F4`, uploaded `PHYSHUMAN.apk` (`match=True`) + `index.html` (`13,308 B`, `match=True`) to XREA.
- **Modified/Added files**: `android_demo/native/src/{bridge/SimulationBridge.h,physics/MuJoCoSimulationCore.h,physics/MuJoCoSimulationCore.cpp,gfx/OverlayUI.h,gfx/OverlayUI.cpp,gfx/VulkanRenderer.h,gfx/VulkanRenderer.cpp,main.cpp}`, `android_demo/app/src/main/assets/policies/sprint_policy.bin`, `android_demo/apk_stage/libhuman_physics_demo_v260.so`, `android_demo/dist/PHYSHUMAN_v260.apk`, `android_demo/dist/web/app/physhuman/{PHYSHUMAN.apk,index.html}`, `phc_motion_sim/train/train_sprint_natural_gpu.py`, `phc_motion_sim/train/checkpoints/polish_12h_v240/XREA_DEPLOY_HISTORY.json`, `docs/{PHC_HANDOVER,TRAINING_PLAYBOOK_LESSONS,DEVELOPMENT_HISTORY}.md`.

### 2026-12-24 (21:32–22:15 JST) — `PHYSHUMAN v2.7.0` (`versionCode=52`) `GATH` Fix, `WALK W6` Pivot-to-Straight, `JOG/SPR` Anti-Choppy Retrain (`sprint_r2`), `TILT FF2`, & FaceCapture `#3` HighQuality Head Integration, XREA Deployed
- **User Intent**: (1) `GATH` ineffective; (2) `JOG` & `SPR` sometimes take tiny rapid steps; (3) walking to ground-tap target drifts & orbits instead of turning to face target and walking straight; (4) `TILT` triggers stumble too easily while standing upright; (5) replace MPFB2 face with `\\TRUENAS\smb\FaceCapture\#3\HighQuality\` (face incl. forehead, both ears, and neck; exclude hairnet cap).
- **Root Causes Measured & Fixed**:
  - **`GATH`**: `SOCIAL_AVOIDANCE` pushed pairs apart within `1.15m` (`weight=1.35`) against a `0.72m` ring — launching agents *outward* (`2.10→2.92m`, `0/6`). Lowered gather avoidance (`rad=0.62m, wt=0.25`), widened rings (`0.88/1.48/2.05m`), raised `gatherTimer=15.0s`, applied `W6` steering -> **`0/6 → 6/6`**.
  - **`WALK` orbiting**: Old `targetYaw` crept at `1.85 rad/s` while immediately commanding full walk speed, and `walk_r8b` spins `±90°/s` at `spd=0.4, |dy|>=45°`. Implemented `W6` direct-bearing pivot hysteresis (`exit=0.48, enter=0.95`, `piv_spd=0.75, piv_k=0.70`, `effYaw=cur+0.5*velYaw`, `walk_k=2.4`) -> **`8/8 (100%)`** (`FWD 2.20s/0.10m`, `RIGHT 2.32s/0.13m`, `FAR_R 3.22s/0.08m`, `LEFT 2.74s/0.47m`; beats `OLD_v230 6/8`).
  - **`JOG` / `SPR` choppy steps**:
    - `JOG` (`run_r1a`): `r=1.55m` tight laps caused `4/18` stutter steps (`0.16s/0.47m`). Widened lanes to `r=2.65/2.90/3.15m` (`lookAhead=0.52`, `fenceR=3.80`, `main.cpp` clamps `±3.6/3.0m`) -> **`short=0/60`**.
    - `SPR`: Measured `sprint_r1c` straight `4.30 m/s` had `slA=41.0%, dtA=31.5%, min_sl=0.85m, min_dt=0.22s, short=9/16`. Retrained **`sprint_r2`** (`train_sprint_r2_gpu.py`, `26m`, `sym_w=6.0`, explicit `s_dur<0.31s`/`s_len<lt-0.20m` floor penalties + alternating L/R asymmetry penalty, MD5 **`CC7313FBF1A0`**): straight `4.30 m/s` **`sl=1.44–1.48m, dt=0.32–0.34s, min_sl=1.28m, min_dt=0.30s, short=0/11, slA=0.7%, dtA=2.7%, cross=0.0%`**, `4.80 m/s` **`slA=0.1%`**, 6-arch 20s laps **`6/6`** (`TallBroad 5.43 m/s`, `TallLean 5.30 m/s`), staged decel stops **`4/6 → 6/6`** (`sprint_r1c` backed up as `sprint_policy_v260_bak.bin`).
  - **`TILT`**: Added `FF2` otolith gravity-vector feedforward to `IDLE_LOOK_AROUND` PD (strictly `0` when flat `gMag<=0.02`, zero regression on `FLAT_STOP` / `FSM50`). Sustained upright hold improved **`2/2/4/4° → 8/8/10/10°` (`4×–5×`)** across `FWD/BACK/LEFT/RIGHT`.
  - **FaceCapture `#3` Integration (`android_demo/tools/export_mpfb_with_fc3.py`)**: Cropped hairnet elastic band + shirt scrap + extreme dark back-hair cleanly using UV-line detection + geometric plane cut + largest connected component (no noisy `lum<0.25` jaw pinholes), aligned via orthonormal pupil/ear frame (`scale=0.00948, det(R)=+1.0000`), hid MPFB `eyes`/`eyebrows`, refitted `short02` bangs & crown (`back` zero bald spot), color-matched MPFB hands/neck skin, reclaimed `eyes`/`eyebrows` quadrants into a tight **`512×512` `fc_face` tile** (`1024×1024` unchanged -> zero VRAM bloat!), mouth-scoped lip gloss (`0.34`), glossy corneas (`0.07`), matte skin (`0.48–0.64`). Deployed `human_mesh.bin` (`10,813` verts / `18,340` tris, `1,129,408 B`) + `human_{atlas,normal,orm}.bin` after Blender 6-angle + ORM/Normal visual inspection.
- **Build & XREA Verification**: Rebuilt & stripped `libhuman_physics_demo_v270.so` (`1,083,024 B`, SHA-256 `7c2b2d41db706c34`), packed `PHYSHUMAN_v270.apk` (`20,065,212 B`, `19.1 MB`, `versionCode=52`, `versionName=2.7.0`, `MISSING_VS_V220=NONE`, `arsc=ZIP_STORED`, `lib*.so=ZIP_DEFLATED`, `zipalign -c -P 16 4`, `apksigner verify` v3 OK), confirmed in-APK `sprint_md5=CC7313FBF1A0`, `so_sha=7c2b2d41db706c34`, uploaded `PHYSHUMAN.apk` (`match=True`) + `index.html` (`15,423 B`, `match=True`) to XREA. Pixel 9a disconnected (device visual check pending).
- **Modified/Added files**: `android_demo/native/src/{physics/MuJoCoSimulationCore.h,physics/MuJoCoSimulationCore.cpp,main.cpp}`, `android_demo/tools/export_mpfb_with_fc3.py`, `android_demo/app/src/main/assets/{models/human_mesh.bin,models/human_atlas.bin,models/human_normal.bin,models/human_orm.bin,policies/sprint_policy.bin}`, `android_demo/apk_stage/libhuman_physics_demo_v270.so`, `android_demo/dist/PHYSHUMAN_v270.apk`, `android_demo/dist/web/app/physhuman/{PHYSHUMAN.apk,index.html}`, `phc_motion_sim/train/train_sprint_r2_gpu.py`, `docs/{PHC_HANDOVER,TRAINING_PLAYBOOK_LESSONS,DEVELOPMENT_HISTORY}.md`.

### 2026-12-24 23:23 〜 2026-12-25 04:43 JST — `PHYSHUMAN v2.8.0` (`versionCode=53`) 6-Hour Autonomous Training: `WALK` Upright/Anti-Sway (`walk_r12_upright`), `JOG` Straight Target Pursuit (`jog_tall`), `SPR` Steady Bidirectional Steering (`spr_tall`), Full 6-Archetype 20s Laps `6/6` & Zero FSM50 Regression
- **User Intent**: (1) `JOG` does not run straight to the tapped target point; (2) during `WALK`, the upper body occasionally stays unnaturally tilted; (3) the body sways unnaturally at other times; (4) run 6 hours of autonomous training & updates (Pixel 9a disconnected).
- **Root Causes Measured & Critical Evaluation Bugs Caught**:
  1. **`D.build_obs` 4th-argument double subtraction**: `diagnose_v220_issues.build_obs(d, sids, pa, desired_yaw, ...)` subtracts `cy` internally; passing relative `dy_c`/`dy_d` caused false zero-turning diagnostics on `RUN` and false `W6=1/6` rejections on `WALK`. Fixed across all 3 evaluators to pass `cy + dy_rel` (plus open-loop `dyaw=0` drift check).
  2. **Missing `phc_humanoid_stocky.xml` silent fallback**: Trainers fell back to `phc_humanoid.xml` (`Standard`), leaving `Stocky`/`TallBroad` unhardened. Created exact `phc_humanoid_stocky.xml` (`hS=0.92, wS=1.18, fS=1.1785`) and `phc_humanoid_tall.xml` (`hS=1.10, wS=0.88, fS=0.9370`) with exact `invH` obs/amp normalization and `qpos[2]` reset scaling.
  3. **Extreme archetype balance (`20s` lap gate)**: Hardening only on `Stocky` caused `TallLean` to fall late in 20s laps (`SPR s=629`, `JOG s=173`); a 16m `TallLean` hardening pass (`harden_tall_v280.py`) resolved both to **`6/6` 20s laps**.
  4. **C++ `MOVE_TO_USER_TARGET` exclusion**: `MuJoCoSimulationCore.cpp` skipped `W6` direct-bearing steering for `useRunPolicy` (`JOG`) and `useSprintPolicy` (`SPR`). Extended direct body-yaw bearing + `0.45*velYaw` blend steering to `JOG` (`gain=1.15`, arrival `0.38m`/`0.42m`) and `SPR` (`gain=1.10`, arrival `0.48m`/`0.52m`), and raised `WALK` `W6` pivot `gain=0.70→1.50, thr=0.48→0.38`.
- **Promoted Final Winners (`v2.7.0` backed up as `*_v270_bak.bin`, excluded from APK)**:
  - **`amp_policy.bin` (`walk_r12_upright`, MD5 `F2AD4E6E8C00`)**: `sc9=133.81 → 20.74`, `ok=True, ok_r9=True`, **`chR_max=10.82° → 1.38°`** (all 6 archetypes `0.55–1.35 m/s`: `-0.2°..-1.4°`), **`chP=-3.05° → +1.2°..+2.1°`**, **`hdR±5.50° → ±0.6°..±1.6°`**, **`drift_055=18.83 → 2.45°/s`**, `slA=1.9%`, **`stA=0.0%`**, `hs=8.9/7.1°`, `eq_rmse=0.0208`, `qacc=101.5`, `cross=0.0%`, **`W6=8/8 (avg_lat=0.542m)`**.
  - **`run_policy.bin` (`jog_tall`, MD5 `159FE94E991A`)**: `sc=401.85 → 6.33`, `ok=True`, **`arr=0/6 → 6/6 (avg_lat=0.276m)`**, `turn=-96.4/-3.0/+122.0°/s`, **`chP=+14.61° → +6.1°..+7.2°`**, **`|chR|max=1.2° (std 0.8°–2.0°)`**, **`hdR_std=0.8°–2.1°`**, `cross=0.0%`, **`20s 6-arch laps=6/6`, `short=0`**.
  - **`sprint_policy.bin` (`spr_tall`, MD5 `8745C58DA791`)**: `sc3=184.80 → 10.08`, `ok_r3=True`, **`turn=-34.1/-27.7 → -98.1/+104.1°/s`**, **`|chR|max=0.3° (std 2.1°–3.5°, was ±7.73°)`**, **`hdR_std=0.9°–1.7° (was ±10.55°)`**, `spE=0.11`, `v_hi=4.60`, `short_43=0`, `str_slA=3.2%`, `str_dtA=0.9%`, `cross=0.0%`, **`6tgt=6/6 stops=6/6 (avg_lat=0.502m)`**, **`20s 6-arch laps=6/6 stops=6/6`**.
  - **3-Variant `FSM50` Regression Check**: **`calm=50/50 (rf=0)`, `crisp=48/50 (rf=0)`, `subdued=46/50 (rf=4)`** (zero regression).
- **Build Verification**: Rebuilt & stripped `libhuman_physics_demo_v280.so` (`1,083,744 B`, SHA-256 `0751df5221a90e06`), packed `PHYSHUMAN_v280.apk` (`20,065,212 B`, `19.1 MB`, `versionCode=53`, `versionName=2.8.0`, `MISSING_VS_V270=NONE`, `BAK_LEAK=0`, `resources.arsc ZIP_STORED(0)`, `lib*.so ZIP_DEFLATED(8)`, `zipalign -c -P 16 4` OK, `apksigner verify` v3 OK). Updated `dist/web/app/physhuman/index.html`.
- **Modified/Added files**: `android_demo/native/src/physics/MuJoCoSimulationCore.cpp`, `android_demo/app/src/main/assets/policies/{amp,run,sprint}_policy.bin`, `android_demo/apk_stage/libhuman_physics_demo_v280.so`, `android_demo/dist/PHYSHUMAN_v280.apk`, `android_demo/dist/web/app/physhuman/{PHYSHUMAN.apk,index.html}`, `phc_motion_sim/models/{phc_humanoid_stocky,phc_humanoid_tall}.xml`, `phc_motion_sim/train/{train_walk_upright_r9_gpu,train_run_steer_r4_gpu,train_sprint_steady_r3_gpu,run_6h_v280_campaign,run_4h_v280_wave2,run_3h_v280_wave3,run_2h_v280_stocky_final,harden_tall_v280}.py`, `docs/{PHC_HANDOVER,TRAINING_PLAYBOOK_LESSONS,DEVELOPMENT_HISTORY}.md`.

### 2026-12-25 06:47 — 07:05 JST — `PHYSHUMAN v2.9.0` (`versionCode=54`) Christmas Mode (`XMAS` w/ Archetype-Colored Procedural Santa Outfits, Twilight Snow Scene & HDR Trees) + `WALK W6` Sharp-Turn Short-Step Fix
- **User Intent**: (1) Add a Christmas mode with Santa outfits (reusing each archetype's existing body color instead of red) and festive background/atmosphere, using license-clean assets; (2) fix the remaining very rare short-step ("トコトコ歩き") walk; (3) publish the updated APK to XREA (Pixel 9a disconnected).
- **Design & Root-Cause Fixes**:
  1. **100% License-Clean Procedural Christmas & Santa Assets**: Zero third-party assets added (no MPFB Santa outfit found). Built bespoke C++20 procedural meshes tailored to `human_mesh.bin` (`b0 pelvis`, `b1 spine`, `b2 chest`, `b3 head`, `b5/b8 forearm`, `b11/b14 shin`) in `VulkanRenderer.cpp`: archetype-tinted (`a.shirtColor`) drooping quadratic-Bezier Santa hat (peak `y=0.392`, tip exactly meeting pom-pom center `{0.130, 0.262, -0.076}`, brim tilt matched via `fwd={0,-sn,cs}`), white fur brim/pom-pom/collar/curved chest placket/spine placket/coat hem/wrist cuffs/boot cuffs, black leather belt, and gold buckle (existing torso shirt already tinted with `a.shirtColor`). Hidden automatically when `xrayBlend >= 0.55f`.
  2. **Festive Winter Twilight Atmosphere & Background**: Added `SceneUBO::xmas_params` across all 5 shaders (`line.vert`, `pbr_xray.{vert,frag}`, `pbr_skin.{vert,frag}`), blending sky/fog to winter twilight indigo (`{0.024,0.044,0.105}`), key light to warm lantern gold, and floor to sparkling moonlight snow (`ICE`-compatible). Added unlit HDR emissive bypass (`if (sss < -0.5) color = albedo * (-sss);`) driving Bloom for 11 perimeter snow-dusted evergreen pine trees (4.8m hero centerpiece at `{0,0,-7.2}`, riding `earthquakeVisualOffset`), 110 twinkling ornament spheres, rotating topper stars, and 260 billboarded bokeh snowflakes in 1 draw call (fading via `albedo * xb` with constant `sss < -0.5`). Added non-overlapping `XMAS` toggle button (portrait `{0.74,0.125,0.97,0.180}`, landscape `{0.415,0.055,0.550,0.145}`).
  3. **Rare Short-Step ("トコトコ歩き") Root Cause & Fix**: Diagnostics showed straight `WALK` (`0.55–1.15 m/s`, all 6 archetypes) had `0%` short steps; short `dt<0.30s` occurred almost exclusively on `Stocky (hS=0.92, wS=1.18)` during sharp turns (`±60–90°`) at `cmdSpd=1.00–1.35 m/s` (`4.9–12.3%`, open-loop test `8/136 = 5.9%`, vs `0.0%` at `<=0.85 m/s`). Added smooth `W6` `turnCap` in `MuJoCoSimulationCore.cpp` capping `spdT` to `0.85 m/s` for `|errB| in [0.25..0.65]` (no policy retraining needed). Measured: **`Stocky` sharp-turn `short_dt: 8/136 (5.9%) → 0/128 (0.0%)`**; 4-archetype `W6` remained **`8/8 (100%), falls=0, short_dt=0, short_sl=0`**, identical `avg_lat`.
- **Build, Verification & XREA Publish**:
  - Recompiled 5 `.spv` shaders (`line.vert`, `pbr_xray.{vert,frag}`, `pbr_skin.{vert,frag}`), rebuilt & stripped `libhuman_physics_demo_v290.so` (`1,116,752 B`, SHA-256 `11b490544ffd5b66`).
  - Packed, aligned, signed & audited `PHYSHUMAN_v290.apk` (`20,085,692 B`, `19.16 MB`, `versionCode=54`, `versionName=2.9.0`, `SIGNED ENTRIES=39`, `MISSING_VS_V280=NONE`, `BAK_LEAK=0`, `resources.arsc=ZIP_STORED(0)`, `lib*.so=ZIP_DEFLATED(8)`, `zipalign -c -P 16 4` OK, `apksigner verify` v3 OK).
  - Updated `dist/web/app/physhuman/index.html` (`19,772 B`) and uploaded both atomically to XREA `/public_html/app/physhuman/` (`PHYSHUMAN.apk: match=True`, `index.html: match=True`). Pixel 9a disconnected (on-device visual check pending).
- **Modified files**: `android_demo/native/shaders/{line.vert,pbr_xray.vert,pbr_xray.frag,pbr_skin.vert,pbr_skin.frag}`, `android_demo/native/src/platform/InputHandler.{h,cpp}`, `android_demo/native/src/gfx/{OverlayUI.h,OverlayUI.cpp,VulkanRenderer.h,VulkanRenderer.cpp}`, `android_demo/native/src/main.cpp`, `android_demo/native/src/physics/MuJoCoSimulationCore.cpp`, `android_demo/apk_stage/libhuman_physics_demo_v290.so`, `android_demo/dist/PHYSHUMAN_v290.apk`, `android_demo/dist/web/app/physhuman/{PHYSHUMAN.apk,index.html}`, `docs/{PHC_HANDOVER,TRAINING_PLAYBOOK_LESSONS,DEVELOPMENT_HISTORY}.md`.

### 2026-12-25 08:14 — 08:45 JST — `PHYSHUMAN v2.10.0` (`versionCode=55`) Pure-Physics Jump Over Fallen Agents (`jump_policy.bin`) + 6+-Step `<=30cm` Shuffle Walking Root-Cause Fix
- **User Intent**: (1) Rare straight/general shuffling persists (`6+` consecutive steps `<= 30 cm`); (2) learn a pure-physics jump motion so agents occasionally try to leap over fallen agents (no new obstacle props needed — outcome of clearing vs tripping/falling emerges naturally from physics).
- **Root Cause & Solutions**:
  1. **`6+` Consecutive `<= 30 cm` Shuffle Fix**: Exhaustive cross-policy scan across all 6 policies (`walk`, `jog`, `spr`, `stop`, `imp`, `rec`) × 6 archetypes × turns/pushes/lean/tilt/ice found **0 hits** on `walk`/`jog`/`spr`/`imp` and **all 21 hits** on **`stop_policy.bin` (`8/36`, max 7 steps)** and **`recovery_policy.bin` (`2/36`, max 11 steps)**. Added real lift-then-plant step tracker inside `STUMBLE` in `MuJoCoSimulationCore.{h,cpp}` escalating `>= 2` consecutive `<= 0.30 m` steps straight to `impact_policy.bin` (`shufEscalate`, ping-pong guard `allowWideHo = (!shufEscalate || hSpd < 0.12)`). Verified: **`stop ge6: 8/36 → 0/36 (max 7→3, tot_sh 139→80)`**, **`rec ge6: 2/36 → 0/36 (max 11→4, tot_sh 110→63)`**, normal `WALK/JOG/SPR → STOP` handoffs all **`6/6`** (`WALK` unchanged), `FSM50 = 50/50 (rf=0)`.
  2. **Pure-Physics Hurdle Jump (`jump_policy.bin`, MD5 `71CF181ABEBC`)**: Downloaded & retargeted 14 real CMU jump/leap clips (`16_01..10, 13_11, 49_04..05, 118_01..02`) into standalone `phc_motion_sim/data/jump_clips.bin` (`1,040.3 KB`, `phc_clips.bin` untouched). Trained 149D `AMPW` policy via `train_jump_gpu.py` (RTX 3060 Ti, `44,051 FPS`, `39.3M` steps, 14.9m, mirrored + 3× air-oversampled AMP transitions, 35% jump RSI / 65% real walk-jog-run approach starts, one-shot `best_clear` peak clearance reward). Added probabilistic trigger (`50%` roll once per encounter, skipping `SOCIAL_AVOIDANCE` repulsion for downed agents when attempting to jump) and **post-apex touchdown exit** (`jumpTimer >= 0.44f && mfz > 0.14f*hS` arms `jumpHadAir`, exiting at `mfz < 0.06f*hS || jumpTimer >= 1.04f` to prevent double-jumping). Measured across 6 archetypes: **`WALK`: `6/6` clear `>=0.25m@0.9m` (`avg_clr=0.66m`, `5/6` land), `JOG`: `6/6` land (`avg_clr=0.49m`), `SPR`: `2/6` land (`avg_clr=0.48m`)**.
- **Build & Verification**:
  - Built & stripped `libhuman_physics_demo_v2100.so` (`1,120,064 B`, SHA-256 `6e9b988cae796e03`), packed `PHYSHUMAN_v2100.apk` (`21,408,777 B`, `20.42 MB`, `versionCode=55`, `versionName=2.10.0`, `SIGNED ENTRIES=40`, `MISSING_VS_V290=NONE`, `ADDED=['assets/policies/jump_policy.bin']`, `BAK_LEAK=0`, `resources.arsc=ZIP_STORED(0)`, `lib*.so=ZIP_DEFLATED(8)`, `zipalign -c -P 16 4` OK, `apksigner verify` v3 OK).
- **Modified/Added files**: `phc_motion_sim/data/{download_and_retarget_jump.py,jump_clips.bin,jump_clips_meta.json}`, `phc_motion_sim/train/train_jump_gpu.py`, `android_demo/app/src/main/assets/policies/jump_policy.bin`, `android_demo/native/src/physics/MuJoCoSimulationCore.{h,cpp}`, `android_demo/apk_stage/libhuman_physics_demo_v2100.so`, `android_demo/dist/PHYSHUMAN_v2100.apk`, `android_demo/dist/web/app/physhuman/{PHYSHUMAN.apk,index.html}`, `docs/{PHC_HANDOVER,TRAINING_PLAYBOOK_LESSONS,DEVELOPMENT_HISTORY}.md`.

### 2026-12-25 09:44 — 10:05 JST — `PHYSHUMAN v2.11.0` (`versionCode=56`) CPU/GPU Optimizations + `Stocky` Jump Double-Bounce Fix (`jump_v2` Negative Result Logged)
- **User Intent**: Autonomous improvement + CPU/GPU optimizations (no visual or physics degradation; Pixel 9a disconnected).
- **CPU/GPU Optimizations Implemented**:
  - `MlpPolicy.cpp`: NEON 4-wide obs normalization, 8-wide unrolled `Linear4` with register-only `vpaddq_f32` horizontal reduction (zero stack spill), 2-step Newton-Raphson `SiLUNeon` reciprocal.
  - `CMakeLists.txt`: Added `-ffp-contract=fast -fvisibility=hidden` to Release flags (`ANativeActivity_onCreate` verified exported; stripped `.so` **`1,120,064 → 1,111,088 B`, `-8,976 B`**).
  - `MuJoCoSimulationCore.cpp`: Zero-allocation `WriteSnapshot` reusing existing `agents`/`boneTransforms`/`muscleActivations` buffers (`memcpy`) + `balls.reserve(kMaxBalls)`.
  - `OverlayUI.{h,cpp}`: Dirty-state cache skipping vertex rebuild & VB memcpy when UI state & orientation are unchanged, plus resetting `cacheValid_`/`cachedVertCount_` in `Init()`/`Shutdown()` (prevents stale blank UI after swapchain recreate).
  - `pbr_xray.frag` (`.spv` `12,132 B`): Moved `if (sss < -0.5)` HDR emissive bypass to top of `main()`, skipping PCF shadow fetches, GGX BRDF, SSS, and ambient on all 381 bulbs/stars/flakes.
  - `post_composite.frag` (`.spv` `4,016 B`): Replaced slow-mo vignette `length()` (`sqrt`) with `dot(sd, sd) * 2.6`.
  - `VulkanRenderer.{h,cpp}`: Merged same-bone same-material Santa fur (`13 → 11` draws/agent), pre-baked static 11-tree meshes (`33 → 3` draws at steady state `xb>=0.99f`), pre-baked 8 twinkling ornament batches (`110 → 8` draws), and precomputed `snowSeeds_[kSnowCount]` (eliminates `780 sin() + 780 floor()` calls/frame).
- **Autonomous RL Improvement (`jump_v2`) & Root-Cause Fix**:
  - `train_jump_v2_gpu.py` (`Stocky` 6.5m → `Standard` 6.5m, 16M steps each) degraded `jump_v1` (`sc=408.59, ok=13/18, clr=11/18`) because `ac.critic` and `AmpDiscriminator` were freshly randomly initialized against a converged policy (`Stocky` peak `ok=14/18` dropped `clr` to `5/18`; `Std` collapsed to `ok=4/18`). Rejected `jump_v2`; kept `jump_policy.bin` = `jump_v1` (`71CF181ABEBC`).
  - Foot-clearance diagnostics across all 18 runs (`6 archetypes × 3 modes`) showed initial squat windup is always `<=0.15*hS` (`t<=0.16s`), while **`WALK Stocky` takes off early (apex `0.32s / 0.35*hS`, touchdown `0.56s`)** — completely bypassing `v2.10.0`'s `jumpTimer >= 0.44f` gate, triggering an unintended second jump, and falling at `1.04s` timeout! Updated gate to **`jumpTimer >= 0.30f && mfz > 0.20f * hS`** -> **`WALK` landing survival `5/6 → 6/6 (avg_clr=0.64m, c5)`**, **`JOG 6/6 (0.49m, c2)`**, **`SPR 2/6 (0.48→0.50m, c3)`**.
- **Build, Audit & XREA Verification**:
  - Rebuilt & stripped `libhuman_physics_demo_v2110.so` (`1,111,088 B`, SHA-256 `6fd1c639190a19fb`), packed/aligned/signed/audited `PHYSHUMAN_v2110.apk` (`21,404,681 B`, `20.41 MB`, `versionCode=56`, `versionName=2.11.0`, `SIGNED_ENTRIES=40`, `MISSING_VS_V2100=NONE`, `ADDED=[]`, `BAK_LEAK=0`, `arsc=ZIP_STORED(0)`, `lib*.so=ZIP_DEFLATED(8)`, `zipalign -c -P 16 4` OK, `apksigner verify` v3 OK, in-APK `jump_md5=71CF181ABEBC`).
  - Uploaded `PHYSHUMAN.apk` (`21,404,681 B`, `match=True`) and `index.html` (`24,383 B`, `match=True`) atomically to XREA `/public_html/app/physhuman/`. Pixel 9a disconnected (on-device FPS/thermal/visual verification pending).
- **Modified/Added files**: `android_demo/native/CMakeLists.txt`, `android_demo/native/shaders/{pbr_xray.frag,post_composite.frag}`, `android_demo/app/src/main/assets/shaders/{pbr_xray.frag.spv,post_composite.frag.spv}`, `android_demo/native/src/physics/{MlpPolicy.cpp,MuJoCoSimulationCore.cpp}`, `android_demo/native/src/gfx/{OverlayUI.h,OverlayUI.cpp,VulkanRenderer.h,VulkanRenderer.cpp}`, `phc_motion_sim/train/train_jump_v2_gpu.py`, `android_demo/apk_stage/libhuman_physics_demo_v2110.so`, `android_demo/dist/PHYSHUMAN_v2110.apk`, `android_demo/dist/web/app/physhuman/{PHYSHUMAN.apk,index.html}`, `docs/{PHC_HANDOVER,TRAINING_PLAYBOOK_LESSONS,DEVELOPMENT_HISTORY}.md`.

### 2026-12-25 14:10 — 14:13 JST — `PHYSHUMAN v2.11.1` (`versionCode=57`) Fixed `XMAS` Snow Disappearing After Long Runtime
- **User Bug Report**: Snow disappears in `XMAS` mode after running for a long time.
- **Root Cause**: `VulkanRenderer.cpp` computed snowflake height via `0.15f + std::fmod(sd.ry - simT * sd.spd + 700.0f, 7.0f)`. Once `simT * sd.spd > sd.ry + 700.0f` (~10.6 min at `spd=1.10 m/s` to ~21.2 min at `spd=0.55 m/s`), the dividend became negative and C++ `std::fmod` returned negative offsets, pushing flakes underground (`[-6.85, 0.15)`). All other `simT` wraps (`sx`/`sz` via `wrapPos`, trigonometric `sin`/`cos`/rotation) were checked and unaffected.
- **Fix & Verification**: Replaced with `double` positive modulo wrap (`wy = std::fmod(double(sd.ry) - snap.simTimeSeconds * double(sd.spd), 7.0); if (wy < 0.0) wy += 7.0; sy = 0.15f + float(wy);`), verified `0.15 <= sy < 7.15` over `0..1e9 s`. Rebuilt & stripped `libhuman_physics_demo_v2111.so` (`1,111,160 B`, SHA-256 `35382716ab075e89`), packed/aligned/signed/audited `PHYSHUMAN_v2111.apk` (`21,404,681 B`, `20.41 MB`, `versionCode=57`, `versionName=2.11.1`, `SIGNED_ENTRIES=40`, `MISSING_VS_V2110=NONE`, `BAK_LEAK=0`, `arsc=ZIP_STORED(0)`, `lib*.so=ZIP_DEFLATED(8)`, `zipalign -c -P 16 4` OK, `apksigner verify` v3 OK). Uploaded `PHYSHUMAN.apk` (`match=True`) and `index.html` (`24,915 B`, `match=True`) atomically to XREA `/public_html/app/physhuman/`.
- **Modified files**: `android_demo/native/src/gfx/VulkanRenderer.cpp`, `android_demo/apk_stage/libhuman_physics_demo_v2111.so`, `android_demo/dist/PHYSHUMAN_v2111.apk`, `android_demo/dist/web/app/physhuman/{PHYSHUMAN.apk,index.html}`, `docs/{PHC_HANDOVER,DEVELOPMENT_HISTORY}.md`.

### 2026-12-26 00:50 – 02:16 JST — `PHYSHUMAN v2.12.0` (`versionCode=58`) `JOG/SPR` Shuffle Fix + Biomechanics-Grounded Arm Swing & Spine Refinement
- **User Intent**: Fix remaining shuffle walking (especially high-probability on `startup → JOG → SPR → RUN settle → JOG`), compare `JOG`/`SPR` arm swing against real human biomechanics & mocap, and retrain improved policies.
- **Root Causes Found**:
  1. **FSM / Transition (`MuJoCoSimulationCore.cpp`)**: `SetLocomotionMode(1/2)` left stale `hardImpact`, `postGetup`, `sprintDecelTimer`, `wideStanceHold`, `shufStreak`, `shufEscalate`; `JOG` ramp started too slow (`1.25/1.30 m/s`); `fenceR=3.80f` triggered abrupt `(0,0)` U-turns when returning from `SPR` (`r=4.2..5.9m`).
  2. **AMP Reference Contamination (`phc_clips.bin`)**: Per-clip inspection proved `c6..c8` are walk (`Relb=-12..-59°`) and `c12..c13` contain **speed bucket-0 standing/walk frames** (`103+38` raw → `4800/7800` = **62%** of AMP transitions; `c13` `Relb=-118.7..-34.8°, mean -70.9°`), whereas pure running clips **`c9..c10`** (`Relb=-119.2..-69.1°, mean -87.6..-92.8°, abdZ=±10..13°, chZ=±3°`) and **`c11`** (`Relb=-123.1..-79.1°, mean -100.3°, shY=+7.6..+53.8°`) match human biomechanics.
  3. **Training Infrastructure Bugs**: (a) Missing `env.reset_mask(done)` in rollout loop caused late collapse (`falls=12`); (b) relative `out_dir = root / args.out_dir` wrote into `phc_motion_sim/checkpoints/` instead of `train/checkpoints/`; (c) **`std=0.05 × torch.amp.autocast("bfloat16")` caused `9.3%` avg / `63.7%` max PPO ratio error (`exp(lp_b - lp_f32)`) BEFORE any weight update**, triggering false `[0.8, 1.2]` clipping and preventing elbow flexion!
  4. **Reward Balance**: Un-gated `r_quiet_spine + r_el_dyn` caused `spr_r5_std` to trade `4.16→2.63 m/s` (`abdZ 73.5→25.7°, chZ 38.6→18.4°, el_rom=19.3°`); conversely `r_spd_big=2.35` overwhelmed `r_quiet_spine` (`corr(abs(abdZ), rb)=-0.023`). Also `SprintSteadyR3Env._sample_goals` never trained `±120/180°` startup pivots (`t6` failures).
- **Fixes & Final Results**:
  - **C++ (`MuJoCoSimulationCore.cpp`)**: Cleared stale state flags on `SetLocomotionMode(1/2)`, raised `JOG` ramp start (`1.65/1.75 m/s`), added smooth inward spiral (`targetR = max(lapRadius, curR - 1.10f)` when `curR > lapRadius + 0.6f`) and `fenceR=5.20f`.
  - **Training (`train_jog_biomech_r6_gpu.py`, `train_spr_biomech_r5_gpu.py`, `eval_jog_spr_arms_and_sym.py`, `verify_v2120_sequence.py`)**: Pure FP32 (removed all `bfloat16` autocast), `c9..c10` (`JOG`) / `c9..c11` (`SPR`), `env.reset_mask(done)`, `out_dir` fix, `r_sz_nat ±0.14` + `pen_cross_ex`, 30% sharp startup pivots (`SPR`), `spd_pen * 140.0`.
  - **`run_policy.bin` = `jog_biomech_r12_std` (MD5 `C0D40D1D14FD2583014D2666AD45C680`, old `159FE94E...` backed up as `run_policy_v2111_bak.bin`)**: `score 404.42 → 145.87 (-63.9%)`, `falls=0`, `t6=6/6 (lat 0.718→0.477m)`, `laps=5/6` (`Stocky` `t=5.9s`), `laps_sh_dt 21→0`, `sh_dt 12→1`, `turn90 5/6→6/6`, `turn_ok=False→True (-75.4/-3.3/+75.4°/s)`, `el_mean -59.0° (ROM 8.1°) → -84.5° (ROM 34.4°, fwd=-97.2°/bak=-66.8°)`, `shY -20..+25 → -20..+53°`, `rhX -0.05 → -0.24m`, `cross 20.0% → 2.4%`, `chR/hdR 3.2/5.0° → 2.1/2.2°`.
  - **`sprint_policy.bin` = `spr_biomech_r12_std` (MD5 `C96F6B6B016574F685B7308DDA1E0FFD`, old `8745C58D...` backed up as `sprint_policy_v2111_bak.bin`)**: `score 258.93 → 233.05 (-10.0%)`, `falls=0`, `t6=6/6 (lat 0.698→0.445m)`, `laps=5/6`, `std_v=4.08 m/s`, `stk_slA 1.9→0.3%`, `stk_dtA 4.5→1.5%`, `abdZ 73.5→65.8°`, `chZ 38.6→35.5°`, `el_mean -80.7° (ROM 7.4°) → -86.2° (ROM 12.6°, fwd=-86.9°/bak=-79.6°)`, `chR 3.8→3.0°`, `chP 9.7→7.0°`, `cross=2.4%`.
  - **Repro sequence (`verify_v2120_sequence.py`: `IDLE 2s → JOG 8s → SPR 8s → RUN settle 6s → JOG 12s`)**: Startup 3 agents (`Standard`/`TallLean`/`Petite`) improved `2/3 → 3/3` fall-free (eliminating `TallLean JOG_2` fall), **`0` steps `<=30cm` and `0` steps `<=50cm` across all 155 `JOG_1/JOG_2` steps** (`JOG_2 dt25=0`); `Stocky JOG_1` improved **`le30 2→0, le50 8→0, slA 70.7%→3.7%`**. `Standard SPR` showed **`el_rom 15.4→23.4° (fwd=-87.0°/bak=-74.7°), rhX +0.01→-0.04m, cross=0.0%`**.
- **Build, Audit & XREA Publish**:
  - Rebuilt & stripped `libhuman_physics_demo_v2120.so` (`1,111,272 B`, SHA-256 `492920febc66011c`, `ANativeActivity_onCreate` verified).
  - Packed/aligned (`-P 16 4`)/signed (`v3`)/audited `PHYSHUMAN_v2120.apk` (`21,408,777 B`, `20.42 MB`, `versionCode=58`, `versionName=2.12.0`, `SIGNED_ENTRIES=40`, `MISSING_VS_V2111=NONE`, `ADDED=[]`, `BAK_LEAK=0`, `arsc_ct=0`, `demo_so_ct=8`, `mj_so_ct=8`, in-APK MD5s verified).
  - Uploaded `PHYSHUMAN.apk` (`21,408,777 B`, `match=True`) and `index.html` (`28,010 B`, `match=True`) atomically to XREA `/public_html/app/physhuman/`. Pixel 9a disconnected.
- **Modified/Added files**: `android_demo/native/src/physics/MuJoCoSimulationCore.cpp`, `android_demo/app/src/main/assets/policies/{run_policy.bin,sprint_policy.bin}`, `phc_motion_sim/train/{eval_jog_spr_arms_and_sym.py,train_jog_biomech_r6_gpu.py,train_spr_biomech_r5_gpu.py,verify_v2120_sequence.py}`, `android_demo/apk_stage/libhuman_physics_demo_v2120.so`, `android_demo/dist/PHYSHUMAN_v2120.apk`, `android_demo/dist/web/app/physhuman/{PHYSHUMAN.apk,index.html}`, `docs/{PHC_HANDOVER,TRAINING_PLAYBOOK_LESSONS,DEVELOPMENT_HISTORY}.md`.

### 2026-12-26 04:00 – 07:05 JST — `PHYSHUMAN v2.13.0` (`versionCode=59`) Post-Get-Up XCoM Balance Stabilization, Single-Step Weight-Shift Wide→Narrow Stance, APA Gait Initiation & `stop_v5_stk` Crisp Gait Termination (100% Pure Physics)
- **User Intent**: (1) Eliminate rare post-get-up slow fore-aft sway leading into short shuffling; (2) replace bilateral micro-shuffling wide→narrow stance narrowing with natural single-step unilateral weight-shift → pull-in → bilateral 50/50 equalization; (3) improve both Gait Initiation (`Stop → Move`) and Gait Termination (`Move → Stop`) naturalness.
- **Forensic Diagnosis (`diagnose_transitions_and_stance.py`) & Biomechanical Solutions**:
  1. **Post-Get-Up Sway/Shuffle (Suite 1, 72 trials)**: `v2.12.0` exited `STUMBLE → IDLE` on position-only `|eF|,|eL| <= 0.08` without velocity/Capture-Point gating and had zero sagittal hip strategy in flat `IDLE_PD`, causing `10/72` post-getup `IDLE` bounces (`eF = +0.226`). Added Hof (2005) Capture Point (`|XCoM_f|, |XCoM_l| <= 0.090`) + `chestUpZ > 0.945` exit gate, Horak–Nashner sagittal hip+ankle strategy strictly on flat ground (`!tilted`, preserving `TILT FF2` bit-for-bit), and `IDLE` `tooWide` hysteresis `0.36/0.26 → 0.38/0.28`. **Result: `idle_breaks: 10 → 2 (-80%)`, `refalls: 3/72` (zero regression)**.
  2. **Single-Step Wide→Narrow Stance (Suite 2, 8 trials)**: RL fine-tuning on `recovery_policy.bin` (`train_recovery_single_step_gpu.py`, `recovery_v5`/`v5b`) suffered multi-task conflict and stance-slip exploits (`st_slip = 24–42 cm`, `ex_mv 4.7→21.6`) -> abandoned, keeping `recovery_policy.bin` (`recovery_r4a`) untouched. Built a 100% pure-MuJoCo `<position>` 2-phase controller: **Phase 1** unlocks the Pythagorean straight-leg tether with stance-knee flexion (`st_kn = 0.20..0.76`) + exact measured actuator Jacobians + `0.18s` ramp-in + safety abort on `chUpZ < 0.92`, `|eF| > 0.15`, `|vF| > 0.45`, or `0.95s` timeout (never lifting a loaded foot); **Phase 2** performs a lift-first (`u < 0.18` vertical clearance before adduction) Froude-scaled single swing arc (`t_sw = 0.29 * sqrt(hS)`) handing cleanly to `IDLE_PD` (`50/50` equalization) only when `chUpZ > 0.95` & `feetOk`. **Result: `8/8 (100%)` archetypes & widths (`0.46/0.56 m`) close in one lifted step in `1.04–1.56 s` (vs `3.40–9.90 s` bilateral sliding in `v2.12.0`), `falls = 0`, `min_rf_bw = 0.0%` (vs `9.6–41.1%`), planted foot drift `0.5–7.3 cm`**.
  3. **Gait Initiation APA (Suite 3A, 8 trials)**: Added pure-physics `0.20s * max(1, wS)` Anticipatory Postural Adjustment (`APA_GI`) shifting COM posterolaterally onto the stance leg while unlocking the swing knee prior to `ampPolicy_` (`walkRamp = 0.35`). **Result: `apa_sign_ok: 6/8 → 8/8 (100%)` (fixing `Stocky`), `first_step: 4.2–5.6 cm → 37.1–53.8 cm`, `apa_lift_t: 0.60–0.72 s → 0.44–0.52 s`, `init_qacc: -25%..-45%`**.
  4. **Gait Termination `stop_v5_stk` + PGT (Suite 3B, 12 trials)**: Trained `stop_policy.bin` (`stop_v5_stk`, MD5 `B9E5506BE9C5D02D6EB7248A731673B9`, old `stop_r4a` backed up to `phc_motion_sim/train/checkpoints/stop_policy_v2120_bak.bin`) in pure FP32 (`train_stop_pgt_gpu.py`, 2 stages: `Standard 6.5m → Stocky 4.8m`, `stop_handoff_bank_v2130.npz`) with floor-scraping penalty, XCoM settling, two-sided trunk pitch band, and relaxed arms; suppressed calm-stop vestibular arm reflex (`tilt > 0.22` only) and added `0.14s` `JOG` pre-decel + `0.55m` PGT approach easing. **Result: composite score `300.54 → 146.04`, total foot moves `80 → 44 (-45%)`, `WALK tiny15 -69%`, `JOG tiny15 -94%` (`1` total across all 4 archetypes), worst backward chest arch `-26.2° → -8.7°`, shoulder abduction reduced on all `12/12` cases, `falls = 0`, `bounces: 1 → 0`, `shuf_esc = 0`, `16/16` 360° nudges, `cross = 0.0%`, `bent55 = 0.0%`**.
  5. **Full Zero-Regression Audit**: `TILT FF2` (`FWD 10° / BACK 8° / LEFT 10° / RIGHT 10°`) `4/4 PASS`; real `v2.13.0` FSM 5-phase sequence (`IDLE→JOG→SPR→RUN_STOP→JOG`) **`4/4` archetypes (`Stocky` included) fall-free**; `eval_jog_spr_arms_and_sym.py` unchanged (`JOG 145.87`, `SPR 233.05`); 3-variant `FSM50` `Suite B 10/10`, `Suite D 16/16 (rf=0)`, `stop nudges 16/16`, `ws_dist = 0.42m`.
- **Build, Audit & XREA Publish**:
  - Rebuilt & stripped `libhuman_physics_demo_v2130.so` (`1,121,064 B`, SHA-256 `6e14576dc1b017c4`, `ANativeActivity_onCreate` exported).
  - Packed/aligned (`-P 16 4`)/signed (`v3`)/audited `PHYSHUMAN_v2130.apk` (`21,412,873 B`, `20.42 MB`, `versionCode=59`, `versionName=2.13.0`, `SIGNED_ENTRIES=40`, `MISSING_VS_V2120=NONE`, `ADDED=[]`, `BAK_LEAK=0`, `arsc=0`, `lib*.so=8`, in-APK `stop_policy.bin` MD5 `B9E5506BE9C5D02D6EB7248A731673B9` verified).
  - Uploaded `PHYSHUMAN.apk` (`21,412,873 B`, `match=True`) and `index.html` (`31,142 B`, `match=True`) atomically to XREA `/public_html/app/physhuman/`. Pixel 9a disconnected.
- **Modified/Added files**: `android_demo/native/src/physics/MuJoCoSimulationCore.{h,cpp}`, `android_demo/app/src/main/assets/policies/stop_policy.bin`, `phc_motion_sim/data/{getup_exit_states_v2130.npz,stop_handoff_bank_v2130.npz}`, `phc_motion_sim/train/{diagnose_transitions_and_stance.py,train_recovery_single_step_gpu.py,train_stop_pgt_gpu.py}`, `android_demo/apk_stage/libhuman_physics_demo_v2130.so`, `android_demo/dist/PHYSHUMAN_v2130.apk`, `android_demo/dist/web/app/physhuman/{PHYSHUMAN.apk,index.html}`, `docs/{PHC_HANDOVER,TRAINING_PLAYBOOK_LESSONS,DEVELOPMENT_HISTORY}.md`.

### 2026-12-26 07:28 – 11:25 JST — `PHYSHUMAN v2.14.0` (`versionCode=60`) Dedicated Neural Single-Step Wide→Narrow (`narrow_v5_std`), 3-Style Athletic Low-Step Stopping (`stop_v6_stk`) + Enhanced `APA_GI`, Exact `inv_bind` Neck/Shoulder Fix, Per-Bone AIST 6-Archetype Scaling & Sho Hirano Center-Part Mash-Wolf Hairstyle
- **User Intent**: Based on on-device testing of `v2.13.0`: (1) single-step wide→narrow narrowing barely improved in real play — push much further; (2) Move→Stop still shows too many repeated small-step stops — allow active upper-body/arm braking, bolder braking strides, and many diverse stopping styles (plus further improve Stop→Move APA); (3) body shape looks short-necked with shrugged/raised shoulders — research natural body proportions for all 6 archetypes and fix; (4) head shape & hairstyle look awkward — research and model a Sho Hirano (平野紫耀) inspired Japanese center-part mash-wolf hairstyle.
- **Root Causes Diagnosed & Verified Solutions**:
  1. **Dedicated Single-Step Wide→Narrow Policy (`narrow_policy.bin` = `narrow_v5_std`, MD5 `B797CF50481D061B651FBD267B6F8746`)**:
     - `v2.13.0`'s analytical 2-phase trigger required `footFwd<=0.18*hS, footLat>0.36*latScale, hSpd<0.20, wideStanceHold>=0.14s`, firing on only `3/20` real lateral+diagonal stances and `0/9` post-ball-hit wide stances.
     - Direct RL from `recovery_policy` (`narrow_v1`) froze wide (`pk=0.8cm`), direct RL from `amp_policy` (`narrow_v2`) collapsed into bilateral floor-dragging (`pk=0.8cm`), and naive BC→PPO (`narrow_v3`) hit the **survival-bias trap** (staying frozen wide farmed `+1.15/step × 120 = +138` vs `-6.0` fall penalty).
     - **Solution**: Collected 691 clean pure-physics 2D lifted-single-step trajectories (mirrored to 152,020 frames with exact `alpha=0.125` filter and `u^0.72` lift-first arc) -> FP32 BC warm-start (`narrow_bc.bin`, `pk=7.9cm`) -> **Anti-Survival-Farming GPU PPO** (`train_narrow_v3_gpu.py` -> `train_narrow_v5_gpu.py`: zero alive reward while wide, airborne-only progress `~sw_d`, `-6.0` timeout at `1.50s` if not closed via a lifted step, `18.0*clamp(st_z-0.015)` stance ground lock, 32% moderate `0.34..0.45m` splits). Wired into `MuJoCoSimulationCore.{h,cpp}` with **both-feet-grounded + `0.30s` bilateral 50/50 calm dwell exit** (`|XCoM|<=0.065, hSpd<0.14`, post-getup `narrowCooldown=0.55s`) and `latScale = 1 + 0.35*(wS-1)`.
     - **Verified Results**: 20 real lateral+diagonal stances **`fired 3/20 → 19/20`, `1step = 15/20` (`Standard 5/5`, `Stocky 4/4`, `falls = 0/20`, `mean_slip = 7.4cm`, `mean_pk = 9.1cm`, ZERO `IMP` bounce)**; Suite 2 **`7/8 (falls = 0/8)`**; 32 post-ball-hit wide stances **`fired 0/9 → 6/9 (falls = 0/32)`**; Suite 1 (72 post-getup) **`fired = 33/72`, `refalls = 3/72`, `idle_breaks = 2` (ZERO regression!)**.
  2. **3-Style Athletic Low-Step Stopping (`stop_policy.bin` = `stop_v6_stk`, MD5 `722196CBAF08259510F93750C21F3E42`) + Enhanced `APA_GI`**:
     - Trained `train_stop_diverse_gpu.py` on fresh 4,860-state `stop_handoff_bank_v2140.npz` (`WANDER/TARGET/JOG/SPR`) in pure FP32 (`Standard 6.5m → Stocky 5.0m`, `score 366.82 → 171.06`) with `obs[148]` style conditioning (`0.0` Crisp-Plant, `0.5` Deep-Knee Lunge Brake, `1.0` Quarter-Turn Check-Stop + `obs[145:147]` yaw offset), bold braking stride bonus, heavy `<=0.30m` moving short-step penalty, and speed-gated arm/trunk freedom. Unified all 5 calm-stop entry points via `BeginCalmStop()`.
     - **Verified Results**: 16 real-app stops (`WANDER_PGT/TARGET_175/CURVE_JOG/CURVE_SPR` × 4 archetypes): **`falls 1/16 → 0/16`, `mean_mv 3.40 → 2.50 (-26%)`, `sh30 1.00 → 0.50 (-50%)`, `tiny15 0.80 → 0.38 (-53%)`**; full 3-style × 16 = **48 stops: `falls = 0/48`, `ns = 0/48`, `Check(1.0) endYaw = +27.3°`**; `eval_stop_clean`: **`16/16` nudges, `ws_dist = 0.34m`, `ws_stop = 0.60s`**; Suite 3B: `falls=0, esc=0`.
     - Enhanced `APA_GI` (`0.22s*max(1,wS)`, fixed `+rT` MuJoCo spine roll sign, contralateral arm readiness `±0.13*u`, `walkRamp=0.45`): **`0/8` falls, `mean_lift 0.70 → 0.49s`, `Stocky` APA weight shift `0.5 → 2.7cm (5.4×)`, `Stocky 1.35` step1 `0.24 → 0.40m`**.
  3. **Exact `inv_bind` Neck/Shoulder Fix, Per-Bone AIST 6-Archetype Scaling & Sho Hirano Hairstyle (`human_mesh.bin` MD5 `0B22C2CC444D4302BC5646DED3E96A93`)**:
     - Audited MPFB bind bones vs `BIND_POS_VK`: `[2] spine_03` jumped **`+7.3cm` UP** and `[4/7] upperarm` jumped **`+3.1cm` UP** while `[3] neck_01` moved only `+1.4cm`, crushing `5.9cm` of the neck on Android! Fixed via `inv_bind[bi] = translate(-BIND_POS_VK[bi])` + identical `deform_neck_and_shoulders_bl()` on both `Human` and `Suit` (sloped shoulders `~26°` effective, `+1.5cm` neck elongation, under-shirt skin tuck with zero collar poke-through).
     - Added `AgentRenderData::archetypeIndex` and `VulkanRenderer::computeBoneScale()` applying AIST regional X/Z scaling across all 6 archetypes (isotropic `headIso 0.94..1.04` eliminating `Stocky` melon-head & `TallLean` egg-head, true V-taper `1.10/0.96` for `Athletic`, axial Y = `heightScale` keeping joints/shoes flush; mirrored to XMAS Santa outfits).
     - Sculpted cohesive 3D **Sho Hirano Center-Part Mash-Wolf** hairstyle (`build_sho_hirano_hair()` + `generate_sho_hirano_hair_textures()`, satin-matte espresso `rough=0.60–0.78`, continuous layered shell + 30 thin flat-curved wisps, 5.5:4.5 curtain bangs covering FC3 forehead/temple seams, feathered neo-wolf nape, MPFB ears tucked cleanly inside skull, `12,344` verts / `20,272` tris / `1,281,196 B`, max edge `<= 0.1071m`), visually verified across all 6 Blender angles over 5 iterations.
  4. **Zero-Regression Verification**: `TILT FF2` `4/4 PASS`; 5-phase sequence (`IDLE→JOG→SPR→RUN_STOP→JOG`) **`4/4` archetypes fall-free**; `eval_jog_spr_arms_and_sym.py` (`JOG 145.87`, `SPR 233.05`) unchanged; 3-variant `FSM50` (`calm=50/50 rf=0`, `crisp=48/50 rf=0`, `subdued=46/50 rf=4`) completely intact.
- **Build, Audit & XREA Publish**:
  - Rebuilt & stripped `libhuman_physics_demo_v2140.so` (`1,123,512 B`, SHA-256 `8c1343e947f6f6c0`, `ANativeActivity_onCreate` exported).
  - Packed/aligned (`-P 16 4`)/signed (`v3`)/audited `PHYSHUMAN_v2140.apk` (`22,731,864 B`, `21.68 MB`, `versionCode=60`, `versionName=2.14.0`, `SIGNED_ENTRIES=41`, `MISSING_VS_V2130=NONE`, `ADDED=['assets/policies/narrow_policy.bin']`, `BAK_LEAK=0`, `arsc=0`, `lib*.so=8`, verified in-APK MD5s for `stop_policy.bin`, `narrow_policy.bin`, and `human_mesh.bin`).
  - Uploaded `PHYSHUMAN.apk` and `index.html` atomically to XREA `/public_html/app/physhuman/` (`match=True`). Pixel 9a disconnected.
- **Modified/Added files**: `android_demo/native/src/bridge/SimulationBridge.h`, `android_demo/native/src/physics/MuJoCoSimulationCore.{h,cpp}`, `android_demo/native/src/gfx/VulkanRenderer.cpp`, `android_demo/tools/export_mpfb_with_fc3.py`, `android_demo/app/src/main/assets/models/human_{mesh,atlas,normal,orm}.bin`, `android_demo/app/src/main/assets/policies/{stop_policy.bin,narrow_policy.bin}`, `phc_motion_sim/data/{wide_stance_bank_v2140.npz,stop_handoff_bank_v2140.npz}`, `phc_motion_sim/train/{train_narrow_1step_gpu.py,train_narrow_v2_gpu.py,train_narrow_v3_gpu.py,train_narrow_v5_gpu.py,train_stop_diverse_gpu.py}`, `android_demo/apk_stage/libhuman_physics_demo_v2140.so`, `android_demo/dist/PHYSHUMAN_v2140.apk`, `android_demo/dist/web/app/physhuman/{PHYSHUMAN.apk,index.html}`, `docs/{PHC_HANDOVER,TRAINING_PLAYBOOK_LESSONS,DEVELOPMENT_HISTORY}.md`.

### 2026-12-26 13:09 – 13:25 JST — `PHYSHUMAN PC v2.14.0` Standalone Windowless C++20 Server + Zero-Dependency WebGL2 Browser Demo (`pc_demo/`)
- **User Intent**: Build a PC version with a windowless C++ native process rendering in the browser (WebGL / pure WebGL2) that automatically exits when the browser closes.
- **Architecture & Key Decisions**:
  1. **Shared Physics Core (Zero Drift)**: Added `#ifdef __ANDROID__` shims and desktop constructors (`LoadFromBuffer` / `LoadFromFile` / `MuJoCoSimulationCore(const std::string& assetDir)`) directly to `android_demo/native/src/physics/{MlpPolicy,MuJoCoSimulationCore}.{h,cpp}` so PC runs the exact same MuJoCo 4.1.0 + 12 neural policies (`amp_policy.bin`, `getup_policy.bin`, `stop_policy.bin`, `narrow_policy.bin`, etc.) with zero fork drift.
  2. **Windowless C++20 Native Server (`pc_demo/src/{main,WsServer}.cpp`)**: Built as `/SUBSYSTEM:WINDOWS /ENTRY:mainCRTStartup` (`physhuman_pc.exe`, **`269,312 B`** stripped Release + `mujoco.dll` Apache-2.0 via `gen_mujoco_lib.py` exporting 843 symbols). Self-contained WinSock2 non-blocking HTTP/1.1 + RFC 6455 binary WebSocket (`"PHS1"` snapshots at 60 Hz outer / exact 200 Hz MuJoCo / 50 Hz policy), canonical path-traversal guard, HTTP `403` block on `policies/` & `*_bak`, auto-port probing (`127.0.0.1:8090..8113`), `ShellExecuteA` browser launch.
  3. **Browser-Close Auto-Exit**: Browser sends `POST /api/bye` via `navigator.sendBeacon` on `pagehide`/`beforeunload` plus `1.0s` `{"cmd":"hb"}` heartbeats; server exits cleanly on `/api/bye` grace (`1.5s` when 0 WS clients), abrupt WS disconnect grace (`3.0s` allowing F5 reloads), or first-connect timeout (`30.0s`).
  4. **Zero-Dependency WebGL2 (GLSL ES 3.00) Frontend (`pc_demo/web/`)**: Faithful port of Android `VulkanRenderer.cpp` (`HPM1` GPU LBS skinning, `HPT1` sRGB albedo/OpenGL normal/ORM/SSS, 6-archetype per-bone AIST scaling, 2048×2048 4-tap PCF shadows, X-Ray muscle glow + COM/support lines, `ICE`, `XMAS` Santa outfits/11 pine trees/110 outer-bough HDR bulbs/rotating stars/260 round bokeh snowflakes, thrown balls, additive particles, 1/4-res Bloom + DoF + ACES Filmic, zero camera shake). Minimal floating glass toolbar with native `focusgroup` (+ roving-tabindex fallback), `popover="auto"` for `TILT` ±12° drag-pad and Help/Reset/Licenses drawer, inline SVG favicon.
  5. **Visual Fixes Found in Real Rendering Check**: Fixed `treeSnow` bottom radii (`+0.03` outside `treeFoliage` to eliminate rectangular z-fighting patches), fixed `bulbBatches` radius (`treeOuterR(h) + 0.055` so ruby/gold/cyan/emerald bulbs sit visibly outside pine boughs instead of buried inside), converted snowflakes to soft round `GL_POINTS` bokeh sprites, and added inline SVG favicon to remove `/favicon.ico` 404.
- **Verification Results**:
  - PC Win64 Release build (`physhuman_pc.exe` `269,312 B`) **OK**; Android ARM64 regression compile (`libhuman_physics_demo.so`) **OK**.
  - Headless HTTP/WS/`PHS1`/security/auto-exit tests (`8095–8097`): `/` `200`, `human_mesh.bin` `1,281,196 B`, `policies/amp_policy.bin` `403`, traversal blocked, all bone transforms finite, `spawn`/`ice`/`throwBall`/`floorImpulse` reflected live, **`/api/bye` exit `rc=0` (`1.52s`)**, **abrupt WS disconnect exit `rc=0` (`1.21s`)**, **first-connect timeout exit `rc=0` (`1.64s`)**.
  - Isolated headless Edge (SwiftShader WebGL2) 5-mode render & close check: `default`, `XRAY`, `XMAS`, `ICE+BALL+GETUP`, `TILT` popover visually inspected (zero JS/shader/404 errors, `20–24 FPS` software SwiftShader), page navigate to `about:blank` triggered **`rc=0` auto-exit in `1.53s`**.
  - Parent simulator untouched (`src/`, `tests/`, `web/`, `CMakeLists.txt`).
- **Modified/Added files**: `.gitignore`, `android_demo/native/src/physics/{MlpPolicy,MuJoCoSimulationCore}.{h,cpp}`, `pc_demo/{CMakeLists.txt,run_physhuman_pc.bat}`, `pc_demo/scripts/gen_mujoco_lib.py`, `pc_demo/src/{main.cpp,WsServer.h,WsServer.cpp}`, `pc_demo/web/{index.html,styles.css,math.js,renderer.js,app.js}`, `docs/{PHC_HANDOVER,DEVELOPMENT_HISTORY}.md`.

### 2026-12-26 20:09 – 20:48 JST — Rendering Quality Upgrade (DQS / 2K PBR / Kajiya-Kay / Cloth Sheen / Infinite Studio Horizon / FXAA) & Unified 5-Style Pure-Physics Jumping (`jump_diverse_v4`)
- **User Intent**: Improve human skeletal mesh & material rendering quality now that PC browser previews are fast, and expand/improve jumping quality with more diverse jump styles.
- **Track 1 & 2 — Mesh, Hair, Face-Neck Seam, 2K PBR Atlases & WebGL2 Renderer**:
  1. **`android_demo/tools/export_mpfb_with_fc3.py --res 2048 --deploy`**: Deployed `human_mesh.bin` (`1,909,684 B`, `18,374` verts / `30,436` tris, max edge `<=0.0812m`) and `2048×2048` PBR atlases (`human_{atlas,normal,orm}.bin`, `16,777,228 B` each). Removed MakeHuman orange stripes, back emblem logo, and upper-yoke brightness band into clean uniform heather-knit cotton with matte ribbed collar (`rough=0.91`); fixed FC3 chin crop (`neck_cut_z=-13.4`) and restricted shrink-wrap to lower neck skirt/rear-ear rim (`394` verts) to preserve natural jawline; tightened FC3 lip ORM mask (`ed_len*0.23`, `rough=0.48`, fixed giant chin oil circle) and dark-iris-only wet cornea (`0.08`); rebuilt Sho Hirano center-part mash-wolf hair (`3,961` verts) with continuous rounded shell + 2-tier alpha-feathered wisp cards (`rough=0.46..0.66`, zero sawtooth nape spikes). Verified with Blender 5.2 Eevee 6-angle previews and live WebGL2 close-ups vs `before_closeup.png`.
  2. **`pc_demo/web/{math.js,renderer.js}`**: Upgraded LBS to **Dual-Quaternion Skinning (DQS)** + exact non-uniform inverse-scale normals for all 6 AIST archetypes (`mat4ToQuat` Shepperd), **3-point studio lighting + procedural HDR softbox dome IBL**, **Kajiya-Kay dual-lobe anisotropic hair shading**, **Charlie/velvet cloth grazing sheen**, **9-tap rotated Vogel-disk soft PCF shadows**, **HDR studio cyclorama sky + 64×64m alpha-fading infinite floor**, and **single-pass FXAA**.
- **Track 3 — Unified 5-Style Pure-Physics Jump Policy (`jump_policy.bin` = `jump_diverse_v4`, MD5 `3A1CF8CB4C78A9833C3756C8D0698324`)**:
  1. Built standalone `phc_motion_sim/data/jump_clips_v2.bin` (`3,258.3 KB`, `download_and_retarget_jump_v2.py`; excluded breakdance flips `c25/c26` with `up_z=-0.78`, kept 24 upright CMU clips).
  2. Trained pure-FP32 149D `AMPW` conditioned on unused `obs[142:145]` (`0 HURDLE [0,0,0]`, `1 VERTICAL [1,0,0]`, `2 TUCK [0,1,0]`, `3 BROAD [0,0,1]`, `4 SPIN180 [1,1,0]`): `train_jump_diverse_gpu.py` (`v3` anti-survival-farming, `29.5M` steps, `surv=0.89`, `clr=0.53m`, `sc=269.7`) → warm-started `train_jump_diverse_v4.py` (exact real-app `impactPolicy_`/`stopPolicy_` evaluator, `*BEST* sc=283.5` at `it=90`). Backed up old `v2.14.0` policy to `jump_policy_v2140_bak.bin`.
  3. **Height-Normalized 6-Archetype Real-FSM Benchmark**: `HURDLE` **`10/18 → 11/18`** (`WALK 6/6`, `TallBroad 3/3`); standing diverse styles **`23/24 (95.8%)`** (`0.51–0.74m` foot clearance, `118–130°` knee tuck, `105–303°` spin twist). Zero external force, zero animation playback.
  4. Wired `TriggerJump(int agentId, int style = -1)` into `SimulationBridge.h`, `MuJoCoSimulationCore.{h,cpp}`, `pc_demo/src/main.cpp`, and `pc_demo/web/{index.html,styles.css,app.js}` (`JUMP ▾` / `J` key + Modern Web Guidance `position-area` anchored style popover: `AUTO/HURDLE/VERT/TUCK/BROAD/SPIN`).
- **Verification Results**:
  - `physhuman_pc.exe` Win64 Release **OK**; Android ARM64 `libhuman_physics_demo.so` **OK** (0 errors, 0 warnings).
  - Headless Edge (SwiftShader WebGL2) verified `after_v5`/`after_v6` (`default`, `closeup`, `closeup_34`, `xray`, `xmas`, `jump_pop`) and live mid-air captures of all 5 jump styles (`vert`, `tuck`, `broad`, `spin`, `hurdle`), **errors=0** and clean auto-exit on `about:blank`.
- **Modified/Added files**: `.gitignore`, `android_demo/tools/{export_mpfb_with_fc3.py,mpfb_human_fc3.blend}`, `android_demo/app/src/main/assets/models/human_{mesh,atlas,normal,orm}.bin`, `android_demo/app/src/main/assets/policies/jump_policy.bin`, `android_demo/native/src/bridge/SimulationBridge.h`, `android_demo/native/src/physics/MuJoCoSimulationCore.{h,cpp}`, `pc_demo/src/main.cpp`, `pc_demo/web/{index.html,styles.css,math.js,renderer.js,app.js}`, `phc_motion_sim/data/{download_and_retarget_jump_v2.py,jump_clips_v2.bin,jump_clips_v2_meta.json}`, `phc_motion_sim/train/{train_jump_diverse_gpu.py,train_jump_diverse_v4.py}`, `docs/{PHC_HANDOVER,TRAINING_PLAYBOOK_LESSONS,DEVELOPMENT_HISTORY}.md`.

### 2026-12-26 21:06 – 21:24 JST — `PHYSHUMAN v2.14.1` (`versionCode=61`) FC3 Face Placement & Eye Gaze Fix, Santa Outfit & Pine Tree Refit, Android APK Sync & Build
- **User Intent**: Fix FC3 face composite sitting slightly too high and looking cross-eyed vs original `\\TRUENAS\smb\FaceCapture\#3` scan, fix and polish the Christmas Santa outfit & trees, and propagate all improvements into the Android app.
- **Root Causes Measured**:
  1. **Cross-eyed / Cloudy Right Eye**: `pupil()` seeds `(545, 300)` / `(708, 412)` missed true iris centroids `(570.0, 312.2)` / `(722.7, 414.9)` by **`-22px` / `-12px`**, dragging the centroid onto eyelashes, distorting `eye_sep` (`7.074 → 6.807cm`), and causing the espresso-iris flash-ring removal to miss the subject's right eye.
  2. **Face Height, Double Chin & Forehead Hole**: Raycasting `mpfb_human_fc3.blend` showed `FC3` sat too high/forward (`chin_min_z` `+3.1cm` above MPFB), while dropping `z_shift=-0.018` exposed a `2.5cm` skull-interior gap (`z=0.74..0.75, y=+0.0671`) due to MPFB forehead deletion and allowed MPFB chin (`z=0.60..0.63`) to poke through.
  3. **Santa Outfit Misalignment**: Measured `human_mesh.bin` (`84B` layout, `BIND_POS_VK`, `Chest-Spine=+0.17m`): `Head y=0.18..0.21` centered at **`z_mid=+0.004` (`z=[-0.142,+0.151]`)** rather than `+0.028` (leaving back hair bulging out of brim); `santaChestFur` (`Chest y=0..0.232`) and `santaPlacketSpine` (`Spine y=0.051..0.139`) had a `3.1cm` belly gap; `santaBelt` inner front (`+0.125`) sank `2–4mm` inside the belly (`+0.127..+0.129`); old `santaHatCone` was a stiff wizard cone (`p1.y=0.545`) with a tail fold crease; `treeSnow` drew thick white stripes.
- **Fixes Applied**:
  1. **`android_demo/tools/export_mpfb_with_fc3.py --res 2048 --deploy`** (`human_mesh.bin` **`1,973,200 B`**, `18,973` verts / `31,536` tris, MD5 **`052DA9A96358DF9A2517F044D8DC9449`**; `human_atlas.bin` MD5 **`59D990CAF611E353CBA1F347340B2277`**): Fixed `pupil()` seeds `(567,311)/(721,415)` + neutral dark-iris mask, tuned `--scale-mul 1.06 --y-shift +0.002 --z-shift -0.010`, added gentle outward iris relaxation (`0.9px/512px`) + deep espresso iris/pupil (`[42,29,22]`/`[10,9,9]`) + crisp catchlight dot, kept MPFB forehead watertight (zero skull gap), tucked MPFB chin/jaw behind FC3 (`y+0.044, z+0.028`), clamped shrink-wrap displacement (`<=1.4cm`), removed bang-tip `+Y` tuck into forehead, and rendered `PrevUV` against matched `fc_face_matched_tile.png`. Verified across Blender 5.2 6-angle previews and zoomed eye crops vs `Cam4.jpg`.
  2. **`pc_demo/web/renderer.js` & `android_demo/native/src/gfx/VulkanRenderer.{h,cpp}` (100% Mirrored)**: Re-fitted plush drooping Santa hat (`p0=[0,0.204,0.004]`, `p1=[0.036,0.402,-0.048]`, `p2=[0.176,0.212,-0.114]`, zero tail fold crease) + brim (`rx=0.106, rz=0.148, tiltX=-0.10`), collar/placket overlapping `Spine y=0.042..0.178` → `Chest y=0..0.232`, snug non-clipping black leather belt (`rxIn=0.167, rzIn=0.119, thick=0.014`), hollow 4-bar gold buckle frame + center prong (`cz=0.150`), snug hem (`rx=0.170, rz=0.127`), symmetric `santaCuffR/L` & `santaBootCuffR/L`, and slim upper-tip pine tree snow caps (`1.52..1.97 / 2.30..2.77 / 2.96..3.51`).
  3. **Android APK (`PHYSHUMAN_v2141.apk`, `versionCode=61`, `versionName=2.14.1`)**: Rebuilt Release ARM64 `libhuman_physics_demo_v2141.so` (`1,126,592 B`, SHA-256 `68b9f48748c95bd8`, `ANativeActivity_onCreate` exported), packed all 2K PBR assets + `jump_policy.bin` (`3A1CF8CB4C78A9833C3756C8D0698324`) + `getup_policy_{crisp,subdued}.bin` (`31,628,376 B` / `30.16 MB`, `SIGNED_ENTRIES=41`, `MISSING_VS_V2140=NONE`, `ADDED=[]`, `BAK_LEAK=0`, `resources.arsc_ct=0`, `lib*.so=8`, `zipalign -c -P 16 4` OK, `v3 signature=true`). Updated `dist/PHYSHUMAN.apk` and `dist/web/app/physhuman/{PHYSHUMAN.apk,index.html}`.
- **Verification**: Live headless Edge WebGL2 (`after_final`, `after_v2141`: `default`, `closeup`, `closeup_34`, `xmas_closeup`, `xmas_34`, `xmas_wide`) **errors=0**; `node --check renderer.js` OK; Android ARM64 build & full APK audit OK. Pixel 9a disconnected.
- **Modified files**: `android_demo/tools/{export_mpfb_with_fc3.py,mpfb_human_fc3.blend}`, `android_demo/app/src/main/assets/models/human_{mesh,atlas,normal,orm}.bin`, `pc_demo/web/renderer.js`, `android_demo/native/src/gfx/VulkanRenderer.{h,cpp}`, `android_demo/apk_stage/libhuman_physics_demo_v2141.so`, `android_demo/dist/{PHYSHUMAN.apk,PHYSHUMAN_v2141.apk}`, `android_demo/dist/web/app/physhuman/{PHYSHUMAN.apk,index.html}`, `docs/{PHC_HANDOVER,TRAINING_PLAYBOOK_LESSONS,DEVELOPMENT_HISTORY}.md`.

### 2026-12-26 21:39 – 21:58 JST — `PHYSHUMAN v2.14.2` (`versionCode=62`) Neck/Occiput Distortion Root-Cause Fix & Photo-Reference 6:4 Center-Part Jet-Black + Yellow-Mesh Hair
- **User Intent**: Fix distorted neck, head, and hair shapes using the FC3 face and 2 uploaded reference photos (natural human neck & occiput from all angles in Blender, 6:4 center-part flowing hairstyle, jet-black base with yellow mesh highlights).
- **Root Cause Found**:
  - `smoothstep(0.012, -0.025, h_co[:, 1])` in `w_chin` / `w_face` had `edge0 > edge1`, which clamped `denom` to `1e-6` and turned the mask into an inverted step on **`y > +0.012` (the back of the neck and occiput!)**, pushing the back of the neck out `+3.6 cm` (`neck_y_back +0.018 → +0.054`) and bloating the occiput `+4.4 cm` (`y_back +0.042 → +0.086`), which in turn forced the hair shell to inflate into a dome.
- **Fixes Applied & 8-Angle Blender Verification**:
  1. Fixed `smoothstep()` to support descending scalar edges and rewrote `w_chin`/`w_face`/`w_fore` strictly on front `-Y` vertices (`y_back=+0.042`, `neck_y_back=+0.018`), restoring sleek anatomical MPFB neck/occiput geometry from all 8 angles (`front/34/left/right/back/back34/top34/full`).
  2. Rebuilt `generate_sho_hirano_hair_textures()` with a **3-strip layout** (pure jet-black seamless base shell, jet-black feathered cards ~75%, asymmetric golden-yellow mesh highlight cards ~25%) and rebuilt `build_sho_hirano_hair()` with sleek close-fitting cranium radii, high clean 6:4 center-part V-hairline (`part_groove=0`, zero part-apex pinhole), flowing curtain bangs, visible ears, tapered nape, and `+2.2 mm` highlight tier offset (zero Z-fighting).
  3. Deployed `human_mesh.bin` (`1,959,184 B`, `18,820` verts / `31,439` tris, MD5 `B20CD8000B299989A281C50DC23FA7FA`) + 2K PBR atlases (`human_atlas.bin` MD5 `E48591D0CA071FDF4BBD868748670FA1`), verified in live WebGL2 (`after_hair_v6`, `errors=0`, Santa hat fit intact), packed/aligned/signed/audited `PHYSHUMAN_v2142.apk` (`31,243,352 B` / `29.80 MB`, `versionCode=62`, `SIGNED_ENTRIES=41`, `MISSING_VS_V2140=NONE`, `BAK_LEAK=0`), and uploaded to XREA.
- **Modified files**: `android_demo/tools/{export_mpfb_with_fc3.py,mpfb_human_fc3.blend}`, `android_demo/app/src/main/assets/models/human_{mesh,atlas,normal,orm}.bin`, `android_demo/dist/{PHYSHUMAN.apk,PHYSHUMAN_v2142.apk}`, `android_demo/dist/web/app/physhuman/{PHYSHUMAN.apk,index.html}`, `docs/{PHC_HANDOVER,DEVELOPMENT_HISTORY}.md`.

### 2026-12-26 22:08 – 22:22 JST — `PHYSHUMAN v2.14.3` (`versionCode=63`) FC3 Intrinsic De-Lighting, Neck/Hands Skin Re-Matching, 3D Sideburn/Ear Blending & `+8cm` Wolf Nape
- **User Intent**: Fix visible color mismatch at the face texture boundary, blend sideburns and ears cleanly with position-matched meshes, remove baked directional lighting shadows from the FC3 face texture, re-match neck and hands skin tones to the de-lighted face, and lengthen the nape hair by ~8 cm.
- **Root Causes Measured**:
  1. `diffuse_albedo.png` had heavy baked overhead/directional lighting falloff (`forehead lum=146.2` vs `jaw 108–110`, `neck 100.0`, `ears 66–78`, i.e., `-25%..-55%`) with a strong warm-brown chromatic shift (`R/B 1.87 → 2.44`).
  2. MPFB `young_lightskinned_male_diffuse3.png` had a dark reddish-brown buzzcut stubble halo on the right-side head/scalp/nape UV island (`x > 0.62*w`) and was matched before FC3 de-lighting.
- **Fixes Applied & Verified (Blender 8-Angle + Live WebGL2 + Android APK)**:
  1. **Intrinsic Photometric De-Lighting (`fc_face`)**: Reordered `fc_face` before `skin` in `build_pbr_atlases_fc3()`; implemented 2-pass normalized convolution (`rad_il=36/1024`) strictly over valid skin pixels (protecting eyes, brows, lips, nostrils, dark sideburn hair) with per-channel `gain <= 2.65` (`strength 0.94`) + 2nd-pass warm-shadow chromaticity neutralization (`ref_rgb=[203.2, 135.9, 109.7]`), eliminating jaw/under-chin/ear dark brown stains completely.
  2. **MPFB Skin Stubble Removal & Face-Color Matching (`skin`)**: Replaced the entire MPFB scalp/behind-ear/nape UV halo with spotless pore-grained skin and matched ALL MPFB skin (neck, forehead, hands, wrists) directly to `fc_delit_ref`; trimmed dangling side-neck FC3 triangle tabs and flushed forehead/jaw boundaries.
  3. **Position-Matched Sideburns & `+8cm` Nape (`build_sho_hirano_hair`)**: Kept full FC3 ears & sideburn base; added 3 alpha-feathered tapered 3D sideburn wisps per side (`v_start=0.66`, roots tucked under side hair) hugging exact FC3 cheek/pre-ear surface at `r_ear_bl`/`l_ear_bl`; extended occiput/nape wolf wisps by `+8 cm` (`z ≈ 0.575m`, smooth azimuth-gated back-neck clearance, zero horizontal side notch, smooth `Head/Chest` bone blend up to `36% Chest`).
  4. **Deployed & Published**: `human_mesh.bin` (`2,029,012 B`, `19,530` verts / `32,288` tris, MD5 `1A002E5ED8F78B4B0DF564B618C292F7`), `human_atlas.bin` (MD5 `7E5CD708944884CC82CBA43469F5DDC5`), live WebGL2 `after_delit` (`errors=0`, normal + Santa mode verified), `PHYSHUMAN_v2143.apk` (`30,981,208 B` / `29.55 MB`, `versionCode=63`, `SIGNED_ENTRIES=41`, `MISSING_VS_V2140=NONE`, `BAK_LEAK=0`, `zipalign -c -P 16 4` OK, `v3` signature OK), uploaded to XREA `/public_html/app/physhuman/` (`match=True`).
- **Modified files**: `android_demo/tools/{export_mpfb_with_fc3.py,mpfb_human_fc3.blend}`, `android_demo/app/src/main/assets/models/human_{mesh,atlas,normal,orm}.bin`, `android_demo/dist/{PHYSHUMAN.apk,PHYSHUMAN_v2143.apk}`, `android_demo/dist/web/app/physhuman/{PHYSHUMAN.apk,index.html}`, `docs/{PHC_HANDOVER,DEVELOPMENT_HISTORY}.md`.
