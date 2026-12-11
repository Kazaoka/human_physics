# 技術仕様書（SPECIFICATION.md）

最終更新バージョン: **v0.1.28**（2026-11-19）  
プロジェクト名: **左手で触りたいおじさん（Human & Dog Physics Simulator）**  
ワークスペース: `F:\human_physics`

---

## 1. プロジェクト理念と絶対制約

1. **純粋物理・ゼロアニメーション原則**
   - 事前作成されたアニメーションデータ（キーフレーム・モーションキャプチャ）を **1コマも使用しない**。
   - 外部物理エンジン（Bullet / PhysX / Box2D / MuJoCo 等）および外部Webライブラリ（Three.js 等）を **一切使用しない**。
   - 剛体力学（`RigidBody`）、関節拘束＆PDモーター（`RevoluteJoint`）、等方性クーロン摩擦つき床接触ソルバ（`FloorContactSolver`）、重心投影と2D凸包支持多角形（`computeSupportPolygonAndLoads`）のみから、**120 Hz 固定タイムステップ**でリアルタイムに全身運動を生成する。
2. **単一バイナリ・ポータブル配布**
   - `human_physics_server.exe` は MSVC 静的ランタイム（`/MT`）でビルドされ、OS標準の `KERNEL32.dll` と `WS2_32.dll` のみに依存する（VC++ 再頒布可能パッケージおよび管理者権限不要）。
3. **デスクトップアプリとしてのライフサイクル**
   - 起動時に既定ブラウザで `http://127.0.0.1:8080` を自動オープンする（`--no-browser` で抑止可能）。
   - 多重起動時は `/api/app-info` で既存プロセスを検知し、既存サーバーのブラウザタブのみを開いて即座に正常終了する。
   - ブラウザタブからの 1 Hz ハートビート（`{"type":"heartbeat"}`）および離脱通知（`{"type":"client_bye"}`）により生存タブ数 `activeBrowserClientCount()` を監視し、すべてのブラウザタブが閉じられると猶予時間後にサーバーも自動終了する。

---

## 2. 座標系・単位系・物理ソルバ不変条件

### 2.1 ワールド座標系・単位系
- **SI単位系**（長さ: `m`、質量: `kg`、時間: `s`、力: `N`、トルク: `N·m`、角度: `rad`［JSON出力の一部は `deg` 併記］）。
- **右手系 3次元空間**:
  - `+X`: 初期正面（前方）
  - `+Y`: 右手系横軸（内部セグメント名では `y > 0` が `Right`、`y < 0` が `Left` に対応し、正面から3D画面を見たとき `RightHand` が画面右側＝キャラクターの左腕位置に見えるため、アプリ名は『左手で触りたいおじさん』となっている）
  - `+Z`: 鉛直上向き（重力加速度 $g \approx -9.80665\text{ m/s}^2$、床面は $Z = 0$ 平面）

### 2.2 腕・脚セグメントのローカル座標規約（変更厳禁）
- すべての四肢セグメント（人間の腕・脚、犬の前後肢）は以下のローカル軸で統一されている：
  - **近位（親側）アンカー**: `+Z_local`
  - **遠位（子側）アンカー**: `-Z_local`（骨の長軸ベクトルは近位→遠位が `-Z_local`）
  - **屈伸ヒンジ回転軸**: `+Y_local`
  - **前方屈曲方向**: `+X_local`
- `orientationFromLimbAxis` / `limbAttitude` と `makeYawPitchQuaternion` / `attitude` はこの軸定義で完全一致しており、変更してはならない。

### 2.3 ソルバループ不変条件（変更厳禁）
1. **18反復 Gauss-Seidel 拘束ソルバループ内での速度操作禁止**:
   - ソルバループ内で骨盤（`Pelvis`）等の `linearVelocity` に直接デルタを加算・減算しないこと（18倍の正帰還発散を引き起こす）。
2. **ソルバループ直後（`integratePositions` 直前）の速度上書き禁止**:
   - 拘束解決済みの剛体速度を位置積分直前に書き換えると、関節アンカーが引きちぎれる。
3. **空中期のニュートン放物線運動**:
   - `inFlightPhase == true`（全足非接地）の間は、仮想COM支持力（水平・垂直とも）を **完全に `0 N`** とし、重力のみに従う純粋な放物線飛行を行うこと。

---

## 3. ディレクトリ・モジュール構成

- [`CMakeLists.txt`](../CMakeLists.txt) / [`VERSION`](../VERSION)：CMake ビルド定義およびセマンティックバージョン番号
- [`config/simulator_config.json`](../config/simulator_config.json)：サーバー・物理・身体寸法・バランス制御の既定パラメータ
- `src/core/`：ログ管理（[`logger.hpp`](../src/core/logger.hpp)）、自作JSONパーサ＆シリアライザ（[`json.hpp`](../src/core/json.hpp)）、設定ローダ（[`config.hpp`](../src/core/config.hpp)）
- `src/math/`：`Vec3`, `Mat3`, `Quaternion`, `Transform`, 数値ガード関数
- `src/physics/`：
  - [`rigid_body.hpp`](../src/physics/rigid_body.hpp)：3D剛体（ジャイロ項つきオイラー角運動方程式・シンプレクティック積分・有限値検証）
  - [`floor_contact.hpp`](../src/physics/floor_contact.hpp)：$Z = 0$ 平面に対する投機的接触＋Baumgarte位置補正＋クーロン摩擦ソルバ
  - [`revolute_joint.hpp`](../src/physics/revolute_joint.hpp)：3D点拘束・2軸スイングロック（`unlockTwistZ` / `pointConstraintOnly` 対応）・陰的ダンピングPDモーター・角度制限インパルスソルバ
  - [`balance_metrics.hpp`](../src/physics/balance_metrics.hpp)：合成重心（COM）、床面2D単調鎖凸包（支持多角形）、符号付き安定余裕（Stability Margin）、左右荷重比の算出
- `src/sim/`：
  - [`full_body_stand.hpp`](../src/sim/full_body_stand.hpp) / [`full_body_stand.cpp`](../src/sim/full_body_stand.cpp)：**人間モデル**（16剛体・15関節）
  - [`dog_quadruped.hpp`](../src/sim/dog_quadruped.hpp) / [`dog_quadruped.cpp`](../src/sim/dog_quadruped.cpp)：**犬モデル**（22剛体・21関節＋複合頭部パーツ）
  - [`simulation_controller.hpp`](../src/sim/simulation_controller.hpp) / [`simulation_controller.cpp`](../src/sim/simulation_controller.cpp)：120 Hz 固定ステップ統括、人間⇄犬切替（`CharacterSpecies`）、認知パイプライン連携、コマンド記録／再生、ランダム連続デモ
  - 基礎検証シナリオ：`drop_test`, `pendulum_test`, `single_leg_test`, `lower_body_test`
- `src/agent/`：
  - [`task_goal.hpp`](../src/agent/task_goal.hpp)：タスク目標・急ぎ度（`urgency`）・安全重視度（`safetyPriority`）等の定義
  - [`perception_world_model.hpp`](../src/agent/perception_world_model.hpp)：視野角（FOV）＆障害物レイキャスト遮蔽判定、目標速度推定、見失い時の不確実性拡大（60 Hz）
  - [`strategy_planner.hpp`](../src/agent/strategy_planner.hpp)：先読み迎撃点（Intercept）算出、全身掃引体積による障害物衝突リスク評価、迂回ウェイポイント生成、ヒステリシス付き作戦選択（10 Hz）
  - [`human_profile.hpp`](../src/agent/human_profile.hpp)：全11種の体格・筋力・可動域・性格ペース（`paceScale`）プロファイルと関節飽和度フィードバック
- `src/net/`：WinSock2 HTTP 静的配信 ＋ RFC 6455 WebSocket サーバー（[`http_ws_server.hpp`](../src/net/http_ws_server.hpp)）
- `web/`：日本語WebUI（[`index.html`](../web/index.html), [`style.css`](../web/style.css), [`app.js`](../web/app.js)）、WebGL 3Dデバッグレンダラ（[`debug_renderer.js`](../web/debug_renderer.js)）、一般向け図解ガイド（[`guide.html`](../web/guide.html)）
- `tests/`：3つの自動テストスイート（[`test_main.cpp`](../tests/test_main.cpp), [`test_math.cpp`](../tests/test_math.cpp), [`test_physics.cpp`](../tests/test_physics.cpp)）
- `installer/` & [`backup_project.bat`](../backup_project.bat)：Inno Setup インストーラー自動ビルドスクリプトおよびソース一式ZIPバックアップ

---

## 4. 人間モデル仕様（`FullBodyStandScenario`：16剛体・15関節）

1. **身体構造と3D姿勢制御**
   - 16剛体：`Pelvis`, `SpineLower`, `SpineUpper`, `Head`, 左右 `UpperArm` / `LowerArm` / `Hand`, 左右 `UpperLeg` / `LowerLeg` / `Foot`。
   - `SpineLower`, `SpineUpper`, `Neck`, およびリーチ腕3関節は `setPointConstraintOnly(true)` による3Dアンカー拘束＋クォータニオン姿勢トルクで駆動し、ヒンジ平面競合による頭部の微振動を防止。
   - 股関節・足首はZ軸ツイストを解放しつつ、大腿・下腿の骨軸（`+Z_local`）まわりの1自由度ツイスト整列トルクで膝伸展時の特異点スピンを抑止。
2. **3種の歩容と旋回1歩目発進（Turn-and-Go）**
   - `Walk`（常歩：伸びた軸足のコンパス歩容）、`Jog`（小走り：SLIP立脚膝バネ＋空中期）、`Run`（走行：深い前傾＋高ケイデンス＋長い放物線空中期）。
   - 横・後方ターゲットに対し、その場旋回完了を待たず1歩目から重心と着地位置を目的地方向へ踏み出す旋回発進を実装。
3. **生体力学ディテール・予備動作（APA）・腕IK・VOR視線**
   - 骨盤の前後回旋＆遊脚側リストと胸郭の逆位相カウンター回転、カーブでの向心バンク内傾、踵接地→足裏ローリング→つま先蹴り出し、後方エルボードライブ＆クロスボディ腕振り。
   - しゃがみ開始時の両肘屈曲カウンターバランス、立ち上がり時の後方腕引き（Arm Thrust）、急減速フォロースルー、高所背伸び、静止時呼吸ゆらぎ。
   - 残り `0.85 m` からの単調伸展プリシェイピング（引き戻しゼロ）、前方クリアランス弧と適応エルボーポールによる逆折れゼロの2段階右腕IK（保持判定閾値 `holdingDistanceThresholdMeters = 0.025 m`）。
   - 位置積分直後の頭姿勢に対する **前庭動眼反射（VOR）視線ロック**（視線誤差 `< 0.00001°`）。

---

## 5. 犬モデル仕様（`DogQuadrupedScenario`：22剛体・21関節＋複合頭部）

1. **4リンク指行性（Digitigrade）骨格（22剛体・21関節）**
   - 体幹6剛体：`SpineLower`, `Pelvis`, `SpineUpper`（胸郭）, `Neck`, `Head`（頭蓋部）, `Tail`（尻尾）。
   - 四肢16剛体（4脚×4セグメント）：
     - 前肢（左・右）：`UpperArm`（後方エルボー `-X`）→ `LowerArm` → `Pastern`（中手骨／パスターン）→ `Hand`（前後 `5.6 cm` のコンパクト肉球パッド）。
     - 後肢（左・右）：`UpperLeg`（前方スタイフル／膝 `+X`）→ `LowerLeg` → `Metatarsus`（中足骨：飛節〜肉球）→ `Foot`（コンパクト肉球パッド）。
   - **指行性⇄蹠行性の物理的切り替え**：
     - 立位・Walk・Trot・Gallop・プレイバウ中は、丸い肉球パッドのみで接地し、前肢の手根（Carpus）は約 `10.0 cm`、後肢の**かかと（飛節：Hock）は約 `13.5 cm` 空中に浮上**（かかと接地力 `0 N`）。
     - **お座り（Sit）**および**後足2本立ち（Rear-Up）**の時のみ、後肢 `Metatarsus` 近位の飛節パッドを床へ下ろして接地させ、約 `15 cm` の広い蹠行性（Plantigrade）支持基底を形成する。
2. **複合頭部形状と非遮蔽の視線表現**
   - `Head`（頭蓋部）に対し、一段低く細いクリーム色の `Muzzle`（マズル）、黒い `Nose`（鼻先）、左右の立ち耳 `EarLeft` / `EarRight`、麻呂眉 `BrowLeft` / `BrowRight`、黒目 `EyeBallLeft` / `EyeBallRight`、および視線方向に追従移動する瞳ハイライト `EyePupilLeft` / `EyePupilRight` を出力。
   - 視線原点 `EyeLeft` / `EyeRight` は頭蓋前面より前・マズル上面より上の額段（ストップ）露出位置に配置され、どの角度からも遮蔽されない。
3. **連続位相四足歩容・3分割脊椎しなり・横転防止**
   - 連続位相オシレータにより、速度脈動のない **4拍子常歩（Walk：LH→FL→HR→FR＋頭の上下ボビング）**、**対角速歩（Trot / Jog）**、**背骨伸縮＆純放物線空中期つき襲歩（Gallop / Run）** を生成。
   - 旋回時は `Head -> Neck -> Chest -> SpineLower -> Pelvis` にC字の横しなり位相差と向心バンク内傾を与え、旋回角速度に応じた遠心横転防止上限（$v|\dot{\psi}| \le 2.65\text{ m/s}^2$）で急ターン時の転倒を抑止。
4. **3段階リーチ姿勢・踏み替えリカバリー（Catch-Step）・感情表現**
   - 前足を上げる前に必ず残り3足（高所は後足2足）の実接触支持多角形内へ重心を移す予備動作を実行。
   - **低位置（`Z < 0.35 m`）**：骨盤を高く保ち胸を深く伏せる **プレイバウ（Play Bow）**。
   - **中位置（`0.35 m <= Z < 0.72 m`）**：後肢を畳んで腰を落とす **お座り ＆ 弧を描くお手（Sit & Paw Shake）**。
   - **高位置（`0.72 m <= Z <= 1.18 m`）**：飛節を床に着けて立ち上がり、左前足の手首を胸前に可愛く折りたたむ **後足立ち（Rear-Up Beg）**（`Z > 1.18 m` は到達不能として即時見送り）。
   - 接地足への過剰な水平ピン留めを行わず床摩擦で保持し、強い横押しや傾き発生時は浮かせた前足を即座に下ろして胴体真下へ足を踏み替える **Catch-Step 反射**を実行。
   - 近距離注視時の**首かしげ（約 `8°` ロール）**、呼吸ゆらぎ、感情および旋回角運動量に応じた**しっぽ制御**を実装。

---

## 6. 個性・犬種プロファイル（`HumanProfile` 11種 ／ `DogProfile` 9種）

### 6.1 人間モード：11種類の個性プロファイル（`HumanProfile`）

| プリセットID | UI表示名 | 主な特徴 |
|---|---|---|
| `AverageSymmetric` | 標準・バランス型 | 身長1.68m・体重70.8kg。すべての基準となる標準モデル |
| `ExtremelyImpatient` | 極端にせっかちなタイプ | 反応0.03s、`paceScale = 1.42`、筋力+35%、近距離でも即ダッシュ・高速リーチ |
| `ExtremelyLaidBack` | 極端にのんびりしたタイプ | 反応0.24s、`paceScale = 0.54`、走行禁止で常にゆったり常歩・ソフトタッチ |
| `StrongSymmetric` | 筋力つよめ型 | 全関節最大トルク +30% |
| `WeakSymmetric` | 筋力よわめ型 | 全関節最大トルク -58%（筋力限界に応じた無理のない姿勢選択） |
| `SmallSymmetric` | 小柄タイプ | 身長約0.84倍・軽量（体格に合わせて歩幅・リーチ自動変化） |
| `LargeSymmetric` | 大柄タイプ | 身長約1.16倍（約195cm級）・広ストライド・広リーチ |
| `RightArmStrong` | 触る腕つよめ型 | リーチ腕3関節の筋力 1.45倍 |
| `LeftLegWeak` | 片脚よわめ型 | 片脚筋力 35%（しゃがみ深さや支持脚選択を自動制限） |
| `RightArmLong` | 腕ながめ型 | リーチ腕セグメント長 1.22倍（立ちリーチ圏拡大） |
| `AsymmetricCombined` | 左右非対称ミックス型 | 腕長・筋力・脚筋力・可動域の複合非対称モデル |

### 6.2 犬モード：9種類の犬種・体型・性格プロファイル（`DogProfile`）

プロファイル名による条件分岐を一切行わず、各部位の剛体寸法（胴長・胴幅・胸深・頭幅・マズル長・4リンク脚長・スタンス幅・垂れ耳／立ち耳）、部位別質量（腰・骨盤・胸郭・首・頭・尾・四肢）、部位別筋力倍率（体幹・前肢・後肢）から運動特性を物理創発させる。

| プリセットID | UI表示名 | 体高 / 体長 / 体重 / 最高到達Z | 創発する物理・運動特性 |
|---|---|---|---|
| `StandardDog` | 中型犬・柴犬タイプ | `45cm / 85cm / 25.7kg / 1.18m` | 立ち耳・赤胡麻＆裏白カラー。標準の歩容・3段階タッチ姿勢の基準モデル |
| `LargeDog` | 大型犬・レトリバー型 | `59cm / 112cm / 51.8kg / 1.55m` | 垂れ耳・ゴールデンカラー。長い脚による高いフルード速度（ゆったり大ストライド高速走行）、横押しへの高い慣性耐性、浅い後足立ち角で高所へ軽々到達 |
| `SmallDog` | 小型犬・トイ犬型 | `28cm / 53cm / 6.6kg / 0.73m` | 小刻み高ケイデンス速足（$\propto 1/\sqrt{L}$）。軽量のため強い横押しで大きく動くが素早い踏み替えで回復。`0.79m` 以上の高所は即座に見送り |
| `Dachshund` | ダックスフント（胴長短足） | `25cm / 109cm / 11.1kg / 1.05m` | 垂れ耳・長吻・ブラック＆タン（麻呂眉）。最も脚が短く小刻み歩行だが、長い胴体（1.28倍）を垂直に立てる**ミーアキャット後足立ち**により小型犬より高い `0.79m〜1.04m` へ到達 |
| `Bulldog` | ブルドッグ（重厚・短吻） | `34cm / 78cm / 30.4kg / 0.57m` | 短吻黒マスク・フォーン＆ホワイト・短尾。重い胸郭（8.9kg）と大きな頭（2.95kg）による明確な前重心と広い足幅（34.8cm）により横押し外乱に抜群の耐性を示す一方、前重心ゆえ高い後足立ちは不可（`0.57m` 超は見送り） |
| `ExtremelyImpatient` | 極端にせっかちな犬 | 標準骨格 / `paceScale = 1.48` | 即座にギャロップ発進・高速お手リーチ |
| `ExtremelyLaidBack` | 極端にのんびりした犬 | 標準骨格（垂れ耳）/ `paceScale = 0.56` | 走行せず常にゆったり常歩・穏やかなタッチ |
| `StrongSymmetric` | 筋力つよめ・アスリート犬 | 筋肉質骨格（約29kg） | 全身筋力 +38%・力強い加速と安定感 |
| `WeakSymmetric` | 筋力よわめ・シニア犬 | 標準骨格 / 筋力 -38% | 筋力限界に合わせた穏やかな移動と無理のない姿勢選択 |

---

## 7. WebSocket 通信プロトコル（`ws://127.0.0.1:8080/ws`）

### 7.1 クライアント → サーバー主要コマンド
- `{"type": "heartbeat"}` / `{"type": "client_bye"}`：ブラウザタブ生存通知・離脱通知
- `{"type": "set_species", "species": "human" | "dog", "requestId": 1}`：人間 ⇄ 犬モード切替
- `{"type": "set_reach_target", "target": {"x": 2.0, "y": 0.4, "z": 1.2}, "requestId": 2}`：3Dターゲット配置
- `{"type": "clear_reach_target", "requestId": 3}`：ターゲット消去
- `{"type": "set_task", "goal": {...}, "conditions": {"urgency": 0.75, "safetyPriority": 0.9, ...}}`：行動条件つき目標送信
- `{"type": "set_profile", "preset": "ExtremelyImpatient"}`（またはカスタムプロファイルJSON）：個性プロファイル適用
- `{"type": "set_random_demo", "enabled": true, "seed": 101}`：ランダム連続ターゲットデモ開始／停止
- `{"type": "setup_final_scenario"}`：移動ターゲット＋障害物迂回の総合シナリオ開始（人間・犬両対応）
- `{"type": "apply_lateral_push", "directionY": 1.0}`：横方向の外乱パルス印加
- `{"type": "set_paused", "paused": true}` / `{"type": "step_simulation"}` / `{"type": "reset_simulation"}`
- `{"type": "update_parameters", "handApproachSpeedMetersPerSecond": 0.35, "stepLengthMeters": 0.28, "reachTimeoutSeconds": 22.0}`
- `{"type": "start_recording"}` / `{"type": "stop_recording"}` / `{"type": "replay_recording"}`

### 7.2 サーバー → クライアント配信メッセージ
- `{"type": "simulation_snapshot", "species": "human" | "dog", ...}`（30 Hz 定期配信：剛体フレーム配列 `body.segments`、関節点 `body.joints`、重心・支持多角形・歩容・視線・飽和度 `fullBodyStand`、知覚 `worldModel`、作戦 `strategyPlanner`、ランダムデモ集計 `randomDemo` 等）
- `{"type": "command_response", "accepted": true, "commandType": "...", "message": "...", "snapshot": {...}}`

---

## 8. ビルド・テスト・配布・バックアップ手順

1. **通常ビルド＆全自動テスト実行**:
   ```powershell
   cmake -S F:\human_physics -B F:\human_physics\build
   cmake --build F:\human_physics\build --config Release
   ctest --test-dir F:\human_physics\build -C Release --output-on-failure
   ```
   （犬テストのみ高速単体実行する場合：`.\build\Release\human_physics_physics_tests.exe --dog`）
2. **バージョン更新 ＋ Releaseビルド ＋ 全CTest検証 ＋ Windowsインストーラー作成**:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File F:\human_physics\installer\build_installer.ps1
   ```
   - `VERSION` を自動でパッチ更新し、`dist\HumanPhysicsSimulator-Setup-<VERSION>.exe` を生成する（失敗時は `VERSION` を自動ロールバック）。
3. **制作環境バックアップZIPの作成（ドキュメント一式を含む）**:
   ```powershell
   F:\human_physics\backup_project.bat --no-pause
   ```
   - `build/`, `dist/`, `backups/`, `*.log` 等の中間・生成物を自動除外し、ソース・設定・Web・`AGENTS.md`・`docs/*.md` 一式を `backups\human_physics_v<VERSION>_<日時>.zip` に保存する。
