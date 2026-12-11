# 引き継ぎクイックスタート（HANDOVER.md）

最新状態: **v0.1.28**（全3 CTestスイート 100% PASS ／ インストーラー＆バックアップZIP生成済み）

本プロジェクトはローカル専用（Git未使用）で開発されています。新しいセッションや別環境で作業を再開する際は、本ファイルと [`SPECIFICATION.md`](./SPECIFICATION.md)、[`DEVELOPMENT_HISTORY.md`](./DEVELOPMENT_HISTORY.md) を最初に確認してください。

---

## 1. 現在の到達点サマリ

1. **人間モード（`FullBodyStandScenario`：16剛体・15関節、起動時デフォルト）**
   - 事前アニメ0個・外部ライブラリ不使用で、自立バランス、横押し回復、Walk / Jog / Run（純放物線空中期）、旋回1歩目発進、骨盤・胸郭カウンター回旋、向心バンク、予備動作（APA）、単調伸展＆逆折れゼロの2段階右腕IK、位置積分直後のVOR視線ロック、11種の `HumanProfile`（せっかち／のんびり含む）、移動ターゲット予測迎撃＆障害物迂回が完全動作。
2. **犬モード（`DogQuadrupedScenario`：22剛体・21関節＋複合頭部パーツ10個）**
   - UI先頭の「キャラクター切替」または WebSocket `{"type":"set_species","species":"dog"}` で即座に切替可能。
   - **4リンク指行性（Digitigrade）脚**：普段の立位・Walk・Trot・Gallop・プレイバウでは約 `5.6 cm` の丸い肉球パッドのみで接地し、手根（約 `10 cm`）とかかと＝飛節（約 `13.5 cm`）が空中に浮く。お座り・後足2本立ちの時のみ飛節を床に下ろして広い支持面（余裕 `~6.7 cm`）を作る。
   - **複合頭部**：頭蓋部から一段細く張り出すクリーム色のマズル・黒い鼻・立ち耳・麻呂眉・黒目・視線追従ハイライトを持ち、額段前面から遮蔽なしで視線レイが出る。
   - **犬種・体型・性格プロファイル（`DogProfile` 全9種）**：中型犬（柴犬タイプ）、大型犬（レトリバー型：51.8kg・垂れ耳・高リーチ1.55m）、小型犬（トイ犬型：6.6kg・高ケイデンス速足）、ダックスフント（体高25cm・体長109cm・ブラック＆タン・長い胴を立てるミーアキャット立ちで1.05m到達）、ブルドッグ（30.4kg・短吻黒マスク・前重心＆広スタンスで横押し外乱に抜群の強さ・高所後足立ち不可）など、各部位の寸法・質量・筋力から物理的に動きの差が創発。
   - **全身動作とリカバリー**：低位置（プレイバウ）・中位置（お座り＆お手）・高位置（後足立ち＆左前足たたみ込み）、首かしげ（約 `8°`）、感情＆慣性連動テール、強い横押しや傾き時の踏み替えリカバリー（Catch-Step）、せっかち設定での連続10ターゲット高速ダッシュ（沈み込み・横転ゼロ）、移動ターゲット＋障害物迂回が完全動作。
3. **全面日本語UI ＆ 図解解説ガイド**
   - [`web/index.html`](../web/index.html) / [`web/app.js`](../web/app.js) は日本語話者向けに全面ローカライズ済み（人間11種 ⇄ 犬9種プロファイルメニュー自動切替・犬種別毛色パレット対応）。
   - [`web/guide.html`](../web/guide.html) は人間・犬の両モードと指行性SVG図解・人間11種＆犬9種（犬種体型比較）を網羅。

---

## 2. 絶対に守るべきルール（詳細は `SPECIFICATION.md` 第2章参照）

1. **物理ソルバ不変条件**:
   - 18反復 Gauss-Seidel ループ内で骨盤等の `linearVelocity` に直接デルタを加減算しない。
   - ソルバループ直後（`integratePositions` 直前）に剛体速度を上書きしない。
   - 腕・脚のローカル軸規約（近位 `+Z`、遠位 `-Z`、ヒンジ軸 `+Y`）を変更しない。
   - 保持距離閾値 `holdingDistanceThresholdMeters = 0.025 m` を安易に緩めない（25 mm に対して余裕を持って到達できている場合は sub-mm の過剰最適化より全身姿勢の自然さを優先する）。
2. **既存テスト互換性**:
   - 起動時デフォルトは必ず `CharacterSpecies::Human` とし、`Phase0UnitAndIntegrationTests`, `Phase2AMathUnitTests`, `Phase2BRigidBodyDropTests` の全3スイート 100% PASS を維持する。
3. **ドキュメント同期とバックアップ**:
   - ユーザーからの指示で仕様変更・機能追加・バグ修正を行った際は、**必ず [`DEVELOPMENT_HISTORY.md`](./DEVELOPMENT_HISTORY.md)（および必要に応じて [`SPECIFICATION.md`](./SPECIFICATION.md) / 本ファイル）を更新してから**、インストーラー作成とバックアップZIP作成を実行する。

---

## 3. 主要コマンド早見表

```powershell
# 1. 高速ビルド ＆ 犬テスト単体実行
cmake --build F:\human_physics\build --config Release
.\build\Release\human_physics_physics_tests.exe --dog

# 2. 全3スイート CTest 実行
ctest --test-dir F:\human_physics\build -C Release --output-on-failure

# 3. WebGL確認用のローカルサーバー起動（ブラウザ自動起動なし・ポート指定・時間制限つき）
.\build\Release\human_physics_server.exe --no-browser --port 18082 --max-seconds 180

# 4. バージョン更新 ＋ Releaseビルド ＋ 全CTest ＋ Inno Setup インストーラー生成
powershell -NoProfile -ExecutionPolicy Bypass -File F:\human_physics\installer\build_installer.ps1

# 5. 制作環境バックアップZIP作成（docs/*.md や AGENTS.md も自動収録）
F:\human_physics\backup_project.bat --no-pause
```
