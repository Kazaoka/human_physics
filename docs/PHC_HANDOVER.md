# PHC Motion Sim — 引き継ぎドキュメント（PHC_HANDOVER.md）

最終更新: **2026-12-17 22:00 JST** / GitHub `origin/main` 最新コミット: **`957fcc4` (+本更新)**

---

## 1. 最重要ルール・不変条件
1. **100%純粋物理シミュレーション**: 評価時外力 `0.0 N`、アニメーションデータ再生禁止（MuJoCo 4.1.0 + GPU Warp 1.20.1 / RTX 3060 Ti）。体格・筋力バリエーション（`morph`）に耐える制御を目指す。
2. **作業スコープ**: `d:\human_physics\phc_motion_sim\`、`.gitignore`、`docs/{DEVELOPMENT_HISTORY,AUTONOMOUS_RUN_LOG,BIOMECHANICS_REFERENCES,PHC_HANDOVER}.md` のみを編集する。親ディレクトリのC++シミュレータ（`src/`, `tests/`, `web/`, `CMakeLists.txt`）には触らない。
3. **Python環境**: `d:\human_physics\baseball_physics_sim\.venv\Scripts\python.exe`
4. **`--viewer` 起動禁止**: エージェントから `--viewer` 付きコマンドを実行するとチャットが停止するため厳禁。評価はすべてヘッドレス実行で行う。
5. **誠実な数値報告**: Pareto Gate の合否・失敗回数・悪化指標は隠さず正確な数値で報告する。ユーザーが目視で違和感（びっこ・ブリッジ等）を指摘した場合、**既存メトリクスの死角（Metric Blind Spot）を真っ先に疑い、新しい客観指標を追加してから学習する**。
6. **科学的文献ベース**: 10個の公式データセット・論文ガイドは [`docs/BIOMECHANICS_REFERENCES.md`](./BIOMECHANICS_REFERENCES.md) に集約済み。

---

## 2. 現在のチャンピオンと確認方法

| 分野 | 現在のチャンピオン | 接続済みビューア | 状態・課題 |
|---|---|---|---|
| **歩行・ジョグ・走行 (Track B)** | `amp_auto_r15` (`phc_motion_sim/train/checkpoints/amp_auto_r15/amp_policy.bin`) | `phc_motion_sim/view_amp_autonomous.bat` | `audit_biomechanics.py` 上では `step_len_asym=2.2%`, `ic_knee_diff=1.1°` だが、**ユーザー目視で「前（`amp_es_v54`）よりびっこが悪化している」と指摘あり（最優先調査対象）** |
| **起き上がり (Track A)** | `getup_auto_r03` (`phc_motion_sim/train/checkpoints/getup_auto_r03/getup_policy.bin`) | `phc_motion_sim/view_getup_recovery.bat` | 6/6・30/30だが **仰向けブリッジ `br=188`（新ゲート `br<=5` で `REJECT`）**。ゼロブリッジ学習器の崩壊バグは修正・20M検証済みで、65M本学習待ち |
| **2v2 スポーツ試合** | `amp_auto_r15` + `getup_auto_r03` | `phc_motion_sim/view_2v2_sports_match.bat` | 歩行・起き上がりの改善が自動反映される |

### コマンド早見表
```powershell
# 歩行・ジョグ・走行のバイオメカニクス監査（ヘッドレス）
d:\human_physics\baseball_physics_sim\.venv\Scripts\python.exe d:\human_physics\phc_motion_sim\train\audit_biomechanics.py --amp d:\human_physics\phc_motion_sim\train\checkpoints\amp_auto_r15\amp_policy.bin

# 起き上がりのX-Ray監査（各姿勢の bridge / liftKn / compass / stage2 を表示）
d:\human_physics\baseball_physics_sim\.venv\Scripts\python.exe d:\human_physics\phc_motion_sim\train\audit_getup_biomechanics.py --bin d:\human_physics\phc_motion_sim\train\checkpoints\getup_auto_r03\getup_policy.bin

# ローカル自律ループの計画確認（学習は実行しない）
d:\human_physics\baseball_physics_sim\.venv\Scripts\python.exe d:\human_physics\phc_motion_sim\train\run_local_autonomous_loop.py --dry-run
```

---

## 3. 最優先タスク（次のチャットで最初に着手すること）

### 最優先1：`amp_auto_r15` の「びっこ悪化」原因の客観的特定と評価指標の穴埋め
- **現象**: `view_amp_autonomous.bat`（`amp_auto_r15`）を目視確認したところ、ユーザーから「**前よりびっこが悪化している**」とのフィードバック。
- **疑われるメトリクスの死角（Metric Blind Spots）**:
  - 現在の `audit_biomechanics.py` / `pareto_gate.py` / `train_amp_cpu_es.py` は `ic_knee_diff`（着地時膝差）・`step_len_asym`（歩幅差）・`knee_mean_diff`（平均膝角差）しか見ていない。
  - **以下が完全に未計測**のため、ESが数値ハッキングして別の非対称（びっこ）を悪化させた可能性が高い：
    1. **左右ステップ時間非対称（Antalgic Limp / 疼痛性跛行）**: 左歩の所要時間 vs 右歩の所要時間、接地時間（Stance Time）左右比、遊脚時間（Swing Time）左右比。
    2. **骨盤ロール・横揺れ・体幹側屈の片側偏り（Trendelenburg Limp）**: `mean(pelvis_roll)`, `mean(abdomen_x)`, `mean(chest_x)`, 左右の骨盤高さ差。
    3. **半周期シフトした左右関節波形の相互相関・RMSE**: `L_hip_y(t + T/2)` vs `R_hip_y(t)`、`L_knee(t + T/2)` vs `R_knee(t)`、`L_ankle(t + T/2)` vs `R_ankle(t)`、`L_shoulder(t + T/2)` vs `R_shoulder(t)`。
    4. **遊脚期ピーク膝屈曲・股関節伸展・足首背屈・腕振りの左右差**。
    5. **旋回・加減速時（`eval_amp.py` の `t=4..18s`）の非対称性**（`audit_biomechanics.py` は直進 `yaw=0` しか見ていない）。
- **推奨手順**:
  1. `amp_es_v54` と `amp_auto_r15`（および CMU 実測データ）を上記の全左右対称指標で比較する診断スクリプトを実行し、「なぜ `amp_auto_r15` の方がびっこに見えるのか」を**数値で100%特定**する。
  2. 必要なら `amp_es_v54` に一旦ロールバックするか、新指標を `audit_biomechanics.py` / `pareto_gate.py` / `train_amp_cpu_es.py` に組み込んで再学習し、目視でも左右完全対称な歩行を作る。

### 最優先2：ゼロブリッジ起き上がり（Track A）の 6/6 完成
- **現状**:
  - 以前の47回連続失敗（`pz=0.10m` で床に寝たままになる崩壊）の真因だった「減算ペナルティによる `min=0.0` デッドゾーン」「`r_roll_off_back` の床静止報酬」「仰向け時の補助ベルト作動」を `train_getup_human_gpu.py` で修正済み。
  - 20MステップのGPU検証（`getup_zerobridge_verify2`）で、`Supine/Prone/LeftSide/AllFours` が **`br = 0`、`liftKn = 114.8°`（CMU `127°`）、`compass = 2.5%`、`qa_rise = 58.5`** で膝立ち／しゃがみ（`pz = 0.45m`）まで起きることを確認済み。
  - さらに `r_sole` 開始高さを `0.32m` に下げ、`r_stand` を強化済み。
- **次の手**:
  - 65Mステップのフル学習（約17分）を1回実行し、**膝立ち→片足立て（Half-Kneel `stage2=6/6`）→立位（`6/6`, `br<=5`）**まで到達するか確認する。
  - もし膝立ちで止まる場合は、Stage-1 を「床→片膝立ち/しゃがみ（`stage2` ハンドオフ）」特化、または `roll_to_prone_v2` との3段階連結を検討する。

---

## 4. ローカル自律学習ループの空回り対策（実装済み）
`phc_motion_sim/train/run_local_autonomous_loop.py` には以下のサーキットブレーカーを実装済み：
- **Track A `Case A0` (`GPU_STAGE1_ZEROBRIDGE`)**: `a0_fails >= 3`（3回連続 `REJECT`）で自動的に `SKIP` へ移行し、GPU空回りを停止。
- **Track A `Case A4` (`GPU_STAGE2_RETRAIN`)**: `s2_gpu_fails >= 2`（2回連続 `REJECT`）で自動的に `SKIP` へ移行。
- **Track B `Case B4` (`CPU_ES_AMP`)**: `amp_stalls >= 2` または `soft_total <= 3.0` で自動的に `SKIP`。
- **両トラックが `SKIP` になった時点でループを即終了**する。
- `autonomous_run_state.json` の `a0_fails` / `s2_gpu_fails` / `amp_stalls` は、原因を修正して再挑戦する際に手動で `0` にリセットして開始する。
