# 強化学習・純粋物理トレーニング 知見・失敗事例プレイブック（TRAINING_PLAYBOOK_LESSONS.md）

最終更新: **2026-12-26**（`PHYSHUMAN v2.13.0` / 起立後XCoM安定化・開脚→狭脚単一歩純粋物理コントローラ・APA歩き出し・`stop_v5_stk` PGT 停止まで反映済み）

> **本書の目的**: 本プロジェクトでは「数値上は成功・チャンピオン昇格」と判定されたモデルから、**後日の目視確認・別シナリオ・より厳しいゲートで欠点が露見した事例**が何度も起きている。今後のセッションで同じ報酬ハック・評価死角・梱包事故を繰り返さないよう、**症状・手法別の逆引きリファレンス**として成功例・失敗例・見落とし原因・実証済み鉄則を体系化する。
>
> - 運用引き継ぎ・現行バージョン・コマンド: [`PHC_HANDOVER.md`](./PHC_HANDOVER.md)
> - 文献・数式・ゲート定義: [`BIOMECHANICS_REFERENCES.md`](./BIOMECHANICS_REFERENCES.md)
> - 時系列ログ: [`DEVELOPMENT_HISTORY.md`](./DEVELOPMENT_HISTORY.md)
> - 14.88時間キャンペーン最終レポート: [`../phc_motion_sim/train/checkpoints/MASTER_16H_FINAL_REPORT.md`](../phc_motion_sim/train/checkpoints/MASTER_16H_FINAL_REPORT.md)

---

## 1. 鉄則 Top 10（Golden Rules）

1. **「目視が正しい・指標に死角がある」を最優先で疑う**  
   数値ゲートが `ACCEPT` でも、人間が目視でびっこ・反り・コンパス起き上がり・力みを感じたら、既存メトリクスの死角（平均値による隠蔽・半周期位相ずれ・`t==0` 偽イベント・未計測姿勢軸）を特定し、**先にゲートを厳格化してから再学習する**。
2. **減算ペナルティによる `clamp(..., min=0)` デッドゾーンと、加算の「静止・床寝ボーナス」を絶対に作らない**  
   立ち上がり報酬よりペナルティ合計が大きいと床で寝続ける方が高報酬になり（`pz=0.10–0.17m` 崩壊）、加算 `r_quiet` は床キャンプ（`0/6, qv=0.02`）を誘発する。品質ゲートは乗算（DeepMimic/HoST 方式）か、**立ち上がりジャックポット後の `t_gate` 調整＋適度な直接運動過多ペナルティ**で設計する。
3. **「弱い乗算ゲート」は `gamma=0.99` の立ち上がりジャックポットに負ける**  
   `exp(-0.35 * pen)` や下限 `0.14` の乗算ゲートでは、早く立って `+12/step` を取る方が有利になり、地味化目的でも逆に加速する（`qv 2.15 → 2.88`）。テンポを落とすには **`t_gate` の延長＋直接運動過多ペナルティ＋直接 action-rate ペナルティ**が必要。
4. **片側ペナルティは逆側の極端解へ逃げる（必ず両側バンドで挟む）**  
   歩行の対称化（`sym_w=4.2`）だけを強くすると `44°` クラウチ歩行へ逃げ、逆に `HS > 14°` の片側罰だけを入れると `-1.6° / -3.5°` 膝過伸展へ突き抜けた。`+8°` 付近の**両側バンド（過伸展も過屈曲も罰する）**で初めて自然な伸展接地になる。
5. **姿勢・直立の判定に骨盤 `up_z` だけを使わない**  
   骨盤が垂直でも胸・背骨が大きく後屈（エビ反り）したり、低姿勢で足を高く跳ね上げるサソリ蹴りや `50°` 開脚が残る。`chest` ピッチ・脊椎角・低姿勢時の足高 `low_foot_z`・膝伸展角・両足間隔・目標ヨー角を必ず見る。
6. **対称歩行では「鏡面等変性」と「全速度トラッキング」をロックする**  
   無制約 CPU-ES は鏡面対称を破壊して（`eq_rmse=0.1675`）半周期ロックのびっこを生み、`qacc` を下げるために走行目標 `3.4 m/s` を `1.99 m/s` へサボった。歩行モデル改善時は **PPO 内 `sym_w`・`eq_rmse`・速度スイープ・旋回対称・横流れ**を同時拘束する。
7. **コンボ（FSM 遷移）は単体スコアではなく結合テストで合否を決める**  
   `getup` の終了姿勢分布が変わると、単体 `6/6`・`144/144` でも `recovery` との噛み合わせで再転倒が出る（`subdued_v6`: 単体 `6/6, 144/144` だが `fsm50=46/50 (rf=4)`）。必ず **`eval_master_bundle.py --mode eval-bundle` で結合 `fsm50` を通す**。
8. **特化学習（狭帯域）は帯域外を壊す — トレードオフを明記する**  
   `0.0–1.85 m/s` 歩行帯域に集中した `walk_r6` は Walk で劇的に改善したが、`Jog 2.4` / `Run 3.4` は劣化した。速度帯域を絞る場合は別モデル化するか、必ず全帯域で再評価する。
9. **物理接触と評価ハーネスを本番アプリと1ミリもズラさない**  
   評価制御周波数（`20 Hz` 誤実装 vs 本番 `50 Hz`）、D項・足首補正・トリガー閾値（`fsm50` の `27/50` vs 正 `40/50`）、MuJoCo `floor` の `priority=1`（無いと ICE 低摩擦が `max(0.05, 1.00)=1.00` で完全無効化）など、**「学習以前に評価・物理設定がズレていた」罠**を最初に潰す。
10. **APK 梱包は `app/src/main/assets/` 単一正本＆旧安定版とのエントリ差分ゼロ断言**  
    古い `apk_stage/assets/shaders/` から梱包した `PHYSHUMAN v1.8.0` はシェーダー3本と `THIRD_PARTY_NOTICES.txt` を欠落し起動即クラッシュした。ビルド後は旧安定版との `MISSING_VS_V172=NONE`、署名検証、`zipalign -c -P 16 4` を必須とする。

---

## 2. 「過去に成功とされたモデルから後から見つかった欠点」監査年表

| 時期 | 当時「成功 / 採用」されたもの | 当時見えていた良い指標 | 後から見つかった欠点・評価死角 | 実施した修正 / 現在の扱い |
|---|---|---|---|---|
| `2026-12-13` | `amp_gaze_v37_eq`（誤ってデフォルト設定） | HeadYaw を 3〜8 倍低減 | `pareto_gate`（当時バグ有）で `push 3/8` 扱いとなり一旦 REJECT。さらに AMP 参照に8の字旋回・野球クリップが混入し Discriminator が崩壊 | `--clean-ref`（直進クリップ 6..13）へ整理。後に `push_test` が `20 Hz` 誤実装（正は `50 Hz`）と判明して修正 |
| `2026-12-16` | `amp_rocker_v31_eq`（当時の基準チャンピオン） | `falls=0, morph=7/7, push=8/8` | 走行時に肘が `-63°` と伸びすぎ（CMU `-99°`）、遊脚クリアランス `206mm`（CMU `102mm`）、`soft_total=48.00` | 10cm 線形ペナルティ＋速度連動肘屈曲＋`--clean-ref` で `amp_v42_hybrid (33.79)` → `amp_v45_hybrid (20.76)` |
| `2026-12-16` | `getup_fresh_v16`（`30/30` チャンピオン） | `std6=6/6, morph30=30/30, soft=5.81` | ロボット的な `1.1–1.3s` 跳ね起き（`qa_rise=163.9, p95v=7.72 rad/s`）、うつ伏せ/四つ這いの伸展膝 `50.7°`、後方ブリッジ `57` フレーム、GPU↔CPU Sim2Sim 差 | `audit_getup_biomechanics.py` 新設、2段構成（GPU Stage-1 + 16コア直接 CPU-ES）へ移行 |
| `2026-12-16` | `getup_es_v21 / v22 / v23` | `soft_total: 2.39→2.26→2.11`, `HF=12.4%`, `bridge=0`, `30/30` | **ユーザー目視で「コンパス起き上がり」が発覚**。旧評価が `3–4s` の立位後区間で平均化していたため、上昇中（`pz 0.35–0.72m`）の `liftKnee=-0.9°, compass=95.8%, fpXY=78.3cm, lSlip=1.00 m/s, stage2=0/6` を完全に見逃していた | `lift_ok` ハードゲート（`compass<=15%, liftKn>=60°, fpXY<=45cm, lSlip<=0.45, stage2>=5/6`）を新設し `v23` を `REJECT` 確認 |
| `2026-12-16〜17` | `getup_2stage_v2` → `getup_auto_r03` | `lift_ok=True`, `soft_total 8.39→5.41`, `full_sole=90.6%`, `30/30` | **仰向け後方ブリッジが `188` フレーム残存**。反コンパスゲートだけ見ており背骨反り上げを禁止していなかった | `total_bridge <= 5` ハードゲート＋DeepMimic/PHC 式早期終了（`bridge_streak`）を導入、`getup_auto_r03` を `REJECT` |
| `2026-12-16` | `amp_es_v54`（`soft_total=4.88`, `-89.8%` vs `v31`） | 旧ゲートで `[ALERT]` ゼロ、`L/R Asym=0.1–1.4%` | **旧 `ptp`（振れ幅）のみの対称指標が接地角度差と歩幅差を見逃し**: Walk `HeelStrikeKnee R/L = 51.8°/27.0° (diff 21.4°)`, `step_len_asym=31.8%`, `knee_mean_diff=10.5°` | Perry 臨床歩行指標（`ic_knee_mean`, `ic_knee_diff`, `step_len_asym`, `knee_mean_diff`）を導入 |
| `2026-12-17` | `amp_auto_r15`（臨床ゲート `soft: 26.67→6.84`, `-74.4%`） | `step_len_asym=2.2%`, `ic_knee_diff=1.1°`, `knee_mean_diff=0.5°` | **目視で `amp_es_v54` よりびっこが悪化**: 直進歩幅だけ揃える報酬ハックにより、トレンデレンブルク骨盤傾き（`0.6→3.0°`）、片側沈下（`PelvZAsym 2.5→12.7mm`）、体幹側屈（`1.7→5.4°`）、脊柱捻転（`0.3→7.8°`）、前方到達差 `13.0cm`、ステップ時間差 `12.5%`、肩/足首偏り（`26.5°/14.3°`）、**右旋回崩壊（`StepLenAsym 155.7%`）**が発生 | 11項目のゼロびっこ指標＋`rollout_amp_turns()` を追加。新ゲートで `amp_auto_r15` は `61.82 REJECT`（`v54` は `48.77`）となり目視と一致。`amp_zerolimp_v4` (`19.51`) へ改善 |
| `2026-12-18` | `amp_zerolimp_v4`（`19.51`）& `getup_zerobridge_es_v1`（`br=1, 2.89`） | 初 All-7-Gate ゼロブリッジ、`RT_StepLenAsym=8.3%` | 筋生理モデル（`muscle_biomech.py`）で監査すると、Walk が人間 4〜5 倍の `CoT=19.2 J/(kg·m)`、Run が Hill F-V 限界 `1.25×` 超過。Get-Up も Supine/Crouch で `1.90–2.48×` 爆発（`qa_rise=110.0`） | 筋生理エンジン `muscle_biomech.py`（非対称筋力上限・Hill F-V・3乗疲労・CoT・最小トルク変化）を導入 |
| `2026-12-18` | `amp_muscle_es_v3`（`soft=13.58`, `turn.sum=0.00`） | `qacc` 低下、`turn=0.00`, `ACCEPT` | **目視でびっこ改善ゼロ**: 無制約 CPU-ES が鏡面対称性を破壊（`eq_rmse=0.1675`, `v45_eq` の約60倍）、半周期波形誤差 `hip_z=19.7°, arm=14.7°, pelvis_z=10.7mm`。さらに `qacc` 低下のため `Run` を **`1.99 m/s` へサボり**横流れ `0.101 m/s`。また `audit_biomechanics.py` に `t==0` 偽 heel-strike バグも潜伏 | `eq_ok`・`speed_ok` ハードゲート新設（`v3` は `81.33 HARD FAIL`）。`amp_v45_eq` から `mirror_eq` 埋込 ES + 15秒鏡面蒸留へ移行 |
| `2026-12-18` | `getup_muscle_es_v2`（`soft=1.20, qacc=51.6, br=0, FV=1.01×`） | 筋力・静かさは最高水準、`30/30` | **目視の4大姿勢欠陥**（旧ゲート未検出）: ①サソリ蹴り（`lowFz=1.05m`）、②立位膝過伸展ロック（`-4.3°`）、③前後開脚固定（`33.2°`）、④目標ヨー角への `89°`（最大 `179.6°`）回転。さらにビューア側で旧 `roll_to_prone_v2` が 160D ゼロブリッジに誤割り込みしていた | `posture_ok` ハードゲート追加＋ビューアの誤割り込み修正。`getup_posture_es_r90`（`lowFz=0.57m, knMin=+4.1°, split=8.7°, yawE=38.0°`）へ改善 |
| `2026-12-19` | `amp_auto_r84_eq`（`soft=18.43`, Walk `IC_Knee=21.6°, AnkleDF=3.9°`） | `eq_rmse=0.0023, legCyc=0.20°, Turn=0.00` | ユーザー目視で**後足の蹴り出し弱さ・遊脚膝の曲がり不足（`52°` vs CMU `72°`）・遊脚つま先反り残り（`+53°`）・着地前の膝曲げ残りと肘過屈曲・頭固定不足**を順次指摘 | 後の `walk_r3b..r6` で `HS=5.4/4.8°, HeadYaw=4.3/9.4°` へ刷新 |
| `2026-12-19` | `getup_posture_es_r90`（`v1.7.2` デフォルト採用） | `std6=6/6, 30/30, bothLoad=6/6, br=2, soft=5.85` | 後日の `144` 条件評価・`eval_master_bundle.py` で判明: `LeftSide` が標準制限時間内でギリギリ（`5/6`, 9秒延長で `6/6`）、`split_max=50.0°`（特定姿勢/シードで開脚大）、`qa_med=85.2`（ややキビキビ・派手）。ただし `fsm50=50/50` の安定性は最強 | `PHYSHUMAN v1.8.1` では「キビキビ枠（`25%`＋連続再転倒時フォールバック `50%`）」として保持し、`calm_v5`（デフォルト `45%`）と `subdued_v6`（`30%`）を併用 |
| `2026-12-20〜22` | `PHYSHUMAN` 初期 `ICE` モード / 初期 `impact` (`v170_r4`, `v171_r5`, `v172`) | 衝撃生存や起き上がり安定が改善したように見えた版 | ①`floor` に `priority='1'` が無く、ICE 摩擦 `0.05` が `max(0.05, 1.00)=1.00` で**完全無効化**されていた。②`impact` 初期版 `r4` は後方エビ反り（`fh_arch`）、`r5` は `amp_w > stop_w` で永久ジョグ。③`v1.7.2` 基準でも `amp` は `StepLenAsym=19.9% / StepTimeAsym=26.4% / HS=10.4/31.1°`、`stop` は `8/16` 生存、`fsm50` は `40/50 (rf=12)` だった | `MuJoCoSimulationCore.cpp` に `priority='1'` 明記。`MASTER_16H_FINAL_BUNDLE` で `fsm50 50/50 (rf=0)`, `impact fh_arch 2.06→0.02s`, `recovery 25/32→32/32`, `stop 8/16→16/16` 達成 |
| `2026-12-23` | **Phase 1–4 途中採用案**（`getup_r1a`, `walk_r3b`, `walk_r4a/b`, `impact_r7a`） | 単体指標が大幅改善（例: `walk_r3b` `slA=5.5%`, `impact_r7a` `arch=0.72s`） | ①`r1a`: 弱い乗算で逆に加速（`qv 2.15→2.88`）。②`walk_r3b`: `44.1°/43.2°` クラウチ歩行へ逃避。③`walk_r4a`: `-1.6°/-3.5°` 膝過伸展へ突き抜け。④`impact_r7a`: 足寄せ終了が失われ停止時間が `6.0s` 化 | 次フェーズで全て根本修正し、最終勝者（`calm_v5`, `subdued_v6`, `walk_r6`, `impact_r8`, `recovery_r3`, `stop_r3`）のみを採用 |
| `2026-12-23` | `walk_r6`（`v1.8.1` `amp_policy.bin`） | Walk `slA=1.9%, stA=0.7%, HS=5.4/4.8°, Eq=0.0286, HeadYaw=4.3/9.4°, FV=0.97×` | **既知トレードオフ**: `0.0–1.85 m/s` 歩行帯域に特化して学習したため、`Jog 2.4` / `Run 3.4` 帯域はベースライン比で悪化（§6 に記載） | `PHYSHUMAN` の散歩〜歩行デモでは最適解として採用。高速走行を重視する場合は再学習/分離が次課題 |
| `2026-12-23` | `subdued_v6`（`v1.8.1` 30% 多様性枠） | `6/6, 144/144, qa_med=45.6 (-47%, p10 22.3 ≈ CMU 21.7!), split=6.5°` | `r90` と終了姿勢が異なるため、`recovery_r3` との結合 `fsm50` が `46/50 (rf=4)`（`A=20/24, stum=3.68s`） | 実アプリでは初回 `30%` のみ使用し、**連続再転倒時（`getupRetryCount >= 1`）は自動で `50/50 calm_v5/crisp_r90` へフォールバック** |
| `2026-12-23` | `PHYSHUMAN v1.8.0` APK | 署名 OK・16KB align OK・XREA アップロード完了 | **実機起動即クラッシュ**: 古い `apk_stage/assets/shaders/`（14本）から梱包し `pbr_skin.{vert,frag}.spv`, `shadow_skin.vert.spv`, `THIRD_PARTY_NOTICES.txt` が欠落 | **`v1.8.1` (`versionCode=40`)** で `app/src/main/assets/` へ同期し `MISSING_VS_V172=NONE` を断言して再公開（Pixel 実機確認待ち） |

---

## 3. ドメイン別の失敗パターンと実証済みの解法

### 3.1 起き上がり（Get-Up / 160D `GETW`）

| 失敗パターン / 現象 | 原因 | 実証済みの解法 | 対応スクリプト / 根拠 |
|---|---|---|---|
| **床に寝たまま動かなくなる（`pz=0.10–0.17m`, `0/6`）** | 減算ペナルティが立ち上がり報酬を超えて `clamp(min=0)` のデッドゾーンを形成。さらに毎ステップ `r_roll_off_back` が床滞在を得点化 | 乗算品質ゲート（`pos_rew * tempo_mult * pike_mult * clean_mult`）＋床滞在時の高さ報酬ゼロ化＋`r_roll_off_back` の**1回限りボーナス化** | `train_getup_human_gpu.py`（`20M` で `br=0/0/0/0`, `liftKn=114.8°` に即脱出） |
| **仰向けブリッジ（`br=188`）** | 反コンパスだけ見て背骨反りを罰しておらず、また HoST スポッター補助が仰向けのまま引き上げていた | `total_bridge <= 5` ハードゲート＋**Step-0 からの早期終了（ET）**＋スポッター条件 `(m6_pre < 0.25) \| (pz_pre > 0.50)` | `train_getup_human_gpu.py`, `pareto_gate_getup.py` |
| **コンパス起き上がり（`liftKn=-0.9°, comp=95.8%`）** | 膝を折って片足に荷重する前に伸ばした脚をテコにして立っていた。立位後の長い平均化が隠蔽 | `pz 0.35–0.72m` 上昇区間専用 X-Ray ゲート（`comp<=15%, liftKn>=60°, fpXY<=45cm, lSlip<=0.45, s2>=5/6`） | `audit_getup_biomechanics.py`, `pareto_gate_getup.py` |
| **単一モデルでの地味化：逆に加速（Phase 1 `r1a`）** | `exp(-0.35 * pen)` 程度の弱乗算は `is_standing` ジャックポット（`+12/step`）＋ `gamma=0.99` に勝てず `qv 2.15 → 2.88` へ加速 | **Phase 5/6 成功レシピ**を使用（下記） | `PROMOTION_REPORT.md` |
| **強ペナルティ＋早期打切りで `4/6` 停滞（Phase 2 `v2a`）** | `-2.2*qv_over^2` + `t_gate=3.6–4.4s` は超地味化に成功したが、残り2姿勢が収束する前に `26M` 早期停止で打ち切られた | `t_gate` を `2.60–2.75s` に緩め、50M 未満での性急な早期停止をしない | `train_getup_calm_v5_gpu.py` |
| **加算 `r_quiet` で床キャンプ（Phase 3 `getup_subdued`）** | 静止ボーナス `r_quiet` が立つ期待値を超え `0/6, qv=0.02` | 加算 `r_quiet` を**完全撤廃**し、直接運動過多ペナルティ＋`act_rate_w` で滑らかに制御 | `train_getup_calm_v5_gpu.py` |
| **条件入力 `obs[155:157]` が効かない / step-0 崩壊（Phase 2–3 `style_v3`）** | ①`inv_std=1.0` が弱く、しかも `l2c2` 平滑化ノイズが `[155:157]` をぼかした。②`inv_std=0→3〜4` へ切り替える前に未学習列をゼロ初期化しないと第0層出力が爆発 | ①**`inv_std[155]=4.0, [156]=3.0`** を入れる前に `w0[:,155:157]=0, critic[0].weight[:,155:157]=0` をゼロ初期化。②**`pert[:,155:157]=0`** で `l2c2` ノイズを条件次元から除外 | `train_getup_style_v3_gpu.py` |
| **下限 `0.14` 乗算ゲートでも加速（Phase 4）** | 下限付き乗算でも早期立位の累積報酬が上回り `qv=2.7–3.0, t=1.5s` | 乗算ゲートに頼らず直接運動超過＋`act_rate_w`＋`t_gate` 延長を使う | `train_getup_calm_v5_gpu.py` |
| **弱筋力 `0.72×` や強サイド偏り `side_bias=+1.0` と高 `act_rate_w` の併用で崩壊（Phase 5 `elderly/right`）** | 制約を重ねすぎて初期勾配が崖下に落ち、改善できず基準アンカー（`16034F6179EB`）から動かない / 凍結した | 地味化・筋力制限・方向偏りは同時に盛らず、標準筋力＋穏やかな CMU クリップ `0..5` から段階的に調整 | `PROMOTION_REPORT_P5.md` |
| **地味化の実証済み成功レシピ（Phase 5–6 `calm_v5` / `subdued_v6`）** | — | 加算 `r_quiet=0`、較正した運動超過（`qv_knee=0.95–1.05, vz_knee=0.52–0.55, qa_knee=28–32, pen_scale=0.95–1.15`）、直接 action-rate 罰（`act_rate_w=3.5–4.2`）、`t_gate=2.60–2.75s`、穏やかな CMU クリップ `0..5` のみ → **`calm_v5` (`6/6, 144/144, qa=65.7, fsm50=50/50`)** / **`subdued_v6` (`6/6, 144/144, qa=45.6 [-47%], split=6.5°`)** | `train_getup_calm_v5_gpu.py`, `MASTER_16H_FINAL_REPORT.md` |
| **単体改善が `recovery` 結合で再転倒（`subdued_v6` `46/50`）** | 起立終了時の関節姿勢・速度分布が `r90` と異なる。短期 13 分の `recovery_v6` 微調整では `ex_surv 24/24→22/24` に悪化 | 結合 `fsm50` を必須とし、アプリ側では連続再転倒時（`getupRetryCount >= 1`）に `calm_v5/crisp_r90` へ自動フォールバック | `final_bundle_v6*.json`, `MuJoCoSimulationCore.cpp` |
| **CPU-ES が `w2` のみで頭打ち / 極端な対称罰で詰む** | `w2` のみだと表現力が足りず、また左右対称罰 `--sym-weight > 0` は床姿勢からの非対称片手つき・片膝立てを数学的に禁止する | `--sym-weight 0.0` で非対称性を解放し、`head → last2`（隠れ層 `0.25×` スケール＋morph ガード）で停滞脱出 | `train_getup_cpu_es.py`, `run_local_autonomous_loop.py` |

### 3.2 歩行・ジョグ・走行・旋回（Walk / Jog / Run / Turn / 149D `AMPW`）

| 失敗パターン / 現象 | 原因 | 実証済みの解法 | 対応スクリプト / 根拠 |
|---|---|---|---|
| **歩幅差 2% でも目視は強いびっこ（`amp_auto_r15`）** | 骨盤ロール・片側沈下・体幹捻転・ステップ時間差・前方到達差・右旋回崩壊が未計測 | 11 指標（`StepTimeAsym`, `PelvRollBias`, `PelvZAsym`, `ChestRoll`, `SpineYaw`, `FootFwdAsym`, `AnkleDiff`, `ShAbdDiff` 等）＋`rollout_amp_turns()` をゲート・報酬両方に実装 | `audit_biomechanics.py`, `pareto_gate.py`, `BIOMECHANICS_REFERENCES.md` §4 |
| **CPU-ES で鏡面対称が壊れてびっこ再発＋速度サボり（`amp_muscle_es_v3`）** | 無制約 ES が `eq_rmse=0.1675` へドリフトし、半周期位相ロック非対称と `Run 1.99 m/s` サボりを誘発 | 評価/ES 内に `mirror_eq` 埋込＋15秒鏡面蒸留スナップバック＋`eq_ok` / `speed_ok` ハードゲート | `distill_equivariant.py`, `train_amp_cpu_es.py`, `pareto_gate.py` |
| **鏡面対称モデルが旋回評価で全滅（`popOK=0/20`）** | 厳密対称ポリシーは直立静止 `t=0` の対称初期状態から1歩目をどちらに出すか対称性が破れず始動が遅れる | `rollout_amp_turns()` に `t=0` 歩行開始用の微小ストライド初期オフセットを導入 | `audit_biomechanics.py`（`DEVELOPMENT_HISTORY.md` L377） |
| **対称化強化（`sym_w=4.2`）で `44°` クラウチ歩行へ逃避（`walk_r3b`）** | 膝を曲げた方が対称・低衝撃を出しやすく、骨盤高・接地伸展の制約が弱かった | `pz >= 0.90–0.905m` 立位高報酬＋伸展接地ペナルティ（次行） | `train_walk_sym_r3_gpu.py`, `train_walk_sym_r4_gpu.py` |
| **片側 `HS>14°` 罰で `-1.6°/-3.5°` 膝過伸展（`walk_r4a/b`）** | 上限だけ叩いたため逆側のロック過伸展へ逃避 | **`+8°` (`0.14 rad`) 中心の両側バンド**（`<+3°` 過伸展も `>+15°` 過屈曲も罰する）＋ `pz>=0.905` ＋ `0.42*r_spd` ＋ `sym_w=3.2–3.4` ＋ `amp_w=0.32–0.34` → **`walk_r6` (`HS=5.4/4.8°, diff=0.6°, slA=1.9%, stA=0.7%, HeadYaw=4.3/9.4°, FV=0.97×`)** | `train_walk_sym_r5_gpu.py`, `MASTER_16H_FINAL_REPORT.md` |
| **歩行特化で Jog/Run が悪化（既知トレードオフ）** | `walk_r6` は `0.0–1.85 m/s` 帯域を集中学習した | 高速走行が必要な場合は `walk_r6` を上書きせず、帯域別モデルまたは全速度混合カリキュラムを別実験にする | `MASTER_16H_FINAL_REPORT.md` |
| **速度追従のトレードオフ（`walk_r6` vs `walk_r5a`）** | `walk_r5a` は `spd_err=0.156, slA=0.6%` と速度追従に優れるが、`HeadYaw 11.8°/20.5°, qacc=123.0, CoT=16.83` と頭揺れ・力みが増加 | デモの視覚品質（頭安定・低 `qacc`・低 `CoT`）を優先し `walk_r6`（`score 14.649` vs `15.482`）を採用 | `PROMOTION_REPORT_P3.md`, `PROMOTION_REPORT_P4.md` |

### 3.3 衝撃回復・起立後収束・停止（`impact` / `recovery` / `stop`）

| 失敗パターン / 現象 | 原因 | 実証済みの解法 | 実績 |
|---|---|---|---|
| **正面被弾後の後方エビ反り（`fh_arch=2.06s`）** | 骨盤 `up_z` だけで直立を判定しており、背骨の後屈（胸ピッチ負）を許していた | `chest` ピッチを直接評価・罰する `arch_pen=1.80` と前傾上限 `fwd_pen=0.90` を設定 | `impact_r8`: `fh_arch 2.06s → 0.02s`（**103倍短縮**） |
| **被弾後に足寄せせず停止が `6.0s` 化（`impact_r7a`）/ 反り再発（`impact_r7b`）** | `r7a` は足寄せ終了を失い、`r7b` は `arch_pen=0.45` に弱めた結果 `fh_arch` が再悪化 | `arch_pen=1.80` を維持したまま `gather_w=0.35` を併用して両立 | `impact_r8`: `24/24`, `ws_stop 1.36→0.92s`, `rh_stop 0.80→0.64s`, `end_h=0.00` |
| **停止・後方被弾後に永久に小走りし続ける** | 初期版で `amp_w > stop_w` のため移動した方が報酬が高く、減速停止できなかった | `amp_w` を十分小さく抑え、`stop_w` と水平速度罰 `-vxy` を優位に保つ | `stop_r3` / `impact_r8`: `ws_end_h=0.00 m/s` |
| **起立後 `recovery` の360°キック耐性不足（`25/32`, `end_ch=11.1°`）** | キック耐性と起立終了状態からの足寄せ比率が不均衡 | `exit_frac=0.70` + `gather_w=0.45`（`recovery_r3`）で両立 | `24/24 exits`, **`32/32 kicks`**, `settle_med 1.18→0.26s`, `end_ch 11.1→1.3°` |
| **歩行停止 `stop` の外乱耐性不足（`8/16`）または前傾悪化（`+29.6°`）** | 初期 `r2a`（`it=1200`）は `16/16` 到達時に前傾が強くなった | `fwd_pen=1.40` を入れて再学習（`stop_r3`） | **`16/16 nudges`**, `ws_dist 0.95→0.53m`, `ws_stop 1.32→0.94s`, `ws_tp=+9.8°` |
| **ICE（氷床）モードで逆に安定する / 滑らない** | MuJoCo XML で床 `geom` が `priority=0` だと足 `geom (friction=1.0)` との `max(0.05, 1.00)=1.00` が採用され摩擦低下が無効だった | `MuJoCoSimulationCore.cpp` で `<geom name='floor' ... priority='1' friction='1.0 0.01 0.001'/>` を指定し床摩擦を強制優先 | `MuJoCoSimulationCore.cpp:303` |

---

## 4. シミュレータ・評価・GPU学習・APK梱包の運用トラップ

| カテゴリ | 実際に起きた罠 | 必須の回避策 |
|---|---|---|
| **評価ハーネス不一致** | ①`pareto_gate.py` の `push_test` が `20 Hz` 誤実装（本番 `50 Hz`）で `v37/v39/v40` を誤却下。②`eval_master_bundle.py` の `fsm50` が D 項・足首補正・`eFwd_raw`・`alpha=0.35`・`hard=True` を欠き `v1.7.2` を `27/50` と過小評価（修正後は `40/50`）。③`audit_biomechanics.py` の `t==0` 偽 heel-strike イベント | 評価スクリプトを修正したら必ず**旧チャンピオンを再ベースライン計測**してから合否比較する。`eval_getup_recovery.py` のビューア側上書き（`roll_to_prone_v2`）にも注意 |
| **継承 `__init__` と `reset_mask()`** | `GpuAmpEnv.__init__` 内で `self.reset_mask()` が呼ばれるため、子クラス属性（`env_kind`, `mode`, `style_caution` 等）を `super().__init__()` より後に初期化すると `AttributeError` | 子クラス属性は `super().__init__()` より**前**に設定するか、`hasattr()` ガードを入れる |
| **`step()` の reset リーク** | `super().step()` 内で done 環境の `qpos` や `style_caution` がリセット済みになるため、直後に追加シェーピングを計算するとリセット後状態が混入する | step 前に `sc_pre, ss_pre` 等をスナップショットし、`alive = (done_code == 0)` でマスクする |
| **CUDA Graph / Warp GPU** | ①CUDA Graph 捕捉済み Warp テンソルは再代入すると参照が切れる。②RTX 3060 Ti の VRAM 空き `~4.7 GiB` で `nworld=1024` が安全境界 | テンソル更新は必ず **in-place（`.add_()`, `.copy_()`）**。OOM 時は `1024 → 512` 自動フォールバックを持たせる |
| **CPU並列 / I/O 詰まり** | 候補ごとに XML パース・ディスク書き出し・BLAS マルチスレッド競合が起きると CPU が遅くなる | インメモリ `pol: dict`＋キャッシュ済み `model/data`＋`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1` |
| **自律ループ空回り** | `GPU_STAGE1_ZEROBRIDGE` 失敗時に `getup_stalls=0` リセットされ 47 回連続リトライ。Round 90〜95 でも失敗反復が発生 | サーキットブレーカー（`a0_fails`, `b0_gpu_fails`, `stalls`）を維持し、停滞時は別戦略・停止へ倒す |
| **APK 梱包漏れ（`v1.8.0` 即クラッシュ）＆ PowerShell `NoCompression` 罠（`v1.9.0` `-124`）** | ①古い `apk_stage/assets/shaders/`（14本）から梱包し `pbr_skin.{vert,frag}.spv`, `shadow_skin.vert.spv`, `THIRD_PARTY_NOTICES.txt` が欠落。②.NET Framework 4.x（PS 5.1）の `ZipArchive.CreateEntry(..., CompressionLevel::NoCompression)` は `resources.arsc` を `DEFLATE(8)` のまま保存するため Android R+ で `INSTALL_PARSE_FAILED -124` になる。③未ストリップの `libmujoco.so` は `56.6 MB` | ①正本 `android_demo/app/src/main/assets/` から同期し `MISSING_VS_V181=NONE` を断言。②`resources.arsc` は **Python `zipfile.ZIP_STORED`（`compress_type=0`）** で作成後に `zipalign -f -P 16 4`。③`libmujoco.so` と `libhuman_physics_demo.so` は `llvm-strip --strip-unneeded` でストリップ（`14.08 MB`） |
| **回転アスペクト比崩れ・スリープ暴走（`v1.9.0` 解決）** | ①Pixel 9a 実機回転時に `ANativeWindow` が `1080x2424` へ切り替わった後も `caps.currentExtent` が `2424x1080` のまま遅れて返る。②`simThread` がスリープ中も止まらず `sleep_until(nextTick)` が起き抜けに大量追いつきスピン | ①`VulkanContext::SwapchainNeedsRecreate` 毎フレーム監視＋`IDENTITY` 時の `win` vs `curExt` 向き不一致なら `win` 採用。②`simPaused` + `simResumeReset` + 50 ms Catch-up 上限、`InputHandler::ResetTouches`、`SensorHandler::OnResume` 滞留破棄＆600 ms スパイク抑止 |
| **走/歩の異種 `AMPW` ポリシー途中切替で転倒** | `walk_r6` 歩行中に `auto_r84_eq` へ途中切替すると `prevAct` / リズム不一致で `t=2.76s` 転倒。また `obs[142:145]=1.0` では全候補が `t=1.0–1.2s` で転倒 | `obs[142:145]=0.0` を厳守。`walk_r6` と `run_policy.bin`（`amp_pro_v10`）は `IDLE`/`STOP` 遷移経由でラッチ切替し、速度を滑らかにランプする |
| **バイナリ形式互換** | `GETW`（160D）と `AMPW`（149D）は 20B ヘッダ＋SiLU＋`clamp(-1,1)`。次元違いや `obs_inv_std` 誤設定は即破綻 | `android_demo` へ入れる前に `Length`・ヘッダ・MD5・`eval_master_bundle.py` を確認 |
| **MPFB2 / Blender 5.2 メッシュ出力＆`HPT1` の罠（`v2.0.0` 解決）** | ①`feet_on_ground=True` はメッシュのみ `+0.84m` 持ち上がりリグとズレる。②`me.copy()` で未適用シェイプキーを抱えたまま `DECIMATE` すると `skin` 三角形が `1.88m` へ爆発（`bpy.ops.object.shape_key_remove` は `--background` で `poll()` 失敗）。③`short02` 前髪（60%透過）/ 眉毛（94%透過）を暗いRGBへ合成すると額に黒い帯が出る。④PowerShell `blender` は Python 例外でも exit 0 を返す | ①`feet_on_ground=False` + `game_engine` リグ。②`from_pydata` + `foreach_get/set` でシェイプキーなしのクリーンメッシュを作ってから `DECIMATE` し `max_edge <= 0.16m` を断言（`--python-exit-code 1` 必須）。③`hair`/`eyebrows` の実アルファを `HPT1` に保持し `pbr_skin.frag` で `discard`。④`aapt2 link` には `--min-sdk-version 29 --target-sdk-version 35` を必ず指定し、梱包時は `*_bak.bin` を除外 |
| **`TILT` 基準軸のズレ（`v2.0.0` 解決）** | `SensorHandler` がデバイス生 `-gravity`（水平上向きで `{0,0,-9.81}`）をそのまま Vulkan 世界座標へ流したため、水平置きで横方向重力になっていた | 基準を `{0,0,-9.81}` とし、`VulkanContext::CurrentTransform()` の `ROTATE_90/180/270` とカメラ Yaw で `worldRight * gs.x + worldFwd * gs.y + {0, gs.z, 0}` へ変換 |
| **PBR `Normal` / `ORM` 統合の符号規約（`v2.1.0`）** | `HPT1` は top-left UV（`+v` 下向き）だが MakeHuman 法線マップ（`4K suit` / `2K hair`）は OpenGL 規約（`+G` 上向き）。そのまま `dFdx/dFdy` に渡すと凹凸が反転する | `pbr_skin.frag` で `mapN.y = -mapN.y` 反転し、`height_to_normal_u8` マイクロ法線も OpenGL `+Y` 上向き規約へ統一。`Normal`/`ORM` は必ず `VK_FORMAT_R8G8B8A8_UNORM`（`SRGB` 禁止） |
| **MuJoCo 4.1.0 睡眠APIの2大落とし穴（`v2.2.0` 解決）** | ①`d->tree_asleep[t] = t` だけ書いても `mj_updateSleep` は非公開APIのため `d->ntree_awake` が `80` のまま更新されず効果ゼロ。②`ParkAgent` で `qpos.z=200` を書いてからすぐ寝かせると `mj_kinematics1` が `qpos↔xpos` 不一致で全ツリーを即起床させる | 公開フィールドだけで `tree_awake`/`body_awake_ind`/`dof_awake_ind`/`nv_awake` を同期する `SyncSleepArrays()` を実装し、必ず **`mj_kinematics` / `mj_forward` で `xpos` を同期した後に** `SleepTree` + `SyncSleepArrays()` する（`nv_awake: 1536 → 117/234` 確認済み） |
| **CMU 走行クリップのリターゲット肩内旋汚染＆立ち姿腕交差（`v2.3.0` 解決）** | ①CMU 9–13（`3.5–5.9 m/s` スプリント）にリターゲット由来の `shZ=+35°/-43°` 内旋・肘 `-88°..-115°` が含まれ、`run_policy` が腕交差 `87.6%`・肘折れ `90.7%`・小股走りになっていた。②`recovery_r3` は `getup_exit_states` で `cross=100%, bent85=100%, add=100%, minHD=0.10` と腕を胸前で組んでいた | ①`real_trans` の `shZ` を `0.20x` に中立化＋速度連動の肘/肩X/肩Z/手間隔両側バンド＋逆位相腕振り＋対称 `walk_r6` ウォームスタート（`run_r1a`: `score 220.41→7.38, cross=0.0%`）。②`recovery`/`impact` では `up_z` でゲートした直立時リラックス腕＋正中線クリアランス報酬（転倒反射を温存、`recovery_r4a`: `cross_ex 100%→0.0%, minHD 0.10→0.46`） |
| **FSM 到達直後の停止迂回＆合成速度初期化（`v2.3.0` 解決）** | ①`MuJoCoSimulationCore.cpp:1071, 1518` が `MOVE_TO_USER_TARGET` 到達で `stopPolicy_` を飛ばし直接 `IDLE` へ遷移（`pp=15–22`, 停止距離 2倍）。②旧 `stop_r3` は立位＋速度注入の合成初期状態のみで学習し実歩行中途からの制動が苦手だった | 両到達判定を `STUMBLE (hardImpact=false)` → `stopPolicy_` 経由へ修正。さらに実 `walk`/`run` 中途状態バンク（`stop_handoff_bank.npz`, exact `qpos/qvel/prev_act`）で学習し `steps 3.79→2.33, shZ 27.7°→2.4°` を達成 |
| **自動ロールバック＋`aapt2` / `JAVA_HOME` 罠（`v2.3.0`）** | ①単体 `impact_r9a` は `cross=0%, shZ=2.1°, surv=24/24` でも結合 `fsm50` で 1回再転倒（`49/50`）した。②`app/src/main/AndroidManifest.xml` には `package=` が無く `aapt2 link` が失敗、`JAVA_HOME` も `D:\...` の古い値だった | 結合 `fsm50` 自動アブレーション／ロールバックを必ず挟む（`impact_r9a` を自動除外し `50/50 rf=0` 死守）。APK 梱包は `apk_stage\AndroidManifest.xml` と `JAVA_HOME=C:\Program Files\Android\Android Studio\jbr` を使用。`lib*.so` を `ZIP_DEFLATED` にすれば APK 容量も `~17.4 MB`（`18,295,661 B`）に戻る |
| **RL 腕反射報酬ハック 3連続失敗の教訓（`v2.4.x`）** | ①`v1`（`train_stumble_reflex_arms_gpu.py`）: `disturb` に静的 COM 偏差 `ef` を含めたため、`recovery_r5b` は胸を **`+23.3°` 前傾居座り**（`fsm3: 30/31/26`）、`impact_r11_cand` は **`-36°` 後方反り / `fh_arch=5.88s`** で報酬を稼ぎ続けた。②`v2`: `ef` を除いても `vxy/aspd` が残ったため `recovery_r7a` が**骨盤を傾けて揺れ続け** `end_ch=23.4°`（`set: 58.6%→0%`）、さらに `ep_steps*0.02` により中盤外乱（`t>0.95s`）で `t_fade=0` になっていた。③`v3`（`exog`）: 外生窓 `t_since_kick < 0.68s` でハックは防げたが、エピソードの `14%` しか窓に入らず歩行 AMP 識別器（`clips 6..8`）に埋もれ `early=9–12/15–18°, dir=0.0` で頭打ちになった | **30–80ms 級の反射的腕カウンターバランス**を RL 報酬だけで上乗せしようとせず、**純粋物理の前庭・脊髄アーム反射層**として `MuJoCoSimulationCore.cpp`（実 `forcelimited` `<position>` アクチュエータ駆動、外力 `0`、安静時 `amp===0`）で実装する（`v2.5.0` で `dir 0.00→1.00`, `pk_fr -45..-54%`, 全条件退行ゼロ） |
| **分割・高ゲイン腕反射による `Stocky@270` 転倒（`v2.5.0`）** | `g=0.90`（`lSx=+51.2°`）や分割 `split_80_50_75` は標準体型で `40/40, FSM3=50/50/46` だったが、全6体型テストで **`Stocky@90/270`** が反作用トルクで転倒した（上側腕を強く上げると立ち上がる前の反作用モーメントが体幹ロールを加速させるため） | 必ず**全6体型×4方向キック**と**3バリアント `FSM50`** の両方で検証する。統一 **`g=0.55`**（穏やかな停止時は `0.28`）が **`IMP 24/24, REC 23/24, 40/40, dir=1.00, calm=50/0, crisp=50/0, subdued=46/4`** の厳密非退行スイートスポット |
| **`run_r2a/b/w5/r3a/b` の直線改善 vs `Stocky` 旋回転倒（`v2.4.x`）** | 直線走行では `spE=0.358→0.083–0.132`, `cp=7.7–13.1°`, `slA=0.3–2.0%` と大幅に綺麗だったが、全候補が `Stocky (h=0.92, w=1.18)` の円周旋回（`r=1.55m`, `cmd=2.15–3.05 m/s`）で転倒した（`run_r1a` は `cmd=2.35..3.05` で `6/6` 完走） | `run_policy` 評価時は**直線指標だけでなく必ず全6体型の円周旋回テスト**をハードゲートに残す（`run_r1a` を維持） |
| **`walk_r8b` の `CoT -32.6%` と `subdued_v6` の `CrouchStumble` 原因（`v2.4.1 / v2.5.0`）** | `walk_r8b` は `CoT 19.36→13.05`, `slA 3.8→0.5%`, `stA 4.2→1.7%` を達成した一方 `0.90 m/s` の `stA=17.4%` が残った。また `subdued_v6` の `46/50 (rf=4)` は床姿勢 5種すべて `100%` で、残り `4` 件はすべて `CrouchStumble` 開始 `0.08s` での過大初速（`vF=+2.97 m/s, vL=-1.72 m/s`）だった | 単体合計スコアだけでなく速度別（特に `WANDER_SLOW = 0.90 m/s`）の内訳と、失敗試行の初期状態・遷移時刻まで計測してから次ラウンドを設計する |
| **`impact_r12a` の開脚立ち固まり (`15/72`) & `TallLean` 狭肩幅罠（`v2.6.0`）** | `impact_r12a` は `20.8% (15/72)` のキック後に足を開いたまま完全静止（`fL=0.34–0.78m, v=0.00`）し、足寄せ特化 `recoveryPolicy_`（`12/12`）へ渡らず永遠に `STUMBLE` で固まっていた。また `TallLean (wS=0.88)` の `0.32×0.88=0.28m` は自然立位より狭かった | 直立静止かつ開脚が `0.45s` 継続したら `recoveryPolicy_` へ自動ハンドオフ（`IMP_72: 57/72 → 72/72`, `WIDE_STOP: 5/6→6/6`, `WIDE_IMP: 3/6→6/6`, FSM3退行ゼロ）＋ `latScale=max(0.95, wS)` |
| **全力疾走 `sprint` での `Stocky` 実XML仕上げ & `0.50s` 段階減速（`v2.6.0`）** | `sprint_r1a/r1b` は標準体型直線で `4.84 m/s` (`slA=2.4%`) だったが `Stocky (0.92, 1.18)` のカーブで転倒し、`TallLean 4.89 m/s → stop_r4a` 直行でも転倒した | ①`phc_humanoid_stocky.xml` 上で全6体型ハードゲート付きの短時間仕上げ学習（`sprint_r1c`, 14m）で **`6/6` 20秒周回完走**。②`SPR` 終了時は **`0.50s` の `2.0×hS` 段階減速**を挟んでから `stopPolicy_` へ渡すことで **`6/6` 無転倒停止**（`TallLean 4.89→1.92s`） |
| **`D.build_obs` 第4引数二重減算バグ＆偽 `Stocky` フォールバック罠（`v2.8.0` 解決）** | ①`diagnose_v220_issues.build_obs(d, sids, pa, desired_yaw, ...)` はワールド角 `desired_yaw` を受け取り内部で `cy` を引く。旧評価系・プローブが相対角 `dy_c`/`dy_d` を直接渡していたため、`RUN_v270` の旋回能力がゼロと誤認され、`WALK_r9` の `W6` が `1/6` に誤落ちした。②`if stocky_xml.exists() else phc_humanoid.xml` により `phc_humanoid_stocky.xml` 不在が隠蔽され、ずっと `Standard` のみで学習していた。③さらに `Stocky` のみで仕上げると逆極端の高重心細身 `TallLean` が20秒ラップで転倒した | ①すべての評価系で **`cy + dy_rel`**（またはワールド方位 `brg`）を渡すことを厳守し、オープンループ `dyaw=0` ドリフトを計測。②実 `phc_humanoid_stocky.xml` (`hS=0.92, wS=1.18`) と `phc_humanoid_tall.xml` (`hS=1.10, wS=0.88`) を生成し、**`invH` 観測正規化＋`qpos[2]` リセット補正**を環境へ組み込む。③**必ず `20秒` の全6体型周回ラップ**で硬化・ゲート確認する（`jog_tall: sc=6.33, 6/6`, `spr_tall: sc3=10.08, 6/6`） |
| **`WALK` 上体傾き（`chR=-10.8°`）・後傾・揺れの見逃し＆`W6` 旋回スロットル（`v2.8.0` 解決）** | `walk_r8b` は骨盤 `up_z` と首関節角のみ監視していたため、ワールド座標系の胸横傾き `-10.82°`・後傾 `-3.05°`・頭部横揺れ `±5.50°`・オープンループドリフト `18.83°/s` が素通りしていた。また `W6` の `err_b * 0.70` スロットルにより低ドリフト新モデルが大回りした | ワールド座標系の `trunk_roll`/`trunk_pitch`/`head_roll`/`head_pitch`/`pelv_roll` 罰＋脊椎角速度ダンピング＋`0.00..0.40 m/s` 帯＋`W6` `gain=1.50, thr=0.38` → **`walk_r12_upright` (`chR_max=1.38°, chP=+1.2°〜+2.1°, hdR±0.6°〜±1.6°, drift=2.45°/s, stA=0.0%, slA=1.9%, W6=8/8`)** |
| **直進は綺麗なのに稀に「トコトコ歩き」（`v2.9.0` 解決）＆プロシージャル帽・HDRフェード罠** | ①直進 `WALK`（全6体型 `0.55–1.15 m/s`）は小股 `0%` だが、`Stocky` の急旋回（`±60–90°`）×高速（`1.00–1.35 m/s`）だけ短周期ステップ `dt<0.30s` が `4.9–12.3%`（検証 `8/136=5.9%`）発生。②`pbr_xray.frag` の `if (sss < -0.5)` に `-1.45*xb` を渡すと遷移途中で通常照明に戻り、`AppendSantaHatCone` の `sin(2.15)` 曲線では先端がポンポンより `+15.3cm` 高く浮き、ベースリング `fwd` 符号も縁トーラスと逆だった | ①再学習不要で `W6` 操舵に `|errB| ∈ [0.25..0.65]` → `0.85 m/s` の `turnCap` を導入 → **急旋回短ステップ `8/136 → 0/128 (0.0%)`**, 全4体型 `W6 8/8` 維持。②HDR フェードは **`albedo * xb` + 固定 `sss < -0.5`**、帽子は **2次ベジェ曲線**（始点=縁・終点=ポンポン中心）＋ Python 座標検証＋`fwd={0,-sn,cs}` で誤差 `0.0mm` に整合 |
| **直進 `WALK` 異常ゼロなのに稀に「`<=30cm` で 6 歩以上トコトコ歩き」（`v2.10.0` 解決）＆ジャンプ 2 段跳び罠** | ①`walk`/`jog`/`spr` の定常直進・旋回をいくら調べても `<=30cm × 6歩+` はゼロ。全 6 ポリシー × 外乱/傾斜横断スキャンで **全 21 件が `stop_policy.bin`（`8/36`, max 7）と `recovery_policy.bin`（`2/36`, max 11）** 由来と判明（`impact_policy.bin` は **`0/36`, falls 0**）。②`jump_policy.bin` は着地後 0.2s 居座ると2回目の踏み切りを始め、逆に `t=0.08–0.16s` のしゃがみ込みで `mfz>0.075` を見ると離陸前に早期終了した | ①`STUMBLE` 中に実リフト着地ステップ `<=0.30m` が 2 歩連続したら `impactPolicy_` へ昇格（ピンポン防止 `allowWideHo = (!shufEscalate || hSpd<0.12)`）→ **`stop 8/36→0/36`, `rec 2/36→0/36`**, 通常停止 `6/6`・`FSM50=50/50` 維持。②ジャンプ終了は **頂点後ゲート（`jumpTimer>=0.44s && mfz>0.14*hS` で `jumpHadAir` 武装）→ `mfz<0.06*hS` で即ハンドオフ**（`WALK: 6/6 clear, 5/6 land` / `JOG: 6/6 land`） |
| **収束済み `jump_v1` への新規ランダム `critic`/`disc` ファインチューン崩壊＆`Stocky` 早跳び2段跳び（`v2.11.0` 解決）** | ①`train_jump_v2_gpu.py` は `actor` のみ `jump_v1` を読み込み `ac.critic` と `AmpDiscriminator` をランダム初期化したため、`it=1..60` のガベージ勾配で即崩壊（`Std: ok=13/18→4/18`、`Stocky` 最大 `14/18` も `clr=5/18` へ低下）。②`v2.10.0` の `jumpTimer>=0.44s` は `WALK Stocky` の早い実離陸頂点（`0.32s / 0.35*hS`, 着地 `0.56s`）を見逃して2段跳び→`1.04s` タイムアウト転倒を引き起こしていた | ①非改善の `jump_v2` は**昇格しない**（次回微調整時は `critic` ウォームアップ / `disc` 保存・事前学習を必須化）。②18ケース実測で初期しゃがみ込みが全件 `<=0.15*hS (t<=0.16s)` であることを確認し、**`jumpTimer>=0.30f && mfz>0.20f*hS`** へ修正（**`WALK 5/6→6/6` 着地生存・`JOG 6/6`・`SPR avg_clr 0.48→0.50m`**） |
| **`std=0.05 × bfloat16` PPO 比率量子化崩壊・`c12/c13` バケット0混入・`reset_mask` 漏れ（`v2.12.0` 解決）** | ①微調整で `std=0.05` と `torch.amp.autocast("bfloat16")` を併用したため、**重み更新前の初期状態で `exp(lp_b - lp_f32)` が平均 `9.3%` / 最大 `63.7%` 誤差**となり `[0.8,1.2]` クリップが誤作動、肘曲げが全く進まず `it=180` 以降に転倒崩壊。②`phc_clips.bin` の `c12/c13` は速度バケット 0（立ち止まり/歩行相当、`c13` 肘最大 `-34.8°`）が全 AMP の **62% (`4800/7800`)** を占め、肘 `-50°` 固着と減速（`4.16→2.39 m/s`）を誘発。③ロールアウトの `env.reset_mask(done)` 漏れ。④`r_spd_big=2.35` は体幹報酬を圧殺（`corr(abs(abdZ), rb)=-0.023`）し、逆に無ゲート `r_quiet_spine` は速度低下を誘発。⑤`SPR` の `_sample_goals` が `±72°` までしか学習しておらず `t6` の `±120/180°` で転倒 | ①**低 `std` PPO は必ず完全 FP32**（`bfloat16` autocast 全面禁止）で回す＋`env.reset_mask(done)` 必須。②AMP 参照はクリップ別に `rel`/`abdZ`/`chZ`/速度バケットを事前実測し、純粋走行 **`c9..c10` (`JOG`) / `c9..c11` (`SPR`)** のみを使う。③`SPR` に 30% 急旋回起動ピボット（`±65..140°`）＋`r_sz_nat ±0.14`＋`pen_cross_ex` → **`JOG` (`jog_biomech_r12_std`): `sc 404.42→145.87 (-63.9%)`, `el -59.0°(r8.1°)→-84.5°(r34.4°)`, `cross 20.0→2.4%`, `laps_sh_dt 21→0`, `turn_ok=True`** / **`SPR` (`spr_biomech_r12_std`): `sc 258.93→233.05 (-10.0%)`, `t6=6/6`, `v=4.08 m/s`, `el_rom 7.4→12.6°`, `abdZ 73.5→65.8°`, `chZ 38.6→35.5°`** |
| **開脚→狭脚 RL 軸足引きずりハック ＆ 純粋物理2相単一歩の安全中断（`v2.13.0` 解決）** | ①全方位キック/起立出口用の `recovery_policy.bin` へ `obs[146]=±0.32` ヨー指示で単一歩幅寄せを追加学習（`recovery_v5`/`v5b`）すると、マルチタスク競合により**軸足が `24〜42cm` 滑るエクスプロイト**（`1st=0/8..2/8`）と起立出口ステップ悪化（`ex_mv 4.7→21.6`）が発生。②純粋物理2相コントローラでも、初期版は(a)両脚伸展ピタゴラス拘束（膝を曲げないと重心が横移動できない）、(b)Phase 1 タイムアウト時に荷重移動未完了のまま Phase 2 へ強行遷移・`IDLE` 強制遷移・`eF` 前後ズレ未監視による起立後再転倒（`refalls 3→8`）、(c)離地直後の即時内転による `4cm` 床擦りを引き起こした | ①`recovery_r4a` を壊す RL 上乗せは不採用。②純粋 MuJoCo `<position>` 駆動で **Phase 1（支持膝屈曲でピタゴラス拘束解除＋実測アクチュエータヤコビアン＋`0.18s` ランプ＋`eF/chUpZ` 安全中断＆タイムアウト中断）→ Phase 2（リフト先行 `u<0.18` 垂直抜重＋フルード則 `t_sw=0.29*sqrt(hS)` スイングアーク＋`chUpZ/feetOk` 確認後のみ `IDLE` 遷移）** を実装 → **Suite 2 全8試行 `8/8` 単一歩収束（`1.04–1.56s`, `min_rf_bw=0.0%`, `falls=0`）、Suite 1 `idle_breaks 10→2 (-80%), refalls=3/72` 維持** |
| **`stop_policy` 床擦りシャッフル・`Stocky` 未学習・`jog_decel` 過長（`v2.13.0` 解決）** | ①`stop_r4a` は低リフト床擦り（`z<3.2cm, vxy>0.07`）を罰しておらず、`WALK` で `5–8` 歩（`tiny15 3–6`）・`TallLean JOG` で `-26.2°` 後反り・`Stocky JOG` で `11` 歩シャッフルが発生。②`stop_v5_std` は `Standard` 単体学習のため `Stocky` 停止が未収束で、`jog_decel=0.30s` も `JOG` 停止距離を `+0.7m` 伸ばした。③穏やかな停止でも前庭腕反射（`g=0.28`）が肩を外転させていた | ①`train_stop_pgt_gpu.py` に床擦り罰 `pen_scrape`・XCoM 収束・両側体幹ピッチ罰・脱力腕報酬・最新 `stop_handoff_bank_v2130.npz` を入れ、**完全 FP32 で `Standard 6.5m → Stocky 4.8m` 2段階学習**（`stop_v5_stk`: `sc 300.54→146.04`）。②穏やかな停止時は前庭腕反射を抑制（`tilt>0.22` のみ）＋`jog_decel=0.14s` → **Suite 3B 全12件: `moves 80→44 (-45%)`, `WALK tiny15 -69%`, `JOG tiny15 -94%`, `chP -8.7°..+16.6°`, `falls=0`, `bnc=0`, `16/16` nudges, `cross=0.0%`** |

---

## 5. 今後の学習・改善・公開前のチェックリスト

1. **報酬設計チェック**
   - [ ] 減算で `clamp(min=0)` の床寝デッドゾーンを作っていないか？
   - [ ] 加算の静止ボーナス（`r_quiet` 等）や継続的な床滞在中ボーナスが混入していないか？
   - [ ] 片側ペナルティ（上限だけ / 下限だけ）になっておらず、逆側の極端解（クラウチ⇔過伸展・反り⇔前傾）を両側バンドで挟んでいるか？
   - [ ] 目的動作の制約（`sym_w`, `act_rate_w`, `train_str`, `side_bias`）を一度に盛りすぎて学習の崖に落ちていないか？
2. **評価ゲートチェック**
   - [ ] 目視違和感を先に新メトリクス化し、**現行の「欠陥入り旧チャンピオン」が実際に `REJECT` される**ことを確認したか？
   - [ ] 単体スコア（`6/6`, `144/144`, `Walk 1.4`）だけでなく、旋回・速度帯域スイープ・筋生理指標（`CoT`, `FV`, `qacc`）・**結合 `fsm50`** を通したか？
   - [ ] 条件次元（`obs[155:157]`）を使う場合、ゼロ初期化と `l2c2` ノイズ除外、`inv_std` 較正を入れたか？
3. **公開・APK チェック**
   - [ ] 既存安定版のポリシーを `*_bak.bin` として退避（かつ APK 梱包対象から除外）したか？
   - [ ] `app/src/main/assets/` と `apk_stage/assets/` が完全同期され、`MISSING_VS_V172=NONE`・`apksigner verify`・`zipalign -c -P 16 4` がすべて通ったか？
   - [ ] XREA アップロード後にバイト数一致を確認し、Pixel 実機起動確認の有無を `PHC_HANDOVER.md` に記録したか？

---

## 6. 既知のトレードオフ・未解決課題（次期改善候補）

1. **`PHYSHUMAN v2.13.0` の Pixel 9a 実機起動・目視確認**: XREA 公開・ZIP/SHA-256/MD5/署名/アセット照合は完了済みだが、実機未接続のため起動・起立後安定化・単一歩幅寄せ・APA歩き出し・`stop_v5_stk` 停止・`JOG/SPR` 腕振り刷新・`jump_policy.bin`・`XMAS` モード・FaceCapture `#3` 顔 PBR 質感・`GATH`・`WALK W6`・`TILT` の実機目視確認が未完了。また `JOG` (`jog_biomech_r12_std`) の `Stocky` 20s 周回転倒（`t=5.9s`）・`SPR` (`spr_biomech_r12_std`) のさらなる腰回旋低減（`65.8°→<35°`）および `Stocky` 20s 周回安定化（`laps 5/6→6/6`）が次期課題。
2. **全力疾走 `SPR` の左回り周回での内側/外側脚非対称（物理的旋回差）**: `sprint_r2` は直線 `4.30 m/s` で `slA=0.7%, dtA=2.7%, short=0/11`・減速停止 `6/6` を達成したが、急旋回時は外脚の走行距離が伸びるため `slA=22–33%` となる。なおソフトな `exp(-8*(sl-lt)^2)` だけでは PPO が `0.20s` の小股ハッチへ逃げるため、`s_dur<0.31s` / `s_len<lt-0.20m` の直接床ペナルティ＋`sym_w=6.0`＋左右交互接地非対称ペナルティが不可欠であることを実証（`sprint_r1c 9/16 short` → `sprint_r2 0/11 short`）。
3. **低速旋回ゲイン反転の罠（`walk_r8b`）**: `walk_r8b` は `spd=0.4, |dy|>=45°` で `±90°/s` スピンするため、目標 yaw を `1.85 rad/s` で少しずつ回したり高ゲイン `err*1.15` を入れると必ずオーバーシュートして周回ループに陥る。`spd=0.75, k=0.70, exit=0.48 rad` でピボット終了→`effYaw = curBody + 0.5*velYaw`＋`walk_k=2.4` で直進する `W6` 制御により `8/8 (100%)` を達成。
4. **スキャン顔メッシュの輝度カット落とし穴**: 頬〜顎〜耳の影領域に対して `lum < 0.25` のような高めの輝度マスクを掛けるとエッジにピンホール状の穴が空く。幾何平面カット＋極暗部のみ（`lum < 0.08–0.11`）＋最大連結成分抽出でクリーンな境界面を維持すること。また `ORM` のリップ光沢マスクは必ず口元領域（`in_mouth_box`）に限定して頬の光沢化を防ぐこと。
5. **`walk_r8b` の `0.90 m/s` スタンス非対称（`stA=17.4%`）**: `walk_r9a`（`cot_pen_w=0.065`）は `HS 10→17°` / `slA 58.4%` で早期停止し `walk_r8b` の収束を確認（`cot_pen_w <= 0.045`＋`0.90 m/s` 専用対称性項が必要）。
6. **`subdued_v6` の `CrouchStumble` 4件改善（`46/50 → 50/50`）**: 他 5 床姿勢は 100%。`CrouchStumble` `0.08s` 時の過大初速（`vF=+2.97 m/s`）を抑えられれば全 3バリアントが `50/50` 到達。
7. **`run_r1a` の直線前傾・速度追従と `Stocky` 旋回耐性の両立**: 現状 `run_r1a` が `r=2.65–3.15m` で `short=0/60`・`6/6` 円周完走。`Stocky` 高速旋回カリキュラムを厚めに組んだ新ラウンドが候補。
8. **3 バリアント起き上がりの 1 モデル化 & `yaw_err` / `low_fz_max` の自然化**: 現状 `crisp_r90` / `calm_v5` / `subdued_v6` の3ファイルを確率切替している（連続再転倒時は自動で `calm_v5`/`crisp_r90` へフォールバック）。
