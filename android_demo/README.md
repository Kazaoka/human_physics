# HumanPhysics Demo (Android NDK / C++20 / Vulkan 1.1+)

ゼロ Java/Kotlin・外部ゲームエンジン不使用・**C++20 + `NativeActivity` + Vulkan 1.1+** で構成された、人体物理・強化学習シミュレーション用の Android デモアプリです。

## 構成（`d:\human_physics\android_demo\`）
```text
android_demo/
├── build.gradle.kts / settings.gradle.kts / local.properties
├── app/
│   ├── build.gradle.kts              # NDK/CMake連携、ARM64-v8a、Release -O3 -flto、Javaソース無し
│   └── src/main/
│       ├── AndroidManifest.xml       # NativeActivity (hasCode=false), Vulkan 1.1+, landscape
│       └── assets/shaders/*.spv      # glslc事前コンパイル済みSPIR-V (14本)
└── native/
    ├── CMakeLists.txt                # C++20, android_native_app_glue, glslc SPIR-V統合
    ├── shaders/                      # GLSLソース (shadow, pbr_xray, line, particle, post_*, overlay_ui)
    └── src/
        ├── main.cpp                  # android_main, 2スレッド・ロックフリーダブルバッファ
        ├── math/MathTypes.h          # 軽量自前 Vec2/Vec3/Vec4/Quat/Mat4
        ├── bridge/
        │   ├── SimulationBridge.h    # 本番物理/AIコアとの唯一のデータ境界 (ISimulationCore)
        │   └── MockSimulationCore.*  # 複数体モック（歩行・目標移動・ボール衝撃/転倒/起立・地震・氷床・重力傾斜）
        ├── platform/
        │   ├── InputHandler.*        # カメラ回転/ピンチ、タップ目標、高速スワイプ投擲、UIボタン判定
        │   └── SensorHandler.*       # 背面タップ地震検知(LINEAR_ACCELERATION Z) & 重力傾斜(GRAVITY)
        └── gfx/
            ├── VulkanContext.*       # Instance, Device, Swapchain, Sync, Depth, ShaderLoader
            ├── ParticleSystem.*      # Compute Shader GPUパーティクル (4096粒) + 加算描画
            ├── OverlayUI.*           # 極小半透明オーバーレイUI ([+]/[-], X-Ray, Ice, Tilt, SlowMo, Reticle)
            └── VulkanRenderer.*      # ShadowMap -> RGBA16F HDR (PBR+SSS+XRay+Line+Particle) -> Bloom -> DoF+ACES+Quake
```

## ビルド検証結果
- **NDK**: `28.2.13676358` / **CMake**: `3.22.1` / **ABI**: `arm64-v8a` / **API**: `29+`
- **SPIR-V シェーダー**: 14本すべてエラー0でコンパイル済み（`app/src/main/assets/shaders/*.spv`）
- **ネイティブ共有ライブラリ**: `build_arm64/libhuman_physics_demo.so` リンク成功（Release, `c++_static`, エラー0）

## 本番物理・学習済みモデルの統合手順（`ISimulationCore`）
1. `native/src/bridge/` に `ProductionSimulationCore.h/.cpp` を作成し、`ISimulationCore` を継承します。
2. 以下のメソッドを本番エンジン（16ボディ剛体物理 + 学習済み `AMPW` / `GETW` 推論）へ接続します：
   - `Step(float fixedDt)`: 固定タイムステップ（`1/120s`）で物理＋ポリシー推論を実行
   - `WriteSnapshot(SimulationSnapshot&)`: 16ボーンのワールド行列（`boneTransforms`）、各セグメント負荷（`muscleActivations`）、重心（`centerOfMass`）、足裏接地（`leftFootGrounded`/`rightFootGrounded`）、ボール・ターゲット・パーティクルイベントを出力
   - `SpawnAgent` / `RemoveLastAgent` / `SetGlobalTarget` / `ClearTarget` / `ThrowBallAtAgent` / `TriggerEarthquake` / `SetFloorFriction` / `SetGravityVector`
3. `native/src/main.cpp` の `StartSimThread()` 内を `std::make_unique<MockSimulationCore>()` から `std::make_unique<ProductionSimulationCore>()` に差し替えるだけで、レンダリング・入力・センサーを一切変更せずに本番化できます。
4. 学習済みモデル例：
   - 歩行・走行: `phc_motion_sim/train/checkpoints/amp_auto_r84_eq/amp_policy.bin`
   - 起き上がり: `phc_motion_sim/train/checkpoints/getup_posture_es_r90/getup_policy.bin`

## Android Studio での APK ビルド
`d:\human_physics\android_demo\` を Android Studio で開き、Vulkan 1.1+ 対応の ARM64 実機を接続して `Run`（または `Build -> Build APK(s)`）してください。
