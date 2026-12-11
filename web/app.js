(function () {
  "use strict";

  let socket = null;
  let nextRequestId = 1;
  let latestSnapshot = null;

  // Snapshot interpolation buffer: the two most recent authoritative snapshots from C++.
  // Rendering runs one snapshot interval behind the newest snapshot so there is always a bracket.
  let snapshotPrev = null;
  let snapshotCurr = null;
  let receivedPrevMs = 0;
  let receivedCurrMs = 0;
  let snapshotIntervalMs = 1000.0 / 30.0;
  let interpolationAlpha = 0.0;

  let renderer = null;

  const wsStatusEl = document.getElementById("ws-status");
  const phaseBadgeEl = document.getElementById("phase-badge");
  const speciesSelect = document.getElementById("select-species");
  const handTelemetryLabel = document.getElementById("hand-telemetry-label");

  const inputX = document.getElementById("input-target-x");
  const inputY = document.getElementById("input-target-y");
  const inputZ = document.getElementById("input-target-z");

  const btnSetTarget = document.getElementById("btn-set-target");
  const btnPhase8Preset = document.getElementById("btn-phase8-preset");
  const btnLowPreset = document.getElementById("btn-low-preset");
  const btnRearPreset = document.getElementById("btn-rear-preset");
  const btnReachPreset = document.getElementById("btn-reach-preset");
  const btnClearTarget = document.getElementById("btn-clear-target");
  const btnPause = document.getElementById("btn-pause");
  const btnStep = document.getElementById("btn-step");
  const btnReset = document.getElementById("btn-reset");
  const btnApplyTorque = document.getElementById("btn-apply-torque");
  const inputPendulumDeg = document.getElementById("input-pendulum-deg");
  const btnPendulumApply = document.getElementById("btn-pendulum-apply");
  const btnPendulum30 = document.getElementById("btn-pendulum-30");
  const btnPendulumNeg45 = document.getElementById("btn-pendulum-neg45");
  const btnPendulumFree = document.getElementById("btn-pendulum-free");
  const btnLegStance = document.getElementById("btn-leg-stance");
  const btnLegLift = document.getElementById("btn-leg-lift");
  const btnLegPress = document.getElementById("btn-leg-press");
  const btnLbSymmetric = document.getElementById("btn-lb-symmetric");
  const btnLbLeft = document.getElementById("btn-lb-left");
  const btnLbRight = document.getElementById("btn-lb-right");
  const btnLbLiftRight = document.getElementById("btn-lb-lift-right");
  const btnFbPushRight = document.getElementById("btn-fb-push-right");
  const btnFbPushLeft = document.getElementById("btn-fb-push-left");
  const btnStepRight = document.getElementById("btn-step-right");
  const btnStepLeft = document.getElementById("btn-step-left");
  const btnWalkStanding = document.getElementById("btn-walk-standing");
  const inputTaskUrgency = document.getElementById("input-task-urgency");
  const inputTaskSafety = document.getElementById("input-task-safety");
  const selectHumanProfile = document.getElementById("select-human-profile");
  const btnApplyProfile = document.getElementById("btn-apply-profile");
  const btnSendTask = document.getElementById("btn-send-task");
  const btnRandomDemo = document.getElementById("btn-random-demo");
  const btnFinalScenario = document.getElementById("btn-final-scenario");
  const btnJogPreset = document.getElementById("btn-jog-preset");
  const btnRunPreset = document.getElementById("btn-run-preset");
  const inputParamApproach = document.getElementById("input-param-approach");
  const inputParamStepLen = document.getElementById("input-param-step-len");
  const inputParamTimeout = document.getElementById("input-param-timeout");
  const btnApplyParams = document.getElementById("btn-apply-params");
  const btnRecStart = document.getElementById("btn-rec-start");
  const btnRecStop = document.getElementById("btn-rec-stop");
  const btnRecReplay = document.getElementById("btn-rec-replay");
  const btnTestOutOfRange = document.getElementById("btn-test-out-of-range");
  const btnTestInvalidJson = document.getElementById("btn-test-invalid-json");

  const lastCommandStatusEl = document.getElementById("last-command-status");
  const lastCommandMessageEl = document.getElementById("last-command-message");

  const stateReachEl = document.getElementById("state-reach");
  const statePausedEl = document.getElementById("state-paused");
  const stateStepCountEl = document.getElementById("state-step-count");
  const stateSimTimeEl = document.getElementById("state-sim-time");
  const stateFixedDtEl = document.getElementById("state-fixed-dt");
  const stateHzEl = document.getElementById("state-hz");
  const stateHasTargetEl = document.getElementById("state-has-target");
  const stateTargetXyzEl = document.getElementById("state-target-xyz");
  const stateNumericalHealthEl = document.getElementById("state-numerical-health");
  const stateRequestIdEl = document.getElementById("state-request-id");
  const stateBodySummaryEl = document.getElementById("state-body-summary");
  const stateRightHandEl = document.getElementById("state-right-hand");
  const stateInterpEl = document.getElementById("state-interp");
  const cameraInfoEl = document.getElementById("camera-info");
  const renderErrorEl = document.getElementById("render-error");
  const eventLogEl = document.getElementById("event-log");
  const debugToggles = {
    floor: document.getElementById("chk-floor"),
    grid: document.getElementById("chk-grid"),
    axes: document.getElementById("chk-axes"),
    target: document.getElementById("chk-target"),
    body: document.getElementById("chk-body"),
    joints: document.getElementById("chk-joints"),
    gaze: document.getElementById("chk-gaze"),
    reachZone: document.getElementById("chk-reach-zone"),
    box: document.getElementById("chk-box"),
    pendulum: document.getElementById("chk-pendulum"),
    singleLeg: document.getElementById("chk-single-leg"),
    lowerBody: document.getElementById("chk-lower-body"),
    interpolation: document.getElementById("chk-interp")
  };
  const stateDropPhaseEl = document.getElementById("state-drop-phase");
  const stateDropHeightEl = document.getElementById("state-drop-height");
  const stateDropSpeedEl = document.getElementById("state-drop-speed");
  const stateDropContactsEl = document.getElementById("state-drop-contacts");
  const stateDropTorqueEl = document.getElementById("state-drop-torque");
  const stateJointAngleEl = document.getElementById("state-joint-angle");
  const stateJointOmegaEl = document.getElementById("state-joint-omega");
  const stateJointTorqueEl = document.getElementById("state-joint-torque");
  const stateJointFlagsEl = document.getElementById("state-joint-flags");
  const stateLegAnglesEl = document.getElementById("state-leg-angles");
  const stateLegTorquesEl = document.getElementById("state-leg-torques");
  const stateLegContactEl = document.getElementById("state-leg-contact");
  const stateLbComEl = document.getElementById("state-lb-com");
  const stateLbProjComEl = document.getElementById("state-lb-proj-com");
  const stateLbMarginEl = document.getElementById("state-lb-margin");
  const stateLbLoadEl = document.getElementById("state-lb-load");
  const stateFbComEl = document.getElementById("state-fb-com");
  const stateFbMarginEl = document.getElementById("state-fb-margin");
  const stateFbPostureEl = document.getElementById("state-fb-posture");
  const stateFbLoadEl = document.getElementById("state-fb-load");
  const stateGazeEyeEl = document.getElementById("state-gaze-eye");
  const stateGazeHeadChestEl = document.getElementById("state-gaze-head-chest");
  const stateHandDistEl = document.getElementById("state-hand-dist");
  const stateReachHoldingEl = document.getElementById("state-reach-holding");
  const stateStepSubphaseEl = document.getElementById("state-step-subphase");
  const stateStandingTargetEl = document.getElementById("state-standing-target");
  const statePerfUsEl = document.getElementById("state-perf-us");
  const stateRecordingEl = document.getElementById("state-recording");
  const stateAgentStrategyEl = document.getElementById("state-agent-strategy");
  const stateAgentPerceptionEl = document.getElementById("state-agent-perception");
  const stateAgentInterceptEl = document.getElementById("state-agent-intercept");
  const stateProfileSummaryEl = document.getElementById("state-profile-summary");
  const stateProfileCapabilityEl = document.getElementById("state-profile-capability");
  const btnResetCamera = document.getElementById("btn-reset-camera");
  const viewportCanvas = document.getElementById("viewport-canvas");

  function appendLog(message) {
    const now = new Date().toISOString().slice(11, 23);
    const line = "[" + now + "] " + message + "\n";
    eventLogEl.textContent = (line + eventLogEl.textContent).slice(0, 8000);
  }

  const headingProfileEl = document.getElementById("heading-profile");
  const labelHumanProfileEl = document.getElementById("label-human-profile");

  const HUMAN_PROFILE_OPTIONS = [
    { value: "AverageSymmetric", label: "標準・バランス型 (168cm / 71kg)" },
    { value: "ExtremelyImpatient", label: "極端にせっかちなタイプ (即ダッシュ)" },
    { value: "ExtremelyLaidBack", label: "極端にのんびりしたタイプ (ゆったり常歩)" },
    { value: "StrongSymmetric", label: "筋力つよめ型 (全身筋力 +30%)" },
    { value: "WeakSymmetric", label: "筋力よわめ型 (全身筋力 -58%)" },
    { value: "SmallSymmetric", label: "小柄タイプ (身長 0.84倍)" },
    { value: "LargeSymmetric", label: "大柄タイプ (身長 1.16倍・195cm級)" },
    { value: "RightArmStrong", label: "触る腕つよめ型 (腕筋力 1.45倍)" },
    { value: "LeftLegWeak", label: "片脚よわめ型 (脚筋力 35%)" },
    { value: "RightArmLong", label: "腕ながめ型 (リーチ 1.22倍)" },
    { value: "AsymmetricCombined", label: "左右非対称ミックス型" }
  ];

  const DOG_PROFILE_OPTIONS = [
    { value: "StandardDog", label: "🐕 中型犬・柴犬タイプ (体高45cm / 25.7kg・標準)" },
    { value: "LargeDog", label: "🦮 大型犬・レトリバー型 (体高59cm / 51.8kg・高リーチ)" },
    { value: "SmallDog", label: "🐩 小型犬・トイ犬型 (体高28cm / 6.6kg・小刻み速足)" },
    { value: "Dachshund", label: "🌭 ダックスフント (体高25cm・胴長109cm / 11.1kg)" },
    { value: "Bulldog", label: "🐾 ブルドッグ (体高34cm / 30.4kg・重厚ガッチリ短吻)" },
    { value: "ExtremelyImpatient", label: "⚡ 極端にせっかちな犬 (即ギャロップ・高速お手)" },
    { value: "ExtremelyLaidBack", label: "🍵 極端にのんびりした犬 (ゆったり常歩・垂れ耳)" },
    { value: "StrongSymmetric", label: "💪 筋力つよめ・アスリート犬 (全身筋力 +38%)" },
    { value: "WeakSymmetric", label: "🦴 筋力よわめ・シニア犬 (全身筋力 -38%・慎重)" }
  ];

  let currentProfileMenuSpecies = "human";
  function syncProfileOptionsForSpecies(species, activeProfileName) {
    if (!selectHumanProfile) return;
    if (currentProfileMenuSpecies !== species) {
      currentProfileMenuSpecies = species;
      const opts = species === "dog" ? DOG_PROFILE_OPTIONS : HUMAN_PROFILE_OPTIONS;
      selectHumanProfile.innerHTML = "";
      for (const item of opts) {
        const opt = document.createElement("option");
        opt.value = item.value;
        opt.textContent = item.label;
        selectHumanProfile.appendChild(opt);
      }
    }
    if (activeProfileName && document.activeElement !== selectHumanProfile) {
      const mapped = species === "dog" && activeProfileName === "AverageSymmetric"
        ? "StandardDog"
        : activeProfileName;
      if ([...selectHumanProfile.options].some((o) => o.value === mapped)) {
        selectHumanProfile.value = mapped;
      }
    }
  }

  const PROFILE_LABELS_JA = {
    AverageSymmetric: "標準・バランス型",
    StandardDog: "中型犬・柴犬タイプ",
    LargeDog: "大型犬・レトリバー型",
    SmallDog: "小型犬・トイ犬型",
    Dachshund: "ダックスフント",
    Bulldog: "ブルドッグ",
    ExtremelyImpatient: "極端にせっかち",
    ExtremelyLaidBack: "極端にのんびり",
    StrongSymmetric: "筋力つよめ型",
    WeakSymmetric: "筋力よわめ型",
    SmallSymmetric: "小柄タイプ",
    LargeSymmetric: "大柄タイプ",
    RightArmStrong: "触る腕つよめ型",
    LeftLegWeak: "片脚よわめ型",
    RightArmLong: "腕ながめ型",
    AsymmetricCombined: "左右非対称ミックス"
  };

  const REACH_STATE_JA = {
    Idle: "待機中",
    AcquireTarget: "目標を発見",
    LookAtTarget: "視線で捕捉中",
    TurnHead: "頭を向ける",
    TurnTorso: "上体を向ける",
    EvaluateReachability: "届くか判定中",
    PrepareToWalk: "踏み出し準備",
    Walking: "移動中",
    Decelerating: "減速中",
    Stabilizing: "姿勢安定化",
    ExtendRightArm: "腕を伸ばす",
    ApproachTarget: "目標へ接近中",
    CloseHand: "タッチ直前",
    Holding: "タッチ保持中！",
    Failed: "到達不能（見送り）"
  };

  const STRATEGY_LABELS_JA = {
    StandAndReach: "その場でリーチ",
    SingleStepAndReach: "1歩踏み出してリーチ",
    CrouchAndReach: "しゃがんでリーチ",
    WalkDirectAndReach: "歩いて向かう",
    JogDirectAndReach: "小走り［ジョグ］で向かう",
    RunDirectAndReach: "全力走行［ラン］で向かう",
    DetourLeftAndReach: "左側から障害物を迂回",
    DetourRightAndReach: "右側から障害物を迂回",
    SearchTarget: "見失った目標を探索",
    JumpAndReach: "ジャンプしてリーチ",
    WaitAndIntercept: "待ち伏せしてキャッチ"
  };

  const STEP_SUBPHASE_JA = {
    None: "静止",
    ShiftWeight: "重心移動",
    LiftFoot: "足上げ",
    SwingFoot: "振り出し",
    PlaceFoot: "着地",
    TransferWeight: "荷重移動"
  };

  const REACHABILITY_JA = {
    ComfortablyReachable: "余裕で到達可",
    ReachableWithPostureAdjustment: "姿勢調整で到達可",
    GeometricallyReachableButStrengthLimited: "筋力限界",
    GeometricallyUnreachable: "物理的に到達不能"
  };

  const COMMAND_TYPE_JA = {
    set_species: "キャラクター切替",
    set_reach_target: "ターゲット配置",
    clear_reach_target: "ターゲット消去",
    set_paused: "一時停止／再開",
    pause_simulation: "一時停止",
    resume_simulation: "再開",
    step_simulation: "1コマ実行",
    reset_simulation: "リセット",
    set_profile: "プロファイル変更",
    set_task: "条件つき目標送信",
    apply_lateral_push: "横押し外乱",
    set_random_demo: "ランダムデモ切替",
    setup_final_scenario: "総合シナリオ開始",
    update_parameters: "詳細パラメータ反映",
    start_recording: "記録開始",
    stop_recording: "記録停止",
    replay_recording: "記録再生"
  };

  function updateConnectionUi(connected) {
    speciesSelect.disabled = !connected;
    if (connected) {
      wsStatusEl.textContent = "接続中";
      wsStatusEl.className = "status-pill connected";
    } else {
      wsStatusEl.textContent = "未接続";
      wsStatusEl.className = "status-pill disconnected";
    }
  }

  function formatGaitJa(gait, isDog) {
    if (isDog) {
      return gait === "Run" ? "襲歩［ギャロップ］" : gait === "Jog" ? "速歩［トロット］" : "常歩［ウォーク］";
    }
    return gait === "Run" ? "走行［ラン］" : gait === "Jog" ? "小走り［ジョグ］" : "歩行［ウォーク］";
  }

  function applySnapshot(snapshot) {
    const species = snapshot.species === "dog" ? "dog" : "human";
    if (latestSnapshot && latestSnapshot.species !== snapshot.species) {
      inputZ.value = species === "dog" ? "0.56" : "1.20";
      if (renderer) renderer.resetCamera(species);
    }
    latestSnapshot = snapshot;
    speciesSelect.value = species;
    const dog = species === "dog";
    handTelemetryLabel.textContent = dog ? "前足までの距離・タッチ状態" : "左手までの距離・タッチ状態";
    if (headingProfileEl) {
      headingProfileEl.textContent = dog
        ? "2. 犬種・体型・性格プロファイル"
        : "2. 体格・性格プロファイル（個人差）";
    }
    if (labelHumanProfileEl) {
      labelHumanProfileEl.textContent = dog ? "犬種・体型" : "個性タイプ";
    }
    syncProfileOptionsForSpecies(species, snapshot.fullBodyStand?.profileName || snapshot.humanProfile?.profileName);
    btnFinalScenario.disabled = false;
    btnFinalScenario.title = "";
    btnFinalScenario.textContent = dog
      ? "総合シナリオ（動く目標＋障害物を迂回してタッチ）"
      : "総合シナリオ（動く目標＋障害物迂回）";
    btnLowPreset.textContent = dog ? "プレイバウ（低い目標を伏せタッチ）" : "低い位置へしゃがみタッチ (1.35, 0.25, 0.45)";
    btnReachPreset.textContent = dog ? "その場でお手タッチ" : "その場で手伸ばしタッチ (0.50, 0.24, 1.15)";
    btnPhase8Preset.textContent = dog ? "常歩［ウォーク］でお手タッチ" : "歩いてタッチ (2.0, 0.4, 1.2)";
    btnJogPreset.textContent = dog ? "速歩［トロット］でお手タッチ" : "小走り［ジョグ］でタッチ (3.6, 0.3, 1.2)";
    btnRunPreset.textContent = dog ? "襲歩［ギャロップ］＆ 後足立ちタッチ" : "全力走行［ラン］でタッチ (4.8, -0.3, 1.2)";
    btnRearPreset.textContent = dog ? "後ろへ振り向き ＆ お手タッチ" : "真後ろへ振り向きタッチ (-1.50, -0.30, 1.15)";
    if (phaseBadgeEl) {
      phaseBadgeEl.textContent = dog ? "犬モード（22剛体・指行性物理）" : "人間モード（16剛体・全身物理）";
    }
    if (Number(snapshot.snapshotFrequencyHz) > 0) {
      snapshotIntervalMs = 1000.0 / Number(snapshot.snapshotFrequencyHz);
    }
    if (stateReachEl) {
      const rawReach = snapshot.reachState || "Idle";
      stateReachEl.textContent =
        dog && rawReach === "ExtendRightArm"
          ? "前足を伸ばす"
          : (REACH_STATE_JA[rawReach] || rawReach);
    }
    if (btnPause) {
      btnPause.textContent = snapshot.paused ? "▶ 再開" : "⏸ 一時停止";
    }
    if (stateSimTimeEl) {
      const tSec = Number(snapshot.simulationTimeSeconds ?? 0).toFixed(2) + " 秒";
      stateSimTimeEl.textContent = snapshot.hasNumericalError
        ? tSec + " ｜ 数値異常停止"
        : tSec + " ｜ 正常 (" + String(snapshot.stepCount ?? 0) + " コマ)";
      stateSimTimeEl.className = snapshot.hasNumericalError
        ? "telemetry-val err"
        : "telemetry-val ok";
    }

    if (btnRandomDemo && snapshot.randomDemo) {
      const rd = snapshot.randomDemo;
      if (rd.active) {
        btnRandomDemo.textContent =
          "■ ランダムデモ停止（成功: " +
          String(rd.reachedCount ?? 0) +
          " ／ 見送り: " +
          String(rd.gaveUpCount ?? 0) +
          "）";
        btnRandomDemo.classList.add("active");
        if (snapshot.target) {
          if (document.activeElement !== inputX) {
            inputX.value = Number(snapshot.target.x ?? 0).toFixed(2);
          }
          if (document.activeElement !== inputY) {
            inputY.value = Number(snapshot.target.y ?? 0).toFixed(2);
          }
          if (document.activeElement !== inputZ) {
            inputZ.value = Number(snapshot.target.z ?? 0).toFixed(2);
          }
        }
      } else {
        btnRandomDemo.textContent = "▶ ランダム連続ターゲットデモ";
        btnRandomDemo.classList.remove("active");
      }
    }

    const fb = snapshot.fullBodyStand;
    if (fb && Array.isArray(fb.centerOfMass)) {
      if (stateFbMarginEl) {
        const marginCm = Number(fb.stabilityMarginMeters) * 100.0;
        const crouchCm = Number(fb.crouchDepthMeters ?? 0) * 100.0;
        if (fb.inFlightPhase) {
          stateFbMarginEl.textContent =
            "空中跳躍中！（" + formatGaitJa(fb.locomotionGait || "Jog", dog) + "・放物線飛行）";
          stateFbMarginEl.className = "telemetry-val highlight";
        } else {
          stateFbMarginEl.textContent =
            (fb.isComInsideSupport ? "安定圏内 (" : "支持枠外 (") +
            marginCm.toFixed(1) + " cm)" +
            (crouchCm > 1.0 ? " ｜ 姿勢沈み " + crouchCm.toFixed(0) + "cm" : "") +
            (dog ? " ｜ 接地 " + String(fb.groundedPawCount) + "/4足" : "");
          stateFbMarginEl.className = fb.isComInsideSupport
            ? "telemetry-val ok"
            : "telemetry-val err";
        }
      }
      if (stateHandDistEl) {
        if (fb.isHoldingTarget) {
          stateHandDistEl.textContent =
            "タッチ保持中！（残り " + Number(fb.rightHandDistanceMeters ?? 0).toFixed(3) + " m）";
          stateHandDistEl.className = "telemetry-val ok";
        } else if (fb.hasLookTarget) {
          stateHandDistEl.textContent =
            "残り " + Number(fb.rightHandDistanceMeters ?? 0).toFixed(3) + " m（速さ " +
            Number(fb.rightHandSpeedMetersPerSecond ?? 0).toFixed(2) + " m/s）";
          stateHandDistEl.className = "telemetry-val highlight";
        } else {
          stateHandDistEl.textContent = "-";
          stateHandDistEl.className = "telemetry-val";
        }
      }
      if (stateStepSubphaseEl) {
        const footStr = fb.swingRightFoot ? "左画面側" : "右画面側";
        const gaitLabel = formatGaitJa(fb.locomotionGait || "Walk", dog);
        const comSpd = Number(fb.horizontalComSpeedMetersPerSecond ?? 0).toFixed(2);
        const subPhaseJa = STEP_SUBPHASE_JA[fb.stepSubPhase] || String(fb.stepSubPhase || "");
        if (fb.isStepping) {
          stateStepSubphaseEl.textContent =
            gaitLabel + " " + comSpd + "m/s ｜ " + subPhaseJa + " (" + footStr + ")";
        } else if (fb.hasStandingTarget) {
          stateStepSubphaseEl.textContent =
            (fb.walkCompletedAndStable ? "目標位置に到着" : (gaitLabel + " " + comSpd + "m/s")) +
            "（残り " + Number(fb.pelvisDistanceToStandingTargetMeters ?? 0).toFixed(2) + " m）";
        } else {
          stateStepSubphaseEl.textContent = "その場で接地静止";
        }
      }
      if (stateAgentStrategyEl && snapshot.strategyPlanner && snapshot.strategyPlanner.activeStrategy) {
        const sp = snapshot.strategyPlanner;
        const act = sp.activeStrategy;
        const stratJa = STRATEGY_LABELS_JA[act.kind] || String(act.kind || "待機中");
        stateAgentStrategyEl.textContent =
          dog ? (fb.walkingActive ? gaitNameForDog(fb.locomotionGait) +
              (Math.abs(Number(fb.spineLateralBendDegrees ?? 0)) > 2.5
                ? "（背骨しなり " + Number(fb.spineLateralBendDegrees).toFixed(0) + "°）"
                : "") :
            fb.shiftingWeight ? "重心移動（予備動作）" :
            Number(fb.playBowAlpha ?? 0) > 0.35 ? "プレイバウ（伏せタッチ）" :
            Number(fb.sitAlpha ?? 0) > 0.35 ? "お座り ＆ お手タッチ" :
            Number(fb.rearUpPitchRadians ?? 0) > 0.45 ? "後足立ち（チンチン）タッチ" :
            fb.hasLookTarget ? "前足タッチ" : "待機中") :
            stratJa + "（評価値 " + Number(act.totalCost ?? 0).toFixed(2) + "）";
      }
      if (stateAgentPerceptionEl && snapshot.worldModel) {
        const wm = snapshot.worldModel;
        const visStr = wm.targetVisible ? "視界内で捕捉中" : wm.targetOccluded ? "障害物の陰（遮蔽）" : "視野外（探索）";
        const replans = snapshot.strategyPlanner ? Number(snapshot.strategyPlanner.replanCount ?? 0) : 0;
        stateAgentPerceptionEl.textContent =
          visStr + "（予測誤差 ±" + (Number(wm.targetUncertaintyMeters ?? 0) * 100.0).toFixed(1) +
          "cm ｜ 判断更新 " + replans + "回）";
        stateAgentPerceptionEl.className = wm.targetVisible
          ? "telemetry-val ok"
          : "telemetry-val err";
      }
      if (stateProfileSummaryEl && snapshot.humanProfile) {
        const hp = snapshot.humanProfile;
        const rawProfName = String((dog ? fb.profileName : hp.profileName) || (dog ? "StandardDog" : "AverageSymmetric"));
        const profJa = PROFILE_LABELS_JA[rawProfName] || rawProfName;
        if (dog) {
          const shCm = Number(fb.shoulderHeightMeters ?? 0.45) * 100.0;
          const lenCm = Number(fb.bodyLengthMeters ?? 0.85) * 100.0;
          const maxReachM = Number(fb.maxReachHeightMeters ?? 1.18);
          stateProfileSummaryEl.textContent =
            profJa + "（体高" + shCm.toFixed(0) + "cm・体長" + lenCm.toFixed(0) + "cm・" +
            Number(fb.totalMassKg).toFixed(1) + "kg・最高到達" + maxReachM.toFixed(2) + "m）";
        } else {
          stateProfileSummaryEl.textContent =
            profJa +
            "（身長 " + Number(hp.totalHeightMeters ?? 0).toFixed(2) + "m, " +
            Number(hp.totalMassKg ?? 0).toFixed(1) + "kg, 腕長 " +
            Number(hp.rightArmLengthMeters ?? 0).toFixed(2) + "m）";
        }
      }
      if (stateProfileCapabilityEl) {
        const sat = Number(fb.maxJointSaturationRatio ?? 0);
        const reachClsJa = REACHABILITY_JA[fb.targetReachabilityClass] || String(fb.targetReachabilityClass || "到達可");
        stateProfileCapabilityEl.textContent =
          "最大筋出力 " + (sat * 100.0).toFixed(0) + "% ｜ 脚支持力 " +
          Number(fb.leftSingleLegSupportCapacity ?? 1).toFixed(2) + "/" +
          Number(fb.rightSingleLegSupportCapacity ?? 1).toFixed(2) +
          " ｜ " + reachClsJa;
        stateProfileCapabilityEl.className = fb.anyJointStrengthLimited
          ? "telemetry-val err"
          : "telemetry-val ok";
      }
    }
  }

  // Buffers snapshots as they arrive so the renderer can interpolate between them.
  function pushSnapshotForInterpolation(snapshot) {
    if (!snapshot.body || !Array.isArray(snapshot.body.segments)) {
      return;
    }
    snapshotPrev = snapshotCurr && snapshotCurr.species === snapshot.species &&
      snapshotCurr.stepCount <= snapshot.stepCount ? snapshotCurr : null;
    receivedPrevMs = receivedCurrMs;
    snapshotCurr = snapshot;
    receivedCurrMs = performance.now();
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function lerpPoint(a, b, t) {
    return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
  }

  function lerpDirection(a, b, t) {
    const v = lerpPoint(a, b, t);
    const len = Math.hypot(v[0], v[1], v[2]);
    return len > 1e-9 ? [v[0] / len, v[1] / len, v[2] / len] : b;
  }

  // Interpolates body and box geometry between the two buffered snapshots.
  // Only values produced by C++ are interpolated; no state is generated here.
  function computeRenderScene(nowMs) {
    if (!snapshotCurr) {
      return null;
    }
    const currBox = snapshotCurr.dropTest ? snapshotCurr.dropTest.corners : null;
    const contacts = snapshotCurr.dropTest ? snapshotCurr.dropTest.contacts || [] : [];
    const dropCurr = snapshotCurr.dropTest;
    const forceVector =
      dropCurr && dropCurr.offCenterPulseActive
        ? {
            center: dropCurr.position,
            point: dropCurr.lastApplicationPointWorld,
            force: dropCurr.lastOffCenterForceNewtons
          }
        : null;
    const pendCurr = snapshotCurr.pendulumTest && snapshotCurr.pendulumTest.enabled
      ? snapshotCurr.pendulumTest
      : null;
    const legCurrRaw = snapshotCurr.singleLegTest && snapshotCurr.singleLegTest.enabled
      ? snapshotCurr.singleLegTest
      : null;
    const legCurr = legCurrRaw
      ? {
          segments: legCurrRaw.segments || [],
          jointPositions: [
            legCurrRaw.hip.anchorWorld,
            legCurrRaw.knee.anchorWorld,
            legCurrRaw.ankle.anchorWorld
          ],
          contactPositions: legCurrRaw.contactPositions || []
        }
      : null;
    const lowerBodyCurr = snapshotCurr.lowerBodyTest && snapshotCurr.lowerBodyTest.enabled
      ? snapshotCurr.lowerBodyTest
      : null;
    const fullBodyCurr = snapshotCurr.fullBodyStand && snapshotCurr.fullBodyStand.enabled
      ? snapshotCurr.fullBodyStand
      : null;
    const worldModelCurr = snapshotCurr.worldModel || null;
    const strategyCurr = snapshotCurr.strategyPlanner || null;
    const useInterpolation = debugToggles.interpolation.checked && snapshotPrev !== null;
    if (!useInterpolation) {
      interpolationAlpha = 1.0;
      return {
        pose: snapshotCurr.body,
        box: currBox,
        contacts: contacts.map((c) => c.position),
        forceVector: forceVector,
        pendulum: pendCurr,
        singleLeg: legCurr,
        lowerBody: lowerBodyCurr,
        fullBody: fullBodyCurr,
        worldModel: worldModelCurr,
        strategyPlanner: strategyCurr
      };
    }

    const renderTimeMs = nowMs - snapshotIntervalMs;
    const spanMs = receivedCurrMs - receivedPrevMs;
    const rawAlpha = spanMs > 0 ? (renderTimeMs - receivedPrevMs) / spanMs : 1.0;
    interpolationAlpha = Math.min(1.0, Math.max(0.0, rawAlpha));
    const t = interpolationAlpha;

    const prevSegments = new Map(snapshotPrev.body.segments.map((s) => [s.name, s]));
    const prevJoints = new Map(snapshotPrev.body.joints.map((j) => [j.name, j]));

    const segments = snapshotCurr.body.segments.map((seg) => {
      const prev = prevSegments.get(seg.name) || seg;
      const out = {
        name: seg.name,
        start: lerpPoint(prev.start, seg.start, t),
        end: lerpPoint(prev.end, seg.end, t),
        halfThicknessMeters: seg.halfThicknessMeters
      };
      if (seg.axes) {
        const prevAxes = prev.axes || seg.axes;
        out.center = lerpPoint(prev.center || seg.center, seg.center, t);
        out.axes = seg.axes.map((axis, i) => lerpDirection(prevAxes[i], axis, t));
        out.halfExtents = seg.halfExtents;
      }
      return out;
    });
    const joints = snapshotCurr.body.joints.map((joint) => {
      const prev = prevJoints.get(joint.name) || joint;
      return { name: joint.name, position: lerpPoint(prev.position, joint.position, t) };
    });

    // Gaze rays must follow the same interpolated eye/head positions as the drawn eyes.
    let fullBodyRender = fullBodyCurr;
    const fbPrev = snapshotPrev.fullBodyStand;
    if (fullBodyCurr && fbPrev && fbPrev.enabled && fbPrev.leftEyeDirectionWorld) {
      const jointByName = new Map(joints.map((j) => [j.name, j.position]));
      fullBodyRender = Object.assign({}, fullBodyCurr, {
        leftEyeOriginWorld: jointByName.get("EyeLeft") || fullBodyCurr.leftEyeOriginWorld,
        rightEyeOriginWorld: jointByName.get("EyeRight") || fullBodyCurr.rightEyeOriginWorld,
        headOriginWorld: jointByName.get("HeadCenter") || fullBodyCurr.headOriginWorld,
        chestOriginWorld: lerpPoint(fbPrev.chestOriginWorld, fullBodyCurr.chestOriginWorld, t),
        leftEyeDirectionWorld: lerpDirection(fbPrev.leftEyeDirectionWorld, fullBodyCurr.leftEyeDirectionWorld, t),
        rightEyeDirectionWorld: lerpDirection(fbPrev.rightEyeDirectionWorld, fullBodyCurr.rightEyeDirectionWorld, t),
        headDirectionWorld: lerpDirection(fbPrev.headDirectionWorld, fullBodyCurr.headDirectionWorld, t),
        chestDirectionWorld: lerpDirection(fbPrev.chestDirectionWorld, fullBodyCurr.chestDirectionWorld, t)
      });
    }

    let box = currBox;
    const prevBox = snapshotPrev.dropTest ? snapshotPrev.dropTest.corners : null;
    if (currBox && prevBox && prevBox.length === currBox.length) {
      box = currBox.map((corner, i) => lerpPoint(prevBox[i], corner, t));
    }

    let pendulum = pendCurr;
    const pendPrev = snapshotPrev.pendulumTest;
    if (pendCurr && pendPrev && pendPrev.enabled) {
      pendulum = {
        parentStart: lerpPoint(pendPrev.parentStart, pendCurr.parentStart, t),
        parentEnd: lerpPoint(pendPrev.parentEnd, pendCurr.parentEnd, t),
        parentHalfThicknessMeters: pendCurr.parentHalfThicknessMeters,
        childStart: lerpPoint(pendPrev.childStart, pendCurr.childStart, t),
        childEnd: lerpPoint(pendPrev.childEnd, pendCurr.childEnd, t),
        childHalfThicknessMeters: pendCurr.childHalfThicknessMeters,
        anchorWorld: lerpPoint(pendPrev.anchorWorld, pendCurr.anchorWorld, t),
        targetTipWorld: pendCurr.targetTipWorld
      };
    }
    return {
      pose: { segments, joints },
      box: box,
      contacts: contacts.map((c) => c.position),
      forceVector: forceVector,
      pendulum: pendulum,
      singleLeg: legCurr,
      lowerBody: lowerBodyCurr,
      fullBody: fullBodyRender,
      worldModel: worldModelCurr,
      strategyPlanner: strategyCurr
    };
  }

  function currentTarget() {
    if (!latestSnapshot || !latestSnapshot.hasTarget || !latestSnapshot.target) {
      return null;
    }
    return latestSnapshot.target;
  }

  function renderFrame(nowMs) {
    if (renderer) {
      const scene = computeRenderScene(nowMs);
      renderer.setOption("floor", debugToggles.floor.checked);
      renderer.setOption("grid", debugToggles.grid.checked);
      renderer.setOption("axes", debugToggles.axes.checked);
      renderer.setOption("target", debugToggles.target.checked);
      renderer.setOption("body", debugToggles.body.checked);
      renderer.setOption("joints", debugToggles.joints.checked);
      if (debugToggles.gaze) {
        renderer.setOption("gaze", debugToggles.gaze.checked);
      }
      if (debugToggles.reachZone) {
        renderer.setOption("reachZone", debugToggles.reachZone.checked);
      }
      renderer.setOption("box", debugToggles.box.checked);
      renderer.setOption("pendulum", debugToggles.pendulum.checked);
      renderer.setOption("singleLeg", debugToggles.singleLeg.checked);
      renderer.setOption("lowerBody", debugToggles.lowerBody.checked);
      renderer.render({
        species: snapshotCurr?.species,
        pose: scene ? scene.pose : null,
        box: scene ? scene.box : null,
        contacts: scene ? scene.contacts : [],
        forceVector: scene ? scene.forceVector : null,
        pendulum: scene ? scene.pendulum : null,
        singleLeg: scene ? scene.singleLeg : null,
        lowerBody: scene ? scene.lowerBody : null,
        fullBody: scene ? scene.fullBody : null,
        worldModel: scene ? scene.worldModel : null,
        strategyPlanner: scene ? scene.strategyPlanner : null,
        target: currentTarget()
      });

      cameraInfoEl.textContent = "カメラ: " + renderer.describeCamera();
      if (stateInterpEl) {
        stateInterpEl.textContent = debugToggles.interpolation.checked
          ? "有効 (補間率 " + interpolationAlpha.toFixed(2) + ")"
          : "無効 (最新フレーム)";
      }
    }
    window.requestAnimationFrame(renderFrame);
  }

  function initRenderer() {
    try {
      renderer = new window.DebugRenderer(viewportCanvas);
    } catch (err) {
      renderErrorEl.textContent = "3Dビューを初期化できませんでした: " + String(err.message || err);
      appendLog("WebGL 初期化エラー: " + String(err.message || err));
      return;
    }

    let dragMode = null;
    let lastX = 0;
    let lastY = 0;

    viewportCanvas.addEventListener("contextmenu", (e) => e.preventDefault());
    viewportCanvas.addEventListener("mousedown", (e) => {
      dragMode = e.button === 2 || e.shiftKey ? "pan" : "orbit";
      lastX = e.clientX;
      lastY = e.clientY;
    });
    window.addEventListener("mouseup", () => {
      dragMode = null;
    });
    window.addEventListener("mousemove", (e) => {
      if (!dragMode || !renderer) {
        return;
      }
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      if (dragMode === "orbit") {
        renderer.orbitByPixels(dx, dy);
      } else {
        renderer.panByPixels(dx, dy);
      }
    });
    viewportCanvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        if (renderer) {
          renderer.zoomByWheel(e.deltaY);
        }
      },
      { passive: false }
    );
    btnResetCamera.addEventListener("click", () => {
      if (renderer) {
        renderer.resetCamera(latestSnapshot?.species);
      }
    });

    window.requestAnimationFrame(renderFrame);
  }

  function sendJsonMessage(payloadObj) {
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      appendLog("Cannot send message: WebSocket is not open");
      return;
    }
    const raw = JSON.stringify(payloadObj);
    socket.send(raw);
    appendLog("TX -> " + raw);
  }

  let hasConnectedOnce = false;
  let failedConnectAttempts = 0;
  const MAX_CONNECT_ATTEMPTS_BEFORE_FIRST_OPEN = 3;
  const BROWSER_HEARTBEAT_MESSAGE = '{"type":"heartbeat"}';
  const BROWSER_BYE_MESSAGE = '{"type":"client_bye"}';
  const BROWSER_HEARTBEAT_INTERVAL_MS = 1000;
  let heartbeatTimerId = 0;

  window.addEventListener("pagehide", function () {
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(BROWSER_BYE_MESSAGE);
    }
  });

  function showServerEnded() {
    updateConnectionUi(false);
    wsStatusEl.textContent = "終了";
    const overlay = document.getElementById("server-ended-overlay");
    if (overlay) {
      overlay.hidden = false;
    }
  }

  function translateServerMessageJa(commandType, rawMsg) {
    if (!rawMsg) return "";
    if (commandType === "set_species") {
      return rawMsg.includes("dog")
        ? "キャラクターを「🐕 犬（わんこ）」に切り替えました。"
        : "キャラクターを「🧍 人間（おじさん）」に切り替えました。";
    }
    if (commandType === "set_reach_target" && rawMsg.startsWith("Target accepted:")) {
      return "ターゲットを配置しました: " + rawMsg.replace("Target accepted:", "").trim();
    }
    if (commandType === "clear_reach_target") {
      return "ターゲットを消去しました。";
    }
    if (commandType === "reset_simulation") {
      return "初期姿勢にリセットしました。";
    }
    if (commandType === "set_paused" || commandType === "pause_simulation" || commandType === "resume_simulation") {
      return rawMsg.includes("paused") ? "シミュレーションを一時停止しました。" : "シミュレーションを再開しました。";
    }
    if (commandType === "step_simulation") {
      return "物理計算を 1/120 秒（1コマ）進めました。";
    }
    if (commandType === "set_random_demo") {
      return rawMsg.includes("Started")
        ? "ランダム連続ターゲットデモを開始しました。"
        : "ランダム連続ターゲットデモを停止しました。";
    }
    if (commandType === "setup_final_scenario") {
      return "総合シナリオ（移動ターゲット＋障害物迂回）を開始しました。";
    }
    if (commandType === "apply_lateral_push") {
      return rawMsg.includes("+Y")
        ? "横方向（＋Y）から外乱の力を加えました。"
        : "横方向（−Y）から外乱の力を加えました。";
    }
    if (commandType === "set_profile" && rawMsg.includes("Applied HumanProfile")) {
      return "体格・性格プロファイルを切り替えました。";
    }
    if (commandType === "set_task" && rawMsg.startsWith("Accepted Task Goal")) {
      return "行動条件（急ぎ度・安全重視度）つきで目標を送信しました。";
    }
    if (commandType === "update_parameters" && rawMsg.includes("updated")) {
      return "詳細パラメータを更新しました。";
    }
    if (commandType === "start_recording") return "操作の記録を開始しました。";
    if (commandType === "stop_recording") return "操作の記録を停止しました。";
    if (commandType === "replay_recording") return rawMsg.includes("Cannot") ? "まだ記録された操作がありません。" : "記録した操作を最初から再生します。";
    return rawMsg;
  }

  function connectWebSocket() {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = protocol + "//" + window.location.host + "/ws";
    socket = new WebSocket(wsUrl);

    socket.addEventListener("open", function () {
      hasConnectedOnce = true;
      failedConnectAttempts = 0;
      updateConnectionUi(true);
      appendLog("サーバーに接続しました (" + wsUrl + ")");
      window.clearInterval(heartbeatTimerId);
      heartbeatTimerId = window.setInterval(function () {
        if (socket.readyState === WebSocket.OPEN) {
          socket.send(BROWSER_HEARTBEAT_MESSAGE);
        }
      }, BROWSER_HEARTBEAT_INTERVAL_MS);
    });

    socket.addEventListener("close", function () {
      window.clearInterval(heartbeatTimerId);
      if (hasConnectedOnce || failedConnectAttempts >= MAX_CONNECT_ATTEMPTS_BEFORE_FIRST_OPEN) {
        appendLog("通信が切断されました（シミュレーター本体が終了しました）");
        showServerEnded();
        return;
      }
      failedConnectAttempts += 1;
      updateConnectionUi(false);
      appendLog("接続待機中... 1.5秒後に再試行します");
      window.setTimeout(connectWebSocket, 1500);
    });

    socket.addEventListener("message", function (event) {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === "simulation_snapshot") {
          applySnapshot(msg);
          pushSnapshotForInterpolation(msg);
        } else if (msg.type === "command_response") {
          const cmdLabel = COMMAND_TYPE_JA[msg.commandType] || msg.commandType;
          lastCommandStatusEl.textContent = msg.accepted
            ? "受付完了（" + cmdLabel + " #" + msg.requestId + "）"
            : "受付不可（" + cmdLabel + " #" + msg.requestId + "）";
          lastCommandStatusEl.className = msg.accepted
            ? "response-status accepted"
            : "response-status rejected";
          lastCommandMessageEl.textContent = translateServerMessageJa(msg.commandType, msg.message || "");
          appendLog("受信 <- [" + (msg.accepted ? "OK" : "NG") + "] " + (msg.message || ""));
          if (msg.snapshot) {
            // Command responses only update the text panels; the 3D view uses the timed stream
            // so interpolation timing is never disturbed by out-of-cadence snapshots.
            applySnapshot(msg.snapshot);
          }
        }
      } catch (err) {
        appendLog("サーバーメッセージの解析エラー: " + String(err));
      }
    });
  }

  speciesSelect.addEventListener("change", function () {
    sendJsonMessage({ type: "set_species", species: speciesSelect.value, requestId: nextRequestId++ });
  });

  const dogMode = () => latestSnapshot?.species === "dog";
  function gaitNameForDog(gait) {
    return gait === "Run" ? "襲歩［ギャロップ］" : gait === "Jog" ? "速歩［トロット］" : "常歩［ウォーク］";
  }
  function dogMorphHeights() {
    const fb = latestSnapshot?.fullBodyStand;
    const sh = Number(fb?.shoulderHeightMeters ?? 0.45);
    const maxR = Number(fb?.maxReachHeightMeters ?? 1.18);
    const lowZ = Math.round(Math.max(0.10, Math.min(0.28, 0.44 * sh)) * 100) / 100;
    const midZ = Math.round(Math.max(0.24, Math.min(0.72, 1.18 * sh)) * 100) / 100;
    const highZ = Math.round(Math.max(midZ + 0.05, maxR * 0.82) * 100) / 100;
    return { lowZ, midZ, highZ };
  }
  function presetTarget(x, y, humanZ, dogTier) {
    let z = humanZ;
    if (dogMode()) {
      const h = dogMorphHeights();
      z = dogTier === "low" ? h.lowZ : dogTier === "high" ? h.highZ : h.midZ;
    }
    inputX.value = x.toFixed(2);
    inputY.value = y.toFixed(2);
    inputZ.value = z.toFixed(2);
    return { x, y, z };
  }

  btnSetTarget.addEventListener("click", function () {
    const reqId = nextRequestId++;
    sendJsonMessage({
      type: "set_reach_target",
      requestId: reqId,
      target: {
        x: parseFloat(inputX.value),
        y: parseFloat(inputY.value),
        z: parseFloat(inputZ.value)
      }
    });
  });

  if (btnPhase8Preset) {
    btnPhase8Preset.addEventListener("click", function () {
      sendJsonMessage({
        type: "set_reach_target",
        requestId: nextRequestId++,
        target: presetTarget(2.0, 0.4, 1.2, "mid")
      });
    });
  }

  if (btnLowPreset) {
    btnLowPreset.addEventListener("click", function () {
      sendJsonMessage({
        type: "set_reach_target",
        requestId: nextRequestId++,
        target: presetTarget(1.35, 0.25, 0.45, "low")
      });
    });
  }

  if (btnRearPreset) {
    btnRearPreset.addEventListener("click", function () {
      sendJsonMessage({
        type: "set_reach_target",
        requestId: nextRequestId++,
        target: presetTarget(-1.50, -0.30, 1.15, "mid")
      });
    });
  }

  if (btnReachPreset) {
    btnReachPreset.addEventListener("click", function () {
      const dx = dogMode() ? Math.max(0.55, Number(latestSnapshot?.fullBodyStand?.bodyLengthMeters ?? 0.85) * 0.72) : 0.50;
      sendJsonMessage({
        type: "set_reach_target",
        requestId: nextRequestId++,
        target: presetTarget(Math.round(dx * 100) / 100, 0.24, 1.15, "mid")
      });
    });
  }

  if (btnJogPreset) {
    btnJogPreset.addEventListener("click", function () {
      const position = presetTarget(3.60, 0.30, 1.20, "mid");
      if (inputTaskUrgency) inputTaskUrgency.value = "0.75";
      if (inputTaskSafety) inputTaskSafety.value = "0.62";
      sendJsonMessage({
        type: "set_task",
        requestId: nextRequestId++,
        goal: {
          action: "grasp",
          effector: "right_hand",
          targetId: 100,
          position
        },
        conditions: {
          urgency: 0.75,
          safetyPriority: 0.62,
          energyPriority: 0.38,
          preferredHand: "right",
          allowRunning: true,
          allowJumping: true,
          avoidContact: true
        }
      });
    });
  }

  if (btnRunPreset) {
    btnRunPreset.addEventListener("click", function () {
      const position = presetTarget(4.80, -0.30, 1.20, "high");
      if (inputTaskUrgency) inputTaskUrgency.value = "1.00";
      if (inputTaskSafety) inputTaskSafety.value = "0.20";
      sendJsonMessage({
        type: "set_task",
        requestId: nextRequestId++,
        goal: {
          action: "grasp",
          effector: "right_hand",
          targetId: 100,
          position
        },
        conditions: {
          urgency: 1.0,
          safetyPriority: 0.20,
          energyPriority: 0.05,
          preferredHand: "right",
          allowRunning: true,
          allowJumping: true,
          avoidContact: true
        }
      });
    });
  }

  btnClearTarget.addEventListener("click", function () {
    sendJsonMessage({
      type: "clear_reach_target",
      requestId: nextRequestId++
    });
  });

  btnPause.addEventListener("click", function () {
    const currentlyPaused = latestSnapshot ? Boolean(latestSnapshot.paused) : false;
    sendJsonMessage({
      type: "set_paused",
      requestId: nextRequestId++,
      paused: !currentlyPaused
    });
  });

  btnStep.addEventListener("click", function () {
    sendJsonMessage({
      type: "step_simulation",
      requestId: nextRequestId++
    });
  });

  btnReset.addEventListener("click", function () {
    sendJsonMessage({
      type: "reset_simulation",
      requestId: nextRequestId++
    });
  });

  if (btnApplyTorque) {
    btnApplyTorque.addEventListener("click", function () {
      sendJsonMessage({
        type: "apply_off_center_force",
        requestId: nextRequestId++
      });
    });
  }

  function sendPendulumTarget(angleDeg, motorEnabled) {
    if (inputPendulumDeg) {
      inputPendulumDeg.value = String(angleDeg);
    }
    sendJsonMessage({
      type: "set_pendulum_target",
      requestId: nextRequestId++,
      targetAngleDegrees: Number(angleDeg),
      motorEnabled: Boolean(motorEnabled)
    });
  }

  if (btnPendulumApply) {
    btnPendulumApply.addEventListener("click", function () {
      sendPendulumTarget(parseFloat(inputPendulumDeg.value), true);
    });
  }
  if (btnPendulum30) {
    btnPendulum30.addEventListener("click", function () {
      sendPendulumTarget(30, true);
    });
  }
  if (btnPendulumNeg45) {
    btnPendulumNeg45.addEventListener("click", function () {
      sendPendulumTarget(-45, true);
    });
  }
  if (btnPendulumFree) {
    btnPendulumFree.addEventListener("click", function () {
      sendPendulumTarget(parseFloat(inputPendulumDeg.value || "0"), false);
    });
  }

  function sendLegTargets(hipDeg, kneeDeg, ankleDeg) {
    sendJsonMessage({
      type: "set_leg_targets",
      requestId: nextRequestId++,
      hipDegrees: hipDeg,
      kneeDegrees: kneeDeg,
      ankleDegrees: ankleDeg
    });
  }

  if (btnLegStance) {
    btnLegStance.addEventListener("click", function () {
      sendLegTargets(0, 0, 0);
    });
  }
  if (btnLegLift) {
    btnLegLift.addEventListener("click", function () {
      sendLegTargets(-25, 50, -15);
    });
  }
  if (btnLegPress) {
    btnLegPress.addEventListener("click", function () {
      sendLegTargets(0, 0, 10);
    });
  }

  function sendLowerBodyMode(modeStr) {
    sendJsonMessage({
      type: "set_lower_body_mode",
      requestId: nextRequestId++,
      mode: modeStr
    });
  }

  if (btnLbSymmetric) {
    btnLbSymmetric.addEventListener("click", function () {
      sendLowerBodyMode("symmetric");
    });
  }
  if (btnLbLeft) {
    btnLbLeft.addEventListener("click", function () {
      sendLowerBodyMode("shift_left");
    });
  }
  if (btnLbRight) {
    btnLbRight.addEventListener("click", function () {
      sendLowerBodyMode("shift_right");
    });
  }
  if (btnLbLiftRight) {
    btnLbLiftRight.addEventListener("click", function () {
      sendLowerBodyMode("lift_right");
    });
  }

  function sendLateralPush(dirY) {
    sendJsonMessage({
      type: "apply_lateral_push",
      requestId: nextRequestId++,
      directionY: dirY
    });
  }

  if (btnFbPushRight) {
    btnFbPushRight.addEventListener("click", function () {
      sendLateralPush(1.0);
    });
  }
  if (btnFbPushLeft) {
    btnFbPushLeft.addEventListener("click", function () {
      sendLateralPush(-1.0);
    });
  }

  function sendSingleStep(footStr) {
    sendJsonMessage({
      type: "trigger_single_step",
      requestId: nextRequestId++,
      foot: footStr,
      stepLengthMeters: 0.28
    });
  }

  if (btnStepRight) {
    btnStepRight.addEventListener("click", function () {
      sendSingleStep("right");
    });
  }
  if (btnStepLeft) {
    btnStepLeft.addEventListener("click", function () {
      sendSingleStep("left");
    });
  }
  if (btnWalkStanding) {
    btnWalkStanding.addEventListener("click", function () {
      sendJsonMessage({
        type: "walk_to_standing_target",
        requestId: nextRequestId++,
        x: 1.45,
        y: 0.20
      });
    });
  }
  if (btnApplyProfile && selectHumanProfile) {
    function sendSelectedProfile() {
      const preset = selectHumanProfile.value;
      if (preset === "ExtremelyImpatient") {
        if (inputTaskUrgency) inputTaskUrgency.value = "1.00";
        if (inputTaskSafety) inputTaskSafety.value = "0.15";
        if (inputParamApproach) inputParamApproach.value = "0.62";
      } else if (preset === "ExtremelyLaidBack") {
        if (inputTaskUrgency) inputTaskUrgency.value = "0.05";
        if (inputTaskSafety) inputTaskSafety.value = "0.98";
        if (inputParamApproach) inputParamApproach.value = "0.16";
      } else {
        if (inputTaskUrgency) inputTaskUrgency.value = "0.75";
        if (inputTaskSafety) inputTaskSafety.value = "0.90";
        if (inputParamApproach) inputParamApproach.value = "0.35";
      }
      sendJsonMessage({
        type: "set_profile",
        requestId: nextRequestId++,
        preset: preset
      });
    }
    btnApplyProfile.addEventListener("click", sendSelectedProfile);
    selectHumanProfile.addEventListener("change", sendSelectedProfile);
  }
  if (btnSendTask) {
    btnSendTask.addEventListener("click", function () {
      sendJsonMessage({
        type: "set_task",
        requestId: nextRequestId++,
        goal: {
          action: "grasp",
          effector: "right_hand",
          targetId: 100,
          position: {
            x: parseFloat(inputX.value),
            y: parseFloat(inputY.value),
            z: parseFloat(inputZ.value)
          }
        },
        conditions: {
          urgency: parseFloat(inputTaskUrgency.value || "0.75"),
          safetyPriority: parseFloat(inputTaskSafety.value || "0.90"),
          energyPriority: 0.4,
          preferredHand: "right",
          allowRunning: true,
          allowJumping: true,
          avoidContact: true
        }
      });
    });
  }
  if (btnRandomDemo) {
    btnRandomDemo.addEventListener("click", function () {
      const currentlyActive = Boolean(
        latestSnapshot && latestSnapshot.randomDemo && latestSnapshot.randomDemo.active
      );
      sendJsonMessage({
        type: "set_random_demo",
        requestId: nextRequestId++,
        enabled: !currentlyActive
      });
    });
  }
  if (btnFinalScenario) {
    btnFinalScenario.addEventListener("click", function () {
      sendJsonMessage({
        type: "setup_final_scenario",
        requestId: nextRequestId++
      });
    });
  }
  if (btnApplyParams) {
    btnApplyParams.addEventListener("click", function () {
      sendJsonMessage({
        type: "update_parameters",
        requestId: nextRequestId++,
        handApproachSpeedMetersPerSecond: parseFloat(inputParamApproach.value),
        stepLengthMeters: parseFloat(inputParamStepLen.value),
        reachTimeoutSeconds: parseFloat(inputParamTimeout.value)
      });
    });
  }
  if (btnRecStart) {
    btnRecStart.addEventListener("click", function () {
      sendJsonMessage({
        type: "start_recording",
        requestId: nextRequestId++
      });
    });
  }
  if (btnRecStop) {
    btnRecStop.addEventListener("click", function () {
      sendJsonMessage({
        type: "stop_recording",
        requestId: nextRequestId++
      });
    });
  }
  if (btnRecReplay) {
    btnRecReplay.addEventListener("click", function () {
      sendJsonMessage({
        type: "replay_recording",
        requestId: nextRequestId++
      });
    });
  }

  if (btnTestOutOfRange) {
    btnTestOutOfRange.addEventListener("click", function () {
      sendJsonMessage({
        type: "set_reach_target",
        requestId: nextRequestId++,
        target: { x: 999.0, y: 0.4, z: 1.2 }
      });
    });
  }

  if (btnTestInvalidJson) {
    btnTestInvalidJson.addEventListener("click", function () {
      if (socket && socket.readyState === WebSocket.OPEN) {
        const invalidRaw = '{"type":"set_reach_target","requestId":999,"target":{"x":"NaN","y":0.4,"z":1.2}}';
        socket.send(invalidRaw);
        appendLog("TX -> " + invalidRaw);
      }
    });
  }

  connectWebSocket();
  initRenderer();
})();
