#include "sim/simulation_controller.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace human_sim {

namespace {

bool extractFiniteCoordinate(
    const JsonValue& targetObj,
    std::string_view fieldName,
    double& outValueMeters,
    std::string& outReason) {
    const JsonValue* fieldVal = targetObj.find(fieldName);
    if (fieldVal == nullptr) {
        outReason = "Missing required coordinate field '" + std::string(fieldName) + "'";
        return false;
    }
    if (!fieldVal->isNumber()) {
        outReason = "Coordinate field '" + std::string(fieldName) + "' must be a finite number";
        return false;
    }
    const double val = fieldVal->asNumber();
    if (!std::isfinite(val)) {
        outReason = "Coordinate field '" + std::string(fieldName) + "' is NaN or Infinity";
        return false;
    }
    outValueMeters = val;
    return true;
}

} // namespace

std::string_view reachStateToString(ReachState state) noexcept {
    switch (state) {
        case ReachState::Idle:
            return "Idle";
        case ReachState::AcquireTarget:
            return "AcquireTarget";
        case ReachState::LookAtTarget:
            return "LookAtTarget";
        case ReachState::TurnHead:
            return "TurnHead";
        case ReachState::TurnTorso:
            return "TurnTorso";
        case ReachState::EvaluateReachability:
            return "EvaluateReachability";
        case ReachState::PrepareToWalk:
            return "PrepareToWalk";
        case ReachState::Walking:
            return "Walking";
        case ReachState::Decelerating:
            return "Decelerating";
        case ReachState::Stabilizing:
            return "Stabilizing";
        case ReachState::ExtendRightArm:
            return "ExtendRightArm";
        case ReachState::ApproachTarget:
            return "ApproachTarget";
        case ReachState::CloseHand:
            return "CloseHand";
        case ReachState::Holding:
            return "Holding";
        case ReachState::Failed:
            return "Failed";
    }
    return "Unknown";
}

SimulationController::SimulationController(const SimulatorConfig& config, Logger& logger)
    : config_(config),
      logger_(logger),
      fixedStepSeconds_(1.0 / config.simulation.physicsFrequencyHz),
      snapshotIntervalSeconds_(1.0 / config.simulation.snapshotFrequencyHz),
      paused_(config.simulation.startPaused),
      bodyPose_(buildUprightBodyPose(config.body)),
      dropTest_(config, logger),
      pendulumTest_(config, logger),
      singleLegTest_(config, logger),
      lowerBodyTest_(config, logger),
      fullBodyStand_(config, logger),
      dogQuadruped_(config, logger) {
    reset();
}

void SimulationController::reset() {
    accumulatorSeconds_ = 0.0;
    snapshotAccumulatorSeconds_ = 0.0;
    stepCount_ = 0;
    simulationTimeSeconds_ = 0.0;
    paused_ = config_.simulation.startPaused;
    snapshotDue_ = false;

    hasTarget_ = false;
    targetMeters_ = TargetPositionMeters{
        config_.validation.defaultTargetXMeters,
        config_.validation.defaultTargetYMeters,
        config_.validation.defaultTargetZMeters};
    reachState_ = ReachState::Idle;
    hasNumericalError_ = false;
    numericalErrorDetail_.clear();
    dropTest_.reset();
    pendulumTest_.reset();
    singleLegTest_.reset();
    lowerBodyTest_.reset();
    withCharacter([&](auto& character) {
        character.reset();
        bodyPose_ = character.buildCurrentBodyPose();
    });
    perfStats_ = StepPerformanceStats{};

    currentTask_ = agent::TaskSpecification{};
    targetVelocityMetersPerSecond_ = math::Vec3{};
    obstacles_.clear();
    worldModel_.reset();
    strategyPlanner_.reset();
    currentWaypointIndex_ = 0;
    randomDemoActive_ = false;
    randomDemoHoldDwellSeconds_ = 0.0;
    randomDemoReachedCount_ = 0;
    randomDemoGaveUpCount_ = 0;

    syncEnvironmentCollidersToCharacter();

    logger_.info("SimulationController", "Simulation state reset to initial conditions");
}

void SimulationController::setTaskSpecification(const agent::TaskSpecification& task) {
    randomDemoActive_ = false;
    randomDemoHoldDwellSeconds_ = 0.0;
    currentTask_ = task;
    currentTask_.active = true;
    targetMeters_ = TargetPositionMeters{
        task.goal.initialTargetPositionMeters.x,
        task.goal.initialTargetPositionMeters.y,
        task.goal.initialTargetPositionMeters.z};
    targetVelocityMetersPerSecond_ = task.goal.targetVelocityMetersPerSecond;
    hasTarget_ = true;
    reachState_ = ReachState::LookAtTarget;
    currentWaypointIndex_ = 0;
    worldModel_.reset();
    strategyPlanner_.reset();
    withCharacter([&](auto& c) { c.setLookTarget(task.goal.initialTargetPositionMeters); });
}

void SimulationController::setMovingTargetVelocity(const math::Vec3& velocityMetersPerSecond) noexcept {
    if (!math::isFinite(velocityMetersPerSecond)) {
        return;
    }
    targetVelocityMetersPerSecond_ = velocityMetersPerSecond;
    currentTask_.goal.targetVelocityMetersPerSecond = velocityMetersPerSecond;
}

void SimulationController::addOrUpdateObstacle(const agent::EnvironmentObstacle& obstacle) {
    for (auto& existing : obstacles_) {
        if (existing.obstacleId == obstacle.obstacleId) {
            existing = obstacle;
            return;
        }
    }
    obstacles_.push_back(obstacle);
    syncEnvironmentCollidersToCharacter();
}

void SimulationController::clearObstacles() noexcept {
    obstacles_.clear();
    syncEnvironmentCollidersToCharacter();
}

void SimulationController::triggerExecutionFailureAndRecover(std::string_view reason) {
    strategyPlanner_.notifyExecutionFailure(reason, simulationTimeSeconds_);
    currentWaypointIndex_ = 0;
    // Return to safe posture and re-initiate planning without teleporting
    withCharacter([&](auto& c) {
        c.setLookTarget({targetMeters_.xMeters, targetMeters_.yMeters, targetMeters_.zMeters});
    });
    reachState_ = ReachState::Stabilizing;
    logger_.warning("SimulationController", "Execution failure recovery triggered: " + std::string(reason));
}

bool SimulationController::applyHumanProfilePreset(
    std::string_view presetName,
    std::string& outError) {
    if (isDog() && DogQuadrupedScenario::makePresetDogProfile(presetName).has_value()) {
        return applyDogProfilePreset(presetName, outError);
    }
    const auto profOpt = agent::makePresetHumanProfile(presetName, config_);
    if (!profOpt.has_value()) {
        outError = "Unknown HumanProfile preset: " + std::string(presetName);
        return false;
    }
    return applyCustomHumanProfile(*profOpt, outError);
}

bool SimulationController::applyDogProfilePreset(
    std::string_view presetName,
    std::string& outError) {
    const bool keepRandomDemo = randomDemoActive_;
    const std::uint64_t savedReached = randomDemoReachedCount_;
    const std::uint64_t savedGaveUp = randomDemoGaveUpCount_;
    const std::uint32_t savedRng = randomDemoRngState_;

    if (!dogQuadruped_.setDogProfilePreset(presetName, outError)) {
        return false;
    }
    reset();
    if (keepRandomDemo) {
        randomDemoActive_ = true;
        randomDemoReachedCount_ = savedReached;
        randomDemoGaveUpCount_ = savedGaveUp;
        randomDemoRngState_ = savedRng;
        spawnNextRandomDemoTarget();
    }
    logger_.info(
        "SimulationController",
        "Applied DogProfile '" + dogQuadruped_.dogProfile().profileName + "' (mass=" +
            std::to_string(dogQuadruped_.centerOfMass().totalMassKg) + " kg, shoulderHeight=" +
            std::to_string(dogQuadruped_.shoulderHeightMeters()) + " m, bodyLength=" +
            std::to_string(dogQuadruped_.bodyLengthMeters()) + " m)");
    return true;
}

bool SimulationController::applyCustomHumanProfile(
    const agent::HumanProfile& profile,
    std::string& outError) {
    const bool keepRandomDemo = randomDemoActive_;
    const std::uint64_t savedReached = randomDemoReachedCount_;
    const std::uint64_t savedGaveUp = randomDemoGaveUpCount_;
    const std::uint32_t savedRng = randomDemoRngState_;

    if (!withCharacter([&](auto& c) { return c.setHumanProfile(profile, outError); })) {
        return false;
    }
    reset();
    if (keepRandomDemo) {
        randomDemoActive_ = true;
        randomDemoReachedCount_ = savedReached;
        randomDemoGaveUpCount_ = savedGaveUp;
        randomDemoRngState_ = savedRng;
        spawnNextRandomDemoTarget();
    }
    logger_.info(
        "SimulationController",
        "Applied HumanProfile '" + profile.profileName + "' (mass=" +
            std::to_string(profile.morphology.totalMassKg()) + " kg, height=" +
            std::to_string(profile.morphology.totalHeightMeters()) + " m)");
    return true;
}

void SimulationController::setRandomTargetDemoEnabled(
    bool enabled,
    std::optional<std::uint32_t> optionalSeed) {
    if (!enabled) {
        randomDemoActive_ = false;
        randomDemoHoldDwellSeconds_ = 0.0;
        logger_.info("SimulationController", "Stopped Continuous Random Target Demo");
        return;
    }

    randomDemoActive_ = true;
    randomDemoHoldDwellSeconds_ = 0.0;
    randomDemoReachedCount_ = 0;
    randomDemoGaveUpCount_ = 0;
    if (optionalSeed.has_value()) {
        randomDemoRngState_ = *optionalSeed;
    } else {
        randomDemoRngState_ ^=
            static_cast<std::uint32_t>((stepCount_ + 1U) * 2654435761ULL) + 0x85EBCA6BU;
    }
    if (paused_) {
        setPaused(false);
    }
    spawnNextRandomDemoTarget();
    logger_.info("SimulationController", "Started Continuous Random Target Demo");
}

void SimulationController::spawnNextRandomDemoTarget() {
    auto nextRand01 = [&]() noexcept -> double {
        randomDemoRngState_ += 0x6D2B79F5U;
        std::uint32_t t = (randomDemoRngState_ ^ (randomDemoRngState_ >> 15U)) * (1U | randomDemoRngState_);
        t = (t + ((t ^ (t >> 7U)) * (61U | t))) ^ t;
        return static_cast<double>(t ^ (t >> 14U)) / 4294967296.0;
    };
    auto round2 = [](double v) noexcept -> double {
        return std::round(v * 100.0) / 100.0;
    };

    const math::Vec3 handPos = withCharacter([](const auto& c) { return c.rightHandTipPositionWorld(); });
    const math::Vec3 prevTarget{
        targetMeters_.xMeters, targetMeters_.yMeters, targetMeters_.zMeters};

    double tx = 1.20;
    double ty = 0.30;
    double tz = 1.15;
    for (int attempt = 0; attempt < 16; ++attempt) {
        tx = round2(-2.00 + nextRand01() * 4.00);
        ty = round2(-2.00 + nextRand01() * 4.00);
        if (isDog()) {
            const double minZ = std::max(0.08, 0.14 * dogQuadruped_.legLengthScale());
            const double spanZ = std::max(0.35, (dogQuadruped_.maxReachHeightMeters() + 0.05) - minZ);
            tz = round2(minZ + nextRand01() * spanZ);
        } else {
            tz = round2(.28 + nextRand01() * 1.92);
        }
        const math::Vec3 cand{tx, ty, tz};
        if (math::length(cand - handPos) >= 0.65 &&
            (!hasTarget_ || math::length(cand - prevTarget) >= 0.65)) {
            break;
        }
    }
    (void)setReachTargetInternal(lastRequestId_, tx, ty, tz);
    // In Random Target Demo, adapt urgency naturally with travel distance and the active HumanProfile's paceScale!
    const auto position = withCharacter([](const auto& c) { return c.pelvisPositionWorld(); });
    const double horizTravel = std::hypot(tx - position.x, ty - position.y);
    const double paceScale = humanProfile().behavior.paceScale;
    if (paceScale > 1.20) {
        currentTask_.conditions.urgency = 0.98;
        currentTask_.conditions.safetyPriority = 0.15;
        currentTask_.conditions.energyPriority = 0.05;
        currentTask_.conditions.allowRunning = true;
    } else if (paceScale < 0.75) {
        currentTask_.conditions.urgency = 0.04;
        currentTask_.conditions.safetyPriority = 0.96;
        currentTask_.conditions.energyPriority = 0.96;
        currentTask_.conditions.allowRunning = false;
    } else if (horizTravel > 3.05) {
        currentTask_.conditions.urgency = 0.94;
        currentTask_.conditions.safetyPriority = 0.35;
        currentTask_.conditions.energyPriority = 0.15;
    } else if (horizTravel > 2.15) {
        currentTask_.conditions.urgency = 0.74;
        currentTask_.conditions.safetyPriority = 0.62;
        currentTask_.conditions.energyPriority = 0.38;
    } else {
        currentTask_.conditions.urgency = 0.40;
        currentTask_.conditions.safetyPriority = 0.85;
        currentTask_.conditions.energyPriority = 0.55;
    }
}

void SimulationController::startRecordingCommands() noexcept {
    isReplaying_ = false;
    isRecording_ = true;
    recordedCommands_.clear();
    recordedSpecies_ = species_;
    logger_.info("SimulationController", "Started deterministic command recording");
}

void SimulationController::stopRecordingCommands() noexcept {
    isRecording_ = false;
    logger_.info(
        "SimulationController",
        "Stopped command recording (" + std::to_string(recordedCommands_.size()) + " command(s) recorded)");
}

void SimulationController::startReplayingCommands() {
    isRecording_ = false;
    species_ = recordedSpecies_;
    reset();
    isReplaying_ = true;
    replayCursor_ = 0;
    // Replay any commands recorded at step 0 immediately after reset
    while (isReplaying_ && replayCursor_ < recordedCommands_.size() &&
           recordedCommands_[replayCursor_].stepAtCommand == 0) {
        const std::string cmd = recordedCommands_[replayCursor_].rawJsonMessage;
        ++replayCursor_;
        (void)handleClientMessageJson(cmd);
    }
    if (replayCursor_ >= recordedCommands_.size()) {
        isReplaying_ = false;
    }
    logger_.info("SimulationController", "Started deterministic command replay");
}

void SimulationController::setPaused(bool paused) {
    if (paused_ != paused) {
        paused_ = paused;
        logger_.info(
            "SimulationController",
            paused_ ? "Simulation paused" : "Simulation resumed");
    }
}

std::uint64_t SimulationController::advanceWallClock(double elapsedWallSeconds) {
    if (!std::isfinite(elapsedWallSeconds) || elapsedWallSeconds < 0.0) {
        logger_.logNumericalAnomaly(
            "SimulationController",
            "elapsedWallSeconds",
            simulationTimeSeconds_,
            "Non-finite or negative wall-clock delta received");
        return 0;
    }

    const double clampedWallSeconds =
        elapsedWallSeconds > config_.simulation.maxFrameDeltaSeconds
            ? config_.simulation.maxFrameDeltaSeconds
            : elapsedWallSeconds;

    // Snapshot cadence is driven purely by wall-clock time, independent of physics steps or pause.
    snapshotAccumulatorSeconds_ += clampedWallSeconds;
    if (snapshotAccumulatorSeconds_ >= snapshotIntervalSeconds_) {
        snapshotDue_ = true;
        snapshotAccumulatorSeconds_ = std::fmod(snapshotAccumulatorSeconds_, snapshotIntervalSeconds_);
    }

    if (paused_ || hasNumericalError_) {
        return 0;
    }

    accumulatorSeconds_ += clampedWallSeconds;
    std::uint64_t executedSteps = 0;
    while (accumulatorSeconds_ >= fixedStepSeconds_) {
        accumulatorSeconds_ -= fixedStepSeconds_;
        if (!stepOnce()) {
            break;
        }
        ++executedSteps;
    }
    return executedSteps;
}

bool SimulationController::stepOnce() {
    if (hasNumericalError_) {
        return false;
    }

    const auto stepStartClock = std::chrono::steady_clock::now();

    ++stepCount_;
    simulationTimeSeconds_ = static_cast<double>(stepCount_) * fixedStepSeconds_;

    // 1. Advance dynamic environment objects (moving target & dynamic obstacles)
    if (hasTarget_ && !withCharacter([](const auto& c) { return c.isHoldingTarget(); })) {
        targetMeters_.xMeters += targetVelocityMetersPerSecond_.x * fixedStepSeconds_;
        targetMeters_.yMeters += targetVelocityMetersPerSecond_.y * fixedStepSeconds_;
        targetMeters_.zMeters += targetVelocityMetersPerSecond_.z * fixedStepSeconds_;
    }
    for (auto& obs : obstacles_) {
        if (obs.isDynamic) {
            obs.positionMeters += obs.linearVelocityMetersPerSecond * fixedStepSeconds_;
        }
    }
    syncEnvironmentCollidersToCharacter();

    // 2. Hierarchical Cognitive Pipeline:
    //    EnvironmentGroundTruth -> PerceptionSnapshot (FOV & occlusion) -> WorldModel -> StrategyPlanner
    //    Time hierarchy: Perception & Motion Prediction at 60 Hz (every 2 steps), Strategy Planning at 10 Hz (every 12 steps)
    withCharacter([&](auto& character) {
    if (stepCount_ % 2 == 1 || stepCount_ == 1) {
        agent::EnvironmentGroundTruth gt{};
        gt.simulationTimeSeconds = simulationTimeSeconds_;
        gt.pelvisPositionMeters = character.pelvisPositionWorld();
        gt.pelvisVelocityMetersPerSecond = character.pelvisVelocityWorld();
        gt.comPositionMeters = character.centerOfMass().positionMeters;
        gt.comVelocityMetersPerSecond = character.centerOfMass().velocityMetersPerSecond;
        gt.rightShoulderPositionMeters = character.rightShoulderPositionWorld();
        gt.rightHandPositionMeters = character.rightHandTipPositionWorld();
        gt.leftEyePositionMeters = character.leftEyeOriginWorld();
        gt.rightEyePositionMeters = character.rightEyeOriginWorld();
        gt.gazeDirectionUnitWorld = character.gazeDirectionUnitWorld();
        gt.headDirectionUnitWorld = character.headDirectionWorld();
        gt.stabilityMarginMeters = character.supportPolygon().stabilityMarginMeters;
        gt.comInsideSupport = character.supportPolygon().isComInsideSupport;
        gt.leftFootGrounded = character.supportPolygon().leftContactCount >= 2;
        gt.rightFootGrounded = character.supportPolygon().rightContactCount >= 2;
        gt.hasTarget = hasTarget_;
        gt.targetPositionMeters =
            math::Vec3{targetMeters_.xMeters, targetMeters_.yMeters, targetMeters_.zMeters};
        gt.targetVelocityMetersPerSecond = targetVelocityMetersPerSecond_;
        gt.obstacles = obstacles_;

        const agent::PerceptionSnapshot perception = worldModel_.observe(gt);
        worldModel_.updateFromPerception(perception, currentTask_);

        if (hasTarget_ && (stepCount_ % 12 == 1 || strategyPlanner_.replanCount() == 0)) {
            strategyPlanner_.updatePlan(
                worldModel_,
                simulationTimeSeconds_,
                character.maximumReachRadiusMeters(),
                &character.humanProfile(),
                &character.capabilityFeedback());
        }

        // Feed predicted intercept point & active navigation waypoint into Whole-Body Controller
        if (isDog() && hasTarget_) {
            const auto& cond = currentTask_.conditions;
            const auto& strat = strategyPlanner_.activeStrategy();
            const bool targetIsMoving = math::length(targetVelocityMetersPerSecond_) > 1e-3;
            math::Vec3 reachGoalPt = gt.targetPositionMeters;
            if (targetIsMoving && worldModel_.targetEstimate().hasEstimate) {
                const double distToActual =
                    math::length(gt.targetPositionMeters - character.rightShoulderPositionWorld());
                if (distToActual > character.maximumReachRadiusMeters() * 1.15 &&
                    math::length(strat.interceptPointWorldMeters) > 1e-6) {
                    reachGoalPt = strat.interceptPointWorldMeters;
                    reachGoalPt.z = std::clamp(reachGoalPt.z, 0.05, dogQuadruped_.maxReachHeightMeters());
                }
            }

            const math::Vec3* activeWaypointPtr = nullptr;
            if (!obstacles_.empty() && worldModel_.targetEstimate().hasEstimate &&
                strat.navigationWaypointsFloorMeters.size() > 1) {
                if (currentWaypointIndex_ >= strat.navigationWaypointsFloorMeters.size()) {
                    currentWaypointIndex_ = strat.navigationWaypointsFloorMeters.size() - 1;
                }
                const math::Vec3& wp = strat.navigationWaypointsFloorMeters[currentWaypointIndex_];
                const double distToWp = std::hypot(
                    gt.comPositionMeters.x - wp.x,
                    gt.comPositionMeters.y - wp.y);
                if (distToWp < 0.24 &&
                    currentWaypointIndex_ + 1 < strat.navigationWaypointsFloorMeters.size()) {
                    ++currentWaypointIndex_;
                }
                if (currentWaypointIndex_ + 1 < strat.navigationWaypointsFloorMeters.size()) {
                    activeWaypointPtr = &strat.navigationWaypointsFloorMeters[currentWaypointIndex_];
                }
            }

            const double distance = std::hypot(reachGoalPt.x - gt.comPositionMeters.x,
                                               reachGoalPt.y - gt.comPositionMeters.y);
            const bool detouring = (activeWaypointPtr != nullptr);
            const auto gait = !cond.allowRunning ? LocomotionGait::Walk :
                (!detouring && (cond.urgency >= .90 || strat.kind == agent::StrategyKind::RunDirectAndReach) && distance > 1.0)
                    ? LocomotionGait::Run :
                ((cond.urgency >= .65 || strat.kind == agent::StrategyKind::JogDirectAndReach) && distance > .75)
                    ? LocomotionGait::Jog : LocomotionGait::Walk;
            const double speed = gait == LocomotionGait::Run ? 1.68 : gait == LocomotionGait::Jog ? 1.15 : .68;
            const double dogFroudeScale =
                std::sqrt(dogQuadruped_.legLengthScale()) * dogQuadruped_.dogProfile().agilitySpeedScale *
                dogQuadruped_.dogProfile().paceScale;
            const double arcZ = worldModel_.targetEstimate().hasEstimate ? strat.handArcClearanceZMeters : 0.0;
            character.updateActiveTargetCoordinate(reachGoalPt, activeWaypointPtr, 1.0, arcZ, 1.0,
                speed * dogFroudeScale, gait);
        } else if (hasTarget_ && worldModel_.targetEstimate().hasEstimate) {
            const auto& strat = strategyPlanner_.activeStrategy();
            const math::Vec3 actualTargetPos{
                targetMeters_.xMeters, targetMeters_.yMeters, targetMeters_.zMeters};
            const double distToActual =
                math::length(actualTargetPos - fullBodyStand_.rightShoulderPositionWorld());
            const math::Vec3 reachGoalPt =
                (distToActual <= fullBodyStand_.maximumReachRadiusMeters() * 1.05)
                    ? worldModel_.targetEstimate().estimatedPositionMeters
                    : (math::length(strat.interceptPointWorldMeters) > 1e-6
                           ? strat.interceptPointWorldMeters
                           : worldModel_.targetEstimate().estimatedPositionMeters);

            const math::Vec3* activeWaypointPtr = nullptr;
            // Only overwrite the standing target when there are multi-segment obstacle-detour waypoints
            // or the target itself is moving; for a stationary unobstructed target, keep the locked
            // StandingTarget so the character does not circle around it after arriving!
            const bool targetIsMoving = math::length(targetVelocityMetersPerSecond_) > 1e-3;
            const bool hasMultiStepDetour = strat.navigationWaypointsFloorMeters.size() > 1;
            if (!strat.navigationWaypointsFloorMeters.empty() &&
                (hasMultiStepDetour || targetIsMoving)) {
                if (currentWaypointIndex_ >= strat.navigationWaypointsFloorMeters.size()) {
                    currentWaypointIndex_ = strat.navigationWaypointsFloorMeters.size() - 1;
                }
                const math::Vec3& wp = strat.navigationWaypointsFloorMeters[currentWaypointIndex_];
                const double distToWp = std::hypot(
                    fullBodyStand_.pelvisPositionWorld().x - wp.x,
                    fullBodyStand_.pelvisPositionWorld().y - wp.y);
                if (distToWp < 0.22 &&
                    currentWaypointIndex_ + 1 < strat.navigationWaypointsFloorMeters.size()) {
                    ++currentWaypointIndex_;
                }
                activeWaypointPtr = &strat.navigationWaypointsFloorMeters[currentWaypointIndex_];
            }

            LocomotionGait reqGait = LocomotionGait::Walk;
            if (strat.kind == agent::StrategyKind::RunDirectAndReach) {
                reqGait = LocomotionGait::Run;
            } else if (strat.kind == agent::StrategyKind::JogDirectAndReach ||
                       strat.desiredWalkSpeedMetersPerSecond >= 1.80) {
                reqGait = LocomotionGait::Jog;
            }

            fullBodyStand_.updateActiveTargetCoordinate(
                reachGoalPt,
                activeWaypointPtr,
                strat.stepLengthScale,
                strat.handArcClearanceZMeters,
                strat.armSwingScale,
                strat.desiredWalkSpeedMetersPerSecond,
                reqGait);
        }
    }

    character.step(fixedStepSeconds_);
    bodyPose_ = character.buildCurrentBodyPose();
    });
    dropTest_.step(fixedStepSeconds_);
    pendulumTest_.step(fixedStepSeconds_);
    singleLegTest_.step(fixedStepSeconds_);
    lowerBodyTest_.step(fixedStepSeconds_);

    // Replay any recorded commands scheduled after this exact step index completes
    while (isReplaying_ && replayCursor_ < recordedCommands_.size() &&
           recordedCommands_[replayCursor_].stepAtCommand <= stepCount_) {
        const std::string cmd = recordedCommands_[replayCursor_].rawJsonMessage;
        ++replayCursor_;
        (void)handleClientMessageJson(cmd);
    }
    if (isReplaying_ && replayCursor_ >= recordedCommands_.size()) {
        isReplaying_ = false;
    }

    const ReachState previousReachState = reachState_;
    if (isDog()) {
        const auto& dog = dogQuadruped_;
        if (hasTarget_ && dog.isTimedOut()) reachState_ = ReachState::Failed;
        else if (hasTarget_ && dog.isHoldingTarget()) reachState_ = ReachState::Holding;
        else if (dog.isWalkingActive()) reachState_ = dog.isDeceleratingWalk() ? ReachState::Decelerating : ReachState::Walking;
        else if (dog.isStabilizingAfterWalk() || dog.isShiftingWeight()) reachState_ = ReachState::Stabilizing;
        else if (!hasTarget_) reachState_ = ReachState::Idle;
        else if (dog.isTargetReachableWithoutWalking()) reachState_ = ReachState::ExtendRightArm;
        else reachState_ = ReachState::LookAtTarget;
    } else if (hasTarget_ && !hasNumericalError_) {
        const double elapsed = fullBodyStand_.targetElapsedSeconds();
        if (fullBodyStand_.isTimedOut()) {
            reachState_ = ReachState::Failed;
        } else if (fullBodyStand_.isHoldingTarget()) {
            reachState_ = ReachState::Holding;
        } else if (elapsed < config_.fullBodyStand.headDelaySeconds) {
            reachState_ = ReachState::LookAtTarget;
        } else if (elapsed < config_.fullBodyStand.chestDelaySeconds) {
            reachState_ = ReachState::TurnHead;
        } else if (elapsed < config_.fullBodyStand.armExtendDelaySeconds) {
            reachState_ = ReachState::TurnTorso;
        } else if (elapsed < config_.fullBodyStand.armExtendDelaySeconds + 0.02) {
            reachState_ = ReachState::EvaluateReachability;
        } else if (fullBodyStand_.isStepping()) {
            if (fullBodyStand_.isDeceleratingWalk()) {
                reachState_ = ReachState::Decelerating;
            } else if (fullBodyStand_.stepSubPhase() == StepSubPhase::ShiftWeight) {
                reachState_ = ReachState::PrepareToWalk;
            } else {
                reachState_ = ReachState::Walking;
            }
        } else if (fullBodyStand_.isStabilizingAfterWalk()) {
            reachState_ = ReachState::Stabilizing;
        } else if (!fullBodyStand_.isTargetReachableWithoutWalking()) {
            reachState_ = ReachState::EvaluateReachability;
        } else {
            const double dist = fullBodyStand_.rightHandDistanceToTargetMeters();
            if (dist < 0.05) {
                reachState_ = ReachState::CloseHand;
            } else if (dist < config_.fullBodyStand.handSlowdownDistanceMeters) {
                reachState_ = ReachState::ApproachTarget;
            } else {
                reachState_ = ReachState::ExtendRightArm;
            }
        }
    } else if (fullBodyStand_.isStepping()) {
        reachState_ =
            fullBodyStand_.isDeceleratingWalk()
                ? ReachState::Decelerating
                : (fullBodyStand_.stepSubPhase() == StepSubPhase::ShiftWeight)
                      ? ReachState::PrepareToWalk
                      : ReachState::Walking;
    } else if (fullBodyStand_.isStabilizingAfterWalk()) {
        reachState_ = ReachState::Stabilizing;
    }

    if (reachState_ != previousReachState) {
        logger_.info(
            "ReachState",
            std::string("Transition: ") + std::string(reachStateToString(previousReachState)) +
                " -> " + std::string(reachStateToString(reachState_)) +
                " (t=" + std::to_string(simulationTimeSeconds_) + " s)");
    }

    // Continuous Random Target Demo: when the agent touches the target (Holding) or gives up (Failed),
    // dwell briefly (0.45 s) so the state is clearly visible, then move target to a new random position!
    if (randomDemoActive_ && !hasNumericalError_) {
        if (!hasTarget_ || reachState_ == ReachState::Idle) {
            randomDemoHoldDwellSeconds_ = 0.0;
            spawnNextRandomDemoTarget();
        } else if (reachState_ == ReachState::Holding || reachState_ == ReachState::Failed) {
            randomDemoHoldDwellSeconds_ += fixedStepSeconds_;
            if (randomDemoHoldDwellSeconds_ >= 0.45) {
                if (reachState_ == ReachState::Holding) {
                    ++randomDemoReachedCount_;
                } else {
                    ++randomDemoGaveUpCount_;
                }
                randomDemoHoldDwellSeconds_ = 0.0;
                spawnNextRandomDemoTarget();
            }
        } else {
            randomDemoHoldDwellSeconds_ = 0.0;
        }
    }

    const auto stepEndClock = std::chrono::steady_clock::now();
    const double stepUs =
        std::chrono::duration<double, std::micro>(stepEndClock - stepStartClock).count();
    perfStats_.lastStepMicroseconds = stepUs;
    perfStats_.maxStepMicroseconds = std::max(perfStats_.maxStepMicroseconds, stepUs);
    ++perfStats_.measuredSteps;
    perfStats_.averageStepMicroseconds +=
        (stepUs - perfStats_.averageStepMicroseconds) /
        static_cast<double>(perfStats_.measuredSteps);

    // We still validate finite state invariants on every fixed step.
    if (!checkNumericalHealth()) {
        return false;
    }
    return true;
}

bool SimulationController::consumeSnapshotReady() noexcept {
    if (!snapshotDue_) {
        return false;
    }
    snapshotDue_ = false;
    ++snapshotSequence_;
    return true;
}

CommandResponse SimulationController::setReachTarget(
    std::int64_t requestId,
    double xMeters,
    double yMeters,
    double zMeters) {
    randomDemoActive_ = false;
    randomDemoHoldDwellSeconds_ = 0.0;
    return setReachTargetInternal(requestId, xMeters, yMeters, zMeters);
}

CommandResponse SimulationController::setReachTargetInternal(
    std::int64_t requestId,
    double xMeters,
    double yMeters,
    double zMeters) {
    lastRequestId_ = requestId;

    if (!std::isfinite(xMeters) || !std::isfinite(yMeters) || !std::isfinite(zMeters)) {
        logger_.logNumericalAnomaly(
            "SimulationController",
            "targetPositionMeters",
            simulationTimeSeconds_,
            "Rejected non-finite target coordinates (NaN or Infinity)");
        return makeCommandResponse(
            false,
            requestId,
            "set_reach_target",
            "Rejected target: coordinates must be finite numbers (not NaN or Infinity)");
    }

    const double maxCoordMeters = config_.validation.maximumTargetCoordinateMeters;
    if (std::abs(xMeters) > maxCoordMeters || std::abs(yMeters) > maxCoordMeters) {
        std::ostringstream oss;
        oss << "Rejected target: |x| and |y| must be <= " << maxCoordMeters << " m";
        logger_.warning("SimulationController", oss.str());
        return makeCommandResponse(false, requestId, "set_reach_target", oss.str());
    }

    if (zMeters < config_.validation.minimumTargetZMeters ||
        zMeters > config_.validation.maximumTargetZMeters) {
        std::ostringstream oss;
        oss << "Rejected target: z must be within ["
            << config_.validation.minimumTargetZMeters << ", "
            << config_.validation.maximumTargetZMeters << "] m";
        logger_.warning("SimulationController", oss.str());
        return makeCommandResponse(false, requestId, "set_reach_target", oss.str());
    }

    targetMeters_ = TargetPositionMeters{xMeters, yMeters, zMeters};
    hasTarget_ = true;
    reachState_ = ReachState::LookAtTarget;
    targetVelocityMetersPerSecond_ = math::Vec3{};
    currentTask_.active = true;
    currentTask_.goal.initialTargetPositionMeters = math::Vec3{xMeters, yMeters, zMeters};
    currentTask_.goal.targetVelocityMetersPerSecond = math::Vec3{};
    currentTask_.conditions = agent::TaskConditions{};
    const double paceScale = humanProfile().behavior.paceScale;
    if (paceScale > 1.20) {
        currentTask_.conditions.urgency = 0.98;
        currentTask_.conditions.safetyPriority = 0.15;
        currentTask_.conditions.energyPriority = 0.05;
        currentTask_.conditions.allowRunning = true;
    } else if (paceScale < 0.75) {
        currentTask_.conditions.urgency = 0.04;
        currentTask_.conditions.safetyPriority = 0.96;
        currentTask_.conditions.energyPriority = 0.96;
        currentTask_.conditions.allowRunning = false;
    }
    currentWaypointIndex_ = 0;
    worldModel_.reset();
    strategyPlanner_.reset();
    if (!isDog() && paceScale > 1.20) {
        const double distXY = std::hypot(
            xMeters - fullBodyStand_.pelvisPositionWorld().x,
            yMeters - fullBodyStand_.pelvisPositionWorld().y);
        fullBodyStand_.setDesiredLocomotionSpeedAndGait(
            fullBodyStand_.capabilityFeedback().estimatedMaxRunSpeedMps,
            (distXY >= 1.25) ? LocomotionGait::Run : LocomotionGait::Jog);
    } else if (!isDog()) {
        fullBodyStand_.setDesiredLocomotionSpeedAndGait(
            fullBodyStand_.capabilityFeedback().estimatedSafeWalkSpeedMps,
            LocomotionGait::Walk);
    }
    withCharacter([&](auto& c) { c.setLookTarget({xMeters, yMeters, zMeters}); });

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << "Target accepted: (" << xMeters << ", " << yMeters << ", " << zMeters << ") m";
    logger_.info("SimulationController", oss.str());
    return makeCommandResponse(true, requestId, "set_reach_target", oss.str());
}

CommandResponse SimulationController::clearReachTarget(std::int64_t requestId) {
    lastRequestId_ = requestId;
    randomDemoActive_ = false;
    randomDemoHoldDwellSeconds_ = 0.0;
    hasTarget_ = false;
    reachState_ = ReachState::Idle;
    worldModel_.reset();
    strategyPlanner_.reset();
    withCharacter([](auto& c) { c.clearLookTarget(); });
    currentTask_.active = false;
    targetVelocityMetersPerSecond_ = {};
    logger_.info("SimulationController", "Reach target cleared");
    return makeCommandResponse(true, requestId, "clear_reach_target", "Reach target cleared");
}

CommandResponse SimulationController::handleClientMessageJson(std::string_view messageText) {
    const JsonParseResult parsed = parseJson(messageText);
    if (!parsed.success || !parsed.value.isObject()) {
        const std::string err =
            "Rejected malformed JSON message: " +
            (parsed.success ? std::string("root must be an object") : parsed.errorMessage);
        logger_.warning("SimulationController", err);
        return makeCommandResponse(false, 0, "invalid_json", err);
    }

    const JsonValue& root = parsed.value;
    const JsonValue* typeVal = root.find("type");
    if (typeVal == nullptr || !typeVal->isString()) {
        logger_.warning("SimulationController", "Rejected message missing string 'type' field");
        return makeCommandResponse(false, 0, "missing_type", "Message must include a string 'type'");
    }

    const std::string commandType = typeVal->asString();
    std::int64_t requestId = 0;
    if (const JsonValue* reqVal = root.find("requestId"); reqVal != nullptr) {
        if (!reqVal->isNumber() || !std::isfinite(reqVal->asNumber())) {
            return makeCommandResponse(
                false,
                0,
                commandType,
                "Field 'requestId' must be a finite number");
        }
        requestId = static_cast<std::int64_t>(reqVal->asNumber());
    }

    if (commandType == "set_species") {
        const auto* field = root.find("species");
        if (!field || !field->isString() || (field->asString() != "human" && field->asString() != "dog"))
            return makeCommandResponse(false, requestId, commandType, "species must be 'human' or 'dog'");
        const auto next = field->asString() == "dog" ? CharacterSpecies::Dog : CharacterSpecies::Human;
        if (next != species_) {
            if (isRecording_ && !isReplaying_)
                recordedCommands_.push_back({stepCount_, std::string(messageText)});
            species_ = next;
            const auto time = simulationTimeSeconds_;
            const auto count = stepCount_;
            const bool paused = paused_;
            reset();
            simulationTimeSeconds_ = time;
            stepCount_ = count;
            paused_ = paused;
            snapshotDue_ = true;
        }
        return makeCommandResponse(true, requestId, commandType, "Character species: " + field->asString());
    }

    if (commandType == "set_reach_target") {
        const JsonValue* targetVal = root.find("target");
        if (targetVal == nullptr || !targetVal->isObject()) {
            logger_.warning("SimulationController", "Rejected set_reach_target: missing 'target' object");
            return makeCommandResponse(
                false,
                requestId,
                commandType,
                "set_reach_target requires a 'target' object with finite x, y, z");
        }
        double xMeters = 0.0;
        double yMeters = 0.0;
        double zMeters = 0.0;
        std::string reason;
        if (!extractFiniteCoordinate(*targetVal, "x", xMeters, reason) ||
            !extractFiniteCoordinate(*targetVal, "y", yMeters, reason) ||
            !extractFiniteCoordinate(*targetVal, "z", zMeters, reason)) {
            logger_.warning("SimulationController", "Rejected set_reach_target: " + reason);
            return makeCommandResponse(false, requestId, commandType, reason);
        }
        const CommandResponse resp = setReachTarget(requestId, xMeters, yMeters, zMeters);
        if (resp.accepted && isRecording_ && !isReplaying_) {
            recordedCommands_.push_back(RecordedCommandEntry{stepCount_, std::string(messageText)});
        }
        return resp;
    }

    if (commandType == "clear_reach_target") {
        return clearReachTarget(requestId);
    }

    if (commandType == "pause_simulation") {
        setPaused(true);
        return makeCommandResponse(true, requestId, commandType, "Simulation paused");
    }

    if (commandType == "resume_simulation") {
        setPaused(false);
        return makeCommandResponse(true, requestId, commandType, "Simulation resumed");
    }

    if (commandType == "set_paused") {
        const JsonValue* pausedVal = root.find("paused");
        if (pausedVal == nullptr || !pausedVal->isBool()) {
            return makeCommandResponse(
                false,
                requestId,
                commandType,
                "set_paused requires boolean 'paused' field");
        }
        setPaused(pausedVal->asBool());
        return makeCommandResponse(
            true,
            requestId,
            commandType,
            paused_ ? "Simulation paused" : "Simulation resumed");
    }

    if (commandType == "step_simulation") {
        if (!paused_) {
            setPaused(true);
        }
        const bool ok = stepOnce();
        return makeCommandResponse(
            ok,
            requestId,
            commandType,
            ok ? "Advanced 1 fixed physics step" : "Step failed due to numerical error state");
    }

    if (commandType == "reset_simulation") {
        reset();
        return makeCommandResponse(true, requestId, commandType, "Simulation reset");
    }

    if (commandType == "apply_off_center_force") {
        dropTest_.triggerDefaultOffCenterForcePulse();
        const math::Vec3 tau = dropTest_.lastGeneratedTorqueNm();
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3)
            << "Applied off-center force; torque = Cross(r, F) = ("
            << tau.x << ", " << tau.y << ", " << tau.z << ") N*m";
        return makeCommandResponse(true, requestId, commandType, oss.str());
    }

    if (commandType == "set_pendulum_target") {
        const JsonValue* angleDegVal = root.find("targetAngleDegrees");
        if (angleDegVal == nullptr || !angleDegVal->isNumber() || !std::isfinite(angleDegVal->asNumber())) {
            return makeCommandResponse(
                false,
                requestId,
                commandType,
                "set_pendulum_target requires finite numeric 'targetAngleDegrees'");
        }
        const double angleDeg = angleDegVal->asNumber();
        if (std::abs(angleDeg) > 180.0) {
            return makeCommandResponse(
                false,
                requestId,
                commandType,
                "Rejected targetAngleDegrees: must be within [-180, 180] deg");
        }
        const double angleRad = angleDeg * (math::kPi / 180.0);
        pendulumTest_.setTargetAngleRadians(angleRad);
        if (const JsonValue* motorVal = root.find("motorEnabled"); motorVal != nullptr && motorVal->isBool()) {
            pendulumTest_.setMotorEnabled(motorVal->asBool());
        }
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1)
            << "Pendulum target set to " << angleDeg << " deg ("
            << std::setprecision(4) << angleRad << " rad)";
        return makeCommandResponse(true, requestId, commandType, oss.str());
    }

    if (commandType == "set_leg_targets") {
        const JsonValue* hipVal = root.find("hipDegrees");
        const JsonValue* kneeVal = root.find("kneeDegrees");
        const JsonValue* ankleVal = root.find("ankleDegrees");
        if (hipVal == nullptr || !hipVal->isNumber() || !std::isfinite(hipVal->asNumber()) ||
            kneeVal == nullptr || !kneeVal->isNumber() || !std::isfinite(kneeVal->asNumber()) ||
            ankleVal == nullptr || !ankleVal->isNumber() || !std::isfinite(ankleVal->asNumber())) {
            return makeCommandResponse(
                false,
                requestId,
                commandType,
                "set_leg_targets requires finite numeric hipDegrees, kneeDegrees, ankleDegrees");
        }
        const double hipDeg = hipVal->asNumber();
        const double kneeDeg = kneeVal->asNumber();
        const double ankleDeg = ankleVal->asNumber();
        if (std::abs(hipDeg) > 180.0 || std::abs(kneeDeg) > 180.0 || std::abs(ankleDeg) > 180.0) {
            return makeCommandResponse(
                false,
                requestId,
                commandType,
                "Rejected leg target angles: must be within [-180, 180] deg");
        }
        constexpr double kDegToRad = math::kPi / 180.0;
        singleLegTest_.setJointTargetsRadians(
            hipDeg * kDegToRad, kneeDeg * kDegToRad, ankleDeg * kDegToRad);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(1)
            << "Leg targets set to Hip=" << hipDeg << " deg, Knee=" << kneeDeg
            << " deg, Ankle=" << ankleDeg << " deg";
        return makeCommandResponse(true, requestId, commandType, oss.str());
    }

    if (commandType == "set_lower_body_mode") {
        const JsonValue* modeVal = root.find("mode");
        if (modeVal == nullptr || !modeVal->isString()) {
            return makeCommandResponse(
                false,
                requestId,
                commandType,
                "set_lower_body_mode requires string 'mode'");
        }
        const std::string modeStr = modeVal->asString();
        if (modeStr == "symmetric") {
            lowerBodyTest_.setMode(LowerBodyMode::SymmetricStance);
        } else if (modeStr == "shift_left") {
            lowerBodyTest_.setMode(LowerBodyMode::ShiftLeft);
        } else if (modeStr == "shift_right") {
            lowerBodyTest_.setMode(LowerBodyMode::ShiftRight);
        } else if (modeStr == "lift_right") {
            lowerBodyTest_.setMode(LowerBodyMode::LiftRightLeg);
        } else {
            return makeCommandResponse(
                false,
                requestId,
                commandType,
                "Unknown lower body mode: " + modeStr);
        }
        return makeCommandResponse(
            true,
            requestId,
            commandType,
            "Lower body mode set to " + modeStr);
    }

    if (commandType == "apply_lateral_push") {
        double signY = 1.0;
        if (const JsonValue* dirVal = root.find("directionY"); dirVal != nullptr && dirVal->isNumber()) {
            signY = dirVal->asNumber() >= 0.0 ? 1.0 : -1.0;
        }
        withCharacter([&](auto& c) { c.triggerLateralPush(signY); });
        return makeCommandResponse(
            true,
            requestId,
            commandType,
            signY >= 0.0
                ? "Applied +Y (rightward) lateral push to chest"
                : "Applied -Y (leftward) lateral push to chest");
    }

    if (commandType == "trigger_single_step") {
        if (isDog())
            return makeCommandResponse(false, requestId, commandType, "Single-foot step is only available in human mode");
        bool swingRight = true;
        if (const JsonValue* footVal = root.find("foot"); footVal != nullptr && footVal->isString()) {
            swingRight = (footVal->asString() != "left");
        }
        double stepLen = 0.0;
        if (const JsonValue* lenVal = root.find("stepLengthMeters");
            lenVal != nullptr && lenVal->isNumber() && std::isfinite(lenVal->asNumber())) {
            stepLen = lenVal->asNumber();
        }
        const bool started = fullBodyStand_.startSingleStep(swingRight, stepLen);
        return makeCommandResponse(
            started,
            requestId,
            commandType,
            started
                ? (swingRight ? "Started single step with Right Foot" : "Started single step with Left Foot")
                : "Cannot start single step: already stepping");
    }

    if (commandType == "walk_to_standing_target") {
        double standX = 1.45;
        double standY = 0.20;
        if (const JsonValue* xVal = root.find("x"); xVal != nullptr && xVal->isNumber() && std::isfinite(xVal->asNumber())) {
            standX = xVal->asNumber();
        }
        if (const JsonValue* yVal = root.find("y"); yVal != nullptr && yVal->isNumber() && std::isfinite(yVal->asNumber())) {
            standY = yVal->asNumber();
        }
        withCharacter([&](auto& c) { c.startWalkToStandingTarget({standX, standY, 0.0}); });
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "Started continuous walk to StandingTarget (" << standX << ", " << standY << ") m";
        return makeCommandResponse(true, requestId, commandType, oss.str());
    }

    if (commandType == "update_parameters") {
        const auto cur = isDog() ? dogQuadruped_.runtimeConfig() : fullBodyStand_.runtimeConfig();
        auto extractOr = [&](const char* key, double fallback, double& outVal) -> bool {
            const JsonValue* v = root.find(key);
            if (v == nullptr) {
                outVal = fallback;
                return true;
            }
            if (!v->isNumber() || !std::isfinite(v->asNumber())) {
                return false;
            }
            outVal = v->asNumber();
            return true;
        };
        double headDelay = cur.headDelaySeconds;
        double chestDelay = cur.chestDelaySeconds;
        double approachSpeed = cur.handApproachSpeedMetersPerSecond;
        double stepLength = cur.stepLengthMeters;
        double reachTimeout = cur.reachTimeoutSeconds;
        if (!extractOr("headDelaySeconds", cur.headDelaySeconds, headDelay) ||
            !extractOr("chestDelaySeconds", cur.chestDelaySeconds, chestDelay) ||
            !extractOr("handApproachSpeedMetersPerSecond", cur.handApproachSpeedMetersPerSecond, approachSpeed) ||
            !extractOr("stepLengthMeters", cur.stepLengthMeters, stepLength) ||
            !extractOr("reachTimeoutSeconds", cur.reachTimeoutSeconds, reachTimeout) ||
            !withCharacter([&](auto& c) {
                return c.updateRuntimeParameters(headDelay, chestDelay, approachSpeed, stepLength, reachTimeout);
            })) {
            logger_.warning("SimulationController", "Rejected out-of-range runtime parameters");
            return makeCommandResponse(
                false,
                requestId,
                commandType,
                "Rejected update_parameters: values must be finite and within safe bounds");
        }
        if (!isDog()) config_.fullBodyStand = fullBodyStand_.runtimeConfig();
        if (isRecording_ && !isReplaying_) {
            recordedCommands_.push_back(RecordedCommandEntry{stepCount_, std::string(messageText)});
        }
        logger_.info("SimulationController", "Updated runtime simulation parameters");
        return makeCommandResponse(true, requestId, commandType, "Runtime parameters updated");
    }

    if (commandType == "start_recording") {
        startRecordingCommands();
        return makeCommandResponse(true, requestId, commandType, "Started command recording");
    }

    if (commandType == "stop_recording") {
        stopRecordingCommands();
        return makeCommandResponse(
            true,
            requestId,
            commandType,
            "Stopped recording (" + std::to_string(recordedCommands_.size()) + " commands)");
    }

    if (commandType == "replay_recording") {
        if (recordedCommands_.empty()) {
            return makeCommandResponse(
                false,
                requestId,
                commandType,
                "Cannot replay: no commands recorded yet");
        }
        startReplayingCommands();
        return makeCommandResponse(
            true,
            requestId,
            commandType,
            "Replaying " + std::to_string(recordedCommands_.size()) + " recorded command(s) from t=0");
    }

    if (commandType == "set_task") {
        auto parsedTask = agent::parseTaskFromJsonObject(root, requestId);
        if (!parsedTask.valid) {
            return makeCommandResponse(false, requestId, commandType, parsedTask.errorMessage);
        }
        // If goal.position was omitted in set_task, preserve current targetMeters_
        if (root.find("goal")->find("position") == nullptr) {
            parsedTask.task.goal.initialTargetPositionMeters =
                math::Vec3{targetMeters_.xMeters, targetMeters_.yMeters, targetMeters_.zMeters};
        }
        setTaskSpecification(parsedTask.task);
        if (isRecording_ && !isReplaying_) {
            recordedCommands_.push_back(RecordedCommandEntry{stepCount_, std::string(messageText)});
        }
        return makeCommandResponse(
            true,
            requestId,
            commandType,
            "Accepted Task Goal (urgency=" + std::to_string(parsedTask.task.conditions.urgency) +
                ", safety=" + std::to_string(parsedTask.task.conditions.safetyPriority) + ")");
    }

    if (commandType == "add_obstacle") {
        agent::EnvironmentObstacle obs{};
        if (const JsonValue* idVal = root.find("obstacleId"); idVal != nullptr && idVal->isNumber()) {
            obs.obstacleId = static_cast<std::int64_t>(idVal->asNumber());
        }
        if (const JsonValue* posVal = root.find("position"); posVal != nullptr && posVal->isObject()) {
            obs.positionMeters.x = posVal->find("x") ? posVal->find("x")->asNumber() : 1.0;
            obs.positionMeters.y = posVal->find("y") ? posVal->find("y")->asNumber() : 0.0;
            obs.positionMeters.z = posVal->find("z") ? posVal->find("z")->asNumber() : 0.45;
        }
        if (const JsonValue* extVal = root.find("halfExtents"); extVal != nullptr && extVal->isObject()) {
            obs.halfExtentsMeters.x = extVal->find("x") ? extVal->find("x")->asNumber() : 0.18;
            obs.halfExtentsMeters.y = extVal->find("y") ? extVal->find("y")->asNumber() : 0.22;
            obs.halfExtentsMeters.z = extVal->find("z") ? extVal->find("z")->asNumber() : 0.45;
        }
        if (const JsonValue* velVal = root.find("velocity"); velVal != nullptr && velVal->isObject()) {
            obs.linearVelocityMetersPerSecond.x = velVal->find("x") ? velVal->find("x")->asNumber() : 0.0;
            obs.linearVelocityMetersPerSecond.y = velVal->find("y") ? velVal->find("y")->asNumber() : 0.0;
            obs.linearVelocityMetersPerSecond.z = velVal->find("z") ? velVal->find("z")->asNumber() : 0.0;
            obs.isDynamic = math::length(obs.linearVelocityMetersPerSecond) > 1e-4;
        }
        addOrUpdateObstacle(obs);
        return makeCommandResponse(true, requestId, commandType, "Obstacle added/updated");
    }

    if (commandType == "clear_obstacles") {
        clearObstacles();
        return makeCommandResponse(true, requestId, commandType, "All obstacles cleared");
    }

    if (commandType == "set_profile") {
        std::string err;
        if (isDog()) {
            if (const JsonValue* presetVal = root.find("preset");
                presetVal != nullptr && presetVal->isString() &&
                DogQuadrupedScenario::makePresetDogProfile(presetVal->asString()).has_value()) {
                if (!applyDogProfilePreset(presetVal->asString(), err)) {
                    logger_.warning("SimulationController", "Rejected set_profile: " + err);
                    return makeCommandResponse(false, requestId, commandType, "Rejected set_profile: " + err);
                }
                if (isRecording_ && !isReplaying_) {
                    recordedCommands_.push_back(RecordedCommandEntry{stepCount_, std::string(messageText)});
                }
                return makeCommandResponse(
                    true,
                    requestId,
                    commandType,
                    "Applied DogProfile '" + dogQuadruped_.dogProfile().profileName + "'");
            }
        }
        const auto profOpt = agent::loadHumanProfileFromJson(root, config_, err);
        if (!profOpt.has_value() || !applyCustomHumanProfile(*profOpt, err)) {
            logger_.warning("SimulationController", "Rejected set_profile: " + err);
            return makeCommandResponse(false, requestId, commandType, "Rejected set_profile: " + err);
        }
        if (isRecording_ && !isReplaying_) {
            recordedCommands_.push_back(RecordedCommandEntry{stepCount_, std::string(messageText)});
        }
        return makeCommandResponse(
            true,
            requestId,
            commandType,
            "Applied HumanProfile '" + profOpt->profileName + "'");
    }

    if (commandType == "set_random_demo") {
        bool enableDemo = !randomDemoActive_;
        if (const JsonValue* enVal = root.find("enabled"); enVal != nullptr && enVal->isBool()) {
            enableDemo = enVal->asBool();
        }
        std::optional<std::uint32_t> optSeed = std::nullopt;
        if (const JsonValue* sVal = root.find("seed");
            sVal != nullptr && sVal->isNumber() && std::isfinite(sVal->asNumber())) {
            optSeed = static_cast<std::uint32_t>(sVal->asNumber());
        }
        setRandomTargetDemoEnabled(enableDemo, optSeed);
        return makeCommandResponse(
            true,
            requestId,
            commandType,
            enableDemo
                ? "Started Continuous Random Target Demo"
                : "Stopped Continuous Random Target Demo");
    }

    if (commandType == "setup_final_scenario") {
        reset();
        // Final Scenario:
        // - Agent stands at origin
        // - Low box obstacle on the floor between agent and target at (0.55, -0.06, 0.22)
        //   (blocks walking straight through, so agent detours around it on the right (+Y))
        // - Moving target crosses in front from (1.45, 0.14, 1.18 [human] / 0.58 [dog]) with velocity (0.0, +0.015, 0.0) m/s
        agent::EnvironmentObstacle obs{};
        obs.obstacleId = 1;
        obs.positionMeters = math::Vec3{0.55, -0.06, 0.22};
        obs.halfExtentsMeters = math::Vec3{0.15, 0.15, 0.22};
        obs.isDynamic = false;
        addOrUpdateObstacle(obs);

        agent::TaskSpecification task{};
        task.active = true;
        task.requestId = requestId;
        task.goal.action = agent::TaskAction::Grasp;
        task.goal.effector = agent::EffectorType::RightHand;
        task.goal.targetId = 100;
        const double dogScenarioZ = std::clamp(0.58 * dogQuadruped_.legLengthScale(), 0.28, 0.88);
        task.goal.initialTargetPositionMeters = math::Vec3{1.45, 0.14, isDog() ? dogScenarioZ : 1.18};
        task.goal.targetVelocityMetersPerSecond = math::Vec3{0.0, 0.015, 0.0};
        task.conditions.urgency = 0.75;
        task.conditions.safetyPriority = 0.90;
        task.conditions.energyPriority = 0.40;
        task.conditions.allowRunning = true;
        task.conditions.avoidObstacleContact = true;
        setTaskSpecification(task);

        return makeCommandResponse(
            true,
            requestId,
            commandType,
            "Final Scenario initialized: moving target + obstacle + grasp task");
    }

    logger_.warning("SimulationController", "Unknown command type: " + commandType);
    return makeCommandResponse(
        false,
        requestId,
        commandType,
        "Unknown command type: " + commandType);
}

JsonValue SimulationController::buildSnapshotJsonValue() const {
    JsonObject targetObj;
    targetObj["x"] = JsonValue(targetMeters_.xMeters);
    targetObj["y"] = JsonValue(targetMeters_.yMeters);
    targetObj["z"] = JsonValue(targetMeters_.zMeters);

    JsonArray segmentsJson;
    segmentsJson.reserve(bodyPose_.segments.size());
    for (const BodySegment& segment : bodyPose_.segments) {
        JsonObject segmentObj;
        segmentObj["name"] = JsonValue(segment.name);
        segmentObj["start"] = vec3ToJson(segment.start);
        segmentObj["end"] = vec3ToJson(segment.end);
        segmentObj["halfThicknessMeters"] = JsonValue(segment.halfThicknessMeters);
        if (segment.hasFrame) {
            segmentObj["center"] = vec3ToJson(segment.center);
            JsonArray axesJson;
            for (const Vec3Meters& axis : segment.axes) {
                axesJson.push_back(vec3ToJson(axis));
            }
            segmentObj["axes"] = JsonValue(std::move(axesJson));
            JsonArray halfExtentsJson;
            halfExtentsJson.push_back(JsonValue(segment.halfExtents.x));
            halfExtentsJson.push_back(JsonValue(segment.halfExtents.y));
            halfExtentsJson.push_back(JsonValue(segment.halfExtents.z));
            segmentObj["halfExtents"] = JsonValue(std::move(halfExtentsJson));
        }
        segmentsJson.push_back(JsonValue(std::move(segmentObj)));
    }

    JsonArray jointsJson;
    jointsJson.reserve(bodyPose_.joints.size());
    for (const BodyJoint& joint : bodyPose_.joints) {
        JsonObject jointObj;
        jointObj["name"] = JsonValue(joint.name);
        jointObj["position"] = vec3ToJson(joint.position);
        jointsJson.push_back(JsonValue(std::move(jointObj)));
    }

    JsonObject bodyObj;
    bodyObj["segments"] = JsonValue(std::move(segmentsJson));
    bodyObj["joints"] = JsonValue(std::move(jointsJson));

    JsonObject perfObj;
    perfObj["lastStepMicroseconds"] = JsonValue(perfStats_.lastStepMicroseconds);
    perfObj["averageStepMicroseconds"] = JsonValue(perfStats_.averageStepMicroseconds);
    perfObj["maxStepMicroseconds"] = JsonValue(perfStats_.maxStepMicroseconds);
    perfObj["measuredSteps"] = JsonValue(perfStats_.measuredSteps);

    JsonObject recordObj;
    recordObj["isRecording"] = JsonValue(isRecording_);
    recordObj["isReplaying"] = JsonValue(isReplaying_);
    recordObj["recordedCommandCount"] = JsonValue(static_cast<std::uint64_t>(recordedCommands_.size()));

    JsonObject demoObj;
    demoObj["active"] = JsonValue(randomDemoActive_);
    demoObj["reachedCount"] = JsonValue(randomDemoReachedCount_);
    demoObj["gaveUpCount"] = JsonValue(randomDemoGaveUpCount_);

    JsonObject snapshot;
    snapshot["type"] = JsonValue("simulation_snapshot");
    snapshot["species"] = JsonValue(isDog() ? "dog" : "human");
    snapshot["phase"] = JsonValue("Phase J (Individual Profiles)");
    snapshot["snapshotSequence"] = JsonValue(snapshotSequence_);
    snapshot["stepCount"] = JsonValue(stepCount_);
    snapshot["simulationTimeSeconds"] = JsonValue(simulationTimeSeconds_);
    snapshot["fixedDeltaTimeSeconds"] = JsonValue(fixedStepSeconds_);
    snapshot["physicsFrequencyHz"] = JsonValue(config_.simulation.physicsFrequencyHz);
    snapshot["snapshotFrequencyHz"] = JsonValue(config_.simulation.snapshotFrequencyHz);
    snapshot["paused"] = JsonValue(paused_);
    snapshot["reachState"] = JsonValue(std::string(reachStateToString(reachState_)));
    snapshot["hasTarget"] = JsonValue(hasTarget_);
    snapshot["lastRequestId"] = JsonValue(lastRequestId_);
    snapshot["target"] = JsonValue(std::move(targetObj));
    snapshot["body"] = JsonValue(std::move(bodyObj));
    snapshot["dropTest"] = dropTest_.toJson();
    snapshot["pendulumTest"] = pendulumTest_.toJson();
    snapshot["singleLegTest"] = singleLegTest_.toJson();
    snapshot["lowerBodyTest"] = lowerBodyTest_.toJson();
    snapshot["fullBodyStand"] = isDog() ? dogQuadruped_.toJson() : fullBodyStand_.toJson();
    snapshot["task"] = agent::taskSpecificationToJson(currentTask_);
    snapshot["humanProfile"] = agent::humanProfileToJson(humanProfile());
    snapshot["worldModel"] = worldModel_.toJson();
    snapshot["strategyPlanner"] = strategyPlanner_.toJson();
    snapshot["performance"] = JsonValue(std::move(perfObj));
    snapshot["recording"] = JsonValue(std::move(recordObj));
    snapshot["randomDemo"] = JsonValue(std::move(demoObj));
    snapshot["hasNumericalError"] = JsonValue(hasNumericalError_);
    snapshot["numericalErrorDetail"] = JsonValue(numericalErrorDetail_);

    return JsonValue(std::move(snapshot));
}

std::string SimulationController::buildSnapshotJsonString() const {
    return buildSnapshotJsonValue().serialize(false);
}

bool SimulationController::checkNumericalHealth() {
    if (dropTest_.hasError() && !hasNumericalError_) {
        hasNumericalError_ = true;
        paused_ = true;
        reachState_ = ReachState::Failed;
        numericalErrorDetail_ = "DropTest: " + dropTest_.errorDetail();
        return false;
    }
    if (pendulumTest_.hasError() && !hasNumericalError_) {
        hasNumericalError_ = true;
        paused_ = true;
        reachState_ = ReachState::Failed;
        numericalErrorDetail_ = "PendulumTest: " + pendulumTest_.errorDetail();
        return false;
    }
    if (singleLegTest_.hasError() && !hasNumericalError_) {
        hasNumericalError_ = true;
        paused_ = true;
        reachState_ = ReachState::Failed;
        numericalErrorDetail_ = "SingleLegTest: " + singleLegTest_.errorDetail();
        return false;
    }
    if (lowerBodyTest_.hasError() && !hasNumericalError_) {
        hasNumericalError_ = true;
        paused_ = true;
        reachState_ = ReachState::Failed;
        numericalErrorDetail_ = "LowerBodyTest: " + lowerBodyTest_.errorDetail();
        return false;
    }
    if (withCharacter([](const auto& c) { return c.hasError(); }) && !hasNumericalError_) {
        hasNumericalError_ = true;
        paused_ = true;
        reachState_ = ReachState::Failed;
        numericalErrorDetail_ = (isDog() ? "DogQuadruped: " : "FullBodyStand: ") +
            withCharacter([](const auto& c) -> const std::string& { return c.errorDetail(); });
        return false;
    }
    if (!std::isfinite(simulationTimeSeconds_) ||
        !std::isfinite(targetMeters_.xMeters) ||
        !std::isfinite(targetMeters_.yMeters) ||
        !std::isfinite(targetMeters_.zMeters)) {
        hasNumericalError_ = true;
        paused_ = true;
        reachState_ = ReachState::Failed;
        numericalErrorDetail_ = "Non-finite simulation time or target coordinate detected";
        logger_.logNumericalAnomaly(
            "SimulationController",
            "state",
            simulationTimeSeconds_,
            numericalErrorDetail_);
        return false;
    }
    return true;
}

CommandResponse SimulationController::makeCommandResponse(
    bool accepted,
    std::int64_t requestId,
    std::string_view commandType,
    std::string_view message) const {
    JsonObject obj;
    obj["type"] = JsonValue("command_response");
    obj["commandType"] = JsonValue(std::string(commandType));
    obj["requestId"] = JsonValue(requestId);
    obj["accepted"] = JsonValue(accepted);
    obj["message"] = JsonValue(std::string(message));
    obj["snapshot"] = buildSnapshotJsonValue();

    CommandResponse response;
    response.accepted = accepted;
    response.requestId = requestId;
    response.commandType = std::string(commandType);
    response.message = std::string(message);
    response.responseJson = JsonValue(std::move(obj)).serialize(false);
    return response;
}

void SimulationController::syncEnvironmentCollidersToCharacter() {
    std::vector<physics::BoxCollider> colliders;
    colliders.reserve(obstacles_.size());
    for (const auto& obs : obstacles_) {
        physics::BoxCollider box{};
        box.colliderId = obs.obstacleId;
        box.centerWorldMeters = obs.positionMeters;
        box.halfExtentsMeters = obs.halfExtentsMeters;
        box.linearVelocityMetersPerSecond = obs.linearVelocityMetersPerSecond;
        box.frictionScale = 1.0;
        box.isWallOrObstacle = true;
        colliders.push_back(box);
    }
    fullBodyStand_.setEnvironmentColliders(std::move(colliders));
}
} // namespace human_sim
