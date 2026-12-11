#include "agent/strategy_planner.hpp"
#include "math/numeric.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace human_sim::agent {

namespace {

constexpr double kMinStrategyHoldDurationSeconds = 0.35;
constexpr double kStrategySwitchHysteresisCost = 0.18;
constexpr double kNormalWalkSpeedMps = 1.25;
constexpr double kStandardJogSpeedMps = 2.50;
constexpr double kFastRunSpeedMps = 3.70;
constexpr double kStandoffDistanceMeters = 0.54;
constexpr double kRightHandLeftOffsetMeters = 0.08;

double pointToBoxClearance2D(
    double px,
    double py,
    const math::Vec3& boxCenter,
    const math::Vec3& halfExtents) noexcept {
    const double dx = std::max(0.0, std::abs(px - boxCenter.x) - halfExtents.x);
    const double dy = std::max(0.0, std::abs(py - boxCenter.y) - halfExtents.y);
    if (dx == 0.0 && dy == 0.0) {
        // Inside the box footprint: return negative penetration depth
        const double penX = halfExtents.x - std::abs(px - boxCenter.x);
        const double penY = halfExtents.y - std::abs(py - boxCenter.y);
        return -std::min(penX, penY);
    }
    return std::hypot(dx, dy);
}

math::Vec3 computeStandingTargetForPoint(
    const math::Vec3& pelvisPos,
    const math::Vec3& targetPoint,
    double uprightShoulderZ = 1.39,
    double maxReachRadius = 0.71) noexcept {
    const math::Vec3 pelvXY{pelvisPos.x, pelvisPos.y, 0.0};
    const math::Vec3 targXY{targetPoint.x, targetPoint.y, 0.0};
    const math::Vec3 dirXY =
        math::tryNormalize(targXY - pelvXY).value_or(math::Vec3{1.0, 0.0, 0.0});
    const math::Vec3 leftPerpXY{dirXY.y, -dirXY.x, 0.0};

    double effectiveStandoff = kStandoffDistanceMeters;
    if (targetPoint.z > uprightShoulderZ) {
        const double dzHigh = targetPoint.z - uprightShoulderZ;
        const double sphereR = maxReachRadius * 0.88;
        const double maxHoriz = std::sqrt(std::max(0.04, sphereR * sphereR - dzHigh * dzHigh));
        effectiveStandoff = std::clamp(maxHoriz, 0.22, kStandoffDistanceMeters);
    } else {
        const double heightBelowChest = std::max(0.0, 1.00 - targetPoint.z);
        effectiveStandoff =
            std::clamp(kStandoffDistanceMeters - 0.32 * heightBelowChest, 0.30, kStandoffDistanceMeters);
    }
    return targXY - dirXY * effectiveStandoff +
           leftPerpXY * kRightHandLeftOffsetMeters;
}

} // namespace

void StrategyAndMotionPlanner::reset() noexcept {
    candidates_.clear();
    activeStrategy_ = StrategyCandidate{};
    hasActiveStrategy_ = false;
    lastStrategySwitchTimeSeconds_ = -10.0;
    lastPlannedInterceptMeters_ = math::Vec3{};
    replanCount_ = 0;
    recoveryCount_ = 0;
    lastReplanReason_ = "Reset";
}

void StrategyAndMotionPlanner::notifyExecutionFailure(
    std::string_view reason,
    double currentSimTimeSeconds) noexcept {
    ++recoveryCount_;
    ++replanCount_;
    lastReplanReason_ = std::string("Recovery: ") + std::string(reason);
    lastStrategySwitchTimeSeconds_ = currentSimTimeSeconds - kMinStrategyHoldDurationSeconds;
    hasActiveStrategy_ = false;
}

void StrategyAndMotionPlanner::evaluateWholeBodyPathCollision(
    const WorldModel& worldModel,
    const math::Vec3& startFloorXY,
    const math::Vec3& endFloorXY,
    double travelDurationSeconds,
    double& outPelvisMinClearanceMeters,
    double& outArmMinClearanceMeters,
    double& outCollisionRisk,
    double pelvisCoreRadiusMeters,
    double fullArmSpanRadiusMeters) {
    outPelvisMinClearanceMeters = 10.0;
    outArmMinClearanceMeters = 10.0;
    outCollisionRisk = 0.0;

    const auto& obstacles = worldModel.obstacles();
    if (obstacles.empty()) {
        return;
    }

    // Swept-volume radii from the individual's MorphologyProfile
    const double pelvRadius = std::max(0.05, pelvisCoreRadiusMeters);
    const double armSpanRadius = std::max(pelvRadius, fullArmSpanRadiusMeters);
    constexpr int kSamples = 16;

    for (int s = 0; s <= kSamples; ++s) {
        const double alpha = static_cast<double>(s) / static_cast<double>(kSamples);
        const double tSample = travelDurationSeconds * alpha;
        const double px = startFloorXY.x + (endFloorXY.x - startFloorXY.x) * alpha;
        const double py = startFloorXY.y + (endFloorXY.y - startFloorXY.y) * alpha;

        for (const ObservedObstacle& obs : obstacles) {
            if (obs.allowContact) {
                continue;
            }
            const math::Vec3 predObsPos = worldModel.predictObstaclePosition(obs, tSample);
            const double rawClearance =
                pointToBoxClearance2D(px, py, predObsPos, obs.halfExtentsMeters);
            const double pelvisClearance = rawClearance - pelvRadius;
            const double armClearance = rawClearance - armSpanRadius;

            outPelvisMinClearanceMeters = std::min(outPelvisMinClearanceMeters, pelvisClearance);
            outArmMinClearanceMeters = std::min(outArmMinClearanceMeters, armClearance);
        }
    }

    if (outPelvisMinClearanceMeters < 0.0) {
        outCollisionRisk = 1.0;
    } else if (outArmMinClearanceMeters < 0.0) {
        // Pelvis can pass, but swinging arms would collide unless tucked/rotated (Phase E)
        outCollisionRisk = 0.65;
    } else if (outArmMinClearanceMeters < 0.15) {
        outCollisionRisk = (0.15 - outArmMinClearanceMeters) / 0.15 * 0.25;
    }
}

StrategyCandidate StrategyAndMotionPlanner::evaluateCandidateCost(
    StrategyCandidate c,
    const TaskConditions& cond) const noexcept {
    // Hard constraints (Section: Strategy Evaluation)
    if (!cond.allowRunning &&
        (c.kind == StrategyKind::JogDirectAndReach || c.kind == StrategyKind::RunDirectAndReach)) {
        c.violatesHardConstraint = true;
    }
    if (!cond.allowJumping && c.kind == StrategyKind::JumpAndReach) {
        c.violatesHardConstraint = true;
    }
    if (cond.avoidObstacleContact && c.collisionRisk >= 0.85) {
        c.violatesHardConstraint = true;
    }
    if (c.fallRisk >= 0.85) {
        c.violatesHardConstraint = true;
    }
    if (c.estimatedCompletionTimeSeconds > cond.allowedTimeSeconds) {
        c.violatesHardConstraint = true;
    }

    const double wTime = 0.4 + 2.4 * cond.urgency;
    const double wEnergy = 0.3 + 2.2 * cond.energyPriority;
    const double wSafety = 0.5 + 3.0 * cond.safetyPriority;

    const double goalError = 1.0 - c.estimatedSuccessProbability;
    const double timeCost = c.estimatedCompletionTimeSeconds * 0.44;
    const double safetyCost = c.collisionRisk * 2.5 + c.fallRisk * 2.0 + c.jointLimitRisk * 0.6;

    c.totalEvaluatedCost =
        goalError * 3.0 +
        wTime * timeCost +
        wEnergy * c.estimatedEnergyCost +
        wSafety * safetyCost +
        c.uncertaintyCost * 1.5 +
        c.recoveryDifficulty * 0.8 +
        (c.violatesHardConstraint ? 1000.0 : 0.0);
    return c;
}

void StrategyAndMotionPlanner::updatePlan(
    const WorldModel& worldModel,
    double currentSimTimeSeconds,
    double maximumStandingReachMeters,
    const HumanProfile* profile,
    const PhysicalCapabilityFeedback* capability) {
    const PerceptionSnapshot& snap = worldModel.latestPerception();
    const EstimatedTargetState& est = worldModel.targetEstimate();
    const TaskSpecification& task = worldModel.currentTask();
    TaskConditions cond = task.conditions;
    const double profilePace = (profile != nullptr) ? profile->behavior.paceScale : 1.0;
    if (profilePace > 1.20) {
        cond.urgency = std::max(cond.urgency, 0.96);
        cond.safetyPriority = std::min(cond.safetyPriority, 0.18);
        cond.energyPriority = std::min(cond.energyPriority, 0.05);
        cond.allowRunning = true;
    } else if (profilePace < 0.75) {
        cond.urgency = std::min(cond.urgency, 0.08);
        cond.safetyPriority = std::max(cond.safetyPriority, 0.94);
        cond.energyPriority = std::max(cond.energyPriority, 0.94);
        cond.allowRunning = false;
    }

    candidates_.clear();

    if (!est.hasEstimate) {
        return;
    }

    // Extract physical capability and morphology parameters (fallback to baseline if nullptr)
    const double pelvisRadius =
        (profile != nullptr) ? profile->morphology.pelvisCoreRadiusMeters() : 0.16;
    const double armSpanRadius =
        (profile != nullptr) ? profile->morphology.fullBodySpanRadiusMeters(1.0) : 0.30;
    const double safeWalkSpeedMps =
        (capability != nullptr) ? capability->estimatedSafeWalkSpeedMps : kNormalWalkSpeedMps;
    const double maxRunSpeedMps =
        (capability != nullptr) ? capability->estimatedMaxRunSpeedMps : kFastRunSpeedMps;
    const double jogSpeedMps =
        (capability != nullptr)
            ? std::clamp(0.58 * safeWalkSpeedMps + 0.42 * maxRunSpeedMps, safeWalkSpeedMps * 1.30, maxRunSpeedMps * 0.78)
            : 2.35;
    const double leftMaxReach =
        (capability != nullptr) ? capability->leftArmMaxReachMeters : maximumStandingReachMeters;
    const double rightMaxReach =
        (capability != nullptr) ? capability->rightArmMaxReachMeters : maximumStandingReachMeters;
    const double leftArmCap =
        (capability != nullptr) ? capability->leftArmReachCapability : 1.0;
    const double rightArmCap =
        (capability != nullptr) ? capability->rightArmReachCapability : 1.0;
    const double minLegSupportCap =
        (capability != nullptr)
            ? std::min(
                  capability->leftSingleLegSupportCapacity,
                  capability->rightSingleLegSupportCapacity)
            : 1.0;
    const double maxStrideRatio =
        (capability != nullptr) ? (capability->maxFeasibleStepLengthMeters / 0.32) : 1.0;
    const double currentSatRatio =
        (capability != nullptr) ? capability->maxJointSaturationRatio : 0.0;
    const ReachabilityClass targetReachClass =
        (capability != nullptr)
            ? capability->targetReachabilityClass
            : ReachabilityClass::ComfortablyReachable;

    // Select effector hand considering task.goal.effector, preferredHand (soft preference),
    // and physical Left/Right arm strength & reach capability (Section 14 & J4/J5).
    EffectorType selectedEffector = EffectorType::RightHand;
    if (task.goal.effector == EffectorType::LeftHand) {
        selectedEffector = EffectorType::LeftHand;
    } else if (task.goal.effector == EffectorType::EitherHand) {
        const double rightPrefBonus =
            (cond.preferredHand == "right") ? 0.12 : ((cond.preferredHand == "left") ? -0.12 : 0.0);
        const double rightScore = rightArmCap + (rightMaxReach - leftMaxReach) * 1.5 + rightPrefBonus;
        const double leftScore = leftArmCap;
        selectedEffector = (rightScore >= leftScore) ? EffectorType::RightHand : EffectorType::LeftHand;
    } else {
        // Even when goal defaults to RightHand, if preferredHand is "left" AND left arm is significantly
        // stronger/longer than right arm, allow LeftHand; otherwise if RightArm is much stronger/longer
        // (e.g. RightArmStrong / RightArmLong), RightHand remains preferred even if preferredHand == "left".
        if (cond.preferredHand == "left" && (leftArmCap * 1.15 > rightArmCap) &&
            (leftMaxReach >= rightMaxReach - 0.02)) {
            selectedEffector = EffectorType::LeftHand;
        }
    }

    const double activeMaxReachMeters =
        (selectedEffector == EffectorType::LeftHand) ? leftMaxReach : rightMaxReach;
    const double activeArmCap =
        (selectedEffector == EffectorType::LeftHand) ? leftArmCap : rightArmCap;
    const math::Vec3 leftShoulderApprox =
        snap.selfRightShoulderPositionMeters -
        math::Vec3{0.0, (profile != nullptr ? profile->morphology.shoulderSpacingMeters : 0.36), 0.0};
    const math::Vec3 activeShoulderWorld =
        (selectedEffector == EffectorType::LeftHand)
            ? leftShoulderApprox
            : snap.selfRightShoulderPositionMeters;

    // 2. If target uncertainty is too high (lost sight / occluded too long), generate SearchTarget candidate
    if (!est.currentlyVisible && est.positionUncertaintyMeters > 0.35) {
        StrategyCandidate search{};
        search.kind = StrategyKind::SearchTarget;
        search.chosenEffector = selectedEffector;
        search.reachabilityClass = targetReachClass;
        search.interceptPointWorldMeters = est.estimatedPositionMeters;
        search.standingTargetFloorMeters =
            math::Vec3{snap.selfPelvisPositionMeters.x, snap.selfPelvisPositionMeters.y, 0.0};
        search.estimatedSuccessProbability = 0.80;
        search.estimatedCompletionTimeSeconds = 1.2;
        search.estimatedEnergyCost = 0.15;
        search.uncertaintyCost = 0.10;
        candidates_.push_back(evaluateCandidateCost(search, cond));
    }

    const math::Vec3 pelvisXY{
        snap.selfPelvisPositionMeters.x, snap.selfPelvisPositionMeters.y, 0.0};

    // 3. Compute Intercept Point & Intercept Time for stationary or moving target (Phase C & G)
    //    Search candidate horizon times t in [0.4, 8.0] s where predictedTargetPosition(t) is reachable.
    auto computeInterceptForSpeed = [&](double moveSpeedMps, double extraDelaySec) {
        double bestT = 0.8;
        math::Vec3 bestTargetPos = est.estimatedPositionMeters;
        for (double t = 0.5; t <= 8.0; t += 0.25) {
            const math::Vec3 predPos = worldModel.predictTargetPosition(t);
            const math::Vec3 standPos = computeStandingTargetForPoint(snap.selfPelvisPositionMeters, predPos);
            const double walkDist = std::hypot(standPos.x - pelvisXY.x, standPos.y - pelvisXY.y);
            const double requiredTime =
                extraDelaySec + (walkDist / std::max(0.15, moveSpeedMps)) + 0.85;
            bestT = std::max(t, requiredTime);
            bestTargetPos = worldModel.predictTargetPosition(bestT);
            if (requiredTime <= t + 0.20) {
                break;
            }
        }
        return std::make_pair(bestTargetPos, bestT);
    };

    const auto [walkInterceptPos, walkInterceptTime] =
        computeInterceptForSpeed(safeWalkSpeedMps, 0.25);
    const auto [jogInterceptPos, jogInterceptTime] =
        computeInterceptForSpeed(jogSpeedMps, 0.22);
    const auto [runInterceptPos, runInterceptTime] =
        computeInterceptForSpeed(maxRunSpeedMps, 0.18);

    // Check current distance from active shoulder to predicted target
    const double currentShoulderDist =
        math::length(est.estimatedPositionMeters - activeShoulderWorld);
    const double walkStandDist = std::hypot(
        computeStandingTargetForPoint(snap.selfPelvisPositionMeters, walkInterceptPos).x - pelvisXY.x,
        computeStandingTargetForPoint(snap.selfPelvisPositionMeters, walkInterceptPos).y - pelvisXY.y);

    // Candidate A: StandAndReach (if within standing reach, in front of body, and not strength-limited)
    if (currentShoulderDist <= activeMaxReachMeters &&
        targetReachClass != ReachabilityClass::GeometricallyUnreachable &&
        targetReachClass != ReachabilityClass::GeometricallyReachableButStrengthLimited) {
        const double reachSpeed = 0.65 * std::clamp(0.55 + 0.45 * activeArmCap, 0.60, 1.25);
        const double reachTime = 0.25 + currentShoulderDist / reachSpeed;
        const math::Vec3 standInterceptPos =
            est.estimatedPositionMeters +
            math::Vec3{
                std::clamp(est.estimatedVelocityMetersPerSecond.x, -0.5, 0.5),
                std::clamp(est.estimatedVelocityMetersPerSecond.y, -0.5, 0.5),
                std::clamp(est.estimatedVelocityMetersPerSecond.z, -0.5, 0.5)} *
                reachTime;
        if (math::length(standInterceptPos - activeShoulderWorld) <=
            activeMaxReachMeters * 1.02) {
            StrategyCandidate c{};
            c.kind = StrategyKind::StandAndReach;
            c.chosenEffector = selectedEffector;
            c.reachabilityClass = targetReachClass;
            c.interceptPointWorldMeters = standInterceptPos;
            c.interceptTimeSeconds = reachTime;
            c.standingTargetFloorMeters = pelvisXY;
            c.desiredWalkSpeedMetersPerSecond = 0.0;
            c.estimatedSuccessProbability =
                std::clamp(0.96 + 0.03 * (activeArmCap - 1.0), 0.85, 0.99);
            c.estimatedCompletionTimeSeconds = reachTime;
            c.estimatedEnergyCost = 0.12 / std::clamp(activeArmCap, 0.6, 1.5);
            c.fallRisk = 0.02;
            c.jointLimitRisk = (currentShoulderDist > activeMaxReachMeters * 0.92) ? 0.12 : 0.03;
            c.uncertaintyCost = est.positionUncertaintyMeters;
            candidates_.push_back(evaluateCandidateCost(c, cond));
        }
    }

    // Candidate B: SingleStepAndReach (if 1 step brings target within comfortable reach)
    if (walkStandDist > 0.05 && walkStandDist <= 0.34 * maxStrideRatio) {
        StrategyCandidate c{};
        c.kind = StrategyKind::SingleStepAndReach;
        c.chosenEffector = selectedEffector;
        c.reachabilityClass = targetReachClass;
        c.interceptPointWorldMeters = walkInterceptPos;
        c.interceptTimeSeconds = walkInterceptTime;
        c.standingTargetFloorMeters =
            computeStandingTargetForPoint(snap.selfPelvisPositionMeters, walkInterceptPos);
        c.navigationWaypointsFloorMeters = {c.standingTargetFloorMeters};
        c.desiredWalkSpeedMetersPerSecond = safeWalkSpeedMps;
        c.stepLengthScale = std::clamp(maxStrideRatio, 0.65, 1.15);
        c.estimatedSuccessProbability = 0.94;
        c.estimatedCompletionTimeSeconds =
            (1.6 + 1.4) / std::clamp(safeWalkSpeedMps / 0.50, 0.6, 1.3);
        c.estimatedEnergyCost = 0.38;
        c.fallRisk = 0.06 / std::clamp(minLegSupportCap, 0.45, 1.3);
        c.uncertaintyCost = est.positionUncertaintyMeters;
        candidates_.push_back(evaluateCandidateCost(c, cond));
    }

    // Evaluate direct path collision with static/dynamic obstacles using profile's swept volume
    const math::Vec3 directStandingGoal =
        computeStandingTargetForPoint(snap.selfPelvisPositionMeters, walkInterceptPos);
    double directPelvisClearance = 10.0;
    double directArmClearance = 10.0;
    double directCollisionRisk = 0.0;
    evaluateWholeBodyPathCollision(
        worldModel,
        pelvisXY,
        directStandingGoal,
        walkInterceptTime,
        directPelvisClearance,
        directArmClearance,
        directCollisionRisk,
        pelvisRadius,
        armSpanRadius);

    // Check if any obstacle blocks a straight hand reach near the target (Hand trajectory clearance)
    double handArcZ = 0.0;
    for (const ObservedObstacle& obs : worldModel.obstacles()) {
        const double dTargetObs = std::hypot(
            walkInterceptPos.x - obs.observedPositionMeters.x,
            walkInterceptPos.y - obs.observedPositionMeters.y);
        if (dTargetObs < 0.65 &&
            obs.observedPositionMeters.z + obs.halfExtentsMeters.z > walkInterceptPos.z - 0.15) {
            handArcZ = 0.16; // Arc hand over/around nearby obstacle
        }
    }

    // Candidate A2: CrouchAndReach (for low targets Z < 0.85 m where squatting + trunk pitch reaches)
    if (est.estimatedPositionMeters.z < 0.85) {
        StrategyCandidate c{};
        c.kind = StrategyKind::CrouchAndReach;
        c.chosenEffector = selectedEffector;
        c.reachabilityClass = targetReachClass;
        c.interceptPointWorldMeters = walkInterceptPos;
        c.interceptTimeSeconds = walkInterceptTime + 0.35;
        c.standingTargetFloorMeters =
            computeStandingTargetForPoint(snap.selfPelvisPositionMeters, walkInterceptPos);
        c.navigationWaypointsFloorMeters = {c.standingTargetFloorMeters};
        c.desiredWalkSpeedMetersPerSecond = safeWalkSpeedMps;
        c.stepLengthScale = std::clamp(maxStrideRatio, 0.65, 1.15);
        c.collisionRisk = directCollisionRisk;
        c.estimatedSuccessProbability = (c.collisionRisk > 0.5) ? 0.25 : 0.95;
        c.estimatedCompletionTimeSeconds = walkInterceptTime + 0.35;
        c.estimatedEnergyCost = 0.55 / std::clamp(minLegSupportCap, 0.5, 1.4);
        c.fallRisk = 0.09 / std::clamp(minLegSupportCap, 0.5, 1.4);
        c.uncertaintyCost = est.positionUncertaintyMeters;
        candidates_.push_back(evaluateCandidateCost(c, cond));
    }

    // Candidate C: WalkDirectAndReach (with automatic whole-body arm tuck & stride reduction if narrow)
    {
        StrategyCandidate c{};
        c.kind = StrategyKind::WalkDirectAndReach;
        c.chosenEffector = selectedEffector;
        c.reachabilityClass = targetReachClass;
        c.interceptPointWorldMeters = walkInterceptPos;
        c.interceptTimeSeconds = walkInterceptTime;
        c.standingTargetFloorMeters = directStandingGoal;
        c.navigationWaypointsFloorMeters = {directStandingGoal};
        c.desiredWalkSpeedMetersPerSecond = safeWalkSpeedMps;
        c.stepLengthScale = std::clamp(maxStrideRatio, 0.65, 1.15);
        c.handArcClearanceZMeters = handArcZ;

        if (directPelvisClearance >= 0.0 && directArmClearance < 0.05) {
            // Phase E: Narrow passage — pelvis can pass, so tuck arms, narrow stride, and rotate torso
            c.armSwingScale = 0.25;
            c.stepLengthScale = std::min(c.stepLengthScale, 0.80);
            c.torsoYawBiasRadians = 0.35;
            c.collisionRisk = 0.32;
        } else {
            c.collisionRisk = directCollisionRisk;
        }

        c.estimatedSuccessProbability = (c.collisionRisk > 0.5) ? 0.25 : 0.93;
        c.estimatedCompletionTimeSeconds = walkInterceptTime;
        c.estimatedEnergyCost =
            (0.35 + 0.05 * walkStandDist) / std::clamp(minLegSupportCap, 0.55, 1.35);
        c.fallRisk = 0.06 / std::clamp(minLegSupportCap, 0.50, 1.35);
        c.uncertaintyCost = est.positionUncertaintyMeters;
        candidates_.push_back(evaluateCandidateCost(c, cond));
    }

    // Candidate C2: JogDirectAndReach (~2.5 m/s adult standard jogging: balanced speed, moderate energy & safety)
    const double minJogDist = (profilePace > 1.20) ? 0.50 : 0.85;
    if (walkStandDist >= minJogDist) {
        StrategyCandidate c{};
        c.kind = StrategyKind::JogDirectAndReach;
        c.chosenEffector = selectedEffector;
        c.reachabilityClass = targetReachClass;
        c.interceptPointWorldMeters = jogInterceptPos;
        c.interceptTimeSeconds = jogInterceptTime;
        c.standingTargetFloorMeters =
            computeStandingTargetForPoint(snap.selfPelvisPositionMeters, jogInterceptPos);
        c.navigationWaypointsFloorMeters = {c.standingTargetFloorMeters};
        c.desiredWalkSpeedMetersPerSecond = jogSpeedMps;
        c.stepLengthScale = std::clamp(1.12 * maxStrideRatio, 0.70, 1.28);
        c.handArcClearanceZMeters = handArcZ;
        c.collisionRisk = directCollisionRisk * 1.08;
        const double weakLegPenalty = (minLegSupportCap < 0.55) ? (0.55 - minLegSupportCap) * 0.85 : 0.0;
        const double satPenalty = (currentSatRatio > 0.85) ? (currentSatRatio - 0.85) * 0.35 : 0.0;
        c.estimatedSuccessProbability =
            (c.collisionRisk > 0.5) ? 0.22 : std::max(0.45, 0.92 - weakLegPenalty);
        c.estimatedCompletionTimeSeconds = jogInterceptTime;
        c.estimatedEnergyCost =
            (0.60 + 0.06 * walkStandDist + satPenalty) / std::clamp(minLegSupportCap, 0.45, 1.35);
        c.fallRisk = std::min(0.95, 0.105 / std::clamp(minLegSupportCap, 0.40, 1.35) + weakLegPenalty);
        c.jointLimitRisk = 0.05 + weakLegPenalty * 0.5 + satPenalty;
        c.uncertaintyCost = est.positionUncertaintyMeters;
        candidates_.push_back(evaluateCandidateCost(c, cond));
    }

    // Candidate D: RunDirectAndReach (~3.7 m/s fast run: fastest completion for high urgency, higher energy & fall risk;
    // penalized when leg support capacity is weak or target is too close to warrant sprinting)
    const double minRunDist = (profilePace > 1.20) ? 0.80 : 1.10;
    if (walkStandDist >= minRunDist) {
        StrategyCandidate c{};
        c.kind = StrategyKind::RunDirectAndReach;
        c.chosenEffector = selectedEffector;
        c.reachabilityClass = targetReachClass;
        c.interceptPointWorldMeters = runInterceptPos;
        c.interceptTimeSeconds = runInterceptTime;
        c.standingTargetFloorMeters =
            computeStandingTargetForPoint(snap.selfPelvisPositionMeters, runInterceptPos);
        c.navigationWaypointsFloorMeters = {c.standingTargetFloorMeters};
        c.desiredWalkSpeedMetersPerSecond = maxRunSpeedMps;
        c.stepLengthScale = std::clamp(1.24 * maxStrideRatio, 0.72, 1.38);
        c.handArcClearanceZMeters = handArcZ;
        c.collisionRisk = directCollisionRisk * 1.15;
        const double weakLegPenalty = (minLegSupportCap < 0.65) ? (0.65 - minLegSupportCap) * 1.2 : 0.0;
        const double satPenalty = (currentSatRatio > 0.85) ? (currentSatRatio - 0.85) * 0.5 : 0.0;
        c.estimatedSuccessProbability =
            (c.collisionRisk > 0.5) ? 0.20 : std::max(0.35, 0.91 - weakLegPenalty);
        c.estimatedCompletionTimeSeconds = runInterceptTime;
        c.estimatedEnergyCost =
            (0.98 + 0.12 * walkStandDist + satPenalty) / std::clamp(minLegSupportCap, 0.45, 1.35);
        c.fallRisk = std::min(0.95, 0.15 / std::clamp(minLegSupportCap, 0.35, 1.35) + weakLegPenalty);
        c.jointLimitRisk = 0.07 + weakLegPenalty + satPenalty;
        c.uncertaintyCost = est.positionUncertaintyMeters;
        candidates_.push_back(evaluateCandidateCost(c, cond));
    }

    // Candidate E & F: DetourLeftAndReach (-Y) and DetourRightAndReach (+Y) around obstacles (Phase D & F)
    if (!worldModel.obstacles().empty()) {
        const ObservedObstacle& primaryObs = worldModel.obstacles().front();
        // If agent has already walked past the obstacle in X, detour waypoints are already cleared
        const bool alreadyPastObstacle =
            (pelvisXY.x > primaryObs.observedPositionMeters.x + primaryObs.halfExtentsMeters.x + 0.05);
        const double detourMargin = primaryObs.halfExtentsMeters.y + armSpanRadius + 0.04;

        for (bool detourLeft : {true, false}) {
            const double sideSign = detourLeft ? -1.0 : 1.0;
            const double lateralY = primaryObs.observedPositionMeters.y + sideSign * detourMargin;
            const math::Vec3 wpEntry{
                primaryObs.observedPositionMeters.x - primaryObs.halfExtentsMeters.x - 0.15,
                lateralY,
                0.0};
            const math::Vec3 wpExit{
                primaryObs.observedPositionMeters.x + primaryObs.halfExtentsMeters.x + 0.15,
                lateralY,
                0.0};

            double leg1Pelvis = 10.0, leg1Arm = 10.0, leg1Risk = 0.0;
            double leg2Pelvis = 10.0, leg2Arm = 10.0, leg2Risk = 0.0;
            double leg3Pelvis = 10.0, leg3Arm = 10.0, leg3Risk = 0.0;
            evaluateWholeBodyPathCollision(
                worldModel, pelvisXY, wpEntry, walkInterceptTime * 0.33, leg1Pelvis, leg1Arm, leg1Risk, pelvisRadius, armSpanRadius);
            evaluateWholeBodyPathCollision(
                worldModel, wpEntry, wpExit, walkInterceptTime * 0.34, leg2Pelvis, leg2Arm, leg2Risk, pelvisRadius, armSpanRadius);
            evaluateWholeBodyPathCollision(
                worldModel, wpExit, directStandingGoal, walkInterceptTime * 0.33, leg3Pelvis, leg3Arm, leg3Risk, pelvisRadius, armSpanRadius);

            StrategyCandidate c{};
            c.kind = detourLeft ? StrategyKind::DetourLeftAndReach : StrategyKind::DetourRightAndReach;
            c.chosenEffector = selectedEffector;
            c.reachabilityClass = targetReachClass;
            c.interceptPointWorldMeters = walkInterceptPos;
            c.interceptTimeSeconds = walkInterceptTime + 0.65;
            c.standingTargetFloorMeters = directStandingGoal;
            if (alreadyPastObstacle) {
                c.navigationWaypointsFloorMeters = {directStandingGoal};
            } else {
                c.navigationWaypointsFloorMeters = {wpExit, directStandingGoal};
            }
            c.desiredWalkSpeedMetersPerSecond =
                (cond.urgency > 0.78 && cond.allowRunning && minLegSupportCap >= 0.70)
                    ? std::min(jogSpeedMps * 0.90, maxRunSpeedMps)
                    : safeWalkSpeedMps;
            c.stepLengthScale = std::clamp(maxStrideRatio, 0.65, 1.15);
            c.handArcClearanceZMeters = handArcZ;

            const double minPelv = std::min({leg1Pelvis, leg2Pelvis, leg3Pelvis});
            const double minArm = std::min({leg1Arm, leg2Arm, leg3Arm});
            if (minPelv >= 0.0 && minArm < 0.05) {
                c.armSwingScale = 0.30;
                c.stepLengthScale = std::min(c.stepLengthScale, 0.85);
                c.torsoYawBiasRadians = 0.30;
                c.collisionRisk = 0.06;
            } else {
                c.collisionRisk = std::max({leg1Risk, leg2Risk, leg3Risk});
            }

            const double detourDist =
                std::hypot(wpExit.x - pelvisXY.x, wpExit.y - pelvisXY.y) +
                std::hypot(directStandingGoal.x - wpExit.x, directStandingGoal.y - wpExit.y);
            c.estimatedSuccessProbability = (c.collisionRisk < 0.25) ? 0.93 : 0.45;
            c.estimatedCompletionTimeSeconds =
                0.35 + detourDist / std::max(0.25, c.desiredWalkSpeedMetersPerSecond) + 0.85;
            c.estimatedEnergyCost = (0.55 + 0.12 * detourDist) / std::clamp(minLegSupportCap, 0.55, 1.35);
            c.fallRisk = 0.07 / std::clamp(minLegSupportCap, 0.50, 1.35);
            c.uncertaintyCost = est.positionUncertaintyMeters;
            candidates_.push_back(evaluateCandidateCost(c, cond));
        }

        // Candidate G: WaitAndIntercept (only when a moving obstacle blocks the direct path)
        if (primaryObs.isDynamic && directCollisionRisk > 0.25) {
            const double waitSeconds = 1.2;
            const math::Vec3 delayedTargetPos =
                worldModel.predictTargetPosition(walkInterceptTime + waitSeconds);
            const math::Vec3 delayedStandGoal =
                computeStandingTargetForPoint(snap.selfPelvisPositionMeters, delayedTargetPos);
            StrategyCandidate c{};
            c.kind = StrategyKind::WaitAndIntercept;
            c.chosenEffector = selectedEffector;
            c.reachabilityClass = targetReachClass;
            c.interceptPointWorldMeters = delayedTargetPos;
            c.interceptTimeSeconds = walkInterceptTime + waitSeconds;
            c.standingTargetFloorMeters = delayedStandGoal;
            c.navigationWaypointsFloorMeters = {delayedStandGoal};
            c.desiredWalkSpeedMetersPerSecond = std::min(0.38, safeWalkSpeedMps);
            c.stepLengthScale = std::clamp(maxStrideRatio, 0.65, 1.10);
            c.collisionRisk = 0.04;
            c.estimatedSuccessProbability = 0.90;
            c.estimatedCompletionTimeSeconds = walkInterceptTime + waitSeconds;
            c.estimatedEnergyCost = 0.48;
            c.fallRisk = 0.05;
            c.uncertaintyCost = est.positionUncertaintyMeters;
            candidates_.push_back(evaluateCandidateCost(c, cond));
        }
    }

    // Sort candidates by totalEvaluatedCost ascending
    std::sort(
        candidates_.begin(),
        candidates_.end(),
        [](const StrategyCandidate& a, const StrategyCandidate& b) {
            return a.totalEvaluatedCost < b.totalEvaluatedCost;
        });

    if (candidates_.empty()) {
        StrategyCandidate unreachable{};
        unreachable.kind = StrategyKind::Unreachable;
        unreachable.violatesHardConstraint = true;
        activeStrategy_ = unreachable;
        hasActiveStrategy_ = true;
        return;
    }

    const StrategyCandidate& bestCandidate = candidates_.front();

    // Replanning & Hysteresis check (Section: Replanning)
    if (!hasActiveStrategy_) {
        activeStrategy_ = bestCandidate;
        hasActiveStrategy_ = true;
        lastStrategySwitchTimeSeconds_ = currentSimTimeSeconds;
        lastPlannedInterceptMeters_ = bestCandidate.interceptPointWorldMeters;
        ++replanCount_;
        lastReplanReason_ = "InitialPlan";
        return;
    }

    // Check if the current active strategy kind is still in candidates_
    const auto currentIt = std::find_if(
        candidates_.begin(),
        candidates_.end(),
        [&](const StrategyCandidate& c) { return c.kind == activeStrategy_.kind; });

    const double interceptShift =
        math::length(bestCandidate.interceptPointWorldMeters - lastPlannedInterceptMeters_);
    const bool holdExpired =
        (currentSimTimeSeconds - lastStrategySwitchTimeSeconds_) >= kMinStrategyHoldDurationSeconds;

    const double effSwitchHysteresis =
        ((activeStrategy_.kind == StrategyKind::JogDirectAndReach ||
          activeStrategy_.kind == StrategyKind::RunDirectAndReach) &&
         bestCandidate.kind == StrategyKind::WalkDirectAndReach &&
         currentIt != candidates_.end() && currentIt->collisionRisk < 0.25)
            ? 0.48
            : kStrategySwitchHysteresisCost;

    if (currentIt == candidates_.end() || currentIt->violatesHardConstraint) {
        activeStrategy_ = bestCandidate;
        lastStrategySwitchTimeSeconds_ = currentSimTimeSeconds;
        lastPlannedInterceptMeters_ = bestCandidate.interceptPointWorldMeters;
        ++replanCount_;
        lastReplanReason_ = "PreviousStrategyInvalidated";
    } else if (bestCandidate.kind != activeStrategy_.kind && holdExpired &&
               (bestCandidate.totalEvaluatedCost + effSwitchHysteresis <
                currentIt->totalEvaluatedCost)) {
        activeStrategy_ = bestCandidate;
        lastStrategySwitchTimeSeconds_ = currentSimTimeSeconds;
        lastPlannedInterceptMeters_ = bestCandidate.interceptPointWorldMeters;
        ++replanCount_;
        lastReplanReason_ = "BetterStrategyFound";
    } else {
        // Keep the current strategy kind, but smoothly update its intercept point & waypoints
        if (interceptShift > 0.08) {
            ++replanCount_;
            lastReplanReason_ = "TargetOrObstacleMoved";
            lastPlannedInterceptMeters_ = currentIt->interceptPointWorldMeters;
        }
        activeStrategy_ = *currentIt;
    }
}

JsonValue StrategyAndMotionPlanner::toJson() const {
    JsonArray candArray;
    for (const StrategyCandidate& c : candidates_) {
        JsonObject cObj;
        cObj["kind"] = JsonValue(std::string(strategyKindToString(c.kind)));
        cObj["totalCost"] = JsonValue(c.totalEvaluatedCost);
        cObj["successProbability"] = JsonValue(c.estimatedSuccessProbability);
        cObj["completionTimeSeconds"] = JsonValue(c.estimatedCompletionTimeSeconds);
        cObj["energyCost"] = JsonValue(c.estimatedEnergyCost);
        cObj["collisionRisk"] = JsonValue(c.collisionRisk);
        cObj["fallRisk"] = JsonValue(c.fallRisk);
        cObj["violatesHardConstraint"] = JsonValue(c.violatesHardConstraint);
        candArray.push_back(JsonValue(std::move(cObj)));
    }

    JsonArray wpArray;
    for (const math::Vec3& wp : activeStrategy_.navigationWaypointsFloorMeters) {
        wpArray.push_back(vec3ToJson(wp));
    }

    JsonObject activeObj;
    activeObj["kind"] = JsonValue(std::string(strategyKindToString(activeStrategy_.kind)));
    activeObj["chosenEffector"] =
        JsonValue(activeStrategy_.chosenEffector == EffectorType::LeftHand ? "left_hand" : "right_hand");
    activeObj["reachabilityClass"] =
        JsonValue(std::string(reachabilityClassToString(activeStrategy_.reachabilityClass)));
    activeObj["interceptPointWorld"] = vec3ToJson(activeStrategy_.interceptPointWorldMeters);
    activeObj["interceptTimeSeconds"] = JsonValue(activeStrategy_.interceptTimeSeconds);
    activeObj["standingTargetFloor"] = vec3ToJson(activeStrategy_.standingTargetFloorMeters);
    activeObj["waypoints"] = JsonValue(std::move(wpArray));
    activeObj["desiredWalkSpeedMps"] = JsonValue(activeStrategy_.desiredWalkSpeedMetersPerSecond);
    activeObj["armSwingScale"] = JsonValue(activeStrategy_.armSwingScale);
    activeObj["stepLengthScale"] = JsonValue(activeStrategy_.stepLengthScale);
    activeObj["torsoYawBiasRadians"] = JsonValue(activeStrategy_.torsoYawBiasRadians);
    activeObj["handArcClearanceZMeters"] = JsonValue(activeStrategy_.handArcClearanceZMeters);
    activeObj["totalCost"] = JsonValue(activeStrategy_.totalEvaluatedCost);

    JsonObject obj;
    obj["activeStrategy"] = JsonValue(std::move(activeObj));
    obj["candidates"] = JsonValue(std::move(candArray));
    obj["replanCount"] = JsonValue(replanCount_);
    obj["recoveryCount"] = JsonValue(recoveryCount_);
    obj["lastReplanReason"] = JsonValue(lastReplanReason_);
    return JsonValue(std::move(obj));
}

} // namespace human_sim::agent
