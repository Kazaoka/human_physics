#include "sim/full_body_stand.hpp"
#include "math/numeric.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace human_sim {

namespace {

using math::Quaternion;
using math::Vec3;

enum BodyIndex : std::size_t {
    kPelvis = 0,
    kSpineLower = 1,
    kSpineUpper = 2,
    kHead = 3,
    kUpperArmLeft = 4,
    kLowerArmLeft = 5,
    kHandLeft = 6,
    kUpperArmRight = 7,
    kLowerArmRight = 8,
    kHandRight = 9,
    kUpperLegLeft = 10,
    kLowerLegLeft = 11,
    kFootLeft = 12,
    kUpperLegRight = 13,
    kLowerLegRight = 14,
    kFootRight = 15
};

enum JointIndex : std::size_t {
    kJointSpineLower = 0,
    kJointSpineUpper = 1,
    kJointNeck = 2,
    kJointShoulderLeft = 3,
    kJointElbowLeft = 4,
    kJointWristLeft = 5,
    kJointShoulderRight = 6,
    kJointElbowRight = 7,
    kJointWristRight = 8,
    kJointHipLeft = 9,
    kJointKneeLeft = 10,
    kJointAnkleLeft = 11,
    kJointHipRight = 12,
    kJointKneeRight = 13,
    kJointAnkleRight = 14
};

physics::FloorContactParams makeContactParams(const PhysicsConfig& physics) {
    physics::FloorContactParams params;
    params.restitution = 0.05;
    params.restitutionThresholdMetersPerSecond = physics.restitutionThresholdMetersPerSecond;
    params.friction = std::max(0.8, physics.friction);
    params.contactDistanceMeters = physics.contactDistanceMeters;
    params.contactSlopMeters = physics.contactSlopMeters;
    params.positionCorrectionBaumgarte = physics.positionCorrectionBaumgarte;
    params.solverIterations = 2;
    return params;
}

std::vector<Vec3> makeFootLocalCorners(const BodyDimensionsConfig& dims) {
    const double hx = (dims.footBackMeters + dims.footFrontMeters) * 0.5;
    const double hy = 0.045;
    const double hz = dims.footHalfThicknessMeters;
    std::vector<Vec3> corners;
    corners.reserve(8);
    for (int i = 0; i < 8; ++i) {
        corners.push_back(Vec3{
            (i & 1) != 0 ? hx : -hx,
            (i & 2) != 0 ? hy : -hy,
            (i & 4) != 0 ? hz : -hz});
    }
    return corners;
}

// Computes orientation error vector in world frame that drives currentOrientation toward targetOrientation.
Vec3 orientationErrorToTargetWorld(
    const Quaternion& currentOrientation,
    const Quaternion& targetOrientation) noexcept {
    // q_err = target * current^-1
    const Quaternion qErr = targetOrientation * currentOrientation.conjugate();
    const double sign = qErr.w >= 0.0 ? 2.0 : -2.0;
    return Vec3{sign * qErr.x, sign * qErr.y, sign * qErr.z};
}

Quaternion makeYawPitchQuaternion(double yawZRadians, double pitchYRadians) noexcept {
    const Quaternion qYaw =
        Quaternion::fromAxisAngle(Vec3{0.0, 0.0, 1.0}, yawZRadians).value_or(Quaternion::identity());
    const Quaternion qPitch =
        Quaternion::fromAxisAngle(Vec3{0.0, 1.0, 0.0}, pitchYRadians).value_or(Quaternion::identity());
    return (qYaw * qPitch).normalized().value_or(Quaternion::identity());
}

Quaternion makeYawPitchRollQuaternion(
    double yawZRadians,
    double pitchYRadians,
    double rollXRadians) noexcept {
    const Quaternion qYaw =
        Quaternion::fromAxisAngle(Vec3{0.0, 0.0, 1.0}, yawZRadians).value_or(Quaternion::identity());
    const Quaternion qPitch =
        Quaternion::fromAxisAngle(Vec3{0.0, 1.0, 0.0}, pitchYRadians).value_or(Quaternion::identity());
    const Quaternion qRoll =
        Quaternion::fromAxisAngle(Vec3{1.0, 0.0, 0.0}, rollXRadians).value_or(Quaternion::identity());
    return (qYaw * qPitch * qRoll).normalized().value_or(Quaternion::identity());
}

double wrapAnglePi(double angleRadians) noexcept {
    while (angleRadians > math::kPi) {
        angleRadians -= 2.0 * math::kPi;
    }
    while (angleRadians < -math::kPi) {
        angleRadians += 2.0 * math::kPi;
    }
    return angleRadians;
}

void computeYawPitchInFrame(
    const Quaternion& frameOrientation,
    const Vec3& originWorld,
    const Vec3& targetWorld,
    double& outYawRad,
    double& outPitchRad) noexcept {
    const Vec3 deltaWorld = targetWorld - originWorld;
    const Vec3 localDir =
        math::tryNormalize(frameOrientation.conjugate().rotate(deltaWorld))
            .value_or(Vec3{1.0, 0.0, 0.0});
    outYawRad = std::atan2(localDir.y, localDir.x);
    // Positive pitch about +Y tilts local +X downward (-Z): sin(pitch) = -localDir.z
    outPitchRad = std::atan2(-localDir.z, std::hypot(localDir.x, localDir.y));
}

// Builds a unit quaternion whose local -Z axis (the limb's proximal-to-distal axis)
// aligns with segmentAxisUnitWorld, and whose local +Y axis aligns with bendPlaneNormal
// (matching makeYawPitchQuaternion's lateral hinge axis so walking -> reaching transitions
// have zero axial twist discontinuity and the elbow never flips through a reverse bend!).
Quaternion orientationFromLimbAxis(
    const Vec3& segmentAxisUnitWorld,
    const Vec3& poleHintWorld) noexcept {
    const Vec3 zAxis = -segmentAxisUnitWorld;
    Vec3 yAxis = math::tryNormalize(poleHintWorld - zAxis * math::dot(poleHintWorld, zAxis))
                     .value_or(Vec3{0.0, 1.0, 0.0});
    const Vec3 xAxis = math::tryNormalize(math::cross(yAxis, zAxis))
                           .value_or(Vec3{1.0, 0.0, 0.0});
    yAxis = math::cross(zAxis, xAxis);

    // Rotation matrix whose columns are xAxis, yAxis, zAxis -> convert to Quaternion
    const double m00 = xAxis.x, m01 = yAxis.x, m02 = zAxis.x;
    const double m10 = xAxis.y, m11 = yAxis.y, m12 = zAxis.y;
    const double m20 = xAxis.z, m21 = yAxis.z, m22 = zAxis.z;
    const double trace = m00 + m11 + m22;
    Quaternion q{};
    if (trace > 0.0) {
        const double s = std::sqrt(trace + 1.0) * 2.0;
        q.w = 0.25 * s;
        q.x = (m21 - m12) / s;
        q.y = (m02 - m20) / s;
        q.z = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
        const double s = std::sqrt(1.0 + m00 - m11 - m22) * 2.0;
        q.w = (m21 - m12) / s;
        q.x = 0.25 * s;
        q.y = (m01 + m10) / s;
        q.z = (m02 + m20) / s;
    } else if (m11 > m22) {
        const double s = std::sqrt(1.0 + m11 - m00 - m22) * 2.0;
        q.w = (m02 - m20) / s;
        q.x = (m01 + m10) / s;
        q.y = 0.25 * s;
        q.z = (m12 + m21) / s;
    } else {
        const double s = std::sqrt(1.0 + m22 - m00 - m11) * 2.0;
        q.w = (m10 - m01) / s;
        q.x = (m02 + m20) / s;
        q.y = (m12 + m21) / s;
        q.z = 0.25 * s;
    }
    return q.normalized().value_or(Quaternion::identity());
}

} // namespace

std::string_view stepSubPhaseToString(StepSubPhase phase) noexcept {
    switch (phase) {
        case StepSubPhase::None:
            return "None";
        case StepSubPhase::ShiftWeight:
            return "ShiftWeight";
        case StepSubPhase::LiftFoot:
            return "LiftFoot";
        case StepSubPhase::SwingFoot:
            return "SwingFoot";
        case StepSubPhase::PlaceFoot:
            return "PlaceFoot";
        case StepSubPhase::TransferWeight:
            return "TransferWeight";
    }
    return "Unknown";
}

std::string_view locomotionGaitToString(LocomotionGait gait) noexcept {
    switch (gait) {
        case LocomotionGait::Walk:
            return "Walk";
        case LocomotionGait::Jog:
            return "Jog";
        case LocomotionGait::Run:
            return "Run";
    }
    return "Walk";
}

std::vector<Vec3> makeHandLocalSamplePoints(double handLengthMeters, double handHalfThicknessMeters) {
    const double halfLen = handLengthMeters * 0.5;
    const double r = std::max(0.012, handHalfThicknessMeters);
    return {
        Vec3{0.0, 0.0, 0.0},          // 掌中心
        Vec3{0.0, 0.0, -halfLen},     // 指先
        Vec3{0.0, 0.0, halfLen * 0.6},// 手首側（掌底）
        Vec3{r, 0.0, -halfLen * 0.3}, // 掌前縁
        Vec3{-r, 0.0, -halfLen * 0.3} // 掌後縁
    };
}

FullBodyStandScenario::FullBodyStandScenario(const SimulatorConfig& config, Logger& logger)
    : config_(config),
      logger_(logger),
      dims_(config.body),
      fbConfig_(config.fullBodyStand),
      profile_(agent::makeAverageSymmetricProfile(config)),
      floorSolver_(makeContactParams(config.physics)),
      footLocalCorners_(makeFootLocalCorners(config.body)),
      worldContactSolver_(makeContactParams(config.physics)),
      handLocalSamplePoints_(makeHandLocalSamplePoints(
        config.body.handLengthMeters, config.body.limbHalfThicknessMeters)) {
    reset();
}

bool FullBodyStandScenario::setHumanProfile(
    const agent::HumanProfile& profile,
    std::string& outError) {
    if (!agent::validateHumanProfile(profile, outError)) {
        logger_.warning("FullBodyStandScenario", "Rejected invalid HumanProfile: " + outError);
        return false;
    }
    profile_ = profile;
    fbConfig_ = config_.fullBodyStand;
    const double paceScale = std::clamp(profile_.behavior.paceScale, 0.45, 1.55);
    if (paceScale > 1.20) {
        fbConfig_.headDelaySeconds = 0.03;
        fbConfig_.chestDelaySeconds = 0.06;
        fbConfig_.armExtendDelaySeconds = 0.08;
        fbConfig_.handApproachSpeedMetersPerSecond = 0.62;
    } else if (paceScale < 0.75) {
        fbConfig_.headDelaySeconds = 0.22;
        fbConfig_.chestDelaySeconds = 0.44;
        fbConfig_.armExtendDelaySeconds = 0.60;
        fbConfig_.handApproachSpeedMetersPerSecond = 0.16;
    }
    reset();
    return true;
}

void FullBodyStandScenario::reset() {
    simulationTimeSeconds_ = 0.0;
    hasError_ = false;
    errorDetail_.clear();
    pushRemainingSeconds_ = 0.0;
    pushForceNewtons_ = Vec3{};
    leftFootContacts_.clear();
    rightFootContacts_.clear();

    hasLookTarget_ = false;
    targetElapsedSeconds_ = 0.0;
    leftEyeYawInHeadRad_ = 0.0;
    leftEyePitchInHeadRad_ = 0.0;
    rightEyeYawInHeadRad_ = 0.0;
    rightEyePitchInHeadRad_ = 0.0;
    bodyYawRad_ = 0.0;
    desiredBodyYawRad_ = 0.0;
    desiredPelvisOrientation_ = Quaternion::identity();
    desiredSpineLowerOrientation_ = Quaternion::identity();
    desiredSpineUpperOrientation_ = Quaternion::identity();
    desiredHeadOrientation_ = Quaternion::identity();
    desiredUpperArmLeftOrientation_ = Quaternion::identity();
    desiredLowerArmLeftOrientation_ = Quaternion::identity();
    desiredHandLeftOrientation_ = Quaternion::identity();
    desiredUpperArmRightOrientation_ = Quaternion::identity();
    desiredLowerArmRightOrientation_ = Quaternion::identity();
    desiredHandRightOrientation_ = Quaternion::identity();
    targetReachableWithoutWalking_ = false;
    isHoldingTarget_ = false;
    wasReachingRightArm_ = false;
    reachMotionElapsedSeconds_ = 0.0;
    smoothedElbowPoleWorld_ = Vec3{0.0, 0.15, -0.98};
    rightPalmAngleErrorRad_ = 0.0;
    stepLengthScale_ = 1.0;
    armSwingScale_ = 1.0;
    smoothedLegSplitMeters_ = 0.0;
    smoothedLegSplitVelMps_ = 0.0;
    smoothedGaitTwistEnv_ = 0.0;
    locomotionHeadingDecouple_ = 0.0;
    pelvisGaitYawRad_ = 0.0;
    thoraxGaitYawRad_ = 0.0;
    spineUpperYawRad_ = 0.0;
    handArcClearanceZMeters_ = 0.0;
    crouchDepthMeters_ = 0.0;
    desiredCrouchDepthMeters_ = 0.0;
    crouchVelMps_ = 0.0;
    standUpImpulseEnv_ = 0.0;
    turnArmPrepSigned_ = 0.0;
    smoothedBankRollRad_ = 0.0;
    smoothedPelvicListRollRad_ = 0.0;
    leftArmCrossBodyYawRad_ = 0.0;
    rightArmCrossBodyYawRad_ = 0.0;
    prevFwdComSpeedMps_ = 0.0;
    followThroughPitchRad_ = 0.0;
    followThroughVelRadPerSec_ = 0.0;
    tipToeStretchMeters_ = 0.0;
    breathingPhaseRad_ = 0.0;
    smoothedHeadWorldYawRad_ = 0.0;
    smoothedHeadPitchRad_ = 0.0;
    stepSubPhase_ = StepSubPhase::None;
    swingRightFoot_ = true;
    stepPhaseElapsedSeconds_ = 0.0;
    hasStandingTarget_ = false;
    walkingActive_ = false;
    deceleratingWalk_ = false;
    stabilizingAfterWalk_ = false;
    walkCompletedAndStable_ = true;
    nextWalkSwingRight_ = true;
    isContinuousGaitStep_ = false;
    isFirstWalkStep_ = true;
    isFinalClosingStep_ = false;
    isTurnInPlaceStep_ = false;
    inFlightPhase_ = false;
    requestedGait_ = LocomotionGait::Walk;
    activeGait_ = LocomotionGait::Walk;
    desiredLocomotionSpeedMps_ = 1.25;
    currentStepCruiseSpeedMps_ = 1.25;
    continuousSwingDurationSeconds_ = 0.40;
    continuousSwingElapsedSeconds_ = 0.0;
    smoothedGaitBlend_ = 0.0;
    dynamicStepComOffsetZ_ = 0.0;
    nominalComVelZ_ = 0.0;
    desiredLeftFootPitchRad_ = 0.0;
    desiredRightFootPitchRad_ = 0.0;
    stepComStartXY_ = Vec3{};
    stepComEndXY_ = Vec3{};
    nominalComVelXY_ = Vec3{};
    stabilizeHoldElapsedSeconds_ = 0.0;
    postWalkSettleTimerSeconds_ = 0.0;
    standingTargetFloorMeters_ = Vec3{};
    isTimedOut_ = false;
    timeoutReason_.clear();
    initialTargetHorizDistMeters_ = 0.0;
    bestProgressDistMeters_ = 1e9;
    noProgressElapsedSeconds_ = 0.0;

    const auto& morph = profile_.morphology;
    // Sync dims_ from morph so any shared helpers see the profile's dimensions
    dims_.hipWidthMeters = morph.hipSpacingMeters;
    dims_.shoulderWidthMeters = morph.shoulderSpacingMeters;
    dims_.shoulderDropMeters = morph.shoulderDropMeters;
    dims_.footBackMeters = morph.footBackMeters;
    dims_.footFrontMeters = morph.footFrontMeters;
    dims_.eyeForwardOffsetMeters = morph.eyeForwardOffsetMeters;
    dims_.eyeSeparationMeters = morph.eyeSeparationMeters;
    dims_.spineLowerLengthMeters = morph.segment(agent::BodyPartId::SpineLower).lengthMeters;
    dims_.spineUpperLengthMeters = morph.segment(agent::BodyPartId::SpineUpper).lengthMeters;
    dims_.headLengthMeters = morph.segment(agent::BodyPartId::Head).lengthMeters;
    dims_.upperArmLengthMeters = morph.segment(agent::BodyPartId::RightUpperArm).lengthMeters;
    dims_.lowerArmLengthMeters = morph.segment(agent::BodyPartId::RightLowerArm).lengthMeters;
    dims_.handLengthMeters = morph.segment(agent::BodyPartId::RightHand).lengthMeters;
    dims_.upperLegLengthMeters = morph.segment(agent::BodyPartId::RightUpperLeg).lengthMeters;
    dims_.lowerLegLengthMeters = morph.segment(agent::BodyPartId::RightLowerLeg).lengthMeters;
    dims_.footHalfThicknessMeters = morph.segment(agent::BodyPartId::RightFoot).lengthMeters * 0.5;
    dims_.limbHalfThicknessMeters = morph.segment(agent::BodyPartId::RightUpperArm).widthMeters * 0.5;
    dims_.torsoHalfThicknessMeters = morph.segment(agent::BodyPartId::SpineLower).depthMeters * 0.5;
    dims_.headHalfThicknessMeters = morph.segment(agent::BodyPartId::Head).widthMeters * 0.5;

    footLocalCorners_ = makeFootLocalCorners(dims_);

    const double leftFootH = morph.segment(agent::BodyPartId::LeftFoot).lengthMeters;
    const double rightFootH = morph.segment(agent::BodyPartId::RightFoot).lengthMeters;
    const double leftLegH = morph.leftLegLengthMeters();
    const double rightLegH = morph.rightLegLengthMeters();
    const double hipZ = std::max(leftFootH + leftLegH, rightFootH + rightLegH);
    const double hipHalfY = morph.hipSpacingMeters * 0.5;
    const double shoulderHalfY = morph.shoulderSpacingMeters * 0.5;

    const double spineLowerLen = morph.segment(agent::BodyPartId::SpineLower).lengthMeters;
    const double spineUpperLen = morph.segment(agent::BodyPartId::SpineUpper).lengthMeters;
    const double headLen = morph.segment(agent::BodyPartId::Head).lengthMeters;
    const double spineLowerBottomZ = hipZ;
    const double spineLowerTopZ = spineLowerBottomZ + spineLowerLen;
    const double spineUpperTopZ = spineLowerTopZ + spineUpperLen;
    const double shoulderZ = spineUpperTopZ - morph.shoulderDropMeters;

    const double ankleLocalXOnFoot = (morph.footBackMeters - morph.footFrontMeters) * 0.5;
    const double footCenterX = -ankleLocalXOnFoot;
    targetPelvisZMeters_ = hipZ;

    auto createBodyFromProfile = [&](std::size_t idx, agent::BodyPartId partId, const Vec3& pos) {
        const auto& seg = morph.segment(partId);
        std::string inertiaErr;
        const auto diagInertiaOpt = agent::computeSegmentPrincipalInertiaKgM2(seg, inertiaErr);
        if (!diagInertiaOpt.has_value()) {
            hasError_ = true;
            errorDetail_ = "Failed to compute segment inertia for " +
                           std::string(agent::bodyPartIdToString(partId)) + ": " + inertiaErr;
            return;
        }
        physics::RigidBody b{};
        b.position = pos;
        b.orientation = Quaternion::identity();
        b.mass = seg.massKg;
        b.inverseMass = 1.0 / seg.massKg;
        b.inertiaLocal = *diagInertiaOpt;
        b.inverseInertiaLocal = Vec3{
            1.0 / diagInertiaOpt->x,
            1.0 / diagInertiaOpt->y,
            1.0 / diagInertiaOpt->z};
        bodies_[idx] = b;
    };

    createBodyFromProfile(kPelvis, agent::BodyPartId::Pelvis, Vec3{0.0, 0.0, hipZ});
    createBodyFromProfile(
        kSpineLower,
        agent::BodyPartId::SpineLower,
        Vec3{0.0, 0.0, spineLowerBottomZ + spineLowerLen * 0.5});
    createBodyFromProfile(
        kSpineUpper,
        agent::BodyPartId::SpineUpper,
        Vec3{0.0, 0.0, spineLowerTopZ + spineUpperLen * 0.5});
    createBodyFromProfile(
        kHead,
        agent::BodyPartId::Head,
        Vec3{0.0, 0.0, spineUpperTopZ + headLen * 0.5});

    auto initArm = [&](double ySign,
                       std::size_t uIdx,
                       std::size_t lIdx,
                       std::size_t hIdx,
                       agent::BodyPartId uPart,
                       agent::BodyPartId lPart,
                       agent::BodyPartId hPart) {
        const double y = ySign * shoulderHalfY;
        const double uLen = morph.segment(uPart).lengthMeters;
        const double lLen = morph.segment(lPart).lengthMeters;
        const double hLen = morph.segment(hPart).lengthMeters;
        const double elbowZ = shoulderZ - uLen;
        const double wristZ = elbowZ - lLen;
        createBodyFromProfile(uIdx, uPart, Vec3{0.0, y, shoulderZ - uLen * 0.5});
        createBodyFromProfile(lIdx, lPart, Vec3{0.0, y, elbowZ - lLen * 0.5});
        createBodyFromProfile(hIdx, hPart, Vec3{0.0, y, wristZ - hLen * 0.5});
    };
    initArm(
        -1.0,
        kUpperArmLeft,
        kLowerArmLeft,
        kHandLeft,
        agent::BodyPartId::LeftUpperArm,
        agent::BodyPartId::LeftLowerArm,
        agent::BodyPartId::LeftHand);
    initArm(
        1.0,
        kUpperArmRight,
        kLowerArmRight,
        kHandRight,
        agent::BodyPartId::RightUpperArm,
        agent::BodyPartId::RightLowerArm,
        agent::BodyPartId::RightHand);

    auto initLeg = [&](double ySign,
                       std::size_t uIdx,
                       std::size_t lIdx,
                       std::size_t fIdx,
                       agent::BodyPartId uPart,
                       agent::BodyPartId lPart,
                       agent::BodyPartId fPart) {
        const double y = ySign * hipHalfY;
        const double uLen = morph.segment(uPart).lengthMeters;
        const double lLen = morph.segment(lPart).lengthMeters;
        const double fLenZ = morph.segment(fPart).lengthMeters;
        const double kneeZSide = hipZ - uLen;
        createBodyFromProfile(uIdx, uPart, Vec3{0.0, y, hipZ - uLen * 0.5});
        createBodyFromProfile(lIdx, lPart, Vec3{0.0, y, kneeZSide - lLen * 0.5});
        createBodyFromProfile(fIdx, fPart, Vec3{footCenterX, y, fLenZ * 0.5});
    };
    initLeg(
        -1.0,
        kUpperLegLeft,
        kLowerLegLeft,
        kFootLeft,
        agent::BodyPartId::LeftUpperLeg,
        agent::BodyPartId::LeftLowerLeg,
        agent::BodyPartId::LeftFoot);
    initLeg(
        1.0,
        kUpperLegRight,
        kLowerLegRight,
        kFootRight,
        agent::BodyPartId::RightUpperLeg,
        agent::BodyPartId::RightLowerLeg,
        agent::BodyPartId::RightFoot);

    initialLeftFootPos_ = bodies_[kFootLeft].position;
    initialRightFootPos_ = bodies_[kFootRight].position;
    desiredLeftFootPosWorld_ = initialLeftFootPos_;
    desiredRightFootPosWorld_ = initialRightFootPos_;
    desiredLeftFootVelWorld_ = Vec3{};
    desiredRightFootVelWorld_ = Vec3{};
    swingStartFootPosWorld_ = initialRightFootPos_;
    nextFootTargetWorld_ = initialRightFootPos_;
    swingStartFootYawRad_ = 0.0;
    nextFootTargetYawRad_ = 0.0;
    leftFootYawRad_ = 0.0;
    rightFootYawRad_ = 0.0;
    desiredLeftFootYawRad_ = 0.0;
    desiredRightFootYawRad_ = 0.0;

    joints_.clear();
    jointBodyPairs_.clear();
    joints_.reserve(kJointCount);
    jointBodyPairs_.reserve(kJointCount);

    auto addJoint = [&](std::size_t parentIdx,
                        std::size_t childIdx,
                        agent::JointId jId,
                        const Vec3& parentAnchor,
                        const Vec3& childAnchor,
                        double kp,
                        double kd) {
        const auto& jStrength = profile_.strength.joint(jId).flexionExtension;
        const auto& jMobility = profile_.mobility.joint(jId).flexionExtension;
        physics::RevoluteJointConfig cfg;
        cfg.name = std::string(agent::jointIdToString(jId));
        cfg.parentAnchorLocalMeters = parentAnchor;
        cfg.childAnchorLocalMeters = childAnchor;
        cfg.axisLocal = Vec3{0.0, 1.0, 0.0};
        cfg.minAngleRadians = jMobility.minAngleRadians;
        cfg.maxAngleRadians = jMobility.maxAngleRadians;
        cfg.maxTorqueNm = std::max(jStrength.positiveMaxTorqueNm, jStrength.negativeMaxTorqueNm);
        cfg.maxAngularSpeedRadiansPerSecond =
            std::max(jStrength.positiveMaxAngularSpeedRadPerSec, jStrength.negativeMaxAngularSpeedRadPerSec);
        cfg.stiffnessKp = kp;
        cfg.dampingKd = kd;
        cfg.targetAngleRadians = 0.0;
        cfg.motorEnabled = true;
        cfg.limitsEnabled = true;
        joints_.emplace_back(cfg);
        jointBodyPairs_.emplace_back(parentIdx, childIdx);
    };

    // Torso & Head joints
    addJoint(
        kPelvis,
        kSpineLower,
        agent::JointId::SpineLower,
        Vec3{0.0, 0.0, 0.0},
        Vec3{0.0, 0.0, -spineLowerLen * 0.5},
        fbConfig_.torsoJointStiffnessKp,
        fbConfig_.torsoJointDampingKd);
    addJoint(
        kSpineLower,
        kSpineUpper,
        agent::JointId::SpineUpper,
        Vec3{0.0, 0.0, spineLowerLen * 0.5},
        Vec3{0.0, 0.0, -spineUpperLen * 0.5},
        fbConfig_.torsoJointStiffnessKp,
        fbConfig_.torsoJointDampingKd);
    addJoint(
        kSpineUpper,
        kHead,
        agent::JointId::Neck,
        Vec3{0.0, 0.0, spineUpperLen * 0.5},
        Vec3{0.0, 0.0, -headLen * 0.5},
        fbConfig_.torsoJointStiffnessKp * 0.6,
        fbConfig_.torsoJointDampingKd * 0.6);

    // Left Arm joints
    const double shoulderLocalZInSpineUpper = spineUpperLen * 0.5 - morph.shoulderDropMeters;
    const double lUpperArmLen = morph.segment(agent::BodyPartId::LeftUpperArm).lengthMeters;
    const double lLowerArmLen = morph.segment(agent::BodyPartId::LeftLowerArm).lengthMeters;
    const double lHandLen = morph.segment(agent::BodyPartId::LeftHand).lengthMeters;
    addJoint(
        kSpineUpper,
        kUpperArmLeft,
        agent::JointId::ShoulderLeft,
        Vec3{0.0, -shoulderHalfY, shoulderLocalZInSpineUpper},
        Vec3{0.0, 0.0, lUpperArmLen * 0.5},
        fbConfig_.armJointStiffnessKp,
        fbConfig_.armJointDampingKd);
    addJoint(
        kUpperArmLeft,
        kLowerArmLeft,
        agent::JointId::ElbowLeft,
        Vec3{0.0, 0.0, -lUpperArmLen * 0.5},
        Vec3{0.0, 0.0, lLowerArmLen * 0.5},
        fbConfig_.armJointStiffnessKp,
        fbConfig_.armJointDampingKd);
    addJoint(
        kLowerArmLeft,
        kHandLeft,
        agent::JointId::WristLeft,
        Vec3{0.0, 0.0, -lLowerArmLen * 0.5},
        Vec3{0.0, 0.0, lHandLen * 0.5},
        fbConfig_.armJointStiffnessKp * 0.5,
        fbConfig_.armJointDampingKd * 0.5);

    // Right Arm joints
    const double rUpperArmLen = morph.segment(agent::BodyPartId::RightUpperArm).lengthMeters;
    const double rLowerArmLen = morph.segment(agent::BodyPartId::RightLowerArm).lengthMeters;
    const double rHandLen = morph.segment(agent::BodyPartId::RightHand).lengthMeters;
    addJoint(
        kSpineUpper,
        kUpperArmRight,
        agent::JointId::ShoulderRight,
        Vec3{0.0, shoulderHalfY, shoulderLocalZInSpineUpper},
        Vec3{0.0, 0.0, rUpperArmLen * 0.5},
        fbConfig_.armJointStiffnessKp,
        fbConfig_.armJointDampingKd);
    addJoint(
        kUpperArmRight,
        kLowerArmRight,
        agent::JointId::ElbowRight,
        Vec3{0.0, 0.0, -rUpperArmLen * 0.5},
        Vec3{0.0, 0.0, rLowerArmLen * 0.5},
        fbConfig_.armJointStiffnessKp,
        fbConfig_.armJointDampingKd);
    addJoint(
        kLowerArmRight,
        kHandRight,
        agent::JointId::WristRight,
        Vec3{0.0, 0.0, -rLowerArmLen * 0.5},
        Vec3{0.0, 0.0, rHandLen * 0.5},
        fbConfig_.armJointStiffnessKp * 0.5,
        fbConfig_.armJointDampingKd * 0.5);

    // Left Leg joints
    const double lUpperLegLen = morph.segment(agent::BodyPartId::LeftUpperLeg).lengthMeters;
    const double lLowerLegLen = morph.segment(agent::BodyPartId::LeftLowerLeg).lengthMeters;
    const double lFootHalfH = morph.segment(agent::BodyPartId::LeftFoot).lengthMeters * 0.5;
    addJoint(
        kPelvis,
        kUpperLegLeft,
        agent::JointId::HipLeft,
        Vec3{0.0, -hipHalfY, 0.0},
        Vec3{0.0, 0.0, lUpperLegLen * 0.5},
        fbConfig_.legJointStiffnessKp,
        fbConfig_.legJointDampingKd);
    addJoint(
        kUpperLegLeft,
        kLowerLegLeft,
        agent::JointId::KneeLeft,
        Vec3{0.0, 0.0, -lUpperLegLen * 0.5},
        Vec3{0.0, 0.0, lLowerLegLen * 0.5},
        fbConfig_.legJointStiffnessKp,
        fbConfig_.legJointDampingKd);
    addJoint(
        kLowerLegLeft,
        kFootLeft,
        agent::JointId::AnkleLeft,
        Vec3{0.0, 0.0, -lLowerLegLen * 0.5},
        Vec3{ankleLocalXOnFoot, 0.0, lFootHalfH},
        fbConfig_.legJointStiffnessKp,
        fbConfig_.legJointDampingKd);

    // Right Leg joints
    const double rUpperLegLen = morph.segment(agent::BodyPartId::RightUpperLeg).lengthMeters;
    const double rLowerLegLen = morph.segment(agent::BodyPartId::RightLowerLeg).lengthMeters;
    const double rFootHalfH = morph.segment(agent::BodyPartId::RightFoot).lengthMeters * 0.5;
    addJoint(
        kPelvis,
        kUpperLegRight,
        agent::JointId::HipRight,
        Vec3{0.0, hipHalfY, 0.0},
        Vec3{0.0, 0.0, rUpperLegLen * 0.5},
        fbConfig_.legJointStiffnessKp,
        fbConfig_.legJointDampingKd);
    addJoint(
        kUpperLegRight,
        kLowerLegRight,
        agent::JointId::KneeRight,
        Vec3{0.0, 0.0, -rUpperLegLen * 0.5},
        Vec3{0.0, 0.0, rLowerLegLen * 0.5},
        fbConfig_.legJointStiffnessKp,
        fbConfig_.legJointDampingKd);
    addJoint(
        kLowerLegRight,
        kFootRight,
        agent::JointId::AnkleRight,
        Vec3{0.0, 0.0, -rLowerLegLen * 0.5},
        Vec3{ankleLocalXOnFoot, 0.0, rFootHalfH},
        fbConfig_.legJointStiffnessKp,
        fbConfig_.legJointDampingKd);

    for (std::size_t j = 0; j < joints_.size(); ++j) {
        const auto [pIdx, cIdx] = jointBodyPairs_[j];
        joints_[j].updateKinematics(bodies_[pIdx], bodies_[cIdx]);
    }
    // Use 3-DOF point-anchor constraints on SpineLower, SpineUpper, and Neck so 3D quaternion
    // posture control (yaw + pitch + roll) never fights a 1-DOF hinge plane when the head turns
    // sideways across a forward-leaning or counter-rotating chest!
    joints_[kJointSpineLower].setPointConstraintOnly(true);
    joints_[kJointSpineUpper].setPointConstraintOnly(true);
    joints_[kJointNeck].setPointConstraintOnly(true);
    joints_[kJointShoulderLeft].setUnlockTwistZ(true);
    // Unlock Hip and Ankle Z-twist so legs can turn with the Pelvis & Feet, while keeping Knee a pure 1-DOF hinge
    joints_[kJointHipLeft].setUnlockTwistZ(true);
    joints_[kJointAnkleLeft].setUnlockTwistZ(true);
    joints_[kJointHipRight].setUnlockTwistZ(true);
    joints_[kJointAnkleRight].setUnlockTwistZ(true);

    // Phase 5: Right arm uses 3-DOF Shoulder, Elbow, Forearm/Wrist orientation motors + point anchor constraints
    joints_[kJointShoulderRight].setPointConstraintOnly(true);
    joints_[kJointElbowRight].setPointConstraintOnly(true);
    joints_[kJointWristRight].setPointConstraintOnly(true);

    handControlTargetWorld_ = rightHandTipPositionWorld();

    leftEyeOriginWorld_ = bodies_[kHead].worldFromLocal(
        Vec3{dims_.eyeForwardOffsetMeters, -dims_.eyeSeparationMeters * 0.5, 0.0});
    rightEyeOriginWorld_ = bodies_[kHead].worldFromLocal(
        Vec3{dims_.eyeForwardOffsetMeters, dims_.eyeSeparationMeters * 0.5, 0.0});
    leftEyeDirectionWorld_ = Vec3{1.0, 0.0, 0.0};
    rightEyeDirectionWorld_ = Vec3{1.0, 0.0, 0.0};
    eyeDirectionWorld_ = Vec3{1.0, 0.0, 0.0};
    headDirectionWorld_ = Vec3{1.0, 0.0, 0.0};
    chestDirectionWorld_ = Vec3{1.0, 0.0, 0.0};

    comState_ = physics::computeCenterOfMass(bodies_);
    nominalComXYMeters_ = comState_.positionMeters;
    refreshBalanceMetrics();
    updateJointStrengthAndCapabilityTelemetry(0.0);

    worldContactSolver_.setParams(makeContactParams(config_.physics));
    handLocalSamplePoints_ = makeHandLocalSamplePoints(
        activeProfile_.morphology.handLengthMeters,
        activeProfile_.morphology.limbHalfThicknessMeters);
    leftFootWorldContacts_.clear();
    rightFootWorldContacts_.clear();
    leftHandWorldContacts_.clear();
    rightHandWorldContacts_.clear();
}

void FullBodyStandScenario::setLookTarget(
    const math::Vec3& targetWorldMeters,
    bool allowAutoWalk) noexcept {
    if (!math::isFinite(targetWorldMeters)) {
        return;
    }
    lookTargetWorldMeters_ = targetWorldMeters;
    hasLookTarget_ = true;
    targetElapsedSeconds_ = 0.0;
    isHoldingTarget_ = false;
    isTimedOut_ = false;
    timeoutReason_.clear();
    postWalkSettleTimerSeconds_ = 0.0;
    handControlTargetWorld_ = rightHandTipPositionWorld();

    // Latch a consistent turn direction (+1 left or -1 right) when a target is set,
    // avoiding +-pi branch-cut oscillation when the target is almost straight behind (~180 deg)!
    double relInitYaw = 0.0;
    const double dxInit = lookTargetWorldMeters_.x - bodies_[kPelvis].position.x;
    const double dyInit = lookTargetWorldMeters_.y - bodies_[kPelvis].position.y;
    initialTargetHorizDistMeters_ = std::hypot(dxInit, dyInit);
    bestProgressDistMeters_ = math::length(lookTargetWorldMeters_ - rightHandTipPositionWorld());
    noProgressElapsedSeconds_ = 0.0;
    if (initialTargetHorizDistMeters_ > 0.05) {
        relInitYaw = wrapAnglePi(std::atan2(dyInit, dxInit) - bodyYawRad_);
        if (std::abs(std::abs(relInitYaw) - math::kPi) < 0.12) {
            gazeTurnSign_ = -1.0; // Default right-shoulder turn for dead-center 180-deg rear targets
        } else {
            gazeTurnSign_ = (relInitYaw >= 0.0) ? 1.0 : -1.0;
        }
    }

    // Check if the target height is physically reachable from ANY floor position:
    const auto& morph = profile_.morphology;
    const double legH = std::max(
        morph.segment(agent::BodyPartId::LeftFoot).lengthMeters + morph.leftLegLengthMeters(),
        morph.segment(agent::BodyPartId::RightFoot).lengthMeters + morph.rightLegLengthMeters());
    const double uprightShoulderZ =
        legH + morph.segment(agent::BodyPartId::SpineLower).lengthMeters +
        morph.segment(agent::BodyPartId::SpineUpper).lengthMeters - morph.shoulderDropMeters;
    const bool heightPhysicallyReachable =
        (lookTargetWorldMeters_.z <= uprightShoulderZ + maximumReachRadiusMeters() + 0.04) &&
        (lookTargetWorldMeters_.z >= 0.02);

    // Check if the new target is beyond standing/crouching reach OR behind/far to the side (> 49 deg):
    // For low targets (Z < 0.90 m) that are horizontally close, account for anticipatory crouching
    // and trunk forward flexion so the character squats and reaches directly on the spot!
    const Vec3 shoulderWorld = rightShoulderPositionWorld();
    const double potentialCrouchZ =
        (lookTargetWorldMeters_.z < 0.90)
            ? std::clamp((0.92 - lookTargetWorldMeters_.z) * 0.65, 0.0, capabilityFeedback_.maxCrouchDepthMeters)
            : 0.0;
    const Vec3 bodyFwdInit{std::cos(bodyYawRad_), std::sin(bodyYawRad_), 0.0};
    const Vec3 effectiveShoulder =
        shoulderWorld + bodyFwdInit * (0.35 * potentialCrouchZ) - Vec3{0.0, 0.0, 1.20 * potentialCrouchZ};
    const double distFromShoulder = math::length(lookTargetWorldMeters_ - effectiveShoulder);
    if (allowAutoWalk && heightPhysicallyReachable &&
        (distFromShoulder > maximumReachRadiusMeters() + (potentialCrouchZ > 0.02 ? 0.04 : 0.0) ||
         std::abs(relInitYaw) > 0.85)) {
        startWalkForReachTarget(lookTargetWorldMeters_);
    } else {
        hasStandingTarget_ = false;
        walkingActive_ = false;
        deceleratingWalk_ = false;
        stabilizingAfterWalk_ = false;
        walkCompletedAndStable_ = true;
        stabilizeHoldElapsedSeconds_ = 0.0;
    }
}

void FullBodyStandScenario::clearLookTarget() noexcept {
    hasLookTarget_ = false;
    targetElapsedSeconds_ = 0.0;
    targetReachableWithoutWalking_ = false;
    isHoldingTarget_ = false;
    wasReachingRightArm_ = false;
    reachMotionElapsedSeconds_ = 0.0;
    isTimedOut_ = false;
    timeoutReason_.clear();
    hasStandingTarget_ = false;
    walkingActive_ = false;
    deceleratingWalk_ = false;
    stabilizingAfterWalk_ = false;
    walkCompletedAndStable_ = true;
    inFlightPhase_ = false;
    requestedGait_ = LocomotionGait::Walk;
    activeGait_ = LocomotionGait::Walk;
    nominalComVelXY_ = Vec3{};
    nominalComVelZ_ = 0.0;
    dynamicStepComOffsetZ_ = 0.0;
    smoothedLegSplitVelMps_ = 0.0;
    smoothedGaitTwistEnv_ = 0.0;
    locomotionHeadingDecouple_ = 0.0;
    pelvisGaitYawRad_ = 0.0;
    thoraxGaitYawRad_ = 0.0;
    turnArmPrepSigned_ = 0.0;
    smoothedBankRollRad_ = 0.0;
    smoothedPelvicListRollRad_ = 0.0;
    leftArmCrossBodyYawRad_ = 0.0;
    rightArmCrossBodyYawRad_ = 0.0;
    tipToeStretchMeters_ = 0.0;
    stabilizeHoldElapsedSeconds_ = 0.0;
    desiredUpperArmRightOrientation_ = Quaternion::identity();
    desiredLowerArmRightOrientation_ = Quaternion::identity();
    desiredHandRightOrientation_ = Quaternion::identity();
}

void FullBodyStandScenario::setDesiredLocomotionSpeedAndGait(
    double desiredSpeedMps,
    LocomotionGait requestedGait) noexcept {
    if (std::isfinite(desiredSpeedMps) && desiredSpeedMps > 0.05) {
        desiredLocomotionSpeedMps_ = std::clamp(desiredSpeedMps, 0.25, 4.80);
    }
    requestedGait_ = requestedGait;
}

void FullBodyStandScenario::updateActiveTargetCoordinate(
    const math::Vec3& predictedTargetWorldMeters,
    const math::Vec3* waypointOrStandingTargetFloorMeters,
    double stepLengthScale,
    double handArcClearanceZMeters,
    double armSwingScale,
    double desiredSpeedMps,
    LocomotionGait requestedGait) noexcept {
    if (!math::isFinite(predictedTargetWorldMeters)) {
        return;
    }
    lookTargetWorldMeters_ = predictedTargetWorldMeters;
    hasLookTarget_ = true;
    stepLengthScale_ = std::clamp(stepLengthScale, 0.4, 1.45);
    handArcClearanceZMeters_ = std::clamp(handArcClearanceZMeters, 0.0, 0.30);
    armSwingScale_ = std::clamp(armSwingScale, 0.0, 1.5);
    if (std::isfinite(desiredSpeedMps) && desiredSpeedMps > 0.05) {
        desiredLocomotionSpeedMps_ = std::clamp(desiredSpeedMps, 0.25, 4.80);
        requestedGait_ = requestedGait;
    }

    if (waypointOrStandingTargetFloorMeters != nullptr &&
        math::isFinite(*waypointOrStandingTargetFloorMeters)) {
        standingTargetFloorMeters_ = Vec3{
            waypointOrStandingTargetFloorMeters->x,
            waypointOrStandingTargetFloorMeters->y,
            0.0};
        if (pelvisDistanceToStandingTargetMeters() > fbConfig_.stopDistanceThresholdMeters) {
            hasStandingTarget_ = true;
            if (!walkingActive_ && !isStepping()) {
                walkingActive_ = true;
                walkCompletedAndStable_ = false;
                stabilizeHoldElapsedSeconds_ = 0.0;
            }
        }
    }
}

void FullBodyStandScenario::updateGazeAndPostureTargets(double dtSeconds) noexcept {
    leftEyeOriginWorld_ = bodies_[kHead].worldFromLocal(
        Vec3{dims_.eyeForwardOffsetMeters, -dims_.eyeSeparationMeters * 0.5, 0.0});
    rightEyeOriginWorld_ = bodies_[kHead].worldFromLocal(
        Vec3{dims_.eyeForwardOffsetMeters, dims_.eyeSeparationMeters * 0.5, 0.0});

    // Update desired crouch depth, crouch velocity (+ descending, - standing up), and
    // Squat-to-Stand anticipatory arm-thrust envelope before computing upper-body & arm postures!
    // Anticipatory squatting: begin crouching as soon as head/gaze acquires a nearby low target,
    // or during the final braking approach (~0.48 m before StandingTarget) when walking to a low target!
    const double prevCrouchDepth = crouchDepthMeters_;
    if (hasLookTarget_ && lookTargetWorldMeters_.z < 0.90 &&
        targetElapsedSeconds_ >= fbConfig_.headDelaySeconds) {
        const double maxReach = maximumReachRadiusMeters();
        const double horizDistFromPelvis = std::hypot(
            lookTargetWorldMeters_.x - bodies_[kPelvis].position.x,
            lookTargetWorldMeters_.y - bodies_[kPelvis].position.y);
        // Begin crouching immediately once feet are planted within reach range, OR anticipatorily
        // during the final closing step (pelvis within 0.24 m of StandingTarget) so the body is
        // already lowering smoothly as the feet land!
        const bool closeEnoughToAnticipateCrouch =
            ((!walkingActive_ && !isStepping()) ||
             (isFinalClosingStep_ && pelvisDistanceToStandingTargetMeters() <= 0.24)) &&
            horizDistFromPelvis <= maxReach + 0.20;
        if (closeEnoughToAnticipateCrouch) {
            const double maxAllowedCrouch = capabilityFeedback_.maxCrouchDepthMeters;
            desiredCrouchDepthMeters_ =
                std::clamp((0.92 - lookTargetWorldMeters_.z) * 0.65, 0.0, maxAllowedCrouch);
        } else {
            desiredCrouchDepthMeters_ = 0.0;
        }
    } else {
        desiredCrouchDepthMeters_ = 0.0;
    }
    const double paceScale = std::clamp(profile_.behavior.paceScale, 0.45, 1.55);
    const double crouchRate =
        ((desiredCrouchDepthMeters_ < crouchDepthMeters_) ? 0.90 : 0.68) * paceScale;
    const double maxCrouchStep = crouchRate * dtSeconds;
    crouchDepthMeters_ += std::clamp(
        desiredCrouchDepthMeters_ - crouchDepthMeters_, -maxCrouchStep, maxCrouchStep);
    const double instCrouchVel =
        (dtSeconds > 1e-6) ? ((crouchDepthMeters_ - prevCrouchDepth) / dtSeconds) : 0.0;
    crouchVelMps_ += (instCrouchVel - crouchVelMps_) * (1.0 - std::exp(-16.0 * dtSeconds));

    const double rawStandUpDrive =
        (crouchVelMps_ < -0.04 && (crouchDepthMeters_ > 0.012 || prevCrouchDepth > 0.012))
            ? std::clamp(-crouchVelMps_ / 0.80, 0.0, 1.0)
            : 0.0;
    const double standUpFilterRate = (rawStandUpDrive > standUpImpulseEnv_) ? 18.0 : 6.0;
    standUpImpulseEnv_ +=
        (rawStandUpDrive - standUpImpulseEnv_) * (1.0 - std::exp(-standUpFilterRate * dtSeconds));

    // Feature #6a: High-reach torso & knee stretch when actively reaching overhead
    const double targetTipToeStretch =
        (hasLookTarget_ && wasReachingRightArm_ && !walkingActive_ && !isStepping() &&
         crouchDepthMeters_ < 0.01 && lookTargetWorldMeters_.z > 1.48)
            ? std::clamp((lookTargetWorldMeters_.z - 1.45) * 0.055, 0.0, 0.022)
            : 0.0;
    tipToeStretchMeters_ +=
        (targetTipToeStretch - tipToeStretchMeters_) * (1.0 - std::exp(-8.0 * dtSeconds));

    // Feature #6b: Subtle idle/holding breathing & postural micro-sway (~0.28 Hz respiratory rhythm)
    breathingPhaseRad_ = wrapAnglePi(breathingPhaseRad_ + 1.75 * paceScale * dtSeconds);
    const bool inQuietStance = (!walkingActive_ && !isStepping() && crouchDepthMeters_ < 0.02);
    const double breathEnv =
        (inQuietStance && (!hasLookTarget_ || targetElapsedSeconds_ > 0.55 || isHoldingTarget_))
            ? 1.0
            : 0.0;
    const double breathWave = std::sin(breathingPhaseRad_);
    const double breathChestPitchOffset = -0.010 * breathWave * breathEnv;
    const double breathArmPitchOffset = -0.014 * breathWave * breathEnv;

    if (!hasLookTarget_ && !hasStandingTarget_ && !isStepping() &&
        crouchDepthMeters_ < 1e-4 && standUpImpulseEnv_ < 1e-3 && std::abs(turnArmPrepSigned_) < 1e-3 &&
        std::abs(followThroughPitchRad_) < 1e-3 && tipToeStretchMeters_ < 1e-4) {
        const double decay = std::exp(-fbConfig_.eyeResponseSpeedRadiansPerSecond * dtSeconds);
        leftEyeYawInHeadRad_ *= decay;
        leftEyePitchInHeadRad_ *= decay;
        rightEyeYawInHeadRad_ *= decay;
        rightEyePitchInHeadRad_ *= decay;
        const double gaitDecay = std::exp(-8.0 * dtSeconds);
        smoothedLegSplitMeters_ *= gaitDecay;
        smoothedLegSplitVelMps_ *= gaitDecay;
        smoothedGaitTwistEnv_ *= gaitDecay;
        locomotionHeadingDecouple_ *= gaitDecay;
        pelvisGaitYawRad_ *= gaitDecay;
        thoraxGaitYawRad_ *= gaitDecay;
        turnArmPrepSigned_ *= gaitDecay;
        smoothedBankRollRad_ *= gaitDecay;
        smoothedPelvicListRollRad_ *= gaitDecay;
        leftArmCrossBodyYawRad_ *= gaitDecay;
        rightArmCrossBodyYawRad_ *= gaitDecay;
        smoothedGaitBlend_ *= std::exp(-6.0 * dtSeconds);
        spineUpperYawRad_ = wrapAnglePi(bodyYawRad_ + thoraxGaitYawRad_);
        desiredPelvisOrientation_ =
            makeYawPitchQuaternion(wrapAnglePi(bodyYawRad_ + pelvisGaitYawRad_), 0.0);
        desiredSpineLowerOrientation_ = makeYawPitchQuaternion(
            wrapAnglePi(bodyYawRad_ + 0.30 * pelvisGaitYawRad_ + 0.25 * thoraxGaitYawRad_),
            0.5 * breathChestPitchOffset);
        desiredSpineUpperOrientation_ = makeYawPitchQuaternion(spineUpperYawRad_, breathChestPitchOffset);
        smoothedHeadWorldYawRad_ = bodyYawRad_;
        smoothedHeadPitchRad_ = -0.3 * breathChestPitchOffset;
        desiredHeadOrientation_ = makeYawPitchQuaternion(smoothedHeadWorldYawRad_, smoothedHeadPitchRad_);
        desiredUpperArmLeftOrientation_ =
            makeYawPitchQuaternion(spineUpperYawRad_, -0.02 + breathArmPitchOffset);
        desiredLowerArmLeftOrientation_ =
            makeYawPitchQuaternion(spineUpperYawRad_, -0.14 + breathArmPitchOffset);
        desiredHandLeftOrientation_ = desiredLowerArmLeftOrientation_;
        joints_[kJointShoulderLeft].setTargetAngleRadians(-0.02 + breathArmPitchOffset);
        joints_[kJointElbowLeft].setTargetAngleRadians(-0.12);
        joints_[kJointWristLeft].setTargetAngleRadians(0.0);
        return;
    }

    // Update whole-body heading (bodyYawRad_): Pelvis base heading follows the average of Left & Right foot yaws
    // so that as each step pivots a foot toward the movement / target heading, the whole body turns naturally!
    if (hasStandingTarget_ && (walkingActive_ || isStepping())) {
        const double moveDx = standingTargetFloorMeters_.x - bodies_[kPelvis].position.x;
        const double moveDy = standingTargetFloorMeters_.y - bodies_[kPelvis].position.y;
        if (std::hypot(moveDx, moveDy) > 0.28) {
            desiredBodyYawRad_ = std::atan2(moveDy, moveDx);
        } else if (hasLookTarget_) {
            const double targDx = lookTargetWorldMeters_.x - bodies_[kPelvis].position.x;
            const double targDy = lookTargetWorldMeters_.y - bodies_[kPelvis].position.y;
            if (std::hypot(targDx, targDy) > 0.08) {
                desiredBodyYawRad_ = std::atan2(targDy, targDx);
            }
        }
    } else if (hasLookTarget_) {
        const double targDx = lookTargetWorldMeters_.x - bodies_[kPelvis].position.x;
        const double targDy = lookTargetWorldMeters_.y - bodies_[kPelvis].position.y;
        if (std::hypot(targDx, targDy) > 0.08) {
            desiredBodyYawRad_ = std::atan2(targDy, targDx);
        }
    }

    const Vec3 prevBodyFwd{std::cos(bodyYawRad_), std::sin(bodyYawRad_), 0.0};
    const double preFwdSpeed =
        (walkingActive_ || isStepping())
            ? std::clamp(math::dot(comState_.velocityMetersPerSecond, prevBodyFwd), 0.0, 4.8)
            : 0.0;
    const double curStandDist = hasStandingTarget_ ? pelvisDistanceToStandingTargetMeters() : 0.0;
    const double curHeadingErrToMove =
        (hasStandingTarget_ && curStandDist > 0.35)
            ? std::abs(wrapAnglePi(desiredBodyYawRad_ - bodyYawRad_))
            : 0.0;
    const bool turningToAcquireHeading =
        isTurnInPlaceStep_ || (curHeadingErrToMove > 0.62 && preFwdSpeed < 0.35);
    const bool activelyProgressing =
        (walkingActive_ || isStepping()) &&
        !turningToAcquireHeading &&
        !wasReachingRightArm_ &&
        (!hasStandingTarget_ || curStandDist > 0.36 || !deceleratingWalk_);
    const double targetHeadingDecouple = activelyProgressing ? 1.0 : 0.0;
    locomotionHeadingDecouple_ +=
        (targetHeadingDecouple - locomotionHeadingDecouple_) * (1.0 - std::exp(-6.0 * dtSeconds));

    const double meanFootYaw =
        desiredLeftFootYawRad_ + 0.5 * wrapAnglePi(desiredRightFootYawRad_ - desiredLeftFootYawRad_);
    // When standing or initiating a turn toward a target far outside the FOV (> 50 deg from feet),
    // allow natural hip/pelvis twist (~20 deg) toward the target once chest rotation begins;
    // during active forward locomotion, decouple pelvis heading so it tracks the walking path cleanly!
    double pelvisTwistBias = 0.0;
    if (hasLookTarget_ && targetElapsedSeconds_ >= fbConfig_.chestDelaySeconds) {
        const double targDx = lookTargetWorldMeters_.x - bodies_[kPelvis].position.x;
        const double targDy = lookTargetWorldMeters_.y - bodies_[kPelvis].position.y;
        if (std::hypot(targDx, targDy) > 0.12) {
            const double worldTargetYaw = std::atan2(targDy, targDx);
            double yawErrFromFeet = wrapAnglePi(worldTargetYaw - meanFootYaw);
            if (std::abs(yawErrFromFeet) > 2.2) {
                yawErrFromFeet = gazeTurnSign_ * std::abs(yawErrFromFeet);
            }
            if (std::abs(yawErrFromFeet) > 0.85) {
                const double twistT =
                    std::clamp((targetElapsedSeconds_ - fbConfig_.chestDelaySeconds) / 0.22, 0.0, 1.0);
                pelvisTwistBias = std::clamp(yawErrFromFeet * 0.22, -0.35, 0.35) *
                                  twistT * (1.0 - locomotionHeadingDecouple_);
            }
        }
    }
    const double prevBodyYawRad = bodyYawRad_;
    const double targetPelvisYaw = wrapAnglePi(meanFootYaw + pelvisTwistBias);
    double pelvisYawErr = wrapAnglePi(targetPelvisYaw - bodyYawRad_);
    const double maxPelvisYawStep = 4.5 * paceScale * dtSeconds;
    bodyYawRad_ = wrapAnglePi(bodyYawRad_ + std::clamp(pelvisYawErr, -maxPelvisYawStep, maxPelvisYawStep));
    const double pelvisTurnRate =
        (dtSeconds > 1e-6) ? (wrapAnglePi(bodyYawRad_ - prevBodyYawRad) / dtSeconds) : 0.0;

    // Turn-in-place & rapid torso whip anticipatory arm gesture:
    // When spinning toward a side/rear target (> 32 deg) or stepping to turn in place,
    // humans flex both elbows to reduce rotational inertia and counter-swing the lead/trail arms!
    double rawTurnPrep = 0.0;
    if (std::abs(pelvisTurnRate) > 0.12 || isTurnInPlaceStep_) {
        const double turnHeadingErr = wrapAnglePi(desiredBodyYawRad_ - bodyYawRad_);
        const double rateTerm = std::clamp(pelvisTurnRate / 2.8, -1.0, 1.0);
        const double errTerm = isTurnInPlaceStep_ ? std::clamp(turnHeadingErr / 1.1, -1.0, 1.0) : 0.0;
        rawTurnPrep = std::clamp(0.65 * rateTerm + 0.55 * errTerm, -1.0, 1.0);
    }
    if (hasLookTarget_ && targetElapsedSeconds_ >= fbConfig_.chestDelaySeconds) {
        const double targDx = lookTargetWorldMeters_.x - bodies_[kPelvis].position.x;
        const double targDy = lookTargetWorldMeters_.y - bodies_[kPelvis].position.y;
        if (std::hypot(targDx, targDy) > 0.12) {
            double yawErr = wrapAnglePi(std::atan2(targDy, targDx) - bodyYawRad_);
            if (std::abs(yawErr) > 2.2) {
                yawErr = gazeTurnSign_ * std::abs(yawErr);
            }
            const double sinceChest = targetElapsedSeconds_ - fbConfig_.chestDelaySeconds;
            if (std::abs(yawErr) > 0.55 && sinceChest >= 0.0 && sinceChest < 0.70 && !activelyProgressing) {
                const double pulse = std::sin((sinceChest / 0.70) * math::kPi);
                const double chestWhip = std::clamp(yawErr / 1.25, -1.0, 1.0) * pulse;
                if (std::abs(chestWhip) > std::abs(rawTurnPrep)) {
                    rawTurnPrep = chestWhip;
                }
            }
        }
    }
    const double turnFilterRate = (std::abs(rawTurnPrep) > std::abs(turnArmPrepSigned_)) ? 14.0 : 7.5;
    turnArmPrepSigned_ +=
        (rawTurnPrep - turnArmPrepSigned_) * (1.0 - std::exp(-turnFilterRate * dtSeconds));

    // Smoothly blend upper-body posture & arm-carriage between Walk (0.0), Jog (0.55), and Run (1.0).
    // When turning to launch toward a distant target (curStandDist > 0.45 m), anticipatorily blend
    // into the upcoming requested gait (Jog/Run) so the arms and trunk already adopt an athletic launch posture!
    const LocomotionGait postureGait =
        (isTurnInPlaceStep_ && curStandDist > 0.45) ? requestedGait_ : activeGait_;
    const double turnLaunchGaitScale = (isTurnInPlaceStep_ && curStandDist > 0.45) ? 0.75 : 1.0;
    const double targetGaitBlend =
        (!walkingActive_ && !isStepping())
            ? 0.0
            : ((postureGait == LocomotionGait::Run
                    ? 1.0
                    : (postureGait == LocomotionGait::Jog ? 0.55 : 0.0)) *
               turnLaunchGaitScale);
    smoothedGaitBlend_ += (targetGaitBlend - smoothedGaitBlend_) * (1.0 - std::exp(-6.5 * dtSeconds));

    const Vec3 bodyFwdForSwing{std::cos(bodyYawRad_), std::sin(bodyYawRad_), 0.0};
    const double fwdComSpeed =
        (walkingActive_ || isStepping())
            ? std::clamp(math::dot(comState_.velocityMetersPerSecond, bodyFwdForSwing), 0.0, 4.8)
            : 0.0;

    // Feature #5: Inertial follow-through (secondary motion) on COM deceleration & landing touchdown:
    // Underdamped spring-damper driven by forward deceleration so the chest, head, and arms exhibit
    // a natural inertial forward nod and rebound when stopping from Walk / Jog / Run!
    const double rawFwdDecel =
        (dtSeconds > 1e-6) ? std::clamp((prevFwdComSpeedMps_ - fwdComSpeed) / dtSeconds, -6.0, 12.0) : 0.0;
    prevFwdComSpeedMps_ = fwdComSpeed;
    const double decelExcitation =
        (rawFwdDecel > 0.45 && (deceleratingWalk_ || stabilizingAfterWalk_ || (!walkingActive_ && !isStepping())))
            ? std::clamp((rawFwdDecel - 0.45) * 3.8, 0.0, 18.0)
            : 0.0;
    const double ftAccel =
        decelExcitation - 175.0 * followThroughPitchRad_ - 17.0 * followThroughVelRadPerSec_;
    followThroughVelRadPerSec_ += ftAccel * dtSeconds;
    followThroughPitchRad_ =
        std::clamp(followThroughPitchRad_ + followThroughVelRadPerSec_ * dtSeconds, -0.06, 0.16);

    // Feature #1: Centripetal body banking (inward roll lean proportional to turn rate & speed)
    const double effBankSpeed = std::max(fwdComSpeed, isTurnInPlaceStep_ ? 0.90 : 0.0);
    const double rawBankRoll =
        ((walkingActive_ || isStepping()) && std::abs(pelvisTurnRate) > 0.05)
            ? std::clamp(pelvisTurnRate * effBankSpeed * 0.060, -0.15, 0.15)
            : 0.0;
    smoothedBankRollRad_ += (rawBankRoll - smoothedBankRollRad_) * (1.0 - std::exp(-8.5 * dtSeconds));

    // Feature #3: Coronal Pelvic List (Saunders' 2nd Determinant of Gait) & Thoracic S-curve counter-tilt:
    // During single-leg support, the pelvis drops slightly (~4-5 deg) on the airborne swing-leg side while
    // the shoulder girdle counter-tilts in the opposite direction to keep the head stable!
    double rawPelvicList = 0.0;
    if (isStepping() && isContinuousGaitStep_ && !isTurnInPlaceStep_ &&
        (stepSubPhase_ == StepSubPhase::LiftFoot ||
         stepSubPhase_ == StepSubPhase::SwingFoot ||
         stepSubPhase_ == StepSubPhase::PlaceFoot)) {
        const double uSwing =
            std::clamp(continuousSwingElapsedSeconds_ / std::max(0.20, continuousSwingDurationSeconds_), 0.0, 1.0);
        const double swingSign = swingRightFoot_ ? -1.0 : 1.0; // Right swing -> right hip (+Y) drops -> negative rollX
        const double listAmp = 0.068 + 0.022 * smoothedGaitBlend_;
        rawPelvicList = swingSign * listAmp * std::sin(math::kPi * uSwing);
    }
    smoothedPelvicListRollRad_ +=
        (rawPelvicList - smoothedPelvicListRollRad_) * (1.0 - std::exp(-14.0 * dtSeconds));

    const double pelvisRollRad = 0.55 * smoothedBankRollRad_ + smoothedPelvicListRollRad_;
    const double spineLowerRollRad = 0.80 * smoothedBankRollRad_ + 0.15 * smoothedPelvicListRollRad_;
    const double spineUpperRollRad = 1.00 * smoothedBankRollRad_ - 0.65 * smoothedPelvicListRollRad_;
    const double headRollRad = 0.50 * smoothedBankRollRad_;

    // Athletic braking lean when decelerating from brisk Walk / Jog / Run so the torso flexes
    // naturally over the planted braking step instead of snapping stiffly upright!
    const double brakingLeanBonusRad =
        (deceleratingWalk_ && fwdComSpeed > 0.55)
            ? std::clamp((fwdComSpeed - 0.55) * 0.085, 0.0, 0.20)
            : 0.0;
    // Anticipatory forward lean during turning gait initiation when launching toward a distant target,
    // scaled by whether the upcoming locomotion is Walk, Jog, or Run!
    const double turnLaunchLeanBonusRad =
        ((walkingActive_ || isStepping()) && curStandDist > 0.45 && turningToAcquireHeading)
            ? ((requestedGait_ == LocomotionGait::Run) ? 0.14
               : ((requestedGait_ == LocomotionGait::Jog) ? 0.09 : 0.05))
            : 0.0;
    const double standUpTrunkLeanBonusRad = 0.12 * standUpImpulseEnv_;
    const double pelvisFwdLeanRad =
        (crouchDepthMeters_ > 0.02 && standUpImpulseEnv_ < 0.10)
            ? 0.0
            : std::clamp(
                  0.024 * fwdComSpeed + 0.105 * smoothedGaitBlend_ +
                      0.35 * brakingLeanBonusRad + 0.35 * standUpTrunkLeanBonusRad +
                      0.40 * turnLaunchLeanBonusRad + 0.35 * followThroughPitchRad_,
                  -0.04,
                  0.24);
    const double locomotionChestLeanRad =
        (crouchDepthMeters_ > 0.02 && standUpImpulseEnv_ < 0.10)
            ? 0.0
            : std::clamp(
                  0.052 * fwdComSpeed + 0.215 * smoothedGaitBlend_ +
                      brakingLeanBonusRad + standUpTrunkLeanBonusRad +
                      turnLaunchLeanBonusRad + followThroughPitchRad_ + breathChestPitchOffset,
                  -0.05,
                  0.44);

    // Longitudinal foot split & split rate drive BOTH contralateral arm swing AND 3D axial
    // pelvic rotation + anti-phase thoracic (shoulder) counter-rotation (Saunders' 1st Determinant of Gait):
    // - Right leg (+Y) forward (gaitAxialSplit > 0) -> Pelvis yaws negative (-Z) to advance Right hip (+Y) forward,
    //   while SpineUpper (Shoulders) yaws positive (+Z) to advance Left shoulder (-Y) forward with Left arm!
    const double rawLegSplit =
        math::dot(bodies_[kFootRight].position - bodies_[kFootLeft].position, bodyFwdForSwing);
    const double rawLegSplitVel =
        math::dot(bodies_[kFootRight].linearVelocity - bodies_[kFootLeft].linearVelocity, bodyFwdForSwing);
    const double splitAlpha = 1.0 - std::exp(-12.0 * dtSeconds);
    smoothedLegSplitMeters_ += (rawLegSplit - smoothedLegSplitMeters_) * splitAlpha;
    smoothedLegSplitVelMps_ += (rawLegSplitVel - smoothedLegSplitVelMps_) * (1.0 - std::exp(-10.0 * dtSeconds));

    const double targetGaitTwistEnv =
        (!walkingActive_ && !isStepping()) ? 0.0 : (isTurnInPlaceStep_ ? 0.25 : 1.0);
    smoothedGaitTwistEnv_ +=
        (targetGaitTwistEnv - smoothedGaitTwistEnv_) * (1.0 - std::exp(-8.0 * dtSeconds));

    const double gaitAxialSplit = smoothedLegSplitMeters_ + 0.045 * smoothedLegSplitVelMps_;
    const double pelvisRotGain = 0.34 + 0.08 * smoothedGaitBlend_;
    const double maxPelvisRot = 0.145 + 0.065 * smoothedGaitBlend_;
    pelvisGaitYawRad_ =
        -std::clamp(pelvisRotGain * gaitAxialSplit, -maxPelvisRot, maxPelvisRot) * smoothedGaitTwistEnv_;

    const double thoraxRotGain =
        (0.36 + 0.10 * smoothedGaitBlend_) * std::clamp(armSwingScale_, 0.35, 1.35);
    const double maxThoraxRot = 0.155 + 0.065 * smoothedGaitBlend_;
    const double reachThoraxScale = wasReachingRightArm_ ? 0.25 : 1.0;
    thoraxGaitYawRad_ =
        std::clamp(thoraxRotGain * gaitAxialSplit, -maxThoraxRot, maxThoraxRot) *
        smoothedGaitTwistEnv_ * reachThoraxScale;

    desiredPelvisOrientation_ =
        makeYawPitchRollQuaternion(wrapAnglePi(bodyYawRad_ + pelvisGaitYawRad_), pelvisFwdLeanRad, pelvisRollRad);

    // Asymmetric human arm swing & backward elbow drive, plus:
    // 1) Crouch descent/hold counterbalance (arms move slightly forward & elbows flex ~55-70 deg),
    // 2) Squat-to-Stand anticipatory arm thrust (shoulders & elbows pull backward to assist liftoff),
    // 3) Turning anticipatory arm gesture (elbows flex & lead/trail arms swing with torso rotation),
    // 4) Medial cross-body arm swing on foreswing (#4), inertial follow-through (#5), and breathing (#6b).
    const double crouchRatio = std::clamp(crouchDepthMeters_ / 0.28, 0.0, 1.0);
    const double crouchDownEnv = std::clamp(std::max(0.0, crouchVelMps_) / 0.40, 0.0, 1.0);
    const double crouchShoulderOffset =
        (-0.24 * crouchRatio - 0.14 * crouchDownEnv) * (1.0 - 0.75 * standUpImpulseEnv_);
    const double crouchElbowOffset =
        (-0.88 * crouchRatio - 0.24 * crouchDownEnv) * (1.0 - 0.65 * standUpImpulseEnv_);
    const double standUpShoulderOffset = 0.46 * standUpImpulseEnv_;
    const double standUpElbowOffset = -0.28 * standUpImpulseEnv_;
    const double turnMag = std::abs(turnArmPrepSigned_);
    const double leftTurnShoulderOffset = 0.32 * turnArmPrepSigned_;
    const double turnElbowOffset = -0.68 * turnMag;

    const double leftArmFwdDrive = std::max(0.0, smoothedLegSplitMeters_);
    const double leftArmBackDrive = std::max(0.0, -smoothedLegSplitMeters_);
    const double crossBodyGain = (0.38 + 0.34 * smoothedGaitBlend_) * smoothedGaitTwistEnv_;
    leftArmCrossBodyYawRad_ = std::clamp(
        -crossBodyGain * leftArmFwdDrive + 0.10 * smoothedGaitTwistEnv_ * leftArmBackDrive,
        -0.36,
        0.10);
    const double shoulderBasePitch =
        -0.02 + (0.14 + 0.16 * smoothedGaitBlend_) * smoothedGaitTwistEnv_ +
        0.35 * locomotionChestLeanRad * smoothedGaitTwistEnv_;
    const double shoulderFwdGain = (0.85 + 0.32 * smoothedGaitBlend_) * armSwingScale_;
    const double shoulderBackGain = (0.95 + 0.35 * smoothedGaitBlend_) * armSwingScale_;
    const double elbowBaseFlex = -0.14 - 1.32 * smoothedGaitBlend_;
    const double elbowFwdFlexGain = (0.42 + 0.08 * smoothedGaitBlend_) * armSwingScale_;
    const double elbowBackExtendGain = (0.22 + 0.08 * smoothedGaitBlend_) * armSwingScale_;

    const double leftUpperPitch = std::clamp(
        shoulderBasePitch - shoulderFwdGain * leftArmFwdDrive + shoulderBackGain * leftArmBackDrive +
            crouchShoulderOffset + standUpShoulderOffset + leftTurnShoulderOffset -
            1.15 * followThroughPitchRad_ + breathArmPitchOffset,
        -0.68,
        0.92);
    const double leftElbowRelPitch = std::clamp(
        elbowBaseFlex - elbowFwdFlexGain * leftArmFwdDrive + elbowBackExtendGain * leftArmBackDrive +
            crouchElbowOffset + standUpElbowOffset + turnElbowOffset,
        -1.85,
        -0.04);
    joints_[kJointElbowLeft].setTargetAngleRadians(leftElbowRelPitch);
    joints_[kJointWristLeft].setTargetAngleRadians(0.0);

    if (!hasLookTarget_) {
        joints_[kJointShoulderLeft].setTargetAngleRadians(leftUpperPitch - locomotionChestLeanRad);
        spineUpperYawRad_ = wrapAnglePi(bodyYawRad_ + thoraxGaitYawRad_);
        const double leftArmYaw = wrapAnglePi(spineUpperYawRad_ + leftArmCrossBodyYawRad_);
        desiredSpineLowerOrientation_ = makeYawPitchRollQuaternion(
            wrapAnglePi(bodyYawRad_ + 0.30 * pelvisGaitYawRad_ + 0.25 * thoraxGaitYawRad_),
            0.5 * (pelvisFwdLeanRad + locomotionChestLeanRad),
            spineLowerRollRad);
        desiredSpineUpperOrientation_ =
            makeYawPitchRollQuaternion(spineUpperYawRad_, locomotionChestLeanRad, spineUpperRollRad);
        smoothedHeadWorldYawRad_ = bodyYawRad_;
        smoothedHeadPitchRad_ = 0.65 * followThroughPitchRad_;
        desiredHeadOrientation_ =
            makeYawPitchRollQuaternion(smoothedHeadWorldYawRad_, smoothedHeadPitchRad_, headRollRad);
        desiredUpperArmLeftOrientation_ = makeYawPitchQuaternion(leftArmYaw, leftUpperPitch);
        desiredLowerArmLeftOrientation_ =
            makeYawPitchQuaternion(leftArmYaw, leftUpperPitch + leftElbowRelPitch);
        desiredHandLeftOrientation_ = desiredLowerArmLeftOrientation_;
        return;
    }

    targetElapsedSeconds_ += dtSeconds;

    if (!isHoldingTarget_ && !isTimedOut_) {
        const auto& morph = profile_.morphology;
        const double legH = std::max(
            morph.segment(agent::BodyPartId::LeftFoot).lengthMeters + morph.leftLegLengthMeters(),
            morph.segment(agent::BodyPartId::RightFoot).lengthMeters + morph.rightLegLengthMeters());
        const double uprightShoulderZ =
            legH + morph.segment(agent::BodyPartId::SpineLower).lengthMeters +
            morph.segment(agent::BodyPartId::SpineUpper).lengthMeters - morph.shoulderDropMeters;
        const bool heightImpossible =
            (lookTargetWorldMeters_.z > uprightShoulderZ + maximumReachRadiusMeters() + 0.04) ||
            (lookTargetWorldMeters_.z < 0.02);

        // Track closing progress toward StandingTarget (while walking) or Hand-to-Target
        const double currentProgressMetric =
            (hasStandingTarget_ && !walkCompletedAndStable_)
                ? (pelvisDistanceToStandingTargetMeters() +
                   0.25 * std::abs(wrapAnglePi(desiredBodyYawRad_ - bodyYawRad_)))
                : rightHandDistanceToTargetMeters();
        if (currentProgressMetric < bestProgressDistMeters_ - 0.02) {
            bestProgressDistMeters_ = currentProgressMetric;
            noProgressElapsedSeconds_ = 0.0;
        } else if (targetElapsedSeconds_ > 0.8) {
            noProgressElapsedSeconds_ += dtSeconds;
        }

        // Preserve strict short timeouts (e.g. 1.0 s in unit tests); for normal timeouts (>= 15 s),
        // scale travel budget with initial distance and physical safe walking speed while detecting stagnation.
        double effectiveTimeoutSeconds = fbConfig_.reachTimeoutSeconds;
        if (fbConfig_.reachTimeoutSeconds >= 15.0) {
            const double conservativeSpeed =
                std::clamp(capabilityFeedback_.estimatedSafeWalkSpeedMps * 0.45, 0.16, 0.65);
            const double distScaledBudget = 13.0 + initialTargetHorizDistMeters_ / (conservativeSpeed * 0.34);
            effectiveTimeoutSeconds =
                std::clamp(std::max(fbConfig_.reachTimeoutSeconds, distScaledBudget), fbConfig_.reachTimeoutSeconds, 48.0);
        }

        if (heightImpossible && targetElapsedSeconds_ >= fbConfig_.armExtendDelaySeconds + 0.15) {
            isTimedOut_ = true;
            walkingActive_ = false;
            deceleratingWalk_ = false;
            stabilizingAfterWalk_ = false;
            timeoutReason_ = "Gave up: target height (" +
                             std::to_string(lookTargetWorldMeters_.z) +
                             " m) exceeds physical reach capability";
            logger_.warning("FullBodyStand", timeoutReason_);
        } else if (fbConfig_.reachTimeoutSeconds > 0.0 &&
                   targetElapsedSeconds_ >= effectiveTimeoutSeconds) {
            isTimedOut_ = true;
            walkingActive_ = false;
            deceleratingWalk_ = false;
            stabilizingAfterWalk_ = false;
            // Note: do NOT force stepSubPhase_ = None mid-swing so any airborne foot lands safely!
            timeoutReason_ = "Reach target timed out after " +
                             std::to_string(targetElapsedSeconds_) + " s";
            logger_.warning("FullBodyStand", timeoutReason_);
        } else if (fbConfig_.reachTimeoutSeconds >= 15.0 &&
                   targetElapsedSeconds_ >= 5.0 &&
                   noProgressElapsedSeconds_ >= 6.5) {
            isTimedOut_ = true;
            walkingActive_ = false;
            deceleratingWalk_ = false;
            stabilizingAfterWalk_ = false;
            timeoutReason_ = "Gave up: no progress toward target for " +
                             std::to_string(noProgressElapsedSeconds_) + " s";
            logger_.warning("FullBodyStand", timeoutReason_);
        }
    }

    // 2. Balance priority factor (Sections 12 & 14): keep full gaze/shoulder tracking active as long as
    //    the character is upright (pelvisUpDotZ > 0.80), preventing the chest/head from snapping away
    //    from the target when stopping or leaning near the edge of the support polygon!
    const double balanceScale = (pelvisUpDotZ() > 0.80) ? 1.0 : 0.30;

    // Desired yaw/pitch from Head and Chest relative to steady base locomotion heading (bodyYawRad_),
    // NOT the gait-oscillating pelvis frame, so vestibulo-collic stabilization keeps the head locked
    // smoothly on the visual target in world space while pelvis & thorax counter-rotate underneath!
    // IMPORTANT: Measure from the non-rotating neck-top reference point rather than the rotating head/eye
    // offset so head rotation itself never shifts the aim origin into a geometric feedback oscillation!
    const Quaternion baseHeadingFrame = makeYawPitchQuaternion(bodyYawRad_, 0.0);
    const Vec3 neckTopWorld =
        bodies_[kSpineUpper].worldFromLocal(Vec3{0.0, 0.0, dims_.spineUpperLengthMeters * 0.5});
    const Vec3 headAimOrigin = neckTopWorld + Vec3{0.0, 0.0, dims_.headLengthMeters * 0.5};
    const double horizDistToTarget = std::hypot(
        lookTargetWorldMeters_.x - headAimOrigin.x,
        lookTargetWorldMeters_.y - headAimOrigin.y);
    const double nearTargetBlend =
        std::clamp((1.10 - horizDistToTarget) / 0.65, 0.0, 1.0);
    double relTargetYawFromHead = 0.0;
    double worldTargetPitchFromHead = 0.0;
    computeYawPitchInFrame(
        baseHeadingFrame,
        headAimOrigin,
        lookTargetWorldMeters_,
        relTargetYawFromHead,
        worldTargetPitchFromHead);
    // Lock turn direction across +-pi branch cut with hysteresis so it never chatters around 2.2 rad
    if (std::abs(relTargetYawFromHead) > 2.35) {
        relTargetYawFromHead = gazeTurnSign_ * std::abs(relTargetYawFromHead);
    } else if (std::abs(relTargetYawFromHead) > 0.35 && std::abs(relTargetYawFromHead) < 2.05) {
        gazeTurnSign_ = (relTargetYawFromHead >= 0.0) ? 1.0 : -1.0;
    }

    // Smoothly blend wide-angle gaze recruitment across [0.65, 1.05] rad instead of a hard boolean step
    // at 0.85 rad, completely eliminating boundary chattering when walking or turning across ~49 deg!
    const double wideRaw = std::clamp((std::abs(relTargetYawFromHead) - 0.65) / 0.40, 0.0, 1.0);
    const double wideGazeBlend = wideRaw * wideRaw * (3.0 - 2.0 * wideRaw);
    const bool farOutsideFov = (wideGazeBlend > 0.5);

    // 3. Chest starts following after chestDelaySeconds (~0.20 s).
    const double extraCrouchPitchLimit = (crouchDepthMeters_ > 0.02) ? 0.48 : 0.0;
    const double maxChestPitch =
        fbConfig_.chestMaxPitchRadians + extraCrouchPitchLimit + 0.22 * smoothedGaitBlend_ + brakingLeanBonusRad;
    const double standingChestMaxYaw =
        fbConfig_.chestMaxYawRadians + (0.78 - fbConfig_.chestMaxYawRadians) * wideGazeBlend;
    const double effChestMaxYaw =
        standingChestMaxYaw * (1.0 - locomotionHeadingDecouple_) + 0.18 * locomotionHeadingDecouple_;
    double chestRelYawTarget = 0.0;
    double chestPitchTarget = 0.0;
    if (targetElapsedSeconds_ >= fbConfig_.chestDelaySeconds) {
        const double chestRampSec = (0.35 - 0.13 * wideGazeBlend) / paceScale;
        const double chestT = std::clamp((targetElapsedSeconds_ - fbConfig_.chestDelaySeconds) / chestRampSec, 0.0, 1.0);
        const double smoothChest = chestT * chestT * (3.0 - 2.0 * chestT);
        const double standingYawGain = 0.65 + 0.10 * wideGazeBlend;
        const double yawGain =
            standingYawGain * (1.0 - locomotionHeadingDecouple_) + 0.18 * locomotionHeadingDecouple_;
        chestRelYawTarget =
            std::clamp(relTargetYawFromHead * yawGain, -effChestMaxYaw, effChestMaxYaw) *
            smoothChest * balanceScale;
        const double pitchGain = (crouchDepthMeters_ > 0.02) ? 0.78 : (0.35 * (1.0 - 0.65 * smoothedGaitBlend_));
        const double gazeChestPitch = worldTargetPitchFromHead * pitchGain * smoothChest * balanceScale;
        const double highStretchChestExt = -3.2 * tipToeStretchMeters_;
        chestPitchTarget =
            std::clamp(gazeChestPitch + locomotionChestLeanRad + highStretchChestExt, -maxChestPitch, maxChestPitch);
    } else {
        chestPitchTarget = locomotionChestLeanRad;
    }

    // 4. Head starts following after headDelaySeconds (~0.10 s), absorbing eye-limit overflow
    //    and centering the eyes inside the head as the head aligns with the target (Section 13 & 14).
    double headRelYawTarget = 0.0;
    double headPitchTarget = 0.0;
    if (targetElapsedSeconds_ >= fbConfig_.headDelaySeconds) {
        const double headRampSec = (0.25 - 0.07 * wideGazeBlend) / paceScale;
        const double headT = std::clamp((targetElapsedSeconds_ - fbConfig_.headDelaySeconds) / headRampSec, 0.0, 1.0);
        const double smoothHead = headT * headT * (3.0 - 2.0 * headT);
        const double effHeadMaxYaw = fbConfig_.headMaxYawRadians + 0.25 * nearTargetBlend;
        const double standardHeadYaw =
            std::clamp(relTargetYawFromHead, -effHeadMaxYaw, effHeadMaxYaw) * smoothHead;
        const double neckYawOnChest =
            std::clamp(relTargetYawFromHead - chestRelYawTarget, -1.15, 1.15);
        const double wideHeadYaw = chestRelYawTarget + neckYawOnChest * smoothHead;
        headRelYawTarget = standardHeadYaw * (1.0 - wideGazeBlend) + wideHeadYaw * wideGazeBlend;

        const double effHeadMaxPitchUp =
            fbConfig_.headMaxPitchRadians + 0.38 * nearTargetBlend;
        const double effHeadMaxPitchDown =
            fbConfig_.headMaxPitchRadians + 0.48 * nearTargetBlend;
        headPitchTarget =
            std::clamp(worldTargetPitchFromHead, -effHeadMaxPitchUp, effHeadMaxPitchDown) *
            smoothHead;
    }

    spineUpperYawRad_ = wrapAnglePi(bodyYawRad_ + chestRelYawTarget + thoraxGaitYawRad_);
    const double spineLowerYawRad = wrapAnglePi(
        bodyYawRad_ + chestRelYawTarget * 0.45 + 0.30 * pelvisGaitYawRad_ + 0.25 * thoraxGaitYawRad_);
    const double spineLowerPitch =
        std::max(chestPitchTarget * 0.48, 0.62 * pelvisFwdLeanRad + 0.55 * locomotionChestLeanRad);
    desiredSpineLowerOrientation_ =
        makeYawPitchRollQuaternion(spineLowerYawRad, spineLowerPitch, spineLowerRollRad);
    desiredSpineUpperOrientation_ =
        makeYawPitchRollQuaternion(spineUpperYawRad_, chestPitchTarget, spineUpperRollRad);

    const double rawDesiredHeadWorldYaw = wrapAnglePi(bodyYawRad_ + headRelYawTarget);
    const double rawDesiredHeadPitch =
        headPitchTarget + 0.35 * (1.0 - nearTargetBlend) * followThroughPitchRad_;
    if (targetElapsedSeconds_ < fbConfig_.headDelaySeconds) {
        smoothedHeadWorldYawRad_ = rawDesiredHeadWorldYaw;
        smoothedHeadPitchRad_ = rawDesiredHeadPitch;
    } else {
        const double maxHeadStepRad = 12.0 * paceScale * dtSeconds;
        const double dYaw = std::clamp(
            wrapAnglePi(rawDesiredHeadWorldYaw - smoothedHeadWorldYawRad_),
            -maxHeadStepRad,
            maxHeadStepRad);
        const double dPitch = std::clamp(
            rawDesiredHeadPitch - smoothedHeadPitchRad_,
            -maxHeadStepRad,
            maxHeadStepRad);
        smoothedHeadWorldYawRad_ = wrapAnglePi(smoothedHeadWorldYawRad_ + dYaw);
        smoothedHeadPitchRad_ += dPitch;
    }
    desiredHeadOrientation_ =
        makeYawPitchRollQuaternion(smoothedHeadWorldYawRad_, smoothedHeadPitchRad_, headRollRad);

    // Couple Left Arm orientation to the counter-rotating shoulder girdle (spineUpperYawRad_)
    // plus medial cross-body yaw on foreswing (#4)!
    const double leftArmYaw = wrapAnglePi(spineUpperYawRad_ + leftArmCrossBodyYawRad_);
    joints_[kJointShoulderLeft].setTargetAngleRadians(leftUpperPitch - chestPitchTarget);
    desiredUpperArmLeftOrientation_ = makeYawPitchQuaternion(leftArmYaw, leftUpperPitch);
    desiredLowerArmLeftOrientation_ =
        makeYawPitchQuaternion(leftArmYaw, leftUpperPitch + leftElbowRelPitch);
    desiredHandLeftOrientation_ = desiredLowerArmLeftOrientation_;

    // 1. Eyes react immediately (Section 13): compute direction from Left & Right eye in Head frame.
    //    For targets far behind (> 120 deg), ensure the eye yaw sign stays locked to relTargetYawFromHead
    //    so it never wraps across +-pi to the opposite side while the head is turning!
    double reqLeftYaw = 0.0;
    double reqLeftPitch = 0.0;
    double reqRightYaw = 0.0;
    double reqRightPitch = 0.0;
    computeYawPitchInFrame(
        bodies_[kHead].orientation,
        leftEyeOriginWorld_,
        lookTargetWorldMeters_,
        reqLeftYaw,
        reqLeftPitch);
    computeYawPitchInFrame(
        bodies_[kHead].orientation,
        rightEyeOriginWorld_,
        lookTargetWorldMeters_,
        reqRightYaw,
        reqRightPitch);
    // Only lock conjugate saccade direction across the rear +-pi branch cut when the target is
    // genuinely behind the HEAD itself (> 126 deg = 2.2 rad in Head frame), never when the head is
    // already facing the target (which previously forced the eyes 43 deg sideways at close range!).
    const Vec3 eyeMidWorld = (leftEyeOriginWorld_ + rightEyeOriginWorld_) * 0.5;
    double headMidYaw = 0.0;
    double headMidPitch = 0.0;
    computeYawPitchInFrame(
        bodies_[kHead].orientation,
        eyeMidWorld,
        lookTargetWorldMeters_,
        headMidYaw,
        headMidPitch);
    if (std::abs(headMidYaw) > 2.2) {
        const double turnSign = (relTargetYawFromHead >= 0.0) ? 1.0 : -1.0;
        reqLeftYaw = turnSign * std::max(std::abs(reqLeftYaw), 0.75);
        reqRightYaw = turnSign * std::max(std::abs(reqRightYaw), 0.75);
    }

    const double minPitchAboutY = -fbConfig_.eyeMaxPitchUpRadians - 0.42 * nearTargetBlend;
    const double maxPitchAboutY = -fbConfig_.eyeMaxPitchDownRadians + 0.42 * nearTargetBlend;
    const double effEyeMaxYaw =
        farOutsideFov ? 0.75 : (fbConfig_.eyeMaxYawRadians + 0.22 * nearTargetBlend);

    const double clampedLeftYaw =
        std::clamp(reqLeftYaw, -effEyeMaxYaw, effEyeMaxYaw);
    const double clampedLeftPitch =
        std::clamp(reqLeftPitch, minPitchAboutY, maxPitchAboutY);
    const double clampedRightYaw =
        std::clamp(reqRightYaw, -effEyeMaxYaw, effEyeMaxYaw);
    const double clampedRightPitch =
        std::clamp(reqRightPitch, minPitchAboutY, maxPitchAboutY);

    const double effEyeSpeed =
        farOutsideFov
            ? (fbConfig_.eyeResponseSpeedRadiansPerSecond * 1.8)
            : fbConfig_.eyeResponseSpeedRadiansPerSecond;
    const double eyeAlpha = 1.0 - std::exp(-effEyeSpeed * dtSeconds);
    leftEyeYawInHeadRad_ += (clampedLeftYaw - leftEyeYawInHeadRad_) * eyeAlpha;
    leftEyePitchInHeadRad_ += (clampedLeftPitch - leftEyePitchInHeadRad_) * eyeAlpha;
    rightEyeYawInHeadRad_ += (clampedRightYaw - rightEyeYawInHeadRad_) * eyeAlpha;
    rightEyePitchInHeadRad_ += (clampedRightPitch - rightEyePitchInHeadRad_) * eyeAlpha;

    // Also set Neck and Spine pitch joint targets so joint motors cooperate with 3D orientation control
    joints_[kJointSpineLower].setTargetAngleRadians(chestPitchTarget * 0.45);
    joints_[kJointSpineUpper].setTargetAngleRadians(chestPitchTarget * 0.55);
    joints_[kJointNeck].setTargetAngleRadians(headPitchTarget - chestPitchTarget);
}

void FullBodyStandScenario::updateRightArmReachAndIk(double dtSeconds) noexcept {
    auto applyWalkingOrRelaxedRightArm = [&]() noexcept {
        const Vec3 bodyFwdForSwing{std::cos(bodyYawRad_), std::sin(bodyYawRad_), 0.0};
        const double fwdComSpeed =
            (walkingActive_ || isStepping())
                ? std::clamp(math::dot(comState_.velocityMetersPerSecond, bodyFwdForSwing), 0.0, 4.8)
                : 0.0;
        const double brakingLeanBonusRad =
            (deceleratingWalk_ && fwdComSpeed > 0.55)
                ? std::clamp((fwdComSpeed - 0.55) * 0.085, 0.0, 0.20)
                : 0.0;
        const double standUpTrunkLeanBonusRad = 0.12 * standUpImpulseEnv_;
        const double locomotionChestLeanRad =
            (crouchDepthMeters_ > 0.02 && standUpImpulseEnv_ < 0.10)
                ? 0.0
                : std::clamp(
                      0.052 * fwdComSpeed + 0.215 * smoothedGaitBlend_ +
                          brakingLeanBonusRad + standUpTrunkLeanBonusRad,
                      0.0,
                      0.42);

        const double crouchRatio = std::clamp(crouchDepthMeters_ / 0.28, 0.0, 1.0);
        const double crouchDownEnv = std::clamp(std::max(0.0, crouchVelMps_) / 0.40, 0.0, 1.0);
        const double crouchShoulderOffset =
            (-0.24 * crouchRatio - 0.14 * crouchDownEnv) * (1.0 - 0.75 * standUpImpulseEnv_);
        const double crouchElbowOffset =
            (-0.88 * crouchRatio - 0.24 * crouchDownEnv) * (1.0 - 0.65 * standUpImpulseEnv_);
        const double standUpShoulderOffset = 0.46 * standUpImpulseEnv_;
        const double standUpElbowOffset = -0.28 * standUpImpulseEnv_;
        const double turnMag = std::abs(turnArmPrepSigned_);
        const double rightTurnShoulderOffset = -0.32 * turnArmPrepSigned_;
        const double turnElbowOffset = -0.68 * turnMag;

        const double rightArmFwdDrive = std::max(0.0, -smoothedLegSplitMeters_);
        const double rightArmBackDrive = std::max(0.0, smoothedLegSplitMeters_);
        const double crossBodyGain = (0.38 + 0.34 * smoothedGaitBlend_) * smoothedGaitTwistEnv_;
        rightArmCrossBodyYawRad_ = std::clamp(
            crossBodyGain * rightArmFwdDrive - 0.10 * smoothedGaitTwistEnv_ * rightArmBackDrive,
            -0.10,
            0.36);
        const double shoulderBasePitch =
            -0.02 + (0.14 + 0.16 * smoothedGaitBlend_) * smoothedGaitTwistEnv_ +
            0.35 * locomotionChestLeanRad * smoothedGaitTwistEnv_;
        const double shoulderFwdGain = (0.85 + 0.32 * smoothedGaitBlend_) * armSwingScale_;
        const double shoulderBackGain = (0.95 + 0.35 * smoothedGaitBlend_) * armSwingScale_;
        const double elbowBaseFlex = -0.14 - 1.32 * smoothedGaitBlend_;
        const double elbowFwdFlexGain = (0.42 + 0.08 * smoothedGaitBlend_) * armSwingScale_;
        const double elbowBackExtendGain = (0.22 + 0.08 * smoothedGaitBlend_) * armSwingScale_;

        const bool inQuietStance = (!walkingActive_ && !isStepping() && crouchDepthMeters_ < 0.02);
        const double breathEnv =
            (inQuietStance && (!hasLookTarget_ || targetElapsedSeconds_ > 0.55 || isHoldingTarget_))
                ? 1.0
                : 0.0;
        const double breathArmPitchOffset = -0.014 * std::sin(breathingPhaseRad_) * breathEnv;

        const double rightUpperPitch = std::clamp(
            shoulderBasePitch - shoulderFwdGain * rightArmFwdDrive + shoulderBackGain * rightArmBackDrive +
                crouchShoulderOffset + standUpShoulderOffset + rightTurnShoulderOffset -
                1.15 * followThroughPitchRad_ + breathArmPitchOffset,
            -0.68,
            0.92);
        const double rightElbowRelPitch = std::clamp(
            elbowBaseFlex - elbowFwdFlexGain * rightArmFwdDrive + elbowBackExtendGain * rightArmBackDrive +
                crouchElbowOffset + standUpElbowOffset + turnElbowOffset,
            -1.85,
            -0.04);
        const double rightArmYaw = wrapAnglePi(spineUpperYawRad_ + rightArmCrossBodyYawRad_);
        desiredUpperArmRightOrientation_ = makeYawPitchQuaternion(rightArmYaw, rightUpperPitch);
        desiredLowerArmRightOrientation_ =
            makeYawPitchQuaternion(rightArmYaw, rightUpperPitch + rightElbowRelPitch);
        desiredHandRightOrientation_ = desiredLowerArmRightOrientation_;
    };

    if (!hasLookTarget_) {
        applyWalkingOrRelaxedRightArm();
        wasReachingRightArm_ = false;
        reachMotionElapsedSeconds_ = 0.0;
        targetReachableWithoutWalking_ = false;
        isHoldingTarget_ = false;
        handControlTargetWorld_ = rightHandTipPositionWorld();
        return;
    }

    const Vec3 shoulderWorld = rightShoulderPositionWorld();
    const double lUpper = dims_.upperArmLengthMeters;
    const double lLower = dims_.lowerArmLengthMeters;
    const double lHand = dims_.handLengthMeters;
    const double maxReach = maximumReachRadiusMeters();

    // Section 15: Evaluate reachability considering right shoulder position, upper/lower/hand lengths,
    // chest rotation, crouch capability (up to 0.36 m shoulder drop + trunk flexion), and stability margin.
    const Vec3 bodyForward{std::cos(bodyYawRad_), std::sin(bodyYawRad_), 0.0};
    const double remainingCrouch = std::max(0.0, desiredCrouchDepthMeters_ - crouchDepthMeters_);
    const Vec3 effectiveShoulderWorld =
        shoulderWorld + bodyForward * (0.35 * desiredCrouchDepthMeters_) -
        Vec3{0.0, 0.0, 1.20 * remainingCrouch + 0.20 * crouchDepthMeters_};
    const double distFromEffectiveShoulder =
        math::length(lookTargetWorldMeters_ - effectiveShoulderWorld);
    const double forwardProj = math::dot(lookTargetWorldMeters_ - bodies_[kPelvis].position, bodyForward);
    const bool balanceOk =
        supportState_.isComInsideSupport && supportState_.stabilityMarginMeters > 0.015;
    targetReachableWithoutWalking_ =
        balanceOk && (distFromEffectiveShoulder <= maxReach + 0.04) && (forwardProj >= -0.10);

    // Section 18: Anticipatory pre-shaping & fast direct reach!
    // When approaching from afar, begin pre-shaping and extending the reaching arm early (~0.85 m
    // before StandingTarget or within maxReach + 0.55 m) so the arm is already shaped and poised
    // toward the target as the feet arrive, never pulling the hand backward before touching!
    const double standDistForReach = hasStandingTarget_ ? pelvisDistanceToStandingTargetMeters() : 0.0;
    const double headingErrToTarget =
        std::abs(wrapAnglePi(desiredBodyYawRad_ - bodyYawRad_));
    const bool inFinalApproachZone =
        (targetElapsedSeconds_ >= fbConfig_.armExtendDelaySeconds) &&
        (forwardProj >= 0.05) &&
        (headingErrToTarget < 0.65) &&
        ((distFromEffectiveShoulder <= maxReach + 0.52) ||
         (!hasStandingTarget_ || stabilizingAfterWalk_ ||
          (standDistForReach <= 0.85 && (deceleratingWalk_ || standDistForReach <= 0.60))));
    const bool readyForFullReach =
        targetReachableWithoutWalking_ &&
        walkCompletedAndStable_ &&
        !isStepping() &&
        (targetElapsedSeconds_ >= fbConfig_.armExtendDelaySeconds);

    if (!readyForFullReach && !inFinalApproachZone) {
        applyWalkingOrRelaxedRightArm();
        wasReachingRightArm_ = false;
        reachMotionElapsedSeconds_ = 0.0;
        handControlTargetWorld_ = rightHandTipPositionWorld();
        return;
    }

    const bool wasJustReaching = wasReachingRightArm_;
    if (!wasReachingRightArm_) {
        wasReachingRightArm_ = true;
        reachMotionElapsedSeconds_ = 0.0;
        handControlTargetWorld_ = rightHandTipPositionWorld();
        // If reach initiates while the arm was pulled behind the shoulder (e.g. during gait backswing),
        // advance only the forward (X) coordinate to in front of the shoulder without altering Z,
        // so the hand never passes behind the shoulder joint when rising toward a high target!
        Vec3 initRelInChest =
            desiredSpineUpperOrientation_.conjugate().rotate(handControlTargetWorld_ - shoulderWorld);
        if (initRelInChest.x < 0.02) {
            initRelInChest.x = 0.08;
            initRelInChest.y = std::max(0.04, initRelInChest.y);
            handControlTargetWorld_ = shoulderWorld + desiredSpineUpperOrientation_.rotate(initRelInChest);
        }
    }
    reachMotionElapsedSeconds_ += dtSeconds;

    // Section 20: Fast, direct, non-retracting Hand Control Target trajectory:
    // - While still walking in the approach zone (!readyForFullReach), monotonically extend and
    //   pre-shape the arm toward the target up to just outside handSlowdownDistanceMeters (~0.32 m
    //   from target), NEVER retracting the hand backward as distance closes!
    // - For low targets, simultaneously crouch and extend the hand downward in sync with the descending
    //   hips so the elbow bends naturally on entry without ever pulling the hand backward!
    Vec3 effectiveGoal = lookTargetWorldMeters_;
    const double horizDistToGoal = std::hypot(
        lookTargetWorldMeters_.x - handControlTargetWorld_.x,
        lookTargetWorldMeters_.y - handControlTargetWorld_.y);
    if (handArcClearanceZMeters_ > 1e-4 && horizDistToGoal > 0.08) {
        effectiveGoal.z += handArcClearanceZMeters_ * std::min(1.0, horizDistToGoal / 0.25);
    }
    if (!readyForFullReach && (hasStandingTarget_ || walkingActive_ || isStepping())) {
        const Vec3 dirShoulderToGoal =
            math::tryNormalize(effectiveGoal - shoulderWorld).value_or(bodyForward);
        const double holdBackFromTarget =
            std::clamp(fbConfig_.handSlowdownDistanceMeters + 0.025, 0.26, 0.34);
        const double approachAlpha =
            hasStandingTarget_ ? std::clamp(1.0 - standDistForReach / 0.85, 0.0, 1.0) : 1.0;
        const double desiredPreExtend =
            0.44 + (maxReach * 0.86 - 0.44) * approachAlpha;
        const double maxBeforeStop =
            std::max(0.42, distFromEffectiveShoulder - holdBackFromTarget);
        const double currentExtProj =
            math::dot(handControlTargetWorld_ - shoulderWorld, dirShoulderToGoal);
        const double preReachDistFromShoulder =
            std::min(maxBeforeStop, std::max(desiredPreExtend, currentExtProj));
        Vec3 preGoal = shoulderWorld + dirShoulderToGoal * preReachDistFromShoulder;
        // If the target is high (above shoulder), pre-shape the hand out in front of the chest
        // (forward >= 0.42 m, slightly below target) rather than cramming it close to the shoulder,
        // so the longer forearm (0.44 m) never forces the elbow backward behind the shoulder!
        if (lookTargetWorldMeters_.z > shoulderWorld.z + 0.05) {
            Vec3 relPre = desiredSpineUpperOrientation_.conjugate().rotate(preGoal - shoulderWorld);
            relPre.x = std::max(relPre.x, 0.45);
            relPre.z = std::min(relPre.z, (lookTargetWorldMeters_.z - shoulderWorld.z) - 0.26);
            preGoal = shoulderWorld + desiredSpineUpperOrientation_.rotate(relPre);
        } else if (lookTargetWorldMeters_.z < handControlTargetWorld_.z) {
            // If the target is low, do not lift the hand up toward the high shoulder-to-target chord first;
            // keep Z moving directly toward the low target height!
            preGoal.z = std::min(preGoal.z, lookTargetWorldMeters_.z + 0.12 * (1.0 - approachAlpha));
        }
        effectiveGoal = preGoal;
    }
    const Vec3 toGoal = effectiveGoal - handControlTargetWorld_;
    const double remainingDist = math::length(toGoal);
    if (remainingDist > 1e-6) {
        const double paceScale = std::clamp(profile_.behavior.paceScale, 0.45, 1.55);
        const double reachPaceBoost = (paceScale < 0.75) ? 1.55 : ((paceScale > 1.20) ? 2.75 : 2.45);
        double speed = fbConfig_.handApproachSpeedMetersPerSecond * reachPaceBoost;
        const double crispSlowdownDist =
            (paceScale < 0.75)
                ? std::min(0.16, fbConfig_.handSlowdownDistanceMeters * 0.55)
                : std::min(0.075, fbConfig_.handSlowdownDistanceMeters * 0.25);
        if (remainingDist < crispSlowdownDist) {
            const double ratio = remainingDist / std::max(1e-4, crispSlowdownDist);
            const double minCrispSpeed =
                (paceScale < 0.75)
                    ? 0.09
                    : std::max(0.24, fbConfig_.handNearSpeedMetersPerSecond * 8.0);
            speed = minCrispSpeed + (speed - minCrispSpeed) * ratio;
        } else {
            const double initRamp = std::clamp(0.75 + (reachMotionElapsedSeconds_ / 0.12) * 0.45, 0.75, 1.20);
            speed *= initRamp;
        }
        // Scale hand approach speed by the arm's physical torque-to-gravity capability
        const double armCap = activeEffectorIsLeft_
                                  ? capabilityFeedback_.leftArmReachCapability
                                  : capabilityFeedback_.rightArmReachCapability;
        const double strengthSpeedScale =
            (std::abs(armCap - 1.0) < 0.02) ? 1.0 : std::clamp(0.38 + 0.62 * armCap, 0.48, 1.30);
        speed *= strengthSpeedScale;
        const double stepDist = std::min(remainingDist, speed * dtSeconds);
        handControlTargetWorld_ += (toGoal / remainingDist) * stepDist;

        // Keep mid-trajectory hand path outside the chest cylinder when sweeping from beside/behind the torso,
        // AND when raising the hand toward a high target (Z > shoulder - 0.15 m), sweep cleanly in front of
        // the shoulder sphere (relInChest.x >= 0.22 m, radius >= 0.36 m) so the arm never folds backward!
        if (remainingDist > 0.10) {
            const Vec3 chestXY{bodies_[kSpineUpper].position.x, bodies_[kSpineUpper].position.y, 0.0};
            const Vec3 handXY{handControlTargetWorld_.x, handControlTargetWorld_.y, 0.0};
            const Vec3 deltaChest = handXY - chestXY;
            const double distChestXY = math::length(deltaChest);
            constexpr double kMinTorsoClearanceRadius = 0.22;
            if (distChestXY < kMinTorsoClearanceRadius && math::dot(deltaChest, bodyForward) < 0.06) {
                const Vec3 pushOutDir =
                    math::tryNormalize(deltaChest + bodyForward * 0.15).value_or(bodyForward);
                handControlTargetWorld_.x = chestXY.x + pushOutDir.x * kMinTorsoClearanceRadius;
                handControlTargetWorld_.y = chestXY.y + pushOutDir.y * kMinTorsoClearanceRadius;
            }
            if (lookTargetWorldMeters_.z > shoulderWorld.z - 0.10) {
                Vec3 relSh =
                    desiredSpineUpperOrientation_.conjugate().rotate(handControlTargetWorld_ - shoulderWorld);
                // While sweeping upward past chest/shoulder level (-0.32 m < z < +0.18 m), keep the hand
                // well out in front of the shoulder (>= 0.42 m) so the forearm never jackknifes the elbow backward!
                if (relSh.z > -0.35 && relSh.z < 0.20) {
                    const double midBand =
                        1.0 - std::clamp(std::abs(relSh.z + 0.06) / 0.30, 0.0, 1.0);
                    const double minFwdX = 0.24 + 0.20 * midBand;
                    relSh.x = std::max(relSh.x, minFwdX);
                    const double rLen = math::length(relSh);
                    if (rLen < 0.44 && rLen > 1e-6) {
                        relSh = relSh * (0.44 / rLen);
                    }
                    handControlTargetWorld_ = shoulderWorld + desiredSpineUpperOrientation_.rotate(relSh);
                }
            }
        }
    }

    // Section 19: Human-like Forearm-Aligned 2-Link + Gentle Wrist IK for Right Arm
    // Instead of forcing the hand collinear with Shoulder->Target (which crams Shoulder->Wrist and
    // creates a robotic Z-zig-zag kink at the wrist + flared chicken-wing elbow), solve the primary
    // triangle (Shoulder, Elbow, Fingertip) with a nearly straight Forearm+Hand chord (<= 9 deg natural
    // wrist curve) and a singularity-free anatomical Chest-frame elbow swivel pole!
    const double totalLen = lUpper + lLower + lHand;
    const Vec3 rawShoulderToTip = handControlTargetWorld_ - shoulderWorld;
    const Vec3 uST = math::tryNormalize(rawShoulderToTip).value_or(bodyForward);
    const double dTip = std::clamp(
        math::length(rawShoulderToTip),
        std::abs(lUpper - (lLower + lHand)) + 0.08,
        totalLen * 0.996);
    const Vec3 reachableTipTarget = shoulderWorld + uST * dTip;

    // Gentle natural wrist flexion beta in [0.0, 0.16] rad (~0..9 deg), fully straightening at max reach!
    const double extFraction = std::clamp(dTip / (totalLen * 0.96), 0.0, 1.0);
    const double wristFlexBetaRad = 0.16 * (1.0 - extFraction);
    const double lForehand = std::sqrt(
        lLower * lLower + lHand * lHand + 2.0 * lLower * lHand * std::cos(wristFlexBetaRad));

    // Singularity-free anatomical elbow swivel pole in the Chest (SpineUpper) frame:
    // - For low/mid targets, `(uInChest.z, 0, -uInChest.x)` with posterior-inferior bias pulls the elbow
    //   naturally downward and backward.
    // - For high targets (above chest/shoulder), shift the pole bias forward-and-downward (`+0.34 X, -0.78 Z`)
    //   so the elbow stays cleanly in front of and beneath the shoulder throughout the upward reach and
    //   NEVER folds backward behind the back!
    const Vec3 uInChest = desiredSpineUpperOrientation_.conjugate().rotate(uST);
    const Vec3 uGoalInChest = desiredSpineUpperOrientation_.conjugate().rotate(
        math::tryNormalize(lookTargetWorldMeters_ - shoulderWorld).value_or(bodyForward));
    const double highReachFactor =
        std::clamp((std::max(uInChest.z, uGoalInChest.z) + 0.18) / 0.48, 0.0, 1.0);
    const Vec3 sagClockwisePerp{uInChest.z, 0.0, -std::max(-0.20, uInChest.x)};
    const double poleBiasX = -0.22 * (1.0 - highReachFactor) + 0.34 * highReachFactor;
    const double poleBiasZ = -0.42 * (1.0 - highReachFactor) - 0.78 * highReachFactor;
    Vec3 rawPole = sagClockwisePerp + Vec3{poleBiasX, 0.22, poleBiasZ};
    if (highReachFactor > 0.5 && uInChest.z > -0.15) {
        rawPole.x = std::max(rawPole.x, 0.15);
    }
    const Vec3 localPole = math::tryNormalize(rawPole).value_or(Vec3{0.15, 0.22, -0.96});
    const Vec3 targetPoleWorld = desiredSpineUpperOrientation_.rotate(localPole);
    if (!wasJustReaching || math::dot(smoothedElbowPoleWorld_, targetPoleWorld) < 0.25) {
        smoothedElbowPoleWorld_ = targetPoleWorld;
    } else {
        const double poleAlpha = 1.0 - std::exp(-14.0 * dtSeconds);
        smoothedElbowPoleWorld_ =
            math::tryNormalize(smoothedElbowPoleWorld_ + (targetPoleWorld - smoothedElbowPoleWorld_) * poleAlpha)
                .value_or(targetPoleWorld);
    }

    Vec3 planeNormal =
        math::tryNormalize(math::cross(uST, smoothedElbowPoleWorld_))
            .value_or(desiredSpineUpperOrientation_.rotate(Vec3{0.0, 1.0, 0.0}));
    Vec3 bendDir = math::cross(planeNormal, uST);
    if (math::dot(bendDir, targetPoleWorld) < 0.0) {
        planeNormal = -planeNormal;
        bendDir = -bendDir;
    }

    // 1) Primary shoulder-elbow-tip triangle
    const double dClamped = std::clamp(
        dTip,
        std::abs(lUpper - lForehand) + 0.01,
        (lUpper + lForehand) - 0.004);
    const double cosShoulder = std::clamp(
        (lUpper * lUpper + dClamped * dClamped - lForehand * lForehand) / (2.0 * lUpper * dClamped),
        -1.0,
        1.0);
    const double sinShoulder = std::sqrt(std::max(0.0, 1.0 - cosShoulder * cosShoulder));
    const Vec3 upperAxisUnit = uST * cosShoulder + bendDir * sinShoulder;
    const Vec3 elbowTarget = shoulderWorld + upperAxisUnit * lUpper;

    // 2) Secondary elbow-wrist-tip triangle with gentle anatomical wrist curve
    const Vec3 elbowToTip = reachableTipTarget - elbowTarget;
    const double dET = std::clamp(
        math::length(elbowToTip),
        std::abs(lLower - lHand) + 0.005,
        (lLower + lHand) - 0.001);
    const Vec3 uET = math::tryNormalize(elbowToTip).value_or(uST);
    const double cosWristTri = std::clamp(
        (lLower * lLower + dET * dET - lHand * lHand) / (2.0 * lLower * dET),
        -1.0,
        1.0);
    const double sinWristTri = std::sqrt(std::max(0.0, 1.0 - cosWristTri * cosWristTri));
    const Vec3 wristCurveDir = math::cross(planeNormal, uET);
    const Vec3 lowerAxisUnit = uET * cosWristTri + wristCurveDir * sinWristTri;
    const Vec3 wristTarget = elbowTarget + lowerAxisUnit * lLower;
    const Vec3 handAxisUnit =
        math::tryNormalize(reachableTipTarget - wristTarget).value_or(uET);

    desiredUpperArmRightOrientation_ = orientationFromLimbAxis(upperAxisUnit, planeNormal);
    desiredLowerArmRightOrientation_ = orientationFromLimbAxis(lowerAxisUnit, planeNormal);
    desiredHandRightOrientation_ = orientationFromLimbAxis(handAxisUnit, planeNormal);

    // Section 21: Evaluate grasp / holding conditions
    const Vec3 actualTip = rightHandTipPositionWorld();
    const double tipDist = math::length(lookTargetWorldMeters_ - actualTip);
    const double handSpeed = rightHandSpeedMetersPerSecond();
    const Vec3 actualHandAxis = bodies_[kHandRight].orientation.rotate(Vec3{0.0, 0.0, -1.0});
    const double cosPalmErr = std::clamp(math::dot(actualHandAxis, handAxisUnit), -1.0, 1.0);
    rightPalmAngleErrorRad_ = std::acos(cosPalmErr);

    if (tipDist < fbConfig_.holdingDistanceThresholdMeters &&
        handSpeed < fbConfig_.holdingSpeedThresholdMetersPerSecond &&
        rightPalmAngleErrorRad_ <= fbConfig_.holdingPalmAngleThresholdRadians &&
        supportState_.isComInsideSupport &&
        pelvisUpDotZ() > 0.90) {
        isHoldingTarget_ = true;
    }
}

void FullBodyStandScenario::triggerLateralPush(double signY) noexcept {
    const double direction = signY >= 0.0 ? 1.0 : -1.0;
    triggerCustomPush(
        Vec3{0.0, direction * fbConfig_.lateralPushForceYNewtons, 0.0},
        fbConfig_.lateralPushDurationSeconds);
}

void FullBodyStandScenario::triggerCustomPush(
    const math::Vec3& forceNewtons,
    double durationSeconds) noexcept {
    if (!math::isFinite(forceNewtons) || !std::isfinite(durationSeconds) || durationSeconds <= 0.0) {
        return;
    }
    pushForceNewtons_ = forceNewtons;
    pushRemainingSeconds_ = durationSeconds;
    lastPushPointWorld_ = bodies_[kSpineUpper].position;
}

bool FullBodyStandScenario::startSingleStep(
    bool swingRightFoot,
    double stepForwardMeters) noexcept {
    const double stepLen =
        (std::isfinite(stepForwardMeters) && std::abs(stepForwardMeters) > 1e-4)
            ? std::clamp(stepForwardMeters, -0.45, 0.45)
            : fbConfig_.stepLengthMeters;
    const double c = std::cos(bodyYawRad_);
    const double s = std::sin(bodyYawRad_);
    return startSingleStepToDelta(swingRightFoot, stepLen * c, stepLen * s, bodyYawRad_);
}

bool FullBodyStandScenario::startSingleStepToDelta(
    bool swingRightFoot,
    double deltaXMeters,
    double deltaYMeters,
    double targetFootYawRad) noexcept {
    if (stepSubPhase_ != StepSubPhase::None) {
        return false;
    }
    if (!std::isfinite(deltaXMeters) || !std::isfinite(deltaYMeters) ||
        !std::isfinite(targetFootYawRad)) {
        return false;
    }

    swingRightFoot_ = swingRightFoot;
    isContinuousGaitStep_ = walkingActive_;
    stepPhaseElapsedSeconds_ = 0.0;
    continuousSwingElapsedSeconds_ = 0.0;
    inFlightPhase_ = false;

    const Vec3& plantedFoot = swingRightFoot_ ? initialRightFootPos_ : initialLeftFootPos_;
    const Vec3& liveDesiredFoot = swingRightFoot_ ? desiredRightFootPosWorld_ : desiredLeftFootPosWorld_;
    // If transitioning out of an airborne Jog/Run flight phase where this foot already pushed off
    // and lifted slightly forward/upward, start the swing seamlessly from its live airborne pose!
    if (isContinuousGaitStep_ && !isFirstWalkStep_ && !isTurnInPlaceStep_ &&
        liveDesiredFoot.z > dims_.footHalfThicknessMeters + 0.004) {
        swingStartFootPosWorld_ = liveDesiredFoot;
    } else {
        swingStartFootPosWorld_ = plantedFoot;
    }

    if (isContinuousGaitStep_ && !isFirstWalkStep_ && !isTurnInPlaceStep_) {
        stepSubPhase_ = StepSubPhase::LiftFoot;
        stepComStartXY_ = Vec3{nominalComXYMeters_.x, nominalComXYMeters_.y, 0.0};
    } else {
        stepSubPhase_ = StepSubPhase::ShiftWeight;
    }

    swingStartFootYawRad_ =
        swingRightFoot_ ? rightFootYawRad_ : leftFootYawRad_;
    nextFootTargetYawRad_ = wrapAnglePi(targetFootYawRad);
    const double rawRadialStep = std::hypot(deltaXMeters, deltaYMeters);
    double clampedDx = deltaXMeters;
    double clampedDy = deltaYMeters;
    const double maxSwingDisp = isContinuousGaitStep_ ? 2.40 : 1.05;
    if (rawRadialStep > maxSwingDisp) {
        const double scale = maxSwingDisp / rawRadialStep;
        clampedDx *= scale;
        clampedDy *= scale;
    }
    // Note: deltaXMeters/deltaYMeters were computed from plantedFoot (`currentFoot`), so target landing
    // on the floor is always relative to `plantedFoot` with z = footHalfThicknessMeters!
    nextFootTargetWorld_ =
        Vec3{
            plantedFoot.x + clampedDx,
            plantedFoot.y + clampedDy,
            plantedFoot.z
        };
    return true;
}

void FullBodyStandScenario::startWalkToStandingTarget(
    const math::Vec3& standingTargetFloorMeters) noexcept {
    if (!math::isFinite(standingTargetFloorMeters)) {
        return;
    }
    standingTargetFloorMeters_ =
        Vec3{standingTargetFloorMeters.x, standingTargetFloorMeters.y, 0.0};
    hasStandingTarget_ = true;
    walkingActive_ = true;
    deceleratingWalk_ = false;
    stabilizingAfterWalk_ = false;
    walkCompletedAndStable_ = false;
    isFirstWalkStep_ = true;
    isFinalClosingStep_ = false;
    isTurnInPlaceStep_ = false;
    inFlightPhase_ = false;
    stabilizeHoldElapsedSeconds_ = 0.0;
    nextWalkSwingRight_ = true;
}

void FullBodyStandScenario::startWalkForReachTarget(
    const math::Vec3& reachTargetWorldMeters) noexcept {
    if (!math::isFinite(reachTargetWorldMeters)) {
        return;
    }
    // Section 16: StandingTarget is 0.50-0.60 m in front of target, shifted slightly left (-Y by 0.05-0.10 m)
    // so the right hand can reach comfortably.
    const Vec3 pelvXY{bodies_[kPelvis].position.x, bodies_[kPelvis].position.y, 0.0};
    const Vec3 targXY{reachTargetWorldMeters.x, reachTargetWorldMeters.y, 0.0};
    const Vec3 dirXY =
        math::tryNormalize(targXY - pelvXY).value_or(Vec3{1.0, 0.0, 0.0});
    const Vec3 leftPerpXY{dirXY.y, -dirXY.x, 0.0};

    // Compute 3D spherical standoff:
    // - For high targets above upright shoulder height, step closer horizontally so 3D distance
    //   sqrt(standoff^2 + dz^2) stays comfortably inside maximumReachRadiusMeters().
    // - For low targets (below 1.00 m), step closer (0.30..0.54 m) so crouching + forward trunk pitch reaches.
    const auto& morph = profile_.morphology;
    const double legH = std::max(
        morph.segment(agent::BodyPartId::LeftFoot).lengthMeters + morph.leftLegLengthMeters(),
        morph.segment(agent::BodyPartId::RightFoot).lengthMeters + morph.rightLegLengthMeters());
    const double uprightShoulderZ =
        legH + morph.segment(agent::BodyPartId::SpineLower).lengthMeters +
        morph.segment(agent::BodyPartId::SpineUpper).lengthMeters - morph.shoulderDropMeters;

    double effectiveStandoff = fbConfig_.standingTargetStandoffMeters;
    if (reachTargetWorldMeters.z > uprightShoulderZ) {
        const double dzHigh = reachTargetWorldMeters.z - uprightShoulderZ;
        const double targetSphereR = maximumReachRadiusMeters() * 0.88;
        const double maxHorizForHigh =
            std::sqrt(std::max(0.04, targetSphereR * targetSphereR - dzHigh * dzHigh));
        effectiveStandoff = std::clamp(
            maxHorizForHigh,
            0.22,
            fbConfig_.standingTargetStandoffMeters);
    } else {
        const double heightBelowChest = std::max(0.0, 1.00 - reachTargetWorldMeters.z);
        effectiveStandoff = std::clamp(
            fbConfig_.standingTargetStandoffMeters - 0.32 * heightBelowChest,
            0.30,
            fbConfig_.standingTargetStandoffMeters);
    }

    const Vec3 standingGoal =
        targXY - dirXY * effectiveStandoff +
        leftPerpXY * fbConfig_.standingTargetLeftOffsetMeters;
    startWalkToStandingTarget(standingGoal);
}

void FullBodyStandScenario::updateContinuousWalkPlanner(double dtSeconds) noexcept {
    if (!hasStandingTarget_) {
        return;
    }

    // Wait until Eye (0.0 s), Head (~0.10 s), Chest (~0.20 s), and Reachability evaluation (~0.25 s)
    // have occurred — and if standing up from a previous deep crouch, wait until knees extend (< 0.10 m)
    // before lifting a foot!
    if (hasLookTarget_ && targetElapsedSeconds_ < fbConfig_.armExtendDelaySeconds + 0.02) {
        return;
    }
    if (walkingActive_ && !isStepping() && desiredCrouchDepthMeters_ <= 0.01 && crouchDepthMeters_ > 0.10) {
        return;
    }

    const double distToStand = pelvisDistanceToStandingTargetMeters();
    const double comHorizSpeed = horizontalComSpeedMetersPerSecond();

    // If currently in the middle of a single step, just monitor deceleration state
    if (isStepping()) {
        deceleratingWalk_ = (distToStand < 0.45);
        return;
    }

    // Section 18: Check stopping conditions when not stepping
    const double ankleLocalXOnFoot = (dims_.footBackMeters - dims_.footFrontMeters) * 0.5;
    const double footOffsetX = -ankleLocalXOnFoot;
    const double hipHalfY = dims_.hipWidthMeters * 0.5;

    const double moveDx = standingTargetFloorMeters_.x - bodies_[kPelvis].position.x;
    const double moveDy = standingTargetFloorMeters_.y - bodies_[kPelvis].position.y;
    double goalHeadingRad = desiredBodyYawRad_;
    if (distToStand > 0.40 || !hasLookTarget_) {
        if (distToStand > 0.28) {
            goalHeadingRad = std::atan2(moveDy, moveDx);
        }
    } else {
        const double targDx = lookTargetWorldMeters_.x - bodies_[kPelvis].position.x;
        const double targDy = lookTargetWorldMeters_.y - bodies_[kPelvis].position.y;
        if (std::hypot(targDx, targDy) > 0.10) {
            goalHeadingRad = std::atan2(targDy, targDx);
        }
    }

    double headingErrRad = wrapAnglePi(goalHeadingRad - bodyYawRad_);
    if (hasLookTarget_ && std::abs(headingErrRad) > 1.8) {
        headingErrRad = gazeTurnSign_ * std::abs(headingErrRad);
    }

    // 1. Human-like Turn-and-Go / Turn-in-Place:
    //    - When destination is far (distToStand > 0.45 m) and within ~53 deg (0.92 rad), skip dedicated
    //      pivot steps altogether and launch directly into forward progression while turning the feet!
    //    - For larger turns (> 53 deg, or close rear targets), step and pivot while simultaneously
    //      shifting COM and advancing the foot placement toward the destination, scaled by whether the
    //      upcoming gait is Walk, Jog, or Run!
    const double turnStepThresholdRad = (distToStand > 0.45) ? 0.92 : 0.60;
    if (walkingActive_ && std::abs(headingErrRad) > turnStepThresholdRad) {
        if (hasLookTarget_ && std::abs(headingErrRad) > 0.85 &&
            targetElapsedSeconds_ < fbConfig_.chestDelaySeconds + 0.10) {
            return;
        }
        // Lead the turn with the outside/unobstructed foot (right foot for right turn -Y, left foot for left turn +Y)
        bool swingRight = nextWalkSwingRight_;
        if (std::abs(wrapAnglePi(rightFootYawRad_ - leftFootYawRad_)) < 0.08) {
            swingRight = (headingErrRad < 0.0);
        }

        // Advance the swing foot's yaw relative to the planted STANCE foot (up to ~66-72 deg when launching)
        // so that both feet converge rapidly to goalHeadingRad while already propelling toward the target!
        const double stanceYaw = swingRight ? leftFootYawRad_ : rightFootYawRad_;
        double turnFromStance = wrapAnglePi(goalHeadingRad - stanceYaw);
        if (hasLookTarget_ && std::abs(turnFromStance) > 2.0) {
            turnFromStance = gazeTurnSign_ * std::abs(turnFromStance);
        }
        const double maxTurnFromStanceRad =
            (distToStand > 0.45)
                ? ((requestedGait_ != LocomotionGait::Walk) ? 1.24 : 1.15)
                : 1.00;
        const double newFootYawRad =
            wrapAnglePi(stanceYaw + std::clamp(turnFromStance, -maxTurnFromStanceRad, maxTurnFromStanceRad));

        const double cosNew = std::cos(newFootYawRad);
        const double sinNew = std::sin(newFootYawRad);
        const Vec3 pelvXY{bodies_[kPelvis].position.x, bodies_[kPelvis].position.y, 0.0};
        const double sideSign = swingRight ? 1.0 : -1.0;

        // Couple turning with forward foot placement toward the destination, scaled by distance and
        // upcoming locomotion gait (Walk vs Jog vs Run):
        double turnAdvance = 0.0;
        Vec3 directGoalAdvance{0.0, 0.0, 0.0};
        if (distToStand > 0.32) {
            const double stanceSupportCap =
                swingRight ? capabilityFeedback_.leftSingleLegSupportCapacity
                           : capabilityFeedback_.rightSingleLegSupportCapacity;
            const double capScale = std::clamp(0.55 + 0.45 * stanceSupportCap, 0.65, 1.12);
            const double gaitLaunchScale =
                (requestedGait_ == LocomotionGait::Run && distToStand >= 1.10) ? 1.42
                : ((requestedGait_ != LocomotionGait::Walk && distToStand >= 0.75) ? 1.22 : 1.0);
            const double alignCos =
                std::clamp(std::cos(wrapAnglePi(goalHeadingRad - newFootYawRad)), 0.30, 1.0);
            turnAdvance =
                std::clamp((distToStand - 0.22) * 0.36 * gaitLaunchScale * capScale, 0.06, 0.26 * capScale) *
                alignCos;
            const Vec3 goalDirUnit{std::cos(goalHeadingRad), std::sin(goalHeadingRad), 0.0};
            const double directPush =
                std::clamp((distToStand - 0.25) * 0.16 * gaitLaunchScale * capScale, 0.03, 0.12 * capScale);
            directGoalAdvance = goalDirUnit * directPush;
        }
        const Vec3 rotatedSlot{
            pelvXY.x + (footOffsetX + turnAdvance) * cosNew - sideSign * hipHalfY * sinNew + directGoalAdvance.x,
            pelvXY.y + (footOffsetX + turnAdvance) * sinNew + sideSign * hipHalfY * cosNew + directGoalAdvance.y,
            dims_.footHalfThicknessMeters};
        const Vec3& currentFoot = swingRight ? initialRightFootPos_ : initialLeftFootPos_;
        isTurnInPlaceStep_ = true;
        isFinalClosingStep_ = false;
        activeGait_ = LocomotionGait::Walk;

        if (startSingleStepToDelta(
                swingRight,
                rotatedSlot.x - currentFoot.x,
                rotatedSlot.y - currentFoot.y,
                newFootYawRad)) {
            nextFootTargetWorld_.z =
                dims_.footHalfThicknessMeters +
                querySurfaceHeightAt(
                    rotatedSlot.x,
                    rotatedSlot.y,
                    profile_.morphology.upperLegLengthMeters * 0.85);
            nextWalkSwingRight_ = !swingRight;
        }
        return;
    }

    // 2. Forward Walking along the facing direction toward StandingTarget
    const double cosGoal = std::cos(goalHeadingRad);
    const double sinGoal = std::sin(goalHeadingRad);
    const double stepUpMax = profile_.morphology.upperLegLengthMeters * 0.85;
    const Vec3 desiredFinalLeftFoot{
        standingTargetFloorMeters_.x + footOffsetX * cosGoal + hipHalfY * sinGoal,
        standingTargetFloorMeters_.y + footOffsetX * sinGoal - hipHalfY * cosGoal,
        dims_.footHalfThicknessMeters + querySurfaceHeightAt(
            standingTargetFloorMeters_.x + footOffsetX * cosGoal + hipHalfY * sinGoal,
            standingTargetFloorMeters_.y + footOffsetX * sinGoal - hipHalfY * cosGoal,
            stepUpMax)};
    const Vec3 desiredFinalRightFoot{
        standingTargetFloorMeters_.x + footOffsetX * cosGoal - hipHalfY * sinGoal,
        standingTargetFloorMeters_.y + footOffsetX * sinGoal + hipHalfY * cosGoal,
        dims_.footHalfThicknessMeters + querySurfaceHeightAt(
            standingTargetFloorMeters_.x + footOffsetX * cosGoal - hipHalfY * sinGoal,
            standingTargetFloorMeters_.y + footOffsetX * sinGoal + hipHalfY * cosGoal,
            stepUpMax)};

    const double leftErr = std::hypot(
        desiredFinalLeftFoot.x - initialLeftFootPos_.x,
        desiredFinalLeftFoot.y - initialLeftFootPos_.y);
    const double rightErr = std::hypot(
        desiredFinalRightFoot.x - initialRightFootPos_.x,
        desiredFinalRightFoot.y - initialRightFootPos_.y);

    // If either foot still needs a step (> 0.038 m away from its final stance slot):
    if (walkingActive_ && (leftErr > 0.038 || rightErr > 0.038)) {
        bool swingRight = nextWalkSwingRight_;
        if (leftErr <= 0.038) {
            swingRight = true;
        } else if (rightErr <= 0.038) {
            swingRight = false;
        } else if (rightErr > leftErr + 0.04) {
            swingRight = true;
        } else if (leftErr > rightErr + 0.04) {
            swingRight = false;
        } else if (leftErr > 0.12 && rightErr > 0.12) {
            // When both feet are equidistant and far from goal (e.g., initial step from rest),
            // if one leg has substantially higher single-leg support capacity, keep it in stance first;
            // otherwise for an angled launch (> 18 deg), lead with the open/inside foot toward the turn!
            if (capabilityFeedback_.rightStancePreference > 0.62) {
                swingRight = false; // Right leg stays in stance, swing left foot
            } else if (capabilityFeedback_.rightStancePreference < 0.38) {
                swingRight = true; // Left leg stays in stance, swing right foot
            } else if (isFirstWalkStep_ && std::abs(headingErrRad) > 0.32) {
                swingRight = (headingErrRad < 0.0);
            }
        }

        const Vec3& currentFoot = swingRight ? initialRightFootPos_ : initialLeftFootPos_;
        const Vec3& goalFoot = swingRight ? desiredFinalRightFoot : desiredFinalLeftFoot;
        const Vec3& otherFoot = swingRight ? initialLeftFootPos_ : initialRightFootPos_;

        const Vec3 fwdDir{cosGoal, sinGoal, 0.0};
        const Vec3 rightDir{sinGoal, -cosGoal, 0.0};
        const Vec3 toGoal = goalFoot - currentFoot;

        // Scale maximum stride & speed envelope by leg support capacity and leg length ratio
        const double minLegSupport = std::min(
            capabilityFeedback_.leftSingleLegSupportCapacity,
            capabilityFeedback_.rightSingleLegSupportCapacity);
        const double stanceSupportCap =
            swingRight ? capabilityFeedback_.leftSingleLegSupportCapacity
                       : capabilityFeedback_.rightSingleLegSupportCapacity;
        const double stanceCapScale =
            (std::abs(stanceSupportCap - 1.0) < 0.03)
                ? 1.0
                : std::clamp(0.45 + 0.55 * stanceSupportCap, 0.55, 1.15);
        const double legLenRatio =
            std::min(
                profile_.morphology.leftLegLengthMeters(),
                profile_.morphology.rightLegLengthMeters()) /
            0.90;

        isTurnInPlaceStep_ = false;
        const double safeWalkRef = std::max(0.75, capabilityFeedback_.estimatedSafeWalkSpeedMps);
        const double maxRunRef = std::max(safeWalkRef, capabilityFeedback_.estimatedMaxRunSpeedMps);
        const double targetCruise =
            (desiredLocomotionSpeedMps_ > 0.05)
                ? std::clamp(desiredLocomotionSpeedMps_, 0.50, maxRunRef * 1.06)
                : safeWalkRef;
        // Multi-step braking envelope v_brake(d) = sqrt(2 * a_dec * d) so Jog/Run smoothly
        // step down Run -> Jog -> Walk -> Stop without overshooting StandingTarget!
        const double brakeDecel = 2.65 * std::clamp(0.60 + 0.40 * minLegSupport, 0.65, 1.15);
        const double vBrake = std::sqrt(2.0 * brakeDecel * std::max(0.0, distToStand - 0.05));
        const double prevRefSpeed =
            isFirstWalkStep_ ? 0.40 : std::max(comHorizSpeed, currentStepCruiseSpeedMps_ * 0.85);
        const double maxAccelStep = std::max(safeWalkRef * 1.12, prevRefSpeed + 1.35);
        currentStepCruiseSpeedMps_ =
            std::clamp(std::min({targetCruise, vBrake, maxAccelStep}), 0.50, 4.30);

        if (requestedGait_ == LocomotionGait::Run &&
            currentStepCruiseSpeedMps_ >= 2.65 && distToStand >= 1.15 && minLegSupport >= 0.65) {
            activeGait_ = LocomotionGait::Run;
        } else if ((requestedGait_ == LocomotionGait::Jog || requestedGait_ == LocomotionGait::Run) &&
                   currentStepCruiseSpeedMps_ >= 1.72 && distToStand >= 0.75 && minLegSupport >= 0.50) {
            activeGait_ = LocomotionGait::Jog;
        } else {
            activeGait_ = LocomotionGait::Walk;
        }

        double baseAheadMeters = 0.48;
        if (activeGait_ == LocomotionGait::Run) {
            baseAheadMeters = std::clamp(0.36 + 0.165 * currentStepCruiseSpeedMps_, 0.80, 0.98);
        } else if (activeGait_ == LocomotionGait::Jog) {
            baseAheadMeters = std::clamp(0.36 + 0.155 * currentStepCruiseSpeedMps_, 0.64, 0.78);
        } else {
            baseAheadMeters = std::clamp(
                std::max(fbConfig_.maxStrideLengthMeters * 1.22, 0.30 + 0.145 * currentStepCruiseSpeedMps_),
                0.38,
                0.52);
        }
        const double maxAheadOfStance =
            baseAheadMeters * stepLengthScale_ * stanceCapScale *
            std::clamp(legLenRatio, 0.75, 1.20);
        const double maxSwingDist = maxAheadOfStance * 2.15;

        double fwdStep = math::dot(toGoal, fwdDir);
        const double maxAllowedFwd =
            math::dot(otherFoot - currentFoot, fwdDir) + maxAheadOfStance;
        fwdStep = std::clamp(fwdStep, -maxSwingDist, std::min(maxSwingDist, maxAllowedFwd));

        double latStep = std::clamp(math::dot(toGoal, rightDir), -0.22, 0.22);
        const Vec3 worldStep = fwdDir * fwdStep + rightDir * latStep;
        const Vec3 plannedFoot = currentFoot + worldStep;

        const double otherFootErr = swingRight ? leftErr : rightErr;
        const double plannedThisErr = std::hypot(
            goalFoot.x - plannedFoot.x,
            goalFoot.y - plannedFoot.y);
        isFinalClosingStep_ = (plannedThisErr <= 0.042 && otherFootErr <= 0.042);
        deceleratingWalk_ =
            isFinalClosingStep_ ||
            (distToStand < std::max(0.48, currentStepCruiseSpeedMps_ * 0.42));

        // Keep grounded stance leg excursion strictly within [-0.26, +0.28] m of the pelvis
        // so neither leg ever hits the 0.90 m inextensible joint-chain limit during Jog or Run!
        if (isFinalClosingStep_) {
            stepComEndXY_ = standingTargetFloorMeters_;
        } else {
            const double leadDist = std::max(0.0, math::dot(plannedFoot - otherFoot, fwdDir));
            const double maxTrail =
                ((activeGait_ == LocomotionGait::Run) ? 0.26
                 : ((activeGait_ == LocomotionGait::Jog) ? 0.25 : 0.26)) *
                std::clamp(legLenRatio, 0.78, 1.18);
            const double tdTrail = std::min(0.48 * leadDist, maxTrail);
            const double endFwd = math::dot(plannedFoot, fwdDir) - tdTrail - footOffsetX;
            const double endLat = 0.5 * math::dot(plannedFoot + otherFoot, rightDir);
            stepComEndXY_ = fwdDir * endFwd + rightDir * endLat;
        }

        const double comStepDist = std::hypot(
            stepComEndXY_.x - nominalComXYMeters_.x,
            stepComEndXY_.y - nominalComXYMeters_.y);
        const double rawStepDur = comStepDist / std::max(0.42, currentStepCruiseSpeedMps_);
        const double paceScale = std::clamp(profile_.behavior.paceScale, 0.45, 1.55);
        if (activeGait_ == LocomotionGait::Run) {
            continuousSwingDurationSeconds_ =
                std::clamp(rawStepDur, (paceScale > 1.20) ? 0.22 : 0.24, 0.29);
        } else if (activeGait_ == LocomotionGait::Jog) {
            continuousSwingDurationSeconds_ = std::clamp(rawStepDur, 0.28, 0.35);
        } else if (paceScale < 0.75) {
            continuousSwingDurationSeconds_ = std::clamp(rawStepDur, 0.42, 0.52);
        } else {
            continuousSwingDurationSeconds_ = std::clamp(rawStepDur, 0.26, 0.39);
        }

        if (startSingleStepToDelta(
            swingRight,
            worldStep.x,
            worldStep.y,
            goalHeadingRad)) {
            nextFootTargetWorld_.z =
                dims_.footHalfThicknessMeters +
                querySurfaceHeightAt(plannedFoot.x, plannedFoot.y, stepUpMax);
            nextWalkSwingRight_ = !swingRight;
        }
        return;
    }

    // Both feet have arrived at StandingTarget slots: enter post-walk stabilization (Section 18)
    walkingActive_ = false;
    deceleratingWalk_ = false;
    inFlightPhase_ = false;
    activeGait_ = LocomotionGait::Walk;
    nominalComXYMeters_.x = standingTargetFloorMeters_.x;
    nominalComXYMeters_.y = standingTargetFloorMeters_.y;
    nominalComVelXY_ = Vec3{};
    nominalComVelZ_ = 0.0;
    dynamicStepComOffsetZ_ = 0.0;

    const bool bothFeetGrounded =
        (supportState_.leftContactCount >= 2) && (supportState_.rightContactCount >= 2);
    const bool stopConditionsMet =
        (distToStand < fbConfig_.stopDistanceThresholdMeters) &&
        (std::abs(headingErrRad) <= 0.60) &&
        (comHorizSpeed < fbConfig_.stopSpeedThresholdMetersPerSecond) &&
        bothFeetGrounded &&
        supportState_.isComInsideSupport;

    if (stopConditionsMet) {
        postWalkSettleTimerSeconds_ = 0.0;
        stabilizingAfterWalk_ = !walkCompletedAndStable_;
        stabilizeHoldElapsedSeconds_ += dtSeconds;
        // When reaching for a target (hasLookTarget_), complete stabilization after a crisp ~0.04 s
        // foot-plant confirmation instead of waiting a full 0.30 s standing still before touching!
        const double requiredHoldSeconds =
            hasLookTarget_
                ? std::min(0.04, fbConfig_.stabilizeHoldDurationSeconds)
                : fbConfig_.stabilizeHoldDurationSeconds;
        if (stabilizeHoldElapsedSeconds_ >= requiredHoldSeconds) {
            walkCompletedAndStable_ = true;
            stabilizingAfterWalk_ = false;
        }
    } else if (!walkCompletedAndStable_) {
        stabilizingAfterWalk_ = true;
        stabilizeHoldElapsedSeconds_ = 0.0;
        postWalkSettleTimerSeconds_ += dtSeconds;

        // Prevent post-walk stabilization deadlock on asymmetric/weak-leg stances:
        // 1) If both feet are planted & stable and the target is ALREADY reachable without walking
        //    (with distToStand < 0.16 m), complete stabilization and proceed to full reach!
        // 2) Otherwise, if still not within stop threshold after 0.65 s, re-enable walkingActive_
        //    to take a small corrective step!
        if (postWalkSettleTimerSeconds_ >= 0.35) {
            if (hasLookTarget_ && targetReachableWithoutWalking_ &&
                distToStand < 0.16 && std::abs(headingErrRad) <= 0.65 &&
                comHorizSpeed < fbConfig_.stopSpeedThresholdMetersPerSecond &&
                bothFeetGrounded && supportState_.isComInsideSupport) {
                walkCompletedAndStable_ = true;
                stabilizingAfterWalk_ = false;
                postWalkSettleTimerSeconds_ = 0.0;
            } else if (postWalkSettleTimerSeconds_ >= 0.65 && !isTimedOut_ &&
                       (leftErr > 0.02 || rightErr > 0.02 || std::abs(headingErrRad) > 0.60)) {
                walkingActive_ = true;
                postWalkSettleTimerSeconds_ = 0.0;
            }
        }
    }
}

void FullBodyStandScenario::updateSingleStepStateMachine(double dtSeconds) noexcept {
    desiredLeftFootVelWorld_ = Vec3{};
    desiredRightFootVelWorld_ = Vec3{};
    desiredLeftFootPitchRad_ = 0.0;
    desiredRightFootPitchRad_ = 0.0;

    if (stepSubPhase_ == StepSubPhase::None) {
        // Do NOT snap an airborne trailing foot back to its old ground mark during the 1-tick handoff
        // while `walkingActive_ == true` (doing so yanked the pelvis via the inextensible leg chain!).
        if (!walkingActive_ || desiredLeftFootPosWorld_.z <= initialLeftFootPos_.z + 0.003) {
            desiredLeftFootPosWorld_ = initialLeftFootPos_;
        }
        if (!walkingActive_ || desiredRightFootPosWorld_.z <= initialRightFootPos_.z + 0.003) {
            desiredRightFootPosWorld_ = initialRightFootPos_;
        }
        desiredLeftFootYawRad_ = leftFootYawRad_;
        desiredRightFootYawRad_ = rightFootYawRad_;
        inFlightPhase_ = false;
        if (walkingActive_) {
            nominalComXYMeters_.x += nominalComVelXY_.x * dtSeconds;
            nominalComXYMeters_.y += nominalComVelXY_.y * dtSeconds;
        } else {
            nominalComVelXY_ *= std::exp(-12.0 * dtSeconds);
            nominalComVelZ_ = 0.0;
            dynamicStepComOffsetZ_ *= std::exp(-10.0 * dtSeconds);
        }
        return;
    }

    stepPhaseElapsedSeconds_ += dtSeconds;
    const Vec3 prevNominalComXY{nominalComXYMeters_.x, nominalComXYMeters_.y, 0.0};
    const double prevDynamicOffsetZ = dynamicStepComOffsetZ_;
    const Vec3 prevSwingFootDesiredPos =
        swingRightFoot_ ? desiredRightFootPosWorld_ : desiredLeftFootPosWorld_;
    const Vec3 prevStanceFootDesiredPos =
        swingRightFoot_ ? desiredLeftFootPosWorld_ : desiredRightFootPosWorld_;

    const Vec3& stanceFootPos =
        swingRightFoot_ ? initialLeftFootPos_ : initialRightFootPos_;
    Vec3& swingFootDesiredPos =
        swingRightFoot_ ? desiredRightFootPosWorld_ : desiredLeftFootPosWorld_;
    Vec3& swingFootDesiredVel =
        swingRightFoot_ ? desiredRightFootVelWorld_ : desiredLeftFootVelWorld_;
    double& swingFootDesiredYaw =
        swingRightFoot_ ? desiredRightFootYawRad_ : desiredLeftFootYawRad_;
    double& stanceFootDesiredYaw =
        swingRightFoot_ ? desiredLeftFootYawRad_ : desiredRightFootYawRad_;
    double& swingFootDesiredPitch =
        swingRightFoot_ ? desiredRightFootPitchRad_ : desiredLeftFootPitchRad_;
    double& stanceFootDesiredPitch =
        swingRightFoot_ ? desiredLeftFootPitchRad_ : desiredRightFootPitchRad_;
    Vec3& stanceFootDesiredPos =
        swingRightFoot_ ? desiredLeftFootPosWorld_ : desiredRightFootPosWorld_;
    Vec3& stanceFootDesiredVel =
        swingRightFoot_ ? desiredLeftFootVelWorld_ : desiredRightFootVelWorld_;
    stanceFootDesiredPos = stanceFootPos;
    stanceFootDesiredYaw = swingRightFoot_ ? leftFootYawRad_ : rightFootYawRad_;

    auto smooth01 = [](double t) noexcept {
        const double c = std::clamp(t, 0.0, 1.0);
        return c * c * (3.0 - 2.0 * c);
    };

    // Branch A: Continuous Locomotion Gait (Walk / Jog / Run) & Brisk Turn-in-Place
    if (isContinuousGaitStep_) {
        if (isTurnInPlaceStep_) {
            const double distToStandNow = hasStandingTarget_ ? pelvisDistanceToStandingTargetMeters() : 0.0;
            const bool isLaunchingTurn = (distToStandNow > 0.35);
            const double paceScale = std::clamp(profile_.behavior.paceScale, 0.45, 1.55);
            const double kTurnShiftDur =
                (isLaunchingTurn
                     ? ((requestedGait_ != LocomotionGait::Walk) ? 0.045 : 0.055)
                     : 0.08) /
                paceScale;
            const double kTurnSwingDur =
                (isLaunchingTurn
                     ? ((requestedGait_ == LocomotionGait::Run) ? 0.19
                        : ((requestedGait_ == LocomotionGait::Jog) ? 0.21 : 0.23))
                     : 0.25) /
                std::clamp(paceScale, 0.68, 1.25);
            constexpr double kTurnTransferDur = 0.08;
            inFlightPhase_ = false;
            dynamicStepComOffsetZ_ = isLaunchingTurn ? -0.016 : -0.010;

            if (stepSubPhase_ == StepSubPhase::ShiftWeight) {
                const double alpha = smooth01(stepPhaseElapsedSeconds_ / kTurnShiftDur);
                const double midX = 0.5 * (initialLeftFootPos_.x + initialRightFootPos_.x);
                const double midY = 0.5 * (initialLeftFootPos_.y + initialRightFootPos_.y);
                const double goalX = 0.25 * midX + 0.75 * stanceFootPos.x;
                const double goalY = 0.25 * midY + 0.75 * stanceFootPos.y;
                nominalComXYMeters_.x = (1.0 - alpha) * nominalComXYMeters_.x + alpha * goalX;
                nominalComXYMeters_.y = (1.0 - alpha) * nominalComXYMeters_.y + alpha * goalY;
                swingFootDesiredPos = swingStartFootPosWorld_;
                if (stepPhaseElapsedSeconds_ >= kTurnShiftDur) {
                    stepSubPhase_ = StepSubPhase::LiftFoot;
                    stepPhaseElapsedSeconds_ = 0.0;
                    continuousSwingElapsedSeconds_ = 0.0;
                }
            } else if (stepSubPhase_ == StepSubPhase::LiftFoot ||
                       stepSubPhase_ == StepSubPhase::SwingFoot ||
                       stepSubPhase_ == StepSubPhase::PlaceFoot) {
                continuousSwingElapsedSeconds_ += dtSeconds;
                const double u = std::clamp(continuousSwingElapsedSeconds_ / kTurnSwingDur, 0.0, 1.0);
                stepSubPhase_ = (u < 0.18) ? StepSubPhase::LiftFoot
                                           : ((u < 0.82) ? StepSubPhase::SwingFoot : StepSubPhase::PlaceFoot);
                const double cyc = u - std::sin(2.0 * math::kPi * u) / (2.0 * math::kPi);
                const Vec3 prevPos = swingFootDesiredPos;
                const double sZ = std::sin(math::kPi * u);
                swingFootDesiredPos = Vec3{
                    swingStartFootPosWorld_.x + (nextFootTargetWorld_.x - swingStartFootPosWorld_.x) * cyc,
                    swingStartFootPosWorld_.y + (nextFootTargetWorld_.y - swingStartFootPosWorld_.y) * cyc,
                    nextFootTargetWorld_.z + 0.065 * sZ * sZ};
                swingFootDesiredVel = (swingFootDesiredPos - prevPos) / dtSeconds;
                swingFootDesiredYaw = wrapAnglePi(
                    swingStartFootYawRad_ + wrapAnglePi(nextFootTargetYawRad_ - swingStartFootYawRad_) * smooth01(u));
                // Drive COM toward the newly placed leading foot during a launching turn so the body
                // is already moving into the new travel direction as the foot lands!
                const double comDriveWeight =
                    isLaunchingTurn
                        ? ((requestedGait_ == LocomotionGait::Run) ? 0.68
                           : ((requestedGait_ == LocomotionGait::Jog) ? 0.60 : 0.52))
                        : 0.35;
                nominalComXYMeters_.x =
                    stanceFootPos.x + (nextFootTargetWorld_.x - stanceFootPos.x) * (comDriveWeight * u);
                nominalComXYMeters_.y =
                    stanceFootPos.y + (nextFootTargetWorld_.y - stanceFootPos.y) * (comDriveWeight * u);
                if (u >= 1.0) {
                    swingFootDesiredPos = nextFootTargetWorld_;
                    if (swingRightFoot_) {
                        initialRightFootPos_ = nextFootTargetWorld_;
                        rightFootYawRad_ = nextFootTargetYawRad_;
                    } else {
                        initialLeftFootPos_ = nextFootTargetWorld_;
                        leftFootYawRad_ = nextFootTargetYawRad_;
                    }
                    if (isLaunchingTurn) {
                        // Seamless handoff into the next step without stopping in TransferWeight or ShiftWeight!
                        isFirstWalkStep_ = false;
                        stepSubPhase_ = StepSubPhase::None;
                        stepPhaseElapsedSeconds_ = 0.0;
                    } else {
                        stepSubPhase_ = StepSubPhase::TransferWeight;
                        stepPhaseElapsedSeconds_ = 0.0;
                    }
                }
            } else if (stepSubPhase_ == StepSubPhase::TransferWeight) {
                swingFootDesiredPos = nextFootTargetWorld_;
                const double alpha = smooth01(stepPhaseElapsedSeconds_ / kTurnTransferDur);
                const double midX = 0.5 * (initialLeftFootPos_.x + initialRightFootPos_.x);
                const double midY = 0.5 * (initialLeftFootPos_.y + initialRightFootPos_.y);
                nominalComXYMeters_.x = (1.0 - alpha) * nominalComXYMeters_.x + alpha * midX;
                nominalComXYMeters_.y = (1.0 - alpha) * nominalComXYMeters_.y + alpha * midY;
                if (stepPhaseElapsedSeconds_ >= kTurnTransferDur) {
                    stepSubPhase_ = StepSubPhase::None;
                    stepPhaseElapsedSeconds_ = 0.0;
                }
            }
            nominalComVelXY_ = (Vec3{nominalComXYMeters_.x, nominalComXYMeters_.y, 0.0} - prevNominalComXY) / dtSeconds;
            nominalComVelZ_ = 0.0;
            return;
        }

        // Continuous forward progression (Walk, Jog, Run)
        constexpr double kInitStartShiftDur = 0.10;
        constexpr double kFinalSettleTransferDur = 0.11;
        const double legLenRatio =
            std::clamp(
                std::min(profile_.morphology.leftLegLengthMeters(), profile_.morphology.rightLegLengthMeters()) / 0.90,
                0.78,
                1.20);

        if (stepSubPhase_ == StepSubPhase::ShiftWeight) {
            // Brief departure weight shift ONLY on Step #1 from standing rest (ramps forward velocity smoothly!)
            inFlightPhase_ = false;
            const double w = std::clamp(stepPhaseElapsedSeconds_ / kInitStartShiftDur, 0.0, 1.0);
            const Vec3 toEnd = stepComEndXY_ - Vec3{nominalComXYMeters_.x, nominalComXYMeters_.y, 0.0};
            const Vec3 stepDir = math::tryNormalize(toEnd).value_or(Vec3{std::cos(bodyYawRad_), std::sin(bodyYawRad_), 0.0});
            const Vec3 latToStance = stanceFootPos - 0.5 * (initialLeftFootPos_ + initialRightFootPos_);
            const double rampSpeed = 0.55 * currentStepCruiseSpeedMps_ * w;
            nominalComXYMeters_.x += stepDir.x * rampSpeed * dtSeconds + latToStance.x * (0.38 * dtSeconds / kInitStartShiftDur);
            nominalComXYMeters_.y += stepDir.y * rampSpeed * dtSeconds + latToStance.y * (0.38 * dtSeconds / kInitStartShiftDur);
            swingFootDesiredPos = swingStartFootPosWorld_;
            dynamicStepComOffsetZ_ = -0.012 * w;

            if (stepPhaseElapsedSeconds_ >= kInitStartShiftDur) {
                stepSubPhase_ = StepSubPhase::LiftFoot;
                stepPhaseElapsedSeconds_ = 0.0;
                continuousSwingElapsedSeconds_ = 0.0;
                stepComStartXY_ = Vec3{nominalComXYMeters_.x, nominalComXYMeters_.y, 0.0};
            }
        } else if (stepSubPhase_ == StepSubPhase::LiftFoot ||
                   stepSubPhase_ == StepSubPhase::SwingFoot ||
                   stepSubPhase_ == StepSubPhase::PlaceFoot) {
            continuousSwingElapsedSeconds_ += dtSeconds;
            const double T = std::max(0.22, continuousSwingDurationSeconds_);
            const double u = std::clamp(continuousSwingElapsedSeconds_ / T, 0.0, 1.0);
            stepSubPhase_ = (u < 0.16) ? StepSubPhase::LiftFoot
                                       : ((u < 0.84) ? StepSubPhase::SwingFoot : StepSubPhase::PlaceFoot);

            // 1. Low-ripple smooth swing trajectory (blends 55% constant-rate + 45% cycloid so mid-swing
            //    peak foot speed is 1.45x instead of 2.0x, eliminating mid-stance pelvis surge!)
            const double cyc = u - std::sin(2.0 * math::kPi * u) / (2.0 * math::kPi);
            const double baseHoriz = 0.55 * u + 0.45 * cyc;
            const double dBaseHorizDu = 0.55 + 0.45 * (1.0 - std::cos(2.0 * math::kPi * u));
            const double pawAmp =
                (activeGait_ == LocomotionGait::Run) ? 0.08
                                                     : ((activeGait_ == LocomotionGait::Jog) ? 0.04 : 0.0);
            const double horizProg = std::clamp(baseHoriz + pawAmp * std::sin(math::kPi * u * u) * (1.0 - u), 0.0, 1.04);

            double clearHeight = fbConfig_.stepFootClearanceMeters * 0.88;
            if (activeGait_ == LocomotionGait::Run) {
                clearHeight = 0.215 * legLenRatio; // High heel-up folding reduces swing leg inertia!
            } else if (activeGait_ == LocomotionGait::Jog) {
                clearHeight = 0.135 * legLenRatio;
            } else {
                clearHeight = 0.072 * legLenRatio;
            }

            const double blendFloor = 1.0 - (1.0 - u) * (1.0 - u);
            const double baseZ =
                (1.0 - blendFloor) * swingStartFootPosWorld_.z + blendFloor * nextFootTargetWorld_.z;
            const double sinBell = std::sin(math::kPi * std::pow(u, 0.86));
            const double swingZ = baseZ + clearHeight * sinBell * sinBell;

            swingFootDesiredPos = Vec3{
                swingStartFootPosWorld_.x + (nextFootTargetWorld_.x - swingStartFootPosWorld_.x) * horizProg,
                swingStartFootPosWorld_.y + (nextFootTargetWorld_.y - swingStartFootPosWorld_.y) * horizProg,
                swingZ};
            // Exact analytical foot velocity with physiological swing-speed cap
            const double duDt = 1.0 / T;
            const double dzDu =
                2.0 * (1.0 - u) * (nextFootTargetWorld_.z - swingStartFootPosWorld_.z) +
                clearHeight * math::kPi * std::sin(2.0 * math::kPi * u);
            Vec3 rawSwingVel{
                (nextFootTargetWorld_.x - swingStartFootPosWorld_.x) * dBaseHorizDu * duDt,
                (nextFootTargetWorld_.y - swingStartFootPosWorld_.y) * dBaseHorizDu * duDt,
                dzDu * duDt};
            const double swingVelMultiplier =
                (activeGait_ == LocomotionGait::Run) ? 1.56
                                                     : ((activeGait_ == LocomotionGait::Jog) ? 1.62 : 2.10);
            const double maxHorizFootVel = std::max(2.3, swingVelMultiplier * currentStepCruiseSpeedMps_);
            const double horizFootSpeed = std::hypot(rawSwingVel.x, rawSwingVel.y);
            if (horizFootSpeed > maxHorizFootVel) {
                const double scale = maxHorizFootVel / horizFootSpeed;
                rawSwingVel.x *= scale;
                rawSwingVel.y *= scale;
            }
            swingFootDesiredVel = rawSwingVel;
            swingFootDesiredYaw = wrapAnglePi(
                swingStartFootYawRad_ + wrapAnglePi(nextFootTargetYawRad_ - swingStartFootYawRad_) * smooth01(u));

            // Feature #2: Heel-to-Toe foot rollover (Swing foot: early plantarflexed push-off carry ->
            // late dorsiflexed toe-up heel-strike preparation!)
            if (u < 0.54) {
                const double wEarly = u / 0.54;
                const double carryAmp =
                    (activeGait_ == LocomotionGait::Run) ? 0.46
                    : ((activeGait_ == LocomotionGait::Jog) ? 0.32 : 0.22);
                swingFootDesiredPitch = carryAmp * std::sin(math::kPi * wEarly);
            } else {
                const double wHeel = (u - 0.54) / 0.46;
                const double heelStrikeDorsiAmp =
                    (activeGait_ == LocomotionGait::Run) ? 0.13
                    : ((activeGait_ == LocomotionGait::Jog) ? 0.17 : 0.23);
                swingFootDesiredPitch = -heelStrikeDorsiAmp * std::sin(0.85 * math::kPi * wHeel);
            }

            // 2. Stance-leg SLIP spring absorption, ankle push-off, and genuine airborne Flight Phase!
            const bool allowFlight =
                !isFinalClosingStep_ && !deceleratingWalk_ &&
                (activeGait_ == LocomotionGait::Jog || activeGait_ == LocomotionGait::Run);
            const double uTakeoff =
                allowFlight ? ((activeGait_ == LocomotionGait::Run) ? 0.56 : 0.68) : 1.0;

            if (allowFlight && u >= uTakeoff) {
                inFlightPhase_ = true;
                const double flightDur = std::max(0.05, 1.0 - uTakeoff) * T;
                const double f = std::clamp((u - uTakeoff) / std::max(0.05, 1.0 - uTakeoff), 0.0, 1.0);
                const double fSmooth = smooth01(f);
                const double dfSmoothDt = (6.0 * f * (1.0 - f)) / flightDur;
                const Vec3 travelDir =
                    math::tryNormalize(stepComEndXY_ - stepComStartXY_)
                        .value_or(Vec3{std::cos(bodyYawRad_), std::sin(bodyYawRad_), 0.0});
                const double trailLiftAmp =
                    ((activeGait_ == LocomotionGait::Run) ? 0.105 : 0.062) * legLenRatio;
                // sin^2 lift profile starts with zero vertical rate at f = 0 so the push-off leg
                // holds a crisp straight-leg "triple extension" right at liftoff before folding up!
                const double sLift = std::sin(0.82 * math::kPi * f);
                const double trailLiftZ = trailLiftAmp * sLift * sLift;
                const double dTrailLiftZDt =
                    trailLiftAmp * (0.82 * math::kPi / flightDur) * std::sin(1.64 * math::kPi * f);
                const double trailCarryAmp =
                    ((activeGait_ == LocomotionGait::Run) ? 0.36 : 0.22) * legLenRatio;
                const double trailCarryFwd = trailCarryAmp * fSmooth;
                stanceFootDesiredPos = Vec3{
                    stanceFootPos.x + travelDir.x * trailCarryFwd,
                    stanceFootPos.y + travelDir.y * trailCarryFwd,
                    stanceFootPos.z + trailLiftZ};
                stanceFootDesiredVel = Vec3{
                    travelDir.x * trailCarryAmp * dfSmoothDt,
                    travelDir.y * trailCarryAmp * dfSmoothDt,
                    dTrailLiftZDt};
                stanceFootDesiredPitch = 0.36 * (1.0 - 0.55 * f);
                dynamicStepComOffsetZ_ = -0.008;
            } else {
                inFlightPhase_ = false;
                stanceFootDesiredPos = stanceFootPos;
                stanceFootDesiredVel = Vec3{};
                if (allowFlight) {
                    // SLIP stance spring: flex knee in early-mid stance to absorb impact, then extend tall on push-off!
                    const double s = std::clamp(u / uTakeoff, 0.0, 1.0);
                    const double dipDepth =
                        ((activeGait_ == LocomotionGait::Run) ? 0.058 : 0.045) * legLenRatio;
                    if (s < 0.45) {
                        const double wComp = s / 0.45;
                        dynamicStepComOffsetZ_ = -0.008 - dipDepth * std::sin(0.5 * math::kPi * wComp);
                        if (!isFirstWalkStep_ && s < 0.25) {
                            stanceFootDesiredPitch = -0.10 * (1.0 - s / 0.25);
                        }
                    } else {
                        const double wPush = (s - 0.45) / 0.55;
                        // Extends tall (+0.022 to +0.028 m rise) for crisp push-off leg extension at s = 1.0!
                        const double launchRise = (activeGait_ == LocomotionGait::Run) ? 0.028 : 0.022;
                        dynamicStepComOffsetZ_ = -0.008 - dipDepth + (dipDepth + 0.008 + launchRise) * (wPush * wPush);
                        stanceFootDesiredPitch = 0.34 * std::sin(0.88 * math::kPi * wPush);
                    }
                } else {
                    const double brakingDip =
                        (deceleratingWalk_ && currentStepCruiseSpeedMps_ > 0.75) ? -0.022 : 0.0;
                    // Inverted-pendulum Walk: tall nearly-straight leg at mid-stance (-4 mm), natural compass dip at double-support
                    dynamicStepComOffsetZ_ =
                        -0.004 - 0.018 * (0.5 * (1.0 + std::cos(2.0 * math::kPi * u))) + brakingDip;
                    // Feature #2: Stance foot heel-to-toe rollover in Walk:
                    // Initial heel-rocker (u < 0.18) -> flat mid-stance -> heel-rise & toe-off push (u > 0.52)
                    if (!isFirstWalkStep_ && u < 0.18) {
                        stanceFootDesiredPitch = -0.12 * (1.0 - u / 0.18);
                    } else if (!isFinalClosingStep_ && u > 0.52) {
                        const double wToeOff = (u - 0.52) / 0.48;
                        stanceFootDesiredPitch = 0.26 * std::sin(0.88 * math::kPi * wToeOff);
                    }
                }
            }

            // 3. Smooth, continuous C^0/C^1 COM XY reference across [0, 1] (no reset/jump during Flight Phase!)
            const double prog = isFinalClosingStep_ ? (1.0 - (1.0 - u) * (1.0 - u)) : u;
            const Vec3 travelVec = stepComEndXY_ - stepComStartXY_;
            const Vec3 fwdUnit =
                math::tryNormalize(travelVec).value_or(Vec3{std::cos(bodyYawRad_), std::sin(bodyYawRad_), 0.0});
            const Vec3 perpUnit{-fwdUnit.y, fwdUnit.x, 0.0};
            const double stanceSideProj =
                math::dot(stanceFootPos - (stepComStartXY_ + travelVec * prog), perpUnit);
            const double latSwayAmp =
                (activeGait_ == LocomotionGait::Run) ? 0.06
                                                     : ((activeGait_ == LocomotionGait::Jog) ? 0.12 : 0.34);
            const double latSway = stanceSideProj * latSwayAmp * std::sin(math::kPi * u);

            nominalComXYMeters_.x = stepComStartXY_.x + travelVec.x * prog + perpUnit.x * latSway;
            nominalComXYMeters_.y = stepComStartXY_.y + travelVec.y * prog + perpUnit.y * latSway;

            if (u >= 1.0) {
                const bool endedFromFlight = allowFlight;
                inFlightPhase_ = false;
                Vec3 landedFootPos = nextFootTargetWorld_;
                if (endedFromFlight) {
                    // Plant along travel direction right where the airborne foot actually arrived,
                    // while clamping lateral coordinate to the planned foot track so legs never cross!
                    const Vec3& liveFoot = bodies_[swingRightFoot_ ? kFootRight : kFootLeft].position;
                    const double liveFwd = math::dot(liveFoot - nextFootTargetWorld_, fwdUnit);
                    const double clampedFwd = std::clamp(liveFwd, -0.22, 0.12);
                    landedFootPos = Vec3{
                        nextFootTargetWorld_.x + fwdUnit.x * clampedFwd,
                        nextFootTargetWorld_.y + fwdUnit.y * clampedFwd,
                        nextFootTargetWorld_.z};
                    nominalComXYMeters_.x = comState_.positionMeters.x;
                    nominalComXYMeters_.y = comState_.positionMeters.y;
                }
                swingFootDesiredPos = landedFootPos;
                swingFootDesiredPitch = 0.0;
                stanceFootDesiredPitch = 0.0;
                if (swingRightFoot_) {
                    initialRightFootPos_ = landedFootPos;
                    rightFootYawRad_ = nextFootTargetYawRad_;
                } else {
                    initialLeftFootPos_ = landedFootPos;
                    leftFootYawRad_ = nextFootTargetYawRad_;
                }
                isFirstWalkStep_ = false;
                if (isFinalClosingStep_) {
                    stepSubPhase_ = StepSubPhase::TransferWeight;
                    stepPhaseElapsedSeconds_ = 0.0;
                } else {
                    // Seamless cruise handoff: zero TransferWeight stop, next step starts next tick!
                    stepSubPhase_ = StepSubPhase::None;
                    stepPhaseElapsedSeconds_ = 0.0;
                }
            }
        } else if (stepSubPhase_ == StepSubPhase::TransferWeight) {
            inFlightPhase_ = false;
            swingFootDesiredPos = nextFootTargetWorld_;
            const double alpha = smooth01(stepPhaseElapsedSeconds_ / kFinalSettleTransferDur);
            nominalComXYMeters_.x =
                (1.0 - alpha) * nominalComXYMeters_.x + alpha * standingTargetFloorMeters_.x;
            nominalComXYMeters_.y =
                (1.0 - alpha) * nominalComXYMeters_.y + alpha * standingTargetFloorMeters_.y;
            dynamicStepComOffsetZ_ *= (1.0 - alpha);
            if (stepPhaseElapsedSeconds_ >= kFinalSettleTransferDur) {
                nominalComXYMeters_.x = standingTargetFloorMeters_.x;
                nominalComXYMeters_.y = standingTargetFloorMeters_.y;
                dynamicStepComOffsetZ_ = 0.0;
                stepSubPhase_ = StepSubPhase::None;
                stepPhaseElapsedSeconds_ = 0.0;
            }
        }

        const Vec3 rawComVel =
            (Vec3{nominalComXYMeters_.x, nominalComXYMeters_.y, 0.0} - prevNominalComXY) / dtSeconds;
        const double rawComSpeed = std::hypot(rawComVel.x, rawComVel.y);
        if (rawComSpeed > 4.6) {
            nominalComVelXY_ = rawComVel * (4.6 / rawComSpeed);
        } else {
            nominalComVelXY_ = rawComVel;
        }
        nominalComVelZ_ = std::clamp((dynamicStepComOffsetZ_ - prevDynamicOffsetZ) / dtSeconds, -1.5, 1.8);
        return;
    }

    // Branch B: Standalone isolated single-step (e.g. startSingleStep() when !walkingActive_)
    inFlightPhase_ = false;
    dynamicStepComOffsetZ_ = 0.0;
    const double effShiftDuration = fbConfig_.shiftWeightDurationSeconds;
    const double effTransferDuration = fbConfig_.transferWeightDurationSeconds;
    const double swingHorizDist = std::hypot(
        nextFootTargetWorld_.x - swingStartFootPosWorld_.x,
        nextFootTargetWorld_.y - swingStartFootPosWorld_.y);
    const double effSwingDuration =
        fbConfig_.swingFootDurationSeconds *
        ((swingHorizDist > 0.35) ? std::clamp(0.86 + 0.36 * swingHorizDist, 1.0, 1.24) : 1.0);

    switch (stepSubPhase_) {
        case StepSubPhase::ShiftWeight: {
            const double alpha = smooth01(stepPhaseElapsedSeconds_ / effShiftDuration);
            const double midFeetX = 0.5 * (initialLeftFootPos_.x + initialRightFootPos_.x);
            const double midFeetY = 0.5 * (initialLeftFootPos_.y + initialRightFootPos_.y);
            const double stanceGoalX = 0.15 * midFeetX + 0.85 * stanceFootPos.x;
            const double stanceGoalY = 0.15 * midFeetY + 0.85 * stanceFootPos.y;
            nominalComXYMeters_.x = (1.0 - alpha) * nominalComXYMeters_.x + alpha * stanceGoalX;
            nominalComXYMeters_.y = (1.0 - alpha) * nominalComXYMeters_.y + alpha * stanceGoalY;
            swingFootDesiredPos = swingStartFootPosWorld_;

            if (stepPhaseElapsedSeconds_ >= effShiftDuration) {
                stepSubPhase_ = StepSubPhase::LiftFoot;
                stepPhaseElapsedSeconds_ = 0.0;
            }
            break;
        }
        case StepSubPhase::LiftFoot: {
            const double alpha = smooth01(stepPhaseElapsedSeconds_ / fbConfig_.liftFootDurationSeconds);
            const Vec3 prevPos = swingFootDesiredPos;
            swingFootDesiredPos = Vec3{
                swingStartFootPosWorld_.x,
                swingStartFootPosWorld_.y,
                swingStartFootPosWorld_.z + fbConfig_.stepFootClearanceMeters * alpha};
            swingFootDesiredVel = (swingFootDesiredPos - prevPos) / dtSeconds;

            if (stepPhaseElapsedSeconds_ >= fbConfig_.liftFootDurationSeconds) {
                stepSubPhase_ = StepSubPhase::SwingFoot;
                stepPhaseElapsedSeconds_ = 0.0;
            }
            break;
        }
        case StepSubPhase::SwingFoot: {
            const double alpha = smooth01(stepPhaseElapsedSeconds_ / effSwingDuration);
            const Vec3 prevPos = swingFootDesiredPos;
            const double arcZ =
                swingStartFootPosWorld_.z +
                fbConfig_.stepFootClearanceMeters * (1.0 + 0.30 * std::sin(math::kPi * alpha));
            swingFootDesiredPos = Vec3{
                swingStartFootPosWorld_.x + (nextFootTargetWorld_.x - swingStartFootPosWorld_.x) * alpha,
                swingStartFootPosWorld_.y + (nextFootTargetWorld_.y - swingStartFootPosWorld_.y) * alpha,
                arcZ};
            swingFootDesiredVel = (swingFootDesiredPos - prevPos) / dtSeconds;
            swingFootDesiredYaw = wrapAnglePi(
                swingStartFootYawRad_ + wrapAnglePi(nextFootTargetYawRad_ - swingStartFootYawRad_) * alpha);

            nominalComXYMeters_.x =
                stanceFootPos.x + 0.46 * (nextFootTargetWorld_.x - stanceFootPos.x) * alpha;
            nominalComXYMeters_.y =
                stanceFootPos.y + 0.46 * (nextFootTargetWorld_.y - stanceFootPos.y) * alpha;

            if (stepPhaseElapsedSeconds_ >= effSwingDuration) {
                stepSubPhase_ = StepSubPhase::PlaceFoot;
                stepPhaseElapsedSeconds_ = 0.0;
            }
            break;
        }
        case StepSubPhase::PlaceFoot: {
            const double alpha = smooth01(stepPhaseElapsedSeconds_ / fbConfig_.placeFootDurationSeconds);
            const Vec3 prevPos = swingFootDesiredPos;
            swingFootDesiredPos = Vec3{
                nextFootTargetWorld_.x,
                nextFootTargetWorld_.y,
                nextFootTargetWorld_.z + fbConfig_.stepFootClearanceMeters * (1.0 - alpha)};
            swingFootDesiredVel = (swingFootDesiredPos - prevPos) / dtSeconds;
            swingFootDesiredYaw = nextFootTargetYawRad_;
            const double placeProg = 0.46 + 0.04 * alpha;
            nominalComXYMeters_.x =
                stanceFootPos.x + placeProg * (nextFootTargetWorld_.x - stanceFootPos.x);
            nominalComXYMeters_.y =
                stanceFootPos.y + placeProg * (nextFootTargetWorld_.y - stanceFootPos.y);

            if (stepPhaseElapsedSeconds_ >= fbConfig_.placeFootDurationSeconds) {
                swingFootDesiredPos = nextFootTargetWorld_;
                if (swingRightFoot_) {
                    initialRightFootPos_ = nextFootTargetWorld_;
                    rightFootYawRad_ = nextFootTargetYawRad_;
                } else {
                    initialLeftFootPos_ = nextFootTargetWorld_;
                    leftFootYawRad_ = nextFootTargetYawRad_;
                }
                stepSubPhase_ = StepSubPhase::TransferWeight;
                stepPhaseElapsedSeconds_ = 0.0;
            }
            break;
        }
        case StepSubPhase::TransferWeight: {
            swingFootDesiredPos = nextFootTargetWorld_;
            const double alpha = smooth01(stepPhaseElapsedSeconds_ / effTransferDuration);
            const double midX =
                0.5 * (initialLeftFootPos_.x + initialRightFootPos_.x) -
                0.05 * std::cos(bodyYawRad_);
            const double midY =
                0.5 * (initialLeftFootPos_.y + initialRightFootPos_.y) -
                0.05 * std::sin(bodyYawRad_);
            nominalComXYMeters_.x =
                (1.0 - alpha) * nominalComXYMeters_.x + alpha * midX;
            nominalComXYMeters_.y =
                (1.0 - alpha) * nominalComXYMeters_.y + alpha * midY;

            if (stepPhaseElapsedSeconds_ >= effTransferDuration) {
                nominalComXYMeters_.x = midX;
                nominalComXYMeters_.y = midY;
                stepSubPhase_ = StepSubPhase::None;
                stepPhaseElapsedSeconds_ = 0.0;
            }
            break;
        }
        case StepSubPhase::None:
            break;
    }
    nominalComVelXY_ =
        (Vec3{nominalComXYMeters_.x, nominalComXYMeters_.y, 0.0} - prevNominalComXY) / dtSeconds;
    nominalComVelZ_ = 0.0;
}

void FullBodyStandScenario::updateLegIkForFootTargets() noexcept {
    // Sagittal 2-link leg IK (Hip pitch, Knee flexion, Ankle pitch) so joint motors
    // actively lift, swing, and place the leg in coordination with foot trajectories.
    // On the stance leg during upright walking, bias hipWorld.z slightly upward (+0.022 m)
    // so the stance leg stays tall and nearly straight while the swing leg flexes to clear the floor!
    const auto& morph = profile_.morphology;
    const double hipHalfY = morph.hipSpacingMeters * 0.5;
    const double ankleLocalXOnFoot = (morph.footBackMeters - morph.footFrontMeters) * 0.5;

    auto solveLegAngles = [&](double ySign,
                              bool isLeft,
                              double l1,
                              double l2,
                              double footHalfH,
                              const Vec3& desiredFootCenter,
                              std::size_t hipJnt,
                              std::size_t kneeJnt,
                              std::size_t ankleJnt) {
        const bool isSwingLeg =
            (stepSubPhase_ == StepSubPhase::LiftFoot ||
             stepSubPhase_ == StepSubPhase::SwingFoot ||
             stepSubPhase_ == StepSubPhase::PlaceFoot) &&
            ((isLeft && !swingRightFoot_) || (!isLeft && swingRightFoot_));

        const Vec3 hipWorld =
            bodies_[kPelvis].worldFromLocal(Vec3{0.0, ySign * hipHalfY, 0.0});
        const double footYaw = isLeft ? desiredLeftFootYawRad_ : desiredRightFootYawRad_;
        const double legSagittalYaw = bodyYawRad_ + 0.70 * wrapAnglePi(footYaw - bodyYawRad_);
        const double pelvisPitchApprox =
            std::asin(std::clamp(-desiredPelvisOrientation_.rotate(Vec3{1.0, 0.0, 0.0}).z, -0.5, 0.5));
        const Quaternion legSagittalFrame = makeYawPitchQuaternion(legSagittalYaw, pelvisPitchApprox);
        const Vec3 ankleOffsetWorld{
            ankleLocalXOnFoot * std::cos(footYaw),
            ankleLocalXOnFoot * std::sin(footYaw),
            footHalfH};
        Vec3 effFootCenter = desiredFootCenter;
        if (inFlightPhase_) {
            // In ballistic Flight Phase, solve leg IK purely relative to the live airborne COM
            // so internal Hip/Knee/Ankle joint angles lift and swing the legs cleanly in mid-air!
            effFootCenter.x += (comState_.positionMeters.x - nominalComXYMeters_.x);
            effFootCenter.y += (comState_.positionMeters.y - nominalComXYMeters_.y);
        }
        const Vec3 ankleTarget = effFootCenter + ankleOffsetWorld;
        const Vec3 rawDeltaLocal =
            legSagittalFrame.conjugate().rotate(ankleTarget - hipWorld);

        // When crouching in place (not stepping), keep the pelvis centered over the ankle (dx = 0)
        const double dx = (isStepping() || crouchDepthMeters_ <= 0.005) ? rawDeltaLocal.x : 0.0;
        double dz = rawDeltaLocal.z;
        const bool footIsAirborne = (desiredFootCenter.z > footHalfH + 0.004);
        if (crouchDepthMeters_ > 0.005 && !isStepping()) {
            const double nominalHipZ = 2.0 * footHalfH + l2 + l1;
            const double crouchedHipZ = std::min(hipWorld.z, nominalHipZ - crouchDepthMeters_);
            dz = std::min(-0.15, ankleTarget.z - crouchedHipZ);
        } else if (!isSwingLeg && isStepping() && !inFlightPhase_ && !footIsAirborne &&
                   activeGait_ == LocomotionGait::Walk) {
            // Upright Walk stance leg: tall natural human stance knee (~5-7 deg at mid-stance)
            // blended with suspension compliance so the leg visibly extends straight without lifting the foot!
            const double straightChord = (l1 + l2) * 0.998;
            const double stanceVertZ = std::sqrt(std::max(
                (0.55 * (l1 + l2)) * (0.55 * (l1 + l2)),
                straightChord * straightChord - dx * dx));
            dz = std::min(-0.15, 0.38 * rawDeltaLocal.z - 0.62 * stanceVertZ);
        } else {
            // Swing leg, SLIP spring stance leg (Jog/Run), or Flight Phase airborne trailing leg:
            // directly solve exact ankle-to-hip chord so SLIP knee flexes on landing & extends on push-off!
            dz = std::min(-0.15, rawDeltaLocal.z);
        }
        const double dist = std::clamp(std::hypot(dx, dz), 0.18, (l1 + l2) - 0.002);

        const double cosKnee = std::clamp(
            (l1 * l1 + l2 * l2 - dist * dist) / (2.0 * l1 * l2),
            -1.0,
            1.0);
        const double kneeFlexionRad = math::kPi - std::acos(cosKnee);

        const double alpha = std::asin(std::clamp((l2 * std::sin(kneeFlexionRad)) / dist, -1.0, 1.0));
        const double linePitch = std::atan2(-dx, -dz);
        const double hipPitchRad = linePitch - alpha;
        const double footPitchBias = isLeft ? desiredLeftFootPitchRad_ : desiredRightFootPitchRad_;
        const double anklePitchRad = -(hipPitchRad + kneeFlexionRad) + footPitchBias;

        joints_[hipJnt].setTargetAngleRadians(hipPitchRad);
        joints_[kneeJnt].setTargetAngleRadians(kneeFlexionRad);
        joints_[ankleJnt].setTargetAngleRadians(anklePitchRad);
    };

    solveLegAngles(
        -1.0,
        true,
        morph.segment(agent::BodyPartId::LeftUpperLeg).lengthMeters,
        morph.segment(agent::BodyPartId::LeftLowerLeg).lengthMeters,
        morph.segment(agent::BodyPartId::LeftFoot).lengthMeters * 0.5,
        desiredLeftFootPosWorld_,
        kJointHipLeft,
        kJointKneeLeft,
        kJointAnkleLeft);
    solveLegAngles(
        1.0,
        false,
        morph.segment(agent::BodyPartId::RightUpperLeg).lengthMeters,
        morph.segment(agent::BodyPartId::RightLowerLeg).lengthMeters,
        morph.segment(agent::BodyPartId::RightFoot).lengthMeters * 0.5,
        desiredRightFootPosWorld_,
        kJointHipRight,
        kJointKneeRight,
        kJointAnkleRight);
}

void FullBodyStandScenario::applyBalanceControl(double dtSeconds) noexcept {
    (void)dtSeconds;
    // Update current COM state before computing balance feedback
    comState_ = physics::computeCenterOfMass(bodies_);

    const double comErrX = comState_.positionMeters.x - nominalComXYMeters_.x;
    const double comErrY = comState_.positionMeters.y - nominalComXYMeters_.y;
    const double comVelX = comState_.velocityMetersPerSecond.x;
    const double comVelY = comState_.velocityMetersPerSecond.y;

    // 1. Sagittal leg joint targets and 3D leg orientations
    const double cosYaw = std::cos(bodyYawRad_);
    const double sinYaw = std::sin(bodyYawRad_);
    const double comVelErrX = comVelX - nominalComVelXY_.x;
    const double comVelErrY = comVelY - nominalComVelXY_.y;
    const double fwdComErr = comErrX * cosYaw + comErrY * sinYaw;
    const double fwdComVelErr = comVelErrX * cosYaw + comVelErrY * sinYaw;

    const double plantedFootSpan = std::hypot(
        initialLeftFootPos_.x - initialRightFootPos_.x,
        initialLeftFootPos_.y - initialRightFootPos_.y);
    if (isStepping() || crouchDepthMeters_ > 0.005 || plantedFootSpan > 0.23) {
        updateLegIkForFootTargets();
    } else {
        joints_[kJointKneeLeft].setTargetAngleRadians(0.0);
        joints_[kJointKneeRight].setTargetAngleRadians(0.0);
        joints_[kJointAnkleLeft].setTargetAngleRadians(0.0);
        joints_[kJointAnkleRight].setTargetAngleRadians(0.0);
        joints_[kJointHipLeft].setTargetAngleRadians(0.0);
        joints_[kJointHipRight].setTargetAngleRadians(0.0);
    }
    const double balanceGainScale = inFlightPhase_ ? 0.0 : 1.0;
    const double ankleBalanceOffset = balanceGainScale * std::clamp(
        -fbConfig_.ankleComPitchFeedbackGain * fwdComErr - 0.35 * fwdComVelErr,
        -0.25,
        0.25);
    const double hipBalanceOffset = balanceGainScale * std::clamp(
        -fbConfig_.hipComPitchFeedbackGain * fwdComErr - 0.25 * fwdComVelErr,
        -0.25,
        0.25);
    joints_[kJointAnkleLeft].setTargetAngleRadians(
        joints_[kJointAnkleLeft].config().targetAngleRadians + ankleBalanceOffset);
    joints_[kJointAnkleRight].setTargetAngleRadians(
        joints_[kJointAnkleRight].config().targetAngleRadians + ankleBalanceOffset);
    joints_[kJointHipLeft].setTargetAngleRadians(
        joints_[kJointHipLeft].config().targetAngleRadians + hipBalanceOffset);
    joints_[kJointHipRight].setTargetAngleRadians(
        joints_[kJointHipRight].config().targetAngleRadians + hipBalanceOffset);

    // 2. Upright / Heading / Gaze / Arm IK orientation PD motor torques
    const std::pair<std::size_t, Quaternion> postureTargets[] = {
        {kPelvis, desiredPelvisOrientation_},
        {kSpineLower, desiredSpineLowerOrientation_},
        {kSpineUpper, desiredSpineUpperOrientation_},
        {kHead, desiredHeadOrientation_},
        {kUpperArmLeft, desiredUpperArmLeftOrientation_},
        {kLowerArmLeft, desiredLowerArmLeftOrientation_},
        {kHandLeft, desiredHandLeftOrientation_},
        {kUpperArmRight, desiredUpperArmRightOrientation_},
        {kLowerArmRight, desiredLowerArmRightOrientation_},
        {kHandRight, desiredHandRightOrientation_}};
    for (const auto& [idx, targetQuat] : postureTargets) {
        physics::RigidBody& b = bodies_[idx];
        const Vec3 rotErr = orientationErrorToTargetWorld(b.orientation, targetQuat);
        const Vec3 desiredAlpha =
            rotErr * 320.0 - b.angularVelocity * 36.0;
        b.applyTorque(b.inertiaWorld() * desiredAlpha);
    }

    // Axial bone-twist alignment on UpperLeg & LowerLeg:
    // Because both Hip and Ankle have Z-twist unlocked for foot turning, a fully extended leg (knee ~ 0 deg)
    // has a collinear nullspace around its longitudinal bone axis (+Z_local). Aligning each leg segment's
    // lateral hinge axis (+Y_local) with the foot/pelvis yaw plane prevents any axial "barber-pole" spinning!
    const std::pair<std::size_t, double> legTwistTargets[] = {
        {kUpperLegLeft, bodyYawRad_ + 0.70 * wrapAnglePi(desiredLeftFootYawRad_ - bodyYawRad_)},
        {kLowerLegLeft, desiredLeftFootYawRad_},
        {kUpperLegRight, bodyYawRad_ + 0.70 * wrapAnglePi(desiredRightFootYawRad_ - bodyYawRad_)},
        {kLowerLegRight, desiredRightFootYawRad_}};
    for (const auto& [legIdx, legYaw] : legTwistTargets) {
        physics::RigidBody& b = bodies_[legIdx];
        const Vec3 boneAxisZ = b.orientation.rotate(Vec3{0.0, 0.0, 1.0});
        const Vec3 curLatY = b.orientation.rotate(Vec3{0.0, 1.0, 0.0});
        const Vec3 refLatY{-std::sin(legYaw), std::cos(legYaw), 0.0};
        const Vec3 desiredLatY =
            math::tryNormalize(refLatY - boneAxisZ * math::dot(refLatY, boneAxisZ)).value_or(curLatY);
        const double twistErr =
            std::atan2(math::dot(math::cross(curLatY, desiredLatY), boneAxisZ), math::dot(curLatY, desiredLatY));
        const double axialOmega = math::dot(b.angularVelocity, boneAxisZ);
        const Vec3 axialAlpha = boneAxisZ * (twistErr * 240.0 - axialOmega * 28.0);
        b.applyTorque(b.inertiaWorld() * axialAlpha);
    }

    // 3. Whole-body COM restoring wrench:
    //    - Disabled completely (0 N) when airborne (`inFlightPhase_ == true`) so the body obeys pure
    //      Newtonian ballistic flight (gravity only)!
    //    - While grounded, tracks reference velocity `nominalComVelXY_` and `nominalComVelZ_` without
    //      ever lifting COM above leg length (preserving stance foot contact throughout Walk!).
    if (!inFlightPhase_) {
        const double legSupportCap = std::min(
            capabilityFeedback_.leftSingleLegSupportCapacity,
            capabilityFeedback_.rightSingleLegSupportCapacity);
        const double horizCapScale =
            (std::abs(legSupportCap - 1.0) < 0.03)
                ? 1.0
                : std::clamp(0.45 + 0.55 * legSupportCap, 0.52, 1.30);
        const double gaitForceScale =
            (activeGait_ == LocomotionGait::Run) ? 1.85
                                                 : ((activeGait_ == LocomotionGait::Jog) ? 1.48 : 1.0);
        const double maxHorizRestoreN = 360.0 * horizCapScale * gaitForceScale;
        const double liveFootSepXY = std::hypot(
            bodies_[kFootLeft].position.x - bodies_[kFootRight].position.x,
            bodies_[kFootLeft].position.y - bodies_[kFootRight].position.y);
        // Never apply a positive upward boost > 0 in Walk (which lifted the stance foot off the floor!);
        // instead allow natural compass-gait/SLIP height lowering via dynamicStepComOffsetZ_.
        const double stanceSpanDipZ =
            (isStepping() && !isContinuousGaitStep_ && crouchDepthMeters_ <= 0.005)
                ? (-0.035 * std::max(0.0, liveFootSepXY - 0.20))
                : dynamicStepComOffsetZ_;
        const double targetComZ =
            multiLimbSupportState_.meanSupportHeightMeters +
            nominalComXYMeters_.z + stanceSpanDipZ - crouchDepthMeters_;
        const double comErrZ = comState_.positionMeters.z - targetComZ;
        const double comVelErrZ = comState_.velocityMetersPerSecond.z - nominalComVelZ_;
        const double fxRestore =
            (-fbConfig_.comHorizontalKp * comErrX - (fbConfig_.comHorizontalKd * gaitForceScale) * comVelErrX) *
            horizCapScale;
        const double fyRestore =
            (-fbConfig_.comHorizontalKp * comErrY - (fbConfig_.comHorizontalKd * gaitForceScale) * comVelErrY) *
            horizCapScale;
        const double fzRestore =
            (-3400.0 * comErrZ - 360.0 * comVelErrZ) * fbConfig_.comVerticalSupportScale;
        const double maxUpwardSupportN =
            (activeGait_ == LocomotionGait::Walk) ? 650.0 : 1150.0;
        const Vec3 restoreForce{
            std::clamp(fxRestore, -maxHorizRestoreN, maxHorizRestoreN),
            std::clamp(fyRestore, -maxHorizRestoreN, maxHorizRestoreN),
            std::clamp(fzRestore, -380.0, maxUpwardSupportN)};

        bodies_[kPelvis].applyCentralForce(restoreForce * 0.65);
        bodies_[kSpineUpper].applyCentralForce(restoreForce * 0.35);

        // Track foot trajectories ONLY while not in airborne Flight Phase
        for (std::size_t fIdx : {kFootLeft, kFootRight}) {
            const bool isLeft = (fIdx == kFootLeft);
            const bool isSwingFoot =
                (stepSubPhase_ == StepSubPhase::LiftFoot ||
                 stepSubPhase_ == StepSubPhase::SwingFoot ||
                 stepSubPhase_ == StepSubPhase::PlaceFoot) &&
                ((isLeft && !swingRightFoot_) || (!isLeft && swingRightFoot_));

            const Vec3& targetFootPos = isLeft ? desiredLeftFootPosWorld_ : desiredRightFootPosWorld_;
            const Vec3& targetFootVel = isLeft ? desiredLeftFootVelWorld_ : desiredRightFootVelWorld_;
            physics::RigidBody& foot = bodies_[fIdx];
            const Vec3 footPosErr = targetFootPos - foot.position;
            const Vec3 footVelErr = targetFootVel - foot.linearVelocity;
            const double fz =
                isSwingFoot
                    ? (footPosErr.z * 3200.0 + footVelErr.z * 220.0)
                    : -110.0; // Firm downward ground seating on planted stance foot!
            const Vec3 footForce{
                footPosErr.x * 2600.0 + footVelErr.x * 180.0,
                footPosErr.y * 2600.0 + footVelErr.y * 180.0,
                fz};
            foot.applyCentralForce(footForce);
        }
    }
}

void FullBodyStandScenario::step(double dtSeconds) {
    if (!fbConfig_.enabled || hasError_) {
        return;
    }

    simulationTimeSeconds_ += dtSeconds;

    for (auto& body : bodies_) {
        body.clearAccumulators();
    }

    const double g = config_.physics.gravityZMetersPerSecondSquared;
    for (auto& body : bodies_) {
        body.applyCentralForce(Vec3{0.0, 0.0, g * body.mass});
    }

    if (pushRemainingSeconds_ > 0.0) {
        bodies_[kSpineUpper].applyCentralForce(pushForceNewtons_);
        lastPushPointWorld_ = bodies_[kSpineUpper].position;
        pushRemainingSeconds_ = std::max(0.0, pushRemainingSeconds_ - dtSeconds);
    }

    updateContinuousWalkPlanner(dtSeconds);
    updateSingleStepStateMachine(dtSeconds);
    updateGazeAndPostureTargets(dtSeconds);
    updateRightArmReachAndIk(dtSeconds);
    applyBalanceControl(dtSeconds);

    for (auto& body : bodies_) {
        body.integrateVelocities(dtSeconds);
    }

    std::vector<double> leftFootImpulseSum(footLocalCorners_.size(), 0.0);
    std::vector<double> rightFootImpulseSum(footLocalCorners_.size(), 0.0);
    std::vector<double> leftHandImpulseSum(handLocalSamplePoints_.size(), 0.0);
    std::vector<double> rightHandImpulseSum(handLocalSamplePoints_.size(), 0.0);

    for (std::size_t j = 0; j < joints_.size(); ++j) {
        const auto [pIdx, cIdx] = jointBodyPairs_[j];
        joints_[j].prepareVelocityConstraints(bodies_[pIdx], bodies_[cIdx], dtSeconds);
    }

    const int iterations = std::max(18, config_.physics.solverIterations);
    for (int iter = 0; iter < iterations; ++iter) {
        // 1. 両足および両手の 3D環境接触（床 + BoxCollider）を解決
        worldContactSolver_.solveBodyContacts(
            bodies_[kFootLeft],
            footLocalCorners_,
            environmentColliders_,
            dtSeconds,
            leftFootWorldContacts_);
        worldContactSolver_.solveBodyContacts(
            bodies_[kFootRight],
            footLocalCorners_,
            environmentColliders_,
            dtSeconds,
            rightFootWorldContacts_);
        worldContactSolver_.solveBodyContacts(
            bodies_[kHandLeft],
            handLocalSamplePoints_,
            environmentColliders_,
            dtSeconds,
            leftHandWorldContacts_);
        worldContactSolver_.solveBodyContacts(
            bodies_[kHandRight],
            handLocalSamplePoints_,
            environmentColliders_,
            dtSeconds,
            rightHandWorldContacts_);

        for (std::size_t k = 0; k < leftFootWorldContacts_.size() && k < leftFootImpulseSum.size(); ++k) {
            leftFootImpulseSum[k] += leftFootWorldContacts_[k].normalImpulseNs;
        }
        for (std::size_t k = 0; k < rightFootWorldContacts_.size() && k < rightFootImpulseSum.size(); ++k) {
            rightFootImpulseSum[k] += rightFootWorldContacts_[k].normalImpulseNs;
        }
        for (std::size_t k = 0; k < leftHandWorldContacts_.size() && k < leftHandImpulseSum.size(); ++k) {
            leftHandImpulseSum[k] += leftHandWorldContacts_[k].normalImpulseNs;
        }
        for (std::size_t k = 0; k < rightHandWorldContacts_.size() && k < rightHandImpulseSum.size(); ++k) {
            rightHandImpulseSum[k] += rightHandWorldContacts_[k].normalImpulseNs;
        }

        // 2. 全身関節チェーンの速度制約を解決
        for (std::size_t j = 0; j < joints_.size(); ++j) {
            const auto [pIdx, cIdx] = jointBodyPairs_[j];
            joints_[j].solveVelocityConstraints(bodies_[pIdx], bodies_[cIdx], dtSeconds);
        }

        // Enforce target posture damping on Pelvis, Spine, Head, Arms, and Feet inside solver
        const Quaternion leftFootQuat = makeYawPitchQuaternion(desiredLeftFootYawRad_, desiredLeftFootPitchRad_);
        const Quaternion rightFootQuat = makeYawPitchQuaternion(desiredRightFootYawRad_, desiredRightFootPitchRad_);
        const std::pair<std::size_t, Quaternion> solverTargets[] = {
            {kPelvis, desiredPelvisOrientation_},
            {kSpineLower, desiredSpineLowerOrientation_},
            {kSpineUpper, desiredSpineUpperOrientation_},
            {kHead, desiredHeadOrientation_},
            {kUpperArmLeft, desiredUpperArmLeftOrientation_},
            {kLowerArmLeft, desiredLowerArmLeftOrientation_},
            {kHandLeft, desiredHandLeftOrientation_},
            {kUpperArmRight, desiredUpperArmRightOrientation_},
            {kLowerArmRight, desiredLowerArmRightOrientation_},
            {kHandRight, desiredHandRightOrientation_},
            {kFootLeft, leftFootQuat},
            {kFootRight, rightFootQuat}};
        for (const auto& [idx, targetQuat] : solverTargets) {
            physics::RigidBody& b = bodies_[idx];
            const Vec3 rotErr = orientationErrorToTargetWorld(b.orientation, targetQuat);
            b.angularVelocity = rotErr * 12.0;
        }

        // Damp ONLY the 1-DOF axial spin around each leg segment's bone axis (+Z_local) inside solver
        // so sagittal Hip/Knee/Ankle hinge velocities are completely untouched while axial spinning is zero!
        const std::pair<std::size_t, double> solverLegTwists[] = {
            {kUpperLegLeft, bodyYawRad_ + 0.70 * wrapAnglePi(desiredLeftFootYawRad_ - bodyYawRad_)},
            {kLowerLegLeft, desiredLeftFootYawRad_},
            {kUpperLegRight, bodyYawRad_ + 0.70 * wrapAnglePi(desiredRightFootYawRad_ - bodyYawRad_)},
            {kLowerLegRight, desiredRightFootYawRad_}};
        for (const auto& [legIdx, legYaw] : solverLegTwists) {
            physics::RigidBody& b = bodies_[legIdx];
            const Vec3 boneAxisZ = b.orientation.rotate(Vec3{0.0, 0.0, 1.0});
            const Vec3 curLatY = b.orientation.rotate(Vec3{0.0, 1.0, 0.0});
            const Vec3 refLatY{-std::sin(legYaw), std::cos(legYaw), 0.0};
            const Vec3 desiredLatY =
                math::tryNormalize(refLatY - boneAxisZ * math::dot(refLatY, boneAxisZ)).value_or(curLatY);
            const double twistErr =
                std::atan2(math::dot(math::cross(curLatY, desiredLatY), boneAxisZ), math::dot(curLatY, desiredLatY));
            const double curAxialOmega = math::dot(b.angularVelocity, boneAxisZ);
            b.angularVelocity += boneAxisZ * (twistErr * 14.0 - curAxialOmega);
        }

        // Note: Do NOT inject pelvis velocity deltas inside the 18-iteration Gauss-Seidel loop!
        // In Flight Phase, comShiftXY calculated ONCE before the solver loop keeps airborne foot targets
        // moving smoothly with the ballistic COM while fzRestore = fxRestore = fyRestore = 0!
        for (std::size_t fIdx : {kFootLeft, kFootRight}) {
            const bool isLeft = (fIdx == kFootLeft);
            const bool isSwingFoot =
                (stepSubPhase_ == StepSubPhase::LiftFoot ||
                 stepSubPhase_ == StepSubPhase::SwingFoot ||
                 stepSubPhase_ == StepSubPhase::PlaceFoot) &&
                ((isLeft && !swingRightFoot_) || (!isLeft && swingRightFoot_));

            Vec3 targetPos = isLeft ? desiredLeftFootPosWorld_ : desiredRightFootPosWorld_;
            Vec3 targetVel = isLeft ? desiredLeftFootVelWorld_ : desiredRightFootVelWorld_;
            if (inFlightPhase_) {
                targetPos.x += (comState_.positionMeters.x - nominalComXYMeters_.x);
                targetPos.y += (comState_.positionMeters.y - nominalComXYMeters_.y);
                // Symmetric cruise-centered relative foot velocities in Flight Phase so mid-air speed
                // stays right at ballistic cruise velocity (~2.5 m/s Jog, ~3.6 m/s Run)!
                const Vec3 cruiseBaseXY{
                    0.5 * (comState_.velocityMetersPerSecond.x + nominalComVelXY_.x),
                    0.5 * (comState_.velocityMetersPerSecond.y + nominalComVelXY_.y),
                    0.0};
                const Vec3 halfDiffVel{
                    0.5 * (desiredLeftFootVelWorld_.x - desiredRightFootVelWorld_.x),
                    0.5 * (desiredLeftFootVelWorld_.y - desiredRightFootVelWorld_.y),
                    0.0};
                const double signRel = isLeft ? 1.0 : -1.0;
                targetVel.x = cruiseBaseXY.x + signRel * halfDiffVel.x;
                targetVel.y = cruiseBaseXY.y + signRel * halfDiffVel.y;
            }
            physics::RigidBody& foot = bodies_[fIdx];
            // Zero XY position pull in Flight Phase so (v_left + v_right)/2 == v_COM identically!
            const double posGainXY = inFlightPhase_ ? 0.0 : 16.0;
            foot.linearVelocity.x =
                targetVel.x + std::clamp((targetPos.x - foot.position.x) * posGainXY, -2.6, 2.6);
            foot.linearVelocity.y =
                targetVel.y + std::clamp((targetPos.y - foot.position.y) * posGainXY, -2.6, 2.6);
            if (isSwingFoot || inFlightPhase_) {
                foot.linearVelocity.z =
                    targetVel.z + std::clamp((targetPos.z - foot.position.z) * 18.0, -2.6, 2.6);
            } else if (foot.position.z > targetPos.z + 0.0015) {
                foot.linearVelocity.z =
                    std::min(foot.linearVelocity.z, (targetPos.z - foot.position.z) * 16.0);
            }
        }
    }

    // 反復合計インパルスから平均法線力を確定
    const double invDt = 1.0 / dtSeconds;
    auto finalizeImpulses = [invDt](
        std::vector<physics::WorldContactPoint>& contacts,
        const std::vector<double>& sums) {
        for (std::size_t k = 0; k < contacts.size() && k < sums.size(); ++k) {
            contacts[k].normalImpulseNs = sums[k];
            contacts[k].normalForceNewtons = sums[k] * invDt;
        }
    };
    finalizeImpulses(leftFootWorldContacts_, leftFootImpulseSum);
    finalizeImpulses(rightFootWorldContacts_, rightFootImpulseSum);
    finalizeImpulses(leftHandWorldContacts_, leftHandImpulseSum);
    finalizeImpulses(rightHandWorldContacts_, rightHandImpulseSum);

    // 既存メトリクス・JSON互換用に FloorContact 配列も更新
    leftFootContacts_ = physics::WorldContactSolver::toLegacyFloorContacts(leftFootWorldContacts_);
    rightFootContacts_ = physics::WorldContactSolver::toLegacyFloorContacts(rightFootWorldContacts_);

    for (auto& body : bodies_) {
        if (!body.integratePositions(dtSeconds)) {
            failWithDiagnostics("Quaternion normalization failed in FullBodyStandScenario");
            return;
        }
        if (!body.isFiniteState() ||
            math::length(body.linearVelocity) > config_.physics.maxSpeedMetersPerSecond ||
            math::length(body.angularVelocity) > config_.physics.maxAngularSpeedRadiansPerSecond) {
            failWithDiagnostics("RigidBody state out of bounds in FullBodyStandScenario");
            return;
        }
    }

    for (std::size_t j = 0; j < joints_.size(); ++j) {
        const auto [pIdx, cIdx] = jointBodyPairs_[j];
        joints_[j].updateKinematics(bodies_[pIdx], bodies_[cIdx]);
    }

    headDirectionWorld_ = bodies_[kHead].orientation.rotate(Vec3{1.0, 0.0, 0.0});
    chestDirectionWorld_ = bodies_[kSpineUpper].orientation.rotate(Vec3{1.0, 0.0, 0.0});
    leftEyeOriginWorld_ = bodies_[kHead].worldFromLocal(
        Vec3{dims_.eyeForwardOffsetMeters, -dims_.eyeSeparationMeters * 0.5, 0.0});
    rightEyeOriginWorld_ = bodies_[kHead].worldFromLocal(
        Vec3{dims_.eyeForwardOffsetMeters, dims_.eyeSeparationMeters * 0.5, 0.0});

    // Post-integration Vestibulo-Ocular Reflex (VOR) stabilization:
    // Once the initial saccade has acquired the target (targetElapsedSeconds_ >= 0.16 s),
    // recompute each eye's exact orientation relative to the newly integrated 3D Head frame
    // so rapid head pitch/roll/yaw during approach, crouching, or braking NEVER causes the
    // binocular gaze rays to drift off the target!
    if (hasLookTarget_ && targetElapsedSeconds_ >= 0.16) {
        const double horizDistPost = std::hypot(
            lookTargetWorldMeters_.x - bodies_[kHead].position.x,
            lookTargetWorldMeters_.y - bodies_[kHead].position.y);
        const double nearBlendPost = std::clamp((1.10 - horizDistPost) / 0.65, 0.0, 1.0);
        const double minPitchPost = -fbConfig_.eyeMaxPitchUpRadians - 0.45 * nearBlendPost;
        const double maxPitchPost = -fbConfig_.eyeMaxPitchDownRadians + 0.45 * nearBlendPost;
        const double maxYawPost = fbConfig_.eyeMaxYawRadians + 0.25 * nearBlendPost;
        double lYaw = 0.0, lPitch = 0.0, rYaw = 0.0, rPitch = 0.0;
        computeYawPitchInFrame(
            bodies_[kHead].orientation, leftEyeOriginWorld_, lookTargetWorldMeters_, lYaw, lPitch);
        computeYawPitchInFrame(
            bodies_[kHead].orientation, rightEyeOriginWorld_, lookTargetWorldMeters_, rYaw, rPitch);
        if (std::abs(lYaw) <= maxYawPost && std::abs(rYaw) <= maxYawPost) {
            leftEyeYawInHeadRad_ = std::clamp(lYaw, -maxYawPost, maxYawPost);
            leftEyePitchInHeadRad_ = std::clamp(lPitch, minPitchPost, maxPitchPost);
            rightEyeYawInHeadRad_ = std::clamp(rYaw, -maxYawPost, maxYawPost);
            rightEyePitchInHeadRad_ = std::clamp(rPitch, minPitchPost, maxPitchPost);
        }
    }

    const Quaternion leftEyeLocalRot =
        makeYawPitchQuaternion(leftEyeYawInHeadRad_, leftEyePitchInHeadRad_);
    const Quaternion rightEyeLocalRot =
        makeYawPitchQuaternion(rightEyeYawInHeadRad_, rightEyePitchInHeadRad_);
    leftEyeDirectionWorld_ =
        (bodies_[kHead].orientation * leftEyeLocalRot).rotate(Vec3{1.0, 0.0, 0.0});
    rightEyeDirectionWorld_ =
        (bodies_[kHead].orientation * rightEyeLocalRot).rotate(Vec3{1.0, 0.0, 0.0});
    eyeDirectionWorld_ =
        math::tryNormalize(leftEyeDirectionWorld_ + rightEyeDirectionWorld_)
            .value_or(headDirectionWorld_);

    refreshBalanceMetrics();
    updateJointStrengthAndCapabilityTelemetry(dtSeconds);
}

void FullBodyStandScenario::updateJointStrengthAndCapabilityTelemetry(double dtSeconds) noexcept {
    (void)dtSeconds;
    const auto& morph = profile_.morphology;
    const double g = std::abs(config_.physics.gravityZMetersPerSecondSquared);
    const double totalMass = std::max(1.0, morph.totalMassKg());

    // Compute reference gravity moments for left/right arms and legs from their actual segment masses & lengths
    auto computeArmGravityMomentNm = [&](agent::BodyPartId uId,
                                         agent::BodyPartId lId,
                                         agent::BodyPartId hId) noexcept {
        const auto& u = morph.segment(uId);
        const auto& l = morph.segment(lId);
        const auto& h = morph.segment(hId);
        const double rU = 0.5 * u.lengthMeters;
        const double rL = u.lengthMeters + 0.5 * l.lengthMeters;
        const double rH = u.lengthMeters + l.lengthMeters + 0.5 * h.lengthMeters;
        return g * (u.massKg * rU + l.massKg * rL + h.massKg * rH);
    };

    const double leftArmGravNm = computeArmGravityMomentNm(
        agent::BodyPartId::LeftUpperArm,
        agent::BodyPartId::LeftLowerArm,
        agent::BodyPartId::LeftHand);
    const double rightArmGravNm = computeArmGravityMomentNm(
        agent::BodyPartId::RightUpperArm,
        agent::BodyPartId::RightLowerArm,
        agent::BodyPartId::RightHand);

    // Baseline ratio for AverageSymmetric is 90.0 Nm / 12.33153 Nm = 7.298364
    constexpr double kBaselineArmStrengthToWeightRatio = 90.0 / 12.3315315;
    const double leftShoulderMaxNm =
        profile_.strength.joint(agent::JointId::ShoulderLeft).flexionExtension.positiveMaxTorqueNm;
    const double rightShoulderMaxNm =
        profile_.strength.joint(agent::JointId::ShoulderRight).flexionExtension.positiveMaxTorqueNm;

    capabilityFeedback_.leftArmReachCapability =
        (leftShoulderMaxNm / std::max(1.0, leftArmGravNm)) / kBaselineArmStrengthToWeightRatio;
    capabilityFeedback_.rightArmReachCapability =
        (rightShoulderMaxNm / std::max(1.0, rightArmGravNm)) / kBaselineArmStrengthToWeightRatio;

    capabilityFeedback_.leftArmMaxReachMeters =
        morph.leftArmLengthMeters() * fbConfig_.maximumReachRatio;
    capabilityFeedback_.rightArmMaxReachMeters =
        morph.rightArmLengthMeters() * fbConfig_.maximumReachRatio;
    capabilityFeedback_.leftArmComfortableReachMeters =
        morph.leftArmLengthMeters() * fbConfig_.comfortableReachRatio;
    capabilityFeedback_.rightArmComfortableReachMeters =
        morph.rightArmLengthMeters() * fbConfig_.comfortableReachRatio;

    // Single-leg support capacity: compare leg extension torque (Hip + Knee + Ankle) against
    // the gravitational moment needed to support totalMassKg on a single leg of length L_leg.
    // For AverageSymmetric: totalMass = 70.8 kg, L_leg = 0.90 m, legMaxTorque = 240 Nm -> refMoment = 240.0 Nm
    const double leftLegLen = std::max(0.2, morph.leftLegLengthMeters());
    const double rightLegLen = std::max(0.2, morph.rightLegLengthMeters());
    const double leftLegRefMomentNm = totalMass * g * leftLegLen * (240.0 / (70.8 * 9.81 * 0.90));
    const double rightLegRefMomentNm = totalMass * g * rightLegLen * (240.0 / (70.8 * 9.81 * 0.90));

    const double leftLegTorqueNm =
        (profile_.strength.joint(agent::JointId::HipLeft).flexionExtension.positiveMaxTorqueNm +
         profile_.strength.joint(agent::JointId::KneeLeft).flexionExtension.positiveMaxTorqueNm +
         profile_.strength.joint(agent::JointId::AnkleLeft).flexionExtension.positiveMaxTorqueNm) /
        3.0;
    const double rightLegTorqueNm =
        (profile_.strength.joint(agent::JointId::HipRight).flexionExtension.positiveMaxTorqueNm +
         profile_.strength.joint(agent::JointId::KneeRight).flexionExtension.positiveMaxTorqueNm +
         profile_.strength.joint(agent::JointId::AnkleRight).flexionExtension.positiveMaxTorqueNm) /
        3.0;

    capabilityFeedback_.leftSingleLegSupportCapacity =
        leftLegTorqueNm / std::max(1.0, leftLegRefMomentNm);
    capabilityFeedback_.rightSingleLegSupportCapacity =
        rightLegTorqueNm / std::max(1.0, rightLegRefMomentNm);
    capabilityFeedback_.rightStancePreference =
        capabilityFeedback_.rightSingleLegSupportCapacity /
        std::max(
            1e-6,
            capabilityFeedback_.leftSingleLegSupportCapacity +
                capabilityFeedback_.rightSingleLegSupportCapacity);

    const double minLegSupport = std::min(
        capabilityFeedback_.leftSingleLegSupportCapacity,
        capabilityFeedback_.rightSingleLegSupportCapacity);
    const double minLegLen = std::min(leftLegLen, rightLegLen);
    const double froudeScale = std::sqrt(minLegLen / 0.90);
    const double paceScale = std::clamp(profile_.behavior.paceScale, 0.45, 1.55);
    const double walkPaceFactor =
        (std::abs(paceScale - 1.0) < 0.02) ? 1.0 : std::clamp(paceScale, 0.58, 1.28);
    const double runPaceFactor =
        (std::abs(paceScale - 1.0) < 0.02) ? 1.0 : std::clamp(paceScale, 0.58, 1.12);
    const double stepPaceFactor =
        (std::abs(paceScale - 1.0) < 0.02) ? 1.0 : std::clamp(0.65 + 0.35 * paceScale, 0.80, 1.15);

    capabilityFeedback_.maxFeasibleStepLengthMeters =
        fbConfig_.maxStrideLengthMeters *
        std::clamp(minLegLen / 0.90, 0.70, 1.25) *
        std::clamp(0.45 + 0.55 * minLegSupport, 0.55, 1.15) *
        stepPaceFactor;
    capabilityFeedback_.estimatedSafeWalkSpeedMps =
        1.28 * froudeScale * std::clamp(0.55 + 0.45 * minLegSupport, 0.58, 1.15) * walkPaceFactor;
    capabilityFeedback_.estimatedMaxRunSpeedMps =
        3.70 * froudeScale * std::clamp(0.35 + 0.65 * minLegSupport, 0.42, 1.22) * runPaceFactor;
    capabilityFeedback_.estimatedMaxJumpHeightMeters =
        0.35 * std::clamp(minLegSupport, 0.20, 1.50);
    capabilityFeedback_.maxCrouchDepthMeters =
        0.36 * (minLegLen / 0.90) * std::clamp(0.50 + 0.50 * minLegSupport, 0.50, 1.10);

    capabilityFeedback_.currentBalanceMarginMeters =
        inFlightPhase_ ? 0.045 : supportState_.stabilityMarginMeters;
    capabilityFeedback_.balanceRecoveryMargin =
        inFlightPhase_
            ? std::clamp(minLegSupport, 0.5, 1.3)
            : std::clamp((supportState_.stabilityMarginMeters / 0.045) * minLegSupport, 0.0, 1.5);

    // Evaluate all 15 joints with the angle-strength and velocity-strength curves (Sections 8, 9, 10)
    double maxSat = 0.0;
    double sumSat = 0.0;
    int satCount = 0;
    bool anyStrengthLim = false;
    bool anyRangeLim = false;
    bool anyVelLim = false;

    const double pushLatMomentNm =
        (pushRemainingSeconds_ > 0.0)
            ? std::abs(pushForceNewtons_.y) * 0.55
            : std::abs(comState_.positionMeters.y - nominalComXYMeters_.y) * 480.0;

    for (std::size_t j = 0; j < kJointCount && j < joints_.size(); ++j) {
        const auto jId = static_cast<agent::JointId>(j);
        const auto& dirStr = profile_.strength.joint(jId).flexionExtension;
        const auto& mob = profile_.mobility.joint(jId).flexionExtension;
        const auto tel = joints_[j].telemetry();

        // Compute total requested active torque on this joint from motor + external task load
        double reqTorqueNm = tel.appliedMotorTorqueNm;
        if (jId == agent::JointId::ShoulderRight && hasLookTarget_) {
            const double extDist =
                math::length(rightHandTipPositionWorld() - rightShoulderPositionWorld());
            const double extRatio =
                std::clamp(extDist / std::max(0.1, morph.rightArmLengthMeters()), 0.2, 1.0);
            const double rotErrMag = math::length(orientationErrorToTargetWorld(
                bodies_[kUpperArmRight].orientation, desiredUpperArmRightOrientation_));
            const double errGain = wasReachingRightArm_ ? 38.0 : 12.0;
            reqTorqueNm = rightArmGravNm * extRatio + errGain * rotErrMag;
        } else if (jId == agent::JointId::ElbowRight && hasLookTarget_) {
            const double rotErrMag = math::length(orientationErrorToTargetWorld(
                bodies_[kLowerArmRight].orientation, desiredLowerArmRightOrientation_));
            const double errGain = wasReachingRightArm_ ? 24.0 : 8.0;
            reqTorqueNm = rightArmGravNm * 0.45 + errGain * rotErrMag;
        } else if (jId == agent::JointId::ShoulderLeft && activeEffectorIsLeft_ && hasLookTarget_) {
            const double extDist =
                math::length(leftHandTipPositionWorld() - leftShoulderPositionWorld());
            const double extRatio =
                std::clamp(extDist / std::max(0.1, morph.leftArmLengthMeters()), 0.2, 1.0);
            reqTorqueNm = leftArmGravNm * extRatio + 28.0;
        } else if (jId == agent::JointId::HipLeft || jId == agent::JointId::KneeLeft ||
                   jId == agent::JointId::AnkleLeft) {
            const double loadShare =
                (isStepping() && swingRightFoot_) ? 0.95 : std::max(0.45, supportState_.leftLoadRatio);
            reqTorqueNm = std::abs(tel.appliedMotorTorqueNm) +
                          leftLegRefMomentNm * 0.42 * loadShare + pushLatMomentNm * 0.5;
        } else if (jId == agent::JointId::HipRight || jId == agent::JointId::KneeRight ||
                   jId == agent::JointId::AnkleRight) {
            const double loadShare =
                (isStepping() && !swingRightFoot_) ? 0.95 : std::max(0.45, supportState_.rightLoadRatio);
            reqTorqueNm = std::abs(tel.appliedMotorTorqueNm) +
                          rightLegRefMomentNm * 0.42 * loadShare + pushLatMomentNm * 0.5;
        }

        const agent::JointTorqueResult jRes = agent::evaluateJointTorqueWithStrengthModel(
            reqTorqueNm,
            tel.currentAngleRadians,
            tel.angularVelocityRadiansPerSecond,
            dirStr,
            mob,
            1.0);
        jointTorqueResults_[j] = jRes;

        // Dynamically update the RevoluteJoint's available torque limit from the angle/velocity curve!
        joints_[j].setMaxTorqueNm(std::max(5.0, std::abs(jRes.availableTorqueNm.y)));

        maxSat = std::max(maxSat, jRes.saturationRatio);
        sumSat += jRes.saturationRatio;
        if (jRes.limitedByStrength) {
            ++satCount;
            anyStrengthLim = true;
        }
        if (jRes.limitedByJointRange) {
            anyRangeLim = true;
        }
        if (jRes.limitedByVelocity) {
            anyVelLim = true;
        }
    }

    capabilityFeedback_.maxJointSaturationRatio = maxSat;
    capabilityFeedback_.meanJointSaturationRatio = sumSat / static_cast<double>(kJointCount);
    capabilityFeedback_.saturatedJointCount = satCount;
    capabilityFeedback_.anyJointStrengthLimited = anyStrengthLim;
    capabilityFeedback_.anyJointRangeLimited = anyRangeLim;
    capabilityFeedback_.anyJointVelocityLimited = anyVelLim;
    capabilityFeedback_.strengthLimited = anyStrengthLim;
    capabilityFeedback_.speedLimited = anyVelLim;
    capabilityFeedback_.balanceLimited =
        !inFlightPhase_ && (!supportState_.isComInsideSupport || supportState_.stabilityMarginMeters < 0.015);
    capabilityFeedback_.estimatedSafeSpeedMetersPerSecond = capabilityFeedback_.estimatedSafeWalkSpeedMps;
    capabilityFeedback_.maxFeasibleStepLengthLeftMeters =
        fbConfig_.maxStrideLengthMeters *
        std::clamp(rightLegLen / 0.80, 0.70, 1.25) *
        std::clamp(0.45 + 0.55 * capabilityFeedback_.rightSingleLegSupportCapacity, 0.55, 1.15);
    capabilityFeedback_.maxFeasibleStepLengthRightMeters =
        fbConfig_.maxStrideLengthMeters *
        std::clamp(leftLegLen / 0.80, 0.70, 1.25) *
        std::clamp(0.45 + 0.55 * capabilityFeedback_.leftSingleLegSupportCapacity, 0.55, 1.15);
    capabilityFeedback_.leftArmSaturation = std::max({
        jointTorqueResults_[static_cast<std::size_t>(agent::JointId::ShoulderLeft)].saturationRatio,
        jointTorqueResults_[static_cast<std::size_t>(agent::JointId::ElbowLeft)].saturationRatio,
        jointTorqueResults_[static_cast<std::size_t>(agent::JointId::WristLeft)].saturationRatio});
    capabilityFeedback_.rightArmSaturation = std::max({
        jointTorqueResults_[static_cast<std::size_t>(agent::JointId::ShoulderRight)].saturationRatio,
        jointTorqueResults_[static_cast<std::size_t>(agent::JointId::ElbowRight)].saturationRatio,
        jointTorqueResults_[static_cast<std::size_t>(agent::JointId::WristRight)].saturationRatio});
    capabilityFeedback_.lowerBodySaturation = std::max({
        jointTorqueResults_[static_cast<std::size_t>(agent::JointId::HipLeft)].saturationRatio,
        jointTorqueResults_[static_cast<std::size_t>(agent::JointId::KneeLeft)].saturationRatio,
        jointTorqueResults_[static_cast<std::size_t>(agent::JointId::AnkleLeft)].saturationRatio,
        jointTorqueResults_[static_cast<std::size_t>(agent::JointId::HipRight)].saturationRatio,
        jointTorqueResults_[static_cast<std::size_t>(agent::JointId::KneeRight)].saturationRatio,
        jointTorqueResults_[static_cast<std::size_t>(agent::JointId::AnkleRight)].saturationRatio});
    capabilityFeedback_.rightArmReachability =
        hasLookTarget_
            ? evaluateTargetReachability(lookTargetWorldMeters_, false)
            : agent::ReachabilityClass::ComfortablyReachable;
    capabilityFeedback_.leftArmReachability =
        hasLookTarget_
            ? evaluateTargetReachability(lookTargetWorldMeters_, true)
            : agent::ReachabilityClass::ComfortablyReachable;
    capabilityFeedback_.targetReachabilityClass =
        activeEffectorIsLeft_
            ? capabilityFeedback_.leftArmReachability
            : capabilityFeedback_.rightArmReachability;
    capabilityFeedback_.reachLimited =
        (capabilityFeedback_.targetReachabilityClass == agent::ReachabilityClass::GeometricallyUnreachable ||
         capabilityFeedback_.targetReachabilityClass == agent::ReachabilityClass::GeometricallyReachableButStrengthLimited);
}

agent::ReachabilityClass FullBodyStandScenario::evaluateTargetReachability(
    const math::Vec3& targetWorldMeters,
    bool useLeftArm) const noexcept {
    const Vec3 shoulderWorld =
        useLeftArm ? leftShoulderPositionWorld() : rightShoulderPositionWorld();
    const double armLen =
        useLeftArm ? leftArmLengthMeters() : rightArmLengthMeters();
    const double comfReach = armLen * fbConfig_.comfortableReachRatio;
    const double maxReach = armLen * fbConfig_.maximumReachRatio;
    const double armCap =
        useLeftArm
            ? capabilityFeedback_.leftArmReachCapability
            : capabilityFeedback_.rightArmReachCapability;

    const double uprightDist = math::length(targetWorldMeters - shoulderWorld);
    const double potentialCrouchZ =
        (targetWorldMeters.z < 0.90)
            ? std::clamp((0.92 - targetWorldMeters.z) * 0.65, 0.0, capabilityFeedback_.maxCrouchDepthMeters)
            : 0.0;
    const Vec3 crouchedShoulderWorld = shoulderWorld - Vec3{0.0, 0.0, potentialCrouchZ};
    const double crouchedDist = math::length(targetWorldMeters - crouchedShoulderWorld);
    const Vec3 bodyForward{std::cos(bodyYawRad_), std::sin(bodyYawRad_), 0.0};
    const double forwardProj = math::dot(targetWorldMeters - bodies_[kPelvis].position, bodyForward);

    if (crouchedDist > maxReach + 0.04 || forwardProj < -0.05) {
        return agent::ReachabilityClass::GeometricallyUnreachable;
    }

    // Check if near-limit extension exceeds the arm's available strength capacity
    const double extRatio = std::clamp(crouchedDist / std::max(0.1, armLen), 0.0, 1.0);
    // Required normalized capability rises with extension lever arm and near-limit angle curve drop
    const double requiredCapAtExtension = 0.25 + 0.42 * extRatio * extRatio;
    if (armCap < requiredCapAtExtension) {
        return agent::ReachabilityClass::GeometricallyReachableButStrengthLimited;
    }

    if (uprightDist > comfReach || potentialCrouchZ > 0.02) {
        return agent::ReachabilityClass::ReachableWithPostureAdjustment;
    }
    return agent::ReachabilityClass::ComfortablyReachable;
}

void FullBodyStandScenario::refreshBalanceMetrics() noexcept {
    comState_ = physics::computeCenterOfMass(bodies_);
    multiLimbSupportState_ = physics::computeMultiLimbSupportState(
        comState_.projectedFloorPositionMeters,
        leftFootWorldContacts_,
        rightFootWorldContacts_,
        leftHandWorldContacts_,
        rightHandWorldContacts_,
        config_.physics.contactSlopMeters);
    supportState_ = multiLimbSupportState_.baseSupport;
}

double FullBodyStandScenario::pelvisUpDotZ() const noexcept {
    return bodies_[kPelvis].orientation.rotate(Vec3{0.0, 0.0, 1.0}).z;
}

double FullBodyStandScenario::chestUpDotZ() const noexcept {
    return bodies_[kSpineUpper].orientation.rotate(Vec3{0.0, 0.0, 1.0}).z;
}

double FullBodyStandScenario::headUpDotZ() const noexcept {
    return bodies_[kHead].orientation.rotate(Vec3{0.0, 0.0, 1.0}).z;
}

double FullBodyStandScenario::pelvisActualYawWorldRadians() const noexcept {
    const Vec3 fwd = bodies_[kPelvis].orientation.rotate(Vec3{1.0, 0.0, 0.0});
    return std::atan2(fwd.y, fwd.x);
}

double FullBodyStandScenario::headYawWorldRadians() const noexcept {
    const Vec3 fwd = bodies_[kHead].orientation.rotate(Vec3{1.0, 0.0, 0.0});
    return std::atan2(fwd.y, fwd.x);
}

double FullBodyStandScenario::chestYawWorldRadians() const noexcept {
    const Vec3 fwd = bodies_[kSpineUpper].orientation.rotate(Vec3{1.0, 0.0, 0.0});
    return std::atan2(fwd.y, fwd.x);
}

double FullBodyStandScenario::leftArmLengthMeters() const noexcept {
    return profile_.morphology.leftArmLengthMeters();
}

double FullBodyStandScenario::rightArmLengthMeters() const noexcept {
    return profile_.morphology.rightArmLengthMeters();
}

double FullBodyStandScenario::totalArmLengthMeters() const noexcept {
    return activeEffectorIsLeft_ ? leftArmLengthMeters() : rightArmLengthMeters();
}

double FullBodyStandScenario::comfortableReachRadiusMeters() const noexcept {
    return totalArmLengthMeters() * fbConfig_.comfortableReachRatio;
}

double FullBodyStandScenario::maximumReachRadiusMeters() const noexcept {
    return totalArmLengthMeters() * fbConfig_.maximumReachRatio;
}

math::Vec3 FullBodyStandScenario::leftShoulderPositionWorld() const noexcept {
    const double shoulderHalfY = profile_.morphology.shoulderSpacingMeters * 0.5;
    const double spineUpperLen =
        profile_.morphology.segment(agent::BodyPartId::SpineUpper).lengthMeters;
    const double shoulderLocalZ =
        spineUpperLen * 0.5 - profile_.morphology.shoulderDropMeters;
    return bodies_[kSpineUpper].worldFromLocal(Vec3{0.0, -shoulderHalfY, shoulderLocalZ});
}

math::Vec3 FullBodyStandScenario::leftHandTipPositionWorld() const noexcept {
    const double handLen =
        profile_.morphology.segment(agent::BodyPartId::LeftHand).lengthMeters;
    return bodies_[kHandLeft].worldFromLocal(Vec3{0.0, 0.0, -handLen * 0.5});
}

math::Vec3 FullBodyStandScenario::rightShoulderPositionWorld() const noexcept {
    const double shoulderHalfY = profile_.morphology.shoulderSpacingMeters * 0.5;
    const double spineUpperLen =
        profile_.morphology.segment(agent::BodyPartId::SpineUpper).lengthMeters;
    const double shoulderLocalZ =
        spineUpperLen * 0.5 - profile_.morphology.shoulderDropMeters;
    return bodies_[kSpineUpper].worldFromLocal(Vec3{0.0, shoulderHalfY, shoulderLocalZ});
}

math::Vec3 FullBodyStandScenario::rightHandTipPositionWorld() const noexcept {
    const double handLen =
        profile_.morphology.segment(agent::BodyPartId::RightHand).lengthMeters;
    return bodies_[kHandRight].worldFromLocal(Vec3{0.0, 0.0, -handLen * 0.5});
}

double FullBodyStandScenario::rightHandDistanceToTargetMeters() const noexcept {
    if (!hasLookTarget_) {
        return 0.0;
    }
    return math::length(lookTargetWorldMeters_ - rightHandTipPositionWorld());
}

double FullBodyStandScenario::rightHandSpeedMetersPerSecond() const noexcept {
    const Vec3 localTipOffset{0.0, 0.0, -dims_.handLengthMeters * 0.5};
    const Vec3 worldLever = bodies_[kHandRight].orientation.rotate(localTipOffset);
    return math::length(bodies_[kHandRight].velocityAtWorldOffset(worldLever));
}

math::Vec3 FullBodyStandScenario::leftFootPositionWorld() const noexcept {
    return bodies_[kFootLeft].position;
}

math::Vec3 FullBodyStandScenario::rightFootPositionWorld() const noexcept {
    return bodies_[kFootRight].position;
}

double FullBodyStandScenario::pelvisDistanceToStandingTargetMeters() const noexcept {
    if (!hasStandingTarget_) {
        return 0.0;
    }
    const double pelvDist = std::hypot(
        bodies_[kPelvis].position.x - standingTargetFloorMeters_.x,
        bodies_[kPelvis].position.y - standingTargetFloorMeters_.y);
    const double comDist = std::hypot(
        comState_.positionMeters.x - standingTargetFloorMeters_.x,
        comState_.positionMeters.y - standingTargetFloorMeters_.y);
    return std::min(pelvDist, comDist);
}

double FullBodyStandScenario::horizontalComSpeedMetersPerSecond() const noexcept {
    return std::hypot(
        comState_.velocityMetersPerSecond.x,
        comState_.velocityMetersPerSecond.y);
}

bool FullBodyStandScenario::updateRuntimeParameters(
    double headDelaySeconds,
    double chestDelaySeconds,
    double handApproachSpeedMetersPerSecond,
    double stepLengthMeters,
    double reachTimeoutSeconds) noexcept {
    if (!std::isfinite(headDelaySeconds) || headDelaySeconds < 0.0 || headDelaySeconds > 5.0 ||
        !std::isfinite(chestDelaySeconds) || chestDelaySeconds < 0.0 || chestDelaySeconds > 5.0 ||
        !std::isfinite(handApproachSpeedMetersPerSecond) ||
        handApproachSpeedMetersPerSecond < 0.02 || handApproachSpeedMetersPerSecond > 3.0 ||
        !std::isfinite(stepLengthMeters) || stepLengthMeters < 0.08 || stepLengthMeters > 0.45 ||
        !std::isfinite(reachTimeoutSeconds) || reachTimeoutSeconds < 0.5 || reachTimeoutSeconds > 300.0) {
        return false;
    }
    fbConfig_.headDelaySeconds = headDelaySeconds;
    fbConfig_.chestDelaySeconds = chestDelaySeconds;
    fbConfig_.handApproachSpeedMetersPerSecond = handApproachSpeedMetersPerSecond;
    fbConfig_.stepLengthMeters = stepLengthMeters;
    fbConfig_.reachTimeoutSeconds = reachTimeoutSeconds;
    return true;
}

double FullBodyStandScenario::feetLateralDriftMeters() const noexcept {
    const double dLeft = math::length(bodies_[kFootLeft].position - initialLeftFootPos_);
    const double dRight = math::length(bodies_[kFootRight].position - initialRightFootPos_);
    return std::max(dLeft, dRight);
}

BodyPose FullBodyStandScenario::buildCurrentBodyPose() const {
    BodyPose pose;
    pose.segments.reserve(16);
    pose.joints.reserve(23);

    const double hipHalfY = dims_.hipWidthMeters * 0.5;
    const double footHalfLenX = (dims_.footBackMeters + dims_.footFrontMeters) * 0.5;

    auto addBodyBox = [&](const char* name,
                          std::size_t bodyIdx,
                          const Vec3& halfExtents,
                          const Vec3& s,
                          const Vec3& e,
                          double h) {
        BodySegment seg{name, s, e, h};
        const auto& q = bodies_[bodyIdx].orientation;
        seg.hasFrame = true;
        seg.center = bodies_[bodyIdx].position;
        seg.axes = {q.rotate(Vec3{1.0, 0.0, 0.0}),
                    q.rotate(Vec3{0.0, 1.0, 0.0}),
                    q.rotate(Vec3{0.0, 0.0, 1.0})};
        seg.halfExtents = halfExtents;
        pose.segments.push_back(seg);
    };
    auto addJnt = [&](const char* name, const Vec3& p) {
        pose.joints.push_back(BodyJoint{name, p});
    };

    const Vec3 pelvisLeft = bodies_[kPelvis].worldFromLocal(Vec3{0.0, -hipHalfY, 0.0});
    const Vec3 pelvisRight = bodies_[kPelvis].worldFromLocal(Vec3{0.0, hipHalfY, 0.0});
    const Vec3 spineLowerStart =
        bodies_[kSpineLower].worldFromLocal(Vec3{0.0, 0.0, -dims_.spineLowerLengthMeters * 0.5});
    const Vec3 spineLowerEnd =
        bodies_[kSpineLower].worldFromLocal(Vec3{0.0, 0.0, dims_.spineLowerLengthMeters * 0.5});
    const Vec3 spineUpperStart =
        bodies_[kSpineUpper].worldFromLocal(Vec3{0.0, 0.0, -dims_.spineUpperLengthMeters * 0.5});
    const Vec3 spineUpperEnd =
        bodies_[kSpineUpper].worldFromLocal(Vec3{0.0, 0.0, dims_.spineUpperLengthMeters * 0.5});
    const Vec3 headStart =
        bodies_[kHead].worldFromLocal(Vec3{0.0, 0.0, -dims_.headLengthMeters * 0.5});
    const Vec3 headEnd =
        bodies_[kHead].worldFromLocal(Vec3{0.0, 0.0, dims_.headLengthMeters * 0.5});
    const Vec3 headCenter = bodies_[kHead].position;
    const Vec3 eyeLeft = bodies_[kHead].worldFromLocal(
        Vec3{dims_.eyeForwardOffsetMeters, -dims_.eyeSeparationMeters * 0.5, 0.0});
    const Vec3 eyeRight = bodies_[kHead].worldFromLocal(
        Vec3{dims_.eyeForwardOffsetMeters, dims_.eyeSeparationMeters * 0.5, 0.0});

    addJnt("PelvisCenter", bodies_[kPelvis].position);
    addJnt("ChestTop", spineUpperEnd);
    addJnt("HeadCenter", headCenter);
    addJnt("EyeLeft", eyeLeft);
    addJnt("EyeRight", eyeRight);

    addBodyBox("Pelvis", kPelvis, Vec3{dims_.torsoHalfThicknessMeters, hipHalfY, dims_.torsoHalfThicknessMeters},
               pelvisLeft, pelvisRight, dims_.torsoHalfThicknessMeters);
    addBodyBox("SpineLower", kSpineLower,
               Vec3{dims_.torsoHalfThicknessMeters, dims_.torsoHalfThicknessMeters, dims_.spineLowerLengthMeters * 0.5},
               spineLowerStart, spineLowerEnd, dims_.torsoHalfThicknessMeters);
    addBodyBox("SpineUpper", kSpineUpper,
               Vec3{dims_.torsoHalfThicknessMeters, dims_.torsoHalfThicknessMeters, dims_.spineUpperLengthMeters * 0.5},
               spineUpperStart, spineUpperEnd, dims_.torsoHalfThicknessMeters);
    addBodyBox("Head", kHead,
               Vec3{dims_.headHalfThicknessMeters, dims_.headHalfThicknessMeters, dims_.headLengthMeters * 0.5},
               headStart, headEnd, dims_.headHalfThicknessMeters);

    auto emitArm = [&](const char* side,
                       std::size_t uIdx,
                       std::size_t lIdx,
                       std::size_t hIdx,
                       agent::BodyPartId uPart,
                       agent::BodyPartId lPart,
                       agent::BodyPartId hPart) {
        const std::string s(side);
        const auto& morph = profile_.morphology;
        const double uLen = morph.segment(uPart).lengthMeters;
        const double lLen = morph.segment(lPart).lengthMeters;
        const double hLen = morph.segment(hPart).lengthMeters;
        const double halfThick = morph.segment(uPart).widthMeters * 0.5;
        const Vec3 sh = bodies_[uIdx].worldFromLocal(Vec3{0.0, 0.0, uLen * 0.5});
        const Vec3 el = bodies_[uIdx].worldFromLocal(Vec3{0.0, 0.0, -uLen * 0.5});
        const Vec3 wr = bodies_[lIdx].worldFromLocal(Vec3{0.0, 0.0, -lLen * 0.5});
        const Vec3 tip = bodies_[hIdx].worldFromLocal(Vec3{0.0, 0.0, -hLen * 0.5});
        addJnt(("Shoulder" + s).c_str(), sh);
        addJnt(("Elbow" + s).c_str(), el);
        addJnt(("Wrist" + s).c_str(), wr);
        addJnt(("HandTip" + s).c_str(), tip);
        addBodyBox(("UpperArm" + s).c_str(), uIdx,
                   Vec3{halfThick, halfThick, uLen * 0.5}, sh, el, halfThick);
        addBodyBox(("LowerArm" + s).c_str(), lIdx,
                   Vec3{halfThick, halfThick, lLen * 0.5}, el, wr, halfThick);
        addBodyBox(("Hand" + s).c_str(), hIdx,
                   Vec3{halfThick, halfThick, hLen * 0.5}, wr, tip, halfThick);
    };
    emitArm(
        "Left",
        kUpperArmLeft,
        kLowerArmLeft,
        kHandLeft,
        agent::BodyPartId::LeftUpperArm,
        agent::BodyPartId::LeftLowerArm,
        agent::BodyPartId::LeftHand);
    emitArm(
        "Right",
        kUpperArmRight,
        kLowerArmRight,
        kHandRight,
        agent::BodyPartId::RightUpperArm,
        agent::BodyPartId::RightLowerArm,
        agent::BodyPartId::RightHand);

    auto emitLeg = [&](const char* side,
                       std::size_t uIdx,
                       std::size_t lIdx,
                       std::size_t fIdx,
                       agent::BodyPartId uPart,
                       agent::BodyPartId lPart,
                       agent::BodyPartId fPart) {
        const std::string s(side);
        const auto& morph = profile_.morphology;
        const double uLen = morph.segment(uPart).lengthMeters;
        const double lLen = morph.segment(lPart).lengthMeters;
        const double halfThick = morph.segment(uPart).widthMeters * 0.5;
        const double fHalfThick = morph.segment(fPart).lengthMeters * 0.5;
        const Vec3 hp = bodies_[uIdx].worldFromLocal(Vec3{0.0, 0.0, uLen * 0.5});
        const Vec3 kn = bodies_[uIdx].worldFromLocal(Vec3{0.0, 0.0, -uLen * 0.5});
        const Vec3 an = bodies_[lIdx].worldFromLocal(Vec3{0.0, 0.0, -lLen * 0.5});
        const Vec3 heel = bodies_[fIdx].worldFromLocal(Vec3{-footHalfLenX, 0.0, 0.0});
        const Vec3 toe = bodies_[fIdx].worldFromLocal(Vec3{footHalfLenX, 0.0, 0.0});
        addJnt(("Hip" + s).c_str(), hp);
        addJnt(("Knee" + s).c_str(), kn);
        addJnt(("Ankle" + s).c_str(), an);
        addJnt(("FootHeel" + s).c_str(), heel);
        addJnt(("FootToe" + s).c_str(), toe);
        addBodyBox(("UpperLeg" + s).c_str(), uIdx,
                   Vec3{halfThick, halfThick, uLen * 0.5}, hp, kn, halfThick);
        addBodyBox(("LowerLeg" + s).c_str(), lIdx,
                   Vec3{halfThick, halfThick, lLen * 0.5}, kn, an, halfThick);
        addBodyBox(("Foot" + s).c_str(), fIdx,
                   Vec3{footHalfLenX, fHalfThick, fHalfThick}, heel, toe, fHalfThick);
    };
    emitLeg(
        "Left",
        kUpperLegLeft,
        kLowerLegLeft,
        kFootLeft,
        agent::BodyPartId::LeftUpperLeg,
        agent::BodyPartId::LeftLowerLeg,
        agent::BodyPartId::LeftFoot);
    emitLeg(
        "Right",
        kUpperLegRight,
        kLowerLegRight,
        kFootRight,
        agent::BodyPartId::RightUpperLeg,
        agent::BodyPartId::RightLowerLeg,
        agent::BodyPartId::RightFoot);

    return pose;
}

void FullBodyStandScenario::setEnvironmentColliders(std::vector<physics::BoxCollider> colliders) {
    environmentColliders_ = std::move(colliders);
}

double FullBodyStandScenario::querySurfaceHeightAt(
    double xMeters,
    double yMeters,
    double maxStepUpMeters) const noexcept {
    double bestZ = worldContactSolver_.floorHeightMeters();
    const double currentSupportZ = multiLimbSupportState_.meanSupportHeightMeters;
    const double maxReachableZ = currentSupportZ + std::max(0.05, maxStepUpMeters);

    for (const auto& box : environmentColliders_) {
        if (!box.isWallOrObstacle) {
            continue;
        }
        // 足裏半径を考慮したマージン (0.03 m) 内でボックス上面に乗れるか判定
        const double margin = 0.03;
        if (std::abs(xMeters - box.centerWorldMeters.x) <= box.halfExtentsMeters.x + margin &&
            std::abs(yMeters - box.centerWorldMeters.y) <= box.halfExtentsMeters.y + margin) {
            const double topZ = box.centerWorldMeters.z + box.halfExtentsMeters.z;
            if (topZ > bestZ && topZ <= maxReachableZ) {
                bestZ = topZ;
            }
        }
    }
    return bestZ;
}

void FullBodyStandScenario::failWithDiagnostics(const std::string& reason) {
    errorDetail_ = reason;
    hasError_ = true;
    logger_.logNumericalAnomaly("FullBodyStandScenario", "fullBody", simulationTimeSeconds_, errorDetail_);
}

JsonValue FullBodyStandScenario::toJson() const {
    JsonArray supportHullJson;
    for (const Vec3& v : supportState_.hullVerticesFloorMeters) {
        supportHullJson.push_back(vec3ToJson(v));
    }

    JsonArray contactPointsJson;
    const double slop = config_.physics.contactSlopMeters + 0.008;
    for (const auto& c : leftFootContacts_) {
        if (c.separationMeters <= slop) {
            contactPointsJson.push_back(vec3ToJson(c.worldPosition));
        }
    }
    for (const auto& c : rightFootContacts_) {
        if (c.separationMeters <= slop) {
            contactPointsJson.push_back(vec3ToJson(c.worldPosition));
        }
    }

    JsonObject obj;
    obj["enabled"] = JsonValue(fbConfig_.enabled);
    obj["totalMassKg"] = JsonValue(comState_.totalMassKg);
    obj["centerOfMass"] = vec3ToJson(comState_.positionMeters);
    obj["centerOfMassVelocity"] = vec3ToJson(comState_.velocityMetersPerSecond);
    obj["projectedCenterOfMass"] = vec3ToJson(comState_.projectedFloorPositionMeters);
    obj["supportPolygon"] = JsonValue(std::move(supportHullJson));
    obj["contactPositions"] = JsonValue(std::move(contactPointsJson));
    obj["isComInsideSupport"] = JsonValue(supportState_.isComInsideSupport);
    obj["stabilityMarginMeters"] = JsonValue(supportState_.stabilityMarginMeters);
    obj["leftFootNormalForceNewtons"] = JsonValue(supportState_.leftFootNormalForceNewtons);
    obj["rightFootNormalForceNewtons"] = JsonValue(supportState_.rightFootNormalForceNewtons);
    obj["leftLoadRatio"] = JsonValue(supportState_.leftLoadRatio);
    obj["rightLoadRatio"] = JsonValue(supportState_.rightLoadRatio);
    obj["leftContactCount"] = JsonValue(supportState_.leftContactCount);
    obj["rightContactCount"] = JsonValue(supportState_.rightContactCount);
    obj["pelvisUpDotZ"] = JsonValue(pelvisUpDotZ());
    obj["chestUpDotZ"] = JsonValue(chestUpDotZ());
    obj["headUpDotZ"] = JsonValue(headUpDotZ());
    obj["feetLateralDriftMeters"] = JsonValue(feetLateralDriftMeters());
    constexpr double kRadToDeg = 180.0 / math::kPi;
    obj["pushActive"] = JsonValue(isLateralPushActive());
    obj["pushPointWorld"] = vec3ToJson(lastPushPointWorld_);
    obj["pushForceNewtons"] = vec3ToJson(pushForceNewtons_);
    obj["hasLookTarget"] = JsonValue(hasLookTarget_);
    obj["targetElapsedSeconds"] = JsonValue(targetElapsedSeconds_);
    obj["leftEyeOriginWorld"] = vec3ToJson(leftEyeOriginWorld_);
    obj["rightEyeOriginWorld"] = vec3ToJson(rightEyeOriginWorld_);
    obj["headOriginWorld"] = vec3ToJson(bodies_[kHead].position);
    obj["chestOriginWorld"] = vec3ToJson(bodies_[kSpineUpper].position);
    obj["leftEyeDirectionWorld"] = vec3ToJson(leftEyeDirectionWorld_);
    obj["rightEyeDirectionWorld"] = vec3ToJson(rightEyeDirectionWorld_);
    obj["eyeDirectionWorld"] = vec3ToJson(eyeDirectionWorld_);
    obj["headDirectionWorld"] = vec3ToJson(headDirectionWorld_);
    obj["chestDirectionWorld"] = vec3ToJson(chestDirectionWorld_);
    obj["leftEyeYawInHeadDegrees"] = JsonValue(leftEyeYawInHeadRad_ * kRadToDeg);
    obj["rightEyeYawInHeadDegrees"] = JsonValue(rightEyeYawInHeadRad_ * kRadToDeg);
    obj["pelvisYawWorldDegrees"] = JsonValue(bodyYawRad_ * kRadToDeg);
    obj["pelvisActualYawWorldDegrees"] = JsonValue(pelvisActualYawWorldRadians() * kRadToDeg);
    obj["headYawWorldDegrees"] = JsonValue(headYawWorldRadians() * kRadToDeg);
    obj["chestYawWorldDegrees"] = JsonValue(chestYawWorldRadians() * kRadToDeg);
    obj["rightShoulderWorld"] = vec3ToJson(rightShoulderPositionWorld());
    obj["rightHandTipWorld"] = vec3ToJson(rightHandTipPositionWorld());
    obj["handControlTargetWorld"] = vec3ToJson(handControlTargetWorld_);
    obj["comfortableReachRadiusMeters"] = JsonValue(comfortableReachRadiusMeters());
    obj["maximumReachRadiusMeters"] = JsonValue(maximumReachRadiusMeters());
    obj["targetReachableWithoutWalking"] = JsonValue(targetReachableWithoutWalking_);
    obj["rightHandDistanceMeters"] = JsonValue(rightHandDistanceToTargetMeters());
    obj["rightHandSpeedMetersPerSecond"] = JsonValue(rightHandSpeedMetersPerSecond());
    obj["rightPalmAngleErrorDegrees"] = JsonValue(rightPalmAngleErrorRad_ * kRadToDeg);
    obj["crouchDepthMeters"] = JsonValue(crouchDepthMeters_);
    obj["isHoldingTarget"] = JsonValue(isHoldingTarget_);
    obj["isStepping"] = JsonValue(isStepping());
    obj["stepSubPhase"] = JsonValue(std::string(stepSubPhaseToString(stepSubPhase_)));
    obj["swingRightFoot"] = JsonValue(swingRightFoot_);
    obj["nextFootTargetWorld"] = vec3ToJson(nextFootTargetWorld_);
    obj["nextFootTargetYawRadians"] = JsonValue(nextFootTargetYawRad_);
    obj["leftFootPositionWorld"] = vec3ToJson(leftFootPositionWorld());
    obj["rightFootPositionWorld"] = vec3ToJson(rightFootPositionWorld());
    obj["hasStandingTarget"] = JsonValue(hasStandingTarget_);
    obj["standingTargetWorld"] = vec3ToJson(standingTargetFloorMeters_);
    obj["pelvisDistanceToStandingTargetMeters"] = JsonValue(pelvisDistanceToStandingTargetMeters());
    obj["horizontalComSpeedMetersPerSecond"] = JsonValue(horizontalComSpeedMetersPerSecond());
    obj["locomotionGait"] = JsonValue(std::string(locomotionGaitToString(activeGait_)));
    obj["inFlightPhase"] = JsonValue(inFlightPhase_);
    obj["desiredLocomotionSpeedMps"] = JsonValue(desiredLocomotionSpeedMps_);
    obj["walkingActive"] = JsonValue(walkingActive_);
    obj["deceleratingWalk"] = JsonValue(deceleratingWalk_);
    obj["stabilizingAfterWalk"] = JsonValue(stabilizingAfterWalk_);
    obj["walkCompletedAndStable"] = JsonValue(walkCompletedAndStable_);
    obj["stabilizeHoldElapsedSeconds"] = JsonValue(stabilizeHoldElapsedSeconds_);
    obj["isTimedOut"] = JsonValue(isTimedOut_);
    obj["timeoutReason"] = JsonValue(timeoutReason_);
    obj["headDelaySeconds"] = JsonValue(fbConfig_.headDelaySeconds);
    obj["chestDelaySeconds"] = JsonValue(fbConfig_.chestDelaySeconds);
    obj["handApproachSpeedMetersPerSecond"] = JsonValue(fbConfig_.handApproachSpeedMetersPerSecond);
    obj["stepLengthMeters"] = JsonValue(fbConfig_.stepLengthMeters);
    obj["reachTimeoutSeconds"] = JsonValue(fbConfig_.reachTimeoutSeconds);
    obj["profileName"] = JsonValue(profile_.profileName);
    obj["leftArmLengthMeters"] = JsonValue(leftArmLengthMeters());
    obj["rightArmLengthMeters"] = JsonValue(rightArmLengthMeters());
    obj["maxJointSaturationRatio"] = JsonValue(capabilityFeedback_.maxJointSaturationRatio);
    obj["meanJointSaturationRatio"] = JsonValue(capabilityFeedback_.meanJointSaturationRatio);
    obj["saturatedJointCount"] = JsonValue(static_cast<std::int64_t>(capabilityFeedback_.saturatedJointCount));
    obj["anyJointStrengthLimited"] = JsonValue(capabilityFeedback_.anyJointStrengthLimited);
    obj["leftArmReachCapability"] = JsonValue(capabilityFeedback_.leftArmReachCapability);
    obj["rightArmReachCapability"] = JsonValue(capabilityFeedback_.rightArmReachCapability);
    obj["leftSingleLegSupportCapacity"] = JsonValue(capabilityFeedback_.leftSingleLegSupportCapacity);
    obj["rightSingleLegSupportCapacity"] = JsonValue(capabilityFeedback_.rightSingleLegSupportCapacity);
    obj["rightStancePreference"] = JsonValue(capabilityFeedback_.rightStancePreference);
    obj["estimatedSafeWalkSpeedMps"] = JsonValue(capabilityFeedback_.estimatedSafeWalkSpeedMps);
    obj["maxFeasibleStepLengthMeters"] = JsonValue(capabilityFeedback_.maxFeasibleStepLengthMeters);
    obj["targetReachabilityClass"] =
        JsonValue(std::string(agent::reachabilityClassToString(capabilityFeedback_.targetReachabilityClass)));
    obj["hasError"] = JsonValue(hasError_);
    obj["errorDetail"] = JsonValue(errorDetail_);
    obj["leftHandNormalForceNewtons"] = JsonValue(multiLimbSupportState_.leftHandNormalForceNewtons);
    obj["rightHandNormalForceNewtons"] = JsonValue(multiLimbSupportState_.rightHandNormalForceNewtons);
    obj["leftHandContactCount"] = JsonValue(multiLimbSupportState_.leftHandContactCount);
    obj["rightHandContactCount"] = JsonValue(multiLimbSupportState_.rightHandContactCount);
    obj["elevatedSurfaceContactCount"] = JsonValue(multiLimbSupportState_.elevatedSurfaceContactCount);
    obj["meanSupportHeightMeters"] = JsonValue(multiLimbSupportState_.meanSupportHeightMeters);
    return JsonValue(std::move(obj));
}

} // namespace human_sim
