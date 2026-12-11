#include "sim/dog_quadruped.hpp"
#include "math/numeric.hpp"

#include <algorithm>
#include <cmath>

namespace human_sim {
namespace {
using math::Vec3;
using math::Quaternion;
constexpr Vec3 up{0, 0, 1}, forward{1, 0, 0}, lateral{0, 1, 0};
constexpr std::size_t pelvis = 1, lumbar = 0, chest = 2, neck = 3, head = 4, tail = 5;
constexpr std::size_t upper(std::size_t i) { return 6 + 4 * i; }
constexpr std::size_t meta(std::size_t i) { return upper(i) + 2; }
constexpr std::size_t paw(std::size_t i) { return upper(i) + 3; }
constexpr std::size_t hip(std::size_t i) { return i < 2 ? chest : pelvis; }
constexpr std::array names{
    "SpineLower", "Pelvis", "SpineUpper", "Neck", "Head", "Tail",
    "UpperArmLeft", "LowerArmLeft", "PasternLeft", "HandLeft",
    "UpperArmRight", "LowerArmRight", "PasternRight", "HandRight",
    "UpperLegLeft", "LowerLegLeft", "MetatarsusLeft", "FootLeft",
    "UpperLegRight", "LowerLegRight", "MetatarsusRight", "FootRight"};
constexpr std::array limbJoints{
    "ShoulderLeft", "ElbowLeft", "WristLeft", "FetlockFrontLeft",
    "ShoulderRight", "ElbowRight", "WristRight", "FetlockFrontRight",
    "HipLeft", "KneeLeft", "AnkleLeft", "FetlockHindLeft",
    "HipRight", "KneeRight", "AnkleRight", "FetlockHindRight"};
Vec3 xy(Vec3 v) { v.z = 0; return v; }
Vec3 unit(Vec3 v, Vec3 fallback = forward) { return math::tryNormalize(v).value_or(fallback); }
Vec3 limit(Vec3 v, double max) {
    const double n = math::length(v);
    return n > max ? v * (max / n) : v;
}
double smooth(double t) { return t * t * (3 - 2 * t); }
double yaw(Vec3 v) { return std::atan2(v.y, v.x); }
double wrap(double a) { return std::remainder(a, 2 * math::kPi); }
Quaternion rotation(Vec3 axis, double angle) {
    return Quaternion::fromAxisAngle(axis, angle).value_or(Quaternion{});
}
Quaternion attitude(double y, double p = 0, double r = 0) {
    return (rotation(up, y) * rotation(lateral, p) * rotation(forward, r)).normalized().value_or(Quaternion{});
}
Vec3 slotForMorph(std::size_t i, double halfWB, double legScale, double stanceHalfY) {
    return {
        i < 2 ? (halfWB - .010 * legScale) : (-halfWB - .030 * legScale),
        (i % 2 ? 1.0 : -1.0) * stanceHalfY,
        0.0};
}
Vec3 hipAnchorForMorph(std::size_t i, double trunkLenScale, double legScale, double stanceHalfY) {
    return {
        (i < 2 ? .024 : -.010) * trunkLenScale,
        (i % 2 ? 1.0 : -1.0) * (stanceHalfY * .7787),
        i < 2 ? (.008 * legScale) : 0.0};
}
Vec3 fetlockForScale(double legScale) {
    return {-.006 * legScale, 0.0, .004 * legScale};
}
Vec3 homePawSlotWorld(std::size_t i, const Vec3& centerXY, double midYaw, double spineBendYaw,
                      double halfWB, double legScale, double stanceHalfY, double pawHalfH) {
    const Vec3 s = slotForMorph(i, halfWB, legScale, stanceHalfY);
    const Vec3 coreOffset{i < 2 ? halfWB : -halfWB, 0, 0};
    const Vec3 localFromJoint = s - coreOffset;
    const double segYaw = midYaw + (i < 2 ? .85 : -.75) * spineBendYaw;
    return centerXY + attitude(midYaw).rotate(coreOffset) + attitude(segYaw).rotate(localFromJoint) + up * pawHalfH;
}
Quaternion limbAttitude(Vec3 down, Vec3 side) {
    const Vec3 z = -unit(down, -1.0 * up);
    const Vec3 y = unit(side - z * math::dot(side, z), unit(math::cross(z, forward), lateral));
    const Vec3 x = math::cross(y, z);
    // Swing from +Z onto the bone axis, then align +Y with the bend plane.
    const Vec3 axis = math::cross(up, z);
    const Quaternion swing = rotation(unit(axis, lateral), std::atan2(math::length(axis), z.z));
    const Vec3 currentY = swing.rotate(lateral);
    return rotation(z, std::atan2(math::dot(currentY, x), math::dot(currentY, y))) * swing;
}
Vec3 rotationError(const Quaternion& current, const Quaternion& target) {
    const auto q = target * current.conjugate();
    return Vec3{q.x, q.y, q.z} * (q.w < 0 ? -2.0 : 2.0);
}
physics::FloorContactParams contactParams(const PhysicsConfig& c) {
    return {0, c.restitutionThresholdMetersPerSecond, std::max(.85, c.friction),
            c.contactDistanceMeters, c.contactSlopMeters, c.positionCorrectionBaumgarte, 2};
}
} // namespace

DogQuadrupedScenario::DogQuadrupedScenario(const SimulatorConfig& config, Logger& logger)
    : config_(config), logger_(logger), fbConfig_(config.fullBodyStand),
      profile_(agent::makeAverageSymmetricProfile(config)), floorSolver_(contactParams(config.physics)) {
    motorStrengthScale_.fill(1.0);
    reset();
}

void DogQuadrupedScenario::reset() {
    clearLookTarget();
    hasError_ = false;
    errorDetail_.clear();
    simulationTimeSeconds_ = pushRemainingSeconds_ = bodyYawRad_ = desiredBodyYawRad_ = reachTargetHeadingRad_ = 0;
    tailWagPhaseRad_ = breathingPhaseRad_ = crouchDepthMeters_ = playBowAlpha_ = sitAlpha_ = 0;
    rearUpPitchRad_ = rearUpAlpha_ = reachArcAlpha_ = headTiltRollRad_ = 0;
    smoothedHeadYawRelRad_ = smoothedHeadPitchRad_ = 0;
    gaitPhase_ = currentCruiseSpeedMps_ = yawRateRadPerSec_ = spineBendYawRad_ = bankRollRad_ = dynamicBounceZ_ = 0;
    closingStepActive_ = sawAerialFlightPhase_ = false;
    pushForceNewtons_ = lastPushPointWorld_ = reachStartTipWorld_ = {};
    walkBeatIndex_ = 0;
    nextPairDiagonalA_ = true;
    requestedGait_ = activeGait_ = LocomotionGait::Walk;

    foreUpperLen_ = dogProfile_.foreUpperLen;
    foreLowerLen_ = dogProfile_.foreLowerLen;
    foreMetaLen_ = dogProfile_.foreMetaLen;
    hindUpperLen_ = dogProfile_.hindUpperLen;
    hindLowerLen_ = dogProfile_.hindLowerLen;
    hindMetaLen_ = dogProfile_.hindMetaLen;
    legUpperLen_ = foreUpperLen_;
    legLowerLen_ = foreLowerLen_;
    pawHalfX_ = dogProfile_.pawHalfX;
    pawHalfY_ = dogProfile_.pawHalfY;
    pawHalfH_ = dogProfile_.pawHalfH;
    stanceHalfY_ = dogProfile_.stanceHalfYMeters;

    constexpr double kRefForeStand = .018 + .205 + .202 + .082 * .88;
    const double foreStand = pawHalfH_ + foreUpperLen_ + foreLowerLen_ + foreMetaLen_ * .88;
    legScale_ = std::clamp(foreStand / kRefForeStand, .38, 1.65);
    nominalHipZ_ = .45 * legScale_;
    const double tl = dogProfile_.trunkLengthScale;
    const double tw = dogProfile_.trunkWidthScale;
    const double cd = dogProfile_.chestDepthScale;
    const double hs = dogProfile_.headScale;
    const double hw = dogProfile_.headWidthScale;
    halfWheelbaseX_ = .285 * tl;
    desiredLocomotionSpeedMps_ = .65 * std::sqrt(legScale_) * dogProfile_.agilitySpeedScale;

    // Resolve emergent Rear-Up capability & reach height thresholds purely from morphology, mass & strength!
    const double limbMassSum = 2.0 * (.95 + .48 + .30 + .24) * dogProfile_.limbMassScale;
    const double totalMassEst = dogProfile_.lumbarMassKg + dogProfile_.pelvisMassKg + dogProfile_.chestMassKg +
                                dogProfile_.neckMassKg + dogProfile_.headMassKg + dogProfile_.tailMassKg + 2.0 * limbMassSum;
    const double mFore = dogProfile_.lumbarMassKg + dogProfile_.chestMassKg + dogProfile_.neckMassKg +
                         dogProfile_.headMassKg + limbMassSum;
    const double frontMassShare = mFore / std::max(1.0, totalMassEst);
    const double spineSlenderness = tl / std::max(.38, legScale_);
    rearUpStrengthRatio_ = std::clamp(
        (dogProfile_.coreStrengthScale * std::min(1.15, dogProfile_.hindStrengthScale)) /
            ((frontMassShare / .6312) * (.82 + .18 * spineSlenderness)),
        .35, 1.25);
    const bool canFullRearUp = rearUpStrengthRatio_ >= .60;
    maxRearPitchCapRad_ = canFullRearUp
        ? std::clamp(1.32 + .04 * std::min(1.0, rearUpStrengthRatio_), 1.32, 1.36)
        : .45;

    const double armLen = totalArmLengthMeters();
    lowHeight_ = .35 * legScale_;
    highHeight_ = (nominalHipZ_ - .036 * legScale_) + .587 * armLen;
    const double rearedShoulderZ = (nominalHipZ_ - .090 * legScale_) + (1.93 * halfWheelbaseX_) * std::sin(maxRearPitchCapRad_);
    maxReachHeight_ = canFullRearUp ? (rearedShoulderZ + .541 * armLen) : (highHeight_ + .06 * armLen);

    const double massScale = totalMassEst / 25.73;
    const double inertiaFloorScale = std::clamp(massScale, .50, 3.2);
    // Scale torque budgets proportionally to segment mass*length * breed muscle strength
    // (bounded below by inertiaFloorScale so numerical distal inertia floors never starve small breeds' limbs)
    const double coreTorqueScale = std::max(massScale * tl * std::max(1.0, tl), inertiaFloorScale * .85) * dogProfile_.coreStrengthScale;
    const double foreTorqueScale = std::max(dogProfile_.limbMassScale * legScale_, inertiaFloorScale) * dogProfile_.foreStrengthScale;
    const double hindTorqueScale = std::max(dogProfile_.limbMassScale * legScale_, inertiaFloorScale) * dogProfile_.hindStrengthScale;
    for (std::size_t i = 0; i < 6; ++i) motorStrengthScale_[i] = coreTorqueScale;
    for (std::size_t i = 6; i < 14; ++i) motorStrengthScale_[i] = foreTorqueScale;
    for (std::size_t i = 14; i < 22; ++i) motorStrengthScale_[i] = hindTorqueScale;

    const double z = nominalHipZ_;
    const double tailHalfX = .165 * tl * dogProfile_.tailLengthScale;
    // Canine topline parameterized by breed trunk length, width, chest depth, head size, and tail length
    const std::array corePositions{
        Vec3{0, 0, z - .004 * legScale_},
        Vec3{-halfWheelbaseX_, 0, z - .012 * legScale_},
        Vec3{halfWheelbaseX_, 0, z + .008 * legScale_},
        Vec3{halfWheelbaseX_ + .140 * hs, 0, z + .080 * hs},
        Vec3{halfWheelbaseX_ + .249 * hs, 0, z + .148 * hs},
        Vec3{-halfWheelbaseX_ - (.075 * tl + tailHalfX), 0, z + .032 * legScale_}};
    const std::array coreHalf{
        Vec3{.142 * tl, .082 * tw, .082 * cd},
        Vec3{.145 * tl, .112 * tw, .098 * cd},
        Vec3{.152 * tl, .118 * tw, .126 * cd},
        Vec3{.102 * hs, .068 * hw, .072 * hs},
        Vec3{.072 * hs, .070 * hw, .064 * hs},
        Vec3{tailHalfX, .022 * tw, .022 * tw}};
    const std::array coreMass{
        dogProfile_.lumbarMassKg, dogProfile_.pelvisMassKg, dogProfile_.chestMassKg,
        dogProfile_.neckMassKg, dogProfile_.headMassKg, dogProfile_.tailMassKg};

    auto make = [&](std::size_t i, Vec3 h, double m, Vec3 p, Quaternion q) {
        halfExtents_[i] = h;
        bodies_[i] = *physics::makeBoxRigidBody(h * 2, m, p, q);
        if (i >= 6) {
            bodies_[i].inertiaLocal.x = std::max(bodies_[i].inertiaLocal.x, .00055 * inertiaFloorScale);
            bodies_[i].inertiaLocal.y = std::max(bodies_[i].inertiaLocal.y, .00055 * inertiaFloorScale);
            bodies_[i].inertiaLocal.z = std::max(bodies_[i].inertiaLocal.z, .00035 * inertiaFloorScale);
            bodies_[i].inverseInertiaLocal = {
                1.0 / bodies_[i].inertiaLocal.x,
                1.0 / bodies_[i].inertiaLocal.y,
                1.0 / bodies_[i].inertiaLocal.z};
        }
    };
    for (std::size_t i = 0; i < corePositions.size(); ++i)
        make(i, coreHalf[i], coreMass[i], corePositions[i], {});

    const double limbThickScale = std::sqrt(legScale_ * tw);
    const double lm = dogProfile_.limbMassScale;
    const Vec3 fetlock = fetlockForScale(legScale_);
    for (std::size_t i = 0; i < 4; ++i) {
        const double l1 = i < 2 ? foreUpperLen_ : hindUpperLen_;
        const double l2 = i < 2 ? foreLowerLen_ : hindLowerLen_;
        const double l3 = i < 2 ? foreMetaLen_ : hindMetaLen_;
        Vec3 foot = slotForMorph(i, halfWheelbaseX_, legScale_, stanceHalfY_);
        foot.z = pawHalfH_;
        initialPawPos_[i] = desiredPawPosWorld_[i] = nextPawTargetWorld_[i] = foot;
        pawYawRad_[i] = desiredPawYawRad_[i] = desiredPawPitchRad_[i] = swingStartPawYawRad_[i] = 0;
        pawIsSwinging_[i] = false;
        make(upper(i), {.044 * limbThickScale, .040 * limbThickScale, l1 * .5}, .95 * lm, {}, {});
        make(upper(i)+1, {.028 * limbThickScale, .028 * limbThickScale, l2 * .5}, .48 * lm, {}, {});
        make(meta(i), {.020 * limbThickScale, .021 * limbThickScale, l3 * .5}, .30 * lm, {}, {});
        make(paw(i), {pawHalfX_, pawHalfY_, pawHalfH_}, .24 * lm, foot, {});
    }
    updateFourLegIk();
    for (std::size_t i = 0; i < 4; ++i) {
        const double l1 = i < 2 ? foreUpperLen_ : hindUpperLen_;
        const double l2 = i < 2 ? foreLowerLen_ : hindLowerLen_;
        const double l3 = i < 2 ? foreMetaLen_ : hindMetaLen_;
        const auto u = upper(i);
        auto& a = bodies_[u];
        auto& b = bodies_[u+1];
        auto& m = bodies_[u+2];
        auto& p = bodies_[u+3];
        a.orientation = desiredBodyOrientations_[u];
        b.orientation = desiredBodyOrientations_[u+1];
        m.orientation = desiredBodyOrientations_[u+2];
        p.orientation = desiredBodyOrientations_[u+3];
        const Vec3 hAnc = hipAnchorForMorph(i, tl, legScale_, stanceHalfY_);
        a.position = bodies_[hip(i)].worldFromLocal(hAnc) - a.orientation.rotate(up * (l1 * .5));
        b.position = a.worldFromLocal(-1.0 * up * (l1 * .5)) - b.orientation.rotate(up * (l2 * .5));
        m.position = b.worldFromLocal(-1.0 * up * (l2 * .5)) - m.orientation.rotate(up * (l3 * .5));
        p.position = m.worldFromLocal(-1.0 * up * (l3 * .5)) - p.orientation.rotate(fetlock);
    }
    joints_.clear();
    jointBodyPairs_.clear();
    auto joint = [&](std::size_t a, std::size_t b, const char* name, Vec3 an, Vec3 bn, int flexion = 0) {
        physics::RevoluteJointConfig j;
        j.name = name;
        j.parentAnchorLocalMeters = an;
        j.childAnchorLocalMeters = bn;
        j.motorEnabled = false;
        j.limitsEnabled = flexion != 0;
        j.minAngleRadians = flexion < 0 ? -2.55 : 0;
        j.maxAngleRadians = flexion > 0 ? 2.55 : 0;
        j.maxAngularSpeedRadiansPerSecond = 20.0;
        joints_.emplace_back(j);
        joints_.back().setPointConstraintOnly(flexion == 0);
        jointBodyPairs_.emplace_back(a, b);
    };
    auto axialJoint = [&](std::size_t a, std::size_t b, const char* name, Vec3 point) {
        joint(a, b, name, point - bodies_[a].position, point - bodies_[b].position);
    };
    axialJoint(pelvis, lumbar, "SpineLower", {-.142 * tl, 0, z - .008 * legScale_});
    axialJoint(lumbar, chest, "SpineUpper", {.142 * tl, 0, z + .002 * legScale_});
    axialJoint(chest, neck, "Neck", {halfWheelbaseX_ + .093 * hs, 0, z + .045 * hs});
    axialJoint(neck, head, "Head", {halfWheelbaseX_ + .203 * hs, 0, z + .115 * hs});
    axialJoint(pelvis, tail, "TailBase", {-halfWheelbaseX_ - .120 * tl, 0, z + .028 * legScale_});
    for (std::size_t i = 0; i < 4; ++i) {
        const double l1 = i < 2 ? foreUpperLen_ : hindUpperLen_;
        const double l2 = i < 2 ? foreLowerLen_ : hindLowerLen_;
        const double l3 = i < 2 ? foreMetaLen_ : hindMetaLen_;
        const auto u = upper(i);
        const Vec3 hAnc = hipAnchorForMorph(i, tl, legScale_, stanceHalfY_);
        joint(hip(i), u, limbJoints[i*4], hAnc, up*(l1*.5));
        joint(u, u+1, limbJoints[i*4+1], -1.0*up*(l1*.5), up*(l2*.5), i < 2 ? -1 : 1);
        joint(u+1, meta(i), limbJoints[i*4+2], -1.0*up*(l2*.5), up*(l3*.5));
        joint(meta(i), paw(i), limbJoints[i*4+3], -1.0*up*(l3*.5), fetlock);
    }
    pawLocalCorners_.clear();
    for (int i = 0; i < 8; ++i)
        pawLocalCorners_.push_back({i&1 ? pawHalfX_ : -pawHalfX_, i&2 ? pawHalfY_ : -pawHalfY_, i&4 ? pawHalfH_ : -pawHalfH_});
    const double hockPadBottomX = pawHalfH_ + .005 * legScale_;
    const double metaHY = .022 * limbThickScale;
    hockLocalCorners_ = {
        {-hockPadBottomX, -metaHY, hindMetaLen_ * .48},
        {-hockPadBottomX,  metaHY, hindMetaLen_ * .48},
        {-hockPadBottomX, -metaHY, hindMetaLen_ * .12},
        {-hockPadBottomX,  metaHY, hindMetaLen_ * .12}};
    referenceCenter_ = {};
    for (std::size_t i = 0; i < 4; ++i)
        pawContacts_[i] = floorSolver_.solve(bodies_[paw(i)], pawLocalCorners_, 1.0/120.0);
    refreshBalanceMetrics();
    standingComForwardOffsetM_ = std::max(0.0, comState_.positionMeters.x - .050 * dogProfile_.trunkLengthScale);
    nominalComXYMeters_ = {standingComForwardOffsetM_, 0.0, 0.0};
    handControlTargetWorld_ = rightHandTipPositionWorld();
    updateGazeSpineAndTailTargets(0);
    updateCapabilityTelemetry(0);
}

void DogQuadrupedScenario::clearLookTarget() noexcept {
    hasLookTarget_ = hasStandingTarget_ = walkingActive_ = stabilizingAfterWalk_ = deceleratingWalk_ = false;
    isTimedOut_ = isHoldingTarget_ = wasReachingFrontPaw_ = targetReachableWithoutWalking_ = false;
    inFlightPhase_ = closingStepActive_ = false;
    walkCompletedAndStable_ = true;
    timeoutReason_.clear();
    targetElapsedSeconds_ = threePawShiftAlpha_ = stabilizeHoldElapsedSeconds_ = reachArcAlpha_ = 0;
    currentCruiseSpeedMps_ = yawRateRadPerSec_ = dynamicBounceZ_ = 0;
    stepSubPhase_ = StepSubPhase::None;
    pawIsSwinging_.fill(false);
    desiredPawPitchRad_.fill(0.0);
    nominalComVelXY_ = {};
}

void DogQuadrupedScenario::setLookTarget(const Vec3& target, bool autoWalk) noexcept {
    if (!math::isFinite(target)) return;
    clearLookTarget();
    hasLookTarget_ = true;
    lookTargetWorldMeters_ = target;
    approachTargetWorld_ = target;
    stepLengthScale_ = 1;
    handArcClearanceZMeters_ = 0;
    handControlTargetWorld_ = rightHandTipPositionWorld();
    autoWalk_ = autoWalk;
    if (target.z > maxReachHeight_ || target.z < 0) {
        isTimedOut_ = true;
        timeoutReason_ = "Target outside dog reach height";
    } else if (autoWalk) {
        startWalkForReachTarget(target);
    }
}

void DogQuadrupedScenario::startWalkToStandingTarget(const Vec3& target) noexcept {
    if (!math::isFinite(target)) return;
    hasStandingTarget_ = walkingActive_ = true;
    walkCompletedAndStable_ = stabilizingAfterWalk_ = closingStepActive_ = false;
    stabilizeHoldElapsedSeconds_ = 0;
    standingTargetFloorMeters_ = xy(target);
}

void DogQuadrupedScenario::startWalkForReachTarget(const Vec3& target) noexcept {
    approachTargetWorld_ = target;
    const Vec3 delta = xy(target) - referenceCenter_;
    const Vec3 dir = unit(delta, attitude(bodyYawRad_).rotate(forward));
    reachTargetHeadingRad_ = desiredBodyYawRad_ = yaw(dir);
    // Morphology-scaled reach standoffs:
    // - High rear-up (z >= highHeight_): shoulder rotates back over hind paws, scaled by forelimb length.
    // - Mid sit/paw-shake & Low play-bow: halfWheelbaseX_ + forelimb reach fraction so both long-backed
    //   short-legged breeds (Dachshund) and tall/small breeds stop with the target right in front of the paw!
    const double armLen = totalArmLengthMeters();
    const double midHigh = highHeight_ + .56 * std::max(.10, maxReachHeight_ - highHeight_);
    const double baseHighGap = target.z < midHigh
        ? std::lerp(.17 * legScale_, .12 * legScale_, std::clamp((target.z - highHeight_) / std::max(.05, midHigh - highHeight_), 0.0, 1.0))
        : std::lerp(.12 * legScale_, .04 * legScale_, std::clamp((target.z - midHigh) / std::max(.05, maxReachHeight_ - midHigh), 0.0, 1.0));
    const double excessHalfWB = halfWheelbaseX_ - .285 * legScale_;
    const double longTrunkShiftComp = .16 * std::max(0.0, excessHalfWB);
    const double gap = target.z >= highHeight_
        ? (baseHighGap - .50 * excessHalfWB)
        : (target.z < lowHeight_
            ? (halfWheelbaseX_ + .393 * armLen - longTrunkShiftComp)
            : (halfWheelbaseX_ + .317 * armLen - longTrunkShiftComp));
    const Vec3 side{-dir.y, dir.x, 0};
    startWalkToStandingTarget(xy(target) - dir * gap - side * (stanceHalfY_ * .754));
}

void DogQuadrupedScenario::setDesiredLocomotionSpeedAndGait(double speed, LocomotionGait gait) noexcept {
    if (!std::isfinite(speed) || speed < 0) return;
    requestedGait_ = dogProfile_.paceScale < .75 ? LocomotionGait::Walk : gait;
    const double froudeScale = std::sqrt(legScale_) * dogProfile_.agilitySpeedScale;
    desiredLocomotionSpeedMps_ = std::clamp(speed, .15, 1.98 * froudeScale);
}

void DogQuadrupedScenario::updateActiveTargetCoordinate(const Vec3& target, const Vec3* waypoint,
    double stepScale, double arc, double, double speed, LocomotionGait gait) noexcept {
    if (!hasLookTarget_ || isTimedOut_ || !math::isFinite(target)) return;
    const bool moved = math::length(xy(target - approachTargetWorld_)) > .09 ||
        (target.z >= highHeight_) != (approachTargetWorld_.z >= highHeight_) ||
        (target.z < lowHeight_) != (approachTargetWorld_.z < lowHeight_);
    lookTargetWorldMeters_ = target;
    if (target.z > maxReachHeight_ || target.z < 0) {
        isTimedOut_ = true;
        timeoutReason_ = "Target outside dog reach height";
        walkingActive_ = stabilizingAfterWalk_ = closingStepActive_ = false;
        stepSubPhase_ = StepSubPhase::None;
        return;
    }
    if (std::isfinite(stepScale)) stepLengthScale_ = std::clamp(stepScale, .65, 1.35);
    if (std::isfinite(arc)) handArcClearanceZMeters_ = std::clamp(arc, 0.0, .16);
    if (speed >= 0) setDesiredLocomotionSpeedAndGait(speed, gait);
    if (waypoint && math::isFinite(*waypoint)) {
        // Use intermediate obstacle-detour waypoints while routing around obstacles, then
        // switch to exact canine reach standoff once close to the target's final approach leg.
        const double wpToTarget = math::length(xy(*waypoint) - xy(target));
        if (wpToTarget > .62) {
            approachTargetWorld_ = *waypoint;
            if (math::length(xy(*waypoint) - standingTargetFloorMeters_) > .06)
                startWalkToStandingTarget(*waypoint);
            return;
        }
    }
    if (autoWalk_ && moved && !closingStepActive_) {
        startWalkForReachTarget(target);
    }
}

void DogQuadrupedScenario::updateQuadrupedWalkPlanner(double dt) noexcept {
    const double pelvisRollSin = std::abs(bodies_[pelvis].orientation.rotate(lateral).z);
    const double chestRollSin = std::abs(bodies_[chest].orientation.rotate(lateral).z);
    const double maxRollSin = std::max(pelvisRollSin, chestRollSin);
    const double postureAttitudeErr = std::max(
        math::length(rotationError(bodies_[pelvis].orientation, desiredBodyOrientations_[pelvis])),
        math::length(rotationError(bodies_[chest].orientation, desiredBodyOrientations_[chest])));
    const Vec3 liveComXY = comState_.projectedFloorPositionMeters;
    const double liveYaw = yaw(bodies_[chest].orientation.rotate(forward) + bodies_[pelvis].orientation.rotate(forward));

    // Reactive Canine Catch-Step Reflex:
    // Triggers ONLY on genuine sideways tipping (roll > ~23 deg or large attitude error > 0.65 rad) OR
    // when COM is shoved near/outside the 4-paw support polygon outside of intentional reach weight-shift!
    if (!walkingActive_ && !closingStepActive_) {
        const bool genuinelyTipped = (maxRollSin > .36) ||
            ((rearUpAlpha_ < .15) ? (postureAttitudeErr > .72) : (postureAttitudeErr > 1.08));
        const Vec3 bodyFwd = attitude(bodyYawRad_).rotate(forward);
        const Vec3 bodyLat = attitude(bodyYawRad_).rotate(lateral);
        const Vec3 naturalRefComXY = referenceCenter_ + bodyFwd * standingComForwardOffsetM_;
        const double latComErr = std::abs(math::dot(liveComXY - nominalComXYMeters_, bodyLat));
        const double latScale = std::max(.80, stanceHalfY_ / .122);
        const double marginLim = -.012 * std::max(1.0, std::max(legScale_, dogProfile_.trunkLengthScale));
        const bool isHighReach = hasLookTarget_ && lookTargetWorldMeters_.z >= highHeight_;
        const bool isRisingIntoRearUp = isHighReach && rearUpAlpha_ < .96;
        const bool knockedOffReachBalance = wasReachingFrontPaw_ &&
            ((maxRollSin > (isHighReach ? .32 : .22)) ||
             (!isRisingIntoRearUp && supportState_.stabilityMarginMeters < marginLim) ||
             (latComErr > .045 * latScale));
        const bool shovedOutsideStance = (threePawShiftAlpha_ <= .02 && !wasReachingFrontPaw_) &&
            (!supportState_.isComInsideSupport || supportState_.stabilityMarginMeters < .007 * std::min(1.0, legScale_) ||
             math::length(liveComXY - naturalRefComXY) > .105 * std::max(.75, std::max(legScale_, dogProfile_.trunkLengthScale)));
        if (genuinelyTipped || knockedOffReachBalance || shovedOutsideStance) {
            const bool fromRearUp = bodies_[paw(0)].position.z > pawHalfH_ + .04 * legScale_ &&
                                    bodies_[paw(1)].position.z > pawHalfH_ + .04 * legScale_ &&
                                    groundedPaws_[2] && groundedPaws_[3];
            wasReachingFrontPaw_ = isHoldingTarget_ = false;
            threePawShiftAlpha_ = reachArcAlpha_ = playBowAlpha_ = sitAlpha_ = rearUpAlpha_ = rearUpPitchRad_ = 0.0;
            referenceCenter_ = fromRearUp
                ? (liveComXY + attitude(liveYaw).rotate(forward) * std::max(0.0, .84 * halfWheelbaseX_ - standingComForwardOffsetM_))
                : (liveComXY - attitude(liveYaw).rotate(forward) * standingComForwardOffsetM_);
            bodyYawRad_ = liveYaw;
            // If pushed far from reach standoff while holding a target, re-enable walk/stabilize so the dog
            // cleanly catches itself on 4 paws and re-approaches the target!
            if (hasLookTarget_ && !isTimedOut_) {
                stabilizingAfterWalk_ = true;
                walkCompletedAndStable_ = false;
                stabilizeHoldElapsedSeconds_ = 0.0;
            }
            std::array<double, 4> err{};
            for (std::size_t i = 0; i < 4; ++i) {
                nextPawTargetWorld_[i] = homePawSlotWorld(
                    i, referenceCenter_, bodyYawRad_, 0.0, halfWheelbaseX_, legScale_, stanceHalfY_, pawHalfH_);
                err[i] = math::length(xy(nextPawTargetWorld_[i] - bodies_[paw(i)].position));
            }
            const bool stepDiagA = std::max(err[0], err[3]) >= std::max(err[1], err[2]);
            const auto pairToSwing = fromRearUp
                ? std::array<std::size_t, 2>{0, 1}
                : (stepDiagA ? std::array<std::size_t, 2>{0, 3} : std::array<std::size_t, 2>{1, 2});
            pawIsSwinging_.fill(false);
            for (std::size_t i : pairToSwing) {
                if (err[i] > .022 || bodies_[paw(i)].position.z > pawHalfH_ + .008) {
                    pawIsSwinging_[i] = true;
                    swingStartPawPosWorld_[i] = bodies_[paw(i)].position;
                    swingStartPawYawRad_[i] = desiredPawYawRad_[i];
                }
            }
            for (std::size_t i = 0; i < 4; ++i) {
                if (!pawIsSwinging_[i]) {
                    initialPawPos_[i] = xy(bodies_[paw(i)].position) + up * pawHalfH_;
                    desiredPawPosWorld_[i] = initialPawPos_[i];
                }
            }
            if (pawIsSwinging_[0] || pawIsSwinging_[1] || pawIsSwinging_[2] || pawIsSwinging_[3]) {
                closingStepActive_ = true;
                continuousSwingDurationSeconds_ = fromRearUp ? .22 : .14;
                continuousSwingElapsedSeconds_ = 0.0;
                stepYawStart_ = stepYawEnd_ = bodyYawRad_;
                stepSubPhase_ = StepSubPhase::LiftFoot;
                return;
            }
        }
    }

    if (!walkingActive_) {
        currentCruiseSpeedMps_ = yawRateRadPerSec_ = dynamicBounceZ_ = 0;
        spineBendYawRad_ *= std::max(0.0, 1.0 - dt * 10.0);
        bankRollRad_ *= std::max(0.0, 1.0 - dt * 10.0);
        if (stabilizingAfterWalk_) {
            stabilizeHoldElapsedSeconds_ = groundedPawCount_ == 4 && horizontalComSpeedMetersPerSecond() < .14
                ? stabilizeHoldElapsedSeconds_ + dt : 0;
            if (stabilizeHoldElapsedSeconds_ >= fbConfig_.stabilizeHoldDurationSeconds) {
                stabilizingAfterWalk_ = false;
                walkCompletedAndStable_ = true;
            }
        }
        return;
    }
    // Stand cleanly onto all 4 paws from any prior Play-Bow / Sit / Rear-Up before stepping out.
    if (rearUpAlpha_ > .08 || sitAlpha_ > .08 || playBowAlpha_ > .08 ||
        (hasLookTarget_ && targetElapsedSeconds_ < fbConfig_.chestDelaySeconds)) {
        return;
    }
    if (closingStepActive_) return;

    const Vec3 delta = standingTargetFloorMeters_ - referenceCenter_;
    const double dist = math::length(delta);
    if (dist > .11) {
        desiredBodyYawRad_ = yaw(delta);
    } else if (hasLookTarget_) {
        desiredBodyYawRad_ = reachTargetHeadingRad_;
    }
    const double headingErr = wrap(desiredBodyYawRad_ - bodyYawRad_);
    deceleratingWalk_ = dist < .34;

    // Check transition to tidy 4-paw square-up at arrival
    if (dist < .036 && std::abs(headingErr) < .065) {
        referenceCenter_ = standingTargetFloorMeters_;
        bodyYawRad_ = desiredBodyYawRad_;
        currentCruiseSpeedMps_ = yawRateRadPerSec_ = dynamicBounceZ_ = 0;
        spineBendYawRad_ *= std::max(0.0, 1.0 - dt * 14.0);
        bankRollRad_ *= std::max(0.0, 1.0 - dt * 14.0);

        std::array<double, 4> slotErr{};
        bool anyAirborne = false;
        for (std::size_t i = 0; i < 4; ++i) {
            const Vec3 finalSlot = homePawSlotWorld(
                i, referenceCenter_, bodyYawRad_, 0.0, halfWheelbaseX_, legScale_, stanceHalfY_, pawHalfH_);
            nextPawTargetWorld_[i] = finalSlot;
            slotErr[i] = math::length(xy(finalSlot - desiredPawPosWorld_[i]));
            anyAirborne |= desiredPawPosWorld_[i].z > pawHalfH_ + .004;
        }
        const double diagAErr = std::max(slotErr[0], slotErr[3]);
        const double diagBErr = std::max(slotErr[1], slotErr[2]);
        const bool diagAAir = desiredPawPosWorld_[0].z > pawHalfH_ + .004 || desiredPawPosWorld_[3].z > pawHalfH_ + .004;
        const bool diagBAir = desiredPawPosWorld_[1].z > pawHalfH_ + .004 || desiredPawPosWorld_[2].z > pawHalfH_ + .004;
        if (!anyAirborne && std::max(diagAErr, diagBErr) < .042 * std::max(.70, legScale_)) {
            pawIsSwinging_.fill(false);
            desiredPawPitchRad_.fill(0.0);
            walkingActive_ = deceleratingWalk_ = false;
            stabilizingAfterWalk_ = true;
            stepSubPhase_ = StepSubPhase::None;
            return;
        }
        // Settle one diagonal pair at a time so at least 2 diagonal paws stay planted
        const bool settleDiagA = diagAAir || (!diagBAir && diagAErr >= diagBErr);
        pawIsSwinging_.fill(false);
        for (std::size_t i : (settleDiagA ? std::array<std::size_t,2>{0,3} : std::array<std::size_t,2>{1,2})) {
            if (slotErr[i] >= .015 || desiredPawPosWorld_[i].z > pawHalfH_ + .004) {
                pawIsSwinging_[i] = true;
                swingStartPawPosWorld_[i] = desiredPawPosWorld_[i];
                swingStartPawYawRad_[i] = desiredPawYawRad_[i];
            }
        }
        // Any non-selected airborne paw settles straight down onto its current XY
        for (std::size_t i = 0; i < 4; ++i) {
            if (!pawIsSwinging_[i]) {
                initialPawPos_[i] = xy(desiredPawPosWorld_[i]) + up * pawHalfH_;
                pawYawRad_[i] = desiredPawYawRad_[i];
            }
        }
        closingStepActive_ = true;
        continuousSwingDurationSeconds_ = .16;
        continuousSwingElapsedSeconds_ = 0;
        stepYawStart_ = stepYawEnd_ = bodyYawRad_;
        stepSubPhase_ = StepSubPhase::LiftFoot;
        return;
    }

    // Agile forequarters-lead spin-turn & Froude-scaled cruise speed / rollover cone:
    // Long-backed breeds (Dachshund) turn slightly less sharply and bend their long spine deeper;
    // wide-stanced breeds (Bulldog) have higher lateral rollover stability; short-legged breeds patter faster!
    if (std::abs(headingErr) > .95 && requestedGait_ == LocomotionGait::Run) {
        activeGait_ = LocomotionGait::Jog;
    } else if (dist < .22 * std::max(.75, legScale_) && requestedGait_ == LocomotionGait::Run) {
        activeGait_ = LocomotionGait::Jog;
    } else {
        activeGait_ = requestedGait_;
    }

    const double yawAgility = std::clamp(dogProfile_.agilitySpeedScale / std::sqrt(dogProfile_.trunkLengthScale), .72, 1.32);
    const double maxYawRate = (std::abs(headingErr) > .70 ? 3.3 : 2.7) * yawAgility;
    const double targetYawRate = std::clamp(headingErr * 5.0 * yawAgility, -maxYawRate, maxYawRate);
    yawRateRadPerSec_ += std::clamp(targetYawRate - yawRateRadPerSec_, -20.0 * dt, 20.0 * dt);
    bodyYawRad_ = wrap(bodyYawRad_ + yawRateRadPerSec_ * dt);
    if (std::abs(wrap(liveYaw - bodyYawRad_)) > .42) {
        bodyYawRad_ = wrap(liveYaw + std::clamp(wrap(bodyYawRad_ - liveYaw), -.42, .42));
    }

    // Lateral C-bend along spine (longer backs bend further along the arc!) & centripetal banking roll
    const double bendScale = std::clamp(.85 + .15 * (dogProfile_.trunkLengthScale / std::max(.5, legScale_)), .85, 1.25);
    const double targetBend = std::clamp(
        (.095 * yawRateRadPerSec_ + .16 * std::clamp(headingErr, -1.1, 1.1)) * bendScale, -.34, .34);
    spineBendYawRad_ += (targetBend - spineBendYawRad_) * std::min(1.0, dt * 12.0);
    const double targetBank = -std::clamp(
        std::atan2(currentCruiseSpeedMps_ * yawRateRadPerSec_, 9.81) * .85, -.21, .21);
    bankRollRad_ += (targetBank - bankRollRad_) * std::min(1.0, dt * 10.0);

    // Froude-scaled cruise speed bounded by breed's physical lateral rollover cone (g * stanceHalfY / hipZ)
    const double froudeScale = std::sqrt(legScale_) * dogProfile_.agilitySpeedScale;
    const double baseSpeed = activeGait_ == LocomotionGait::Run
        ? std::clamp(std::max(desiredLocomotionSpeedMps_, 1.60 * froudeScale), 1.38 * froudeScale, 1.98 * froudeScale)
        : (activeGait_ == LocomotionGait::Jog
            ? std::clamp(std::max(desiredLocomotionSpeedMps_, 1.10 * froudeScale), .92 * froudeScale, 1.48 * froudeScale)
            : std::clamp(desiredLocomotionSpeedMps_, .50 * froudeScale, .86 * froudeScale));
    const double turnAlign = std::abs(headingErr) > .75
        ? std::clamp(.16 + .48 * std::max(0.0, std::cos(headingErr)), .16, .62)
        : std::clamp(.55 + .45 * std::cos(headingErr), .55, 1.0);
    const double rolloverStability = std::clamp((stanceHalfY_ / .122) / std::max(.48, legScale_), .75, 2.0);
    const double curveRolloverCap = (2.65 * rolloverStability) / std::max(.85, std::abs(yawRateRadPerSec_));
    const double brakingCap = std::min(std::sqrt(2.0 * 2.25 * dist), dist * 4.2 + .04);
    const double postureScale = std::clamp(1.0 - maxRollSin * 1.4, .25, 1.0);
    const double speedGoal = std::min({
        baseSpeed * stepLengthScale_ * (fbConfig_.stepLengthMeters / .28) * turnAlign,
        curveRolloverCap,
        brakingCap}) * postureScale;
    const double accelLim = (speedGoal > currentCruiseSpeedMps_ ? 4.4 : 5.6) * std::clamp(dogProfile_.agilitySpeedScale, .75, 1.25);
    currentCruiseSpeedMps_ += std::clamp(speedGoal - currentCruiseSpeedMps_, -accelLim * dt, accelLim * dt);

    const Vec3 moveDir = dist > 1e-4 ? (delta / dist) : attitude(bodyYawRad_).rotate(forward);
    const double moveStep = std::min(dist, currentCruiseSpeedMps_ * dt);
    referenceCenter_ += moveDir * moveStep;
    const Vec3 livePawCenterEst = liveComXY - attitude(bodyYawRad_).rotate(forward) * standingComForwardOffsetM_;
    referenceCenter_ = livePawCenterEst + limit(referenceCenter_ - livePawCenterEst, .085 * std::max(.65, legScale_));
    nominalComVelXY_ = moveDir * (moveStep / dt);
}

void DogQuadrupedScenario::updateQuadrupedGaitAndPaws(double dt) noexcept {
    const auto previous = desiredPawPosWorld_;

    if (closingStepActive_) {
        continuousSwingElapsedSeconds_ += dt;
        const double u = std::min(1.0, continuousSwingElapsedSeconds_ / continuousSwingDurationSeconds_);
        const double s = smooth(u);
        stepSubPhase_ = u < .18 ? StepSubPhase::LiftFoot : u > .82 ? StepSubPhase::PlaceFoot : StepSubPhase::SwingFoot;
        for (std::size_t i = 0; i < 4; ++i) {
            if (!pawIsSwinging_[i]) {
                desiredPawPosWorld_[i] = initialPawPos_[i];
                desiredPawYawRad_[i] = pawYawRad_[i];
                desiredPawPitchRad_[i] = 0.0;
                continue;
            }
            desiredPawPosWorld_[i] = xy(swingStartPawPosWorld_[i] + (nextPawTargetWorld_[i] - swingStartPawPosWorld_[i]) * s) +
                up * (std::lerp(swingStartPawPosWorld_[i].z, pawHalfH_, s) + (.048 * legScale_) * 4 * u * (1 - u));
            desiredPawYawRad_[i] = wrap(swingStartPawYawRad_[i] + wrap(bodyYawRad_ - swingStartPawYawRad_[i]) * s);
            desiredPawPitchRad_[i] = .42 * std::sin(math::kPi * u) * (1.0 - u);
            if (u >= 1.0) {
                initialPawPos_[i] = nextPawTargetWorld_[i];
                pawYawRad_[i] = bodyYawRad_;
                desiredPawPitchRad_[i] = 0.0;
                pawIsSwinging_[i] = false;
            }
        }
        if (u >= 1.0) {
            closingStepActive_ = false;
            stepSubPhase_ = StepSubPhase::None;
        }
        nominalComVelXY_ = {};
    } else if (walkingActive_ && rearUpAlpha_ <= .08 && sitAlpha_ <= .08 && playBowAlpha_ <= .08 &&
               (!hasLookTarget_ || targetElapsedSeconds_ >= fbConfig_.chestDelaySeconds)) {
        // Froude-scaled stride cadence: short-legged breeds (SmallDog, Dachshund) patter with fast cadence;
        // long-legged breeds (LargeDog) lope with stately longer strides!
        const double refSpeedScale = std::sqrt(legScale_);
        const double cadenceScale = 1.0 / std::max(.55, refSpeedScale);
        const double freqHz = cadenceScale * (activeGait_ == LocomotionGait::Run
            ? 2.85 * std::sqrt(std::clamp(currentCruiseSpeedMps_ / (1.65 * refSpeedScale), .72, 1.45))
            : (activeGait_ == LocomotionGait::Jog
                ? 2.38 * std::sqrt(std::clamp(currentCruiseSpeedMps_ / (1.15 * refSpeedScale), .68, 1.45))
                : 1.68 * std::sqrt(std::clamp(currentCruiseSpeedMps_ / (.65 * refSpeedScale), .58, 1.40))));
        gaitPhase_ = std::fmod(gaitPhase_ + freqHz * dt, 1.0);

        const double distToGoal = math::length(standingTargetFloorMeters_ - referenceCenter_);
        const std::array<double, 4> offsets = activeGait_ == LocomotionGait::Run
            ? std::array<double, 4>{.50, .57, .00, .07}
            : (activeGait_ == LocomotionGait::Jog
                ? std::array<double, 4>{.00, .50, .50, .00}
                : std::array<double, 4>{.25, .75, .00, .50});
        const double swingFrac = activeGait_ == LocomotionGait::Run
            ? ((currentCruiseSpeedMps_ > 1.05 * refSpeedScale && distToGoal > .38 * legScale_) ? .60 : .49)
            : (activeGait_ == LocomotionGait::Jog ? .49 : .27);
        const double stanceTime = (1.0 - swingFrac) / std::max(.8, freqHz);

        if (activeGait_ == LocomotionGait::Run) {
            dynamicBounceZ_ = legScale_ * (.016 + .030 * std::sin(2.0 * math::kPi * (gaitPhase_ - .80)));
        } else if (activeGait_ == LocomotionGait::Jog) {
            dynamicBounceZ_ = legScale_ * (.006 + .014 * std::sin(4.0 * math::kPi * gaitPhase_ - .55));
        } else {
            dynamicBounceZ_ = legScale_ * (-.004 * std::cos(4.0 * math::kPi * gaitPhase_));
        }

        Vec3 predCenter = referenceCenter_ + nominalComVelXY_ * (.52 * stanceTime);
        if (distToGoal < .28 * std::max(.75, legScale_)) {
            const Vec3 toStop = standingTargetFloorMeters_ - referenceCenter_;
            const Vec3 dir = unit(toStop, attitude(bodyYawRad_).rotate(forward));
            const double proj = math::dot(predCenter - referenceCenter_, dir);
            if (proj > distToGoal) {
                predCenter = standingTargetFloorMeters_;
            }
        }
        const double predYaw = wrap(bodyYawRad_ + yawRateRadPerSec_ * (.50 * stanceTime));
        const double predChestYaw = wrap(predYaw + .85 * spineBendYawRad_);
        const double predPelvisYaw = wrap(predYaw - .75 * spineBendYawRad_);
        stepYawEnd_ = predChestYaw;

        double activeSwingU = -1.0;
        for (std::size_t i = 0; i < 4; ++i) {
            const double localPhase = std::fmod(gaitPhase_ - offsets[i] + 2.0, 1.0);
            const bool inSwing = localPhase < swingFrac;
            if (inSwing) {
                if (!pawIsSwinging_[i]) {
                    pawIsSwinging_[i] = true;
                    swingStartPawPosWorld_[i] = desiredPawPosWorld_[i];
                    swingStartPawYawRad_[i] = desiredPawYawRad_[i];
                }
                const double u = std::clamp(localPhase / swingFrac, 0.0, 1.0);
                activeSwingU = std::max(activeSwingU, u);

                Vec3 rawTarget = homePawSlotWorld(
                    i, predCenter, predYaw, spineBendYawRad_, halfWheelbaseX_, legScale_, stanceHalfY_, pawHalfH_);
                const Vec3 homeNow = homePawSlotWorld(
                    i, referenceCenter_, bodyYawRad_, spineBendYawRad_, halfWheelbaseX_, legScale_, stanceHalfY_, pawHalfH_);
                rawTarget = homeNow + limit(xy(rawTarget - homeNow), .175 * legScale_);
                nextPawTargetWorld_[i] = rawTarget;
                const double targetPawYaw = i < 2 ? predChestYaw : predPelvisYaw;

                const double cyc = u - std::sin(2.0 * math::kPi * u) / (2.0 * math::kPi);
                const double hProg = .42 * u + .58 * cyc;
                const double clearZ = legScale_ * (activeGait_ == LocomotionGait::Run ? .096
                    : (activeGait_ == LocomotionGait::Jog ? .074 : .058));
                const double bell = std::sin(math::kPi * std::pow(u, .84));
                const double baseZ = std::lerp(swingStartPawPosWorld_[i].z, pawHalfH_, smooth(u));
                desiredPawPosWorld_[i] = xy(swingStartPawPosWorld_[i] + (rawTarget - swingStartPawPosWorld_[i]) * hProg) +
                    up * (baseZ + clearZ * bell * bell);
                desiredPawYawRad_[i] = wrap(swingStartPawYawRad_[i] + wrap(targetPawYaw - swingStartPawYawRad_[i]) * smooth(u));

                // Canine carpal/tarsal flexion during lift & pad extension before touchdown
                desiredPawPitchRad_[i] = u < .68
                    ? (.58 * std::sin(math::kPi * (u / .68)))
                    : (-.15 * std::sin(math::kPi * ((u - .68) / .32)));
            } else {
                if (pawIsSwinging_[i]) {
                    pawIsSwinging_[i] = false;
                    initialPawPos_[i] = xy(desiredPawPosWorld_[i]) + up * pawHalfH_;
                    pawYawRad_[i] = desiredPawYawRad_[i];
                }
                const double stanceU = std::clamp((localPhase - swingFrac) / std::max(1e-3, 1.0 - swingFrac), 0.0, 1.0);
                desiredPawPosWorld_[i] = initialPawPos_[i];
                desiredPawYawRad_[i] = pawYawRad_[i];
                // Subtle digitigrade plantar roll from pad acceptance to push-off
                desiredPawPitchRad_[i] = .14 * (stanceU - .30);
            }
        }
        stepSubPhase_ = activeSwingU < 0.0 ? StepSubPhase::None
            : (activeSwingU < .18 ? StepSubPhase::LiftFoot
                : (activeSwingU > .82 ? StepSubPhase::PlaceFoot : StepSubPhase::SwingFoot));
    } else {
        desiredPawPosWorld_ = initialPawPos_;
        desiredPawYawRad_ = pawYawRad_;
        desiredPawPitchRad_.fill(0.0);
        stepSubPhase_ = StepSubPhase::None;
        nominalComVelXY_ = {};
    }

    updateFrontPawReachAndIk(dt);
    for (std::size_t i = 0; i < 4; ++i)
        desiredPawVelWorld_[i] = limit((desiredPawPosWorld_[i] - previous[i]) / dt, 6.2);
}

void DogQuadrupedScenario::updateFrontPawReachAndIk(double dt) noexcept {
    const bool ready = hasLookTarget_ && !isTimedOut_ && walkCompletedAndStable_ && !isStepping() &&
                       targetElapsedSeconds_ >= fbConfig_.armExtendDelaySeconds;
    const bool isLow = ready && lookTargetWorldMeters_.z < lowHeight_;
    const bool isMid = ready && lookTargetWorldMeters_.z >= lowHeight_ && lookTargetWorldMeters_.z < highHeight_;
    const bool isHigh = ready && lookTargetWorldMeters_.z >= highHeight_;
    const auto q = attitude(bodyYawRad_);
    const Vec3 fwdDir = q.rotate(forward);
    const Vec3 latDir = q.rotate(lateral);
    const Vec3 naturalComXY = referenceCenter_ + fwdDir * standingComForwardOffsetM_;
    const bool longBackedRear = dogProfile_.trunkLengthScale > legScale_ * 1.15;
    const Vec3 rawThreeCenter = (initialPawPos_[0]+initialPawPos_[2]+initialPawPos_[3])/3 +
                                fwdDir * std::clamp(standingComForwardOffsetM_ * .42, -.02, .065 * dogProfile_.trunkLengthScale) -
                                latDir * (longBackedRear ? .032 : 0.0);
    const Vec3 threeCenter = longBackedRear
        ? (naturalComXY + limit(rawThreeCenter - naturalComXY, .135 * legScale_))
        : rawThreeCenter;
    const Vec3 hindCenter = (initialPawPos_[2]+initialPawPos_[3])/2;
    const double highHockSettle = isHigh ? std::max(smooth(rearUpAlpha_), smooth(std::clamp((threePawShiftAlpha_ - .68) / .32, 0.0, 1.0))) : 0.0;
    const double rearHockBackM = longBackedRear ? -.008 : (.31 * hindMetaLen_);
    const Vec3 shift = xy(isHigh
        ? (hindCenter - fwdDir * (rearHockBackM * highHockSettle))
        : threeCenter);
    const double shiftSpeedScale = std::clamp(.65 + .35 * rearUpStrengthRatio_, .65, 1.15);
    threePawShiftAlpha_ = std::clamp(threePawShiftAlpha_ + (ready ? 1 : -2) * dt * 1.65 * shiftSpeedScale, 0.0, 1.0);
    nominalComXYMeters_ = naturalComXY + (shift - naturalComXY) * smooth(threePawShiftAlpha_);

    bool shiftComplete = false;
    if (ready && !wasReachingFrontPaw_ && threePawShiftAlpha_ > .95 &&
        horizontalComSpeedMetersPerSecond() < .22) {
        std::vector<physics::FloorContact> left, right;
        if (!isHigh) left = pawContacts_[0];
        left.insert(left.end(), pawContacts_[2].begin(), pawContacts_[2].end());
        right = pawContacts_[3];
        const auto targetSupport = physics::computeSupportPolygonAndLoads(
            comState_.projectedFloorPositionMeters, left, right, config_.physics.contactSlopMeters);
        if (!isHigh) {
            shiftComplete = targetSupport.isComInsideSupport &&
                            targetSupport.stabilityMarginMeters > .004 * std::min(1.0, legScale_);
        } else {
            const bool longBacked = dogProfile_.trunkLengthScale > legScale_ * 1.15;
            shiftComplete = (math::length(comState_.projectedFloorPositionMeters - shift) < .075 * std::max(.70, legScale_) &&
                             targetSupport.stabilityMarginMeters > .003 * std::min(1.0, legScale_)) ||
                            (longBacked && groundedPaws_[2] && groundedPaws_[3] && threePawShiftAlpha_ > .98);
        }
    }
    if (shiftComplete && !wasReachingFrontPaw_) {
        wasReachingFrontPaw_ = true;
        reachArcAlpha_ = 0.0;
        reachStartTipWorld_ = rightHandTipPositionWorld();
        handControlTargetWorld_ = reachStartTipWorld_;
    }
    if (!ready) {
        wasReachingFrontPaw_ = false;
        reachArcAlpha_ = 0.0;
    }

    const double prepRamp = smooth(std::clamp((threePawShiftAlpha_ - .75) / .25, 0.0, 1.0));
    const double bowGoal = isLow ? (wasReachingFrontPaw_ ? 1.0 : .18 * prepRamp) : 0.0;
    const double sitGoal = isMid ? (wasReachingFrontPaw_ ? 1.0 : .16 * prepRamp) : 0.0;
    const double rearGoal = isHigh ? (wasReachingFrontPaw_ ? 1.0 : .08 * prepRamp) : 0.0;

    const double rearRate = 1.8 * std::clamp(.60 + .40 * rearUpStrengthRatio_, .58, 1.15);
    playBowAlpha_ += std::clamp(bowGoal - playBowAlpha_, -dt * 1.8, dt * 1.6);
    sitAlpha_ += std::clamp(sitGoal - sitAlpha_, -dt * 1.8, dt * 1.5);
    rearUpAlpha_ += std::clamp(rearGoal - rearUpAlpha_, -dt * 2.0, dt * rearRate);
    const double minRearPitch = longBackedRear ? 1.30 : std::min(1.16, maxRearPitchCapRad_ * .86);
    const double pitchSpan = std::max(.05, (.82 * maxReachHeight_) - highHeight_);
    const double targetRearPitch = isHigh
        ? std::lerp(minRearPitch, maxRearPitchCapRad_, std::clamp((lookTargetWorldMeters_.z - highHeight_) / pitchSpan, 0.0, 1.0))
        : maxRearPitchCapRad_;
    rearUpPitchRad_ = targetRearPitch * rearUpAlpha_;
    crouchDepthMeters_ = legScale_ * (.22 * playBowAlpha_ + .11 * sitAlpha_);
    targetReachableWithoutWalking_ = ready;

    if (isHigh && wasReachingFrontPaw_) {
        const Vec3 tuck = bodies_[chest].worldFromLocal({-.035 * dogProfile_.trunkLengthScale, -stanceHalfY_ * .94, -.155 * legScale_});
        desiredPawPosWorld_[0] += (tuck - desiredPawPosWorld_[0]) * smooth(rearUpAlpha_);
        desiredPawPitchRad_[0] = .88 * smooth(rearUpAlpha_);
    }
    if (!wasReachingFrontPaw_ || (isHigh && rearUpAlpha_ < .76)) {
        if (isHigh && wasReachingFrontPaw_) {
            desiredPawPosWorld_[1] += (bodies_[chest].worldFromLocal({-.035 * dogProfile_.trunkLengthScale, stanceHalfY_ * .94, -.155 * legScale_}) -
                                       desiredPawPosWorld_[1]) * smooth(rearUpAlpha_);
            desiredPawPitchRad_[1] = .65 * smooth(rearUpAlpha_);
        }
        reachStartTipWorld_ = rightHandTipPositionWorld();
        handControlTargetWorld_ = reachStartTipWorld_;
        reachArcAlpha_ = 0.0;
        return;
    }

    const double reachSpeed = fbConfig_.handApproachSpeedMetersPerSecond * 1.80 * dogProfile_.paceScale * std::clamp(dogProfile_.foreStrengthScale, .70, 1.30);
    const double totalSpan = std::max(.10 * legScale_, math::length(lookTargetWorldMeters_ - reachStartTipWorld_));
    reachArcAlpha_ = std::min(1.0, reachArcAlpha_ + (reachSpeed / totalSpan) * dt);
    const double sArc = smooth(reachArcAlpha_);

    Vec3 arcPoint = reachStartTipWorld_ + (lookTargetWorldMeters_ - reachStartTipWorld_) * sArc;
    const double bell = 4.0 * sArc * (1.0 - sArc);
    const double naturalLiftZ = legScale_ * (isMid ? .075 : (isLow ? .035 : .045)) + handArcClearanceZMeters_;
    arcPoint.z += naturalLiftZ * bell;

    const double distToFinal = math::length(lookTargetWorldMeters_ - handControlTargetWorld_);
    if (reachArcAlpha_ >= .999 || distToFinal < .04 * std::max(.65, legScale_)) {
        handControlTargetWorld_ += limit(lookTargetWorldMeters_ - handControlTargetWorld_, dt * reachSpeed);
    } else {
        handControlTargetWorld_ = arcPoint;
    }

    const double highPawPitch = std::clamp(-((lookTargetWorldMeters_.z - highHeight_) / std::max(.12, maxReachHeight_ - highHeight_)) * .90 - .15, -1.05, -.15);
    const double padPresentPitch =
        .62 * bell * (1.0 - sArc) + (isHigh ? highPawPitch : (isMid ? -.12 : .08)) * sArc;
    desiredPawPitchRad_[1] = padPresentPitch;
    const Quaternion rightPawAttitude = attitude(bodyYawRad_, desiredPawPitchRad_[1]);
    desiredPawPosWorld_[1] = handControlTargetWorld_ - rightPawAttitude.rotate(forward * pawHalfX_);
    desiredPawPosWorld_[1].z = std::max(pawHalfH_, desiredPawPosWorld_[1].z);
}

void DogQuadrupedScenario::updateFourLegIk() noexcept {
    const double chestYaw = wrap(bodyYawRad_ + .85 * spineBendYawRad_);
    const double pelvisYaw = wrap(bodyYawRad_ - .75 * spineBendYawRad_);
    const Vec3 fetlock = fetlockForScale(legScale_);
    for (std::size_t i = 0; i < 4; ++i) {
        const auto u = upper(i);
        const double l1 = i < 2 ? foreUpperLen_ : hindUpperLen_;
        const double l2 = i < 2 ? foreLowerLen_ : hindLowerLen_;
        const double l3 = i < 2 ? foreMetaLen_ : hindMetaLen_;
        const double limbYaw = i < 2 ? chestYaw : pelvisYaw;
        const auto qLimb = attitude(limbYaw);
        const Vec3 hAnc = hipAnchorForMorph(i, dogProfile_.trunkLengthScale, legScale_, stanceHalfY_);
        const Vec3 root = bodies_[hip(i)].worldFromLocal(hAnc);
        const auto foot = attitude(desiredPawYawRad_[i], desiredPawPitchRad_[i]);
        const Vec3 fetlockWorld = desiredPawPosWorld_[i] + foot.rotate(fetlock);

        Vec3 metaDir{};
        if (i == 1 && wasReachingFrontPaw_ && (lookTargetWorldMeters_.z < highHeight_ || rearUpAlpha_ >= .76)) {
            const Vec3 uSF = unit(fetlockWorld - root, -1.0 * up);
            metaDir = unit(uSF * .84 + foot.rotate(forward) * .16 - up * .06, uSF);
        } else if (i == 0 && wasReachingFrontPaw_ && rearUpAlpha_ > .05) {
            const double pasternTuckPitch = std::lerp(-.32, .76, smooth(rearUpAlpha_));
            metaDir = attitude(desiredPawYawRad_[i], pasternTuckPitch).rotate(-1.0 * up);
        } else if (i < 2) {
            const double pasternPitch = pawIsSwinging_[i]
                ? (-.26 + .62 * std::max(0.0, desiredPawPitchRad_[i]))
                : (-.32 + .18 * desiredPawPitchRad_[i] - .12 * playBowAlpha_);
            metaDir = attitude(desiredPawYawRad_[i], pasternPitch).rotate(-1.0 * up);
        } else {
            const double digitigradePitch = pawIsSwinging_[i]
                ? (-.24 + .18 * std::max(0.0, desiredPawPitchRad_[i]))
                : (-.28 + .14 * desiredPawPitchRad_[i]);
            const bool prepHigh = hasLookTarget_ && !isTimedOut_ && walkCompletedAndStable_ &&
                !isStepping() && lookTargetWorldMeters_.z >= highHeight_;
            const double highPlantigrade = prepHigh
                ? std::max(smooth(rearUpAlpha_), smooth(std::clamp((threePawShiftAlpha_ - .68) / .32, 0.0, 1.0)))
                : smooth(rearUpAlpha_);
            const double plantigradeBlend = std::max(.86 * smooth(sitAlpha_), highPlantigrade);
            const double metaPitch = std::lerp(digitigradePitch, -1.52, plantigradeBlend);
            metaDir = attitude(desiredPawYawRad_[i], metaPitch).rotate(-1.0 * up);
        }

        const Vec3 wristOrHockWorld = fetlockWorld - metaDir * l3;
        const Vec3 toJoint = wristOrHockWorld - root;
        const Vec3 axis = unit(toJoint, -1.0 * up);
        const Vec3 side = qLimb.rotate(lateral);
        const Vec3 sagittalNormal = unit(side - axis * math::dot(side, axis), side);
        const Vec3 bend = math::cross(sagittalNormal, axis) * (i < 2 ? 1.0 : -1.0);
        const double d = std::clamp(math::length(toJoint), .11 * legScale_, l1 + l2 - .003 * legScale_);
        const double along = (l1 * l1 - l2 * l2 + d * d) / (2 * d);
        const Vec3 first = axis * along + bend * std::sqrt(std::max(0.0, l1 * l1 - along * along));
        desiredBodyOrientations_[u] = limbAttitude(first, sagittalNormal);
        desiredBodyOrientations_[u + 1] = limbAttitude(axis * d - first, sagittalNormal);
        desiredBodyOrientations_[u + 2] = limbAttitude(metaDir, sagittalNormal);
        desiredBodyOrientations_[u + 3] = foot;
    }
}

void DogQuadrupedScenario::updateGazeSpineAndTailTargets(double dt) noexcept {
    if (dt > 0.0) {
        breathingPhaseRad_ = std::fmod(breathingPhaseRad_ + dt * (walkingActive_ ? 11.0 : 3.2), 2.0 * math::kPi);
    }
    const double chestYaw = wrap(bodyYawRad_ + .85 * spineBendYawRad_);
    const double lumbarYaw = bodyYawRad_;
    const double pelvisYaw = wrap(bodyYawRad_ - .75 * spineBendYawRad_);

    // Dynamic spine flexion/extension wave during Gallop & Trot + Play-Bow / Sit / Rear-Up pitches
    const double gallopSpineWave = (walkingActive_ && activeGait_ == LocomotionGait::Run && !closingStepActive_)
        ? .135 * std::sin(2.0 * math::kPi * (gaitPhase_ - .18))
        : ((walkingActive_ && activeGait_ == LocomotionGait::Jog && !closingStepActive_)
            ? .025 * std::sin(4.0 * math::kPi * gaitPhase_)
            : 0.0);
    const double playBowLumbarPitch = .36 * playBowAlpha_;
    const double playBowChestPitch = .46 * playBowAlpha_;
    const double sitSlopeScale = std::clamp(legScale_ / std::max(.45, dogProfile_.trunkLengthScale), .40, 1.15);
    const double sitSpinePitch = -.30 * sitSlopeScale * sitAlpha_; // Proud nose-up back slope matched to leg/trunk ratio

    const bool longBackedSpine = dogProfile_.trunkLengthScale > legScale_ * 1.15;
    const double neckRearRatio = longBackedSpine ? .36 : .28;
    desiredBodyOrientations_[pelvis] = attitude(
        pelvisYaw, -rearUpPitchRad_ * .90 + sitSpinePitch * .85 - .12 * playBowAlpha_ - gallopSpineWave, bankRollRad_ * .85);
    desiredBodyOrientations_[lumbar] = attitude(
        lumbarYaw, -rearUpPitchRad_ + playBowLumbarPitch + sitSpinePitch + .25 * gallopSpineWave, bankRollRad_);
    desiredBodyOrientations_[chest] = attitude(
        chestYaw, -rearUpPitchRad_ + playBowChestPitch + sitSpinePitch * .80 + gallopSpineWave, bankRollRad_ * 1.05);

    // Sequential Eye -> Head -> Neck tracking + Walk/Trot head-nod + Curious Canine Head Tilt
    const Vec3 neckRefWorld = bodies_[chest].worldFromLocal({.15, 0, .09});
    const Vec3 delta = lookTargetWorldMeters_ - neckRefWorld;
    const bool look = hasLookTarget_ && targetElapsedSeconds_ >= fbConfig_.headDelaySeconds;
    const double rawRelYaw = look ? std::clamp(wrap(yaw(delta) - chestYaw), -1.15, 1.15) : 0.0;
    const double walkHeadNod = (walkingActive_ && activeGait_ == LocomotionGait::Walk && !closingStepActive_)
        ? .045 * std::sin(4.0 * math::kPi * gaitPhase_)
        : 0.0;
    const double breathPitch = (!walkingActive_) ? (-.014 * std::sin(breathingPhaseRad_)) : 0.0;
    const double rawHeadPitch = look
        ? std::clamp(-std::atan2(delta.z, std::max(.12, std::hypot(delta.x, delta.y))), -.78, .78)
        : (.05 + walkHeadNod + breathPitch);

    if (dt > 0.0) {
        const double headAlpha = 1.0 - std::exp(-14.0 * dt);
        smoothedHeadYawRelRad_ += (rawRelYaw - smoothedHeadYawRelRad_) * headAlpha;
        smoothedHeadPitchRad_ += (rawHeadPitch - smoothedHeadPitchRad_) * headAlpha;

        // Curious canine head tilt (~8 deg roll) when examining / touching a close target
        const bool curiousFocus = look && !walkingActive_ &&
            targetElapsedSeconds_ > fbConfig_.headDelaySeconds + .18 &&
            math::length(delta) < 1.15;
        const double tiltSign = smoothedHeadYawRelRad_ >= -.02 ? 1.0 : -1.0;
        const double targetHeadTilt = curiousFocus ? (.14 * tiltSign) : (bankRollRad_ * .5);
        headTiltRollRad_ += (targetHeadTilt - headTiltRollRad_) * (1.0 - std::exp(-8.0 * dt));
    }

    const double headWorldYaw = wrap(chestYaw + smoothedHeadYawRelRad_);
    desiredBodyOrientations_[neck] = attitude(
        wrap(chestYaw + .35 * smoothedHeadYawRelRad_),
        -.24 - rearUpPitchRad_ * neckRearRatio - .18 * playBowAlpha_ + walkHeadNod * .7,
        bankRollRad_ * .6);
    desiredBodyOrientations_[head] = attitude(headWorldYaw, smoothedHeadPitchRad_, headTiltRollRad_);

    // Multi-state expressive & counter-steering Tail:
    // - Joyful fast wag in Play-Bow / Holding / Approaching
    // - Perked carriage on target alert; counter-steering rudder bias on sharp turns; low counterbalance in Rear-Up
    const bool joyfulState = isHoldingTarget_ || playBowAlpha_ > .25 || sitAlpha_ > .25;
    const double wagRate = joyfulState ? 22.0 : (walkingActive_ ? 16.0 : (hasLookTarget_ ? 10.5 : 3.2));
    if (dt > 0.0) {
        tailWagPhaseRad_ = std::fmod(tailWagPhaseRad_ + dt * wagRate, 2.0 * math::kPi);
    }
    const double wagAmp = joyfulState ? .46 : (walkingActive_ ? .28 : (hasLookTarget_ ? .20 : .065));
    const double turnRudderYaw = -std::clamp(.24 * yawRateRadPerSec_, -.38, .38);
    const double tailYaw = wrap(pelvisYaw + turnRudderYaw + wagAmp * std::sin(tailWagPhaseRad_));
    const double tailPitch =
        (.18 + .42 * playBowAlpha_ + .24 * (hasLookTarget_ ? 1.0 : 0.0)) * (1.0 - rearUpAlpha_) -
        .22 * rearUpAlpha_;
    desiredBodyOrientations_[tail] = attitude(tailYaw, tailPitch, .18 * std::sin(tailWagPhaseRad_));

    // Recompute live Head, Chest, and VOR (Vestibulo-Ocular Reflex) Eye rays from latest body poses.
    // Eyes sit wide-set on the open forehead stop (+0.082 X, +-0.045 Y, +0.024 Z) cleanly ahead of the cranium
    // (+0.072 X) and above the narrower stepped-down muzzle (top +0.004 Z) so they are never occluded!
    const double hs = dogProfile_.headScale;
    const double hw = dogProfile_.headWidthScale;
    headDirectionWorld_ = bodies_[head].orientation.rotate(forward);
    chestDirectionWorld_ = bodies_[chest].orientation.rotate(forward);
    leftEyeOriginWorld_ = bodies_[head].worldFromLocal({.082 * hs, -.045 * hw, .024 * hs});
    rightEyeOriginWorld_ = bodies_[head].worldFromLocal({.082 * hs, .045 * hw, .024 * hs});
    leftEyeDirectionWorld_ = hasLookTarget_ ? unit(lookTargetWorldMeters_ - leftEyeOriginWorld_, headDirectionWorld_) : headDirectionWorld_;
    rightEyeDirectionWorld_ = hasLookTarget_ ? unit(lookTargetWorldMeters_ - rightEyeOriginWorld_, headDirectionWorld_) : headDirectionWorld_;
    eyeDirectionWorld_ = hasLookTarget_
        ? unit(lookTargetWorldMeters_ - .5 * (leftEyeOriginWorld_ + rightEyeOriginWorld_), headDirectionWorld_)
        : headDirectionWorld_;
    leftEyeYawInHeadRad_ = yaw(bodies_[head].orientation.conjugate().rotate(leftEyeDirectionWorld_));
    rightEyeYawInHeadRad_ = yaw(bodies_[head].orientation.conjugate().rotate(rightEyeDirectionWorld_));
}

void DogQuadrupedScenario::applyBalanceControl(double) noexcept {
    // Pure Newtonian ballistic flight (0 N virtual force!) during aerial suspension
    const bool allPawsAirborne = walkingActive_ && !closingStepActive_ &&
        pawIsSwinging_[0] && pawIsSwinging_[1] && pawIsSwinging_[2] && pawIsSwinging_[3];
    if (!supportState_.hasSupport || inFlightPhase_ || allPawsAirborne) return;

    const double maxRollSinBal = std::max(
        std::abs(bodies_[pelvis].orientation.rotate(lateral).z),
        std::abs(bodies_[chest].orientation.rotate(lateral).z));
    // Scale down virtual crane forces if sideways-tipped so legs step underneath first instead of skyhook-levitating!
    const double uprightSupportScale = std::clamp(1.0 - std::max(0.0, maxRollSinBal - .28) * 1.6, .18, 1.0);
    const double pushYieldScale = (pushRemainingSeconds_ > 0.0 && math::length(pushForceNewtons_) > 90.0) ? .22 : 1.0;
    const double groundedScale = std::clamp(static_cast<double>(groundedPawCount_) / 3.0, .55, 1.0) * uprightSupportScale;
    const bool isHighTarget = hasLookTarget_ && lookTargetWorldMeters_.z >= highHeight_;
    const bool isHighRearBalance = isHighTarget && !walkingActive_ && !closingStepActive_;
    const Vec3 comPosErr = isHighRearBalance
        ? limit(nominalComXYMeters_ - comState_.projectedFloorPositionMeters, .11)
        : (nominalComXYMeters_ - comState_.projectedFloorPositionMeters);
    const double comVelDamp = isHighRearBalance ? 28.0 : 18.5;
    const Vec3 a = comPosErr * (96.0 * groundedScale * pushYieldScale) +
                   xy(nominalComVelXY_ - comState_.velocityMetersPerSecond) * (comVelDamp * uprightSupportScale * pushYieldScale);
    const Vec3 force = limit(a, 12.0) * comState_.totalMassKg;
    bodies_[pelvis].applyCentralForce(force * .56);
    bodies_[chest].applyCentralForce(force * .44);

    // Morphology-scaled hindquarters (pelvis) & forequarters (chest) height suspension:
    const double breathHeaveZ = (!walkingActive_) ? (.0035 * legScale_ * std::sin(breathingPhaseRad_)) : 0.0;
    const double rearPrepCoil = (!isHighTarget || isHoldingTarget_) ? 0.0 : (threePawShiftAlpha_ * (1.0 - rearUpAlpha_));
    const double basePelvisZ = nominalHipZ_ - .052 * legScale_ + dynamicBounceZ_;
    const bool longBackSusp = dogProfile_.trunkLengthScale > legScale_ * 1.15;
    const double longBackRearFlex = longBackSusp ? (.045 * rearUpAlpha_) : 0.0;
    const double pelvisZ = basePelvisZ + (.024 * playBowAlpha_ - .128 * sitAlpha_ - (.038 + longBackRearFlex) * rearUpAlpha_ - .022 * rearPrepCoil) * legScale_;
    const double spineSpanCoeff = longBackSusp ? 1.82 : 1.93;
    const double chestZ = (nominalHipZ_ - .036 * legScale_ + dynamicBounceZ_ + breathHeaveZ)
        + (-.215 * playBowAlpha_ + .018 * sitAlpha_ - (.038 + longBackRearFlex) * rearUpAlpha_ - .038 * rearPrepCoil) * legScale_
        + (spineSpanCoeff * halfWheelbaseX_) * std::sin(rearUpPitchRad_);
    for (const auto& [i, z] : {std::pair{pelvis, pelvisZ}, std::pair{chest, chestZ}}) {
        const auto& b = bodies_[i];
        const double az = (580.0 * (z - b.position.z) - 38.0 * b.linearVelocity.z) * uprightSupportScale;
        const double maxUpAz = 34.0 * std::clamp(.68 + .32 * rearUpStrengthRatio_, .68, 1.15);
        bodies_[i].applyCentralForce(up * (b.mass * std::clamp(az, -13.0, maxUpAz) * fbConfig_.comVerticalSupportScale));
    }
}

void DogQuadrupedScenario::step(double dt) {
    if (!enabled() || hasError_) return;
    if (!std::isfinite(dt) || dt <= 0) { failWithDiagnostics("Invalid quadruped time step"); return; }
    simulationTimeSeconds_ += dt;
    if (hasLookTarget_ && !isTimedOut_) {
        targetElapsedSeconds_ += dt;
        if (!isHoldingTarget_ && targetElapsedSeconds_ >= fbConfig_.reachTimeoutSeconds) {
            isTimedOut_ = true;
            timeoutReason_ = "Dog target timed out";
            walkingActive_ = stabilizingAfterWalk_ = false;
        }
    }
    updateQuadrupedWalkPlanner(dt);
    updateQuadrupedGaitAndPaws(dt);
    updateGazeSpineAndTailTargets(dt);
    updateFourLegIk();
    for (auto& b : bodies_) {
        b.clearAccumulators();
        b.applyCentralForce(up*(b.mass*config_.physics.gravityZMetersPerSecondSquared));
    }
    if (pushRemainingSeconds_ > 0) {
        bodies_[chest].applyCentralForce(pushForceNewtons_);
        lastPushPointWorld_ = bodies_[chest].position;
        pushRemainingSeconds_ = std::max(0.0, pushRemainingSeconds_-dt);
    }
    applyBalanceControl(dt);
    const double maxRollSinStep = std::max(
        std::abs(bodies_[pelvis].orientation.rotate(lateral).z),
        std::abs(bodies_[chest].orientation.rotate(lateral).z));
    for (std::size_t i = 0; i < 4; ++i) {
        auto& b = bodies_[paw(i)];
        const double pawMassScale = std::clamp(b.mass / .24, .18, 3.0);
        const bool planted = desiredPawPosWorld_[i].z <= pawHalfH_ + 1e-5;
        if (planted) {
            const Vec3 hAnc = hipAnchorForMorph(i, dogProfile_.trunkLengthScale, legScale_, stanceHalfY_);
            const Vec3 hipRoot = bodies_[hip(i)].worldFromLocal(hAnc);
            const double horizStretch = math::length(xy(b.position - hipRoot));
            if (maxRollSinStep < .32 && horizStretch < .18 * std::max(.70, legScale_) && pushRemainingSeconds_ <= 0.0) {
                Vec3 goal = limit((desiredPawPosWorld_[i] - b.position) * 18.0, .65);
                goal.z = std::clamp((desiredPawPosWorld_[i].z - b.position.z) * 18.0, -1.8, 0.0);
                const Vec3 force = limit((goal - b.linearVelocity) * (38.0 * pawMassScale), 24.0 * pawMassScale);
                b.applyCentralForce(force);
                bodies_[hip(i)].applyCentralForce(-1.0 * force);
            } else if (b.position.z > pawHalfH_ + .012 * legScale_) {
                const double fz = std::clamp(((pawHalfH_ - b.position.z) * 18.0 - b.linearVelocity.z) * (32.0 * pawMassScale), -35.0 * pawMassScale, 0.0);
                b.applyCentralForce(up * fz);
                bodies_[hip(i)].applyCentralForce(up * (-fz));
            }
        } else {
            const Vec3 goal = desiredPawVelWorld_[i] + limit((desiredPawPosWorld_[i] - b.position) * 40.0, 4.6);
            const double gain = 148.0 * pawMassScale;
            const double maxPawForce = (wasReachingFrontPaw_ ? 72.0 : 135.0) * pawMassScale;
            const Vec3 force = limit((goal - b.linearVelocity) * (gain / (1.0 + dt * b.inverseMass * gain * .65)), maxPawForce);
            b.applyCentralForce(force);
            bodies_[hip(i)].applyCentralForce(-1.0 * force);
        }
    }
    for (auto& b : bodies_) b.integrateVelocities(dt);
    // Bound the orientation motors by a per-step torque budget. The box inertia
    // determines how much angular acceleration each motor can produce.
    std::array<double,kBodyCount> angularBudget{};
    std::array<math::Mat3,kBodyCount> inertia{};
    constexpr std::array torqueLimits{
        112.0, 160.0, 180.0, 15.0, 30.0, 3.5,
        16.0, 9.5, 7.5, 2.4,
        16.0, 9.5, 7.5, 2.4,
        18.0, 11.0, 12.0, 2.4,
        18.0, 11.0, 12.0, 2.4};
    for (std::size_t i = 0; i < bodies_.size(); ++i) {
        angularBudget[i] = torqueLimits[i]*motorStrengthScale_[i]*dt;
        inertia[i] = bodies_[i].inertiaWorld();
    }
    for (std::size_t j = 0; j < joints_.size(); ++j) {
        const auto [a,b] = jointBodyPairs_[j];
        joints_[j].prepareVelocityConstraints(bodies_[a],bodies_[b],dt);
    }
    std::array<std::array<double,8>,4> normal{}, friction{};
    std::array<std::array<double,4>,2> hockNormal{}, hockFriction{};
    std::array<std::vector<physics::FloorContact>,2> hockContacts{};
    for (int iter = 0; iter < std::max(18,config_.physics.solverIterations); ++iter) {
        for (std::size_t i = 0; i < 4; ++i) {
            auto& b = bodies_[paw(i)];
            pawContacts_[i] = floorSolver_.solve(b,pawLocalCorners_,dt);
            for (std::size_t k = 0; k < pawContacts_[i].size(); ++k) {
                normal[i][k] += pawContacts_[i][k].normalImpulseNs;
                friction[i][k] += pawContacts_[i][k].frictionImpulseNs;
            }
            if (i >= 2) {
                const std::size_t hi = i - 2;
                hockContacts[hi] = floorSolver_.solve(bodies_[meta(i)], hockLocalCorners_, dt);
                for (std::size_t k = 0; k < hockContacts[hi].size() && k < 4; ++k) {
                    hockNormal[hi][k] += hockContacts[hi][k].normalImpulseNs;
                    hockFriction[hi][k] += hockContacts[hi][k].frictionImpulseNs;
                }
            }
        }
        for (std::size_t j = 0; j < joints_.size(); ++j) {
            const auto [a,b] = jointBodyPairs_[j];
            joints_[j].solveVelocityConstraints(bodies_[a],bodies_[b],dt);
        }
        for (std::size_t i = 0; i < bodies_.size(); ++i) {
            auto& b = bodies_[i];
            const Vec3 goal = limit(rotationError(b.orientation,desiredBodyOrientations_[i])*16, 11);
            Vec3 delta = limit(goal-b.angularVelocity,.8);
            const double impulse = math::length(inertia[i]*delta);
            if (impulse > angularBudget[i]) delta *= angularBudget[i]/impulse;
            angularBudget[i] -= std::min(impulse,angularBudget[i]);
            b.angularVelocity += delta;
        }
    }
    for (auto& b : bodies_) {
        if (!b.integratePositions(dt) || !b.isFiniteState() ||
            math::length(b.linearVelocity) > config_.physics.maxSpeedMetersPerSecond ||
            math::length(b.angularVelocity) > config_.physics.maxAngularSpeedRadiansPerSecond) {
            failWithDiagnostics("Quadruped body state exceeded numerical limits");
            return;
        }
    }
    double totalSaturation = 0;
    capabilityFeedback_.maxJointSaturationRatio = 0;
    capabilityFeedback_.saturatedJointCount = 0;
    for (std::size_t i = 0; i < angularBudget.size(); ++i) {
        const double ratio = 1 - angularBudget[i]/(torqueLimits[i]*motorStrengthScale_[i]*dt);
        totalSaturation += ratio;
        capabilityFeedback_.maxJointSaturationRatio = std::max(capabilityFeedback_.maxJointSaturationRatio,ratio);
        capabilityFeedback_.saturatedJointCount += ratio >= .99;
    }
    capabilityFeedback_.meanJointSaturationRatio = totalSaturation / kBodyCount;
    capabilityFeedback_.anyJointStrengthLimited = capabilityFeedback_.saturatedJointCount > 0;
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t k = 0; k < pawContacts_[i].size(); ++k) {
            auto& c = pawContacts_[i][k];
            c.normalForceNewtons = normal[i][k]/dt;
            c.frictionForceNewtons = friction[i][k]/dt;
        }
        if (i >= 2) {
            const std::size_t hi = i - 2;
            for (std::size_t k = 0; k < hockContacts[hi].size() && k < 4; ++k) {
                auto c = hockContacts[hi][k];
                c.normalForceNewtons = hockNormal[hi][k] / dt;
                c.frictionForceNewtons = hockFriction[hi][k] / dt;
                pawContacts_[i].push_back(c);
            }
        }
    }
    refreshBalanceMetrics();
    inFlightPhase_ = walkingActive_ && groundedPawCount_ == 0;
    if (inFlightPhase_) sawAerialFlightPhase_ = true;
    updateGazeSpineAndTailTargets(0);
    rightPalmAngleErrorRad_ = std::acos(std::clamp(math::dot(
        bodies_[paw(1)].orientation.rotate(forward),
        desiredBodyOrientations_[paw(1)].rotate(forward)), -1.0, 1.0));
    if (wasReachingFrontPaw_ && hasLookTarget_) {
        const bool high = lookTargetWorldMeters_.z >= highHeight_;
        isHoldingTarget_ = groundedPaws_[0] == !high && !groundedPaws_[1] &&
            groundedPaws_[2] && groundedPaws_[3] && supportState_.isComInsideSupport &&
            rightHandDistanceToTargetMeters() < fbConfig_.holdingDistanceThresholdMeters &&
            rightHandSpeedMetersPerSecond() < fbConfig_.holdingSpeedThresholdMetersPerSecond;
    }
    updateCapabilityTelemetry(dt);
}

void DogQuadrupedScenario::refreshBalanceMetrics() noexcept {
    comState_ = physics::computeCenterOfMass(bodies_);
    std::array<std::vector<physics::FloorContact>,2> sides;
    groundedPawCount_ = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        bool grounded = false;
        for (const auto& c : pawContacts_[i]) {
            if (c.separationMeters > config_.physics.contactSlopMeters + .008) continue;
            grounded = true;
            sides[i%2].push_back(c);
        }
        groundedPawCount_ += grounded;
        groundedPaws_[i] = grounded;
    }
    supportState_ = physics::computeSupportPolygonAndLoads(comState_.projectedFloorPositionMeters,
        sides[0],sides[1],config_.physics.contactSlopMeters);
}

void DogQuadrupedScenario::updateCapabilityTelemetry(double) noexcept {
    auto& c = capabilityFeedback_;
    const double froudeSpeedScale = std::sqrt(legScale_) * dogProfile_.agilitySpeedScale * dogProfile_.paceScale;
    c.currentBalanceMarginMeters = supportState_.stabilityMarginMeters;
    c.balanceLimited = !supportState_.isComInsideSupport && !walkingActive_;
    c.estimatedSafeWalkSpeedMps = .65 * froudeSpeedScale;
    c.estimatedMaxRunSpeedMps = 1.65 * froudeSpeedScale;
    c.leftArmMaxReachMeters = c.rightArmMaxReachMeters = maximumReachRadiusMeters();
    c.leftArmComfortableReachMeters = c.rightArmComfortableReachMeters = comfortableReachRadiusMeters();
    c.leftArmReachCapability = dogProfile_.foreStrengthScale;
    c.rightArmReachCapability = dogProfile_.foreStrengthScale;
    c.leftSingleLegSupportCapacity = dogProfile_.hindStrengthScale;
    c.rightSingleLegSupportCapacity = dogProfile_.hindStrengthScale;
    c.rightStancePreference = .5;
    c.maxFeasibleStepLengthMeters = .132 * legScale_ * (fbConfig_.stepLengthMeters / .28);
    c.targetReachabilityClass = isTimedOut_ ? agent::ReachabilityClass::GeometricallyUnreachable :
        targetReachableWithoutWalking_ ? agent::ReachabilityClass::ComfortablyReachable :
        agent::ReachabilityClass::ReachableWithPostureAdjustment;
}

void DogQuadrupedScenario::triggerLateralPush(double signY) noexcept {
    triggerCustomPush(lateral*((signY < 0 ? -1 : 1)*fbConfig_.lateralPushForceYNewtons*.38),
                      fbConfig_.lateralPushDurationSeconds);
}
void DogQuadrupedScenario::triggerCustomPush(const Vec3& force, double duration) noexcept {
    if (!math::isFinite(force) || !std::isfinite(duration) || duration <= 0) return;
    pushForceNewtons_ = force;
    pushRemainingSeconds_ = duration;
    lastPushPointWorld_ = bodies_[chest].position;
}
void DogQuadrupedScenario::failWithDiagnostics(const std::string& reason) {
    errorDetail_ = reason;
    hasError_ = true;
    logger_.logNumericalAnomaly("DogQuadrupedScenario","dog",simulationTimeSeconds_,reason);
}

std::optional<DogProfile> DogQuadrupedScenario::makePresetDogProfile(std::string_view presetName) {
    DogProfile p{};
    if (presetName == "StandardDog" || presetName == "AverageSymmetric" ||
        presetName == "DominantRightArm" || presetName == "DominantLeftArm") {
        p.profileName = std::string(presetName);
        p.coatStyle = "shiba";
        if (presetName == "DominantRightArm") p.foreStrengthScale = 1.12;
        return p;
    }
    if (presetName == "LargeDog" || presetName == "LargeSymmetric") {
        p.profileName = std::string(presetName);
        p.coatStyle = "retriever";
        p.trunkLengthScale = 1.32;
        p.trunkWidthScale = 1.26;
        p.chestDepthScale = 1.28;
        p.headScale = 1.28;
        p.headWidthScale = 1.24;
        p.muzzleLengthScale = 1.14;
        p.muzzleWidthScale = 1.06;
        p.tailLengthScale = 1.18;
        p.dropEars = true;
        p.stanceHalfYMeters = .156;
        p.foreUpperLen = .267;
        p.foreLowerLen = .263;
        p.foreMetaLen = .107;
        p.hindUpperLen = .260;
        p.hindLowerLen = .263;
        p.hindMetaLen = .153;
        p.pawHalfX = .035;
        p.pawHalfY = .039;
        p.pawHalfH = .023;
        p.lumbarMassKg = 7.2;
        p.pelvisMassKg = 9.8;
        p.chestMassKg = 11.2;
        p.neckMassKg = 2.4;
        p.headMassKg = 3.5;
        p.tailMassKg = .78;
        p.limbMassScale = 2.15;
        p.coreStrengthScale = 1.06;
        p.foreStrengthScale = 1.08;
        p.hindStrengthScale = 1.12;
        p.agilitySpeedScale = 1.04;
        p.paceScale = .96;
        return p;
    }
    if (presetName == "SmallDog" || presetName == "SmallSymmetric") {
        p.profileName = std::string(presetName);
        p.coatStyle = "toy";
        p.trunkLengthScale = .62;
        p.trunkWidthScale = .66;
        p.chestDepthScale = .68;
        p.headScale = .78;
        p.headWidthScale = .80;
        p.muzzleLengthScale = .78;
        p.muzzleWidthScale = .82;
        p.tailLengthScale = .82;
        p.dropEars = false;
        p.stanceHalfYMeters = .080;
        p.foreUpperLen = .127;
        p.foreLowerLen = .125;
        p.foreMetaLen = .051;
        p.hindUpperLen = .124;
        p.hindLowerLen = .125;
        p.hindMetaLen = .073;
        p.pawHalfX = .019;
        p.pawHalfY = .021;
        p.pawHalfH = .012;
        p.lumbarMassKg = .92;
        p.pelvisMassKg = 1.25;
        p.chestMassKg = 1.42;
        p.neckMassKg = .34;
        p.headMassKg = .56;
        p.tailMassKg = .09;
        p.limbMassScale = .26;
        p.coreStrengthScale = 1.08;
        p.foreStrengthScale = 1.05;
        p.hindStrengthScale = 1.10;
        p.agilitySpeedScale = 1.08;
        p.paceScale = 1.10;
        return p;
    }
    if (presetName == "Dachshund") {
        p.profileName = "Dachshund";
        p.coatStyle = "dachshund";
        p.trunkLengthScale = 1.28;
        p.trunkWidthScale = .86;
        p.chestDepthScale = .94;
        p.headScale = .86;
        p.headWidthScale = .82;
        p.muzzleLengthScale = 1.24;
        p.muzzleWidthScale = .82;
        p.tailLengthScale = .95;
        p.dropEars = true;
        p.stanceHalfYMeters = .096;
        p.foreUpperLen = .112;
        p.foreLowerLen = .110;
        p.foreMetaLen = .046;
        p.hindUpperLen = .110;
        p.hindLowerLen = .110;
        p.hindMetaLen = .076;
        p.pawHalfX = .024;
        p.pawHalfY = .026;
        p.pawHalfH = .013;
        p.lumbarMassKg = 2.05;
        p.pelvisMassKg = 1.95;
        p.chestMassKg = 2.65;
        p.neckMassKg = .62;
        p.headMassKg = .78;
        p.tailMassKg = .20;
        p.limbMassScale = .36;
        p.coreStrengthScale = .95;
        p.foreStrengthScale = 1.04;
        p.hindStrengthScale = 1.02;
        p.agilitySpeedScale = .96;
        p.paceScale = 1.02;
        return p;
    }
    if (presetName == "Bulldog") {
        p.profileName = "Bulldog";
        p.coatStyle = "bulldog";
        p.trunkLengthScale = .92;
        p.trunkWidthScale = 1.44;
        p.chestDepthScale = 1.34;
        p.headScale = 1.22;
        p.headWidthScale = 1.32;
        p.muzzleLengthScale = .45;
        p.muzzleWidthScale = 1.30;
        p.tailLengthScale = .36;
        p.dropEars = false;
        p.stanceHalfYMeters = .174;
        p.foreUpperLen = .152;
        p.foreLowerLen = .149;
        p.foreMetaLen = .061;
        p.hindUpperLen = .154;
        p.hindLowerLen = .154;
        p.hindMetaLen = .088;
        p.pawHalfX = .032;
        p.pawHalfY = .036;
        p.pawHalfH = .017;
        p.lumbarMassKg = 4.10;
        p.pelvisMassKg = 4.20;
        p.chestMassKg = 8.90;
        p.neckMassKg = 2.40;
        p.headMassKg = 2.95;
        p.tailMassKg = .14;
        p.limbMassScale = .98;
        p.coreStrengthScale = .78;
        p.foreStrengthScale = 1.28;
        p.hindStrengthScale = .78;
        p.agilitySpeedScale = .82;
        p.paceScale = .86;
        return p;
    }
    if (presetName == "ExtremelyImpatient") {
        p.profileName = "ExtremelyImpatient";
        p.coatStyle = "shiba";
        p.coreStrengthScale = 1.15;
        p.foreStrengthScale = 1.15;
        p.hindStrengthScale = 1.18;
        p.agilitySpeedScale = 1.18;
        p.paceScale = 1.48;
        return p;
    }
    if (presetName == "ExtremelyLaidBack") {
        p.profileName = "ExtremelyLaidBack";
        p.coatStyle = "retriever";
        p.dropEars = true;
        p.agilitySpeedScale = .76;
        p.paceScale = .56;
        return p;
    }
    if (presetName == "StrongSymmetric") {
        p.profileName = "StrongSymmetric";
        p.coatStyle = "shiba";
        p.trunkWidthScale = 1.10;
        p.chestDepthScale = 1.10;
        p.lumbarMassKg = 4.2;
        p.pelvisMassKg = 5.8;
        p.chestMassKg = 6.5;
        p.limbMassScale = 1.12;
        p.coreStrengthScale = 1.38;
        p.foreStrengthScale = 1.38;
        p.hindStrengthScale = 1.42;
        p.agilitySpeedScale = 1.16;
        p.paceScale = 1.10;
        return p;
    }
    if (presetName == "WeakSymmetric" || presetName == "ElderlyCaution" || presetName == "WeakerLeftLeg") {
        p.profileName = std::string(presetName);
        p.coatStyle = "shiba";
        p.coreStrengthScale = .62;
        p.foreStrengthScale = .64;
        p.hindStrengthScale = .60;
        p.agilitySpeedScale = .78;
        p.paceScale = .72;
        return p;
    }
    return std::nullopt;
}

bool DogQuadrupedScenario::setDogProfile(const DogProfile& profile, std::string& error) {
    auto pos = [](double v, double lo, double hi) { return std::isfinite(v) && v >= lo && v <= hi; };
    if (!pos(profile.trunkLengthScale, .4, 2.0) || !pos(profile.trunkWidthScale, .4, 2.0) ||
        !pos(profile.chestDepthScale, .4, 2.0) || !pos(profile.headScale, .4, 2.0) ||
        !pos(profile.foreUpperLen, .06, .45) || !pos(profile.foreLowerLen, .06, .45) ||
        !pos(profile.hindUpperLen, .06, .45) || !pos(profile.hindLowerLen, .06, .45) ||
        !pos(profile.limbMassScale, .1, 5.0) || !pos(profile.paceScale, .3, 2.2)) {
        error = "DogProfile parameters out of valid physical range";
        return false;
    }
    dogProfile_ = profile;
    // Sync cognitive HumanProfile behavioral metadata so StrategyAndMotionPlanner adapts urgency & running rules
    auto syncedHuman = agent::makeAverageSymmetricProfile(config_);
    if (const auto matchingHuman = agent::makePresetHumanProfile(profile.profileName, config_);
        matchingHuman.has_value()) {
        syncedHuman = *matchingHuman;
    }
    syncedHuman.profileName = profile.profileName;
    syncedHuman.behavior.paceScale = profile.paceScale;
    if (profile.profileName == "ExtremelyLaidBack" || profile.profileName == "WeakSymmetric" ||
        profile.profileName == "ElderlyCaution") {
        syncedHuman.behavior.caution = 0.88;
        syncedHuman.behavior.effortAversion = 0.85;
    }
    profile_ = syncedHuman;
    reset();
    return true;
}

bool DogQuadrupedScenario::setDogProfilePreset(std::string_view presetName, std::string& error) {
    const auto opt = makePresetDogProfile(presetName);
    if (!opt.has_value()) {
        error = "Unknown DogProfile preset: " + std::string(presetName);
        return false;
    }
    return setDogProfile(*opt, error);
}

bool DogQuadrupedScenario::setHumanProfile(const agent::HumanProfile& profile, std::string& error) {
    if (!agent::validateHumanProfile(profile, error)) return false;
    if (const auto presetDog = makePresetDogProfile(profile.profileName); presetDog.has_value()) {
        DogProfile dp = *presetDog;
        dp.paceScale = profile.behavior.paceScale;
        const bool ok = setDogProfile(dp, error);
        profile_ = profile;
        return ok;
    }
    // Generic custom HumanProfile -> derive continuous morphological & strength scales for Dog!
    const auto baseline = agent::makeAverageSymmetricProfile(config_);
    const double hRatio = std::clamp(
        profile.morphology.totalHeightMeters() / std::max(.5, baseline.morphology.totalHeightMeters()), .55, 1.45);
    const double mRatio = std::clamp(
        profile.morphology.totalMassKg() / std::max(10.0, baseline.morphology.totalMassKg()), .25, 2.40);
    using agent::JointId;
    auto torque = [](const agent::HumanProfile& p, JointId j) {
        const auto& s = p.strength.joint(j).flexionExtension;
        return s.enabled ? (s.positiveMaxTorqueNm + s.negativeMaxTorqueNm) * .5 : 0.0;
    };
    auto ratioJ = [&](JointId j) {
        return std::clamp(torque(profile, j) / std::max(1.0, torque(baseline, j)), .35, 1.75);
    };
    DogProfile dp{};
    dp.profileName = profile.profileName;
    dp.coatStyle = hRatio > 1.12 ? "retriever" : (hRatio < .85 ? "toy" : "shiba");
    dp.dropEars = hRatio > 1.12;
    dp.trunkLengthScale = hRatio;
    dp.trunkWidthScale = std::cbrt(mRatio);
    dp.chestDepthScale = std::cbrt(mRatio);
    dp.headScale = std::pow(hRatio, .85);
    dp.headWidthScale = std::pow(hRatio, .85);
    dp.stanceHalfYMeters = .122 * std::sqrt(hRatio * std::cbrt(mRatio));
    dp.foreUpperLen = .205 * hRatio;
    dp.foreLowerLen = .202 * hRatio;
    dp.foreMetaLen = .082 * hRatio;
    dp.hindUpperLen = .200 * hRatio;
    dp.hindLowerLen = .202 * hRatio;
    dp.hindMetaLen = .118 * hRatio;
    dp.pawHalfX = .028 * hRatio;
    dp.pawHalfY = .031 * hRatio;
    dp.pawHalfH = .018 * hRatio;
    dp.lumbarMassKg = 3.8 * mRatio;
    dp.pelvisMassKg = 5.2 * mRatio;
    dp.chestMassKg = 5.7 * mRatio;
    dp.neckMassKg = 1.1 * mRatio;
    dp.headMassKg = 1.7 * mRatio;
    dp.tailMassKg = .35 * mRatio;
    dp.limbMassScale = mRatio;
    dp.coreStrengthScale = ratioJ(JointId::SpineLower);
    dp.foreStrengthScale = ratioJ(JointId::ShoulderRight);
    dp.hindStrengthScale = ratioJ(JointId::HipRight);
    dp.paceScale = profile.behavior.paceScale;
    dp.agilitySpeedScale = std::clamp(.85 + .15 * dp.hindStrengthScale, .68, 1.25);
    dogProfile_ = dp;
    profile_ = profile;
    reset();
    return true;
}
bool DogQuadrupedScenario::updateRuntimeParameters(double headDelay, double chestDelay, double speed,
    double stepLength, double timeout) noexcept {
    auto within = [](double x,double lo,double hi) { return std::isfinite(x) && x >= lo && x <= hi; };
    if (!within(headDelay,0,5) || !within(chestDelay,0,5) || !within(speed,.02,3) ||
        !within(stepLength,.08,.45) || !within(timeout,.5,300)) return false;
    fbConfig_.headDelaySeconds = headDelay;
    fbConfig_.chestDelaySeconds = chestDelay;
    fbConfig_.handApproachSpeedMetersPerSecond = speed;
    fbConfig_.stepLengthMeters = stepLength;
    fbConfig_.reachTimeoutSeconds = timeout;
    return true;
}
double DogQuadrupedScenario::headYawWorldRadians() const noexcept { return yaw(headDirectionWorld_); }
double DogQuadrupedScenario::chestYawWorldRadians() const noexcept { return yaw(chestDirectionWorld_); }
double DogQuadrupedScenario::totalArmLengthMeters() const noexcept {
    return foreUpperLen_ + foreLowerLen_ + foreMetaLen_ + (pawHalfX_ - fetlockForScale(legScale_).x);
}
double DogQuadrupedScenario::comfortableReachRadiusMeters() const noexcept { return totalArmLengthMeters()*fbConfig_.comfortableReachRatio; }
double DogQuadrupedScenario::maximumReachRadiusMeters() const noexcept { return totalArmLengthMeters()*fbConfig_.maximumReachRatio; }
Vec3 DogQuadrupedScenario::rightShoulderPositionWorld() const noexcept {
    return bodies_[chest].worldFromLocal(hipAnchorForMorph(1, dogProfile_.trunkLengthScale, legScale_, stanceHalfY_));
}
Vec3 DogQuadrupedScenario::rightHandTipPositionWorld() const noexcept {
    return bodies_[paw(1)].worldFromLocal(forward * pawHalfX_);
}
double DogQuadrupedScenario::rightHandDistanceToTargetMeters() const noexcept {
    return hasLookTarget_ ? math::length(rightHandTipPositionWorld()-lookTargetWorldMeters_) : 0;
}
double DogQuadrupedScenario::rightHandSpeedMetersPerSecond() const noexcept {
    const auto& b = bodies_[paw(1)];
    return math::length(b.velocityAtWorldOffset(b.orientation.rotate(forward * pawHalfX_)));
}
double DogQuadrupedScenario::pelvisDistanceToStandingTargetMeters() const noexcept {
    return hasStandingTarget_ ? math::length(comState_.projectedFloorPositionMeters-standingTargetFloorMeters_) : 0;
}
double DogQuadrupedScenario::horizontalComSpeedMetersPerSecond() const noexcept {
    return math::length(xy(comState_.velocityMetersPerSecond));
}
double DogQuadrupedScenario::pelvisUpDotZ() const noexcept { return bodies_[pelvis].orientation.rotate(up).z; }
double DogQuadrupedScenario::chestUpDotZ() const noexcept { return bodies_[chest].orientation.rotate(up).z; }
double DogQuadrupedScenario::headUpDotZ() const noexcept { return bodies_[head].orientation.rotate(up).z; }
Vec3 DogQuadrupedScenario::foreElbowPositionWorld(bool rightSide) const noexcept {
    return bodies_[upper(rightSide ? 1 : 0)].worldFromLocal(-1.0 * up * (foreUpperLen_ * .5));
}
Vec3 DogQuadrupedScenario::foreCarpusPositionWorld(bool rightSide) const noexcept {
    return bodies_[upper(rightSide ? 1 : 0) + 1].worldFromLocal(-1.0 * up * (foreLowerLen_ * .5));
}
Vec3 DogQuadrupedScenario::hindStiflePositionWorld(bool rightSide) const noexcept {
    return bodies_[upper(rightSide ? 3 : 2)].worldFromLocal(-1.0 * up * (hindUpperLen_ * .5));
}
Vec3 DogQuadrupedScenario::hindHockPositionWorld(bool rightSide) const noexcept {
    return bodies_[upper(rightSide ? 3 : 2) + 1].worldFromLocal(-1.0 * up * (hindLowerLen_ * .5));
}

BodyPose DogQuadrupedScenario::buildCurrentBodyPose() const {
    BodyPose pose;
    pose.segments.reserve(bodies_.size() + 10);
    for (std::size_t i = 0; i < bodies_.size(); ++i) {
        const auto& b = bodies_[i];
        const auto h = halfExtents_[i];
        const Vec3 axis = i >= 6 && (i-6)%4 != 3 ? up*h.z : forward*h.x;
        BodySegment s{names[i],b.worldFromLocal(-1.0*axis),b.worldFromLocal(axis),h.y};
        s.hasFrame = true;
        s.center = b.position;
        s.axes = {b.orientation.rotate(forward),b.orientation.rotate(lateral),b.orientation.rotate(up)};
        s.halfExtents = h;
        pose.segments.push_back(std::move(s));
    }

    // Compound skull features rigidly attached to bodies_[head] (Muzzle, Nose, Ears, Sclera & Gaze-Tracking Pupils)
    // scaled by breed skull proportions (e.g. Dachshund long snout + drop ears, Bulldog short wide muzzle, Retriever floppy ears)
    const auto& headBody = bodies_[head];
    const double hs = dogProfile_.headScale;
    const double hw = dogProfile_.headWidthScale;
    const double ml = dogProfile_.muzzleLengthScale;
    const double mw = dogProfile_.muzzleWidthScale;
    auto addHeadPart = [&](const char* partName, Vec3 localCenter, Quaternion localRot, Vec3 halfExt) {
        const Quaternion q = (headBody.orientation * localRot).normalized().value_or(headBody.orientation);
        const Vec3 worldCenter = headBody.worldFromLocal(localCenter);
        const Vec3 mainAxis = halfExt.z > halfExt.x ? up * halfExt.z : forward * halfExt.x;
        BodySegment seg{partName, worldCenter - q.rotate(mainAxis), worldCenter + q.rotate(mainAxis), halfExt.y};
        seg.hasFrame = true;
        seg.center = worldCenter;
        seg.axes = {q.rotate(forward), q.rotate(lateral), q.rotate(up)};
        seg.halfExtents = halfExt;
        pose.segments.push_back(std::move(seg));
    };

    const double craniumFrontX = .072 * hs;
    const double muzzleHalfX = .048 * hs * ml;
    const double muzzleCenterX = craniumFrontX + muzzleHalfX * .84;
    const Quaternion snoutRot = attitude(0.0, .05, 0.0);
    addHeadPart("Muzzle", {muzzleCenterX, 0.0, -.024 * hs}, snoutRot, {muzzleHalfX, .038 * hw * mw, .028 * hs});
    addHeadPart("Nose", {muzzleCenterX + muzzleHalfX * 1.01, 0.0, -.004 * hs}, snoutRot, {.012 * hs, .016 * hw * mw, .011 * hs});
    if (dogProfile_.dropEars) {
        // Hound / Retriever floppy drop ears hanging cleanly down along the sides of the skull
        addHeadPart("EarLeft", {-.006 * hs, -.076 * hw, .006 * hs}, attitude(0.0, .12, .22), {.028 * hs, .012 * hw, .052 * hs});
        addHeadPart("EarRight", {-.006 * hs, .076 * hw, .006 * hs}, attitude(0.0, .12, -.22), {.028 * hs, .012 * hw, .052 * hs});
    } else {
        // Pricked / semi-pricked ears (Shiba, Toy, Bulldog)
        addHeadPart("EarLeft", {-.016 * hs, -.054 * hw, .076 * hs}, attitude(0.0, -.22, -.26), {.018 * hs, .022 * hw, .038 * hs});
        addHeadPart("EarRight", {-.016 * hs, .054 * hw, .076 * hs}, attitude(0.0, -.22, .26), {.018 * hs, .022 * hw, .038 * hs});
    }

    addHeadPart("EyeBallLeft", {.070 * hs, -.045 * hw, .024 * hs}, {}, {.008 * hs, .011 * hs, .011 * hs});
    addHeadPart("EyeBallRight", {.070 * hs, .045 * hw, .024 * hs}, {}, {.008 * hs, .011 * hs, .011 * hs});
    addHeadPart("BrowLeft", {.071 * hs, -.042 * hw, .042 * hs}, {}, {.005 * hs, .009 * hw, .0045 * hs});
    addHeadPart("BrowRight", {.071 * hs, .042 * hw, .042 * hs}, {}, {.005 * hs, .009 * hw, .0045 * hs});
    const Vec3 lGazeLocal = headBody.orientation.conjugate().rotate(leftEyeDirectionWorld_);
    const Vec3 rGazeLocal = headBody.orientation.conjugate().rotate(rightEyeDirectionWorld_);
    addHeadPart("EyePupilLeft", {
        .077 * hs,
        -.045 * hw + std::clamp(lGazeLocal.y * .006 * hs, -.004 * hs, .004 * hs),
        .024 * hs + std::clamp(lGazeLocal.z * .006 * hs, -.004 * hs, .004 * hs)}, {}, {.004 * hs, .0045 * hs, .0045 * hs});
    addHeadPart("EyePupilRight", {
        .077 * hs,
        .045 * hw + std::clamp(rGazeLocal.y * .006 * hs, -.004 * hs, .004 * hs),
        .024 * hs + std::clamp(rGazeLocal.z * .006 * hs, -.004 * hs, .004 * hs)}, {}, {.004 * hs, .0045 * hs, .0045 * hs});

    for (std::size_t j = 0; j < joints_.size(); ++j) {
        const auto& cfg = joints_[j].config();
        pose.joints.push_back({cfg.name,bodies_[jointBodyPairs_[j].first].worldFromLocal(cfg.parentAnchorLocalMeters)});
    }
    pose.joints.push_back({"HeadCenter",bodies_[head].position});
    pose.joints.push_back({"EyeLeft",leftEyeOriginWorld_});
    pose.joints.push_back({"EyeRight",rightEyeOriginWorld_});
    pose.joints.push_back({"HandTipRight",rightHandTipPositionWorld()});
    return pose;
}

JsonValue DogQuadrupedScenario::toJson() const {
    JsonArray hull, contact;
    std::size_t nextPaw = 0;
    double drift = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        if (isStepping() && pawIsSwinging_[i]) nextPaw = i;
        if (groundedPaws_[i])
            drift = std::max(drift, math::length(xy(bodies_[paw(i)].position-initialPawPos_[i])));
    }
    for (const auto& p : supportState_.hullVerticesFloorMeters) hull.push_back(vec3ToJson(p));
    for (const auto& contacts : pawContacts_)
        for (const auto& c : contacts)
            if (c.separationMeters <= config_.physics.contactSlopMeters+.008)
                contact.push_back(vec3ToJson(c.worldPosition));
    constexpr double deg = 180/math::kPi;
    return JsonValue(JsonObject{
        {"enabled",JsonValue(enabled())},{"totalMassKg",JsonValue(comState_.totalMassKg)},
        {"centerOfMass",vec3ToJson(comState_.positionMeters)},
        {"centerOfMassVelocity",vec3ToJson(comState_.velocityMetersPerSecond)},
        {"projectedCenterOfMass",vec3ToJson(comState_.projectedFloorPositionMeters)},
        {"supportPolygon",JsonValue(std::move(hull))},{"contactPositions",JsonValue(std::move(contact))},
        {"isComInsideSupport",JsonValue(supportState_.isComInsideSupport)},
        {"stabilityMarginMeters",JsonValue(supportState_.stabilityMarginMeters)},
        {"leftFootNormalForceNewtons",JsonValue(supportState_.leftFootNormalForceNewtons)},
        {"rightFootNormalForceNewtons",JsonValue(supportState_.rightFootNormalForceNewtons)},
        {"leftLoadRatio",JsonValue(supportState_.leftLoadRatio)},{"rightLoadRatio",JsonValue(supportState_.rightLoadRatio)},
        {"leftContactCount",JsonValue(static_cast<std::int64_t>(supportState_.leftContactCount))},
        {"rightContactCount",JsonValue(static_cast<std::int64_t>(supportState_.rightContactCount))},
        {"groundedPawCount",JsonValue(static_cast<std::int64_t>(groundedPawCount_))},
        {"pelvisUpDotZ",JsonValue(pelvisUpDotZ())},{"chestUpDotZ",JsonValue(chestUpDotZ())},{"headUpDotZ",JsonValue(headUpDotZ())},
        {"feetLateralDriftMeters",JsonValue(drift)},
        {"pushActive",JsonValue(pushRemainingSeconds_>0)},{"pushPointWorld",vec3ToJson(lastPushPointWorld_)},
        {"pushForceNewtons",vec3ToJson(pushForceNewtons_)},{"hasLookTarget",JsonValue(hasLookTarget_)},
        {"targetElapsedSeconds",JsonValue(targetElapsedSeconds_)},
        {"leftEyeOriginWorld",vec3ToJson(leftEyeOriginWorld_)},{"rightEyeOriginWorld",vec3ToJson(rightEyeOriginWorld_)},
        {"headOriginWorld",vec3ToJson(bodies_[head].position)},{"chestOriginWorld",vec3ToJson(bodies_[chest].position)},
        {"leftEyeDirectionWorld",vec3ToJson(leftEyeDirectionWorld_)},{"rightEyeDirectionWorld",vec3ToJson(rightEyeDirectionWorld_)},
        {"eyeDirectionWorld",vec3ToJson(eyeDirectionWorld_)},{"headDirectionWorld",vec3ToJson(headDirectionWorld_)},
        {"chestDirectionWorld",vec3ToJson(chestDirectionWorld_)},{"leftEyeYawInHeadDegrees",JsonValue(leftEyeYawInHeadRad_*deg)},
        {"rightEyeYawInHeadDegrees",JsonValue(rightEyeYawInHeadRad_*deg)},{"pelvisYawWorldDegrees",JsonValue(bodyYawRad_*deg)},
        {"pelvisActualYawWorldDegrees",JsonValue(yaw(bodies_[pelvis].orientation.rotate(forward))*deg)},
        {"headYawWorldDegrees",JsonValue(headYawWorldRadians()*deg)},{"chestYawWorldDegrees",JsonValue(chestYawWorldRadians()*deg)},
        {"rightShoulderWorld",vec3ToJson(rightShoulderPositionWorld())},{"rightHandTipWorld",vec3ToJson(rightHandTipPositionWorld())},
        {"handControlTargetWorld",vec3ToJson(handControlTargetWorld_)},{"comfortableReachRadiusMeters",JsonValue(comfortableReachRadiusMeters())},
        {"maximumReachRadiusMeters",JsonValue(maximumReachRadiusMeters())},
        {"targetReachableWithoutWalking",JsonValue(targetReachableWithoutWalking_)},
        {"rightHandDistanceMeters",JsonValue(rightHandDistanceToTargetMeters())},
        {"rightHandSpeedMetersPerSecond",JsonValue(rightHandSpeedMetersPerSecond())},
        {"rightPalmAngleErrorDegrees",JsonValue(rightPalmAngleErrorRad_*deg)},
        {"crouchDepthMeters",JsonValue(crouchDepthMeters_)},{"rearUpPitchRadians",JsonValue(rearUpPitchRad_)},
        {"playBowAlpha",JsonValue(playBowAlpha_)},{"sitAlpha",JsonValue(sitAlpha_)},
        {"spineLateralBendDegrees",JsonValue(spineBendYawRad_*deg)},{"bankRollDegrees",JsonValue(bankRollRad_*deg)},
        {"headTiltRollDegrees",JsonValue(headTiltRollRad_*deg)},
        {"shiftingWeight",JsonValue(hasLookTarget_ && threePawShiftAlpha_>0 && !wasReachingFrontPaw_)},
        {"isHoldingTarget",JsonValue(isHoldingTarget_)},{"isStepping",JsonValue(isStepping())},
        {"stepSubPhase",JsonValue(std::string(stepSubPhaseToString(stepSubPhase_)))},
        {"swingRightFoot",JsonValue(nextPaw%2 != 0)},
        {"nextFootTargetWorld",vec3ToJson(nextPawTargetWorld_[nextPaw])},
        {"nextFootTargetYawRadians",JsonValue(stepYawEnd_)},
        {"leftFootPositionWorld",vec3ToJson(bodies_[paw(2)].position)},
        {"rightFootPositionWorld",vec3ToJson(bodies_[paw(3)].position)},
        {"hasStandingTarget",JsonValue(hasStandingTarget_)},{"standingTargetWorld",vec3ToJson(standingTargetFloorMeters_)},
        {"pelvisDistanceToStandingTargetMeters",JsonValue(pelvisDistanceToStandingTargetMeters())},
        {"horizontalComSpeedMetersPerSecond",JsonValue(horizontalComSpeedMetersPerSecond())},
        {"locomotionGait",JsonValue(std::string(locomotionGaitToString(activeGait_)))},
        {"inFlightPhase",JsonValue(inFlightPhase_)},{"desiredLocomotionSpeedMps",JsonValue(desiredLocomotionSpeedMps_)},
        {"walkingActive",JsonValue(walkingActive_)},{"deceleratingWalk",JsonValue(deceleratingWalk_)},
        {"stabilizingAfterWalk",JsonValue(stabilizingAfterWalk_)},{"walkCompletedAndStable",JsonValue(walkCompletedAndStable_)},
        {"stabilizeHoldElapsedSeconds",JsonValue(stabilizeHoldElapsedSeconds_)},{"isTimedOut",JsonValue(isTimedOut_)},
        {"timeoutReason",JsonValue(timeoutReason_)},{"headDelaySeconds",JsonValue(fbConfig_.headDelaySeconds)},
        {"chestDelaySeconds",JsonValue(fbConfig_.chestDelaySeconds)},
        {"handApproachSpeedMetersPerSecond",JsonValue(fbConfig_.handApproachSpeedMetersPerSecond)},
        {"stepLengthMeters",JsonValue(fbConfig_.stepLengthMeters)},{"reachTimeoutSeconds",JsonValue(fbConfig_.reachTimeoutSeconds)},
        {"profileName",JsonValue(dogProfile_.profileName)},
        {"coatStyle",JsonValue(dogProfile_.coatStyle)},
        {"shoulderHeightMeters",JsonValue(shoulderHeightMeters())},
        {"bodyLengthMeters",JsonValue(bodyLengthMeters())},
        {"maxReachHeightMeters",JsonValue(maxReachHeightMeters())},
        {"leftArmLengthMeters",JsonValue(totalArmLengthMeters())},
        {"rightArmLengthMeters",JsonValue(totalArmLengthMeters())},
        {"maxJointSaturationRatio",JsonValue(capabilityFeedback_.maxJointSaturationRatio)},
        {"meanJointSaturationRatio",JsonValue(capabilityFeedback_.meanJointSaturationRatio)},
        {"saturatedJointCount",JsonValue(static_cast<std::int64_t>(capabilityFeedback_.saturatedJointCount))},
        {"anyJointStrengthLimited",JsonValue(capabilityFeedback_.anyJointStrengthLimited)},
        {"estimatedSafeWalkSpeedMps",JsonValue(capabilityFeedback_.estimatedSafeWalkSpeedMps)},
        {"leftArmReachCapability",JsonValue(capabilityFeedback_.leftArmReachCapability)},
        {"rightArmReachCapability",JsonValue(capabilityFeedback_.rightArmReachCapability)},
        {"leftSingleLegSupportCapacity",JsonValue(capabilityFeedback_.leftSingleLegSupportCapacity)},
        {"rightSingleLegSupportCapacity",JsonValue(capabilityFeedback_.rightSingleLegSupportCapacity)},
        {"rightStancePreference",JsonValue(capabilityFeedback_.rightStancePreference)},
        {"maxFeasibleStepLengthMeters",JsonValue(capabilityFeedback_.maxFeasibleStepLengthMeters)},
        {"targetReachabilityClass",JsonValue(std::string(agent::reachabilityClassToString(capabilityFeedback_.targetReachabilityClass)))},
        {"hasError",JsonValue(hasError_)},{"errorDetail",JsonValue(errorDetail_)}
    });
}
} // namespace human_sim
