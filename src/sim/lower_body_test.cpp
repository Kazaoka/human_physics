#include "sim/lower_body_test.hpp"
#include "math/numeric.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace human_sim {

namespace {

using math::Quaternion;
using math::Vec3;

constexpr std::size_t kPelvisIdx = 0;
constexpr std::size_t kUpperLegLeftIdx = 1;
constexpr std::size_t kLowerLegLeftIdx = 2;
constexpr std::size_t kFootLeftIdx = 3;
constexpr std::size_t kUpperLegRightIdx = 4;
constexpr std::size_t kLowerLegRightIdx = 5;
constexpr std::size_t kFootRightIdx = 6;

physics::FloorContactParams makeContactParams(const PhysicsConfig& physics) {
    physics::FloorContactParams params;
    params.restitution = physics.restitution;
    params.restitutionThresholdMetersPerSecond = physics.restitutionThresholdMetersPerSecond;
    params.friction = physics.friction;
    params.contactDistanceMeters = physics.contactDistanceMeters;
    params.contactSlopMeters = physics.contactSlopMeters;
    params.positionCorrectionBaumgarte = physics.positionCorrectionBaumgarte;
    params.solverIterations = 2;
    return params;
}

physics::RevoluteJointConfig makeHipConfig(
    const LowerBodyTestConfig& lb,
    const char* name,
    double yOffsetMeters) {
    physics::RevoluteJointConfig cfg;
    cfg.name = name;
    cfg.parentAnchorLocalMeters = Vec3{0.0, yOffsetMeters, -lb.pelvisSizeZMeters * 0.5};
    cfg.childAnchorLocalMeters = Vec3{0.0, 0.0, lb.upperLegLengthMeters * 0.5};
    cfg.axisLocal = Vec3{0.0, 1.0, 0.0};
    cfg.minAngleRadians = lb.hipMinAngleRadians;
    cfg.maxAngleRadians = lb.hipMaxAngleRadians;
    cfg.maxTorqueNm = lb.hipMaxTorqueNm;
    cfg.maxAngularSpeedRadiansPerSecond = lb.hipMaxAngularSpeedRadiansPerSecond;
    cfg.stiffnessKp = lb.hipStiffnessKp;
    cfg.dampingKd = lb.hipDampingKd;
    cfg.targetAngleRadians = 0.0;
    cfg.motorEnabled = true;
    cfg.limitsEnabled = true;
    return cfg;
}

physics::RevoluteJointConfig makeKneeConfig(
    const LowerBodyTestConfig& lb,
    const char* name) {
    physics::RevoluteJointConfig cfg;
    cfg.name = name;
    cfg.parentAnchorLocalMeters = Vec3{0.0, 0.0, -lb.upperLegLengthMeters * 0.5};
    cfg.childAnchorLocalMeters = Vec3{0.0, 0.0, lb.lowerLegLengthMeters * 0.5};
    cfg.axisLocal = Vec3{0.0, 1.0, 0.0};
    cfg.minAngleRadians = lb.kneeMinAngleRadians;
    cfg.maxAngleRadians = lb.kneeMaxAngleRadians;
    cfg.maxTorqueNm = lb.kneeMaxTorqueNm;
    cfg.maxAngularSpeedRadiansPerSecond = lb.kneeMaxAngularSpeedRadiansPerSecond;
    cfg.stiffnessKp = lb.kneeStiffnessKp;
    cfg.dampingKd = lb.kneeDampingKd;
    cfg.targetAngleRadians = 0.0;
    cfg.motorEnabled = true;
    cfg.limitsEnabled = true;
    return cfg;
}

physics::RevoluteJointConfig makeAnkleConfig(
    const LowerBodyTestConfig& lb,
    const char* name) {
    const double ankleLocalXOnFoot = (lb.footBackMeters - lb.footFrontMeters) * 0.5;
    physics::RevoluteJointConfig cfg;
    cfg.name = name;
    cfg.parentAnchorLocalMeters = Vec3{0.0, 0.0, -lb.lowerLegLengthMeters * 0.5};
    cfg.childAnchorLocalMeters = Vec3{ankleLocalXOnFoot, 0.0, lb.footHalfThicknessMeters};
    cfg.axisLocal = Vec3{0.0, 1.0, 0.0};
    cfg.minAngleRadians = lb.ankleMinAngleRadians;
    cfg.maxAngleRadians = lb.ankleMaxAngleRadians;
    cfg.maxTorqueNm = lb.ankleMaxTorqueNm;
    cfg.maxAngularSpeedRadiansPerSecond = lb.ankleMaxAngularSpeedRadiansPerSecond;
    cfg.stiffnessKp = lb.ankleStiffnessKp;
    cfg.dampingKd = lb.ankleDampingKd;
    cfg.targetAngleRadians = lb.defaultPlantarPressRadians;
    cfg.motorEnabled = true;
    cfg.limitsEnabled = true;
    return cfg;
}

std::vector<Vec3> makeFootLocalCorners(const LowerBodyTestConfig& lb) {
    const double hx = (lb.footBackMeters + lb.footFrontMeters) * 0.5;
    const double hy = lb.footHalfWidthMeters;
    const double hz = lb.footHalfThicknessMeters;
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

std::string_view modeToString(LowerBodyMode mode) noexcept {
    switch (mode) {
        case LowerBodyMode::SymmetricStance:
            return "SymmetricStance";
        case LowerBodyMode::ShiftLeft:
            return "ShiftLeft";
        case LowerBodyMode::ShiftRight:
            return "ShiftRight";
        case LowerBodyMode::LiftRightLeg:
            return "LiftRightLeg";
    }
    return "Unknown";
}

} // namespace

LowerBodyScenario::LowerBodyScenario(const SimulatorConfig& config, Logger& logger)
    : config_(config),
      logger_(logger),
      lbConfig_(config.lowerBodyTest),
      hipLeft_(makeHipConfig(config.lowerBodyTest, "LB_HipLeft", -config.lowerBodyTest.hipWidthMeters * 0.5)),
      kneeLeft_(makeKneeConfig(config.lowerBodyTest, "LB_KneeLeft")),
      ankleLeft_(makeAnkleConfig(config.lowerBodyTest, "LB_AnkleLeft")),
      hipRight_(makeHipConfig(config.lowerBodyTest, "LB_HipRight", config.lowerBodyTest.hipWidthMeters * 0.5)),
      kneeRight_(makeKneeConfig(config.lowerBodyTest, "LB_KneeRight")),
      ankleRight_(makeAnkleConfig(config.lowerBodyTest, "LB_AnkleRight")),
      floorSolver_(makeContactParams(config.physics)),
      footLocalCorners_(makeFootLocalCorners(config.lowerBodyTest)) {
    reset();
}

void LowerBodyScenario::reset() {
    simulationTimeSeconds_ = 0.0;
    hasError_ = false;
    errorDetail_.clear();
    leftFootContacts_.clear();
    rightFootContacts_.clear();

    applyModeTargets();

    const double halfHipWidth = lbConfig_.hipWidthMeters * 0.5;
    const Vec3 hipCenterWorld{
        lbConfig_.pelvisXMeters,
        lbConfig_.pelvisYMeters,
        lbConfig_.pelvisZMeters};

    // Pelvis Body: holds massKg for COM calculation, while inverseMass = 0 keeps the pelvis mount
    // at hipZMeters - 3 mm so both straight legs rest flat on the floor with all 4 corners per foot.
    physics::RigidBody pelvis{};
    pelvis.position = hipCenterWorld + Vec3{0.0, 0.0, lbConfig_.pelvisSizeZMeters * 0.5 - 0.003};
    pelvis.orientation = Quaternion::identity();
    pelvis.mass = lbConfig_.pelvisMassKg;
    pelvis.inverseMass = 0.0;
    bodies_[kPelvisIdx] = pelvis;

    const double limbDiameter = lbConfig_.limbHalfThicknessMeters * 2.0;
    const double footLengthX = lbConfig_.footBackMeters + lbConfig_.footFrontMeters;
    const double ankleLocalXOnFoot = (lbConfig_.footBackMeters - lbConfig_.footFrontMeters) * 0.5;

    auto initLegBodies = [&](double yOffset, std::size_t upperIdx, std::size_t lowerIdx, std::size_t footIdx) {
        const Vec3 hipPos = Vec3{
            lbConfig_.pelvisXMeters,
            lbConfig_.pelvisYMeters + yOffset,
            lbConfig_.pelvisZMeters};
        const Vec3 upperCenter = hipPos - Vec3{0.0, 0.0, lbConfig_.upperLegLengthMeters * 0.5};
        const Vec3 kneePos = hipPos - Vec3{0.0, 0.0, lbConfig_.upperLegLengthMeters};
        const Vec3 lowerCenter = kneePos - Vec3{0.0, 0.0, lbConfig_.lowerLegLengthMeters * 0.5};
        const Vec3 anklePos = kneePos - Vec3{0.0, 0.0, lbConfig_.lowerLegLengthMeters};
        const Vec3 footCenter =
            anklePos - Vec3{ankleLocalXOnFoot, 0.0, lbConfig_.footHalfThicknessMeters};

        const auto u = physics::makeBoxRigidBody(
            Vec3{limbDiameter, limbDiameter, lbConfig_.upperLegLengthMeters},
            lbConfig_.upperLegMassKg,
            upperCenter,
            Quaternion::identity());
        const auto l = physics::makeBoxRigidBody(
            Vec3{limbDiameter, limbDiameter, lbConfig_.lowerLegLengthMeters},
            lbConfig_.lowerLegMassKg,
            lowerCenter,
            Quaternion::identity());
        const auto f = physics::makeBoxRigidBody(
            Vec3{footLengthX, lbConfig_.footHalfWidthMeters * 2.0, lbConfig_.footHalfThicknessMeters * 2.0},
            lbConfig_.footMassKg,
            footCenter,
            Quaternion::identity());
        if (!u.has_value() || !l.has_value() || !f.has_value()) {
            hasError_ = true;
            errorDetail_ = "Failed to initialize leg RigidBodies in LowerBodyScenario";
            return;
        }
        bodies_[upperIdx] = *u;
        bodies_[lowerIdx] = *l;
        bodies_[footIdx] = *f;
    };

    initLegBodies(-halfHipWidth, kUpperLegLeftIdx, kLowerLegLeftIdx, kFootLeftIdx);
    initLegBodies(halfHipWidth, kUpperLegRightIdx, kLowerLegRightIdx, kFootRightIdx);

    hipLeft_ = physics::RevoluteJoint(makeHipConfig(lbConfig_, "LB_HipLeft", -halfHipWidth));
    kneeLeft_ = physics::RevoluteJoint(makeKneeConfig(lbConfig_, "LB_KneeLeft"));
    ankleLeft_ = physics::RevoluteJoint(makeAnkleConfig(lbConfig_, "LB_AnkleLeft"));
    hipRight_ = physics::RevoluteJoint(makeHipConfig(lbConfig_, "LB_HipRight", halfHipWidth));
    kneeRight_ = physics::RevoluteJoint(makeKneeConfig(lbConfig_, "LB_KneeRight"));
    ankleRight_ = physics::RevoluteJoint(makeAnkleConfig(lbConfig_, "LB_AnkleRight"));

    applyModeTargets();
    refreshBalanceMetrics();
}

void LowerBodyScenario::setMode(LowerBodyMode mode) noexcept {
    mode_ = mode;
    reset();
}

void LowerBodyScenario::applyModeTargets() noexcept {
    constexpr double kDegToRad = math::kPi / 180.0;
    const double basePress = lbConfig_.defaultPlantarPressRadians;

    switch (mode_) {
        case LowerBodyMode::SymmetricStance:
            targetPelvisShiftXMeters_ = 0.0;
            targetPelvisShiftYMeters_ = 0.0;
            hipLeft_.setTargetAngleRadians(0.0);
            kneeLeft_.setTargetAngleRadians(0.0);
            ankleLeft_.setTargetAngleRadians(0.0);
            hipRight_.setTargetAngleRadians(0.0);
            kneeRight_.setTargetAngleRadians(0.0);
            ankleRight_.setTargetAngleRadians(0.0);
            break;

        case LowerBodyMode::ShiftLeft:
            // Shift pelvis toward left foot (-Y = -0.18 m), press with left leg and slightly
            // flex right knee so most floor load transfers to the left foot.
            targetPelvisShiftXMeters_ = 0.0;
            targetPelvisShiftYMeters_ = -0.18;
            hipLeft_.setTargetAngleRadians(0.0);
            kneeLeft_.setTargetAngleRadians(0.0);
            ankleLeft_.setTargetAngleRadians(basePress * 0.5);
            hipRight_.setTargetAngleRadians(-6.0 * kDegToRad);
            kneeRight_.setTargetAngleRadians(12.0 * kDegToRad);
            ankleRight_.setTargetAngleRadians(-6.0 * kDegToRad);
            break;

        case LowerBodyMode::ShiftRight:
            // Shift pelvis toward right foot (+Y = +0.18 m), press with right leg and slightly
            // flex left knee so most floor load transfers to the right foot.
            targetPelvisShiftXMeters_ = 0.0;
            targetPelvisShiftYMeters_ = 0.18;
            hipLeft_.setTargetAngleRadians(-6.0 * kDegToRad);
            kneeLeft_.setTargetAngleRadians(12.0 * kDegToRad);
            ankleLeft_.setTargetAngleRadians(-6.0 * kDegToRad);
            hipRight_.setTargetAngleRadians(0.0);
            kneeRight_.setTargetAngleRadians(0.0);
            ankleRight_.setTargetAngleRadians(basePress * 0.5);
            break;

        case LowerBodyMode::LiftRightLeg:
            // Shift pelvis COM over left foot center (X += +0.02 m, Y = -0.29 m -> total COM Y ~ -0.095 m)
            // while keeping left foot flat on the floor and lifting the right leg into the air.
            targetPelvisShiftXMeters_ = 0.02;
            targetPelvisShiftYMeters_ = -0.29;
            hipLeft_.setTargetAngleRadians(0.0);
            kneeLeft_.setTargetAngleRadians(0.0);
            ankleLeft_.setTargetAngleRadians(0.0);
            hipRight_.setTargetAngleRadians(-25.0 * kDegToRad);
            kneeRight_.setTargetAngleRadians(50.0 * kDegToRad);
            ankleRight_.setTargetAngleRadians(-15.0 * kDegToRad);
            break;
    }
}

void LowerBodyScenario::step(double dtSeconds) {
    if (!lbConfig_.enabled || hasError_) {
        return;
    }

    simulationTimeSeconds_ += dtSeconds;

    // Update Pelvis center of mass position for lateral weight shift while keeping hip anchors fixed
    {
        physics::RigidBody& pelvis = bodies_[kPelvisIdx];
        const double desiredX = lbConfig_.pelvisXMeters + targetPelvisShiftXMeters_;
        const double desiredY = lbConfig_.pelvisYMeters + targetPelvisShiftYMeters_;
        const double vx = std::clamp((desiredX - pelvis.position.x) * 8.0, -0.45, 0.45);
        const double vy = std::clamp((desiredY - pelvis.position.y) * 8.0, -0.45, 0.45);
        pelvis.position.x += vx * dtSeconds;
        pelvis.position.y += vy * dtSeconds;
        pelvis.position.z = lbConfig_.pelvisZMeters + lbConfig_.pelvisSizeZMeters * 0.5 - 0.003;
        pelvis.linearVelocity = Vec3{};
        pelvis.angularVelocity = Vec3{};
    }

    // Keep hip anchors at their geometric hip sockets so lateral pelvis COM shift
    // does not yank the stance foot sideways off the floor in Phase 2F.
    const double halfHipWidth = lbConfig_.hipWidthMeters * 0.5;
    const double pelvisShiftY = bodies_[kPelvisIdx].position.y - lbConfig_.pelvisYMeters;
    const double pelvisShiftX = bodies_[kPelvisIdx].position.x - lbConfig_.pelvisXMeters;
    hipLeft_.setParentAnchorLocalMeters(
        Vec3{-pelvisShiftX, -halfHipWidth - pelvisShiftY, -lbConfig_.pelvisSizeZMeters * 0.5});
    hipRight_.setParentAnchorLocalMeters(
        Vec3{-pelvisShiftX, halfHipWidth - pelvisShiftY, -lbConfig_.pelvisSizeZMeters * 0.5});

    for (auto& body : bodies_) {
        body.clearAccumulators();
    }

    const double g = config_.physics.gravityZMetersPerSecondSquared;
    for (std::size_t i = 1; i < bodies_.size(); ++i) {
        bodies_[i].applyCentralForce(Vec3{0.0, 0.0, g * bodies_[i].mass});
        bodies_[i].integrateVelocities(dtSeconds);
    }

    std::vector<double> leftNormalImpulseSum(footLocalCorners_.size(), 0.0);
    std::vector<double> rightNormalImpulseSum(footLocalCorners_.size(), 0.0);

    hipLeft_.prepareVelocityConstraints(bodies_[kPelvisIdx], bodies_[kUpperLegLeftIdx], dtSeconds);
    kneeLeft_.prepareVelocityConstraints(bodies_[kUpperLegLeftIdx], bodies_[kLowerLegLeftIdx], dtSeconds);
    ankleLeft_.prepareVelocityConstraints(bodies_[kLowerLegLeftIdx], bodies_[kFootLeftIdx], dtSeconds);
    hipRight_.prepareVelocityConstraints(bodies_[kPelvisIdx], bodies_[kUpperLegRightIdx], dtSeconds);
    kneeRight_.prepareVelocityConstraints(bodies_[kUpperLegRightIdx], bodies_[kLowerLegRightIdx], dtSeconds);
    ankleRight_.prepareVelocityConstraints(bodies_[kLowerLegRightIdx], bodies_[kFootRightIdx], dtSeconds);

    const int iterations = std::max(15, config_.physics.solverIterations);
    for (int iter = 0; iter < iterations; ++iter) {
        leftFootContacts_ = floorSolver_.solve(bodies_[kFootLeftIdx], footLocalCorners_, dtSeconds);
        rightFootContacts_ = floorSolver_.solve(bodies_[kFootRightIdx], footLocalCorners_, dtSeconds);
        for (std::size_t k = 0; k < leftFootContacts_.size() && k < leftNormalImpulseSum.size(); ++k) {
            leftNormalImpulseSum[k] += leftFootContacts_[k].normalImpulseNs;
        }
        for (std::size_t k = 0; k < rightFootContacts_.size() && k < rightNormalImpulseSum.size(); ++k) {
            rightNormalImpulseSum[k] += rightFootContacts_[k].normalImpulseNs;
        }

        ankleLeft_.solveVelocityConstraints(bodies_[kLowerLegLeftIdx], bodies_[kFootLeftIdx], dtSeconds);
        kneeLeft_.solveVelocityConstraints(bodies_[kUpperLegLeftIdx], bodies_[kLowerLegLeftIdx], dtSeconds);
        hipLeft_.solveVelocityConstraints(bodies_[kPelvisIdx], bodies_[kUpperLegLeftIdx], dtSeconds);

        ankleRight_.solveVelocityConstraints(bodies_[kLowerLegRightIdx], bodies_[kFootRightIdx], dtSeconds);
        kneeRight_.solveVelocityConstraints(bodies_[kUpperLegRightIdx], bodies_[kLowerLegRightIdx], dtSeconds);
        hipRight_.solveVelocityConstraints(bodies_[kPelvisIdx], bodies_[kUpperLegRightIdx], dtSeconds);
    }

    const double invDt = 1.0 / dtSeconds;
    for (std::size_t k = 0; k < leftFootContacts_.size() && k < leftNormalImpulseSum.size(); ++k) {
        leftFootContacts_[k].normalImpulseNs = leftNormalImpulseSum[k];
        leftFootContacts_[k].normalForceNewtons = leftNormalImpulseSum[k] * invDt;
    }
    for (std::size_t k = 0; k < rightFootContacts_.size() && k < rightNormalImpulseSum.size(); ++k) {
        rightFootContacts_[k].normalImpulseNs = rightNormalImpulseSum[k];
        rightFootContacts_[k].normalForceNewtons = rightNormalImpulseSum[k] * invDt;
    }

    for (std::size_t i = 1; i < bodies_.size(); ++i) {
        if (!bodies_[i].integratePositions(dtSeconds)) {
            failWithDiagnostics("Quaternion normalization failed in LowerBodyScenario");
            return;
        }
        if (!bodies_[i].isFiniteState() ||
            math::length(bodies_[i].linearVelocity) > config_.physics.maxSpeedMetersPerSecond ||
            math::length(bodies_[i].angularVelocity) > config_.physics.maxAngularSpeedRadiansPerSecond) {
            failWithDiagnostics("Segment state out of bounds in LowerBodyScenario");
            return;
        }
    }

    hipLeft_.updateKinematics(bodies_[kPelvisIdx], bodies_[kUpperLegLeftIdx]);
    kneeLeft_.updateKinematics(bodies_[kUpperLegLeftIdx], bodies_[kLowerLegLeftIdx]);
    ankleLeft_.updateKinematics(bodies_[kLowerLegLeftIdx], bodies_[kFootLeftIdx]);
    hipRight_.updateKinematics(bodies_[kPelvisIdx], bodies_[kUpperLegRightIdx]);
    kneeRight_.updateKinematics(bodies_[kUpperLegRightIdx], bodies_[kLowerLegRightIdx]);
    ankleRight_.updateKinematics(bodies_[kLowerLegRightIdx], bodies_[kFootRightIdx]);

    refreshBalanceMetrics();
}

void LowerBodyScenario::refreshBalanceMetrics() noexcept {
    comState_ = physics::computeCenterOfMass(bodies_);
    supportState_ = physics::computeSupportPolygonAndLoads(
        comState_.projectedFloorPositionMeters,
        leftFootContacts_,
        rightFootContacts_,
        config_.physics.contactSlopMeters);
}

void LowerBodyScenario::failWithDiagnostics(const std::string& reason) {
    errorDetail_ = reason;
    hasError_ = true;
    logger_.logNumericalAnomaly("LowerBodyScenario", "lowerBody", simulationTimeSeconds_, errorDetail_);
}

JsonValue LowerBodyScenario::toJson() const {
    const double halfPelvisY = (lbConfig_.hipWidthMeters + 0.08) * 0.5;
    const double footHalfLenX = (lbConfig_.footBackMeters + lbConfig_.footFrontMeters) * 0.5;

    JsonArray segments;
    auto pushSeg = [&](const char* name, const Vec3& s, const Vec3& e, double h) {
        JsonObject seg;
        seg["name"] = JsonValue(name);
        seg["start"] = vec3ToJson(s);
        seg["end"] = vec3ToJson(e);
        seg["halfThicknessMeters"] = JsonValue(h);
        segments.push_back(JsonValue(std::move(seg)));
    };

    pushSeg(
        "LB_Pelvis",
        bodies_[kPelvisIdx].worldFromLocal(Vec3{0.0, -halfPelvisY, 0.0}),
        bodies_[kPelvisIdx].worldFromLocal(Vec3{0.0, halfPelvisY, 0.0}),
        lbConfig_.pelvisSizeZMeters * 0.5);

    auto pushLegSegs = [&](const char* side, std::size_t uIdx, std::size_t lIdx, std::size_t fIdx) {
        const std::string sideStr(side);
        pushSeg(
            ("LB_UpperLeg" + sideStr).c_str(),
            bodies_[uIdx].worldFromLocal(Vec3{0.0, 0.0, lbConfig_.upperLegLengthMeters * 0.5}),
            bodies_[uIdx].worldFromLocal(Vec3{0.0, 0.0, -lbConfig_.upperLegLengthMeters * 0.5}),
            lbConfig_.limbHalfThicknessMeters);
        pushSeg(
            ("LB_LowerLeg" + sideStr).c_str(),
            bodies_[lIdx].worldFromLocal(Vec3{0.0, 0.0, lbConfig_.lowerLegLengthMeters * 0.5}),
            bodies_[lIdx].worldFromLocal(Vec3{0.0, 0.0, -lbConfig_.lowerLegLengthMeters * 0.5}),
            lbConfig_.limbHalfThicknessMeters);
        pushSeg(
            ("LB_Foot" + sideStr).c_str(),
            bodies_[fIdx].worldFromLocal(Vec3{-footHalfLenX, 0.0, 0.0}),
            bodies_[fIdx].worldFromLocal(Vec3{footHalfLenX, 0.0, 0.0}),
            lbConfig_.footHalfThicknessMeters);
    };

    pushLegSegs("Left", kUpperLegLeftIdx, kLowerLegLeftIdx, kFootLeftIdx);
    pushLegSegs("Right", kUpperLegRightIdx, kLowerLegRightIdx, kFootRightIdx);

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
    obj["enabled"] = JsonValue(lbConfig_.enabled);
    obj["mode"] = JsonValue(std::string(modeToString(mode_)));
    obj["segments"] = JsonValue(std::move(segments));
    obj["totalMassKg"] = JsonValue(comState_.totalMassKg);
    obj["centerOfMass"] = vec3ToJson(comState_.positionMeters);
    obj["centerOfMassVelocity"] = vec3ToJson(comState_.velocityMetersPerSecond);
    obj["projectedCenterOfMass"] = vec3ToJson(comState_.projectedFloorPositionMeters);
    obj["supportPolygon"] = JsonValue(std::move(supportHullJson));
    obj["contactPositions"] = JsonValue(std::move(contactPointsJson));
    obj["hasSupport"] = JsonValue(supportState_.hasSupport);
    obj["isComInsideSupport"] = JsonValue(supportState_.isComInsideSupport);
    obj["stabilityMarginMeters"] = JsonValue(supportState_.stabilityMarginMeters);
    obj["leftFootNormalForceNewtons"] = JsonValue(supportState_.leftFootNormalForceNewtons);
    obj["rightFootNormalForceNewtons"] = JsonValue(supportState_.rightFootNormalForceNewtons);
    obj["leftLoadRatio"] = JsonValue(supportState_.leftLoadRatio);
    obj["rightLoadRatio"] = JsonValue(supportState_.rightLoadRatio);
    obj["leftContactCount"] = JsonValue(supportState_.leftContactCount);
    obj["rightContactCount"] = JsonValue(supportState_.rightContactCount);
    obj["hasError"] = JsonValue(hasError_);
    obj["errorDetail"] = JsonValue(errorDetail_);
    return JsonValue(std::move(obj));
}

} // namespace human_sim
