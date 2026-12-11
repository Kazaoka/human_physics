#include "sim/single_leg_test.hpp"
#include "math/numeric.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace human_sim {

namespace {

using math::Quaternion;
using math::Vec3;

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

physics::RevoluteJointConfig makeHipConfig(const SingleLegTestConfig& leg) {
    physics::RevoluteJointConfig cfg;
    cfg.name = "HipRight";
    cfg.parentAnchorLocalMeters = Vec3{0.0, 0.0, -leg.pelvisSizeZMeters * 0.5};
    cfg.childAnchorLocalMeters = Vec3{0.0, 0.0, leg.upperLegLengthMeters * 0.5};
    cfg.axisLocal = Vec3{0.0, 1.0, 0.0};
    cfg.minAngleRadians = leg.hipMinAngleRadians;
    cfg.maxAngleRadians = leg.hipMaxAngleRadians;
    cfg.maxTorqueNm = leg.hipMaxTorqueNm;
    cfg.maxAngularSpeedRadiansPerSecond = leg.hipMaxAngularSpeedRadiansPerSecond;
    cfg.stiffnessKp = leg.hipStiffnessKp;
    cfg.dampingKd = leg.hipDampingKd;
    cfg.targetAngleRadians = leg.hipTargetAngleRadians;
    cfg.motorEnabled = true;
    cfg.limitsEnabled = true;
    return cfg;
}

physics::RevoluteJointConfig makeKneeConfig(const SingleLegTestConfig& leg) {
    physics::RevoluteJointConfig cfg;
    cfg.name = "KneeRight";
    cfg.parentAnchorLocalMeters = Vec3{0.0, 0.0, -leg.upperLegLengthMeters * 0.5};
    cfg.childAnchorLocalMeters = Vec3{0.0, 0.0, leg.lowerLegLengthMeters * 0.5};
    cfg.axisLocal = Vec3{0.0, 1.0, 0.0};
    cfg.minAngleRadians = leg.kneeMinAngleRadians;
    cfg.maxAngleRadians = leg.kneeMaxAngleRadians;
    cfg.maxTorqueNm = leg.kneeMaxTorqueNm;
    cfg.maxAngularSpeedRadiansPerSecond = leg.kneeMaxAngularSpeedRadiansPerSecond;
    cfg.stiffnessKp = leg.kneeStiffnessKp;
    cfg.dampingKd = leg.kneeDampingKd;
    cfg.targetAngleRadians = leg.kneeTargetAngleRadians;
    cfg.motorEnabled = true;
    cfg.limitsEnabled = true;
    return cfg;
}

physics::RevoluteJointConfig makeAnkleConfig(const SingleLegTestConfig& leg) {
    const double footLengthX = leg.footBackMeters + leg.footFrontMeters;
    const double ankleLocalXOnFoot = (leg.footBackMeters - leg.footFrontMeters) * 0.5;

    physics::RevoluteJointConfig cfg;
    cfg.name = "AnkleRight";
    cfg.parentAnchorLocalMeters = Vec3{0.0, 0.0, -leg.lowerLegLengthMeters * 0.5};
    cfg.childAnchorLocalMeters = Vec3{ankleLocalXOnFoot, 0.0, leg.footHalfThicknessMeters};
    cfg.axisLocal = Vec3{0.0, 1.0, 0.0};
    cfg.minAngleRadians = leg.ankleMinAngleRadians;
    cfg.maxAngleRadians = leg.ankleMaxAngleRadians;
    cfg.maxTorqueNm = leg.ankleMaxTorqueNm;
    cfg.maxAngularSpeedRadiansPerSecond = leg.ankleMaxAngularSpeedRadiansPerSecond;
    cfg.stiffnessKp = leg.ankleStiffnessKp;
    cfg.dampingKd = leg.ankleDampingKd;
    cfg.targetAngleRadians = leg.ankleTargetAngleRadians;
    cfg.motorEnabled = true;
    cfg.limitsEnabled = true;
    (void)footLengthX;
    return cfg;
}

std::vector<Vec3> makeFootLocalCorners(const SingleLegTestConfig& leg) {
    const double hx = (leg.footBackMeters + leg.footFrontMeters) * 0.5;
    const double hy = leg.footHalfWidthMeters;
    const double hz = leg.footHalfThicknessMeters;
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

JsonValue jointTelemetryToJson(const physics::RevoluteJointTelemetry& tel) {
    constexpr double kRadToDeg = 180.0 / math::kPi;
    JsonObject obj;
    obj["name"] = JsonValue(tel.name);
    obj["anchorWorld"] = vec3ToJson(tel.parentAnchorWorldMeters);
    obj["anchorSeparationMeters"] = JsonValue(tel.anchorSeparationMeters);
    obj["currentAngleRadians"] = JsonValue(tel.currentAngleRadians);
    obj["currentAngleDegrees"] = JsonValue(tel.currentAngleRadians * kRadToDeg);
    obj["targetAngleRadians"] = JsonValue(tel.targetAngleRadians);
    obj["targetAngleDegrees"] = JsonValue(tel.targetAngleRadians * kRadToDeg);
    obj["angularVelocityRadiansPerSecond"] = JsonValue(tel.angularVelocityRadiansPerSecond);
    obj["appliedTorqueNm"] = JsonValue(tel.appliedMotorTorqueNm);
    obj["maxTorqueNm"] = JsonValue(tel.maxTorqueNm);
    obj["atLowerLimit"] = JsonValue(tel.atLowerLimit);
    obj["atUpperLimit"] = JsonValue(tel.atUpperLimit);
    obj["torqueClamped"] = JsonValue(tel.torqueClamped);
    obj["speedClamped"] = JsonValue(tel.speedClamped);
    return JsonValue(std::move(obj));
}

} // namespace

SingleLegScenario::SingleLegScenario(const SimulatorConfig& config, Logger& logger)
    : config_(config),
      logger_(logger),
      legConfig_(config.singleLegTest),
      hipJoint_(makeHipConfig(config.singleLegTest)),
      kneeJoint_(makeKneeConfig(config.singleLegTest)),
      ankleJoint_(makeAnkleConfig(config.singleLegTest)),
      floorSolver_(makeContactParams(config.physics)),
      footLocalCorners_(makeFootLocalCorners(config.singleLegTest)) {
    reset();
}

void SingleLegScenario::reset() {
    simulationTimeSeconds_ = 0.0;
    hasError_ = false;
    errorDetail_.clear();
    footContacts_.clear();

    const Vec3 hipWorld{legConfig_.hipXMeters, legConfig_.hipYMeters, legConfig_.hipZMeters};

    // Pelvis Body (kinematic anchor block at the top of the leg)
    pelvisBody_ = physics::RigidBody{};
    pelvisBody_.position = hipWorld + Vec3{0.0, 0.0, legConfig_.pelvisSizeZMeters * 0.5};
    pelvisBody_.orientation = Quaternion::identity();
    pelvisBody_.mass = 0.0;
    pelvisBody_.inverseMass = 0.0;
    pelvisBody_.inertiaLocal = Vec3{};
    pelvisBody_.inverseInertiaLocal = Vec3{};

    const double limbDiameter = legConfig_.limbHalfThicknessMeters * 2.0;

    // UpperLeg Body
    const Vec3 upperLegCenter = hipWorld - Vec3{0.0, 0.0, legConfig_.upperLegLengthMeters * 0.5};
    const auto createdUpper = physics::makeBoxRigidBody(
        Vec3{limbDiameter, limbDiameter, legConfig_.upperLegLengthMeters},
        legConfig_.upperLegMassKg,
        upperLegCenter,
        Quaternion::identity());

    // LowerLeg Body
    const Vec3 kneeWorld = hipWorld - Vec3{0.0, 0.0, legConfig_.upperLegLengthMeters};
    const Vec3 lowerLegCenter = kneeWorld - Vec3{0.0, 0.0, legConfig_.lowerLegLengthMeters * 0.5};
    const auto createdLower = physics::makeBoxRigidBody(
        Vec3{limbDiameter, limbDiameter, legConfig_.lowerLegLengthMeters},
        legConfig_.lowerLegMassKg,
        lowerLegCenter,
        Quaternion::identity());

    // Foot Body: ankle is at kneeWorld - (0, 0, lowerLegLength).
    const Vec3 ankleWorld = kneeWorld - Vec3{0.0, 0.0, legConfig_.lowerLegLengthMeters};
    const double footLengthX = legConfig_.footBackMeters + legConfig_.footFrontMeters;
    const double ankleLocalXOnFoot = (legConfig_.footBackMeters - legConfig_.footFrontMeters) * 0.5;
    const Vec3 footCenter =
        ankleWorld - Vec3{ankleLocalXOnFoot, 0.0, legConfig_.footHalfThicknessMeters};
    const auto createdFoot = physics::makeBoxRigidBody(
        Vec3{footLengthX, legConfig_.footHalfWidthMeters * 2.0, legConfig_.footHalfThicknessMeters * 2.0},
        legConfig_.footMassKg,
        footCenter,
        Quaternion::identity());

    if (!createdUpper.has_value() || !createdLower.has_value() || !createdFoot.has_value()) {
        hasError_ = true;
        errorDetail_ = "Failed to initialize RigidBodies in SingleLegScenario";
        logger_.error("SingleLegTest", errorDetail_);
        return;
    }

    upperLegBody_ = *createdUpper;
    lowerLegBody_ = *createdLower;
    footBody_ = *createdFoot;

    hipJoint_ = physics::RevoluteJoint(makeHipConfig(legConfig_));
    kneeJoint_ = physics::RevoluteJoint(makeKneeConfig(legConfig_));
    ankleJoint_ = physics::RevoluteJoint(makeAnkleConfig(legConfig_));

    hipJoint_.updateKinematics(pelvisBody_, upperLegBody_);
    kneeJoint_.updateKinematics(upperLegBody_, lowerLegBody_);
    ankleJoint_.updateKinematics(lowerLegBody_, footBody_);
}

void SingleLegScenario::step(double dtSeconds) {
    if (!legConfig_.enabled || hasError_) {
        return;
    }

    simulationTimeSeconds_ += dtSeconds;

    pelvisBody_.clearAccumulators();
    upperLegBody_.clearAccumulators();
    lowerLegBody_.clearAccumulators();
    footBody_.clearAccumulators();

    const double g = config_.physics.gravityZMetersPerSecondSquared;
    upperLegBody_.applyCentralForce(Vec3{0.0, 0.0, g * upperLegBody_.mass});
    lowerLegBody_.applyCentralForce(Vec3{0.0, 0.0, g * lowerLegBody_.mass});
    footBody_.applyCentralForce(Vec3{0.0, 0.0, g * footBody_.mass});

    // Apply PD motor torques across Hip, Knee, and Ankle
    hipJoint_.applyMotorTorque(pelvisBody_, upperLegBody_);
    kneeJoint_.applyMotorTorque(upperLegBody_, lowerLegBody_);
    ankleJoint_.applyMotorTorque(lowerLegBody_, footBody_);

    upperLegBody_.integrateVelocities(dtSeconds);
    lowerLegBody_.integrateVelocities(dtSeconds);
    footBody_.integrateVelocities(dtSeconds);

    // Solve coupled joint constraints + foot-floor contact constraints
    const int iterations = std::max(15, config_.physics.solverIterations);
    hipJoint_.prepareVelocityConstraints(pelvisBody_, upperLegBody_, dtSeconds);
    kneeJoint_.prepareVelocityConstraints(upperLegBody_, lowerLegBody_, dtSeconds);
    ankleJoint_.prepareVelocityConstraints(lowerLegBody_, footBody_, dtSeconds);

    for (int iter = 0; iter < iterations; ++iter) {
        footContacts_ = floorSolver_.solve(footBody_, footLocalCorners_, dtSeconds);
        ankleJoint_.solveVelocityConstraints(lowerLegBody_, footBody_, dtSeconds);
        kneeJoint_.solveVelocityConstraints(upperLegBody_, lowerLegBody_, dtSeconds);
        hipJoint_.solveVelocityConstraints(pelvisBody_, upperLegBody_, dtSeconds);
    }

    if (!upperLegBody_.integratePositions(dtSeconds) ||
        !lowerLegBody_.integratePositions(dtSeconds) ||
        !footBody_.integratePositions(dtSeconds)) {
        failWithDiagnostics("Quaternion normalization failed in SingleLegScenario");
        return;
    }

    hipJoint_.updateKinematics(pelvisBody_, upperLegBody_);
    kneeJoint_.updateKinematics(upperLegBody_, lowerLegBody_);
    ankleJoint_.updateKinematics(lowerLegBody_, footBody_);

    if (!upperLegBody_.isFiniteState() ||
        !lowerLegBody_.isFiniteState() ||
        !footBody_.isFiniteState()) {
        failWithDiagnostics("Non-finite RigidBody state in SingleLegScenario");
        return;
    }
    const double maxV = config_.physics.maxSpeedMetersPerSecond;
    const double maxW = config_.physics.maxAngularSpeedRadiansPerSecond;
    if (math::length(upperLegBody_.linearVelocity) > maxV ||
        math::length(lowerLegBody_.linearVelocity) > maxV ||
        math::length(footBody_.linearVelocity) > maxV ||
        math::length(upperLegBody_.angularVelocity) > maxW ||
        math::length(lowerLegBody_.angularVelocity) > maxW ||
        math::length(footBody_.angularVelocity) > maxW) {
        failWithDiagnostics("Segment velocity exceeded safety limit in SingleLegScenario");
        return;
    }
}

void SingleLegScenario::setJointTargetsRadians(
    double hipTargetRadians,
    double kneeTargetRadians,
    double ankleTargetRadians) noexcept {
    if (std::isfinite(hipTargetRadians)) {
        legConfig_.hipTargetAngleRadians = hipTargetRadians;
        hipJoint_.setTargetAngleRadians(hipTargetRadians);
    }
    if (std::isfinite(kneeTargetRadians)) {
        legConfig_.kneeTargetAngleRadians = kneeTargetRadians;
        kneeJoint_.setTargetAngleRadians(kneeTargetRadians);
    }
    if (std::isfinite(ankleTargetRadians)) {
        legConfig_.ankleTargetAngleRadians = ankleTargetRadians;
        ankleJoint_.setTargetAngleRadians(ankleTargetRadians);
    }
}

double SingleLegScenario::totalFootNormalForceNewtons() const noexcept {
    double sum = 0.0;
    for (const auto& c : footContacts_) {
        sum += c.normalForceNewtons;
    }
    return sum;
}

int SingleLegScenario::touchingFootCornerCount() const noexcept {
    int count = 0;
    const double slop = config_.physics.contactSlopMeters + 0.008;
    for (const Vec3& local : footLocalCorners_) {
        const Vec3 worldPos = footBody_.worldFromLocal(local);
        if (worldPos.z <= slop) {
            ++count;
        }
    }
    return count;
}

void SingleLegScenario::failWithDiagnostics(const std::string& reason) {
    std::ostringstream oss;
    oss << reason
        << " | hipAngle=" << hipJoint_.telemetry().currentAngleRadians
        << " | kneeAngle=" << kneeJoint_.telemetry().currentAngleRadians
        << " | ankleAngle=" << ankleJoint_.telemetry().currentAngleRadians;
    errorDetail_ = oss.str();
    hasError_ = true;
    logger_.logNumericalAnomaly("SingleLegScenario", "legChain", simulationTimeSeconds_, errorDetail_);
}

JsonValue SingleLegScenario::toJson() const {
    const Vec3 pelvisStart = pelvisBody_.worldFromLocal(Vec3{0.0, -legConfig_.pelvisSizeYMeters * 0.5, 0.0});
    const Vec3 pelvisEnd = pelvisBody_.worldFromLocal(Vec3{0.0, legConfig_.pelvisSizeYMeters * 0.5, 0.0});

    const Vec3 upperStart = upperLegBody_.worldFromLocal(Vec3{0.0, 0.0, legConfig_.upperLegLengthMeters * 0.5});
    const Vec3 upperEnd = upperLegBody_.worldFromLocal(Vec3{0.0, 0.0, -legConfig_.upperLegLengthMeters * 0.5});

    const Vec3 lowerStart = lowerLegBody_.worldFromLocal(Vec3{0.0, 0.0, legConfig_.lowerLegLengthMeters * 0.5});
    const Vec3 lowerEnd = lowerLegBody_.worldFromLocal(Vec3{0.0, 0.0, -legConfig_.lowerLegLengthMeters * 0.5});

    const double footHalfLenX = (legConfig_.footBackMeters + legConfig_.footFrontMeters) * 0.5;
    const Vec3 footStart = footBody_.worldFromLocal(Vec3{-footHalfLenX, 0.0, 0.0});
    const Vec3 footEnd = footBody_.worldFromLocal(Vec3{footHalfLenX, 0.0, 0.0});

    JsonArray segments;
    auto pushSeg = [&](const char* name, const Vec3& s, const Vec3& e, double h) {
        JsonObject seg;
        seg["name"] = JsonValue(name);
        seg["start"] = vec3ToJson(s);
        seg["end"] = vec3ToJson(e);
        seg["halfThicknessMeters"] = JsonValue(h);
        segments.push_back(JsonValue(std::move(seg)));
    };
    pushSeg("LegPelvis", pelvisStart, pelvisEnd, legConfig_.pelvisSizeZMeters * 0.5);
    pushSeg("LegUpper", upperStart, upperEnd, legConfig_.limbHalfThicknessMeters);
    pushSeg("LegLower", lowerStart, lowerEnd, legConfig_.limbHalfThicknessMeters);
    pushSeg("LegFoot", footStart, footEnd, legConfig_.footHalfThicknessMeters);

    JsonArray contactPositions;
    for (const auto& c : footContacts_) {
        if (c.separationMeters <= config_.physics.contactSlopMeters + 0.005) {
            contactPositions.push_back(vec3ToJson(c.worldPosition));
        }
    }

    JsonObject obj;
    obj["enabled"] = JsonValue(legConfig_.enabled);
    obj["segments"] = JsonValue(std::move(segments));
    obj["hip"] = jointTelemetryToJson(hipJoint_.telemetry());
    obj["knee"] = jointTelemetryToJson(kneeJoint_.telemetry());
    obj["ankle"] = jointTelemetryToJson(ankleJoint_.telemetry());
    obj["touchingCornerCount"] = JsonValue(touchingFootCornerCount());
    obj["totalFootNormalForceNewtons"] = JsonValue(totalFootNormalForceNewtons());
    obj["contactPositions"] = JsonValue(std::move(contactPositions));
    obj["hasError"] = JsonValue(hasError_);
    obj["errorDetail"] = JsonValue(errorDetail_);
    return JsonValue(std::move(obj));
}

} // namespace human_sim
