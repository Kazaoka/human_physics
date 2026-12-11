#include "sim/pendulum_test.hpp"
#include "math/numeric.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace human_sim {

namespace {

using math::Quaternion;
using math::Vec3;

physics::RevoluteJointConfig makeJointConfig(const PendulumTestConfig& pend) {
    physics::RevoluteJointConfig cfg;
    cfg.name = "PendulumHinge";
    cfg.parentAnchorLocalMeters = Vec3{0.0, 0.0, -pend.parentSizeZMeters * 0.5};
    cfg.childAnchorLocalMeters = Vec3{0.0, 0.0, pend.childLengthMeters * 0.5};
    cfg.axisLocal = Vec3{0.0, 1.0, 0.0};
    cfg.minAngleRadians = pend.minAngleRadians;
    cfg.maxAngleRadians = pend.maxAngleRadians;
    cfg.maxTorqueNm = pend.maxTorqueNm;
    cfg.maxAngularSpeedRadiansPerSecond = pend.maxAngularSpeedRadiansPerSecond;
    cfg.stiffnessKp = pend.stiffnessKp;
    cfg.dampingKd = pend.dampingKd;
    cfg.targetAngleRadians = pend.targetAngleRadians;
    cfg.motorEnabled = pend.motorEnabled;
    cfg.limitsEnabled = pend.limitsEnabled;
    return cfg;
}

std::string formatVec(const Vec3& v) {
    std::ostringstream oss;
    oss << std::setprecision(6) << "(" << v.x << ", " << v.y << ", " << v.z << ")";
    return oss.str();
}

} // namespace

PendulumScenario::PendulumScenario(const SimulatorConfig& config, Logger& logger)
    : config_(config),
      logger_(logger),
      pendConfig_(config.pendulumTest),
      joint_(makeJointConfig(config.pendulumTest)),
      childGravityForceNewtons_(
          Vec3{0.0, 0.0, config.physics.gravityZMetersPerSecondSquared * config.pendulumTest.childMassKg}) {
    reset();
}

void PendulumScenario::reset() {
    resetWithInitialAngleRadians(pendConfig_.initialAngleRadians);
}

void PendulumScenario::resetWithInitialAngleRadians(double initialAngleRadians) {
    simulationTimeSeconds_ = 0.0;
    hasError_ = false;
    errorDetail_.clear();

    const Vec3 anchorWorld{
        pendConfig_.anchorXMeters,
        pendConfig_.anchorYMeters,
        pendConfig_.anchorZMeters};

    // Parent Body: fixed mount block whose bottom center is at anchorWorld.
    parentBody_ = physics::RigidBody{};
    parentBody_.position = anchorWorld + Vec3{0.0, 0.0, pendConfig_.parentSizeZMeters * 0.5};
    parentBody_.orientation = Quaternion::identity();
    parentBody_.mass = 0.0;
    parentBody_.inverseMass = 0.0;
    parentBody_.inertiaLocal = Vec3{};
    parentBody_.inverseInertiaLocal = Vec3{};

    // Child Body: rod of length childLengthMeters hanging from anchorWorld at initialAngleRadians around +Y.
    const Quaternion childOrientation =
        Quaternion::fromAxisAngle(Vec3{0.0, 1.0, 0.0}, initialAngleRadians)
            .value_or(Quaternion::identity());
    const Vec3 childAnchorOffsetWorld =
        childOrientation.rotate(Vec3{0.0, 0.0, pendConfig_.childLengthMeters * 0.5});
    const Vec3 childPositionWorld = anchorWorld - childAnchorOffsetWorld;

    const double thickness = pendConfig_.childHalfThicknessMeters * 2.0;
    const auto createdChild = physics::makeBoxRigidBody(
        Vec3{thickness, thickness, pendConfig_.childLengthMeters},
        pendConfig_.childMassKg,
        childPositionWorld,
        childOrientation);
    if (!createdChild.has_value()) {
        hasError_ = true;
        errorDetail_ = "Failed to initialize child RigidBody for PendulumScenario";
        logger_.error("PendulumTest", errorDetail_);
        return;
    }
    childBody_ = *createdChild;

    joint_ = physics::RevoluteJoint(makeJointConfig(pendConfig_));
    joint_.updateKinematics(parentBody_, childBody_);
}

void PendulumScenario::step(double dtSeconds) {
    if (!pendConfig_.enabled || hasError_) {
        return;
    }

    simulationTimeSeconds_ += dtSeconds;

    parentBody_.clearAccumulators();
    childBody_.clearAccumulators();

    // 1. External gravity force on dynamic child body
    childBody_.applyCentralForce(childGravityForceNewtons_);

    // 2. Joint PD motor torque = Kp * rotationError - Kd * angularVelocity
    joint_.applyMotorTorque(parentBody_, childBody_);

    // 3. Integrate velocities
    parentBody_.integrateVelocities(dtSeconds);
    childBody_.integrateVelocities(dtSeconds);

    // 4. Solve joint constraints (anchor point, hinge swing lock, joint limits, max angular speed)
    joint_.prepareVelocityConstraints(parentBody_, childBody_, dtSeconds);
    for (int iter = 0; iter < config_.physics.solverIterations; ++iter) {
        joint_.solveVelocityConstraints(parentBody_, childBody_, dtSeconds);
    }

    // 5. Integrate positions & normalize quaternions
    if (!parentBody_.integratePositions(dtSeconds) || !childBody_.integratePositions(dtSeconds)) {
        failWithDiagnostics("Quaternion normalization failed in PendulumScenario");
        return;
    }

    joint_.updateKinematics(parentBody_, childBody_);

    if (!parentBody_.isFiniteState() || !childBody_.isFiniteState()) {
        failWithDiagnostics("Non-finite RigidBody state in PendulumScenario");
        return;
    }
    if (math::length(childBody_.linearVelocity) > config_.physics.maxSpeedMetersPerSecond ||
        math::length(childBody_.angularVelocity) > config_.physics.maxAngularSpeedRadiansPerSecond) {
        failWithDiagnostics("Child body exceeded maximum speed bounds in PendulumScenario");
        return;
    }
}

void PendulumScenario::setTargetAngleRadians(double targetAngleRadians) noexcept {
    if (!std::isfinite(targetAngleRadians)) {
        return;
    }
    pendConfig_.targetAngleRadians = targetAngleRadians;
    joint_.setTargetAngleRadians(targetAngleRadians);
}

void PendulumScenario::setMotorEnabled(bool enabled) noexcept {
    pendConfig_.motorEnabled = enabled;
    joint_.setMotorEnabled(enabled);
}

void PendulumScenario::setLimitsEnabled(bool enabled) noexcept {
    pendConfig_.limitsEnabled = enabled;
    joint_.setLimitsEnabled(enabled);
}

void PendulumScenario::setPdGains(double stiffnessKp, double dampingKd) noexcept {
    pendConfig_.stiffnessKp = stiffnessKp;
    pendConfig_.dampingKd = dampingKd;
    joint_.setPdGains(stiffnessKp, dampingKd);
}

void PendulumScenario::failWithDiagnostics(const std::string& reason) {
    const auto tel = joint_.telemetry();
    std::ostringstream oss;
    oss << reason
        << " | joint=" << tel.name
        << " | angleRad=" << tel.currentAngleRadians
        << " | angularVel=" << tel.angularVelocityRadiansPerSecond
        << " | motorTorqueNm=" << tel.appliedMotorTorqueNm
        << " | childPos=" << formatVec(childBody_.position)
        << " | childVel=" << formatVec(childBody_.linearVelocity)
        << " | childOmega=" << formatVec(childBody_.angularVelocity);
    errorDetail_ = oss.str();
    hasError_ = true;
    logger_.logNumericalAnomaly("PendulumScenario", "jointAndBodies", simulationTimeSeconds_, errorDetail_);
}

JsonValue PendulumScenario::toJson() const {
    const auto tel = joint_.telemetry();
    constexpr double kRadToDeg = 180.0 / math::kPi;

    const Vec3 parentTop = parentBody_.worldFromLocal(Vec3{0.0, 0.0, pendConfig_.parentSizeZMeters * 0.5});
    const Vec3 parentBottom = parentBody_.worldFromLocal(Vec3{0.0, 0.0, -pendConfig_.parentSizeZMeters * 0.5});
    const Vec3 childTop = childBody_.worldFromLocal(Vec3{0.0, 0.0, pendConfig_.childLengthMeters * 0.5});
    const Vec3 childBottom = childBody_.worldFromLocal(Vec3{0.0, 0.0, -pendConfig_.childLengthMeters * 0.5});

    // Target direction line for 3D debug view
    const double clampedTargetRad =
        tel.limitsEnabled
            ? std::clamp(tel.targetAngleRadians, tel.minAngleRadians, tel.maxAngleRadians)
            : tel.targetAngleRadians;
    const Quaternion targetRot =
        Quaternion::fromAxisAngle(Vec3{0.0, 1.0, 0.0}, clampedTargetRad)
            .value_or(Quaternion::identity());
    const Vec3 targetTipWorld =
        tel.parentAnchorWorldMeters + targetRot.rotate(Vec3{0.0, 0.0, -pendConfig_.childLengthMeters});

    JsonObject obj;
    obj["enabled"] = JsonValue(pendConfig_.enabled);
    obj["jointName"] = JsonValue(tel.name);
    obj["parentStart"] = vec3ToJson(parentTop);
    obj["parentEnd"] = vec3ToJson(parentBottom);
    obj["parentHalfThicknessMeters"] = JsonValue(pendConfig_.parentSizeXMeters * 0.5);
    obj["childStart"] = vec3ToJson(childTop);
    obj["childEnd"] = vec3ToJson(childBottom);
    obj["childHalfThicknessMeters"] = JsonValue(pendConfig_.childHalfThicknessMeters);
    obj["anchorWorld"] = vec3ToJson(tel.parentAnchorWorldMeters);
    obj["targetTipWorld"] = vec3ToJson(targetTipWorld);
    obj["anchorSeparationMeters"] = JsonValue(tel.anchorSeparationMeters);
    obj["currentAngleRadians"] = JsonValue(tel.currentAngleRadians);
    obj["currentAngleDegrees"] = JsonValue(tel.currentAngleRadians * kRadToDeg);
    obj["targetAngleRadians"] = JsonValue(tel.targetAngleRadians);
    obj["targetAngleDegrees"] = JsonValue(tel.targetAngleRadians * kRadToDeg);
    obj["minAngleDegrees"] = JsonValue(tel.minAngleRadians * kRadToDeg);
    obj["maxAngleDegrees"] = JsonValue(tel.maxAngleRadians * kRadToDeg);
    obj["angularVelocityRadiansPerSecond"] = JsonValue(tel.angularVelocityRadiansPerSecond);
    obj["appliedTorqueNm"] = JsonValue(tel.appliedMotorTorqueNm);
    obj["maxTorqueNm"] = JsonValue(tel.maxTorqueNm);
    obj["motorEnabled"] = JsonValue(tel.motorEnabled);
    obj["limitsEnabled"] = JsonValue(tel.limitsEnabled);
    obj["atLowerLimit"] = JsonValue(tel.atLowerLimit);
    obj["atUpperLimit"] = JsonValue(tel.atUpperLimit);
    obj["torqueClamped"] = JsonValue(tel.torqueClamped);
    obj["speedClamped"] = JsonValue(tel.speedClamped);
    obj["hasError"] = JsonValue(hasError_);
    obj["errorDetail"] = JsonValue(errorDetail_);
    return JsonValue(std::move(obj));
}

} // namespace human_sim
