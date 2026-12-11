#include "sim/drop_test.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

namespace human_sim {

namespace {

using math::Quaternion;
using math::Vec3;

std::string formatVec(const Vec3& v) {
    std::ostringstream oss;
    oss << std::setprecision(6) << "(" << v.x << ", " << v.y << ", " << v.z << ")";
    return oss.str();
}

physics::FloorContactParams makeContactParams(const PhysicsConfig& physics) {
    physics::FloorContactParams params;
    params.restitution = physics.restitution;
    params.restitutionThresholdMetersPerSecond = physics.restitutionThresholdMetersPerSecond;
    params.friction = physics.friction;
    params.contactDistanceMeters = physics.contactDistanceMeters;
    params.contactSlopMeters = physics.contactSlopMeters;
    params.positionCorrectionBaumgarte = physics.positionCorrectionBaumgarte;
    params.solverIterations = physics.solverIterations;
    return params;
}

std::vector<Vec3> makeLocalCorners(const DropTestConfig& drop) {
    const double hx = drop.boxSizeXMeters * 0.5;
    const double hy = drop.boxSizeYMeters * 0.5;
    const double hz = drop.boxSizeZMeters * 0.5;
    // Bit i of the index selects the sign of axis x (bit 0), y (bit 1), z (bit 2).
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

} // namespace

std::string_view dropTestPhaseToString(DropTestPhase phase) noexcept {
    switch (phase) {
        case DropTestPhase::Falling:
            return "Falling";
        case DropTestPhase::Contact:
            return "Contact";
        case DropTestPhase::Resting:
            return "Resting";
        case DropTestPhase::Error:
            return "Error";
    }
    return "Unknown";
}

DropTestScenario::DropTestScenario(const SimulatorConfig& config, Logger& logger)
    : config_(config),
      logger_(logger),
      dropConfig_(config.dropTest),
      contactParams_(makeContactParams(config.physics)),
      solver_(contactParams_),
      localCorners_(makeLocalCorners(config.dropTest)),
      gravityForce_(Vec3{0.0, 0.0, config.physics.gravityZMetersPerSecondSquared * config.dropTest.massKg}) {
    reset();
}

void DropTestScenario::reset() {
    const Quaternion pitch = Quaternion::fromAxisAngle(Vec3{0.0, 1.0, 0.0}, dropConfig_.initialPitchRadians)
                                 .value_or(Quaternion::identity());
    const std::optional<physics::RigidBody> created = physics::makeBoxRigidBody(
        Vec3{dropConfig_.boxSizeXMeters, dropConfig_.boxSizeYMeters, dropConfig_.boxSizeZMeters},
        dropConfig_.massKg,
        Vec3{dropConfig_.initialXMeters, dropConfig_.initialYMeters, dropConfig_.initialZMeters},
        pitch);
    if (created.has_value()) {
        body_ = *created;
    } else {
        // Validation rejects these values at load time; keep the state consistent if reached anyway.
        body_ = physics::RigidBody{};
        phase_ = DropTestPhase::Error;
        errorDetail_ = "Failed to create box rigid body from configuration";
        logger_.error("DropTest", errorDetail_);
        return;
    }
    contacts_.clear();
    phase_ = dropConfig_.enabled ? DropTestPhase::Falling : DropTestPhase::Resting;
    restingHoldElapsedSeconds_ = 0.0;
    simulationTimeSeconds_ = 0.0;
    errorDetail_.clear();
    offCenterPulseRemainingSeconds_ = 0.0;
    offCenterLocalPointMeters_ = Vec3{
        dropConfig_.offCenterLocalXMeters,
        dropConfig_.offCenterLocalYMeters,
        dropConfig_.offCenterLocalZMeters};
    offCenterForceNewtons_ = Vec3{
        dropConfig_.offCenterForceXNewtons,
        dropConfig_.offCenterForceYNewtons,
        dropConfig_.offCenterForceZNewtons};
    lastApplicationPointWorldMeters_ = body_.worldFromLocal(offCenterLocalPointMeters_);
    lastLeverArmWorldMeters_ = lastApplicationPointWorldMeters_ - body_.position;
    lastGeneratedTorqueNm_ = Vec3{};
    logger_.info("DropTest", "Box drop test reset: start height " +
                                 std::to_string(dropConfig_.initialZMeters) + " m");
}

void DropTestScenario::triggerDefaultOffCenterForcePulse() {
    (void)triggerOffCenterForcePulse(
        Vec3{
            dropConfig_.offCenterLocalXMeters,
            dropConfig_.offCenterLocalYMeters,
            dropConfig_.offCenterLocalZMeters},
        Vec3{
            dropConfig_.offCenterForceXNewtons,
            dropConfig_.offCenterForceYNewtons,
            dropConfig_.offCenterForceZNewtons},
        dropConfig_.offCenterDurationSeconds);
}

bool DropTestScenario::triggerOffCenterForcePulse(
    const math::Vec3& localPointMeters,
    const math::Vec3& forceWorldNewtons,
    double durationSeconds) {
    if (!math::isFinite(localPointMeters) || !math::isFinite(forceWorldNewtons) ||
        !std::isfinite(durationSeconds) || durationSeconds <= 0.0 || durationSeconds > 10.0) {
        return false;
    }
    offCenterLocalPointMeters_ = localPointMeters;
    offCenterForceNewtons_ = forceWorldNewtons;
    offCenterPulseRemainingSeconds_ = durationSeconds;
    restingHoldElapsedSeconds_ = 0.0;
    if (phase_ == DropTestPhase::Resting) {
        phase_ = DropTestPhase::Contact;
    }

    lastApplicationPointWorldMeters_ = body_.worldFromLocal(offCenterLocalPointMeters_);
    lastLeverArmWorldMeters_ = lastApplicationPointWorldMeters_ - body_.position;
    lastGeneratedTorqueNm_ = math::cross(lastLeverArmWorldMeters_, offCenterForceNewtons_);

    logger_.info(
        "DropTest",
        "Triggered off-center force F=" + formatVec(offCenterForceNewtons_) +
            " N at r_local=" + formatVec(offCenterLocalPointMeters_) +
            " m -> torque=" + formatVec(lastGeneratedTorqueNm_) + " N*m");
    return true;
}

void DropTestScenario::step(double dtSeconds) {
    if (!dropConfig_.enabled || phase_ == DropTestPhase::Error) {
        return;
    }

    simulationTimeSeconds_ += dtSeconds;

    // Sequence per step: forces -> velocities -> contact impulses -> positions.
    body_.clearAccumulators();
    body_.applyCentralForce(gravityForce_);
    if (offCenterPulseRemainingSeconds_ > 0.0) {
        body_.applyForceAtLocalPoint(offCenterForceNewtons_, offCenterLocalPointMeters_);
        lastApplicationPointWorldMeters_ = body_.worldFromLocal(offCenterLocalPointMeters_);
        lastLeverArmWorldMeters_ = lastApplicationPointWorldMeters_ - body_.position;
        lastGeneratedTorqueNm_ = body_.accumulatedTorque;
        offCenterPulseRemainingSeconds_ = std::max(0.0, offCenterPulseRemainingSeconds_ - dtSeconds);
    }
    body_.integrateVelocities(dtSeconds);

    contacts_ = solver_.solve(body_, localCorners_, dtSeconds);

    if (!body_.integratePositions(dtSeconds)) {
        failWithDiagnostics("Orientation normalization failed (zero quaternion)");
        return;
    }
    if (!body_.isFiniteState()) {
        failWithDiagnostics("Non-finite rigid body state detected");
        return;
    }
    if (math::length(body_.linearVelocity) > config_.physics.maxSpeedMetersPerSecond) {
        failWithDiagnostics("Linear speed exceeded maxSpeedMetersPerSecond");
        return;
    }
    if (math::length(body_.angularVelocity) > config_.physics.maxAngularSpeedRadiansPerSecond) {
        failWithDiagnostics("Angular speed exceeded maxAngularSpeedRadiansPerSecond");
        return;
    }

    const bool touching = countTouchingCorners() > 0;
    const bool slow =
        math::length(body_.linearVelocity) < dropConfig_.restingLinearSpeedMetersPerSecond &&
        math::length(body_.angularVelocity) < dropConfig_.restingAngularSpeedRadiansPerSecond;
    if (touching && slow) {
        restingHoldElapsedSeconds_ += dtSeconds;
    } else {
        restingHoldElapsedSeconds_ = 0.0;
    }

    if (restingHoldElapsedSeconds_ >= dropConfig_.restingHoldSeconds && touching) {
        phase_ = DropTestPhase::Resting;
    } else if (touching) {
        phase_ = DropTestPhase::Contact;
    } else {
        phase_ = DropTestPhase::Falling;
    }
}

std::vector<Vec3> DropTestScenario::worldCorners() const {
    std::vector<Vec3> corners;
    corners.reserve(localCorners_.size());
    for (const Vec3& local : localCorners_) {
        corners.push_back(body_.worldFromLocal(local));
    }
    return corners;
}

double DropTestScenario::lowestCornerHeightMeters() const {
    double lowest = std::numeric_limits<double>::infinity();
    for (const Vec3& corner : worldCorners()) {
        lowest = std::min(lowest, corner.z);
    }
    return lowest;
}

int DropTestScenario::countTouchingCorners() const {
    int count = 0;
    const double touchingLimit = contactParams_.contactSlopMeters;
    for (const Vec3& corner : worldCorners()) {
        if (corner.z <= touchingLimit) {
            ++count;
        }
    }
    return count;
}

void DropTestScenario::failWithDiagnostics(const std::string& reason) {
    std::ostringstream detail;
    detail << reason
           << " | position=" << formatVec(body_.position)
           << " | linearVelocity=" << formatVec(body_.linearVelocity)
           << " | angularVelocity=" << formatVec(body_.angularVelocity)
           << " | lastForce=" << formatVec(body_.accumulatedForce)
           << " | lastTorque=" << formatVec(body_.accumulatedTorque);
    errorDetail_ = detail.str();
    phase_ = DropTestPhase::Error;
    logger_.logNumericalAnomaly("DropTest:box", "rigidBody", simulationTimeSeconds_, errorDetail_);
}

JsonValue DropTestScenario::toJson() const {
    JsonArray cornerArray;
    for (const Vec3& corner : worldCorners()) {
        cornerArray.push_back(vec3ToJson(corner));
    }

    JsonArray contactArray;
    for (const physics::FloorContact& contact : contacts_) {
        JsonObject contactObj;
        contactObj["position"] = vec3ToJson(contact.worldPosition);
        contactObj["normal"] = vec3ToJson(contact.contactNormal);
        contactObj["separationMeters"] = JsonValue(contact.separationMeters);
        contactObj["penetrationMeters"] = JsonValue(contact.penetrationMeters);
        contactObj["normalImpulseNs"] = JsonValue(contact.normalImpulseNs);
        contactObj["frictionImpulseNs"] = JsonValue(contact.frictionImpulseNs);
        contactObj["normalForceNewtons"] = JsonValue(contact.normalForceNewtons);
        contactObj["frictionForceNewtons"] = JsonValue(contact.frictionForceNewtons);
        contactObj["slipSpeedMetersPerSecond"] = JsonValue(contact.slipSpeedMetersPerSecond);
        contactArray.push_back(JsonValue(std::move(contactObj)));
    }

    JsonArray orientationArray{
        JsonValue(body_.orientation.w), JsonValue(body_.orientation.x),
        JsonValue(body_.orientation.y), JsonValue(body_.orientation.z)};

    JsonObject obj;
    obj["enabled"] = JsonValue(dropConfig_.enabled);
    obj["phase"] = JsonValue(std::string(dropTestPhaseToString(phase_)));
    obj["simulationTimeSeconds"] = JsonValue(simulationTimeSeconds_);
    obj["position"] = vec3ToJson(body_.position);
    obj["orientationWxyz"] = JsonValue(std::move(orientationArray));
    obj["linearVelocity"] = vec3ToJson(body_.linearVelocity);
    obj["angularVelocity"] = vec3ToJson(body_.angularVelocity);
    obj["linearSpeedMetersPerSecond"] = JsonValue(math::length(body_.linearVelocity));
    obj["angularSpeedRadiansPerSecond"] = JsonValue(math::length(body_.angularVelocity));
    obj["lowestCornerHeightMeters"] = JsonValue(lowestCornerHeightMeters());
    obj["touchingCornerCount"] = JsonValue(countTouchingCorners());
    obj["restingHoldSeconds"] = JsonValue(restingHoldElapsedSeconds_);
    obj["appliedForce"] = vec3ToJson(body_.accumulatedForce);
    obj["appliedTorque"] = vec3ToJson(body_.accumulatedTorque);
    obj["offCenterPulseActive"] = JsonValue(isOffCenterPulseActive());
    obj["lastApplicationPointWorld"] = vec3ToJson(lastApplicationPointWorldMeters_);
    obj["lastLeverArmWorld"] = vec3ToJson(lastLeverArmWorldMeters_);
    obj["lastOffCenterForceNewtons"] = vec3ToJson(offCenterForceNewtons_);
    obj["lastGeneratedTorqueNm"] = vec3ToJson(lastGeneratedTorqueNm_);
    obj["corners"] = JsonValue(std::move(cornerArray));
    obj["contacts"] = JsonValue(std::move(contactArray));
    obj["hasError"] = JsonValue(hasError());
    obj["errorDetail"] = JsonValue(errorDetail_);
    return JsonValue(std::move(obj));
}

} // namespace human_sim
