#pragma once

#include "core/config.hpp"
#include "core/json.hpp"
#include "core/logger.hpp"
#include "math/vec3.hpp"
#include "physics/floor_contact.hpp"
#include "physics/revolute_joint.hpp"
#include "physics/rigid_body.hpp"

#include <string>
#include <vector>

namespace human_sim {

// Phase 2E: Single Leg scenario (Pelvis, Hip, UpperLeg, Knee, LowerLeg, Ankle, Foot, Floor).
// Verifies multi-body joint chain + PD joint motors + Foot-to-Floor contact.
class SingleLegScenario {
public:
    SingleLegScenario(const SimulatorConfig& config, Logger& logger);

    void reset();
    void step(double dtSeconds);

    void setJointTargetsRadians(
        double hipTargetRadians,
        double kneeTargetRadians,
        double ankleTargetRadians) noexcept;

    [[nodiscard]] bool enabled() const noexcept { return legConfig_.enabled; }
    [[nodiscard]] bool hasError() const noexcept { return hasError_; }
    [[nodiscard]] const std::string& errorDetail() const noexcept { return errorDetail_; }

    [[nodiscard]] const physics::RigidBody& pelvisBody() const noexcept { return pelvisBody_; }
    [[nodiscard]] const physics::RigidBody& upperLegBody() const noexcept { return upperLegBody_; }
    [[nodiscard]] const physics::RigidBody& lowerLegBody() const noexcept { return lowerLegBody_; }
    [[nodiscard]] const physics::RigidBody& footBody() const noexcept { return footBody_; }

    [[nodiscard]] physics::RevoluteJointTelemetry hipTelemetry() const noexcept {
        return hipJoint_.telemetry();
    }
    [[nodiscard]] physics::RevoluteJointTelemetry kneeTelemetry() const noexcept {
        return kneeJoint_.telemetry();
    }
    [[nodiscard]] physics::RevoluteJointTelemetry ankleTelemetry() const noexcept {
        return ankleJoint_.telemetry();
    }

    [[nodiscard]] const std::vector<physics::FloorContact>& footContacts() const noexcept {
        return footContacts_;
    }
    [[nodiscard]] double totalFootNormalForceNewtons() const noexcept;
    [[nodiscard]] int touchingFootCornerCount() const noexcept;

    [[nodiscard]] JsonValue toJson() const;

private:
    void failWithDiagnostics(const std::string& reason);

    SimulatorConfig config_;
    Logger& logger_;
    SingleLegTestConfig legConfig_;

    physics::RigidBody pelvisBody_{};
    physics::RigidBody upperLegBody_{};
    physics::RigidBody lowerLegBody_{};
    physics::RigidBody footBody_{};

    physics::RevoluteJoint hipJoint_;
    physics::RevoluteJoint kneeJoint_;
    physics::RevoluteJoint ankleJoint_;

    physics::FloorContactSolver floorSolver_;
    std::vector<math::Vec3> footLocalCorners_;
    std::vector<physics::FloorContact> footContacts_;

    double simulationTimeSeconds_{0.0};
    bool hasError_{false};
    std::string errorDetail_{};
};

} // namespace human_sim
