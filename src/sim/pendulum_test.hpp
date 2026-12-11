#pragma once

#include "core/config.hpp"
#include "core/json.hpp"
#include "core/logger.hpp"
#include "math/vec3.hpp"
#include "physics/revolute_joint.hpp"
#include "physics/rigid_body.hpp"

#include <string>

namespace human_sim {

// Phase 2D: 2 RigidBodies (Parent mount + Child pendulum rod) connected by 1 RevoluteJoint
// with joint limits, joint motor, and PD torque control.
class PendulumScenario {
public:
    PendulumScenario(const SimulatorConfig& config, Logger& logger);

    void reset();
    void resetWithInitialAngleRadians(double initialAngleRadians);

    // Advances one fixed physics step.
    void step(double dtSeconds);

    void setTargetAngleRadians(double targetAngleRadians) noexcept;
    void setMotorEnabled(bool enabled) noexcept;
    void setLimitsEnabled(bool enabled) noexcept;
    void setPdGains(double stiffnessKp, double dampingKd) noexcept;

    [[nodiscard]] bool enabled() const noexcept { return pendConfig_.enabled; }
    [[nodiscard]] bool hasError() const noexcept { return hasError_; }
    [[nodiscard]] const std::string& errorDetail() const noexcept { return errorDetail_; }

    [[nodiscard]] const physics::RigidBody& parentBody() const noexcept { return parentBody_; }
    [[nodiscard]] const physics::RigidBody& childBody() const noexcept { return childBody_; }
    [[nodiscard]] physics::RevoluteJointTelemetry jointTelemetry() const noexcept {
        return joint_.telemetry();
    }

    [[nodiscard]] JsonValue toJson() const;

private:
    void failWithDiagnostics(const std::string& reason);

    SimulatorConfig config_;
    Logger& logger_;
    PendulumTestConfig pendConfig_;

    physics::RigidBody parentBody_{};
    physics::RigidBody childBody_{};
    physics::RevoluteJoint joint_;
    math::Vec3 childGravityForceNewtons_{};

    double simulationTimeSeconds_{0.0};
    bool hasError_{false};
    std::string errorDetail_{};
};

} // namespace human_sim
