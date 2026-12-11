#pragma once

#include "math/mat3.hpp"
#include "math/quaternion.hpp"
#include "math/vec3.hpp"
#include "physics/rigid_body.hpp"

#include <string>

namespace human_sim::physics {

struct RevoluteJointConfig {
    std::string name{"RevoluteJoint"};
    Vec3 parentAnchorLocalMeters{0.0, 0.0, 0.0};
    Vec3 childAnchorLocalMeters{0.0, 0.0, 0.0};
    Vec3 axisLocal{0.0, 1.0, 0.0};
    double minAngleRadians{-1.5707963267948966};
    double maxAngleRadians{1.5707963267948966};
    double maxTorqueNm{60.0};
    double maxAngularSpeedRadiansPerSecond{10.0};
    double stiffnessKp{150.0};
    double dampingKd{18.0};
    double targetAngleRadians{0.0};
    bool motorEnabled{true};
    bool limitsEnabled{true};
    double positionBaumgarte{0.25};
    double positionSlopMeters{0.0002};
    double angleSlopRadians{0.001};
};

struct RevoluteJointTelemetry {
    std::string name{};
    Vec3 parentAnchorWorldMeters{};
    Vec3 childAnchorWorldMeters{};
    double anchorSeparationMeters{0.0};
    double currentAngleRadians{0.0};
    double targetAngleRadians{0.0};
    double minAngleRadians{0.0};
    double maxAngleRadians{0.0};
    double angularVelocityRadiansPerSecond{0.0};
    double maxAngularSpeedRadiansPerSecond{0.0};
    double appliedMotorTorqueNm{0.0};
    double maxTorqueNm{0.0};
    bool motorEnabled{false};
    bool limitsEnabled{false};
    bool atLowerLimit{false};
    bool atUpperLimit{false};
    bool torqueClamped{false};
    bool speedClamped{false};
};

// Connects a Parent RigidBody and a Child RigidBody with a 1-DOF hinge (revolute) joint.
// Never modifies joint angles directly: motor control applies PD torque, and joint
// anchor/axis/limit constraints are solved with sequential impulses.
class RevoluteJoint {
public:
    explicit RevoluteJoint(const RevoluteJointConfig& config);

    void setTargetAngleRadians(double targetAngleRadians) noexcept;
    void setParentAnchorLocalMeters(const Vec3& parentAnchorLocalMeters) noexcept {
        config_.parentAnchorLocalMeters = parentAnchorLocalMeters;
    }
    void setMotorEnabled(bool enabled) noexcept { config_.motorEnabled = enabled; }
    void setLimitsEnabled(bool enabled) noexcept { config_.limitsEnabled = enabled; }
    void setPdGains(double stiffnessKp, double dampingKd) noexcept;
    void setMaxTorqueNm(double maxTorqueNm) noexcept {
        if (std::isfinite(maxTorqueNm) && maxTorqueNm >= 0.0) {
            config_.maxTorqueNm = maxTorqueNm;
            telemetry_.maxTorqueNm = maxTorqueNm;
        }
    }
    void setAngleLimitsRadians(double minAngleRad, double maxAngleRad) noexcept {
        if (std::isfinite(minAngleRad) && std::isfinite(maxAngleRad) && minAngleRad <= maxAngleRad) {
            config_.minAngleRadians = minAngleRad;
            config_.maxAngleRadians = maxAngleRad;
            telemetry_.minAngleRadians = minAngleRad;
            telemetry_.maxAngleRadians = maxAngleRad;
        }
    }
    void setMaxAngularSpeedRadiansPerSecond(double maxSpeedRadPerSec) noexcept {
        if (std::isfinite(maxSpeedRadPerSec) && maxSpeedRadPerSec >= 0.0) {
            config_.maxAngularSpeedRadiansPerSecond = maxSpeedRadPerSec;
            telemetry_.maxAngularSpeedRadiansPerSecond = maxSpeedRadPerSec;
        }
    }

    [[nodiscard]] const RevoluteJointConfig& config() const noexcept { return config_; }

    // Measures signed hinge angle [rad] and hinge angular velocity [rad/s] from body states.
    void updateKinematics(const RigidBody& parentBody, const RigidBody& childBody) noexcept;

    // Computes PD motor torque = Kp * rotationError - Kd * angularVelocity,
    // enforcing maxTorqueNm, maxAngularSpeedRadiansPerSecond, and joint limits,
    // and applies equal-and-opposite torques to childBody and parentBody.
    void applyMotorTorque(RigidBody& parentBody, RigidBody& childBody) noexcept;

    // Prepares effective masses and Baumgarte biases for the current step.
    void prepareVelocityConstraints(
        const RigidBody& parentBody,
        const RigidBody& childBody,
        double dtSeconds) noexcept;

    void setUnlockTwistZ(bool unlockTwistZ) noexcept { unlockTwistZ_ = unlockTwistZ; }
    void setPointConstraintOnly(bool pointOnly) noexcept { pointConstraintOnly_ = pointOnly; }

    // Performs one sequential-impulse iteration for point-to-point, hinge-alignment,
    // joint-limit, and maximum-angular-speed constraints.
    void solveVelocityConstraints(
        RigidBody& parentBody,
        RigidBody& childBody,
        double dtSeconds) noexcept;

    [[nodiscard]] RevoluteJointTelemetry telemetry() const noexcept { return telemetry_; }

private:
    RevoluteJointConfig config_{};
    bool unlockTwistZ_{false};
    bool pointConstraintOnly_{false};
    Vec3 axisLocalUnit_{0.0, 1.0, 0.0};
    Vec3 refPerp1Local_{1.0, 0.0, 0.0};
    Vec3 refPerp2Local_{0.0, 0.0, -1.0};

    RevoluteJointTelemetry telemetry_{};

    // Cached constraint quantities per physics step
    Vec3 rParentWorld_{};
    Vec3 rChildWorld_{};
    Vec3 axisWorld_{0.0, 1.0, 0.0};
    Vec3 tangentUWorld_{1.0, 0.0, 0.0};
    Vec3 tangentVWorld_{0.0, 0.0, 1.0};
    Vec3 anchorBiasVelocity_{};
    Mat3 pointEffectiveMass_{};
    double swingUEffectiveMassInv_{0.0};
    double swingVEffectiveMassInv_{0.0};
    double swingUBias_{0.0};
    double swingVBias_{0.0};
    double axisEffectiveMassInv_{0.0};
    double lowerLimitBias_{0.0};
    double upperLimitBias_{0.0};
    double lowerLimitImpulseAccumulated_{0.0};
    double upperLimitImpulseAccumulated_{0.0};
    double motorImpulseAccumulated_{0.0};
    double maxMotorImpulseNs_{0.0};
};

} // namespace human_sim::physics
