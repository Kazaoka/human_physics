#include "physics/revolute_joint.hpp"

#include <algorithm>
#include <cmath>

namespace human_sim::physics {

namespace {

using math::cross;
using math::dot;
using math::Mat3;
using math::Vec3;

// Skew-symmetric cross-product matrix [r]_x such that [r]_x * v == cross(r, v).
Mat3 skewSymmetric(const Vec3& r) noexcept {
    return Mat3{{
        Vec3{0.0, -r.z, r.y},
        Vec3{r.z, 0.0, -r.x},
        Vec3{-r.y, r.x, 0.0}}};
}

double angularEffectiveMassInverse(
    const Mat3& invInertiaParent,
    const Mat3& invInertiaChild,
    const Vec3& directionUnit) noexcept {
    const double denom =
        dot(directionUnit, (invInertiaParent + invInertiaChild) * directionUnit);
    return denom > math::kDegenerateEpsilon ? (1.0 / denom) : 0.0;
}

void applyAngularImpulsePair(
    RigidBody& parentBody,
    RigidBody& childBody,
    const Mat3& invInertiaParent,
    const Mat3& invInertiaChild,
    const Vec3& angularImpulseOnChild) noexcept {
    parentBody.angularVelocity -= invInertiaParent * angularImpulseOnChild;
    childBody.angularVelocity += invInertiaChild * angularImpulseOnChild;
}

void buildOrthonormalBasis(const Vec3& axisUnit, Vec3& outRef1, Vec3& outRef2) noexcept {
    const Vec3 candidate =
        std::abs(axisUnit.x) < 0.8 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 0.0, 1.0};
    outRef1 = math::tryNormalize(cross(axisUnit, candidate)).value_or(Vec3{1.0, 0.0, 0.0});
    outRef2 = cross(axisUnit, outRef1);
}

} // namespace

RevoluteJoint::RevoluteJoint(const RevoluteJointConfig& config)
    : config_(config) {
    if (config_.minAngleRadians > config_.maxAngleRadians) {
        std::swap(config_.minAngleRadians, config_.maxAngleRadians);
    }
    axisLocalUnit_ = math::tryNormalize(config_.axisLocal).value_or(Vec3{0.0, 1.0, 0.0});
    buildOrthonormalBasis(axisLocalUnit_, refPerp1Local_, refPerp2Local_);

    telemetry_.name = config_.name;
    telemetry_.minAngleRadians = config_.minAngleRadians;
    telemetry_.maxAngleRadians = config_.maxAngleRadians;
    telemetry_.maxTorqueNm = config_.maxTorqueNm;
    telemetry_.maxAngularSpeedRadiansPerSecond = config_.maxAngularSpeedRadiansPerSecond;
    telemetry_.targetAngleRadians = config_.targetAngleRadians;
    telemetry_.motorEnabled = config_.motorEnabled;
    telemetry_.limitsEnabled = config_.limitsEnabled;
}

void RevoluteJoint::setTargetAngleRadians(double targetAngleRadians) noexcept {
    if (!std::isfinite(targetAngleRadians)) {
        return;
    }
    config_.targetAngleRadians = targetAngleRadians;
    telemetry_.targetAngleRadians = targetAngleRadians;
}

void RevoluteJoint::setPdGains(double stiffnessKp, double dampingKd) noexcept {
    if (std::isfinite(stiffnessKp) && stiffnessKp >= 0.0) {
        config_.stiffnessKp = stiffnessKp;
    }
    if (std::isfinite(dampingKd) && dampingKd >= 0.0) {
        config_.dampingKd = dampingKd;
    }
}

void RevoluteJoint::updateKinematics(
    const RigidBody& parentBody,
    const RigidBody& childBody) noexcept {
    rParentWorld_ = parentBody.orientation.rotate(config_.parentAnchorLocalMeters);
    rChildWorld_ = childBody.orientation.rotate(config_.childAnchorLocalMeters);

    const Vec3 parentAnchorWorld = parentBody.position + rParentWorld_;
    const Vec3 childAnchorWorld = childBody.position + rChildWorld_;

    axisWorld_ = parentBody.orientation.rotate(axisLocalUnit_);
    const Vec3 parentRef1World = parentBody.orientation.rotate(refPerp1Local_);
    const Vec3 parentRef2World = parentBody.orientation.rotate(refPerp2Local_);
    const Vec3 childRef1World = childBody.orientation.rotate(refPerp1Local_);

    const double cosAngle = dot(childRef1World, parentRef1World);
    const double sinAngle = dot(childRef1World, parentRef2World);
    const double angleRadians = std::atan2(sinAngle, cosAngle);

    const Vec3 relativeOmega = childBody.angularVelocity - parentBody.angularVelocity;
    const double angularSpeed = dot(relativeOmega, axisWorld_);

    telemetry_.name = config_.name;
    telemetry_.parentAnchorWorldMeters = parentAnchorWorld;
    telemetry_.childAnchorWorldMeters = childAnchorWorld;
    telemetry_.anchorSeparationMeters = math::length(childAnchorWorld - parentAnchorWorld);
    telemetry_.currentAngleRadians = angleRadians;
    telemetry_.targetAngleRadians = config_.targetAngleRadians;
    telemetry_.minAngleRadians = config_.minAngleRadians;
    telemetry_.maxAngleRadians = config_.maxAngleRadians;
    telemetry_.angularVelocityRadiansPerSecond = angularSpeed;
    telemetry_.maxAngularSpeedRadiansPerSecond = config_.maxAngularSpeedRadiansPerSecond;
    telemetry_.maxTorqueNm = config_.maxTorqueNm;
    telemetry_.motorEnabled = config_.motorEnabled;
    telemetry_.limitsEnabled = config_.limitsEnabled;
    telemetry_.atLowerLimit =
        config_.limitsEnabled &&
        (angleRadians <= config_.minAngleRadians + config_.angleSlopRadians);
    telemetry_.atUpperLimit =
        config_.limitsEnabled &&
        (angleRadians >= config_.maxAngleRadians - config_.angleSlopRadians);
}

void RevoluteJoint::applyMotorTorque(
    RigidBody& parentBody,
    RigidBody& childBody) noexcept {
    // Kept for backward compatibility; in coupled chains PD motor is solved inside
    // solveVelocityConstraints so it stays consistent with joint & contact impulses.
    updateKinematics(parentBody, childBody);
}

void RevoluteJoint::prepareVelocityConstraints(
    const RigidBody& parentBody,
    const RigidBody& childBody,
    double dtSeconds) noexcept {
    updateKinematics(parentBody, childBody);
    lowerLimitImpulseAccumulated_ = 0.0;
    upperLimitImpulseAccumulated_ = 0.0;
    motorImpulseAccumulated_ = 0.0;
    maxMotorImpulseNs_ = 0.0;
    telemetry_.appliedMotorTorqueNm = 0.0;
    telemetry_.torqueClamped = false;
    telemetry_.speedClamped = false;

    if (!std::isfinite(dtSeconds) || dtSeconds <= 0.0) {
        return;
    }
    maxMotorImpulseNs_ = config_.maxTorqueNm * dtSeconds;

    const Mat3 invIParent = parentBody.inverseInertiaWorld();
    const Mat3 invIChild = childBody.inverseInertiaWorld();

    // 3-DOF point-to-point anchor constraint effective mass:
    // K = (m_p^-1 + m_c^-1) I - [r_p]_x I_p^-1 [r_p]_x - [r_c]_x I_c^-1 [r_c]_x
    // Note: since [r]_x^T = -[r]_x, -[r]_x I^-1 [r]_x == [r]_x I^-1 [r]_x^T (symmetric PSD).
    const double sumInvMass = parentBody.inverseMass + childBody.inverseMass;
    Mat3 kMatrix = Mat3::diagonal(Vec3{sumInvMass, sumInvMass, sumInvMass});
    const Mat3 skewParent = skewSymmetric(rParentWorld_);
    const Mat3 skewChild = skewSymmetric(rChildWorld_);
    kMatrix = kMatrix + (skewParent * invIParent * skewParent.transpose());
    kMatrix = kMatrix + (skewChild * invIChild * skewChild.transpose());
    pointEffectiveMass_ = kMatrix.inverse().value_or(Mat3::identity());

    const Vec3 anchorError =
        (childBody.position + rChildWorld_) - (parentBody.position + rParentWorld_);
    const double errorLen = math::length(anchorError);
    if (errorLen > config_.positionSlopMeters) {
        anchorBiasVelocity_ =
            anchorError * ((config_.positionBaumgarte / dtSeconds) *
                           ((errorLen - config_.positionSlopMeters) / errorLen));
    } else {
        anchorBiasVelocity_ = Vec3{};
    }

    // 2-DOF hinge axis alignment constraint (lock relative rotation perpendicular to axisWorld_).
    // When unlockTwistZ_ is enabled, choose tangentUWorld_ horizontally (roll axis) so tangentVWorld_
    // aligns consistently with vertical Z-twist across all 360 deg of heading without branch flips.
    if (unlockTwistZ_) {
        const Vec3 cand = std::abs(axisWorld_.z) < 0.9 ? Vec3{0.0, 0.0, 1.0} : Vec3{1.0, 0.0, 0.0};
        tangentUWorld_ = math::tryNormalize(cross(axisWorld_, cand)).value_or(Vec3{1.0, 0.0, 0.0});
        tangentVWorld_ = cross(axisWorld_, tangentUWorld_);
    } else {
        buildOrthonormalBasis(axisWorld_, tangentUWorld_, tangentVWorld_);
    }
    swingUEffectiveMassInv_ = angularEffectiveMassInverse(invIParent, invIChild, tangentUWorld_);
    swingVEffectiveMassInv_ = angularEffectiveMassInverse(invIParent, invIChild, tangentVWorld_);

    const Vec3 childAxisWorld = childBody.orientation.rotate(axisLocalUnit_);
    const Vec3 axisAlignmentError = cross(childAxisWorld, axisWorld_);
    swingUBias_ = -(config_.positionBaumgarte / dtSeconds) * dot(axisAlignmentError, tangentUWorld_);
    swingVBias_ = -(config_.positionBaumgarte / dtSeconds) * dot(axisAlignmentError, tangentVWorld_);

    // 1-DOF hinge axis effective mass for limits & max angular speed
    axisEffectiveMassInv_ = angularEffectiveMassInverse(invIParent, invIChild, axisWorld_);

    lowerLimitBias_ = 0.0;
    upperLimitBias_ = 0.0;
    if (config_.limitsEnabled) {
        if (telemetry_.currentAngleRadians < config_.minAngleRadians) {
            lowerLimitBias_ =
                (config_.positionBaumgarte / dtSeconds) *
                (config_.minAngleRadians - telemetry_.currentAngleRadians);
        }
        if (telemetry_.currentAngleRadians > config_.maxAngleRadians) {
            upperLimitBias_ =
                (config_.positionBaumgarte / dtSeconds) *
                (config_.maxAngleRadians - telemetry_.currentAngleRadians);
        }
    }
}

void RevoluteJoint::solveVelocityConstraints(
    RigidBody& parentBody,
    RigidBody& childBody,
    double dtSeconds) noexcept {
    if (!std::isfinite(dtSeconds) || dtSeconds <= 0.0) {
        return;
    }

    const Mat3 invIParent = parentBody.inverseInertiaWorld();
    const Mat3 invIChild = childBody.inverseInertiaWorld();

    // 1. Point-to-point anchor constraint: v_child(anchor) - v_parent(anchor) + bias == 0
    const Vec3 vParentAnchor = parentBody.velocityAtWorldOffset(rParentWorld_);
    const Vec3 vChildAnchor = childBody.velocityAtWorldOffset(rChildWorld_);
    const Vec3 relAnchorVel = vChildAnchor - vParentAnchor + anchorBiasVelocity_;
    const Vec3 linearImpulse = pointEffectiveMass_ * (-relAnchorVel);

    parentBody.linearVelocity -= linearImpulse * parentBody.inverseMass;
    parentBody.angularVelocity -= invIParent * cross(rParentWorld_, linearImpulse);
    childBody.linearVelocity += linearImpulse * childBody.inverseMass;
    childBody.angularVelocity += invIChild * cross(rChildWorld_, linearImpulse);

    if (pointConstraintOnly_) {
        return;
    }

    // 2. Hinge swing lock (2 angular DOFs perpendicular to hinge axis; if unlockTwistZ_ is true,
    //    only lock roll around tangentUWorld_ so vertical yaw twist can be driven by torso/head controller)
    {
        const Vec3 relOmega = childBody.angularVelocity - parentBody.angularVelocity;
        const double omegaU = dot(relOmega, tangentUWorld_) + swingUBias_;
        const double impulseU = -omegaU * swingUEffectiveMassInv_;
        applyAngularImpulsePair(
            parentBody, childBody, invIParent, invIChild, tangentUWorld_ * impulseU);
    }
    if (!unlockTwistZ_) {
        const Vec3 relOmega = childBody.angularVelocity - parentBody.angularVelocity;
        const double omegaV = dot(relOmega, tangentVWorld_) + swingVBias_;
        const double impulseV = -omegaV * swingVEffectiveMassInv_;
        applyAngularImpulsePair(
            parentBody, childBody, invIParent, invIChild, tangentVWorld_ * impulseV);
    }

    // 3. PD Joint Motor along axisWorld_:
    //    torque = Kp * rotationError - Kd * angularVelocity, solved implicitly inside
    //    the constraint loop and clamped to [-maxTorqueNm, +maxTorqueNm].
    if (config_.motorEnabled && axisEffectiveMassInv_ > 0.0) {
        const double effectiveTargetRadians =
            config_.limitsEnabled
                ? std::clamp(config_.targetAngleRadians, config_.minAngleRadians, config_.maxAngleRadians)
                : config_.targetAngleRadians;
        const double rotationError = effectiveTargetRadians - telemetry_.currentAngleRadians;
        const double relSpeed =
            dot(childBody.angularVelocity - parentBody.angularVelocity, axisWorld_);
        const double desiredTorqueNm =
            config_.stiffnessKp * rotationError - config_.dampingKd * relSpeed;

        // Implicit damping softening factor 1 / (1 + dt * Kd / m_eff) prevents high-Kd oscillation
        const double effectiveCompliance =
            1.0 / (1.0 + dtSeconds * config_.dampingKd / axisEffectiveMassInv_);
        const double deltaImpulse = (desiredTorqueNm * dtSeconds - motorImpulseAccumulated_) * effectiveCompliance;
        const double unclampedImpulse = motorImpulseAccumulated_ + deltaImpulse;
        const double clampedImpulse =
            std::clamp(unclampedImpulse, -maxMotorImpulseNs_, maxMotorImpulseNs_);
        const double appliedImpulse = clampedImpulse - motorImpulseAccumulated_;
        motorImpulseAccumulated_ = clampedImpulse;

        applyAngularImpulsePair(
            parentBody, childBody, invIParent, invIChild, axisWorld_ * appliedImpulse);

        telemetry_.torqueClamped = std::abs(unclampedImpulse) >= maxMotorImpulseNs_ - 1e-9;
        telemetry_.appliedMotorTorqueNm = motorImpulseAccumulated_ / dtSeconds;
    }

    // 4. Joint angular limits (unilateral constraints along axisWorld_)
    if (config_.limitsEnabled && axisEffectiveMassInv_ > 0.0) {
        if (telemetry_.currentAngleRadians <= config_.minAngleRadians + config_.angleSlopRadians) {
            const double relSpeed =
                dot(childBody.angularVelocity - parentBody.angularVelocity, axisWorld_);
            const double deltaImpulse = (lowerLimitBias_ - relSpeed) * axisEffectiveMassInv_;
            const double nextAccumulated = std::max(0.0, lowerLimitImpulseAccumulated_ + deltaImpulse);
            const double applied = nextAccumulated - lowerLimitImpulseAccumulated_;
            lowerLimitImpulseAccumulated_ = nextAccumulated;
            applyAngularImpulsePair(
                parentBody, childBody, invIParent, invIChild, axisWorld_ * applied);
        }
        if (telemetry_.currentAngleRadians >= config_.maxAngleRadians - config_.angleSlopRadians) {
            const double relSpeed =
                dot(childBody.angularVelocity - parentBody.angularVelocity, axisWorld_);
            const double deltaImpulse = (upperLimitBias_ - relSpeed) * axisEffectiveMassInv_;
            const double nextAccumulated = std::min(0.0, upperLimitImpulseAccumulated_ + deltaImpulse);
            const double applied = nextAccumulated - upperLimitImpulseAccumulated_;
            upperLimitImpulseAccumulated_ = nextAccumulated;
            applyAngularImpulsePair(
                parentBody, childBody, invIParent, invIChild, axisWorld_ * applied);
        }
    }

    // 4. Maximum angular speed clamp along hinge axis
    if (config_.maxAngularSpeedRadiansPerSecond > 0.0 && axisEffectiveMassInv_ > 0.0) {
        const double relSpeed =
            dot(childBody.angularVelocity - parentBody.angularVelocity, axisWorld_);
        const double maxSpeed = config_.maxAngularSpeedRadiansPerSecond;
        if (std::abs(relSpeed) > maxSpeed) {
            const double targetSpeed = std::clamp(relSpeed, -maxSpeed, maxSpeed);
            const double speedImpulse = (targetSpeed - relSpeed) * axisEffectiveMassInv_;
            applyAngularImpulsePair(
                parentBody, childBody, invIParent, invIChild, axisWorld_ * speedImpulse);
            telemetry_.speedClamped = true;
        }
    }

    // Refresh measured angular velocity after constraint solve
    telemetry_.angularVelocityRadiansPerSecond =
        dot(childBody.angularVelocity - parentBody.angularVelocity, axisWorld_);
}

} // namespace human_sim::physics
