#include "physics/rigid_body.hpp"

#include <cmath>

namespace human_sim::physics {

namespace {

constexpr double kHalf = 0.5;
constexpr double kBoxInertiaDivisor = 12.0;

} // namespace

void RigidBody::integrateVelocities(double dtSeconds) noexcept {
    if (!std::isfinite(dtSeconds) || dtSeconds <= 0.0) {
        return;
    }
    linearVelocity += accumulatedForce * (inverseMass * dtSeconds);

    // Euler's rotational equation: I * w' = tau - w x (I * w).
    const Vec3 angularMomentum = inertiaWorld() * angularVelocity;
    const Vec3 gyroscopicTorque = math::cross(angularVelocity, angularMomentum);
    const Vec3 angularAcceleration = inverseInertiaWorld() * (accumulatedTorque - gyroscopicTorque);
    angularVelocity += angularAcceleration * dtSeconds;
}

bool RigidBody::integratePositions(double dtSeconds) noexcept {
    if (!std::isfinite(dtSeconds) || dtSeconds < 0.0) {
        return false;
    }
    position += linearVelocity * dtSeconds;

    // q' = 0.5 * (0, w) * q
    const Quaternion spin{0.0, angularVelocity.x, angularVelocity.y, angularVelocity.z};
    const Quaternion derivative = spin * orientation;
    const Quaternion next{
        orientation.w + kHalf * dtSeconds * derivative.w,
        orientation.x + kHalf * dtSeconds * derivative.x,
        orientation.y + kHalf * dtSeconds * derivative.y,
        orientation.z + kHalf * dtSeconds * derivative.z};

    const std::optional<Quaternion> normalized = next.normalized();
    if (!normalized.has_value()) {
        return false;
    }
    orientation = *normalized;
    return true;
}

bool RigidBody::isFiniteState() const noexcept {
    return math::isFinite(position) && math::isFinite(orientation) &&
           math::isFinite(linearVelocity) && math::isFinite(angularVelocity) &&
           math::isFinite(accumulatedForce) && math::isFinite(accumulatedTorque);
}

std::optional<RigidBody> makeBoxRigidBody(
    const Vec3& fullSizeMeters,
    double massKg,
    const Vec3& positionMeters,
    const Quaternion& orientation) {
    if (!math::isFinite(fullSizeMeters) || !math::isFinite(positionMeters) ||
        !math::isFinite(orientation) || !std::isfinite(massKg)) {
        return std::nullopt;
    }
    if (massKg <= 0.0 || fullSizeMeters.x <= 0.0 || fullSizeMeters.y <= 0.0 || fullSizeMeters.z <= 0.0) {
        return std::nullopt;
    }
    const std::optional<Quaternion> unitOrientation = orientation.normalized();
    if (!unitOrientation.has_value()) {
        return std::nullopt;
    }

    const double sx2 = fullSizeMeters.x * fullSizeMeters.x;
    const double sy2 = fullSizeMeters.y * fullSizeMeters.y;
    const double sz2 = fullSizeMeters.z * fullSizeMeters.z;
    const Vec3 inertia{
        massKg * (sy2 + sz2) / kBoxInertiaDivisor,
        massKg * (sx2 + sz2) / kBoxInertiaDivisor,
        massKg * (sx2 + sy2) / kBoxInertiaDivisor};
    if (!math::isFinite(inertia) || inertia.x <= 0.0 || inertia.y <= 0.0 || inertia.z <= 0.0) {
        return std::nullopt;
    }

    RigidBody body;
    body.position = positionMeters;
    body.orientation = *unitOrientation;
    body.mass = massKg;
    body.inverseMass = 1.0 / massKg;
    body.inertiaLocal = inertia;
    body.inverseInertiaLocal = Vec3{1.0 / inertia.x, 1.0 / inertia.y, 1.0 / inertia.z};
    return body;
}

} // namespace human_sim::physics
