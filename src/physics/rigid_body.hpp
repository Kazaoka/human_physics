#pragma once

#include "math/mat3.hpp"
#include "math/quaternion.hpp"
#include "math/vec3.hpp"

#include <optional>

namespace human_sim::physics {

using math::Mat3;
using math::Quaternion;
using math::Vec3;

// Single rigid body. Positions and velocities are in world frame (+Z up); inertia is in body frame.
struct RigidBody {
    Vec3 position{};
    Quaternion orientation{};
    Vec3 linearVelocity{};
    Vec3 angularVelocity{};
    Vec3 accumulatedForce{};
    Vec3 accumulatedTorque{};

    double mass{1.0};
    double inverseMass{1.0};
    Vec3 inertiaLocal{};
    Vec3 inverseInertiaLocal{};

    void clearAccumulators() noexcept {
        accumulatedForce = Vec3{};
        accumulatedTorque = Vec3{};
    }

    void applyCentralForce(const Vec3& forceNewtons) noexcept {
        accumulatedForce += forceNewtons;
    }

    void applyTorque(const Vec3& torqueNewtonMeters) noexcept {
        accumulatedTorque += torqueNewtonMeters;
    }

    // Applies forceNewtons at worldPointMeters, generating torque = Cross(worldPoint - position, force).
    void applyForceAtWorldPoint(
        const Vec3& forceNewtons,
        const Vec3& worldPointMeters) noexcept {
        const Vec3 leverWorldMeters = worldPointMeters - position;
        accumulatedForce += forceNewtons;
        accumulatedTorque += math::cross(leverWorldMeters, forceNewtons);
    }

    // Applies world-frame forceNewtons at a point given in body-local coordinates.
    void applyForceAtLocalPoint(
        const Vec3& forceNewtons,
        const Vec3& localPointMeters) noexcept {
        const Vec3 leverWorldMeters = orientation.rotate(localPointMeters);
        accumulatedForce += forceNewtons;
        accumulatedTorque += math::cross(leverWorldMeters, forceNewtons);
    }

    [[nodiscard]] Vec3 velocityAtWorldOffset(const Vec3& leverWorldMeters) const noexcept {
        return linearVelocity + math::cross(angularVelocity, leverWorldMeters);
    }

    [[nodiscard]] Mat3 inverseInertiaWorld() const noexcept {
        const Mat3 rotation = orientation.toMatrix();
        return rotation * Mat3::diagonal(inverseInertiaLocal) * rotation.transpose();
    }

    [[nodiscard]] Mat3 inertiaWorld() const noexcept {
        const Mat3 rotation = orientation.toMatrix();
        return rotation * Mat3::diagonal(inertiaLocal) * rotation.transpose();
    }

    [[nodiscard]] Vec3 worldFromLocal(const Vec3& localPointMeters) const noexcept {
        return position + orientation.rotate(localPointMeters);
    }

    // Applies accumulated force and torque to velocities (including gyroscopic term).
    void integrateVelocities(double dtSeconds) noexcept;

    // Advances position and orientation with the current velocities.
    // Returns false if dtSeconds is invalid or the orientation cannot be normalized.
    [[nodiscard]] bool integratePositions(double dtSeconds) noexcept;

    [[nodiscard]] bool isFiniteState() const noexcept;
};

// Solid box centered on its origin. fullSizeMeters are the edge lengths along body X, Y, Z.
[[nodiscard]] std::optional<RigidBody> makeBoxRigidBody(
    const Vec3& fullSizeMeters,
    double massKg,
    const Vec3& positionMeters,
    const Quaternion& orientation);

} // namespace human_sim::physics
