#pragma once

#include "math/vec3.hpp"
#include "physics/floor_contact.hpp"
#include "physics/rigid_body.hpp"

#include <span>
#include <vector>

namespace human_sim::physics {

struct CenterOfMassState {
    double totalMassKg{0.0};
    Vec3 positionMeters{};
    Vec3 velocityMetersPerSecond{};
    Vec3 projectedFloorPositionMeters{};
};

struct SupportPolygonState {
    // Counter-clockwise 2D convex hull vertices on the floor (z = 0).
    std::vector<Vec3> hullVerticesFloorMeters{};
    bool hasSupport{false};
    bool isComInsideSupport{false};
    // Signed distance from projected COM to the nearest hull edge (+ inside, - outside).
    double stabilityMarginMeters{0.0};
    double leftFootNormalForceNewtons{0.0};
    double rightFootNormalForceNewtons{0.0};
    double totalNormalForceNewtons{0.0};
    double leftLoadRatio{0.0};
    double rightLoadRatio{0.0};
    int leftContactCount{0};
    int rightContactCount{0};
};

// Computes mass-weighted Center of Mass, COM velocity, and floor projection (Z = 0).
[[nodiscard]] CenterOfMassState computeCenterOfMass(
    std::span<const RigidBody> bodies) noexcept;

// Computes the 2D convex hull of active floor contact points, signed stability margin
// for the projected COM, and Left/Right foot normal load distribution.
[[nodiscard]] SupportPolygonState computeSupportPolygonAndLoads(
    const Vec3& projectedComMeters,
    std::span<const FloorContact> leftFootContacts,
    std::span<const FloorContact> rightFootContacts,
    double contactSlopMeters) noexcept;

} // namespace human_sim::physics
