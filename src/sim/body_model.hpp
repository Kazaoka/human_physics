#pragma once

#include "core/config.hpp"
#include "math/vec3.hpp"

#include <array>
#include <string>
#include <vector>

namespace human_sim {

using Vec3Meters = math::Vec3;

// Right-handed frame: +X forward, +Y right, +Z up. Floor is Z = 0.
struct BodySegment {
    std::string name{};
    Vec3Meters start{};
    Vec3Meters end{};
    double halfThicknessMeters{0.0};

    // Optional oriented box taken from the rigid body: center, world-space unit axes and
    // half extents along those axes. Used so that rendering shows the body's full rotation.
    bool hasFrame{false};
    Vec3Meters center{};
    std::array<Vec3Meters, 3> axes{};
    Vec3Meters halfExtents{};
};

struct BodyJoint {
    std::string name{};
    Vec3Meters position{};
};

struct BodyPose {
    std::vector<BodySegment> segments{};
    std::vector<BodyJoint> joints{};
};

// Builds the static upright neutral pose from configured body dimensions.
// This is kinematic geometry only; no dynamics are involved in Phase 1.
[[nodiscard]] BodyPose buildUprightBodyPose(const BodyDimensionsConfig& dimensions);

} // namespace human_sim
