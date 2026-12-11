#pragma once

#include "math/numeric.hpp"
#include "math/quaternion.hpp"
#include "math/vec3.hpp"

namespace human_sim::math {

// Rigid transform: local -> parent. p_parent = position + orientation.rotate(p_local).
struct Transform {
    Vec3 position{};
    Quaternion orientation{};

    [[nodiscard]] constexpr Vec3 transformPoint(const Vec3& localPoint) const noexcept {
        return position + orientation.rotate(localPoint);
    }

    // Directions ignore translation.
    [[nodiscard]] constexpr Vec3 transformDirection(const Vec3& localDirection) const noexcept {
        return orientation.rotate(localDirection);
    }

    [[nodiscard]] constexpr Vec3 inverseTransformPoint(const Vec3& parentPoint) const noexcept {
        return orientation.conjugate().rotate(parentPoint - position);
    }

    // this o child: applies child first, then this.
    [[nodiscard]] constexpr Transform compose(const Transform& child) const noexcept {
        return Transform{
            position + orientation.rotate(child.position),
            orientation * child.orientation};
    }

    // Requires a unit orientation (conjugate is then the inverse rotation).
    [[nodiscard]] constexpr Transform inverse() const noexcept {
        const Quaternion invOrientation = orientation.conjugate();
        return Transform{invOrientation.rotate(-position), invOrientation};
    }
};

[[nodiscard]] inline bool isFinite(const Transform& t) noexcept {
    return isFinite(t.position) && isFinite(t.orientation);
}

} // namespace human_sim::math
