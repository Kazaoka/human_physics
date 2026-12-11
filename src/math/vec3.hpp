#pragma once

#include "math/numeric.hpp"

#include <cmath>
#include <cstddef>
#include <optional>

namespace human_sim::math {

// Right-handed frame: +X forward, +Y right, +Z up.
struct Vec3 {
    double x{0.0};
    double y{0.0};
    double z{0.0};

    [[nodiscard]] constexpr Vec3 operator+(const Vec3& rhs) const noexcept {
        return {x + rhs.x, y + rhs.y, z + rhs.z};
    }
    [[nodiscard]] constexpr Vec3 operator-(const Vec3& rhs) const noexcept {
        return {x - rhs.x, y - rhs.y, z - rhs.z};
    }
    [[nodiscard]] constexpr Vec3 operator-() const noexcept {
        return {-x, -y, -z};
    }
    [[nodiscard]] constexpr Vec3 operator*(double scalar) const noexcept {
        return {x * scalar, y * scalar, z * scalar};
    }
    [[nodiscard]] constexpr Vec3 operator/(double scalar) const noexcept {
        return {x / scalar, y / scalar, z / scalar};
    }

    [[nodiscard]] constexpr double operator[](std::size_t index) const noexcept {
        return index == 0 ? x : (index == 1 ? y : z);
    }

    constexpr Vec3& operator+=(const Vec3& rhs) noexcept {
        x += rhs.x;
        y += rhs.y;
        z += rhs.z;
        return *this;
    }
    constexpr Vec3& operator-=(const Vec3& rhs) noexcept {
        x -= rhs.x;
        y -= rhs.y;
        z -= rhs.z;
        return *this;
    }
    constexpr Vec3& operator*=(double scalar) noexcept {
        x *= scalar;
        y *= scalar;
        z *= scalar;
        return *this;
    }
};

[[nodiscard]] constexpr Vec3 operator*(double scalar, const Vec3& v) noexcept {
    return v * scalar;
}

[[nodiscard]] constexpr double dot(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

[[nodiscard]] constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x};
}

[[nodiscard]] constexpr double lengthSquared(const Vec3& v) noexcept {
    return dot(v, v);
}

[[nodiscard]] inline double length(const Vec3& v) noexcept {
    return std::sqrt(lengthSquared(v));
}

// Returns nullopt for non-finite or near-zero input instead of producing NaN/Infinity.
[[nodiscard]] inline std::optional<Vec3> tryNormalize(
    const Vec3& v,
    double epsilon = kDegenerateEpsilon) noexcept {
    const double len = length(v);
    if (!std::isfinite(len) || len <= epsilon) {
        return std::nullopt;
    }
    return v / len;
}

[[nodiscard]] inline bool isFinite(const Vec3& v) noexcept {
    return isFiniteValue(v.x) && isFiniteValue(v.y) && isFiniteValue(v.z);
}

} // namespace human_sim::math
