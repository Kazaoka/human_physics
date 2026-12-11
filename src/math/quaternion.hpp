#pragma once

#include "math/mat3.hpp"
#include "math/numeric.hpp"
#include "math/vec3.hpp"

#include <cmath>
#include <optional>

namespace human_sim::math {

// Quaternion stored as (w, x, y, z). Rotation quaternions must be unit length.
struct Quaternion {
    double w{1.0};
    double x{0.0};
    double y{0.0};
    double z{0.0};

    [[nodiscard]] static constexpr Quaternion identity() noexcept {
        return Quaternion{};
    }

    [[nodiscard]] constexpr Vec3 vectorPart() const noexcept {
        return {x, y, z};
    }

    // Hamilton product. (a * b).rotate(v) == a.rotate(b.rotate(v)).
    [[nodiscard]] constexpr Quaternion operator*(const Quaternion& b) const noexcept {
        return {
            w * b.w - x * b.x - y * b.y - z * b.z,
            w * b.x + x * b.w + y * b.z - z * b.y,
            w * b.y - x * b.z + y * b.w + z * b.x,
            w * b.z + x * b.y - y * b.x + z * b.w};
    }

    [[nodiscard]] constexpr Quaternion conjugate() const noexcept {
        return {w, -x, -y, -z};
    }

    [[nodiscard]] constexpr double normSquared() const noexcept {
        return w * w + x * x + y * y + z * z;
    }

    [[nodiscard]] std::optional<Quaternion> normalized(
        double epsilon = kDegenerateEpsilon) const noexcept {
        const double n = std::sqrt(normSquared());
        if (!std::isfinite(n) || n <= epsilon) {
            return std::nullopt;
        }
        return Quaternion{w / n, x / n, y / n, z / n};
    }

    // Full inverse (conjugate / |q|^2). Returns nullopt for a zero or non-finite quaternion.
    [[nodiscard]] std::optional<Quaternion> inverse(
        double epsilon = kDegenerateEpsilon) const noexcept {
        const double n2 = normSquared();
        if (!std::isfinite(n2) || n2 <= epsilon * epsilon) {
            return std::nullopt;
        }
        const Quaternion c = conjugate();
        return Quaternion{c.w / n2, c.x / n2, c.y / n2, c.z / n2};
    }

    // Rotates v by this unit quaternion: v' = v + 2w(u x v) + 2u x (u x v), u = vector part.
    [[nodiscard]] constexpr Vec3 rotate(const Vec3& v) const noexcept {
        const Vec3 u = vectorPart();
        const Vec3 t = cross(u, v) * 2.0;
        return v + t * w + cross(u, t);
    }

    [[nodiscard]] constexpr Mat3 toMatrix() const noexcept {
        const double xx = x * x;
        const double yy = y * y;
        const double zz = z * z;
        const double xy = x * y;
        const double xz = x * z;
        const double yz = y * z;
        const double wx = w * x;
        const double wy = w * y;
        const double wz = w * z;
        return Mat3{{
            Vec3{1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)},
            Vec3{2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)},
            Vec3{2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)}}};
    }

    // axis need not be normalized; returns nullopt for a zero or non-finite axis/angle.
    [[nodiscard]] static std::optional<Quaternion> fromAxisAngle(
        const Vec3& axis,
        double angleRadians) noexcept {
        if (!std::isfinite(angleRadians)) {
            return std::nullopt;
        }
        const std::optional<Vec3> unitAxis = tryNormalize(axis);
        if (!unitAxis.has_value()) {
            return std::nullopt;
        }
        const double halfAngle = angleRadians * 0.5;
        const double s = std::sin(halfAngle);
        return Quaternion{std::cos(halfAngle), unitAxis->x * s, unitAxis->y * s, unitAxis->z * s};
    }
};

[[nodiscard]] inline bool isFinite(const Quaternion& q) noexcept {
    return isFiniteValue(q.w) && isFiniteValue(q.x) && isFiniteValue(q.y) && isFiniteValue(q.z);
}

[[nodiscard]] inline bool isUnitLength(const Quaternion& q,
                                       double tolerance = kUnitLengthTolerance) noexcept {
    return isFinite(q) && std::abs(q.normSquared() - 1.0) <= tolerance;
}

} // namespace human_sim::math
