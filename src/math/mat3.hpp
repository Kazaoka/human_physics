#pragma once

#include "math/numeric.hpp"
#include "math/vec3.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>

namespace human_sim::math {

// Row-major 3x3 matrix. rows[r] holds row r.
struct Mat3 {
    std::array<Vec3, 3> rows{
        Vec3{1.0, 0.0, 0.0},
        Vec3{0.0, 1.0, 0.0},
        Vec3{0.0, 0.0, 1.0}};

    [[nodiscard]] static constexpr Mat3 identity() noexcept {
        return Mat3{};
    }

    [[nodiscard]] static constexpr Mat3 diagonal(const Vec3& d) noexcept {
        return Mat3{{Vec3{d.x, 0.0, 0.0}, Vec3{0.0, d.y, 0.0}, Vec3{0.0, 0.0, d.z}}};
    }

    [[nodiscard]] constexpr double operator()(std::size_t row, std::size_t col) const noexcept {
        return rows[row][col];
    }

    [[nodiscard]] constexpr Vec3 column(std::size_t c) const noexcept {
        return {rows[0][c], rows[1][c], rows[2][c]};
    }

    [[nodiscard]] constexpr Vec3 operator*(const Vec3& v) const noexcept {
        return {dot(rows[0], v), dot(rows[1], v), dot(rows[2], v)};
    }

    [[nodiscard]] constexpr Mat3 operator*(const Mat3& rhs) const noexcept {
        Mat3 out{};
        for (std::size_t r = 0; r < 3; ++r) {
            for (std::size_t c = 0; c < 3; ++c) {
                out.setAt(r, c, dot(rows[r], rhs.column(c)));
            }
        }
        return out;
    }

    [[nodiscard]] constexpr Mat3 operator+(const Mat3& rhs) const noexcept {
        Mat3 out{};
        for (std::size_t r = 0; r < 3; ++r) {
            out.rows[r] = rows[r] + rhs.rows[r];
        }
        return out;
    }

    [[nodiscard]] constexpr Mat3 operator*(double scalar) const noexcept {
        Mat3 out{};
        for (std::size_t r = 0; r < 3; ++r) {
            out.rows[r] = rows[r] * scalar;
        }
        return out;
    }

    [[nodiscard]] constexpr Mat3 transpose() const noexcept {
        Mat3 out{};
        for (std::size_t r = 0; r < 3; ++r) {
            for (std::size_t c = 0; c < 3; ++c) {
                out.setAt(r, c, rows[c][r]);
            }
        }
        return out;
    }

    [[nodiscard]] constexpr double determinant() const noexcept {
        return dot(rows[0], cross(rows[1], rows[2]));
    }

    // Returns nullopt when the matrix is singular (|det| <= epsilon) or non-finite.
    [[nodiscard]] std::optional<Mat3> inverse(double epsilon = kDegenerateEpsilon) const noexcept {
        const double det = determinant();
        if (!std::isfinite(det) || std::abs(det) <= epsilon) {
            return std::nullopt;
        }
        // Columns of M^-1 are (r1 x r2), (r2 x r0), (r0 x r1) divided by det.
        const Mat3 columnsAsRows{{cross(rows[1], rows[2]), cross(rows[2], rows[0]), cross(rows[0], rows[1])}};
        return columnsAsRows.transpose() * (1.0 / det);
    }

    constexpr void setAt(std::size_t r, std::size_t c, double value) noexcept {
        if (c == 0) {
            rows[r].x = value;
        } else if (c == 1) {
            rows[r].y = value;
        } else {
            rows[r].z = value;
        }
    }
};

[[nodiscard]] inline bool isFinite(const Mat3& m) noexcept {
    return isFinite(m.rows[0]) && isFinite(m.rows[1]) && isFinite(m.rows[2]);
}

} // namespace human_sim::math
