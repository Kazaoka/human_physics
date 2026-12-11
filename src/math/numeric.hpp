#pragma once

#include <cmath>

namespace human_sim::math {

// Pi is needed for degree/radian conversions; all internal angles are radians.
inline constexpr double kPi = 3.14159265358979323846;

// Tolerance used to reject degenerate (near-zero) vectors and matrices.
inline constexpr double kDegenerateEpsilon = 1e-12;

// Tolerance used to decide whether a quaternion is unit length.
inline constexpr double kUnitLengthTolerance = 1e-9;

[[nodiscard]] inline bool isFiniteValue(double value) noexcept {
    return std::isfinite(value);
}

} // namespace human_sim::math
