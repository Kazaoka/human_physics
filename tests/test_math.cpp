#include "math/mat3.hpp"
#include "math/numeric.hpp"
#include "math/quaternion.hpp"
#include "math/transform.hpp"
#include "math/vec3.hpp"
#include "test_harness.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {

using human_sim::math::Mat3;
using human_sim::math::Quaternion;
using human_sim::math::Transform;
using human_sim::math::Vec3;
using human_sim::test::nearlyEqual;

constexpr double kTestTolerance = 1e-9;

bool nearlyEqual(const Vec3& a, const Vec3& b, double tol = kTestTolerance) {
    return nearlyEqual(a.x, b.x, tol) && nearlyEqual(a.y, b.y, tol) && nearlyEqual(a.z, b.z, tol);
}

bool nearlyEqual(const Mat3& a, const Mat3& b, double tol = kTestTolerance) {
    for (std::size_t r = 0; r < 3; ++r) {
        if (!nearlyEqual(a.rows[r], b.rows[r], tol)) {
            return false;
        }
    }
    return true;
}

bool nearlyEqual(const Quaternion& a, const Quaternion& b, double tol = kTestTolerance) {
    return nearlyEqual(a.w, b.w, tol) && nearlyEqual(a.x, b.x, tol) &&
           nearlyEqual(a.y, b.y, tol) && nearlyEqual(a.z, b.z, tol);
}

void testVec3Operations() {
    const Vec3 a{1.0, 2.0, 3.0};
    const Vec3 b{4.0, 5.0, 6.0};

    TEST_CHECK(nearlyEqual(a + b, Vec3{5.0, 7.0, 9.0}));
    TEST_CHECK(nearlyEqual(b - a, Vec3{3.0, 3.0, 3.0}));
    TEST_CHECK(nearlyEqual(a * 2.0, Vec3{2.0, 4.0, 6.0}));
    TEST_CHECK(nearlyEqual(0.5 * b, Vec3{2.0, 2.5, 3.0}));
    TEST_CHECK(nearlyEqual(-a, Vec3{-1.0, -2.0, -3.0}));
    TEST_CHECK(nearlyEqual(b / 2.0, Vec3{2.0, 2.5, 3.0}));

    TEST_CHECK(nearlyEqual(human_sim::math::dot(a, b), 32.0));
    TEST_CHECK(nearlyEqual(human_sim::math::dot(a, b), human_sim::math::dot(b, a)));

    const Vec3 x{1.0, 0.0, 0.0};
    const Vec3 y{0.0, 1.0, 0.0};
    const Vec3 z{0.0, 0.0, 1.0};
    TEST_CHECK(nearlyEqual(human_sim::math::cross(x, y), z));
    TEST_CHECK(nearlyEqual(human_sim::math::cross(y, z), x));
    TEST_CHECK(nearlyEqual(human_sim::math::cross(z, x), y));
    TEST_CHECK(nearlyEqual(human_sim::math::cross(y, x), -z));
    // Cross product is orthogonal to both inputs.
    const Vec3 c = human_sim::math::cross(a, b);
    TEST_CHECK(nearlyEqual(human_sim::math::dot(c, a), 0.0));
    TEST_CHECK(nearlyEqual(human_sim::math::dot(c, b), 0.0));

    TEST_CHECK(nearlyEqual(human_sim::math::length(Vec3{3.0, 4.0, 0.0}), 5.0));
    TEST_CHECK(nearlyEqual(human_sim::math::lengthSquared(Vec3{3.0, 4.0, 0.0}), 25.0));

    const auto unit = human_sim::math::tryNormalize(Vec3{0.0, 0.0, 5.0});
    TEST_CHECK(unit.has_value());
    TEST_CHECK(unit.has_value() && nearlyEqual(*unit, z));
    TEST_CHECK(!human_sim::math::tryNormalize(Vec3{0.0, 0.0, 0.0}).has_value());
    TEST_CHECK(!human_sim::math::tryNormalize(Vec3{std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0}).has_value());
}

void testMat3Operations() {
    const Mat3 identity = Mat3::identity();
    const Vec3 v{1.5, -2.0, 0.25};
    TEST_CHECK(nearlyEqual(identity * v, v));
    TEST_CHECK(nearlyEqual(identity.determinant(), 1.0));

    const Mat3 m{{Vec3{2.0, 0.0, 1.0}, Vec3{1.0, 3.0, 0.0}, Vec3{0.0, 1.0, 4.0}}};
    // det = 2*(12-0) - 0 + 1*(1-0) = 25
    TEST_CHECK(nearlyEqual(m.determinant(), 25.0));

    const Mat3 mt = m.transpose();
    TEST_CHECK(nearlyEqual(mt.rows[0], Vec3{2.0, 1.0, 0.0}));
    TEST_CHECK(nearlyEqual(mt.transpose(), m));

    // (M N) v == M (N v)
    const Mat3 n{{Vec3{0.0, 1.0, 0.0}, Vec3{-1.0, 0.0, 0.0}, Vec3{0.0, 0.0, 2.0}}};
    TEST_CHECK(nearlyEqual((m * n) * v, m * (n * v)));

    const auto inv = m.inverse();
    TEST_CHECK(inv.has_value());
    if (inv.has_value()) {
        TEST_CHECK(nearlyEqual(m * *inv, identity));
        TEST_CHECK(nearlyEqual(*inv * m, identity));
    }

    const Mat3 singular{{Vec3{1.0, 2.0, 3.0}, Vec3{2.0, 4.0, 6.0}, Vec3{0.0, 0.0, 1.0}}};
    TEST_CHECK(!singular.inverse().has_value());

    const Mat3 diag = Mat3::diagonal(Vec3{2.0, 3.0, 4.0});
    TEST_CHECK(nearlyEqual(diag * Vec3{1.0, 1.0, 1.0}, Vec3{2.0, 3.0, 4.0}));
}

void testQuaternionRotation() {
    const Quaternion identity = Quaternion::identity();
    const Vec3 v{0.3, -1.2, 2.0};
    TEST_CHECK(nearlyEqual(identity.rotate(v), v));

    const auto quarterZ = Quaternion::fromAxisAngle(Vec3{0.0, 0.0, 2.0}, human_sim::math::kPi / 2.0);
    TEST_CHECK(quarterZ.has_value());
    if (quarterZ.has_value()) {
        // 90 degrees about +Z: X -> Y.
        TEST_CHECK(nearlyEqual(quarterZ->rotate(Vec3{1.0, 0.0, 0.0}), Vec3{0.0, 1.0, 0.0}));
        TEST_CHECK(nearlyEqual(quarterZ->rotate(Vec3{0.0, 1.0, 0.0}), Vec3{-1.0, 0.0, 0.0}));
        TEST_CHECK(nearlyEqual(quarterZ->rotate(Vec3{0.0, 0.0, 1.0}), Vec3{0.0, 0.0, 1.0}));
        TEST_CHECK(human_sim::math::isUnitLength(*quarterZ));

        // Rotation preserves length.
        TEST_CHECK(nearlyEqual(human_sim::math::length(quarterZ->rotate(v)), human_sim::math::length(v)));

        // Quaternion-to-matrix agrees with direct rotation.
        TEST_CHECK(nearlyEqual(quarterZ->toMatrix() * v, quarterZ->rotate(v)));

        // Inverse undoes the rotation.
        const auto inv = quarterZ->inverse();
        TEST_CHECK(inv.has_value());
        if (inv.has_value()) {
            TEST_CHECK(nearlyEqual((*quarterZ * *inv), identity));
            TEST_CHECK(nearlyEqual(inv->rotate(quarterZ->rotate(v)), v));
        }
    }

    // Composition order: (a * b).rotate(v) == a.rotate(b.rotate(v)).
    const auto rotX = Quaternion::fromAxisAngle(Vec3{1.0, 0.0, 0.0}, 0.7);
    const auto rotY = Quaternion::fromAxisAngle(Vec3{0.0, 1.0, 0.0}, -1.1);
    TEST_CHECK(rotX.has_value() && rotY.has_value());
    if (rotX.has_value() && rotY.has_value()) {
        const Quaternion composed = *rotX * *rotY;
        TEST_CHECK(nearlyEqual(composed.rotate(v), rotX->rotate(rotY->rotate(v))));
        TEST_CHECK(nearlyEqual(composed.toMatrix(), rotX->toMatrix() * rotY->toMatrix()));
    }

    // Axis does not need to be normalized.
    const auto scaledAxis = Quaternion::fromAxisAngle(Vec3{0.0, 0.0, 10.0}, human_sim::math::kPi / 2.0);
    TEST_CHECK(scaledAxis.has_value() && quarterZ.has_value() && nearlyEqual(*scaledAxis, *quarterZ));

    TEST_CHECK(!Quaternion::fromAxisAngle(Vec3{0.0, 0.0, 0.0}, 1.0).has_value());
    TEST_CHECK(!Quaternion::fromAxisAngle(Vec3{0.0, 0.0, 1.0}, std::numeric_limits<double>::infinity()).has_value());
}

void testQuaternionNormalizationAfterDrift() {
    // Repeated composition accumulates numerical drift; normalization must restore unit length.
    const auto step = Quaternion::fromAxisAngle(Vec3{0.2, 0.5, 0.8}, 0.01);
    TEST_CHECK(step.has_value());
    if (!step.has_value()) {
        return;
    }
    Quaternion accumulated = Quaternion::identity();
    for (int i = 0; i < 100000; ++i) {
        accumulated = accumulated * *step;
    }
    const auto normalized = accumulated.normalized();
    TEST_CHECK(normalized.has_value());
    TEST_CHECK(normalized.has_value() && human_sim::math::isUnitLength(*normalized, 1e-12));

    const Quaternion zeroQuaternion{0.0, 0.0, 0.0, 0.0};
    TEST_CHECK(!zeroQuaternion.normalized().has_value());
    TEST_CHECK(!zeroQuaternion.inverse().has_value());
}

void testTransformOperations() {
    const auto rot = Quaternion::fromAxisAngle(Vec3{0.0, 0.0, 1.0}, human_sim::math::kPi / 2.0);
    TEST_CHECK(rot.has_value());
    if (!rot.has_value()) {
        return;
    }
    const Transform parent{Vec3{1.0, 2.0, 0.0}, *rot};

    // Point: rotate then translate.
    TEST_CHECK(nearlyEqual(parent.transformPoint(Vec3{1.0, 0.0, 0.0}), Vec3{1.0, 3.0, 0.0}));
    // Direction ignores translation.
    TEST_CHECK(nearlyEqual(parent.transformDirection(Vec3{1.0, 0.0, 0.0}), Vec3{0.0, 1.0, 0.0}));

    // Round trip local -> parent -> local.
    const Vec3 localPoint{0.4, -0.7, 1.3};
    TEST_CHECK(nearlyEqual(parent.inverseTransformPoint(parent.transformPoint(localPoint)), localPoint));

    // Transform inverse.
    const Transform inv = parent.inverse();
    TEST_CHECK(nearlyEqual(inv.transformPoint(parent.transformPoint(localPoint)), localPoint));
    TEST_CHECK(nearlyEqual(parent.transformPoint(inv.transformPoint(localPoint)), localPoint));

    // Composition: (parent o child) applied to p == parent applied to (child applied to p).
    const Transform child{Vec3{0.0, 0.5, 0.0}, *Quaternion::fromAxisAngle(Vec3{1.0, 0.0, 0.0}, 0.3)};
    const Transform composed = parent.compose(child);
    TEST_CHECK(nearlyEqual(composed.transformPoint(localPoint),
                           parent.transformPoint(child.transformPoint(localPoint))));
    TEST_CHECK(human_sim::math::isUnitLength(composed.orientation));
}

void testFiniteValidation() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    TEST_CHECK(human_sim::math::isFiniteValue(1.0));
    TEST_CHECK(!human_sim::math::isFiniteValue(nan));
    TEST_CHECK(!human_sim::math::isFiniteValue(inf));

    TEST_CHECK(human_sim::math::isFinite(Vec3{1.0, 2.0, 3.0}));
    TEST_CHECK(!human_sim::math::isFinite(Vec3{1.0, nan, 3.0}));
    TEST_CHECK(!human_sim::math::isFinite(Vec3{inf, 0.0, 0.0}));

    TEST_CHECK(human_sim::math::isFinite(Mat3::identity()));
    TEST_CHECK(!human_sim::math::isFinite(Mat3::diagonal(Vec3{1.0, -inf, 1.0})));

    TEST_CHECK(human_sim::math::isFinite(Quaternion::identity()));
    TEST_CHECK(!human_sim::math::isFinite(Quaternion{nan, 0.0, 0.0, 0.0}));
    TEST_CHECK(!human_sim::math::isUnitLength(Quaternion{2.0, 0.0, 0.0, 0.0}));

    TEST_CHECK(human_sim::math::isFinite(Transform{}));
    TEST_CHECK(!human_sim::math::isFinite(Transform{Vec3{0.0, 0.0, inf}, Quaternion::identity()}));
}

} // namespace

int main() {
    std::cout << "Running Phase 2A math unit tests...\n";

    testVec3Operations();
    testMat3Operations();
    testQuaternionRotation();
    testQuaternionNormalizationAfterDrift();
    testTransformOperations();
    testFiniteValidation();

    return human_sim::test::finishTestSuite("Phase 2A math");
}
