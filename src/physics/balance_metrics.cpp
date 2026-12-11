#include "physics/balance_metrics.hpp"
#include "math/numeric.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace human_sim::physics {

namespace {

// 2D cross product (b - a) x (c - a) in the XY plane. Positive for a left turn (CCW).
double cross2D(const Vec3& a, const Vec3& b, const Vec3& c) noexcept {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

double distancePointToSegment2D(const Vec3& p, const Vec3& a, const Vec3& b) noexcept {
    const double dx = b.x - a.x;
    const double dy = b.y - a.y;
    const double lenSq = dx * dx + dy * dy;
    if (lenSq <= math::kDegenerateEpsilon) {
        return std::hypot(p.x - a.x, p.y - a.y);
    }
    const double t = std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / lenSq, 0.0, 1.0);
    const double projX = a.x + t * dx;
    const double projY = a.y + t * dy;
    return std::hypot(p.x - projX, p.y - projY);
}

// Monotone-chain 2D convex hull in the XY plane. Returns CCW vertices without duplicate endpoint.
std::vector<Vec3> computeConvexHull2D(std::vector<Vec3> points) {
    if (points.empty()) {
        return {};
    }
    std::sort(points.begin(), points.end(), [](const Vec3& a, const Vec3& b) {
        if (std::abs(a.x - b.x) > 1e-9) {
            return a.x < b.x;
        }
        return a.y < b.y;
    });
    points.erase(
        std::unique(points.begin(), points.end(), [](const Vec3& a, const Vec3& b) {
            return std::hypot(a.x - b.x, a.y - b.y) < 1e-6;
        }),
        points.end());

    if (points.size() <= 2) {
        return points;
    }

    std::vector<Vec3> hull;
    hull.reserve(points.size() * 2);

    // Lower hull
    for (const Vec3& pt : points) {
        while (hull.size() >= 2 &&
               cross2D(hull[hull.size() - 2], hull.back(), pt) <= 1e-12) {
            hull.pop_back();
        }
        hull.push_back(pt);
    }

    // Upper hull
    const std::size_t lowerSize = hull.size();
    for (std::size_t i = points.size() - 1; i > 0; --i) {
        const Vec3& pt = points[i - 1];
        while (hull.size() > lowerSize &&
               cross2D(hull[hull.size() - 2], hull.back(), pt) <= 1e-12) {
            hull.pop_back();
        }
        hull.push_back(pt);
    }

    hull.pop_back();
    return hull;
}

} // namespace

CenterOfMassState computeCenterOfMass(std::span<const RigidBody> bodies) noexcept {
    CenterOfMassState result{};
    Vec3 weightedPos{};
    Vec3 weightedVel{};
    double totalMass = 0.0;

    for (const RigidBody& body : bodies) {
        if (body.mass > 0.0 && std::isfinite(body.mass)) {
            totalMass += body.mass;
            weightedPos += body.position * body.mass;
            weightedVel += body.linearVelocity * body.mass;
        }
    }

    if (totalMass > math::kDegenerateEpsilon) {
        result.totalMassKg = totalMass;
        result.positionMeters = weightedPos / totalMass;
        result.velocityMetersPerSecond = weightedVel / totalMass;
        result.projectedFloorPositionMeters =
            Vec3{result.positionMeters.x, result.positionMeters.y, 0.0};
    }
    return result;
}

SupportPolygonState computeSupportPolygonAndLoads(
    const Vec3& projectedComMeters,
    std::span<const FloorContact> leftFootContacts,
    std::span<const FloorContact> rightFootContacts,
    double contactSlopMeters) noexcept {
    SupportPolygonState state{};
    const double activeSeparationLimit = contactSlopMeters + 0.008;

    std::vector<Vec3> supportPoints;
    supportPoints.reserve(leftFootContacts.size() + rightFootContacts.size());

    for (const FloorContact& c : leftFootContacts) {
        state.leftFootNormalForceNewtons += c.normalForceNewtons;
        if (c.separationMeters <= activeSeparationLimit) {
            ++state.leftContactCount;
            supportPoints.push_back(Vec3{c.worldPosition.x, c.worldPosition.y, 0.0});
        }
    }
    for (const FloorContact& c : rightFootContacts) {
        state.rightFootNormalForceNewtons += c.normalForceNewtons;
        if (c.separationMeters <= activeSeparationLimit) {
            ++state.rightContactCount;
            supportPoints.push_back(Vec3{c.worldPosition.x, c.worldPosition.y, 0.0});
        }
    }

    state.totalNormalForceNewtons =
        state.leftFootNormalForceNewtons + state.rightFootNormalForceNewtons;
    if (state.totalNormalForceNewtons > 1e-6) {
        state.leftLoadRatio = state.leftFootNormalForceNewtons / state.totalNormalForceNewtons;
        state.rightLoadRatio = state.rightFootNormalForceNewtons / state.totalNormalForceNewtons;
    }

    state.hullVerticesFloorMeters = computeConvexHull2D(std::move(supportPoints));
    const std::size_t n = state.hullVerticesFloorMeters.size();
    if (n == 0) {
        state.hasSupport = false;
        state.isComInsideSupport = false;
        state.stabilityMarginMeters = -1.0;
        return state;
    }

    state.hasSupport = true;
    const Vec3 p{projectedComMeters.x, projectedComMeters.y, 0.0};

    if (n == 1) {
        const double d = std::hypot(
            p.x - state.hullVerticesFloorMeters[0].x,
            p.y - state.hullVerticesFloorMeters[0].y);
        state.isComInsideSupport = (d < 1e-4);
        state.stabilityMarginMeters = -d;
        return state;
    }

    if (n == 2) {
        const double d = distancePointToSegment2D(
            p, state.hullVerticesFloorMeters[0], state.hullVerticesFloorMeters[1]);
        state.isComInsideSupport = (d < 1e-4);
        state.stabilityMarginMeters = -d;
        return state;
    }

    bool inside = true;
    double minEdgeDistance = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        const Vec3& a = state.hullVerticesFloorMeters[i];
        const Vec3& b = state.hullVerticesFloorMeters[(i + 1) % n];
        if (cross2D(a, b, p) < -1e-9) {
            inside = false;
        }
        minEdgeDistance = std::min(minEdgeDistance, distancePointToSegment2D(p, a, b));
    }

    state.isComInsideSupport = inside;
    state.stabilityMarginMeters = inside ? minEdgeDistance : -minEdgeDistance;
    return state;
}

} // namespace human_sim::physics
