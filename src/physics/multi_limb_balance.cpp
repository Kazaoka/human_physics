// physics/multi_limb_balance.cpp
#include "physics/multi_limb_balance.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace human_sim::physics {

namespace {

using math::Vec3;

double cross2D(const Vec3& o, const Vec3& a, const Vec3& b) noexcept {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

std::vector<Vec3> buildConvexHullXY(std::vector<Vec3> pts) {
    if (pts.size() <= 1) {
        return pts;
    }
    std::sort(pts.begin(), pts.end(), [](const Vec3& a, const Vec3& b) noexcept {
        if (std::abs(a.x - b.x) > 1e-6) {
            return a.x < b.x;
        }
        return a.y < b.y;
    });

    // 重複点の除去
    std::vector<Vec3> uniquePts;
    uniquePts.reserve(pts.size());
    for (const Vec3& p : pts) {
        if (uniquePts.empty() ||
            std::hypot(p.x - uniquePts.back().x, p.y - uniquePts.back().y) > 1e-4) {
            uniquePts.push_back(p);
        }
    }
    if (uniquePts.size() <= 2) {
        return uniquePts;
    }

    std::vector<Vec3> hull;
    hull.reserve(uniquePts.size() * 2);
    for (const Vec3& p : uniquePts) {
        while (hull.size() >= 2 && cross2D(hull[hull.size() - 2], hull.back(), p) <= 0.0) {
            hull.pop_back();
        }
        hull.push_back(p);
    }
    const std::size_t lowerSize = hull.size();
    for (std::size_t i = uniquePts.size(); i-- > 0;) {
        const Vec3& p = uniquePts[i];
        while (hull.size() > lowerSize && cross2D(hull[hull.size() - 2], hull.back(), p) <= 0.0) {
            hull.pop_back();
        }
        hull.push_back(p);
    }
    hull.pop_back();
    return hull;
}

double distancePointToSegment2D(const Vec3& p, const Vec3& a, const Vec3& b) noexcept {
    const double vx = b.x - a.x;
    const double vy = b.y - a.y;
    const double lenSq = vx * vx + vy * vy;
    if (lenSq <= 1e-12) {
        return std::hypot(p.x - a.x, p.y - a.y);
    }
    const double t = std::clamp(((p.x - a.x) * vx + (p.y - a.y) * vy) / lenSq, 0.0, 1.0);
    const double projX = a.x + t * vx;
    const double projY = a.y + t * vy;
    return std::hypot(p.x - projX, p.y - projY);
}

} // namespace

MultiLimbSupportState computeMultiLimbSupportState(
    const Vec3& comProjectedFloorMeters,
    std::span<const WorldContactPoint> leftFootContacts,
    std::span<const WorldContactPoint> rightFootContacts,
    std::span<const WorldContactPoint> leftHandContacts,
    std::span<const WorldContactPoint> rightHandContacts,
    double contactSlopMeters) noexcept {
    MultiLimbSupportState state{};
    const double threshold = contactSlopMeters + 0.008;

    std::vector<Vec3> supportPoints;
    supportPoints.reserve(
        leftFootContacts.size() + rightFootContacts.size() +
        leftHandContacts.size() + rightHandContacts.size());

    double heightSum = 0.0;
    auto collectLimb = [&](
        std::span<const WorldContactPoint> contacts,
        double& outForceN,
        int& outCount) {
        for (const auto& c : contacts) {
            // 垂直壁 (normal.z <= 0.5) は支持基底面ではなく横方向反力として扱う
            if (c.separationMeters <= threshold && c.normalWorld.z > 0.5) {
                outForceN += std::max(0.0, c.normalForceNewtons);
                ++outCount;
                if (c.colliderId > 0) {
                    ++state.elevatedSurfaceContactCount;
                }
                heightSum += c.surfacePosition.z;
                supportPoints.push_back(Vec3{c.worldPosition.x, c.worldPosition.y, 0.0});
            }
        }
    };

    collectLimb(
        leftFootContacts,
        state.baseSupport.leftFootNormalForceNewtons,
        state.baseSupport.leftContactCount);
    collectLimb(
        rightFootContacts,
        state.baseSupport.rightFootNormalForceNewtons,
        state.baseSupport.rightContactCount);
    collectLimb(
        leftHandContacts,
        state.leftHandNormalForceNewtons,
        state.leftHandContactCount);
    collectLimb(
        rightHandContacts,
        state.rightHandNormalForceNewtons,
        state.rightHandContactCount);

    const double totalVerticalN =
        state.baseSupport.leftFootNormalForceNewtons +
        state.baseSupport.rightFootNormalForceNewtons +
        state.leftHandNormalForceNewtons +
        state.rightHandNormalForceNewtons;

    if (totalVerticalN > 1e-6) {
        state.baseSupport.leftLoadRatio =
            state.baseSupport.leftFootNormalForceNewtons / totalVerticalN;
        state.baseSupport.rightLoadRatio =
            state.baseSupport.rightFootNormalForceNewtons / totalVerticalN;
    }

    if (supportPoints.empty()) {
        state.baseSupport.hasSupport = false;
        state.baseSupport.isComInsideSupport = false;
        state.baseSupport.stabilityMarginMeters = -1.0;
        return state;
    }

    state.baseSupport.hasSupport = true;
    state.meanSupportHeightMeters = heightSum / static_cast<double>(supportPoints.size());
    state.baseSupport.hullVerticesFloorMeters = buildConvexHullXY(std::move(supportPoints));

    const auto& hull = state.baseSupport.hullVerticesFloorMeters;
    if (hull.size() == 1) {
        state.baseSupport.isComInsideSupport = false;
        state.baseSupport.stabilityMarginMeters =
            -std::hypot(comProjectedFloorMeters.x - hull[0].x, comProjectedFloorMeters.y - hull[0].y);
        return state;
    }
    if (hull.size() == 2) {
        state.baseSupport.isComInsideSupport = false;
        state.baseSupport.stabilityMarginMeters =
            -distancePointToSegment2D(comProjectedFloorMeters, hull[0], hull[1]);
        return state;
    }

    bool inside = true;
    double minEdgeDist = std::numeric_limits<double>::max();
    for (std::size_t i = 0; i < hull.size(); ++i) {
        const Vec3& a = hull[i];
        const Vec3& b = hull[(i + 1) % hull.size()];
        if (cross2D(a, b, comProjectedFloorMeters) < 0.0) {
            inside = false;
        }
        minEdgeDist = std::min(minEdgeDist, distancePointToSegment2D(comProjectedFloorMeters, a, b));
    }

    state.baseSupport.isComInsideSupport = inside;
    state.baseSupport.stabilityMarginMeters = inside ? minEdgeDist : -minEdgeDist;
    return state;
}

} // namespace human_sim::physics