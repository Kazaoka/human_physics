#include "physics/world_contact.hpp"

#include <algorithm>
#include <cmath>

namespace human_sim::physics {

namespace {

using math::Vec3;

inline Vec3 rotateWorldToLocal(const math::Quaternion& q, const Vec3& v) noexcept {
    return q.conjugate().rotate(v);
}

inline Vec3 applyInverseInertiaWorld(const RigidBody& body, const Vec3& torqueOrAngImpulse) noexcept {
    const Vec3 local = rotateWorldToLocal(body.orientation, torqueOrAngImpulse);
    const Vec3 scaledLocal{
        local.x * body.inverseInertiaLocal.x,
        local.y * body.inverseInertiaLocal.y,
        local.z * body.inverseInertiaLocal.z};
    return body.orientation.rotate(scaledLocal);
}

inline double computeEffectiveMassDenominator(
    const RigidBody& body,
    const Vec3& rWorld,
    const Vec3& dirUnit) noexcept {
    const Vec3 rCrossDir = math::cross(rWorld, dirUnit);
    const Vec3 angTerm = math::cross(applyInverseInertiaWorld(body, rCrossDir), rWorld);
    return body.inverseMass + math::dot(dirUnit, angTerm);
}

inline void applyImpulseAtPoint(
    RigidBody& body,
    const Vec3& impulseWorld,
    const Vec3& rWorld) noexcept {
    if (body.inverseMass <= 0.0) {
        return;
    }
    body.linearVelocity += impulseWorld * body.inverseMass;
    body.angularVelocity += applyInverseInertiaWorld(body, math::cross(rWorld, impulseWorld));
}

} // namespace

WorldContactSolver::SurfaceQueryResult WorldContactSolver::queryClosestSurface(
    const Vec3& worldPoint,
    std::span<const BoxCollider> colliders) const noexcept {
    // 1. まず水平床面 (z = floorZMeters_) との距離を基準にする
    SurfaceQueryResult best{};
    best.colliderId = 0;
    best.surfacePoint = Vec3{worldPoint.x, worldPoint.y, floorZMeters_};
    best.normalWorld = Vec3{0.0, 0.0, 1.0};
    best.surfaceVelocity = Vec3{};
    best.separationMeters = worldPoint.z - floorZMeters_;
    best.effectiveFriction = params_.friction;

    // 2. 各BoxCollider（AABB）との符号付き距離を評価し、最も深く貫通/近接している面を選ぶ
    for (const BoxCollider& box : colliders) {
        const Vec3 rel = worldPoint - box.centerWorldMeters;
        const Vec3 clamped{
            std::clamp(rel.x, -box.halfExtentsMeters.x, box.halfExtentsMeters.x),
            std::clamp(rel.y, -box.halfExtentsMeters.y, box.halfExtentsMeters.y),
            std::clamp(rel.z, -box.halfExtentsMeters.z, box.halfExtentsMeters.z)};
        const Vec3 diff = rel - clamped;
        const double outsideDist = math::length(diff);

        SurfaceQueryResult cand{};
        cand.colliderId = box.colliderId;
        cand.surfaceVelocity = box.linearVelocityMetersPerSecond;
        cand.effectiveFriction = std::max(0.0, params_.friction * box.frictionScale);

        if (outsideDist > 1e-9) {
            // ボックス外側：最接近表面点と外向き法線
            cand.surfacePoint = box.centerWorldMeters + clamped;
            cand.normalWorld = diff * (1.0 / outsideDist);
            cand.separationMeters = outsideDist;
        } else {
            // ボックス内部に貫通：最も浅い脱出軸（6面のうち最小貫通深度）を選択
            const double penX = box.halfExtentsMeters.x - std::abs(rel.x);
            const double penY = box.halfExtentsMeters.y - std::abs(rel.y);
            const double penZ = box.halfExtentsMeters.z - std::abs(rel.z);

            if (penZ <= penX && penZ <= penY) {
                const double signZ = (rel.z >= 0.0) ? 1.0 : -1.0;
                cand.normalWorld = Vec3{0.0, 0.0, signZ};
                cand.surfacePoint = Vec3{
                    worldPoint.x,
                    worldPoint.y,
                    box.centerWorldMeters.z + signZ * box.halfExtentsMeters.z};
                cand.separationMeters = -penZ;
            } else if (penX <= penY) {
                const double signX = (rel.x >= 0.0) ? 1.0 : -1.0;
                cand.normalWorld = Vec3{signX, 0.0, 0.0};
                cand.surfacePoint = Vec3{
                    box.centerWorldMeters.x + signX * box.halfExtentsMeters.x,
                    worldPoint.y,
                    worldPoint.z};
                cand.separationMeters = -penX;
            } else {
                const double signY = (rel.y >= 0.0) ? 1.0 : -1.0;
                cand.normalWorld = Vec3{0.0, signY, 0.0};
                cand.surfacePoint = Vec3{
                    worldPoint.x,
                    box.centerWorldMeters.y + signY * box.halfExtentsMeters.y,
                    worldPoint.z};
                cand.separationMeters = -penY;
            }
        }

        if (cand.separationMeters < best.separationMeters) {
            best = cand;
        }
    }

    return best;
}

void WorldContactSolver::solveBodyContacts(
    RigidBody& body,
    std::span<const Vec3> localSamplePoints,
    std::span<const BoxCollider> colliders,
    double dtSeconds,
    std::vector<WorldContactPoint>& outContacts) const {
    outContacts.clear();
    if (localSamplePoints.empty() || dtSeconds <= 0.0) {
        return;
    }

    outContacts.reserve(localSamplePoints.size());
    for (const Vec3& localPt : localSamplePoints) {
        const Vec3 worldPt = body.worldFromLocal(localPt);
        const SurfaceQueryResult q = queryClosestSurface(worldPt, colliders);
        if (q.separationMeters <= params_.contactDistanceMeters) {
            WorldContactPoint cp{};
            cp.colliderId = q.colliderId;
            cp.worldPosition = worldPt;
            cp.surfacePosition = q.surfacePoint;
            cp.normalWorld = q.normalWorld;
            cp.separationMeters = q.separationMeters;
            outContacts.push_back(cp);
        }
    }

    if (outContacts.empty() || body.inverseMass <= 0.0) {
        return;
    }

    const int subIters = std::max(1, params_.solverIterations);
    const double invDt = 1.0 / dtSeconds;

    for (int iter = 0; iter < subIters; ++iter) {
        for (std::size_t i = 0; i < outContacts.size(); ++i) {
            WorldContactPoint& cp = outContacts[i];
            const Vec3 worldPt = body.worldFromLocal(localSamplePoints[i]);
            const SurfaceQueryResult q = queryClosestSurface(worldPt, colliders);
            cp.worldPosition = worldPt;
            cp.surfacePosition = q.surfacePoint;
            cp.normalWorld = q.normalWorld;
            cp.separationMeters = q.separationMeters;

            if (cp.separationMeters > params_.contactDistanceMeters) {
                continue;
            }

            const Vec3 rWorld = worldPt - body.position;
            const Vec3 pointVel = body.linearVelocity + math::cross(body.angularVelocity, rWorld);
            const Vec3 relVel = pointVel - q.surfaceVelocity;
            const double vn = math::dot(relVel, cp.normalWorld);

            // 1. 法線方向インパルス（貫通補正 + 反発）
            const double penetration = std::max(0.0, -cp.separationMeters - params_.contactSlopMeters);
            const double baumgarteBias = (params_.positionCorrectionBaumgarte * invDt) * penetration;
            const double restitutionBias =
                (vn < -params_.restitutionThresholdMetersPerSecond)
                    ? (-params_.restitution * vn)
                    : 0.0;
            const double desiredVn = std::max(baumgarteBias, restitutionBias);

            const double kNormal = computeEffectiveMassDenominator(body, rWorld, cp.normalWorld);
            if (kNormal > 1e-12) {
                const double rawDeltaJn = (desiredVn - vn) / kNormal;
                const double nextJn = std::max(0.0, cp.normalImpulseNs + rawDeltaJn);
                const double deltaJn = nextJn - cp.normalImpulseNs;
                cp.normalImpulseNs = nextJn;
                cp.normalForceNewtons = cp.normalImpulseNs * invDt;

                if (std::abs(deltaJn) > 0.0) {
                    applyImpulseAtPoint(body, cp.normalWorld * deltaJn, rWorld);
                }
            }

            // 2. クーロン摩擦（法線に直交する接線平面での相対速度を打ち消す）
            const Vec3 updatedPointVel = body.linearVelocity + math::cross(body.angularVelocity, rWorld);
            const Vec3 updatedRelVel = updatedPointVel - q.surfaceVelocity;
            const Vec3 tangentVel =
                updatedRelVel - cp.normalWorld * math::dot(updatedRelVel, cp.normalWorld);
            const double tangentSpeed = math::length(tangentVel);

            if (tangentSpeed > 1e-7 && cp.normalImpulseNs > 0.0) {
                const Vec3 tDir = tangentVel * (1.0 / tangentSpeed);
                const double kTangent = computeEffectiveMassDenominator(body, rWorld, tDir);
                if (kTangent > 1e-12) {
                    const double deltaJt = -tangentSpeed / kTangent;
                    Vec3 nextJt = cp.tangentImpulseNs + tDir * deltaJt;
                    const double maxFrictionImpulse = q.effectiveFriction * cp.normalImpulseNs;
                    const double nextJtMag = math::length(nextJt);
                    if (nextJtMag > maxFrictionImpulse && nextJtMag > 1e-12) {
                        nextJt = nextJt * (maxFrictionImpulse / nextJtMag);
                    }
                    const Vec3 appliedDeltaJt = nextJt - cp.tangentImpulseNs;
                    cp.tangentImpulseNs = nextJt;
                    applyImpulseAtPoint(body, appliedDeltaJt, rWorld);
                }
            }
        }
    }
}

std::vector<FloorContact> WorldContactSolver::toLegacyFloorContacts(
    std::span<const WorldContactPoint> worldContacts) {
    std::vector<FloorContact> legacy;
    legacy.reserve(worldContacts.size());
    for (const auto& wc : worldContacts) {
        FloorContact fc{};
        fc.worldPosition = wc.worldPosition;
        fc.separationMeters = wc.separationMeters;
        fc.normalImpulseNs = wc.normalImpulseNs;
        fc.normalForceNewtons = wc.normalForceNewtons;
        legacy.push_back(fc);
    }
    return legacy;
}

} // namespace human_sim::physics