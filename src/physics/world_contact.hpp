#pragma once

#include "math/vec3.hpp"
#include "physics/floor_contact.hpp"
#include "physics/rigid_body.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace human_sim::physics {

// 3D環境コライダー（EnvironmentObstacleや段差・壁を物理層へ渡すための構造体）
struct BoxCollider {
    std::int64_t colliderId{0};
    math::Vec3 centerWorldMeters{};
    math::Vec3 halfExtentsMeters{};
    math::Vec3 linearVelocityMetersPerSecond{};
    double frictionScale{1.0};
    bool isWallOrObstacle{true};
};

// 汎用3D接触点データ（床面・ボックス上面・側面すべてを統一表現）
struct WorldContactPoint {
    std::int64_t colliderId{0};          // 0 = 地面 (z = floorZ), >0 = BoxCollider ID
    math::Vec3 worldPosition{};          // ボディ側の世界座標サンプル点
    math::Vec3 surfacePosition{};        // 環境コライダー表面上の最接近点
    math::Vec3 normalWorld{0.0, 0.0, 1.0}; // 環境側からボディ側へ向かう単位法線
    double separationMeters{0.0};        // 負値で貫通、0以下で接触
    double normalImpulseNs{0.0};
    double normalForceNewtons{0.0};
    math::Vec3 tangentImpulseNs{};
};

class WorldContactSolver {
public:
    explicit WorldContactSolver(const FloorContactParams& params = FloorContactParams{}) noexcept
        : params_(params) {}

    void setParams(const FloorContactParams& params) noexcept { params_ = params; }
    [[nodiscard]] const FloorContactParams& params() const noexcept { return params_; }

    void setFloorHeightMeters(double floorZMeters) noexcept { floorZMeters_ = floorZMeters; }
    [[nodiscard]] double floorHeightMeters() const noexcept { return floorZMeters_; }

    // 1つの剛体（足・手・体幹など）のローカルサンプル点群に対し、
    // 地面 + すべてのBoxColliderとの接触・摩擦を解決する。
    // outContacts には今ステップで接触候補となった全点が入る。
    void solveBodyContacts(
        RigidBody& body,
        std::span<const math::Vec3> localSamplePoints,
        std::span<const BoxCollider> colliders,
        double dtSeconds,
        std::vector<WorldContactPoint>& outContacts) const;

    // 既存の FloorContact 配列へ変換するヘルパー（既存メトリクスとの互換用）
    [[nodiscard]] static std::vector<FloorContact> toLegacyFloorContacts(
        std::span<const WorldContactPoint> worldContacts);

private:
    struct SurfaceQueryResult {
        std::int64_t colliderId{0};
        math::Vec3 surfacePoint{};
        math::Vec3 normalWorld{0.0, 0.0, 1.0};
        math::Vec3 surfaceVelocity{};
        double separationMeters{0.0};
        double effectiveFriction{0.8};
    };

    [[nodiscard]] SurfaceQueryResult queryClosestSurface(
        const math::Vec3& worldPoint,
        std::span<const BoxCollider> colliders) const noexcept;

    FloorContactParams params_{};
    double floorZMeters_{0.0};
};

} // namespace human_sim::physics