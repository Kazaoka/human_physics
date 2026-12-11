// physics/multi_limb_balance.hpp
#pragma once

#include "math/vec3.hpp"
#include "physics/balance_metrics.hpp"
#include "physics/world_contact.hpp"

#include <span>
#include <vector>

namespace human_sim::physics {

struct MultiLimbSupportState {
    SupportPolygonState baseSupport{};
    double leftHandNormalForceNewtons{0.0};
    double rightHandNormalForceNewtons{0.0};
    int leftHandContactCount{0};
    int rightHandContactCount{0};
    int elevatedSurfaceContactCount{0}; // 段差・ボックス上面 (colliderId > 0) への接地数
    double meanSupportHeightMeters{0.0};
};

[[nodiscard]] MultiLimbSupportState computeMultiLimbSupportState(
    const math::Vec3& comProjectedFloorMeters,
    std::span<const WorldContactPoint> leftFootContacts,
    std::span<const WorldContactPoint> rightFootContacts,
    std::span<const WorldContactPoint> leftHandContacts,
    std::span<const WorldContactPoint> rightHandContacts,
    double contactSlopMeters) noexcept;

} // namespace human_sim::physics