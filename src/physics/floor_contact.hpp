#pragma once

#include "math/vec3.hpp"
#include "physics/rigid_body.hpp"

#include <vector>

namespace human_sim::physics {

struct FloorContactParams {
    double restitution{0.2};
    double restitutionThresholdMetersPerSecond{0.5};
    double friction{0.6};
    double contactDistanceMeters{0.05};
    double contactSlopMeters{0.0005};
    double positionCorrectionBaumgarte{0.2};
    int solverIterations{10};
};

// Diagnostic data for one body corner that is close to the floor (Z = 0 plane).
struct FloorContact {
    Vec3 worldPosition{};
    Vec3 contactNormal{0.0, 0.0, 1.0};
    double separationMeters{0.0};       // negative means penetration
    double penetrationMeters{0.0};      // >= 0 penetration depth
    double normalImpulseNs{0.0};        // accumulated normal impulse this step [N*s]
    double frictionImpulseNs{0.0};      // magnitude of accumulated tangential impulse [N*s]
    double normalForceNewtons{0.0};     // normalImpulseNs / dtSeconds [N]
    double frictionForceNewtons{0.0};   // frictionImpulseNs / dtSeconds [N]
    double slipSpeedMetersPerSecond{0.0};
};

// Velocity-level sequential-impulse solver for a flat floor at Z = 0.
// Constraints are speculative: a corner may approach the floor as long as it does not
// pass through within the current step. Penetration is pushed out with Baumgarte bias.
class FloorContactSolver {
public:
    explicit FloorContactSolver(const FloorContactParams& params) noexcept;

    // localCorners are the body's vertices in body frame. Modifies body velocities only.
    [[nodiscard]] std::vector<FloorContact> solve(
        RigidBody& body,
        const std::vector<Vec3>& localCorners,
        double dtSeconds) const;

private:
    FloorContactParams params_;
};

} // namespace human_sim::physics
