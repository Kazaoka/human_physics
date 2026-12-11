#pragma once

#include "core/config.hpp"
#include "core/json.hpp"
#include "core/logger.hpp"
#include "math/vec3.hpp"
#include "physics/floor_contact.hpp"
#include "physics/rigid_body.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace human_sim {

enum class DropTestPhase {
    Falling = 0,
    Contact,
    Resting,
    Error
};

[[nodiscard]] std::string_view dropTestPhaseToString(DropTestPhase phase) noexcept;

// Phase 2B: a single box falls under gravity onto the Z = 0 floor and settles.
class DropTestScenario {
public:
    DropTestScenario(const SimulatorConfig& config, Logger& logger);

    void reset();

    // Advances one fixed physics step. No-op when disabled or in the error state.
    void step(double dtSeconds);

    // Phase 2C: triggers an off-center force pulse applied at a body-local point,
    // generating torque = Cross(r, force).
    void triggerDefaultOffCenterForcePulse();
    [[nodiscard]] bool triggerOffCenterForcePulse(
        const math::Vec3& localPointMeters,
        const math::Vec3& forceWorldNewtons,
        double durationSeconds);

    [[nodiscard]] bool hasError() const noexcept { return phase_ == DropTestPhase::Error; }
    [[nodiscard]] const std::string& errorDetail() const noexcept { return errorDetail_; }
    [[nodiscard]] DropTestPhase phase() const noexcept { return phase_; }
    [[nodiscard]] const physics::RigidBody& body() const noexcept { return body_; }
    [[nodiscard]] std::vector<math::Vec3> worldCorners() const;
    [[nodiscard]] double lowestCornerHeightMeters() const;
    [[nodiscard]] double restingHoldElapsedSeconds() const noexcept { return restingHoldElapsedSeconds_; }
    [[nodiscard]] const std::vector<physics::FloorContact>& contacts() const noexcept { return contacts_; }
    [[nodiscard]] bool enabled() const noexcept { return dropConfig_.enabled; }
    [[nodiscard]] bool isOffCenterPulseActive() const noexcept { return offCenterPulseRemainingSeconds_ > 0.0; }
    [[nodiscard]] math::Vec3 lastGeneratedTorqueNm() const noexcept { return lastGeneratedTorqueNm_; }

    [[nodiscard]] JsonValue toJson() const;

private:
    void failWithDiagnostics(const std::string& reason);
    [[nodiscard]] int countTouchingCorners() const;

    SimulatorConfig config_;
    Logger& logger_;
    DropTestConfig dropConfig_;
    physics::FloorContactParams contactParams_;
    physics::FloorContactSolver solver_;
    std::vector<math::Vec3> localCorners_;
    math::Vec3 gravityForce_{};

    physics::RigidBody body_{};
    std::vector<physics::FloorContact> contacts_;
    DropTestPhase phase_{DropTestPhase::Falling};
    double restingHoldElapsedSeconds_{0.0};
    double simulationTimeSeconds_{0.0};
    std::string errorDetail_;

    double offCenterPulseRemainingSeconds_{0.0};
    math::Vec3 offCenterLocalPointMeters_{};
    math::Vec3 offCenterForceNewtons_{};
    math::Vec3 lastApplicationPointWorldMeters_{};
    math::Vec3 lastLeverArmWorldMeters_{};
    math::Vec3 lastGeneratedTorqueNm_{};
};

} // namespace human_sim
