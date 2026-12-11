#pragma once

#include "core/config.hpp"
#include "core/json.hpp"
#include "core/logger.hpp"
#include "math/vec3.hpp"
#include "physics/balance_metrics.hpp"
#include "physics/floor_contact.hpp"
#include "physics/revolute_joint.hpp"
#include "physics/rigid_body.hpp"

#include <array>
#include <string>
#include <vector>

namespace human_sim {

enum class LowerBodyMode {
    SymmetricStance = 0,
    ShiftLeft,
    ShiftRight,
    LiftRightLeg
};

// Phase 2F: Lower Body scenario (Pelvis + Left Leg + Right Leg).
// Computes Center of Mass, Support Polygon, Stability Margin, and Left/Right Foot Load.
class LowerBodyScenario {
public:
    LowerBodyScenario(const SimulatorConfig& config, Logger& logger);

    void reset();
    void step(double dtSeconds);

    void setMode(LowerBodyMode mode) noexcept;
    [[nodiscard]] LowerBodyMode mode() const noexcept { return mode_; }

    [[nodiscard]] bool enabled() const noexcept { return lbConfig_.enabled; }
    [[nodiscard]] bool hasError() const noexcept { return hasError_; }
    [[nodiscard]] const std::string& errorDetail() const noexcept { return errorDetail_; }

    [[nodiscard]] const physics::CenterOfMassState& centerOfMass() const noexcept {
        return comState_;
    }
    [[nodiscard]] const physics::SupportPolygonState& supportPolygon() const noexcept {
        return supportState_;
    }

    [[nodiscard]] JsonValue toJson() const;

private:
    void applyModeTargets() noexcept;
    void refreshBalanceMetrics() noexcept;
    void failWithDiagnostics(const std::string& reason);

    SimulatorConfig config_;
    Logger& logger_;
    LowerBodyTestConfig lbConfig_;
    LowerBodyMode mode_{LowerBodyMode::SymmetricStance};
    double targetPelvisShiftXMeters_{0.0};
    double targetPelvisShiftYMeters_{0.0};

    // Bodies: 0=Pelvis, 1=UpperLegLeft, 2=LowerLegLeft, 3=FootLeft,
    //         4=UpperLegRight, 5=LowerLegRight, 6=FootRight
    std::array<physics::RigidBody, 7> bodies_{};

    physics::RevoluteJoint hipLeft_;
    physics::RevoluteJoint kneeLeft_;
    physics::RevoluteJoint ankleLeft_;
    physics::RevoluteJoint hipRight_;
    physics::RevoluteJoint kneeRight_;
    physics::RevoluteJoint ankleRight_;

    physics::FloorContactSolver floorSolver_;
    std::vector<math::Vec3> footLocalCorners_;
    std::vector<physics::FloorContact> leftFootContacts_;
    std::vector<physics::FloorContact> rightFootContacts_;

    physics::CenterOfMassState comState_{};
    physics::SupportPolygonState supportState_{};

    double simulationTimeSeconds_{0.0};
    bool hasError_{false};
    std::string errorDetail_{};
};

} // namespace human_sim
