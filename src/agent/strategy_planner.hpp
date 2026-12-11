#pragma once

#include "agent/human_profile.hpp"
#include "agent/perception_world_model.hpp"
#include "agent/task_goal.hpp"
#include "core/json.hpp"
#include "math/vec3.hpp"

#include <string>
#include <vector>

namespace human_sim::agent {

struct StrategyCandidate {
    StrategyKind kind{StrategyKind::WalkDirectAndReach};
    EffectorType chosenEffector{EffectorType::RightHand};
    ReachabilityClass reachabilityClass{ReachabilityClass::ComfortablyReachable};
    math::Vec3 interceptPointWorldMeters{};
    double interceptTimeSeconds{0.0};
    math::Vec3 standingTargetFloorMeters{};
    std::vector<math::Vec3> navigationWaypointsFloorMeters{};
    double desiredWalkSpeedMetersPerSecond{0.50};

    // Whole-body collision avoidance & posture adjustments (Phase E & G)
    double armSwingScale{1.0};
    double stepLengthScale{1.0};
    double torsoYawBiasRadians{0.0};
    double handArcClearanceZMeters{0.0};

    // Evaluated metrics (Phase A & H)
    double estimatedSuccessProbability{0.9};
    double estimatedCompletionTimeSeconds{2.0};
    double estimatedEnergyCost{1.0};
    double fallRisk{0.05};
    double collisionRisk{0.0};
    double jointLimitRisk{0.05};
    double requiredSpaceWidthMeters{0.48};
    double uncertaintyCost{0.0};
    double recoveryDifficulty{0.1};
    double totalEvaluatedCost{0.0};
    bool violatesHardConstraint{false};
};

// Hierarchical Cognitive & Motion Planner (Phases A, C, D, E, F, G, H, I).
// Never outputs joint angles directly: outputs navigation waypoints, standing target,
// intercept point/time, desired speed, and whole-body posture adjustments.
class StrategyAndMotionPlanner {
public:
    StrategyAndMotionPlanner() = default;

    void reset() noexcept;

    // Evaluates the situation from WorldModel, generates StrategyCandidates, applies
    // hysteresis / minimum hold time / replanning triggers, and selects the active strategy.
    void updatePlan(
        const WorldModel& worldModel,
        double currentSimTimeSeconds,
        double maximumStandingReachMeters,
        const HumanProfile* profile = nullptr,
        const PhysicalCapabilityFeedback* capability = nullptr);

    // Triggers a recovery replan (e.g. target missed, obstacle blocked path, foot slip, lost target).
    void notifyExecutionFailure(
        std::string_view reason,
        double currentSimTimeSeconds) noexcept;

    [[nodiscard]] const StrategyCandidate& activeStrategy() const noexcept {
        return activeStrategy_;
    }
    [[nodiscard]] const std::vector<StrategyCandidate>& candidates() const noexcept {
        return candidates_;
    }
    [[nodiscard]] std::uint64_t replanCount() const noexcept { return replanCount_; }
    [[nodiscard]] std::uint64_t recoveryCount() const noexcept { return recoveryCount_; }
    [[nodiscard]] const std::string& lastReplanReason() const noexcept {
        return lastReplanReason_;
    }

    // Whole-body swept-volume clearance check along a floor segment [startXY -> endXY]
    // for Pelvis, Chest, Head, Left/Right Arms, and Left/Right Legs.
    static void evaluateWholeBodyPathCollision(
        const WorldModel& worldModel,
        const math::Vec3& startFloorXY,
        const math::Vec3& endFloorXY,
        double travelDurationSeconds,
        double& outPelvisMinClearanceMeters,
        double& outArmMinClearanceMeters,
        double& outCollisionRisk,
        double pelvisCoreRadiusMeters = 0.16,
        double fullArmSpanRadiusMeters = 0.30);

    [[nodiscard]] JsonValue toJson() const;

private:
    [[nodiscard]] StrategyCandidate evaluateCandidateCost(
        StrategyCandidate candidate,
        const TaskConditions& conditions) const noexcept;

    std::vector<StrategyCandidate> candidates_{};
    StrategyCandidate activeStrategy_{};
    bool hasActiveStrategy_{false};
    double lastStrategySwitchTimeSeconds_{-10.0};
    math::Vec3 lastPlannedInterceptMeters_{};
    std::uint64_t replanCount_{0};
    std::uint64_t recoveryCount_{0};
    std::string lastReplanReason_{"Initial"};
};

} // namespace human_sim::agent
