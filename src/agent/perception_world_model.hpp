#pragma once

#include "agent/task_goal.hpp"
#include "core/json.hpp"
#include "math/quaternion.hpp"
#include "math/vec3.hpp"

#include <cstdint>
#include <deque>
#include <vector>

namespace human_sim::agent {

enum class ObstacleShape {
    Box = 0,
    Sphere,
    Capsule
};

struct EnvironmentObstacle {
    std::int64_t obstacleId{1};
    ObstacleShape shape{ObstacleShape::Box};
    math::Vec3 positionMeters{1.0, 0.0, 0.45};
    math::Quaternion orientation{};
    math::Vec3 halfExtentsMeters{0.18, 0.22, 0.45};
    double radiusMeters{0.22};
    math::Vec3 linearVelocityMetersPerSecond{0.0, 0.0, 0.0};
    math::Vec3 angularVelocityRadiansPerSecond{0.0, 0.0, 0.0};
    bool isDynamic{false};
    bool allowContact{false};
    double hazardWeight{1.0};
};

// Ground-truth environment state fed into the Perception sensor layer (never accessed directly by Planners).
struct EnvironmentGroundTruth {
    double simulationTimeSeconds{0.0};
    math::Vec3 pelvisPositionMeters{};
    math::Vec3 pelvisVelocityMetersPerSecond{};
    math::Vec3 comPositionMeters{};
    math::Vec3 comVelocityMetersPerSecond{};
    math::Vec3 rightShoulderPositionMeters{};
    math::Vec3 rightHandPositionMeters{};
    math::Vec3 rightHandVelocityMetersPerSecond{};
    math::Vec3 leftEyePositionMeters{};
    math::Vec3 rightEyePositionMeters{};
    math::Vec3 gazeDirectionUnitWorld{1.0, 0.0, 0.0};
    math::Vec3 headDirectionUnitWorld{1.0, 0.0, 0.0};
    double stabilityMarginMeters{0.04};
    bool comInsideSupport{true};
    bool leftFootGrounded{true};
    bool rightFootGrounded{true};

    bool hasTarget{false};
    std::int64_t targetId{100};
    math::Vec3 targetPositionMeters{};
    math::Vec3 targetVelocityMetersPerSecond{};
    double targetRadiusMeters{0.06};

    std::vector<EnvironmentObstacle> obstacles{};
};

struct ObservedObstacle {
    std::int64_t obstacleId{1};
    ObstacleShape shape{ObstacleShape::Box};
    math::Vec3 observedPositionMeters{};
    math::Vec3 observedVelocityMetersPerSecond{};
    math::Vec3 halfExtentsMeters{};
    double radiusMeters{0.22};
    bool isDynamic{false};
    bool allowContact{false};
    double hazardWeight{1.0};
    double observationTimeSeconds{0.0};
};

// PerceptionSnapshot: what the agent actually observes at observationTimeSeconds.
struct PerceptionSnapshot {
    double observationTimeSeconds{0.0};
    math::Vec3 selfPelvisPositionMeters{};
    math::Vec3 selfComPositionMeters{};
    math::Vec3 selfComVelocityMetersPerSecond{};
    math::Vec3 selfRightShoulderPositionMeters{};
    math::Vec3 selfRightHandPositionMeters{};
    math::Vec3 selfRightHandVelocityMetersPerSecond{};
    math::Vec3 leftEyePositionMeters{};
    math::Vec3 rightEyePositionMeters{};
    math::Vec3 gazeDirectionUnitWorld{1.0, 0.0, 0.0};
    double stabilityMarginMeters{0.04};
    bool comInsideSupport{true};
    bool leftFootGrounded{true};
    bool rightFootGrounded{true};

    // Target visibility & sensory observation
    bool targetExists{false};
    bool targetVisible{false};
    bool targetInFieldOfView{false};
    bool targetOccludedByObstacle{false};
    bool visibleFromLeftEye{false};
    bool visibleFromRightEye{false};
    double gazeEccentricityRadians{0.0};
    math::Vec3 observedTargetPositionMeters{};
    math::Vec3 observedTargetVelocityMetersPerSecond{};
    double observedTargetRadiusMeters{0.06};

    std::vector<ObservedObstacle> observedObstacles{};
};

struct TargetObservationSample {
    double timestampSeconds{0.0};
    math::Vec3 positionMeters{};
};

struct EstimatedTargetState {
    bool hasEstimate{false};
    bool currentlyVisible{false};
    double lastSeenTimeSeconds{-1.0};
    double timeSinceLastSeenSeconds{0.0};
    math::Vec3 estimatedPositionMeters{};
    math::Vec3 estimatedVelocityMetersPerSecond{};
    math::Vec3 estimatedAccelerationMetersPerSecondSquared{};
    // Positional uncertainty radius [m]; grows with timeSinceLastSeenSeconds when occluded/outside FOV
    double positionUncertaintyMeters{0.0};
};

// WorldModel: maintained across frames from PerceptionSnapshots without querying PhysicsWorld directly.
class WorldModel {
public:
    WorldModel() = default;

    void reset() noexcept;

    // Builds a PerceptionSnapshot from EnvironmentGroundTruth by applying field-of-view and occlusion checks.
    [[nodiscard]] PerceptionSnapshot observe(const EnvironmentGroundTruth& groundTruth) const;

    // Updates internal beliefs, target velocity estimation, and uncertainty from a PerceptionSnapshot.
    void updateFromPerception(
        const PerceptionSnapshot& perception,
        const TaskSpecification& currentTask);

    // Predicts target position at deltaTimeSeconds in the future using estimated velocity (constant-velocity model).
    [[nodiscard]] math::Vec3 predictTargetPosition(double deltaTimeSeconds) const noexcept;

    // Predicts obstacle position at deltaTimeSeconds in the future using estimated obstacle velocity.
    [[nodiscard]] math::Vec3 predictObstaclePosition(
        const ObservedObstacle& obstacle,
        double deltaTimeSeconds) const noexcept;

    [[nodiscard]] const PerceptionSnapshot& latestPerception() const noexcept {
        return latestPerception_;
    }
    [[nodiscard]] const EstimatedTargetState& targetEstimate() const noexcept {
        return targetEstimate_;
    }
    [[nodiscard]] const std::vector<ObservedObstacle>& obstacles() const noexcept {
        return estimatedObstacles_;
    }
    [[nodiscard]] const TaskSpecification& currentTask() const noexcept {
        return currentTask_;
    }

    [[nodiscard]] JsonValue toJson() const;

private:
    PerceptionSnapshot latestPerception_{};
    EstimatedTargetState targetEstimate_{};
    std::deque<TargetObservationSample> targetHistory_{};
    std::vector<ObservedObstacle> estimatedObstacles_{};
    TaskSpecification currentTask_{};
};

} // namespace human_sim::agent
