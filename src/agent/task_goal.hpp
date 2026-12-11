#pragma once

#include "core/json.hpp"
#include "math/vec3.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace human_sim::agent {

enum class TaskAction {
    Grasp = 0,
    Touch,
    Inspect
};

enum class EffectorType {
    RightHand = 0,
    LeftHand,
    EitherHand
};

enum class StrategyKind {
    StandAndReach = 0,
    SingleStepAndReach,
    WalkDirectAndReach,
    JogDirectAndReach,
    RunDirectAndReach,
    DetourLeftAndReach,
    DetourRightAndReach,
    WaitAndIntercept,
    CrouchAndReach,
    JumpAndReach,
    SearchTarget,
    RecoverSafeStance,
    Unreachable
};

[[nodiscard]] std::string_view strategyKindToString(StrategyKind kind) noexcept;

struct TaskGoal {
    TaskAction action{TaskAction::Grasp};
    EffectorType effector{EffectorType::RightHand};
    std::int64_t targetId{100};
    math::Vec3 initialTargetPositionMeters{2.0, 0.4, 1.2};
    math::Vec3 targetVelocityMetersPerSecond{0.0, 0.0, 0.0};
    double targetRadiusMeters{0.06};
};

struct TaskConditions {
    double urgency{0.5};           // [0.0, 1.0]
    double safetyPriority{0.8};    // [0.0, 1.0]
    double energyPriority{0.5};    // [0.0, 1.0]
    std::string preferredHand{"right"};
    bool allowRunning{true};
    bool allowJumping{true};
    bool allowTargetContact{true};
    bool avoidObstacleContact{true};
    bool retryOnFailure{true};
    double allowedTimeSeconds{22.0};
    double positionToleranceMeters{0.025};
    double orientationToleranceRadians{0.5235987755982988}; // 30 degrees
};

struct TaskSpecification {
    bool active{false};
    std::int64_t requestId{0};
    TaskGoal goal{};
    TaskConditions conditions{};
};

struct TaskParseResult {
    bool valid{false};
    TaskSpecification task{};
    std::string errorMessage{};
};

[[nodiscard]] TaskParseResult parseTaskFromJsonObject(
    const JsonValue& rootObj,
    std::int64_t requestId);

[[nodiscard]] JsonValue taskSpecificationToJson(const TaskSpecification& task);

} // namespace human_sim::agent
