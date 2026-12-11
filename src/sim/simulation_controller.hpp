#pragma once

#include "agent/human_profile.hpp"
#include "agent/perception_world_model.hpp"
#include "agent/strategy_planner.hpp"
#include "agent/task_goal.hpp"
#include "core/config.hpp"
#include "core/json.hpp"
#include "core/logger.hpp"
#include "sim/body_model.hpp"
#include "sim/dog_quadruped.hpp"
#include "sim/drop_test.hpp"
#include "sim/full_body_stand.hpp"
#include "sim/lower_body_test.hpp"
#include "sim/pendulum_test.hpp"
#include "sim/single_leg_test.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace human_sim {

enum class CharacterSpecies { Human = 0, Dog = 1 };

struct RecordedCommandEntry {
    std::uint64_t stepAtCommand{0};
    std::string rawJsonMessage{};
};

struct StepPerformanceStats {
    double lastStepMicroseconds{0.0};
    double averageStepMicroseconds{0.0};
    double maxStepMicroseconds{0.0};
    std::uint64_t measuredSteps{0};
};

enum class ReachState {
    Idle = 0,
    AcquireTarget,
    LookAtTarget,
    TurnHead,
    TurnTorso,
    EvaluateReachability,
    PrepareToWalk,
    Walking,
    Decelerating,
    Stabilizing,
    ExtendRightArm,
    ApproachTarget,
    CloseHand,
    Holding,
    Failed
};

[[nodiscard]] std::string_view reachStateToString(ReachState state) noexcept;

struct TargetPositionMeters {
    double xMeters{0.0};
    double yMeters{0.0};
    double zMeters{0.0};
};

struct CommandResponse {
    bool accepted{false};
    std::int64_t requestId{0};
    std::string commandType{};
    std::string message{};
    std::string responseJson{};
};

class SimulationController {
public:
    SimulationController(const SimulatorConfig& config, Logger& logger);

    void reset();
    void setPaused(bool paused);
    [[nodiscard]] bool isPaused() const noexcept { return paused_; }

    // Advances wall clock time and executes 0 or more fixed physics steps.
    // Returns the number of fixed steps executed.
    std::uint64_t advanceWallClock(double elapsedWallSeconds);

    // Executes exactly 1 fixed step (used by Step command while paused, or internally).
    bool stepOnce();

    // True once per snapshot interval (30 Hz by default). Advances snapshotSequence().
    [[nodiscard]] bool consumeSnapshotReady() noexcept;

    [[nodiscard]] CommandResponse setReachTarget(
        std::int64_t requestId,
        double xMeters,
        double yMeters,
        double zMeters);

    [[nodiscard]] CommandResponse clearReachTarget(std::int64_t requestId = 0);

    [[nodiscard]] CommandResponse handleClientMessageJson(std::string_view messageText);

    [[nodiscard]] JsonValue buildSnapshotJsonValue() const;
    [[nodiscard]] std::string buildSnapshotJsonString() const;

    [[nodiscard]] std::uint64_t stepCount() const noexcept { return stepCount_; }
    [[nodiscard]] std::uint64_t snapshotSequence() const noexcept { return snapshotSequence_; }
    [[nodiscard]] const BodyPose& bodyPose() const noexcept { return bodyPose_; }
    [[nodiscard]] double simulationTimeSeconds() const noexcept { return simulationTimeSeconds_; }
    [[nodiscard]] double fixedStepSeconds() const noexcept { return fixedStepSeconds_; }
    [[nodiscard]] ReachState reachState() const noexcept { return reachState_; }
    [[nodiscard]] bool hasTarget() const noexcept { return hasTarget_; }
    [[nodiscard]] TargetPositionMeters targetPositionMeters() const noexcept { return targetMeters_; }
    [[nodiscard]] bool hasNumericalError() const noexcept { return hasNumericalError_; }
    [[nodiscard]] StepPerformanceStats performanceStats() const noexcept { return perfStats_; }
    [[nodiscard]] bool isRecordingCommands() const noexcept { return isRecording_; }
    [[nodiscard]] bool isReplayingCommands() const noexcept { return isReplaying_; }
    [[nodiscard]] std::size_t recordedCommandCount() const noexcept { return recordedCommands_.size(); }
    void startRecordingCommands() noexcept;
    void stopRecordingCommands() noexcept;
    void startReplayingCommands();

    // Phases A..I: Cognitive Agent Task, WorldModel, Obstacles, and Strategy Planner accessors
    void setTaskSpecification(const agent::TaskSpecification& task);
    void setMovingTargetVelocity(const math::Vec3& velocityMetersPerSecond) noexcept;
    void addOrUpdateObstacle(const agent::EnvironmentObstacle& obstacle);
    void clearObstacles() noexcept;
    void triggerExecutionFailureAndRecover(std::string_view reason);
    [[nodiscard]] const agent::WorldModel& worldModel() const noexcept { return worldModel_; }
    [[nodiscard]] const agent::StrategyAndMotionPlanner& strategyPlanner() const noexcept {
        return strategyPlanner_;
    }
    [[nodiscard]] const std::vector<agent::EnvironmentObstacle>& obstacles() const noexcept {
        return obstacles_;
    }

    // Phase J: Individual HumanProfile / DogProfile & Physical Capability Feedback accessors
    [[nodiscard]] bool applyHumanProfilePreset(
        std::string_view presetName,
        std::string& outError);
    [[nodiscard]] bool applyDogProfilePreset(
        std::string_view presetName,
        std::string& outError);
    [[nodiscard]] bool applyCustomHumanProfile(
        const agent::HumanProfile& profile,
        std::string& outError);
    [[nodiscard]] const agent::HumanProfile& humanProfile() const noexcept {
        return isDog() ? dogQuadruped_.humanProfile() : fullBodyStand_.humanProfile();
    }
    [[nodiscard]] const DogProfile& dogProfile() const noexcept {
        return dogQuadruped_.dogProfile();
    }
    [[nodiscard]] const agent::PhysicalCapabilityFeedback& capabilityFeedback() const noexcept {
        return isDog() ? dogQuadruped_.capabilityFeedback() : fullBodyStand_.capabilityFeedback();
    }
    [[nodiscard]] const FullBodyStandScenario& fullBodyStand() const noexcept {
        return fullBodyStand_;
    }
    [[nodiscard]] FullBodyStandScenario& fullBodyStandMutable() noexcept {
        return fullBodyStand_;
    }
    [[nodiscard]] CharacterSpecies species() const noexcept { return species_; }
    [[nodiscard]] const DogQuadrupedScenario& dogQuadruped() const noexcept { return dogQuadruped_; }
    [[nodiscard]] DogQuadrupedScenario& dogQuadrupedMutable() noexcept { return dogQuadruped_; }

    // Continuous Random Target Demo: automatically moves target to a new random 3D position
    // whenever the agent touches the target (Holding) or gives up (Failed).
    void setRandomTargetDemoEnabled(
        bool enabled,
        std::optional<std::uint32_t> optionalSeed = std::nullopt);
    [[nodiscard]] bool isRandomTargetDemoActive() const noexcept { return randomDemoActive_; }
    [[nodiscard]] std::uint64_t randomDemoReachedCount() const noexcept {
        return randomDemoReachedCount_;
    }
    [[nodiscard]] std::uint64_t randomDemoGaveUpCount() const noexcept {
        return randomDemoGaveUpCount_;
    }

private:
    [[nodiscard]] bool isDog() const noexcept { return species_ == CharacterSpecies::Dog; }
    template <class F>
    decltype(auto) withCharacter(F&& f) {
        if (isDog()) return f(dogQuadruped_);
        return f(fullBodyStand_);
    }
    [[nodiscard]] CommandResponse setReachTargetInternal(
        std::int64_t requestId,
        double xMeters,
        double yMeters,
        double zMeters);
    void spawnNextRandomDemoTarget();
    [[nodiscard]] bool checkNumericalHealth();
    [[nodiscard]] CommandResponse makeCommandResponse(
        bool accepted,
        std::int64_t requestId,
        std::string_view commandType,
        std::string_view message) const;

    void syncEnvironmentCollidersToCharacter();

SimulatorConfig config_;
    Logger& logger_;

    double fixedStepSeconds_{1.0 / 120.0};
    double snapshotIntervalSeconds_{1.0 / 30.0};
    double accumulatorSeconds_{0.0};
    double snapshotAccumulatorSeconds_{0.0};

    std::uint64_t stepCount_{0};
    std::uint64_t snapshotSequence_{0};
    double simulationTimeSeconds_{0.0};
    bool paused_{false};
    bool snapshotDue_{false};

    BodyPose bodyPose_{};
    DropTestScenario dropTest_;
    PendulumScenario pendulumTest_;
    SingleLegScenario singleLegTest_;
    LowerBodyScenario lowerBodyTest_;
    FullBodyStandScenario fullBodyStand_;
    DogQuadrupedScenario dogQuadruped_;
    CharacterSpecies species_{CharacterSpecies::Human};
    CharacterSpecies recordedSpecies_{CharacterSpecies::Human};

    bool hasTarget_{false};
    TargetPositionMeters targetMeters_{};
    std::int64_t lastRequestId_{0};
    ReachState reachState_{ReachState::Idle};

    bool hasNumericalError_{false};
    std::string numericalErrorDetail_{};

    // Phase 9: Performance telemetry & deterministic command recording/replay
    StepPerformanceStats perfStats_{};
    bool isRecording_{false};
    bool isReplaying_{false};
    std::size_t replayCursor_{0};
    std::vector<RecordedCommandEntry> recordedCommands_{};

    // Phases A..I: Task Goal, Dynamic Target/Obstacles, Perception -> WorldModel -> StrategyPlanner
    agent::TaskSpecification currentTask_{};
    math::Vec3 targetVelocityMetersPerSecond_{};
    std::vector<agent::EnvironmentObstacle> obstacles_{};
    agent::WorldModel worldModel_{};
    agent::StrategyAndMotionPlanner strategyPlanner_{};
    std::size_t currentWaypointIndex_{0};

    // Continuous Random Target Demo state
    bool randomDemoActive_{false};
    double randomDemoHoldDwellSeconds_{0.0};
    std::uint64_t randomDemoReachedCount_{0};
    std::uint64_t randomDemoGaveUpCount_{0};
    std::uint32_t randomDemoRngState_{0x9E3779B9U};
};

} // namespace human_sim
