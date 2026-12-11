#pragma once

#include "agent/human_profile.hpp"
#include "core/config.hpp"
#include "core/json.hpp"
#include "core/logger.hpp"
#include "math/vec3.hpp"
#include "physics/balance_metrics.hpp"
#include "physics/floor_contact.hpp"
#include "physics/revolute_joint.hpp"
#include "physics/rigid_body.hpp"
#include "physics/multi_limb_balance.hpp"
#include "physics/world_contact.hpp"
#include "sim/body_model.hpp"

#include <array>
#include <string>
#include <string_view>
#include <vector>

namespace human_sim {

enum class StepSubPhase {
    None = 0,
    ShiftWeight,
    LiftFoot,
    SwingFoot,
    PlaceFoot,
    TransferWeight
};

[[nodiscard]] std::string_view stepSubPhaseToString(StepSubPhase phase) noexcept;

enum class LocomotionGait {
    Walk = 0,
    Jog,
    Run
};

[[nodiscard]] std::string_view locomotionGaitToString(LocomotionGait gait) noexcept;

// Phase 3: Full-body physics character (16 RigidBodies + 15 RevoluteJoints + Eye orientations)
// standing upright for 30+ seconds without animation data, and recovering from lateral pushes
// without stepping.
class FullBodyStandScenario {
public:
    static constexpr std::size_t kBodyCount = 16;
    static constexpr std::size_t kJointCount = 15;

    FullBodyStandScenario(const SimulatorConfig& config, Logger& logger);

    void reset();
    void step(double dtSeconds);

    // Applies a horizontal lateral disturbance force (+Y or -Y) to SpineUpper (Chest).
    void triggerLateralPush(double signY = 1.0) noexcept;
    void triggerCustomPush(const math::Vec3& forceNewtons, double durationSeconds) noexcept;

    // Phase 4 & 8: sets or clears the 3D gaze/reach target (Eye -> Head -> Chest -> Reachability -> Walk -> Reach).
    // When allowAutoWalk is true (default) and the target is beyond standing reach, computes StandingTarget and walks.
    void setLookTarget(const math::Vec3& targetWorldMeters, bool allowAutoWalk = true) noexcept;
    void clearLookTarget() noexcept;

    [[nodiscard]] bool hasLookTarget() const noexcept { return hasLookTarget_; }
    [[nodiscard]] double targetElapsedSeconds() const noexcept { return targetElapsedSeconds_; }
    [[nodiscard]] math::Vec3 leftEyeDirectionWorld() const noexcept { return leftEyeDirectionWorld_; }
    [[nodiscard]] math::Vec3 rightEyeDirectionWorld() const noexcept { return rightEyeDirectionWorld_; }
    [[nodiscard]] math::Vec3 headDirectionWorld() const noexcept { return headDirectionWorld_; }
    [[nodiscard]] math::Vec3 chestDirectionWorld() const noexcept { return chestDirectionWorld_; }
    [[nodiscard]] double leftEyeYawInHeadRadians() const noexcept { return leftEyeYawInHeadRad_; }
    [[nodiscard]] double rightEyeYawInHeadRadians() const noexcept { return rightEyeYawInHeadRad_; }
    [[nodiscard]] double pelvisYawWorldRadians() const noexcept { return bodyYawRad_; }
    [[nodiscard]] double pelvisActualYawWorldRadians() const noexcept;
    [[nodiscard]] double headYawWorldRadians() const noexcept;
    [[nodiscard]] double chestYawWorldRadians() const noexcept;

    // Phase 5: right-arm reachability, hand control target, and holding state
    [[nodiscard]] double totalArmLengthMeters() const noexcept;
    [[nodiscard]] double comfortableReachRadiusMeters() const noexcept;
    [[nodiscard]] double maximumReachRadiusMeters() const noexcept;
    [[nodiscard]] bool isTargetReachableWithoutWalking() const noexcept { return targetReachableWithoutWalking_; }
    [[nodiscard]] math::Vec3 rightShoulderPositionWorld() const noexcept;
    [[nodiscard]] math::Vec3 rightHandTipPositionWorld() const noexcept;
    [[nodiscard]] math::Vec3 handControlTargetWorld() const noexcept { return handControlTargetWorld_; }
    [[nodiscard]] double rightHandDistanceToTargetMeters() const noexcept;
    [[nodiscard]] double rightHandSpeedMetersPerSecond() const noexcept;
    [[nodiscard]] double rightPalmAngleErrorRadians() const noexcept { return rightPalmAngleErrorRad_; }
    [[nodiscard]] bool isHoldingTarget() const noexcept { return isHoldingTarget_; }

    // Phase 6: Single-step execution (ShiftWeight -> LiftFoot -> SwingFoot -> PlaceFoot -> TransferWeight)
    [[nodiscard]] bool startSingleStep(bool swingRightFoot, double stepForwardMeters = 0.0) noexcept;
    [[nodiscard]] bool startSingleStepToDelta(
        bool swingRightFoot,
        double deltaXMeters,
        double deltaYMeters,
        double targetFootYawRad = 0.0) noexcept;
    [[nodiscard]] bool isStepping() const noexcept { return stepSubPhase_ != StepSubPhase::None; }
    [[nodiscard]] StepSubPhase stepSubPhase() const noexcept { return stepSubPhase_; }
    [[nodiscard]] bool isSwingRightFoot() const noexcept { return swingRightFoot_; }
    [[nodiscard]] math::Vec3 nextFootTargetWorld() const noexcept { return nextFootTargetWorld_; }
    [[nodiscard]] math::Vec3 leftFootPositionWorld() const noexcept;
    [[nodiscard]] math::Vec3 rightFootPositionWorld() const noexcept;

    // Phase 7: Continuous walking to StandingTarget, deceleration, and 0.30 s post-walk stabilization
    void startWalkToStandingTarget(const math::Vec3& standingTargetFloorMeters) noexcept;
    void startWalkForReachTarget(const math::Vec3& reachTargetWorldMeters) noexcept;
    [[nodiscard]] bool hasStandingTarget() const noexcept { return hasStandingTarget_; }
    [[nodiscard]] math::Vec3 standingTargetWorld() const noexcept { return standingTargetFloorMeters_; }
    [[nodiscard]] double pelvisDistanceToStandingTargetMeters() const noexcept;
    [[nodiscard]] double horizontalComSpeedMetersPerSecond() const noexcept;
    [[nodiscard]] bool isWalkingActive() const noexcept { return walkingActive_; }
    [[nodiscard]] LocomotionGait activeLocomotionGait() const noexcept { return activeGait_; }
    [[nodiscard]] bool isInFlightPhase() const noexcept { return inFlightPhase_; }
    [[nodiscard]] double desiredLocomotionSpeedMps() const noexcept { return desiredLocomotionSpeedMps_; }
    void setDesiredLocomotionSpeedAndGait(double desiredSpeedMps, LocomotionGait requestedGait) noexcept;
    [[nodiscard]] bool isDeceleratingWalk() const noexcept { return deceleratingWalk_; }
    [[nodiscard]] bool isStabilizingAfterWalk() const noexcept { return stabilizingAfterWalk_; }
    [[nodiscard]] bool isWalkCompletedAndStable() const noexcept { return walkCompletedAndStable_; }
    [[nodiscard]] double stabilizeHoldElapsedSeconds() const noexcept { return stabilizeHoldElapsedSeconds_; }
    [[nodiscard]] double crouchDepthMeters() const noexcept { return crouchDepthMeters_; }
    [[nodiscard]] double standUpImpulseEnvelope() const noexcept { return standUpImpulseEnv_; }
    [[nodiscard]] double turnArmPrepSigned() const noexcept { return turnArmPrepSigned_; }
    [[nodiscard]] double centripetalBankRollRadians() const noexcept { return smoothedBankRollRad_; }
    [[nodiscard]] double pelvicListRollRadians() const noexcept { return smoothedPelvicListRollRad_; }
    [[nodiscard]] double leftFootPitchTargetRadians() const noexcept { return desiredLeftFootPitchRad_; }
    [[nodiscard]] double rightFootPitchTargetRadians() const noexcept { return desiredRightFootPitchRad_; }
    [[nodiscard]] double leftArmCrossBodyYawRadians() const noexcept { return leftArmCrossBodyYawRad_; }
    [[nodiscard]] double followThroughPitchRadians() const noexcept { return followThroughPitchRad_; }
    [[nodiscard]] double tipToeStretchMeters() const noexcept { return tipToeStretchMeters_; }

    // Phase 9: Runtime parameter tuning and timeout state
    [[nodiscard]] bool updateRuntimeParameters(
        double headDelaySeconds,
        double chestDelaySeconds,
        double handApproachSpeedMetersPerSecond,
        double stepLengthMeters,
        double reachTimeoutSeconds) noexcept;
    [[nodiscard]] const FullBodyStandConfig& runtimeConfig() const noexcept { return fbConfig_; }
    [[nodiscard]] bool isTimedOut() const noexcept { return isTimedOut_; }
    [[nodiscard]] const std::string& timeoutReason() const noexcept { return timeoutReason_; }

    [[nodiscard]] bool enabled() const noexcept { return fbConfig_.enabled; }
    [[nodiscard]] bool hasError() const noexcept { return hasError_; }
    [[nodiscard]] const std::string& errorDetail() const noexcept { return errorDetail_; }

    [[nodiscard]] math::Vec3 pelvisPositionWorld() const noexcept { return bodies_[0].position; }
    [[nodiscard]] math::Vec3 pelvisVelocityWorld() const noexcept { return bodies_[0].linearVelocity; }
    [[nodiscard]] math::Vec3 leftEyeOriginWorld() const noexcept { return leftEyeOriginWorld_; }
    [[nodiscard]] math::Vec3 rightEyeOriginWorld() const noexcept { return rightEyeOriginWorld_; }
    [[nodiscard]] math::Vec3 gazeDirectionUnitWorld() const noexcept { return eyeDirectionWorld_; }

    // Updates the moving/predicted target coordinate without resetting elapsed gaze/walk timers
    void updateActiveTargetCoordinate(
        const math::Vec3& predictedTargetWorldMeters,
        const math::Vec3* waypointOrStandingTargetFloorMeters = nullptr,
        double stepLengthScale = 1.0,
        double handArcClearanceZMeters = 0.0,
        double armSwingScale = 1.0,
        double desiredSpeedMps = -1.0,
        LocomotionGait requestedGait = LocomotionGait::Walk) noexcept;

    // Phase J: Individual HumanProfile, Reachability Classification, Joint Torque Telemetry, and Capability Feedback
    [[nodiscard]] bool setHumanProfile(const agent::HumanProfile& profile, std::string& outError);
    [[nodiscard]] const agent::HumanProfile& humanProfile() const noexcept { return profile_; }
    [[nodiscard]] const agent::PhysicalCapabilityFeedback& capabilityFeedback() const noexcept {
        return capabilityFeedback_;
    }
    [[nodiscard]] const std::array<agent::JointTorqueResult, kJointCount>& jointTorqueResults() const noexcept {
        return jointTorqueResults_;
    }
    [[nodiscard]] agent::ReachabilityClass evaluateTargetReachability(
        const math::Vec3& targetWorldMeters,
        bool useLeftArm = false) const noexcept;
    [[nodiscard]] double leftArmLengthMeters() const noexcept;
    [[nodiscard]] double rightArmLengthMeters() const noexcept;
    [[nodiscard]] math::Vec3 leftShoulderPositionWorld() const noexcept;
    [[nodiscard]] math::Vec3 leftHandTipPositionWorld() const noexcept;
    void setActiveEffectorHand(bool useLeftHand) noexcept { activeEffectorIsLeft_ = useLeftHand; }
    [[nodiscard]] bool isActiveEffectorLeftHand() const noexcept { return activeEffectorIsLeft_; }

    // Builds the live BodyPose directly from the 16 dynamic RigidBodies (no static animation data).
    [[nodiscard]] BodyPose buildCurrentBodyPose() const;

    [[nodiscard]] const physics::CenterOfMassState& centerOfMass() const noexcept {
        return comState_;
    }
    [[nodiscard]] const physics::SupportPolygonState& supportPolygon() const noexcept {
        return supportState_;
    }
    void setEnvironmentColliders(std::vector<physics::BoxCollider> colliders);
    [[nodiscard]] const std::vector<physics::BoxCollider>& environmentColliders() const noexcept {
        return environmentColliders_;
    }
    [[nodiscard]] const physics::MultiLimbSupportState& multiLimbSupport() const noexcept {
        return multiLimbSupportState_;
    }

    // 指定した (x, y) 座標にある支持面（床 z=0 または登攀可能なボックス上面）の高さを返す
    [[nodiscard]] double querySurfaceHeightAt(
        double xMeters,
        double yMeters,
        double maxStepUpMeters = 0.65) const noexcept;

    [[nodiscard]] double pelvisUpDotZ() const noexcept;
    [[nodiscard]] double chestUpDotZ() const noexcept;
    [[nodiscard]] double headUpDotZ() const noexcept;
    [[nodiscard]] double feetLateralDriftMeters() const noexcept;
    [[nodiscard]] bool isLateralPushActive() const noexcept {
        return pushRemainingSeconds_ > 0.0;
    }

    [[nodiscard]] JsonValue toJson() const;

private:
    void updateContinuousWalkPlanner(double dtSeconds) noexcept;
    void updateSingleStepStateMachine(double dtSeconds) noexcept;
    void updateLegIkForFootTargets() noexcept;
    void updateGazeAndPostureTargets(double dtSeconds) noexcept;
    void updateRightArmReachAndIk(double dtSeconds) noexcept;
    void applyBalanceControl(double dtSeconds) noexcept;
    void updateJointStrengthAndCapabilityTelemetry(double dtSeconds) noexcept;
    void refreshBalanceMetrics() noexcept;
    void failWithDiagnostics(const std::string& reason);

    SimulatorConfig config_;
    Logger& logger_;
    BodyDimensionsConfig dims_;
    FullBodyStandConfig fbConfig_;
    agent::HumanProfile profile_;
    std::array<agent::JointTorqueResult, kJointCount> jointTorqueResults_{};
    agent::PhysicalCapabilityFeedback capabilityFeedback_{};
    bool activeEffectorIsLeft_{false};

    std::array<physics::RigidBody, kBodyCount> bodies_{};
    std::vector<physics::RevoluteJoint> joints_;
    std::vector<std::pair<std::size_t, std::size_t>> jointBodyPairs_;

    physics::FloorContactSolver floorSolver_;
    std::vector<math::Vec3> footLocalCorners_;
    std::vector<physics::FloorContact> leftFootContacts_;
    std::vector<physics::FloorContact> rightFootContacts_;

    physics::WorldContactSolver worldContactSolver_;
    std::vector<physics::BoxCollider> environmentColliders_;
    std::vector<math::Vec3> handLocalSamplePoints_;
    std::vector<physics::WorldContactPoint> leftFootWorldContacts_;
    std::vector<physics::WorldContactPoint> rightFootWorldContacts_;
    std::vector<physics::WorldContactPoint> leftHandWorldContacts_;
    std::vector<physics::WorldContactPoint> rightHandWorldContacts_;
    physics::MultiLimbSupportState multiLimbSupportState_{};

    math::Vec3 initialLeftFootPos_{};
    math::Vec3 initialRightFootPos_{};
    math::Vec3 nominalComXYMeters_{};

    // Phase 6: Single-step state & foot trajectories
    StepSubPhase stepSubPhase_{StepSubPhase::None};
    bool swingRightFoot_{true};
    double stepPhaseElapsedSeconds_{0.0};
    double swingStartFootYawRad_{0.0};
    double nextFootTargetYawRad_{0.0};
    double leftFootYawRad_{0.0};
    double rightFootYawRad_{0.0};
    double desiredLeftFootYawRad_{0.0};
    double desiredRightFootYawRad_{0.0};
    math::Vec3 swingStartFootPosWorld_{};
    math::Vec3 nextFootTargetWorld_{};
    math::Vec3 desiredLeftFootPosWorld_{};
    math::Vec3 desiredRightFootPosWorld_{};
    math::Vec3 desiredLeftFootVelWorld_{};
    math::Vec3 desiredRightFootVelWorld_{};

    // Phase 7: Continuous walking & post-walk stabilization state
    bool hasStandingTarget_{false};
    bool walkingActive_{false};
    bool deceleratingWalk_{false};
    bool stabilizingAfterWalk_{false};
    bool walkCompletedAndStable_{true};
    bool nextWalkSwingRight_{true};
    bool isContinuousGaitStep_{false};
    bool isFirstWalkStep_{true};
    bool isFinalClosingStep_{false};
    bool isTurnInPlaceStep_{false};
    bool inFlightPhase_{false};
    LocomotionGait requestedGait_{LocomotionGait::Walk};
    LocomotionGait activeGait_{LocomotionGait::Walk};
    double desiredLocomotionSpeedMps_{1.25};
    double currentStepCruiseSpeedMps_{1.25};
    double continuousSwingDurationSeconds_{0.40};
    double continuousSwingElapsedSeconds_{0.0};
    double smoothedGaitBlend_{0.0};
    double dynamicStepComOffsetZ_{0.0};
    double nominalComVelZ_{0.0};
    double desiredLeftFootPitchRad_{0.0};
    double desiredRightFootPitchRad_{0.0};
    math::Vec3 stepComStartXY_{};
    math::Vec3 stepComEndXY_{};
    math::Vec3 nominalComVelXY_{};
    double stabilizeHoldElapsedSeconds_{0.0};
    double postWalkSettleTimerSeconds_{0.0};
    math::Vec3 standingTargetFloorMeters_{};

    // Phase 9: Timeout & progress-monitoring state
    bool isTimedOut_{false};
    std::string timeoutReason_{};
    double initialTargetHorizDistMeters_{0.0};
    double bestProgressDistMeters_{1e9};
    double noProgressElapsedSeconds_{0.0};

    // Separate eye, head, and chest directions and gaze tracking state (Sections 7, 13, 14)
    bool hasLookTarget_{false};
    math::Vec3 lookTargetWorldMeters_{2.0, 0.4, 1.2};
    double targetElapsedSeconds_{0.0};

    double leftEyeYawInHeadRad_{0.0};
    double leftEyePitchInHeadRad_{0.0};
    double rightEyeYawInHeadRad_{0.0};
    double rightEyePitchInHeadRad_{0.0};

    double bodyYawRad_{0.0};
    double desiredBodyYawRad_{0.0};
    double gazeTurnSign_{-1.0};
    math::Quaternion desiredPelvisOrientation_{};
    math::Quaternion desiredSpineLowerOrientation_{};
    math::Quaternion desiredSpineUpperOrientation_{};
    math::Quaternion desiredHeadOrientation_{};
    math::Quaternion desiredUpperArmLeftOrientation_{};
    math::Quaternion desiredLowerArmLeftOrientation_{};
    math::Quaternion desiredHandLeftOrientation_{};
    math::Quaternion desiredUpperArmRightOrientation_{};
    math::Quaternion desiredLowerArmRightOrientation_{};
    math::Quaternion desiredHandRightOrientation_{};
    math::Quaternion desiredUpperLegLeftOrientation_{};
    math::Quaternion desiredLowerLegLeftOrientation_{};
    math::Quaternion desiredUpperLegRightOrientation_{};
    math::Quaternion desiredLowerLegRightOrientation_{};
    double targetPelvisZMeters_{0.96};

    bool targetReachableWithoutWalking_{false};
    bool isHoldingTarget_{false};
    bool wasReachingRightArm_{false};
    double reachMotionElapsedSeconds_{0.0};
    math::Vec3 handControlTargetWorld_{};
    math::Vec3 smoothedElbowPoleWorld_{0.0, 0.15, -0.98};
    double rightPalmAngleErrorRad_{0.0};
    double stepLengthScale_{1.0};
    double armSwingScale_{1.0};
    double smoothedLegSplitMeters_{0.0};
    double smoothedLegSplitVelMps_{0.0};
    double smoothedGaitTwistEnv_{0.0};
    double locomotionHeadingDecouple_{0.0};
    double pelvisGaitYawRad_{0.0};
    double thoraxGaitYawRad_{0.0};
    double spineUpperYawRad_{0.0};
    double handArcClearanceZMeters_{0.0};
    double crouchDepthMeters_{0.0};
    double desiredCrouchDepthMeters_{0.0};
    double crouchVelMps_{0.0};
    double standUpImpulseEnv_{0.0};
    double turnArmPrepSigned_{0.0};
    double smoothedBankRollRad_{0.0};
    double smoothedPelvicListRollRad_{0.0};
    double leftArmCrossBodyYawRad_{0.0};
    double rightArmCrossBodyYawRad_{0.0};
    double prevFwdComSpeedMps_{0.0};
    double followThroughPitchRad_{0.0};
    double followThroughVelRadPerSec_{0.0};
    double tipToeStretchMeters_{0.0};
    double breathingPhaseRad_{0.0};
    double smoothedHeadWorldYawRad_{0.0};
    double smoothedHeadPitchRad_{0.0};

    math::Vec3 leftEyeOriginWorld_{};
    math::Vec3 rightEyeOriginWorld_{};
    math::Vec3 leftEyeDirectionWorld_{1.0, 0.0, 0.0};
    math::Vec3 rightEyeDirectionWorld_{1.0, 0.0, 0.0};
    math::Vec3 eyeDirectionWorld_{1.0, 0.0, 0.0};
    math::Vec3 headDirectionWorld_{1.0, 0.0, 0.0};
    math::Vec3 chestDirectionWorld_{1.0, 0.0, 0.0};

    double pushRemainingSeconds_{0.0};
    math::Vec3 pushForceNewtons_{};
    math::Vec3 lastPushPointWorld_{};

    physics::CenterOfMassState comState_{};
    physics::SupportPolygonState supportState_{};

    double simulationTimeSeconds_{0.0};
    bool hasError_{false};
    std::string errorDetail_{};
};

} // namespace human_sim
