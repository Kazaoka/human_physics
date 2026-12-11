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
#include "sim/body_model.hpp"
#include "sim/full_body_stand.hpp"

#include <array>
#include <string>
#include <vector>

namespace human_sim {

struct DogProfile {
    std::string profileName{"StandardDog"};
    std::string coatStyle{"shiba"}; // "shiba", "retriever", "toy", "dachshund", "bulldog"

    // Trunk & head morphological proportions (1.0 = Standard medium Shiba/Retriever mix)
    double trunkLengthScale{1.0};
    double trunkWidthScale{1.0};
    double chestDepthScale{1.0};
    double headScale{1.0};
    double headWidthScale{1.0};
    double muzzleLengthScale{1.0};
    double muzzleWidthScale{1.0};
    double tailLengthScale{1.0};
    bool dropEars{false};

    // 4-link digitigrade limb geometry [m]
    double stanceHalfYMeters{0.122};
    double foreUpperLen{0.205};
    double foreLowerLen{0.202};
    double foreMetaLen{0.082};
    double hindUpperLen{0.200};
    double hindLowerLen{0.202};
    double hindMetaLen{0.118};
    double pawHalfX{0.028};
    double pawHalfY{0.031};
    double pawHalfH{0.018};

    // Segment mass distribution [kg]
    double lumbarMassKg{3.8};
    double pelvisMassKg{5.2};
    double chestMassKg{5.7};
    double neckMassKg{1.1};
    double headMassKg{1.7};
    double tailMassKg{0.35};
    double limbMassScale{1.0};

    // Muscle torque & behavioral pace scales
    double coreStrengthScale{1.0};
    double foreStrengthScale{1.0};
    double hindStrengthScale{1.0};
    double agilitySpeedScale{1.0};
    double paceScale{1.0};
};

// Quadrupedal Dog physics character (22 RigidBodies + 21 RevoluteJoints + 4-link digitigrade limbs & compact paw pads).
// Generates standing balance, lateral push recovery, 4-beat Walk / diagonal Trot (Jog) / bounding Gallop (Run),
// floating hocks & pastern suspension during stance/locomotion, plantigrade hock lowering in Sit & Rear-Up,
// Play-Bow low reach, Sit/Paw-Shake mid reach, and Hind-Leg rear-up high reach purely from rigid-body dynamics.
class DogQuadrupedScenario {
public:
    static constexpr std::size_t kBodyCount = 22;
    static constexpr std::size_t kJointCount = 21;

    DogQuadrupedScenario(const SimulatorConfig& config, Logger& logger);

    void reset();
    void step(double dtSeconds);

    void triggerLateralPush(double signY = 1.0) noexcept;
    void triggerCustomPush(const math::Vec3& forceNewtons, double durationSeconds) noexcept;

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
    [[nodiscard]] double headYawWorldRadians() const noexcept;
    [[nodiscard]] double chestYawWorldRadians() const noexcept;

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

    void startWalkToStandingTarget(const math::Vec3& standingTargetFloorMeters) noexcept;
    void startWalkForReachTarget(const math::Vec3& reachTargetWorldMeters) noexcept;
    [[nodiscard]] bool hasStandingTarget() const noexcept { return hasStandingTarget_; }
    [[nodiscard]] math::Vec3 standingTargetWorld() const noexcept { return standingTargetFloorMeters_; }
    [[nodiscard]] double pelvisDistanceToStandingTargetMeters() const noexcept;
    [[nodiscard]] double horizontalComSpeedMetersPerSecond() const noexcept;
    [[nodiscard]] bool isWalkingActive() const noexcept { return walkingActive_; }
    [[nodiscard]] bool isStepping() const noexcept { return stepSubPhase_ != StepSubPhase::None; }
    [[nodiscard]] StepSubPhase stepSubPhase() const noexcept { return stepSubPhase_; }
    [[nodiscard]] LocomotionGait activeLocomotionGait() const noexcept { return activeGait_; }
    [[nodiscard]] bool isInFlightPhase() const noexcept { return inFlightPhase_; }
    [[nodiscard]] double desiredLocomotionSpeedMps() const noexcept { return desiredLocomotionSpeedMps_; }
    void setDesiredLocomotionSpeedAndGait(double desiredSpeedMps, LocomotionGait requestedGait) noexcept;
    [[nodiscard]] bool isDeceleratingWalk() const noexcept { return deceleratingWalk_; }
    [[nodiscard]] bool isStabilizingAfterWalk() const noexcept { return stabilizingAfterWalk_; }
    [[nodiscard]] bool isWalkCompletedAndStable() const noexcept { return walkCompletedAndStable_; }
    [[nodiscard]] double stabilizeHoldElapsedSeconds() const noexcept { return stabilizeHoldElapsedSeconds_; }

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

    [[nodiscard]] math::Vec3 pelvisPositionWorld() const noexcept { return bodies_[1].position; }
    [[nodiscard]] math::Vec3 pelvisVelocityWorld() const noexcept { return bodies_[1].linearVelocity; }
    [[nodiscard]] math::Vec3 leftEyeOriginWorld() const noexcept { return leftEyeOriginWorld_; }
    [[nodiscard]] math::Vec3 rightEyeOriginWorld() const noexcept { return rightEyeOriginWorld_; }
    [[nodiscard]] math::Vec3 gazeDirectionUnitWorld() const noexcept { return eyeDirectionWorld_; }

    void updateActiveTargetCoordinate(
        const math::Vec3& predictedTargetWorldMeters,
        const math::Vec3* waypointOrStandingTargetFloorMeters = nullptr,
        double stepLengthScale = 1.0,
        double handArcClearanceZMeters = 0.0,
        double armSwingScale = 1.0,
        double desiredSpeedMps = -1.0,
        LocomotionGait requestedGait = LocomotionGait::Walk) noexcept;

    [[nodiscard]] bool setHumanProfile(const agent::HumanProfile& profile, std::string& outError);
    [[nodiscard]] bool setDogProfile(const DogProfile& dogProfile, std::string& outError);
    [[nodiscard]] bool setDogProfilePreset(std::string_view presetName, std::string& outError);
    [[nodiscard]] static std::optional<DogProfile> makePresetDogProfile(std::string_view presetName);
    [[nodiscard]] const DogProfile& dogProfile() const noexcept { return dogProfile_; }
    [[nodiscard]] double shoulderHeightMeters() const noexcept { return nominalHipZ_; }
    [[nodiscard]] double legLengthScale() const noexcept { return legScale_; }
    [[nodiscard]] double bodyLengthMeters() const noexcept { return 2.0 * halfWheelbaseX_ + 0.28 * dogProfile_.trunkLengthScale; }
    [[nodiscard]] double maxReachHeightMeters() const noexcept { return maxReachHeight_; }
    [[nodiscard]] const agent::HumanProfile& humanProfile() const noexcept { return profile_; }
    [[nodiscard]] const agent::PhysicalCapabilityFeedback& capabilityFeedback() const noexcept {
        return capabilityFeedback_;
    }

    [[nodiscard]] const physics::CenterOfMassState& centerOfMass() const noexcept { return comState_; }
    [[nodiscard]] const physics::SupportPolygonState& supportPolygon() const noexcept { return supportState_; }
    [[nodiscard]] double pelvisUpDotZ() const noexcept;
    [[nodiscard]] double chestUpDotZ() const noexcept;
    [[nodiscard]] double headUpDotZ() const noexcept;
    [[nodiscard]] double crouchDepthMeters() const noexcept { return crouchDepthMeters_; }
    [[nodiscard]] double rearUpPitchRadians() const noexcept { return rearUpPitchRad_; }
    [[nodiscard]] double spineLateralBendRadians() const noexcept { return spineBendYawRad_; }
    [[nodiscard]] double bankRollRadians() const noexcept { return bankRollRad_; }
    [[nodiscard]] double playBowDepthAlpha() const noexcept { return playBowAlpha_; }
    [[nodiscard]] double sitDepthAlpha() const noexcept { return sitAlpha_; }
    [[nodiscard]] double headTiltRollRadians() const noexcept { return headTiltRollRad_; }
    [[nodiscard]] bool sawAerialFlightPhase() const noexcept { return sawAerialFlightPhase_; }
    [[nodiscard]] math::Vec3 foreElbowPositionWorld(bool rightSide = true) const noexcept;
    [[nodiscard]] math::Vec3 foreCarpusPositionWorld(bool rightSide = true) const noexcept;
    [[nodiscard]] math::Vec3 hindStiflePositionWorld(bool rightSide = true) const noexcept;
    [[nodiscard]] math::Vec3 hindHockPositionWorld(bool rightSide = true) const noexcept;
    [[nodiscard]] int groundedPawCount() const noexcept { return groundedPawCount_; }
    [[nodiscard]] const std::array<bool, 4>& groundedPaws() const noexcept { return groundedPaws_; }
    [[nodiscard]] bool isShiftingWeight() const noexcept {
        return hasLookTarget_ && threePawShiftAlpha_ > 0 && !wasReachingFrontPaw_;
    }

    [[nodiscard]] BodyPose buildCurrentBodyPose() const;
    [[nodiscard]] JsonValue toJson() const;

private:
    void updateQuadrupedWalkPlanner(double dtSeconds) noexcept;
    void updateQuadrupedGaitAndPaws(double dtSeconds) noexcept;
    void updateGazeSpineAndTailTargets(double dtSeconds) noexcept;
    void updateFrontPawReachAndIk(double dtSeconds) noexcept;
    void updateFourLegIk() noexcept;
    void applyBalanceControl(double dtSeconds) noexcept;
    void refreshBalanceMetrics() noexcept;
    void updateCapabilityTelemetry(double dtSeconds) noexcept;
    void failWithDiagnostics(const std::string& reason);

    SimulatorConfig config_;
    Logger& logger_;
    FullBodyStandConfig fbConfig_;
    DogProfile dogProfile_{};
    agent::HumanProfile profile_;
    agent::PhysicalCapabilityFeedback capabilityFeedback_{};

    std::array<physics::RigidBody, kBodyCount> bodies_{};
    std::array<math::Vec3, kBodyCount> halfExtents_{};
    std::vector<physics::RevoluteJoint> joints_{};
    std::vector<std::pair<std::size_t, std::size_t>> jointBodyPairs_{};

    physics::FloorContactSolver floorSolver_;
    std::vector<math::Vec3> pawLocalCorners_;
    std::vector<math::Vec3> hockLocalCorners_;
    std::array<std::vector<physics::FloorContact>, 4> pawContacts_{};
    std::array<bool, 4> groundedPaws_{};
    int groundedPawCount_{4};

    double foreUpperLen_{0.205};
    double foreLowerLen_{0.202};
    double foreMetaLen_{0.082};
    double hindUpperLen_{0.200};
    double hindLowerLen_{0.202};
    double hindMetaLen_{0.118};
    double legUpperLen_{0.205};
    double legLowerLen_{0.202};
    double pawHalfX_{0.028};
    double pawHalfY_{0.031};
    double pawHalfH_{0.018};
    double stanceHalfY_{0.122};
    double halfWheelbaseX_{0.285};
    double legScale_{1.0};
    double nominalHipZ_{0.45};
    double lowHeight_{0.35};
    double highHeight_{0.72};
    double maxReachHeight_{1.18};
    double maxRearPitchCapRad_{1.36};
    double rearUpStrengthRatio_{1.0};
    double standingComForwardOffsetM_{0.0};

    // 4 paws: 0 = FrontLeft (HandLeft), 1 = FrontRight (HandRight / reaching paw),
    //         2 = HindLeft (FootLeft),  3 = HindRight (FootRight)
    std::array<math::Vec3, 4> initialPawPos_{};
    std::array<math::Vec3, 4> desiredPawPosWorld_{};
    std::array<math::Vec3, 4> desiredPawVelWorld_{};
    std::array<math::Vec3, 4> swingStartPawPosWorld_{};
    std::array<math::Vec3, 4> nextPawTargetWorld_{};
    std::array<double, 4> pawYawRad_{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> desiredPawYawRad_{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> desiredPawPitchRad_{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> swingStartPawYawRad_{0.0, 0.0, 0.0, 0.0};
    std::array<bool, 4> pawIsSwinging_{false, false, false, false};

    math::Vec3 nominalComXYMeters_{};
    math::Vec3 nominalComVelXY_{};
    math::Vec3 referenceCenter_{};
    double stepYawStart_{0.0};
    double stepYawEnd_{0.0};
    bool autoWalk_{true};
    bool closingStepActive_{false};
    double gaitPhase_{0.0};
    double currentCruiseSpeedMps_{0.0};
    double yawRateRadPerSec_{0.0};
    double spineBendYawRad_{0.0};
    double bankRollRad_{0.0};
    double dynamicBounceZ_{0.0};
    bool sawAerialFlightPhase_{false};

    StepSubPhase stepSubPhase_{StepSubPhase::None};
    bool nextPairDiagonalA_{true};
    int walkBeatIndex_{0};
    double continuousSwingDurationSeconds_{0.28};
    double continuousSwingElapsedSeconds_{0.0};
    math::Vec3 stepComStartXY_{};
    math::Vec3 stepComEndXY_{};

    bool hasStandingTarget_{false};
    bool walkingActive_{false};
    bool deceleratingWalk_{false};
    bool stabilizingAfterWalk_{false};
    bool walkCompletedAndStable_{true};
    bool inFlightPhase_{false};
    LocomotionGait requestedGait_{LocomotionGait::Walk};
    LocomotionGait activeGait_{LocomotionGait::Walk};
    double desiredLocomotionSpeedMps_{1.40};
    double stabilizeHoldElapsedSeconds_{0.0};
    math::Vec3 standingTargetFloorMeters_{};

    bool isTimedOut_{false};
    std::string timeoutReason_{};

    bool hasLookTarget_{false};
    math::Vec3 lookTargetWorldMeters_{1.6, 0.2, 0.55};
    math::Vec3 approachTargetWorld_{};
    double targetElapsedSeconds_{0.0};

    double leftEyeYawInHeadRad_{0.0};
    double rightEyeYawInHeadRad_{0.0};

    double bodyYawRad_{0.0};
    double desiredBodyYawRad_{0.0};
    double reachTargetHeadingRad_{0.0};
    double tailWagPhaseRad_{0.0};
    double breathingPhaseRad_{0.0};
    double crouchDepthMeters_{0.0};
    double playBowAlpha_{0.0};
    double sitAlpha_{0.0};
    double rearUpPitchRad_{0.0};
    double threePawShiftAlpha_{0.0};
    double rearUpAlpha_{0.0};
    double reachArcAlpha_{0.0};
    math::Vec3 reachStartTipWorld_{};
    double headTiltRollRad_{0.0};
    double smoothedHeadYawRelRad_{0.0};
    double smoothedHeadPitchRad_{0.0};

    std::array<math::Quaternion, kBodyCount> desiredBodyOrientations_{};
    std::array<double, kBodyCount> motorStrengthScale_{};

    bool targetReachableWithoutWalking_{false};
    bool isHoldingTarget_{false};
    bool wasReachingFrontPaw_{false};
    math::Vec3 handControlTargetWorld_{};
    double rightPalmAngleErrorRad_{0.0};
    double stepLengthScale_{1.0};
    double handArcClearanceZMeters_{0.0};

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
