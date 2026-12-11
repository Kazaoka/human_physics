#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace human_sim {

struct ServerConfig {
    std::string bindAddress{"127.0.0.1"};
    std::uint16_t port{8080};
    std::string webRootDirectory{"web"};
    int pollTimeoutMilliseconds{5};
    bool openBrowserOnStart{true};
    bool exitWhenBrowserCloses{true};
    double browserDisconnectGraceSeconds{5.0};
    double browserFirstConnectTimeoutSeconds{30.0};
};

struct SimulationConfig {
    double physicsFrequencyHz{120.0};
    double snapshotFrequencyHz{30.0};
    double maxFrameDeltaSeconds{0.1};
    bool startPaused{false};
};

struct ValidationConfig {
    double maximumTargetCoordinateMeters{100.0};
    double minimumTargetZMeters{-2.0};
    double maximumTargetZMeters{10.0};
    double defaultTargetXMeters{2.0};
    double defaultTargetYMeters{0.4};
    double defaultTargetZMeters{1.2};
};

struct LoggingConfig {
    std::string logFilePath{"simulator.log"};
    bool enableConsoleOutput{true};
};

struct BodyDimensionsConfig {
    double footHalfThicknessMeters{0.03};
    double footBackMeters{0.05};
    double footFrontMeters{0.18};
    double upperLegLengthMeters{0.45};
    double lowerLegLengthMeters{0.45};
    double hipWidthMeters{0.18};
    double spineLowerLengthMeters{0.20};
    double spineUpperLengthMeters{0.26};
    double headLengthMeters{0.26};
    double shoulderWidthMeters{0.36};
    double shoulderDropMeters{0.03};
    double upperArmLengthMeters{0.30};
    double lowerArmLengthMeters{0.26};
    double handLengthMeters{0.18};
    double eyeForwardOffsetMeters{0.11};
    double eyeSeparationMeters{0.064};
    double limbHalfThicknessMeters{0.04};
    double torsoHalfThicknessMeters{0.10};
    double headHalfThicknessMeters{0.10};
};

struct PhysicsConfig {
    double gravityZMetersPerSecondSquared{-9.80665};
    int solverIterations{10};
    double contactDistanceMeters{0.05};
    double contactSlopMeters{0.0005};
    double positionCorrectionBaumgarte{0.2};
    double restitution{0.2};
    double restitutionThresholdMetersPerSecond{0.5};
    double friction{0.6};
    double maxSpeedMetersPerSecond{50.0};
    double maxAngularSpeedRadiansPerSecond{100.0};
};

struct DropTestConfig {
    bool enabled{true};
    double boxSizeXMeters{0.3};
    double boxSizeYMeters{0.2};
    double boxSizeZMeters{0.2};
    double massKg{5.0};
    double initialXMeters{1.0};
    double initialYMeters{-0.8};
    double initialZMeters{2.0};
    double initialPitchRadians{0.15};
    double restingLinearSpeedMetersPerSecond{0.02};
    double restingAngularSpeedRadiansPerSecond{0.05};
    double restingHoldSeconds{0.5};
    double offCenterLocalXMeters{0.12};
    double offCenterLocalYMeters{0.08};
    double offCenterLocalZMeters{0.08};
    double offCenterForceXNewtons{15.0};
    double offCenterForceYNewtons{10.0};
    double offCenterForceZNewtons{38.0};
    double offCenterDurationSeconds{0.15};
};

struct PendulumTestConfig {
    bool enabled{true};
    double anchorXMeters{0.0};
    double anchorYMeters{-1.0};
    double anchorZMeters{1.35};
    double parentSizeXMeters{0.18};
    double parentSizeYMeters{0.18};
    double parentSizeZMeters{0.10};
    double childLengthMeters{0.50};
    double childHalfThicknessMeters{0.035};
    double childMassKg{2.0};
    double initialAngleRadians{0.0};
    double targetAngleRadians{0.5235987755982988}; // 30 degrees in radians
    double minAngleRadians{-1.0471975511965976};   // -60 degrees in radians
    double maxAngleRadians{1.0471975511965976};    // +60 degrees in radians
    double maxTorqueNm{60.0};
    double maxAngularSpeedRadiansPerSecond{8.0};
    double stiffnessKp{160.0};
    double dampingKd{18.0};
    bool motorEnabled{true};
    bool limitsEnabled{true};
};

struct SingleLegTestConfig {
    bool enabled{true};
    double hipXMeters{-0.75};
    double hipYMeters{0.90};
    double hipZMeters{0.96};
    double pelvisSizeXMeters{0.24};
    double pelvisSizeYMeters{0.24};
    double pelvisSizeZMeters{0.12};
    double upperLegLengthMeters{0.45};
    double lowerLegLengthMeters{0.45};
    double limbHalfThicknessMeters{0.04};
    double footBackMeters{0.05};
    double footFrontMeters{0.18};
    double footHalfWidthMeters{0.045};
    double footHalfThicknessMeters{0.03};
    double upperLegMassKg{7.0};
    double lowerLegMassKg{4.0};
    double footMassKg{1.2};

    double hipMinAngleRadians{-1.2217304763960306};   // -70 deg
    double hipMaxAngleRadians{0.7853981633974483};    // +45 deg
    double hipMaxTorqueNm{180.0};
    double hipMaxAngularSpeedRadiansPerSecond{10.0};
    double hipStiffnessKp{350.0};
    double hipDampingKd{35.0};
    double hipTargetAngleRadians{0.0};

    double kneeMinAngleRadians{0.0};                  // 0 deg (straight)
    double kneeMaxAngleRadians{2.181661564992912};    // +125 deg (flexion)
    double kneeMaxTorqueNm{180.0};
    double kneeMaxAngularSpeedRadiansPerSecond{10.0};
    double kneeStiffnessKp{350.0};
    double kneeDampingKd{35.0};
    double kneeTargetAngleRadians{0.0};

    double ankleMinAngleRadians{-0.7853981633974483}; // -45 deg
    double ankleMaxAngleRadians{0.7853981633974483};  // +45 deg
    double ankleMaxTorqueNm{120.0};
    double ankleMaxAngularSpeedRadiansPerSecond{10.0};
    double ankleStiffnessKp{240.0};
    double ankleDampingKd{24.0};
    double ankleTargetAngleRadians{0.0};
};

struct LowerBodyTestConfig {
    bool enabled{true};
    double pelvisXMeters{-0.90};
    double pelvisYMeters{0.0};
    double pelvisZMeters{0.96};
    double hipWidthMeters{0.20};
    double pelvisSizeXMeters{0.22};
    double pelvisSizeZMeters{0.12};
    double pelvisMassKg{12.0};

    double upperLegLengthMeters{0.45};
    double lowerLegLengthMeters{0.45};
    double limbHalfThicknessMeters{0.04};
    double footBackMeters{0.05};
    double footFrontMeters{0.18};
    double footHalfWidthMeters{0.045};
    double footHalfThicknessMeters{0.03};
    double upperLegMassKg{7.0};
    double lowerLegMassKg{4.0};
    double footMassKg{1.2};

    double hipMinAngleRadians{-1.2217304763960306};   // -70 deg
    double hipMaxAngleRadians{0.7853981633974483};    // +45 deg
    double hipMaxTorqueNm{200.0};
    double hipMaxAngularSpeedRadiansPerSecond{10.0};
    double hipStiffnessKp{400.0};
    double hipDampingKd{40.0};

    double kneeMinAngleRadians{0.0};                  // 0 deg
    double kneeMaxAngleRadians{2.181661564992912};    // +125 deg
    double kneeMaxTorqueNm{200.0};
    double kneeMaxAngularSpeedRadiansPerSecond{10.0};
    double kneeStiffnessKp{400.0};
    double kneeDampingKd{40.0};

    double ankleMinAngleRadians{-0.7853981633974483}; // -45 deg
    double ankleMaxAngleRadians{0.7853981633974483};  // +45 deg
    double ankleMaxTorqueNm{140.0};
    double ankleMaxAngularSpeedRadiansPerSecond{10.0};
    double ankleStiffnessKp{280.0};
    double ankleDampingKd{28.0};
    double defaultPlantarPressRadians{0.05235987755982988}; // +3 deg slight plantar press for load
};

struct FullBodyStandConfig {
    bool enabled{true};
    double pelvisMassKg{12.0};
    double spineLowerMassKg{8.0};
    double spineUpperMassKg{12.0};
    double headMassKg{4.8};
    double upperArmMassKg{2.2};
    double lowerArmMassKg{1.4};
    double handMassKg{0.5};
    double upperLegMassKg{7.5};
    double lowerLegMassKg{4.2};
    double footMassKg{1.2};

    double legJointMaxTorqueNm{240.0};
    double legJointStiffnessKp{450.0};
    double legJointDampingKd{45.0};

    double torsoJointMaxTorqueNm{260.0};
    double torsoJointStiffnessKp{520.0};
    double torsoJointDampingKd{52.0};

    double armJointMaxTorqueNm{90.0};
    double armJointStiffnessKp{160.0};
    double armJointDampingKd{20.0};

    // Active balance feedback gains
    double comHorizontalKp{1400.0};
    double comHorizontalKd{260.0};
    double postureOrientationKp{900.0};
    double postureOrientationKd{140.0};
    double ankleComPitchFeedbackGain{1.8};
    double hipComPitchFeedbackGain{1.4};

    // Lateral push disturbance parameters
    double lateralPushForceYNewtons{130.0};
    double lateralPushDurationSeconds{0.18};

    // Phase 4: Gaze, Head, and Chest sequential tracking parameters (Sections 13 & 14)
    double eyeMaxYawRadians{0.6108652381980153};       // +/- 35 degrees
    double eyeMaxPitchUpRadians{0.3490658503988659};   // +20 degrees
    double eyeMaxPitchDownRadians{-0.5235987755982988}; // -30 degrees
    double eyeResponseSpeedRadiansPerSecond{18.0};

    double headDelaySeconds{0.10};
    double chestDelaySeconds{0.20};

    double headMaxYawRadians{1.1344640137963142};      // +/- 65 degrees
    double headMaxPitchRadians{0.4363323129985824};    // +/- 25 degrees
    double chestMaxYawRadians{0.6108652381980153};     // +/- 35 degrees
    double chestMaxPitchRadians{0.2617993877991494};   // +/- 15 degrees

    // Phase 5: Standing right-arm reach, hand approach, and grasp parameters (Sections 15, 19, 20, 21)
    double comfortableReachRatio{0.78};
    double maximumReachRatio{0.96};
    double armExtendDelaySeconds{0.25};
    double handApproachSpeedMetersPerSecond{0.35};
    double handNearSpeedMetersPerSecond{0.03};
    double handSlowdownDistanceMeters{0.30};
    double holdingDistanceThresholdMeters{0.025};
    double holdingSpeedThresholdMetersPerSecond{0.10};
    double holdingPalmAngleThresholdRadians{0.5235987755982988}; // 30 degrees

    // Phase 6: Single-step gait parameters (Section 17)
    double stepLengthMeters{0.28};
    double stepFootClearanceMeters{0.08};
    double shiftWeightDurationSeconds{0.25};
    double liftFootDurationSeconds{0.12};
    double swingFootDurationSeconds{0.32};
    double placeFootDurationSeconds{0.14};
    double transferWeightDurationSeconds{0.25};
    // Cruise walking: forward COM reference speed kept through each step (0 = disabled, step-to-midpoint gait).
    double walkCruiseSpeedMetersPerSecond{0.0};
    // Scale of the virtual vertical COM support (1.0 = current behavior; lower values rely on foot contacts).
    double comVerticalSupportScale{1.0};

    // Phase 7: Continuous walking, StandingTarget, and stopping parameters (Sections 16, 17, 18)
    double standingTargetStandoffMeters{0.54};
    double standingTargetLeftOffsetMeters{0.08};
    double maxStrideLengthMeters{0.36};
    double minStrideLengthMeters{0.08};
    double stopDistanceThresholdMeters{0.08};
    double stopSpeedThresholdMetersPerSecond{0.08};
    double stabilizeHoldDurationSeconds{0.30};

    // Phase 9: Hardening & Reach timeout parameters
    double reachTimeoutSeconds{22.0};
};

struct SimulatorConfig {
    ServerConfig server{};
    SimulationConfig simulation{};
    ValidationConfig validation{};
    LoggingConfig logging{};
    BodyDimensionsConfig body{};
    PhysicsConfig physics{};
    DropTestConfig dropTest{};
    PendulumTestConfig pendulumTest{};
    SingleLegTestConfig singleLegTest{};
    LowerBodyTestConfig lowerBodyTest{};
    FullBodyStandConfig fullBodyStand{};
};

struct ConfigLoadResult {
    bool success{false};
    SimulatorConfig config{};
    std::string errorMessage{};
};

[[nodiscard]] ConfigLoadResult loadConfigFromJsonString(std::string_view jsonText);
[[nodiscard]] ConfigLoadResult loadConfigFromFile(const std::string& filePath);
[[nodiscard]] bool validateSimulatorConfig(const SimulatorConfig& config, std::string& outError);

} // namespace human_sim
