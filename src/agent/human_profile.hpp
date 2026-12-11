#pragma once

#include "core/config.hpp"
#include "core/json.hpp"
#include "math/mat3.hpp"
#include "math/vec3.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace human_sim::agent {

enum class BodyPartId : std::size_t {
    Pelvis = 0,
    SpineLower = 1,
    SpineUpper = 2,
    Head = 3,
    LeftUpperArm = 4,
    LeftLowerArm = 5,
    LeftHand = 6,
    RightUpperArm = 7,
    RightLowerArm = 8,
    RightHand = 9,
    LeftUpperLeg = 10,
    LeftLowerLeg = 11,
    LeftFoot = 12,
    RightUpperLeg = 13,
    RightLowerLeg = 14,
    RightFoot = 15,
    Count = 16
};

[[nodiscard]] std::string_view bodyPartIdToString(BodyPartId id) noexcept;
[[nodiscard]] std::optional<BodyPartId> parseBodyPartId(std::string_view name) noexcept;

enum class JointId : std::size_t {
    SpineLower = 0,
    SpineUpper = 1,
    Neck = 2,
    ShoulderLeft = 3,
    ElbowLeft = 4,
    WristLeft = 5,
    ShoulderRight = 6,
    ElbowRight = 7,
    WristRight = 8,
    HipLeft = 9,
    KneeLeft = 10,
    AnkleLeft = 11,
    HipRight = 12,
    KneeRight = 13,
    AnkleRight = 14,
    Count = 15
};

[[nodiscard]] std::string_view jointIdToString(JointId id) noexcept;
[[nodiscard]] std::optional<JointId> parseJointId(std::string_view name) noexcept;

enum class CollisionShapeKind {
    Box = 0,
    Capsule,
    Cylinder
};

enum class InertiaSource {
    ComputeFromShape = 0,
    ExplicitTensor
};

struct CollisionShapeDescription {
    CollisionShapeKind kind{CollisionShapeKind::Box};
    double sizeXMeters{0.08};
    double sizeYMeters{0.08};
    double sizeZMeters{0.30};
    double radiusMeters{0.04};
    double heightMeters{0.30};
};

struct BodySegmentProfile {
    BodyPartId id{BodyPartId::Pelvis};
    double lengthMeters{0.20};
    double widthMeters{0.08};
    double depthMeters{0.08};
    double massKg{1.0};
    math::Vec3 centerOfMassLocalMeters{0.0, 0.0, 0.0};
    CollisionShapeDescription collisionShape{};
    InertiaSource inertiaSource{InertiaSource::ComputeFromShape};
    math::Mat3 explicitInertiaTensorKgM2{math::Mat3::identity()};
};

struct MorphologyProfile {
    std::array<BodySegmentProfile, static_cast<std::size_t>(BodyPartId::Count)> segments{};
    double hipSpacingMeters{0.18};
    double shoulderSpacingMeters{0.36};
    double shoulderDropMeters{0.03};
    double footBackMeters{0.05};
    double footFrontMeters{0.18};
    double eyeForwardOffsetMeters{0.11};
    double eyeSeparationMeters{0.064};

    [[nodiscard]] const BodySegmentProfile& segment(BodyPartId id) const noexcept {
        return segments[static_cast<std::size_t>(id)];
    }
    [[nodiscard]] BodySegmentProfile& segment(BodyPartId id) noexcept {
        return segments[static_cast<std::size_t>(id)];
    }
    [[nodiscard]] double totalHeightMeters() const noexcept;
    [[nodiscard]] double totalMassKg() const noexcept;
    [[nodiscard]] double leftArmLengthMeters() const noexcept;
    [[nodiscard]] double rightArmLengthMeters() const noexcept;
    [[nodiscard]] double leftLegLengthMeters() const noexcept;
    [[nodiscard]] double rightLegLengthMeters() const noexcept;
    [[nodiscard]] double pelvisCoreRadiusMeters() const noexcept;
    [[nodiscard]] double fullBodySpanRadiusMeters(double armSwingScale = 1.0) const noexcept;
};

// Piecewise linear curve used for Angle-Strength and Velocity-Strength relationships.
struct StrengthCurve {
    std::vector<std::pair<double, double>> points{};

    [[nodiscard]] double evaluate(double x) const noexcept;
    [[nodiscard]] bool isValid(std::string& outError) const;

    static StrengthCurve defaultAngleCurve();
    static StrengthCurve defaultVelocityCurve();
};

enum class JointMotionAxis {
    FlexionExtension = 0,
    AbductionAdduction,
    InternalExternalRotation
};

struct DirectionalStrength {
    bool enabled{true};
    double positiveMaxTorqueNm{100.0};
    double negativeMaxTorqueNm{100.0};
    double positiveMaxAngularSpeedRadPerSec{8.0};
    double negativeMaxAngularSpeedRadPerSec{8.0};
    double passiveStiffnessNmPerRad{8.0};
    double passiveDampingNmsPerRad{1.2};
    StrengthCurve angleStrengthCurve{StrengthCurve::defaultAngleCurve()};
    StrengthCurve velocityStrengthCurve{StrengthCurve::defaultVelocityCurve()};
};

struct JointStrengthProfile {
    JointId joint{JointId::SpineLower};
    DirectionalStrength flexionExtension{};
    DirectionalStrength abductionAdduction{false, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {}, {}};
    DirectionalStrength internalExternalRotation{false, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, {}, {}};
};

struct StrengthProfile {
    std::array<JointStrengthProfile, static_cast<std::size_t>(JointId::Count)> joints{};

    [[nodiscard]] const JointStrengthProfile& joint(JointId id) const noexcept {
        return joints[static_cast<std::size_t>(id)];
    }
    [[nodiscard]] JointStrengthProfile& joint(JointId id) noexcept {
        return joints[static_cast<std::size_t>(id)];
    }
};

struct AxisMobilityRange {
    bool enabled{true};
    double minAngleRadians{-1.0};
    double maxAngleRadians{1.0};
    double softLimitMarginRadians{0.12};
    double softLimitStiffnessNmPerRad{80.0};
    double softLimitDampingNmsPerRad{8.0};
};

struct JointMobilityEntry {
    JointId joint{JointId::SpineLower};
    AxisMobilityRange flexionExtension{};
    AxisMobilityRange abductionAdduction{false, 0.0, 0.0, 0.0, 0.0, 0.0};
    AxisMobilityRange internalExternalRotation{false, 0.0, 0.0, 0.0, 0.0, 0.0};
};

struct JointMobilityProfile {
    std::array<JointMobilityEntry, static_cast<std::size_t>(JointId::Count)> joints{};

    [[nodiscard]] const JointMobilityEntry& joint(JointId id) const noexcept {
        return joints[static_cast<std::size_t>(id)];
    }
    [[nodiscard]] JointMobilityEntry& joint(JointId id) noexcept {
        return joints[static_cast<std::size_t>(id)];
    }
};

struct LimbMotorSkill {
    double controlPrecision{1.0};
    double reactionDelaySeconds{0.10};
    double coordination{1.0};
    double targetVelocityEstimationQuality{1.0};
};

struct MotorSkillProfile {
    LimbMotorSkill leftArm{};
    LimbMotorSkill rightArm{};
    LimbMotorSkill leftLeg{};
    LimbMotorSkill rightLeg{};
};

struct FatigueProfile {
    double leftArmFatigueFactor{1.0};
    double rightArmFatigueFactor{1.0};
    double leftLegFatigueFactor{1.0};
    double rightLegFatigueFactor{1.0};
    double coreFatigueFactor{1.0};
};

enum class HandPreference {
    Left = 0,
    Right,
    Either
};

struct BehaviorProfile {
    HandPreference preferredHand{HandPreference::Right};
    double caution{0.5};
    double effortAversion{0.4};
    double riskTolerance{0.5};
    double paceScale{1.0};
};

struct HumanProfile {
    std::string profileName{"AverageSymmetric"};
    MorphologyProfile morphology{};
    StrengthProfile strength{};
    JointMobilityProfile mobility{};
    MotorSkillProfile motorSkill{};
    FatigueProfile fatigue{};
    BehaviorProfile behavior{};
};

// Runtime torque request / result (Section 15)
struct JointTorqueRequest {
    math::Vec3 requestedTorqueNm{};
    double requestedActivation{1.0};
};

struct JointTorqueResult {
    math::Vec3 requestedTorqueNm{};
    math::Vec3 availableTorqueNm{};
    math::Vec3 appliedTorqueNm{};
    double passiveTorqueNm{0.0};
    double softLimitTorqueNm{0.0};
    double angleStrengthFactor{1.0};
    double velocityStrengthFactor{1.0};
    bool limitedByStrength{false};
    bool limitedByVelocity{false};
    bool limitedByJointRange{false};
    double activation{0.0};
    double saturationRatio{0.0};
};

// Reachability classification (Section 18)
enum class ReachabilityClass {
    GeometricallyUnreachable = 0,
    GeometricallyReachableButStrengthLimited,
    ReachableWithPostureAdjustment,
    ComfortablyReachable
};

[[nodiscard]] std::string_view reachabilityClassToString(ReachabilityClass cls) noexcept;

// Physical capability feedback returned from Controller to Strategy Planner (Section 16)
struct PhysicalCapabilityFeedback {
    bool strengthLimited{false};
    bool speedLimited{false};
    bool reachLimited{false};
    bool balanceLimited{false};

    double lowerBodySaturation{0.0};
    double leftArmSaturation{0.0};
    double rightArmSaturation{0.0};
    double saturationDurationSeconds{0.0};

    double estimatedSafeSpeedMetersPerSecond{0.55};
    double estimatedAccelerationMetersPerSecondSquared{1.2};
    double estimatedDecelerationMetersPerSecondSquared{1.5};
    double maxFeasibleStepLengthLeftMeters{0.34};
    double maxFeasibleStepLengthRightMeters{0.34};

    ReachabilityClass rightArmReachability{ReachabilityClass::ComfortablyReachable};
    ReachabilityClass leftArmReachability{ReachabilityClass::ComfortablyReachable};

    // Extended capability & saturation telemetry
    double estimatedSafeWalkSpeedMps{0.50};
    double estimatedMaxRunSpeedMps{0.85};
    double estimatedMaxJumpHeightMeters{0.35};
    double leftArmMaxReachMeters{0.71};
    double rightArmMaxReachMeters{0.71};
    double leftArmComfortableReachMeters{0.59};
    double rightArmComfortableReachMeters{0.59};
    double leftArmReachCapability{1.0};
    double rightArmReachCapability{1.0};
    double leftSingleLegSupportCapacity{1.0};
    double rightSingleLegSupportCapacity{1.0};
    double rightStancePreference{0.5};
    double maxFeasibleStepLengthMeters{0.32};
    double maxCrouchDepthMeters{0.36};
    double currentBalanceMarginMeters{0.04};
    double balanceRecoveryMargin{1.0};
    double maxJointSaturationRatio{0.0};
    double meanJointSaturationRatio{0.0};
    int saturatedJointCount{0};
    bool anyJointStrengthLimited{false};
    bool anyJointRangeLimited{false};
    bool anyJointVelocityLimited{false};
    ReachabilityClass targetReachabilityClass{ReachabilityClass::ComfortablyReachable};
};

// Factory functions for the 9 required presets (Section 13)
[[nodiscard]] HumanProfile makeAverageSymmetricProfile(const SimulatorConfig& config = {});
[[nodiscard]] std::optional<HumanProfile> makePresetHumanProfile(
    std::string_view presetName,
    const SimulatorConfig& config = {});
[[nodiscard]] std::vector<std::string_view> availableProfilePresetNames();

// Inertia tensor computation & validation (Section 6)
[[nodiscard]] std::optional<math::Vec3> computeSegmentPrincipalInertiaKgM2(
    const BodySegmentProfile& segment,
    std::string& outError);

// Profile validation & JSON serialization (Section 25 & 26)
[[nodiscard]] bool validateHumanProfile(const HumanProfile& profile, std::string& outError);
[[nodiscard]] std::optional<HumanProfile> loadHumanProfileFromJson(
    const JsonValue& jsonObj,
    const SimulatorConfig& baseConfig,
    std::string& outError);
[[nodiscard]] JsonValue humanProfileToJson(const HumanProfile& profile);

// Evaluates available and applied 1-DOF joint torque given angle, angular speed, and profile (Sections 8, 9, 10, 15)
[[nodiscard]] JointTorqueResult evaluateJointTorqueWithStrengthModel(
    double requestedActiveTorqueNm,
    double currentAngleRadians,
    double currentAngularSpeedRadPerSec,
    const DirectionalStrength& dirStrength,
    const AxisMobilityRange& mobility,
    double fatigueFactor = 1.0) noexcept;

} // namespace human_sim::agent
