#include "agent/human_profile.hpp"
#include "math/numeric.hpp"

#include <algorithm>
#include <cmath>
#include <set>

namespace human_sim::agent {

namespace {

constexpr std::array<std::pair<BodyPartId, std::string_view>, static_cast<std::size_t>(BodyPartId::Count)>
    kBodyPartNames{{
        {BodyPartId::Pelvis, "Pelvis"},
        {BodyPartId::SpineLower, "SpineLower"},
        {BodyPartId::SpineUpper, "SpineUpper"},
        {BodyPartId::Head, "Head"},
        {BodyPartId::LeftUpperArm, "LeftUpperArm"},
        {BodyPartId::LeftLowerArm, "LeftLowerArm"},
        {BodyPartId::LeftHand, "LeftHand"},
        {BodyPartId::RightUpperArm, "RightUpperArm"},
        {BodyPartId::RightLowerArm, "RightLowerArm"},
        {BodyPartId::RightHand, "RightHand"},
        {BodyPartId::LeftUpperLeg, "LeftUpperLeg"},
        {BodyPartId::LeftLowerLeg, "LeftLowerLeg"},
        {BodyPartId::LeftFoot, "LeftFoot"},
        {BodyPartId::RightUpperLeg, "RightUpperLeg"},
        {BodyPartId::RightLowerLeg, "RightLowerLeg"},
        {BodyPartId::RightFoot, "RightFoot"},
    }};

constexpr std::array<std::pair<JointId, std::string_view>, static_cast<std::size_t>(JointId::Count)>
    kJointNames{{
        {JointId::SpineLower, "SpineLowerJoint"},
        {JointId::SpineUpper, "SpineUpperJoint"},
        {JointId::Neck, "NeckJoint"},
        {JointId::ShoulderLeft, "ShoulderLeft"},
        {JointId::ElbowLeft, "ElbowLeft"},
        {JointId::WristLeft, "WristLeft"},
        {JointId::ShoulderRight, "ShoulderRight"},
        {JointId::ElbowRight, "ElbowRight"},
        {JointId::WristRight, "WristRight"},
        {JointId::HipLeft, "HipLeft"},
        {JointId::KneeLeft, "KneeLeft"},
        {JointId::AnkleLeft, "AnkleLeft"},
        {JointId::HipRight, "HipRight"},
        {JointId::KneeRight, "KneeRight"},
        {JointId::AnkleRight, "AnkleRight"},
    }};

void scaleDirectionalStrength(DirectionalStrength& ds, double scale) noexcept {
    ds.positiveMaxTorqueNm *= scale;
    ds.negativeMaxTorqueNm *= scale;
}

void scaleJointStrength(JointStrengthProfile& jsp, double scale) noexcept {
    scaleDirectionalStrength(jsp.flexionExtension, scale);
    scaleDirectionalStrength(jsp.abductionAdduction, scale);
    scaleDirectionalStrength(jsp.internalExternalRotation, scale);
}

void scaleAllJointStrengths(StrengthProfile& sp, double scale) noexcept {
    for (auto& j : sp.joints) {
        scaleJointStrength(j, scale);
    }
}

void scaleMorphologyUniform(MorphologyProfile& m, double lengthScale, double massScale) noexcept {
    m.hipSpacingMeters *= lengthScale;
    m.shoulderSpacingMeters *= lengthScale;
    m.shoulderDropMeters *= lengthScale;
    m.footBackMeters *= lengthScale;
    m.footFrontMeters *= lengthScale;
    m.eyeForwardOffsetMeters *= lengthScale;
    m.eyeSeparationMeters *= lengthScale;
    for (auto& seg : m.segments) {
        seg.lengthMeters *= lengthScale;
        seg.widthMeters *= lengthScale;
        seg.depthMeters *= lengthScale;
        seg.massKg *= massScale;
        seg.centerOfMassLocalMeters = seg.centerOfMassLocalMeters * lengthScale;
        seg.collisionShape.sizeXMeters *= lengthScale;
        seg.collisionShape.sizeYMeters *= lengthScale;
        seg.collisionShape.sizeZMeters *= lengthScale;
        seg.collisionShape.radiusMeters *= lengthScale;
        seg.collisionShape.heightMeters *= lengthScale;
    }
}

} // namespace

std::string_view bodyPartIdToString(BodyPartId id) noexcept {
    const auto idx = static_cast<std::size_t>(id);
    if (idx < kBodyPartNames.size()) {
        return kBodyPartNames[idx].second;
    }
    return "Unknown";
}

std::optional<BodyPartId> parseBodyPartId(std::string_view name) noexcept {
    for (const auto& [id, str] : kBodyPartNames) {
        if (str == name) {
            return id;
        }
    }
    return std::nullopt;
}

std::string_view jointIdToString(JointId id) noexcept {
    const auto idx = static_cast<std::size_t>(id);
    if (idx < kJointNames.size()) {
        return kJointNames[idx].second;
    }
    return "Unknown";
}

std::optional<JointId> parseJointId(std::string_view name) noexcept {
    for (const auto& [id, str] : kJointNames) {
        if (str == name) {
            return id;
        }
    }
    return std::nullopt;
}

std::string_view reachabilityClassToString(ReachabilityClass cls) noexcept {
    switch (cls) {
        case ReachabilityClass::GeometricallyUnreachable:
            return "GeometricallyUnreachable";
        case ReachabilityClass::GeometricallyReachableButStrengthLimited:
            return "GeometricallyReachableButStrengthLimited";
        case ReachabilityClass::ReachableWithPostureAdjustment:
            return "ReachableWithPostureAdjustment";
        case ReachabilityClass::ComfortablyReachable:
            return "ComfortablyReachable";
    }
    return "Unknown";
}

double MorphologyProfile::totalHeightMeters() const noexcept {
    const double footHeight = segment(BodyPartId::LeftFoot).lengthMeters;
    const double legHeight = std::max(leftLegLengthMeters(), rightLegLengthMeters());
    const double torsoHeight =
        segment(BodyPartId::SpineLower).lengthMeters +
        segment(BodyPartId::SpineUpper).lengthMeters +
        segment(BodyPartId::Head).lengthMeters;
    return footHeight + legHeight + torsoHeight;
}

double MorphologyProfile::totalMassKg() const noexcept {
    double sum = 0.0;
    for (const auto& seg : segments) {
        sum += seg.massKg;
    }
    return sum;
}

double MorphologyProfile::leftArmLengthMeters() const noexcept {
    return segment(BodyPartId::LeftUpperArm).lengthMeters +
           segment(BodyPartId::LeftLowerArm).lengthMeters +
           segment(BodyPartId::LeftHand).lengthMeters;
}

double MorphologyProfile::rightArmLengthMeters() const noexcept {
    return segment(BodyPartId::RightUpperArm).lengthMeters +
           segment(BodyPartId::RightLowerArm).lengthMeters +
           segment(BodyPartId::RightHand).lengthMeters;
}

double MorphologyProfile::leftLegLengthMeters() const noexcept {
    return segment(BodyPartId::LeftUpperLeg).lengthMeters +
           segment(BodyPartId::LeftLowerLeg).lengthMeters;
}

double MorphologyProfile::rightLegLengthMeters() const noexcept {
    return segment(BodyPartId::RightUpperLeg).lengthMeters +
           segment(BodyPartId::RightLowerLeg).lengthMeters;
}

double MorphologyProfile::pelvisCoreRadiusMeters() const noexcept {
    const auto& p = segment(BodyPartId::Pelvis);
    return 0.5 * std::max(p.widthMeters, p.depthMeters) * 0.62;
}

double MorphologyProfile::fullBodySpanRadiusMeters(double armSwingScale) const noexcept {
    const double maxArmLen = std::max(leftArmLengthMeters(), rightArmLengthMeters());
    const double halfShoulder = shoulderSpacingMeters * 0.5;
    const double effectiveArmSpread =
        segment(BodyPartId::RightUpperArm).widthMeters +
        0.16 * std::clamp(armSwingScale, 0.0, 1.5) * (maxArmLen / 0.74);
    return halfShoulder + effectiveArmSpread;
}

double StrengthCurve::evaluate(double x) const noexcept {
    if (points.empty() || !std::isfinite(x)) {
        return 1.0;
    }
    if (x <= points.front().first) {
        return points.front().second;
    }
    if (x >= points.back().first) {
        return points.back().second;
    }
    for (std::size_t i = 0; i + 1 < points.size(); ++i) {
        const double x0 = points[i].first;
        const double x1 = points[i + 1].first;
        if (x >= x0 && x <= x1) {
            const double span = x1 - x0;
            if (span <= 1e-12) {
                return points[i].second;
            }
            const double t = (x - x0) / span;
            return points[i].second + t * (points[i + 1].second - points[i].second);
        }
    }
    return 1.0;
}

bool StrengthCurve::isValid(std::string& outError) const {
    if (points.size() < 2) {
        outError = "StrengthCurve must have at least 2 points";
        return false;
    }
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto [x, y] = points[i];
        if (!std::isfinite(x) || !std::isfinite(y)) {
            outError = "StrengthCurve contains non-finite value";
            return false;
        }
        if (y < 0.0) {
            outError = "StrengthCurve output factor must not be negative";
            return false;
        }
        if (i > 0 && x <= points[i - 1].first) {
            outError = "StrengthCurve input x values must be strictly increasing";
            return false;
        }
    }
    return true;
}

StrengthCurve StrengthCurve::defaultAngleCurve() {
    // Normalized joint angle position u in [-1.0 (min limit), 0.0 (mid/neutral), +1.0 (max limit)]:
    // Strongest near neutral (1.0), tapering to 0.55 near joint range limits (Section 9).
    StrengthCurve curve{};
    curve.points = {
        {-1.0, 0.55},
        {-0.6, 0.88},
        {0.0, 1.00},
        {0.6, 0.88},
        {1.0, 0.55}};
    return curve;
}

StrengthCurve StrengthCurve::defaultVelocityCurve() {
    // Normalized shortening velocity v_norm = omega_along_torque / maxOmega in [-1.0, +1.0]:
    // Eccentric (opposing motion, v_norm < 0) allows up to 1.15x holding resistance,
    // while fast concentric shortening (v_norm -> +1.0) drops active torque to 0.20 (Section 9).
    StrengthCurve curve{};
    curve.points = {
        {-1.0, 1.15},
        {-0.3, 1.08},
        {0.0, 1.00},
        {0.5, 0.65},
        {1.0, 0.20}};
    return curve;
}

HumanProfile makeAverageSymmetricProfile(const SimulatorConfig& config) {
    const BodyDimensionsConfig& dims = config.body;
    const FullBodyStandConfig& fb = config.fullBodyStand;

    HumanProfile profile{};
    profile.profileName = "AverageSymmetric";

    MorphologyProfile& m = profile.morphology;
    m.hipSpacingMeters = dims.hipWidthMeters;
    m.shoulderSpacingMeters = dims.shoulderWidthMeters;
    m.shoulderDropMeters = dims.shoulderDropMeters;
    m.footBackMeters = dims.footBackMeters;
    m.footFrontMeters = dims.footFrontMeters;
    m.eyeForwardOffsetMeters = dims.eyeForwardOffsetMeters;
    m.eyeSeparationMeters = dims.eyeSeparationMeters;

    const double limbDiameter = dims.limbHalfThicknessMeters * 2.0;
    const double torsoDiameter = dims.torsoHalfThicknessMeters * 2.0;
    const double headDiameter = dims.headHalfThicknessMeters * 2.0;
    const double footLengthX = dims.footBackMeters + dims.footFrontMeters;
    const double footHeightZ = dims.footHalfThicknessMeters * 2.0;

    auto initBoxSeg = [&](BodyPartId id, double sx, double sy, double sz, double length, double mass) {
        BodySegmentProfile seg{};
        seg.id = id;
        seg.lengthMeters = length;
        seg.widthMeters = sy;
        seg.depthMeters = sx;
        seg.massKg = mass;
        seg.centerOfMassLocalMeters = math::Vec3{0.0, 0.0, 0.0};
        seg.collisionShape.kind = CollisionShapeKind::Box;
        seg.collisionShape.sizeXMeters = sx;
        seg.collisionShape.sizeYMeters = sy;
        seg.collisionShape.sizeZMeters = sz;
        seg.collisionShape.radiusMeters = 0.5 * std::min(sx, sy);
        seg.collisionShape.heightMeters = sz;
        seg.inertiaSource = InertiaSource::ComputeFromShape;
        m.segment(id) = seg;
    };

    initBoxSeg(BodyPartId::Pelvis, torsoDiameter, dims.hipWidthMeters + 0.08, 0.10, 0.10, fb.pelvisMassKg);
    initBoxSeg(BodyPartId::SpineLower, torsoDiameter, torsoDiameter, dims.spineLowerLengthMeters, dims.spineLowerLengthMeters, fb.spineLowerMassKg);
    initBoxSeg(BodyPartId::SpineUpper, torsoDiameter, dims.shoulderWidthMeters, dims.spineUpperLengthMeters, dims.spineUpperLengthMeters, fb.spineUpperMassKg);
    initBoxSeg(BodyPartId::Head, headDiameter, headDiameter, dims.headLengthMeters, dims.headLengthMeters, fb.headMassKg);

    initBoxSeg(BodyPartId::LeftUpperArm, limbDiameter, limbDiameter, dims.upperArmLengthMeters, dims.upperArmLengthMeters, fb.upperArmMassKg);
    initBoxSeg(BodyPartId::LeftLowerArm, limbDiameter, limbDiameter, dims.lowerArmLengthMeters, dims.lowerArmLengthMeters, fb.lowerArmMassKg);
    initBoxSeg(BodyPartId::LeftHand, limbDiameter, limbDiameter, dims.handLengthMeters, dims.handLengthMeters, fb.handMassKg);

    initBoxSeg(BodyPartId::RightUpperArm, limbDiameter, limbDiameter, dims.upperArmLengthMeters, dims.upperArmLengthMeters, fb.upperArmMassKg);
    initBoxSeg(BodyPartId::RightLowerArm, limbDiameter, limbDiameter, dims.lowerArmLengthMeters, dims.lowerArmLengthMeters, fb.lowerArmMassKg);
    initBoxSeg(BodyPartId::RightHand, limbDiameter, limbDiameter, dims.handLengthMeters, dims.handLengthMeters, fb.handMassKg);

    initBoxSeg(BodyPartId::LeftUpperLeg, limbDiameter, limbDiameter, dims.upperLegLengthMeters, dims.upperLegLengthMeters, fb.upperLegMassKg);
    initBoxSeg(BodyPartId::LeftLowerLeg, limbDiameter, limbDiameter, dims.lowerLegLengthMeters, dims.lowerLegLengthMeters, fb.lowerLegMassKg);
    initBoxSeg(BodyPartId::LeftFoot, footLengthX, 0.09, footHeightZ, footHeightZ, fb.footMassKg);

    initBoxSeg(BodyPartId::RightUpperLeg, limbDiameter, limbDiameter, dims.upperLegLengthMeters, dims.upperLegLengthMeters, fb.upperLegMassKg);
    initBoxSeg(BodyPartId::RightLowerLeg, limbDiameter, limbDiameter, dims.lowerLegLengthMeters, dims.lowerLegLengthMeters, fb.lowerLegMassKg);
    initBoxSeg(BodyPartId::RightFoot, footLengthX, 0.09, footHeightZ, footHeightZ, fb.footMassKg);

    auto initJoint = [&](JointId id,
                         double minRad,
                         double maxRad,
                         double maxTorque,
                         double maxSpeed,
                         bool multiDof) {
        JointStrengthProfile jsp{};
        jsp.joint = id;
        jsp.flexionExtension.enabled = true;
        jsp.flexionExtension.positiveMaxTorqueNm = maxTorque;
        jsp.flexionExtension.negativeMaxTorqueNm = maxTorque;
        jsp.flexionExtension.positiveMaxAngularSpeedRadPerSec = maxSpeed;
        jsp.flexionExtension.negativeMaxAngularSpeedRadPerSec = maxSpeed;
        jsp.flexionExtension.passiveStiffnessNmPerRad = 6.0;
        jsp.flexionExtension.passiveDampingNmsPerRad = 1.0;
        if (multiDof) {
            jsp.abductionAdduction = jsp.flexionExtension;
            jsp.internalExternalRotation = jsp.flexionExtension;
            jsp.internalExternalRotation.positiveMaxTorqueNm = maxTorque * 0.65;
            jsp.internalExternalRotation.negativeMaxTorqueNm = maxTorque * 0.65;
        }
        profile.strength.joint(id) = jsp;

        JointMobilityEntry jme{};
        jme.joint = id;
        jme.flexionExtension.enabled = true;
        jme.flexionExtension.minAngleRadians = minRad;
        jme.flexionExtension.maxAngleRadians = maxRad;
        jme.flexionExtension.softLimitMarginRadians = 0.10;
        jme.flexionExtension.softLimitStiffnessNmPerRad = 90.0;
        jme.flexionExtension.softLimitDampingNmsPerRad = 9.0;
        if (multiDof) {
            jme.abductionAdduction = jme.flexionExtension;
            jme.internalExternalRotation.enabled = true;
            jme.internalExternalRotation.minAngleRadians = -math::kPi;
            jme.internalExternalRotation.maxAngleRadians = math::kPi;
        }
        profile.mobility.joint(id) = jme;
    };

    initJoint(JointId::SpineLower, -0.5, 0.5, fb.torsoJointMaxTorqueNm, 10.0, true);
    initJoint(JointId::SpineUpper, -0.5, 0.5, fb.torsoJointMaxTorqueNm, 10.0, true);
    initJoint(JointId::Neck, -0.6, 0.6, fb.torsoJointMaxTorqueNm * 0.6, 12.0, true);

    initJoint(JointId::ShoulderLeft, -1.6, 1.5, fb.armJointMaxTorqueNm, 12.0, true);
    initJoint(JointId::ElbowLeft, -2.3, 0.1, fb.armJointMaxTorqueNm, 12.0, false);
    initJoint(JointId::WristLeft, -0.8, 0.8, fb.armJointMaxTorqueNm * 0.5, 10.0, true);

    initJoint(JointId::ShoulderRight, -1.6, 1.5, fb.armJointMaxTorqueNm, 12.0, true);
    initJoint(JointId::ElbowRight, -2.3, 0.1, fb.armJointMaxTorqueNm, 12.0, false);
    initJoint(JointId::WristRight, -0.8, 0.8, fb.armJointMaxTorqueNm * 0.5, 10.0, true);

    initJoint(JointId::HipLeft, -1.50, 0.85, fb.legJointMaxTorqueNm, 15.0, true);
    initJoint(JointId::KneeLeft, 0.0, 2.25, fb.legJointMaxTorqueNm, 16.0, false);
    initJoint(JointId::AnkleLeft, -0.80, 0.80, fb.legJointMaxTorqueNm, 15.0, true);

    initJoint(JointId::HipRight, -1.50, 0.85, fb.legJointMaxTorqueNm, 15.0, true);
    initJoint(JointId::KneeRight, 0.0, 2.25, fb.legJointMaxTorqueNm, 16.0, false);
    initJoint(JointId::AnkleRight, -0.80, 0.80, fb.legJointMaxTorqueNm, 15.0, true);

    return profile;
}

std::vector<std::string_view> availableProfilePresetNames() {
    return {
        "AverageSymmetric",
        "ExtremelyImpatient",
        "ExtremelyLaidBack",
        "StrongSymmetric",
        "WeakSymmetric",
        "SmallSymmetric",
        "LargeSymmetric",
        "RightArmStrong",
        "LeftLegWeak",
        "RightArmLong",
        "AsymmetricCombined"};
}

std::optional<HumanProfile> makePresetHumanProfile(
    std::string_view presetName,
    const SimulatorConfig& config) {
    HumanProfile p = makeAverageSymmetricProfile(config);
    p.profileName = std::string(presetName);

    if (presetName == "AverageSymmetric") {
        return p;
    }
    if (presetName == "ExtremelyImpatient") {
        // 極端にせっかちな人: high strength (+35%), high joint angular speed (1.50x),
        // instant reaction (0.03s), high paceScale (1.42x), low caution & effort aversion!
        scaleAllJointStrengths(p.strength, 1.35);
        for (auto& j : p.strength.joints) {
            j.flexionExtension.positiveMaxAngularSpeedRadPerSec *= 1.50;
            j.flexionExtension.negativeMaxAngularSpeedRadPerSec *= 1.50;
            j.abductionAdduction.positiveMaxAngularSpeedRadPerSec *= 1.50;
            j.abductionAdduction.negativeMaxAngularSpeedRadPerSec *= 1.50;
            j.internalExternalRotation.positiveMaxAngularSpeedRadPerSec *= 1.50;
            j.internalExternalRotation.negativeMaxAngularSpeedRadPerSec *= 1.50;
        }
        p.behavior.paceScale = 1.42;
        p.behavior.caution = 0.05;
        p.behavior.effortAversion = 0.05;
        p.behavior.riskTolerance = 0.95;
        p.motorSkill.leftArm.reactionDelaySeconds = 0.03;
        p.motorSkill.rightArm.reactionDelaySeconds = 0.03;
        p.motorSkill.leftLeg.reactionDelaySeconds = 0.03;
        p.motorSkill.rightLeg.reactionDelaySeconds = 0.03;
        return p;
    }
    if (presetName == "ExtremelyLaidBack") {
        // 極端にのんびりした人: comfortable standing/walking strength (0.82x), relaxed joint
        // angular speed (0.48x), slow reaction (0.24s), leisurely paceScale (0.54x), high caution & effort aversion!
        scaleAllJointStrengths(p.strength, 0.82);
        for (auto& j : p.strength.joints) {
            j.flexionExtension.positiveMaxAngularSpeedRadPerSec *= 0.48;
            j.flexionExtension.negativeMaxAngularSpeedRadPerSec *= 0.48;
            j.abductionAdduction.positiveMaxAngularSpeedRadPerSec *= 0.48;
            j.abductionAdduction.negativeMaxAngularSpeedRadPerSec *= 0.48;
            j.internalExternalRotation.positiveMaxAngularSpeedRadPerSec *= 0.48;
            j.internalExternalRotation.negativeMaxAngularSpeedRadPerSec *= 0.48;
        }
        p.behavior.paceScale = 0.54;
        p.behavior.caution = 0.96;
        p.behavior.effortAversion = 0.96;
        p.behavior.riskTolerance = 0.05;
        p.motorSkill.leftArm.reactionDelaySeconds = 0.24;
        p.motorSkill.rightArm.reactionDelaySeconds = 0.24;
        p.motorSkill.leftLeg.reactionDelaySeconds = 0.24;
        p.motorSkill.rightLeg.reactionDelaySeconds = 0.24;
        return p;
    }
    if (presetName == "StrongSymmetric") {
        scaleAllJointStrengths(p.strength, 1.30);
        return p;
    }
    if (presetName == "WeakSymmetric") {
        scaleAllJointStrengths(p.strength, 0.42);
        return p;
    }
    if (presetName == "SmallSymmetric") {
        scaleMorphologyUniform(p.morphology, 0.84, 0.65);
        scaleAllJointStrengths(p.strength, 0.546);
        return p;
    }
    if (presetName == "LargeSymmetric") {
        scaleMorphologyUniform(p.morphology, 1.16, 1.45);
        scaleAllJointStrengths(p.strength, 1.682);
        return p;
    }
    if (presetName == "RightArmStrong") {
        scaleJointStrength(p.strength.joint(JointId::ShoulderRight), 1.45);
        scaleJointStrength(p.strength.joint(JointId::ElbowRight), 1.45);
        scaleJointStrength(p.strength.joint(JointId::WristRight), 1.45);
        return p;
    }
    if (presetName == "LeftLegWeak") {
        scaleJointStrength(p.strength.joint(JointId::HipLeft), 0.35);
        scaleJointStrength(p.strength.joint(JointId::KneeLeft), 0.35);
        scaleJointStrength(p.strength.joint(JointId::AnkleLeft), 0.35);
        return p;
    }
    if (presetName == "RightArmLong") {
        auto scaleSegLen = [&](BodyPartId id, double factor) {
            auto& seg = p.morphology.segment(id);
            seg.lengthMeters *= factor;
            seg.collisionShape.sizeZMeters *= factor;
            seg.collisionShape.heightMeters *= factor;
            seg.massKg *= factor;
        };
        scaleSegLen(BodyPartId::RightUpperArm, 1.22);
        scaleSegLen(BodyPartId::RightLowerArm, 1.22);
        scaleSegLen(BodyPartId::RightHand, 1.15);
        return p;
    }
    if (presetName == "AsymmetricCombined") {
        // Right arm slightly longer (+16%) and stronger (+35%), Left leg weaker (0.42x),
        // and slightly narrower left hip extension range
        auto scaleSegLen = [&](BodyPartId id, double factor) {
            auto& seg = p.morphology.segment(id);
            seg.lengthMeters *= factor;
            seg.collisionShape.sizeZMeters *= factor;
            seg.collisionShape.heightMeters *= factor;
            seg.massKg *= factor;
        };
        scaleSegLen(BodyPartId::RightUpperArm, 1.16);
        scaleSegLen(BodyPartId::RightLowerArm, 1.16);
        scaleJointStrength(p.strength.joint(JointId::ShoulderRight), 1.35);
        scaleJointStrength(p.strength.joint(JointId::ElbowRight), 1.35);
        scaleJointStrength(p.strength.joint(JointId::WristRight), 1.35);

        scaleJointStrength(p.strength.joint(JointId::HipLeft), 0.42);
        scaleJointStrength(p.strength.joint(JointId::KneeLeft), 0.42);
        scaleJointStrength(p.strength.joint(JointId::AnkleLeft), 0.42);
        p.mobility.joint(JointId::HipLeft).flexionExtension.maxAngleRadians = 0.55;
        return p;
    }

    return std::nullopt;
}

std::optional<math::Vec3> computeSegmentPrincipalInertiaKgM2(
    const BodySegmentProfile& segment,
    std::string& outError) {
    if (!std::isfinite(segment.massKg) || segment.massKg <= 0.0) {
        outError = "Segment massKg must be finite and positive";
        return std::nullopt;
    }

    if (segment.inertiaSource == InertiaSource::ExplicitTensor) {
        const math::Mat3& t = segment.explicitInertiaTensorKgM2;
        if (!math::isFinite(t)) {
            outError = "Explicit inertia tensor contains non-finite values";
            return std::nullopt;
        }
        // Check symmetry and positive diagonal
        if (std::abs(t(0, 1) - t(1, 0)) > 1e-6 ||
            std::abs(t(0, 2) - t(2, 0)) > 1e-6 ||
            std::abs(t(1, 2) - t(2, 1)) > 1e-6) {
            outError = "Explicit inertia tensor must be symmetric";
            return std::nullopt;
        }
        if (t(0, 0) <= 1e-7 || t(1, 1) <= 1e-7 || t(2, 2) <= 1e-7 ||
            !t.inverse().has_value()) {
            outError = "Explicit inertia tensor must be positive-definite and invertible";
            return std::nullopt;
        }
        return math::Vec3{t(0, 0), t(1, 1), t(2, 2)};
    }

    const CollisionShapeDescription& sh = segment.collisionShape;
    const double m = segment.massKg;
    math::Vec3 diag{};

    switch (sh.kind) {
        case CollisionShapeKind::Box: {
            if (!std::isfinite(sh.sizeXMeters) || sh.sizeXMeters <= 0.0 ||
                !std::isfinite(sh.sizeYMeters) || sh.sizeYMeters <= 0.0 ||
                !std::isfinite(sh.sizeZMeters) || sh.sizeZMeters <= 0.0) {
                outError = "Box collision shape dimensions must be finite and positive";
                return std::nullopt;
            }
            const double sx2 = sh.sizeXMeters * sh.sizeXMeters;
            const double sy2 = sh.sizeYMeters * sh.sizeYMeters;
            const double sz2 = sh.sizeZMeters * sh.sizeZMeters;
            diag = math::Vec3{
                m * (sy2 + sz2) / 12.0,
                m * (sx2 + sz2) / 12.0,
                m * (sx2 + sy2) / 12.0};
            break;
        }
        case CollisionShapeKind::Cylinder: {
            if (!std::isfinite(sh.radiusMeters) || sh.radiusMeters <= 0.0 ||
                !std::isfinite(sh.heightMeters) || sh.heightMeters <= 0.0) {
                outError = "Cylinder collision shape radius and height must be positive";
                return std::nullopt;
            }
            const double r2 = sh.radiusMeters * sh.radiusMeters;
            const double h2 = sh.heightMeters * sh.heightMeters;
            const double ixy = m * (3.0 * r2 + h2) / 12.0;
            const double iz = 0.5 * m * r2;
            diag = math::Vec3{ixy, ixy, iz};
            break;
        }
        case CollisionShapeKind::Capsule: {
            if (!std::isfinite(sh.radiusMeters) || sh.radiusMeters <= 0.0 ||
                !std::isfinite(sh.heightMeters) || sh.heightMeters <= 0.0) {
                outError = "Capsule collision shape radius and height must be positive";
                return std::nullopt;
            }
            const double r2 = sh.radiusMeters * sh.radiusMeters;
            const double h2 = sh.heightMeters * sh.heightMeters;
            const double ixy = m * (3.0 * r2 + h2) / 12.0 + 0.4 * m * r2;
            const double iz = 0.5 * m * r2;
            diag = math::Vec3{ixy, ixy, iz};
            break;
        }
        default:
            outError = "Unsupported CollisionShapeKind for inertia calculation";
            return std::nullopt;
    }

    // Parallel-axis theorem shift for local center of mass offset: I += m * (|c|^2 E - c c^T)
    const math::Vec3& c = segment.centerOfMassLocalMeters;
    diag.x += m * (c.y * c.y + c.z * c.z);
    diag.y += m * (c.x * c.x + c.z * c.z);
    diag.z += m * (c.x * c.x + c.y * c.y);

    if (!math::isFinite(diag) || diag.x <= 1e-7 || diag.y <= 1e-7 || diag.z <= 1e-7) {
        outError = "Computed principal inertia is too small or non-finite";
        return std::nullopt;
    }
    return diag;
}

bool validateHumanProfile(const HumanProfile& profile, std::string& outError) {
    std::set<BodyPartId> seenParts;
    for (const auto& seg : profile.morphology.segments) {
        if (!seenParts.insert(seg.id).second) {
            outError = "Duplicate BodyPartId in MorphologyProfile";
            return false;
        }
        if (!std::isfinite(seg.lengthMeters) || seg.lengthMeters <= 0.0 ||
            !std::isfinite(seg.widthMeters) || seg.widthMeters <= 0.0 ||
            !std::isfinite(seg.depthMeters) || seg.depthMeters <= 0.0) {
            outError = "BodySegmentProfile dimensions must be finite and > 0";
            return false;
        }
        if (!std::isfinite(seg.massKg) || seg.massKg <= 0.0) {
            outError = "BodySegmentProfile massKg must be finite and > 0";
            return false;
        }
        if (!math::isFinite(seg.centerOfMassLocalMeters)) {
            outError = "BodySegmentProfile centerOfMassLocalMeters must be finite";
            return false;
        }
        if (!computeSegmentPrincipalInertiaKgM2(seg, outError).has_value()) {
            return false;
        }
    }

    for (std::size_t j = 0; j < static_cast<std::size_t>(JointId::Count); ++j) {
        const auto& st = profile.strength.joints[j];
        const auto& mb = profile.mobility.joints[j];

        auto checkAxis = [&](const DirectionalStrength& ds, const AxisMobilityRange& mr) -> bool {
            if (!ds.enabled && !mr.enabled) {
                return true;
            }
            if (!std::isfinite(ds.positiveMaxTorqueNm) || ds.positiveMaxTorqueNm < 0.0 ||
                !std::isfinite(ds.negativeMaxTorqueNm) || ds.negativeMaxTorqueNm < 0.0) {
                outError = "Joint maxTorqueNm must be finite and non-negative";
                return false;
            }
            if (!std::isfinite(ds.positiveMaxAngularSpeedRadPerSec) ||
                ds.positiveMaxAngularSpeedRadPerSec < 0.0 ||
                !std::isfinite(ds.negativeMaxAngularSpeedRadPerSec) ||
                ds.negativeMaxAngularSpeedRadPerSec < 0.0) {
                outError = "Joint maxAngularSpeedRadPerSec must be finite and non-negative";
                return false;
            }
            if (!std::isfinite(ds.passiveStiffnessNmPerRad) || ds.passiveStiffnessNmPerRad < 0.0 ||
                !std::isfinite(ds.passiveDampingNmsPerRad) || ds.passiveDampingNmsPerRad < 0.0) {
                outError = "Joint passiveStiffness / passiveDamping must be non-negative";
                return false;
            }
            if (ds.enabled) {
                if (!ds.angleStrengthCurve.isValid(outError) ||
                    !ds.velocityStrengthCurve.isValid(outError)) {
                    return false;
                }
            }
            if (mr.enabled &&
                (!std::isfinite(mr.minAngleRadians) || !std::isfinite(mr.maxAngleRadians) ||
                 mr.minAngleRadians >= mr.maxAngleRadians)) {
                outError = "Joint mobility minAngleRadians must be < maxAngleRadians";
                return false;
            }
            return true;
        };

        if (!checkAxis(st.flexionExtension, mb.flexionExtension) ||
            !checkAxis(st.abductionAdduction, mb.abductionAdduction) ||
            !checkAxis(st.internalExternalRotation, mb.internalExternalRotation)) {
            return false;
        }
    }

    return true;
}

std::optional<HumanProfile> loadHumanProfileFromJson(
    const JsonValue& jsonObj,
    const SimulatorConfig& baseConfig,
    std::string& outError) {
    if (!jsonObj.isObject()) {
        outError = "Profile JSON must be an object";
        return std::nullopt;
    }

    std::string presetName = "AverageSymmetric";
    if (const JsonValue* pVal = jsonObj.find("preset"); pVal != nullptr && pVal->isString()) {
        presetName = pVal->asString();
    }
    auto baseOpt = makePresetHumanProfile(presetName, baseConfig);
    if (!baseOpt.has_value()) {
        outError = "Unknown profile preset: " + presetName;
        return std::nullopt;
    }
    HumanProfile profile = *baseOpt;

    if (const JsonValue* nameVal = jsonObj.find("profileName"); nameVal != nullptr && nameVal->isString()) {
        profile.profileName = nameVal->asString();
    }
    if (const JsonValue* paceVal = jsonObj.find("paceScale"); paceVal != nullptr && paceVal->isNumber()) {
        profile.behavior.paceScale = std::clamp(paceVal->asNumber(), 0.35, 1.80);
    }
    if (const JsonValue* cautVal = jsonObj.find("caution"); cautVal != nullptr && cautVal->isNumber()) {
        profile.behavior.caution = std::clamp(cautVal->asNumber(), 0.0, 1.0);
    }
    if (const JsonValue* effVal = jsonObj.find("effortAversion"); effVal != nullptr && effVal->isNumber()) {
        profile.behavior.effortAversion = std::clamp(effVal->asNumber(), 0.0, 1.0);
    }

    if (const JsonValue* segsVal = jsonObj.find("segments"); segsVal != nullptr && segsVal->isArray()) {
        std::set<BodyPartId> seenInJson;
        for (const JsonValue& sObj : segsVal->asArray()) {
            if (!sObj.isObject() || !sObj.find("id") || !sObj.find("id")->isString()) {
                outError = "Each segment entry requires a string 'id'";
                return std::nullopt;
            }
            const auto partIdOpt = parseBodyPartId(sObj.find("id")->asString());
            if (!partIdOpt.has_value()) {
                outError = "Unknown BodyPartId: " + sObj.find("id")->asString();
                return std::nullopt;
            }
            if (!seenInJson.insert(*partIdOpt).second) {
                outError = "Duplicate BodyPartId in JSON segments: " + sObj.find("id")->asString();
                return std::nullopt;
            }
            BodySegmentProfile& seg = profile.morphology.segment(*partIdOpt);
            if (const JsonValue* v = sObj.find("lengthMeters"); v && v->isNumber()) {
                seg.lengthMeters = v->asNumber();
                seg.collisionShape.sizeZMeters = seg.lengthMeters;
                seg.collisionShape.heightMeters = seg.lengthMeters;
            }
            if (const JsonValue* v = sObj.find("widthMeters"); v && v->isNumber()) {
                seg.widthMeters = v->asNumber();
                seg.collisionShape.sizeYMeters = seg.widthMeters;
            }
            if (const JsonValue* v = sObj.find("depthMeters"); v && v->isNumber()) {
                seg.depthMeters = v->asNumber();
                seg.collisionShape.sizeXMeters = seg.depthMeters;
            }
            if (const JsonValue* v = sObj.find("massKg"); v && v->isNumber()) {
                seg.massKg = v->asNumber();
            }
        }
    }

    if (const JsonValue* jointsVal = jsonObj.find("joints"); jointsVal != nullptr && jointsVal->isArray()) {
        for (const JsonValue& jObj : jointsVal->asArray()) {
            if (!jObj.isObject() || !jObj.find("id") || !jObj.find("id")->isString()) {
                outError = "Each joint entry requires a string 'id'";
                return std::nullopt;
            }
            const auto jIdOpt = parseJointId(jObj.find("id")->asString());
            if (!jIdOpt.has_value()) {
                outError = "Unknown JointId: " + jObj.find("id")->asString();
                return std::nullopt;
            }
            auto& st = profile.strength.joint(*jIdOpt).flexionExtension;
            auto& mb = profile.mobility.joint(*jIdOpt).flexionExtension;
            if (const JsonValue* v = jObj.find("positiveMaxTorqueNm"); v && v->isNumber()) {
                st.positiveMaxTorqueNm = v->asNumber();
            }
            if (const JsonValue* v = jObj.find("negativeMaxTorqueNm"); v && v->isNumber()) {
                st.negativeMaxTorqueNm = v->asNumber();
            }
            if (const JsonValue* v = jObj.find("maxAngularSpeedRadPerSec"); v && v->isNumber()) {
                st.positiveMaxAngularSpeedRadPerSec = v->asNumber();
                st.negativeMaxAngularSpeedRadPerSec = v->asNumber();
            }
            if (const JsonValue* v = jObj.find("passiveStiffnessNmPerRad"); v && v->isNumber()) {
                st.passiveStiffnessNmPerRad = v->asNumber();
            }
            if (const JsonValue* v = jObj.find("passiveDampingNmsPerRad"); v && v->isNumber()) {
                st.passiveDampingNmsPerRad = v->asNumber();
            }
            if (const JsonValue* v = jObj.find("minAngleRadians"); v && v->isNumber()) {
                mb.minAngleRadians = v->asNumber();
            }
            if (const JsonValue* v = jObj.find("maxAngleRadians"); v && v->isNumber()) {
                mb.maxAngleRadians = v->asNumber();
            }
        }
    }

    if (!validateHumanProfile(profile, outError)) {
        return std::nullopt;
    }
    return profile;
}

JsonValue humanProfileToJson(const HumanProfile& profile) {
    const auto& m = profile.morphology;
    JsonObject obj;
    obj["profileName"] = JsonValue(profile.profileName);
    obj["totalHeightMeters"] = JsonValue(m.totalHeightMeters());
    obj["totalMassKg"] = JsonValue(m.totalMassKg());
    obj["leftArmLengthMeters"] = JsonValue(m.leftArmLengthMeters());
    obj["rightArmLengthMeters"] = JsonValue(m.rightArmLengthMeters());
    obj["leftLegLengthMeters"] = JsonValue(m.leftLegLengthMeters());
    obj["rightLegLengthMeters"] = JsonValue(m.rightLegLengthMeters());
    obj["pelvisCoreRadiusMeters"] = JsonValue(m.pelvisCoreRadiusMeters());
    obj["fullBodySpanRadiusMeters"] = JsonValue(m.fullBodySpanRadiusMeters(1.0));
    obj["rightShoulderMaxTorqueNm"] = JsonValue(
        profile.strength.joint(JointId::ShoulderRight).flexionExtension.positiveMaxTorqueNm);
    obj["leftShoulderMaxTorqueNm"] = JsonValue(
        profile.strength.joint(JointId::ShoulderLeft).flexionExtension.positiveMaxTorqueNm);
    obj["rightKneeMaxTorqueNm"] = JsonValue(
        profile.strength.joint(JointId::KneeRight).flexionExtension.positiveMaxTorqueNm);
    obj["leftKneeMaxTorqueNm"] = JsonValue(
        profile.strength.joint(JointId::KneeLeft).flexionExtension.positiveMaxTorqueNm);
    obj["paceScale"] = JsonValue(profile.behavior.paceScale);
    obj["caution"] = JsonValue(profile.behavior.caution);
    obj["effortAversion"] = JsonValue(profile.behavior.effortAversion);
    return JsonValue(std::move(obj));
}

JointTorqueResult evaluateJointTorqueWithStrengthModel(
    double requestedActiveTorqueNm,
    double currentAngleRadians,
    double currentAngularSpeedRadPerSec,
    const DirectionalStrength& dirStrength,
    const AxisMobilityRange& mobility,
    double fatigueFactor) noexcept {
    JointTorqueResult res{};
    res.requestedTorqueNm = math::Vec3{0.0, requestedActiveTorqueNm, 0.0};

    // 1. Normalized angle position u in [-1, +1] relative to mobility limits
    const double midAngle = 0.5 * (mobility.minAngleRadians + mobility.maxAngleRadians);
    const double halfSpan = std::max(1e-4, 0.5 * (mobility.maxAngleRadians - mobility.minAngleRadians));
    const double normalizedAngle = std::clamp((currentAngleRadians - midAngle) / halfSpan, -1.0, 1.0);
    res.angleStrengthFactor = dirStrength.angleStrengthCurve.evaluate(normalizedAngle);

    // 2. Normalized velocity along torque direction
    const bool positiveRequest = (requestedActiveTorqueNm >= 0.0);
    const double dirMaxTorque =
        positiveRequest ? dirStrength.positiveMaxTorqueNm : dirStrength.negativeMaxTorqueNm;
    const double dirMaxSpeed = std::max(
        0.1,
        positiveRequest
            ? dirStrength.positiveMaxAngularSpeedRadPerSec
            : dirStrength.negativeMaxAngularSpeedRadPerSec);
    const double signedShorteningSpeed =
        positiveRequest ? currentAngularSpeedRadPerSec : -currentAngularSpeedRadPerSec;
    const double normalizedVelocity = std::clamp(signedShorteningSpeed / dirMaxSpeed, -1.0, 1.0);
    res.velocityStrengthFactor = dirStrength.velocityStrengthCurve.evaluate(normalizedVelocity);

    // 3. Available active torque at full activation = 1.0 (Section 8)
    const double maxAvailableMagnitude = std::max(
        1e-6,
        dirMaxTorque * res.angleStrengthFactor * res.velocityStrengthFactor *
            std::clamp(fatigueFactor, 0.05, 1.0));

    const double requestedMagnitude = std::abs(requestedActiveTorqueNm);
    res.activation = std::clamp(requestedMagnitude / maxAvailableMagnitude, 0.0, 1.0);
    res.saturationRatio = requestedMagnitude / maxAvailableMagnitude;
    res.limitedByStrength = (requestedMagnitude > maxAvailableMagnitude);
    res.limitedByVelocity = (std::abs(currentAngularSpeedRadPerSec) >= dirMaxSpeed * 0.95);

    const double activeTorqueApplied =
        (positiveRequest ? 1.0 : -1.0) * (maxAvailableMagnitude * res.activation);

    // 4. Passive viscoelastic torque around mid-angle + Soft Limit near range boundaries (Section 10)
    res.passiveTorqueNm =
        -dirStrength.passiveStiffnessNmPerRad * (currentAngleRadians - midAngle) -
        dirStrength.passiveDampingNmsPerRad * currentAngularSpeedRadPerSec;

    res.softLimitTorqueNm = 0.0;
    const double lowerSoftStart = mobility.minAngleRadians + mobility.softLimitMarginRadians;
    const double upperSoftStart = mobility.maxAngleRadians - mobility.softLimitMarginRadians;
    if (currentAngleRadians < lowerSoftStart) {
        const double pen = lowerSoftStart - currentAngleRadians;
        res.softLimitTorqueNm =
            mobility.softLimitStiffnessNmPerRad * pen -
            mobility.softLimitDampingNmsPerRad * std::min(0.0, currentAngularSpeedRadPerSec);
        res.limitedByJointRange = (currentAngleRadians <= mobility.minAngleRadians + 0.01);
    } else if (currentAngleRadians > upperSoftStart) {
        const double pen = currentAngleRadians - upperSoftStart;
        res.softLimitTorqueNm =
            -mobility.softLimitStiffnessNmPerRad * pen -
            mobility.softLimitDampingNmsPerRad * std::max(0.0, currentAngularSpeedRadPerSec);
        res.limitedByJointRange = (currentAngleRadians >= mobility.maxAngleRadians - 0.01);
    }

    const double totalAppliedNm = activeTorqueApplied + res.passiveTorqueNm + res.softLimitTorqueNm;
    res.availableTorqueNm =
        math::Vec3{0.0, (positiveRequest ? 1.0 : -1.0) * maxAvailableMagnitude, 0.0};
    res.appliedTorqueNm = math::Vec3{0.0, totalAppliedNm, 0.0};
    return res;
}

} // namespace human_sim::agent
