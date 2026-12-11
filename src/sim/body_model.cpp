#include "sim/body_model.hpp"

namespace human_sim {

namespace {

void addSegment(
    BodyPose& pose,
    std::string name,
    const Vec3Meters& start,
    const Vec3Meters& end,
    double halfThicknessMeters) {
    pose.segments.push_back(BodySegment{std::move(name), start, end, halfThicknessMeters});
}

void addJoint(BodyPose& pose, std::string name, const Vec3Meters& position) {
    pose.joints.push_back(BodyJoint{std::move(name), position});
}

void addArm(
    BodyPose& pose,
    const std::string& side,
    const Vec3Meters& shoulder,
    const BodyDimensionsConfig& dims) {
    const Vec3Meters elbow = shoulder + Vec3Meters{0.0, 0.0, -dims.upperArmLengthMeters};
    const Vec3Meters wrist = elbow + Vec3Meters{0.0, 0.0, -dims.lowerArmLengthMeters};
    const Vec3Meters handTip = wrist + Vec3Meters{0.0, 0.0, -dims.handLengthMeters};

    addJoint(pose, "Shoulder" + side, shoulder);
    addJoint(pose, "Elbow" + side, elbow);
    addJoint(pose, "Wrist" + side, wrist);
    addJoint(pose, "HandTip" + side, handTip);

    addSegment(pose, "UpperArm" + side, shoulder, elbow, dims.limbHalfThicknessMeters);
    addSegment(pose, "LowerArm" + side, elbow, wrist, dims.limbHalfThicknessMeters);
    addSegment(pose, "Hand" + side, wrist, handTip, dims.limbHalfThicknessMeters);
}

void addLeg(
    BodyPose& pose,
    const std::string& side,
    const Vec3Meters& hip,
    const BodyDimensionsConfig& dims) {
    const Vec3Meters knee = hip + Vec3Meters{0.0, 0.0, -dims.upperLegLengthMeters};
    const Vec3Meters ankle = knee + Vec3Meters{0.0, 0.0, -dims.lowerLegLengthMeters};
    const Vec3Meters heel{ankle.x - dims.footBackMeters, ankle.y, dims.footHalfThicknessMeters};
    const Vec3Meters toe{ankle.x + dims.footFrontMeters, ankle.y, dims.footHalfThicknessMeters};

    addJoint(pose, "Hip" + side, hip);
    addJoint(pose, "Knee" + side, knee);
    addJoint(pose, "Ankle" + side, ankle);
    addJoint(pose, "FootHeel" + side, heel);
    addJoint(pose, "FootToe" + side, toe);

    addSegment(pose, "UpperLeg" + side, hip, knee, dims.limbHalfThicknessMeters);
    addSegment(pose, "LowerLeg" + side, knee, ankle, dims.limbHalfThicknessMeters);
    addSegment(pose, "Foot" + side, heel, toe, dims.footHalfThicknessMeters);
}

} // namespace

BodyPose buildUprightBodyPose(const BodyDimensionsConfig& dims) {
    BodyPose pose;

    // Ankle joint sits on top of the foot box, whose bottom touches Z = 0.
    const double ankleHeightMeters = 2.0 * dims.footHalfThicknessMeters;
    const double hipHeightMeters =
        ankleHeightMeters + dims.lowerLegLengthMeters + dims.upperLegLengthMeters;
    const double hipHalfWidthMeters = dims.hipWidthMeters * 0.5;
    const double shoulderHalfWidthMeters = dims.shoulderWidthMeters * 0.5;
    const double eyeHalfSeparationMeters = dims.eyeSeparationMeters * 0.5;

    const Vec3Meters pelvisCenter{0.0, 0.0, hipHeightMeters};
    const Vec3Meters hipLeft{0.0, -hipHalfWidthMeters, hipHeightMeters};
    const Vec3Meters hipRight{0.0, hipHalfWidthMeters, hipHeightMeters};
    const Vec3Meters chestBase = pelvisCenter + Vec3Meters{0.0, 0.0, dims.spineLowerLengthMeters};
    const Vec3Meters chestTop = chestBase + Vec3Meters{0.0, 0.0, dims.spineUpperLengthMeters};
    const Vec3Meters headTop = chestTop + Vec3Meters{0.0, 0.0, dims.headLengthMeters};
    const Vec3Meters headCenter = chestTop + Vec3Meters{0.0, 0.0, dims.headLengthMeters * 0.5};
    const Vec3Meters shoulderLeft =
        chestTop + Vec3Meters{0.0, -shoulderHalfWidthMeters, -dims.shoulderDropMeters};
    const Vec3Meters shoulderRight =
        chestTop + Vec3Meters{0.0, shoulderHalfWidthMeters, -dims.shoulderDropMeters};
    const Vec3Meters eyeLeft =
        headCenter + Vec3Meters{dims.eyeForwardOffsetMeters, -eyeHalfSeparationMeters, 0.0};
    const Vec3Meters eyeRight =
        headCenter + Vec3Meters{dims.eyeForwardOffsetMeters, eyeHalfSeparationMeters, 0.0};

    addJoint(pose, "PelvisCenter", pelvisCenter);
    addJoint(pose, "ChestTop", chestTop);
    addJoint(pose, "HeadCenter", headCenter);
    addJoint(pose, "EyeLeft", eyeLeft);
    addJoint(pose, "EyeRight", eyeRight);

    addSegment(pose, "Pelvis", hipLeft, hipRight, dims.torsoHalfThicknessMeters);
    addSegment(pose, "SpineLower", pelvisCenter, chestBase, dims.torsoHalfThicknessMeters);
    addSegment(pose, "SpineUpper", chestBase, chestTop, dims.torsoHalfThicknessMeters);
    addSegment(pose, "Head", chestTop, headTop, dims.headHalfThicknessMeters);

    addArm(pose, "Left", shoulderLeft, dims);
    addArm(pose, "Right", shoulderRight, dims);
    addLeg(pose, "Left", hipLeft, dims);
    addLeg(pose, "Right", hipRight, dims);

    return pose;
}

} // namespace human_sim
