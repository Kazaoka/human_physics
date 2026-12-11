#include "core/config.hpp"
#include "core/json.hpp"
#include "math/numeric.hpp"

#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>

namespace human_sim {

namespace {

constexpr double kMaxBodyDimensionMeters = 3.0;
constexpr double kMaxGravityMagnitude = 100.0;
constexpr int kMaxSolverIterations = 200;
constexpr double kMaxSpeedLimit = 1000.0;
constexpr double kMaxMassKg = 10000.0;
constexpr double kMaxPlacementMeters = 100.0;
constexpr double kMaxPitchRadians = math::kPi * 0.5;

void readOptionalNumber(const JsonValue& obj, std::string_view key, double& target) {
    if (const JsonValue* val = obj.find(key); val != nullptr && val->isNumber()) {
        target = val->asNumber();
    }
}

void readOptionalInt(const JsonValue& obj, std::string_view key, int& target) {
    if (const JsonValue* val = obj.find(key); val != nullptr && val->isNumber()) {
        target = static_cast<int>(val->asNumber());
    }
}

void readOptionalBool(const JsonValue& obj, std::string_view key, bool& target) {
    if (const JsonValue* val = obj.find(key); val != nullptr && val->isBool()) {
        target = val->asBool();
    }
}

void readOptionalString(const JsonValue& obj, std::string_view key, std::string& target) {
    if (const JsonValue* val = obj.find(key); val != nullptr && val->isString()) {
        target = val->asString();
    }
}

void readBodyDimensions(const JsonValue& bodyObj, BodyDimensionsConfig& body) {
    readOptionalNumber(bodyObj, "footHalfThicknessMeters", body.footHalfThicknessMeters);
    readOptionalNumber(bodyObj, "footBackMeters", body.footBackMeters);
    readOptionalNumber(bodyObj, "footFrontMeters", body.footFrontMeters);
    readOptionalNumber(bodyObj, "upperLegLengthMeters", body.upperLegLengthMeters);
    readOptionalNumber(bodyObj, "lowerLegLengthMeters", body.lowerLegLengthMeters);
    readOptionalNumber(bodyObj, "hipWidthMeters", body.hipWidthMeters);
    readOptionalNumber(bodyObj, "spineLowerLengthMeters", body.spineLowerLengthMeters);
    readOptionalNumber(bodyObj, "spineUpperLengthMeters", body.spineUpperLengthMeters);
    readOptionalNumber(bodyObj, "headLengthMeters", body.headLengthMeters);
    readOptionalNumber(bodyObj, "shoulderWidthMeters", body.shoulderWidthMeters);
    readOptionalNumber(bodyObj, "shoulderDropMeters", body.shoulderDropMeters);
    readOptionalNumber(bodyObj, "upperArmLengthMeters", body.upperArmLengthMeters);
    readOptionalNumber(bodyObj, "lowerArmLengthMeters", body.lowerArmLengthMeters);
    readOptionalNumber(bodyObj, "handLengthMeters", body.handLengthMeters);
    readOptionalNumber(bodyObj, "eyeForwardOffsetMeters", body.eyeForwardOffsetMeters);
    readOptionalNumber(bodyObj, "eyeSeparationMeters", body.eyeSeparationMeters);
    readOptionalNumber(bodyObj, "limbHalfThicknessMeters", body.limbHalfThicknessMeters);
    readOptionalNumber(bodyObj, "torsoHalfThicknessMeters", body.torsoHalfThicknessMeters);
    readOptionalNumber(bodyObj, "headHalfThicknessMeters", body.headHalfThicknessMeters);
}

} // namespace

bool validateSimulatorConfig(const SimulatorConfig& config, std::string& outError) {
    if (config.server.port == 0) {
        outError = "server.port must be between 1 and 65535";
        return false;
    }
    if (config.server.webRootDirectory.empty()) {
        outError = "server.webRootDirectory must not be empty";
        return false;
    }
    if (config.server.pollTimeoutMilliseconds < 0 || config.server.pollTimeoutMilliseconds > 1000) {
        outError = "server.pollTimeoutMilliseconds must be between 0 and 1000";
        return false;
    }
    if (!std::isfinite(config.server.browserDisconnectGraceSeconds) ||
        config.server.browserDisconnectGraceSeconds < 0.0) {
        outError = "server.browserDisconnectGraceSeconds must be finite and >= 0";
        return false;
    }
    if (!std::isfinite(config.server.browserFirstConnectTimeoutSeconds) ||
        config.server.browserFirstConnectTimeoutSeconds <= 0.0) {
        outError = "server.browserFirstConnectTimeoutSeconds must be finite and > 0";
        return false;
    }
    if (!std::isfinite(config.fullBodyStand.comVerticalSupportScale) ||
        config.fullBodyStand.comVerticalSupportScale < 0.0 ||
        config.fullBodyStand.comVerticalSupportScale > 1.5) {
        outError = "fullBodyStand.comVerticalSupportScale must be finite and in [0.0, 1.5]";
        return false;
    }
    if (!std::isfinite(config.simulation.physicsFrequencyHz) ||
        config.simulation.physicsFrequencyHz < 10.0 ||
        config.simulation.physicsFrequencyHz > 2000.0) {
        outError = "simulation.physicsFrequencyHz must be finite and in [10.0, 2000.0]";
        return false;
    }
    if (!std::isfinite(config.simulation.snapshotFrequencyHz) ||
        config.simulation.snapshotFrequencyHz < 1.0 ||
        config.simulation.snapshotFrequencyHz > config.simulation.physicsFrequencyHz) {
        outError = "simulation.snapshotFrequencyHz must be finite and in [1.0, physicsFrequencyHz]";
        return false;
    }
    if (!std::isfinite(config.simulation.maxFrameDeltaSeconds) ||
        config.simulation.maxFrameDeltaSeconds <= 0.0 ||
        config.simulation.maxFrameDeltaSeconds > 1.0) {
        outError = "simulation.maxFrameDeltaSeconds must be finite and in (0.0, 1.0]";
        return false;
    }
    if (!std::isfinite(config.validation.maximumTargetCoordinateMeters) ||
        config.validation.maximumTargetCoordinateMeters <= 0.0 ||
        config.validation.maximumTargetCoordinateMeters > 10000.0) {
        outError = "validation.maximumTargetCoordinateMeters must be finite and in (0.0, 10000.0]";
        return false;
    }
    if (!std::isfinite(config.validation.minimumTargetZMeters) ||
        !std::isfinite(config.validation.maximumTargetZMeters) ||
        config.validation.minimumTargetZMeters >= config.validation.maximumTargetZMeters) {
        outError = "validation.minimumTargetZMeters must be less than maximumTargetZMeters";
        return false;
    }

    const BodyDimensionsConfig& body = config.body;
    const std::pair<const char*, double> bodyLengths[] = {
        {"footHalfThicknessMeters", body.footHalfThicknessMeters},
        {"footBackMeters", body.footBackMeters},
        {"footFrontMeters", body.footFrontMeters},
        {"upperLegLengthMeters", body.upperLegLengthMeters},
        {"lowerLegLengthMeters", body.lowerLegLengthMeters},
        {"hipWidthMeters", body.hipWidthMeters},
        {"spineLowerLengthMeters", body.spineLowerLengthMeters},
        {"spineUpperLengthMeters", body.spineUpperLengthMeters},
        {"headLengthMeters", body.headLengthMeters},
        {"shoulderWidthMeters", body.shoulderWidthMeters},
        {"shoulderDropMeters", body.shoulderDropMeters},
        {"upperArmLengthMeters", body.upperArmLengthMeters},
        {"lowerArmLengthMeters", body.lowerArmLengthMeters},
        {"handLengthMeters", body.handLengthMeters},
        {"eyeForwardOffsetMeters", body.eyeForwardOffsetMeters},
        {"eyeSeparationMeters", body.eyeSeparationMeters},
        {"limbHalfThicknessMeters", body.limbHalfThicknessMeters},
        {"torsoHalfThicknessMeters", body.torsoHalfThicknessMeters},
        {"headHalfThicknessMeters", body.headHalfThicknessMeters}};
    for (const auto& [name, value] : bodyLengths) {
        if (!std::isfinite(value) || value <= 0.0 || value > kMaxBodyDimensionMeters) {
            outError = std::string("body.") + name + " must be finite and in (0.0, 3.0] meters";
            return false;
        }
    }

    const PhysicsConfig& physics = config.physics;
    if (!std::isfinite(physics.gravityZMetersPerSecondSquared) ||
        physics.gravityZMetersPerSecondSquared >= 0.0 ||
        physics.gravityZMetersPerSecondSquared < -kMaxGravityMagnitude) {
        outError = "physics.gravityZMetersPerSecondSquared must be finite, negative, and >= -100";
        return false;
    }
    if (physics.solverIterations < 1 || physics.solverIterations > kMaxSolverIterations) {
        outError = "physics.solverIterations must be in [1, 200]";
        return false;
    }
    if (!std::isfinite(physics.contactDistanceMeters) || physics.contactDistanceMeters <= 0.0 ||
        physics.contactDistanceMeters > 1.0) {
        outError = "physics.contactDistanceMeters must be finite and in (0.0, 1.0]";
        return false;
    }
    if (!std::isfinite(physics.contactSlopMeters) || physics.contactSlopMeters < 0.0 ||
        physics.contactSlopMeters >= 0.1) {
        outError = "physics.contactSlopMeters must be finite and in [0.0, 0.1)";
        return false;
    }
    if (!std::isfinite(physics.positionCorrectionBaumgarte) ||
        physics.positionCorrectionBaumgarte < 0.0 || physics.positionCorrectionBaumgarte > 1.0) {
        outError = "physics.positionCorrectionBaumgarte must be finite and in [0.0, 1.0]";
        return false;
    }
    if (!std::isfinite(physics.restitution) || physics.restitution < 0.0 || physics.restitution > 1.0) {
        outError = "physics.restitution must be finite and in [0.0, 1.0]";
        return false;
    }
    if (!std::isfinite(physics.restitutionThresholdMetersPerSecond) ||
        physics.restitutionThresholdMetersPerSecond < 0.0) {
        outError = "physics.restitutionThresholdMetersPerSecond must be finite and >= 0.0";
        return false;
    }
    if (!std::isfinite(physics.friction) || physics.friction < 0.0 || physics.friction > 10.0) {
        outError = "physics.friction must be finite and in [0.0, 10.0]";
        return false;
    }
    if (!std::isfinite(physics.maxSpeedMetersPerSecond) || physics.maxSpeedMetersPerSecond <= 0.0 ||
        physics.maxSpeedMetersPerSecond > kMaxSpeedLimit) {
        outError = "physics.maxSpeedMetersPerSecond must be finite and in (0.0, 1000.0]";
        return false;
    }
    if (!std::isfinite(physics.maxAngularSpeedRadiansPerSecond) ||
        physics.maxAngularSpeedRadiansPerSecond <= 0.0 ||
        physics.maxAngularSpeedRadiansPerSecond > kMaxSpeedLimit) {
        outError = "physics.maxAngularSpeedRadiansPerSecond must be finite and in (0.0, 1000.0]";
        return false;
    }

    const DropTestConfig& drop = config.dropTest;
    const std::pair<const char*, double> dropSizes[] = {
        {"boxSizeXMeters", drop.boxSizeXMeters},
        {"boxSizeYMeters", drop.boxSizeYMeters},
        {"boxSizeZMeters", drop.boxSizeZMeters}};
    for (const auto& [name, value] : dropSizes) {
        if (!std::isfinite(value) || value <= 0.0 || value > kMaxBodyDimensionMeters) {
            outError = std::string("dropTest.") + name + " must be finite and in (0.0, 3.0] meters";
            return false;
        }
    }
    if (!std::isfinite(drop.massKg) || drop.massKg <= 0.0 || drop.massKg > kMaxMassKg) {
        outError = "dropTest.massKg must be finite and in (0.0, 10000.0]";
        return false;
    }
    if (!std::isfinite(drop.initialXMeters) || !std::isfinite(drop.initialYMeters) ||
        std::abs(drop.initialXMeters) > kMaxPlacementMeters ||
        std::abs(drop.initialYMeters) > kMaxPlacementMeters) {
        outError = "dropTest.initialXMeters/initialYMeters must be finite and within +/-100 m";
        return false;
    }
    if (!std::isfinite(drop.initialZMeters) || drop.initialZMeters < 0.0 ||
        drop.initialZMeters > kMaxPlacementMeters) {
        outError = "dropTest.initialZMeters must be finite and in [0, 100] m";
        return false;
    }
    if (!std::isfinite(drop.initialPitchRadians) || std::abs(drop.initialPitchRadians) > kMaxPitchRadians) {
        outError = "dropTest.initialPitchRadians must be finite and within +/-pi/2";
        return false;
    }
    if (!std::isfinite(drop.restingLinearSpeedMetersPerSecond) || drop.restingLinearSpeedMetersPerSecond < 0.0 ||
        !std::isfinite(drop.restingAngularSpeedRadiansPerSecond) || drop.restingAngularSpeedRadiansPerSecond < 0.0 ||
        !std::isfinite(drop.restingHoldSeconds) || drop.restingHoldSeconds < 0.0) {
        outError = "dropTest resting thresholds must be finite and >= 0";
        return false;
    }
    if (!std::isfinite(drop.offCenterLocalXMeters) || !std::isfinite(drop.offCenterLocalYMeters) ||
        !std::isfinite(drop.offCenterLocalZMeters) ||
        std::abs(drop.offCenterLocalXMeters) > kMaxBodyDimensionMeters ||
        std::abs(drop.offCenterLocalYMeters) > kMaxBodyDimensionMeters ||
        std::abs(drop.offCenterLocalZMeters) > kMaxBodyDimensionMeters) {
        outError = "dropTest offCenterLocal coordinates must be finite and within +/-3.0 m";
        return false;
    }
    if (!std::isfinite(drop.offCenterForceXNewtons) || !std::isfinite(drop.offCenterForceYNewtons) ||
        !std::isfinite(drop.offCenterForceZNewtons) ||
        !std::isfinite(drop.offCenterDurationSeconds) ||
        drop.offCenterDurationSeconds <= 0.0 || drop.offCenterDurationSeconds > 10.0) {
        outError = "dropTest offCenterForce parameters must be finite and duration in (0.0, 10.0] s";
        return false;
    }

    const PendulumTestConfig& pend = config.pendulumTest;
    if (!std::isfinite(pend.anchorXMeters) || !std::isfinite(pend.anchorYMeters) ||
        !std::isfinite(pend.anchorZMeters) || pend.anchorZMeters <= 0.0 ||
        pend.anchorZMeters > kMaxPlacementMeters) {
        outError = "pendulumTest anchor coordinates must be finite and anchorZMeters in (0, 100] m";
        return false;
    }
    if (!std::isfinite(pend.childLengthMeters) || pend.childLengthMeters <= 0.0 ||
        pend.childLengthMeters > kMaxBodyDimensionMeters ||
        !std::isfinite(pend.childHalfThicknessMeters) || pend.childHalfThicknessMeters <= 0.0 ||
        pend.childHalfThicknessMeters > kMaxBodyDimensionMeters) {
        outError = "pendulumTest child dimensions must be finite and in (0.0, 3.0] m";
        return false;
    }
    if (!std::isfinite(pend.childMassKg) || pend.childMassKg <= 0.0 || pend.childMassKg > kMaxMassKg) {
        outError = "pendulumTest.childMassKg must be finite and in (0.0, 10000.0] kg";
        return false;
    }
    if (!std::isfinite(pend.minAngleRadians) || !std::isfinite(pend.maxAngleRadians) ||
        pend.minAngleRadians >= pend.maxAngleRadians ||
        std::abs(pend.minAngleRadians) > math::kPi || std::abs(pend.maxAngleRadians) > math::kPi) {
        outError = "pendulumTest minAngleRadians must be < maxAngleRadians and within [-pi, pi]";
        return false;
    }
    if (!std::isfinite(pend.maxTorqueNm) || pend.maxTorqueNm <= 0.0 ||
        !std::isfinite(pend.maxAngularSpeedRadiansPerSecond) ||
        pend.maxAngularSpeedRadiansPerSecond <= 0.0 ||
        !std::isfinite(pend.stiffnessKp) || pend.stiffnessKp < 0.0 ||
        !std::isfinite(pend.dampingKd) || pend.dampingKd < 0.0) {
        outError = "pendulumTest motor parameters (maxTorqueNm, maxAngularSpeed, Kp, Kd) must be valid";
        return false;
    }

    const SingleLegTestConfig& leg = config.singleLegTest;
    if (!std::isfinite(leg.hipXMeters) || !std::isfinite(leg.hipYMeters) ||
        !std::isfinite(leg.hipZMeters) || leg.hipZMeters <= 0.0 ||
        leg.hipZMeters > kMaxPlacementMeters) {
        outError = "singleLegTest hip coordinates must be finite and hipZMeters in (0, 100] m";
        return false;
    }
    if (!std::isfinite(leg.upperLegLengthMeters) || leg.upperLegLengthMeters <= 0.0 ||
        !std::isfinite(leg.lowerLegLengthMeters) || leg.lowerLegLengthMeters <= 0.0 ||
        !std::isfinite(leg.footHalfThicknessMeters) || leg.footHalfThicknessMeters <= 0.0 ||
        !std::isfinite(leg.upperLegMassKg) || leg.upperLegMassKg <= 0.0 ||
        !std::isfinite(leg.lowerLegMassKg) || leg.lowerLegMassKg <= 0.0 ||
        !std::isfinite(leg.footMassKg) || leg.footMassKg <= 0.0) {
        outError = "singleLegTest segment lengths and masses must be finite and > 0";
        return false;
    }
    if (leg.hipMinAngleRadians >= leg.hipMaxAngleRadians ||
        leg.kneeMinAngleRadians >= leg.kneeMaxAngleRadians ||
        leg.ankleMinAngleRadians >= leg.ankleMaxAngleRadians) {
        outError = "singleLegTest joint minAngleRadians must be < maxAngleRadians";
        return false;
    }

    const LowerBodyTestConfig& lb = config.lowerBodyTest;
    if (!std::isfinite(lb.pelvisXMeters) || !std::isfinite(lb.pelvisYMeters) ||
        !std::isfinite(lb.pelvisZMeters) || lb.pelvisZMeters <= 0.0 ||
        lb.pelvisZMeters > kMaxPlacementMeters) {
        outError = "lowerBodyTest pelvis coordinates must be finite and pelvisZMeters in (0, 100] m";
        return false;
    }
    if (!std::isfinite(lb.hipWidthMeters) || lb.hipWidthMeters <= 0.0 ||
        !std::isfinite(lb.pelvisMassKg) || lb.pelvisMassKg <= 0.0 ||
        !std::isfinite(lb.upperLegMassKg) || lb.upperLegMassKg <= 0.0 ||
        !std::isfinite(lb.lowerLegMassKg) || lb.lowerLegMassKg <= 0.0 ||
        !std::isfinite(lb.footMassKg) || lb.footMassKg <= 0.0) {
        outError = "lowerBodyTest dimensions and masses must be finite and > 0";
        return false;
    }

    const FullBodyStandConfig& fb = config.fullBodyStand;
    if (!std::isfinite(fb.pelvisMassKg) || fb.pelvisMassKg <= 0.0 ||
        !std::isfinite(fb.spineLowerMassKg) || fb.spineLowerMassKg <= 0.0 ||
        !std::isfinite(fb.spineUpperMassKg) || fb.spineUpperMassKg <= 0.0 ||
        !std::isfinite(fb.headMassKg) || fb.headMassKg <= 0.0 ||
        !std::isfinite(fb.upperArmMassKg) || fb.upperArmMassKg <= 0.0 ||
        !std::isfinite(fb.lowerArmMassKg) || fb.lowerArmMassKg <= 0.0 ||
        !std::isfinite(fb.handMassKg) || fb.handMassKg <= 0.0 ||
        !std::isfinite(fb.upperLegMassKg) || fb.upperLegMassKg <= 0.0 ||
        !std::isfinite(fb.lowerLegMassKg) || fb.lowerLegMassKg <= 0.0 ||
        !std::isfinite(fb.footMassKg) || fb.footMassKg <= 0.0) {
        outError = "fullBodyStand segment masses must be finite and > 0";
        return false;
    }
    if (!std::isfinite(fb.lateralPushForceYNewtons) ||
        !std::isfinite(fb.lateralPushDurationSeconds) ||
        fb.lateralPushDurationSeconds <= 0.0 || fb.lateralPushDurationSeconds > 10.0) {
        outError = "fullBodyStand lateralPush parameters must be finite and duration in (0, 10] s";
        return false;
    }
    return true;
}

ConfigLoadResult loadConfigFromJsonString(std::string_view jsonText) {
    const JsonParseResult parseResult = parseJson(jsonText);
    if (!parseResult.success) {
        return ConfigLoadResult{
            false,
            {},
            "Failed to parse config JSON: " + parseResult.errorMessage};
    }
    if (!parseResult.value.isObject()) {
        return ConfigLoadResult{false, {}, "Root of config JSON must be an object"};
    }

    SimulatorConfig config{};
    const JsonValue& root = parseResult.value;

    if (const JsonValue* serverObj = root.find("server"); serverObj != nullptr && serverObj->isObject()) {
        readOptionalString(*serverObj, "bindAddress", config.server.bindAddress);
        if (const JsonValue* val = serverObj->find("port"); val != nullptr && val->isNumber()) {
            const double portNum = val->asNumber();
            if (portNum >= 1.0 && portNum <= 65535.0) {
                config.server.port = static_cast<std::uint16_t>(portNum);
            } else {
                return ConfigLoadResult{false, {}, "server.port out of valid range [1, 65535]"};
            }
        }
        readOptionalString(*serverObj, "webRootDirectory", config.server.webRootDirectory);
        readOptionalInt(*serverObj, "pollTimeoutMilliseconds", config.server.pollTimeoutMilliseconds);
        readOptionalBool(*serverObj, "openBrowserOnStart", config.server.openBrowserOnStart);
        readOptionalBool(*serverObj, "exitWhenBrowserCloses", config.server.exitWhenBrowserCloses);
        readOptionalNumber(
            *serverObj, "browserDisconnectGraceSeconds", config.server.browserDisconnectGraceSeconds);
        readOptionalNumber(
            *serverObj, "browserFirstConnectTimeoutSeconds", config.server.browserFirstConnectTimeoutSeconds);
    }

    if (const JsonValue* simObj = root.find("simulation"); simObj != nullptr && simObj->isObject()) {
        readOptionalNumber(*simObj, "physicsFrequencyHz", config.simulation.physicsFrequencyHz);
        readOptionalNumber(*simObj, "snapshotFrequencyHz", config.simulation.snapshotFrequencyHz);
        readOptionalNumber(*simObj, "maxFrameDeltaSeconds", config.simulation.maxFrameDeltaSeconds);
        readOptionalBool(*simObj, "startPaused", config.simulation.startPaused);
    }

    if (const JsonValue* valObj = root.find("validation"); valObj != nullptr && valObj->isObject()) {
        readOptionalNumber(*valObj, "maximumTargetCoordinateMeters", config.validation.maximumTargetCoordinateMeters);
        readOptionalNumber(*valObj, "minimumTargetZMeters", config.validation.minimumTargetZMeters);
        readOptionalNumber(*valObj, "maximumTargetZMeters", config.validation.maximumTargetZMeters);
        readOptionalNumber(*valObj, "defaultTargetXMeters", config.validation.defaultTargetXMeters);
        readOptionalNumber(*valObj, "defaultTargetYMeters", config.validation.defaultTargetYMeters);
        readOptionalNumber(*valObj, "defaultTargetZMeters", config.validation.defaultTargetZMeters);
    }

    if (const JsonValue* logObj = root.find("logging"); logObj != nullptr && logObj->isObject()) {
        readOptionalString(*logObj, "logFilePath", config.logging.logFilePath);
        readOptionalBool(*logObj, "enableConsoleOutput", config.logging.enableConsoleOutput);
    }

    if (const JsonValue* bodyObj = root.find("body"); bodyObj != nullptr && bodyObj->isObject()) {
        readBodyDimensions(*bodyObj, config.body);
    }

    if (const JsonValue* physicsObj = root.find("physics"); physicsObj != nullptr && physicsObj->isObject()) {
        readOptionalNumber(*physicsObj, "gravityZMetersPerSecondSquared", config.physics.gravityZMetersPerSecondSquared);
        readOptionalInt(*physicsObj, "solverIterations", config.physics.solverIterations);
        readOptionalNumber(*physicsObj, "contactDistanceMeters", config.physics.contactDistanceMeters);
        readOptionalNumber(*physicsObj, "contactSlopMeters", config.physics.contactSlopMeters);
        readOptionalNumber(*physicsObj, "positionCorrectionBaumgarte", config.physics.positionCorrectionBaumgarte);
        readOptionalNumber(*physicsObj, "restitution", config.physics.restitution);
        readOptionalNumber(*physicsObj, "restitutionThresholdMetersPerSecond", config.physics.restitutionThresholdMetersPerSecond);
        readOptionalNumber(*physicsObj, "friction", config.physics.friction);
        readOptionalNumber(*physicsObj, "maxSpeedMetersPerSecond", config.physics.maxSpeedMetersPerSecond);
        readOptionalNumber(*physicsObj, "maxAngularSpeedRadiansPerSecond", config.physics.maxAngularSpeedRadiansPerSecond);
    }

    if (const JsonValue* dropObj = root.find("dropTest"); dropObj != nullptr && dropObj->isObject()) {
        readOptionalBool(*dropObj, "enabled", config.dropTest.enabled);
        readOptionalNumber(*dropObj, "boxSizeXMeters", config.dropTest.boxSizeXMeters);
        readOptionalNumber(*dropObj, "boxSizeYMeters", config.dropTest.boxSizeYMeters);
        readOptionalNumber(*dropObj, "boxSizeZMeters", config.dropTest.boxSizeZMeters);
        readOptionalNumber(*dropObj, "massKg", config.dropTest.massKg);
        readOptionalNumber(*dropObj, "initialXMeters", config.dropTest.initialXMeters);
        readOptionalNumber(*dropObj, "initialYMeters", config.dropTest.initialYMeters);
        readOptionalNumber(*dropObj, "initialZMeters", config.dropTest.initialZMeters);
        readOptionalNumber(*dropObj, "initialPitchRadians", config.dropTest.initialPitchRadians);
        readOptionalNumber(*dropObj, "restingLinearSpeedMetersPerSecond", config.dropTest.restingLinearSpeedMetersPerSecond);
        readOptionalNumber(*dropObj, "restingAngularSpeedRadiansPerSecond", config.dropTest.restingAngularSpeedRadiansPerSecond);
        readOptionalNumber(*dropObj, "restingHoldSeconds", config.dropTest.restingHoldSeconds);
        readOptionalNumber(*dropObj, "offCenterLocalXMeters", config.dropTest.offCenterLocalXMeters);
        readOptionalNumber(*dropObj, "offCenterLocalYMeters", config.dropTest.offCenterLocalYMeters);
        readOptionalNumber(*dropObj, "offCenterLocalZMeters", config.dropTest.offCenterLocalZMeters);
        readOptionalNumber(*dropObj, "offCenterForceXNewtons", config.dropTest.offCenterForceXNewtons);
        readOptionalNumber(*dropObj, "offCenterForceYNewtons", config.dropTest.offCenterForceYNewtons);
        readOptionalNumber(*dropObj, "offCenterForceZNewtons", config.dropTest.offCenterForceZNewtons);
        readOptionalNumber(*dropObj, "offCenterDurationSeconds", config.dropTest.offCenterDurationSeconds);
    }

    if (const JsonValue* pendObj = root.find("pendulumTest"); pendObj != nullptr && pendObj->isObject()) {
        readOptionalBool(*pendObj, "enabled", config.pendulumTest.enabled);
        readOptionalNumber(*pendObj, "anchorXMeters", config.pendulumTest.anchorXMeters);
        readOptionalNumber(*pendObj, "anchorYMeters", config.pendulumTest.anchorYMeters);
        readOptionalNumber(*pendObj, "anchorZMeters", config.pendulumTest.anchorZMeters);
        readOptionalNumber(*pendObj, "parentSizeXMeters", config.pendulumTest.parentSizeXMeters);
        readOptionalNumber(*pendObj, "parentSizeYMeters", config.pendulumTest.parentSizeYMeters);
        readOptionalNumber(*pendObj, "parentSizeZMeters", config.pendulumTest.parentSizeZMeters);
        readOptionalNumber(*pendObj, "childLengthMeters", config.pendulumTest.childLengthMeters);
        readOptionalNumber(*pendObj, "childHalfThicknessMeters", config.pendulumTest.childHalfThicknessMeters);
        readOptionalNumber(*pendObj, "childMassKg", config.pendulumTest.childMassKg);
        readOptionalNumber(*pendObj, "initialAngleRadians", config.pendulumTest.initialAngleRadians);
        readOptionalNumber(*pendObj, "targetAngleRadians", config.pendulumTest.targetAngleRadians);
        readOptionalNumber(*pendObj, "minAngleRadians", config.pendulumTest.minAngleRadians);
        readOptionalNumber(*pendObj, "maxAngleRadians", config.pendulumTest.maxAngleRadians);
        readOptionalNumber(*pendObj, "maxTorqueNm", config.pendulumTest.maxTorqueNm);
        readOptionalNumber(*pendObj, "maxAngularSpeedRadiansPerSecond", config.pendulumTest.maxAngularSpeedRadiansPerSecond);
        readOptionalNumber(*pendObj, "stiffnessKp", config.pendulumTest.stiffnessKp);
        readOptionalNumber(*pendObj, "dampingKd", config.pendulumTest.dampingKd);
        readOptionalBool(*pendObj, "motorEnabled", config.pendulumTest.motorEnabled);
        readOptionalBool(*pendObj, "limitsEnabled", config.pendulumTest.limitsEnabled);
    }

    if (const JsonValue* legObj = root.find("singleLegTest"); legObj != nullptr && legObj->isObject()) {
        readOptionalBool(*legObj, "enabled", config.singleLegTest.enabled);
        readOptionalNumber(*legObj, "hipXMeters", config.singleLegTest.hipXMeters);
        readOptionalNumber(*legObj, "hipYMeters", config.singleLegTest.hipYMeters);
        readOptionalNumber(*legObj, "hipZMeters", config.singleLegTest.hipZMeters);
        readOptionalNumber(*legObj, "pelvisSizeXMeters", config.singleLegTest.pelvisSizeXMeters);
        readOptionalNumber(*legObj, "pelvisSizeYMeters", config.singleLegTest.pelvisSizeYMeters);
        readOptionalNumber(*legObj, "pelvisSizeZMeters", config.singleLegTest.pelvisSizeZMeters);
        readOptionalNumber(*legObj, "upperLegLengthMeters", config.singleLegTest.upperLegLengthMeters);
        readOptionalNumber(*legObj, "lowerLegLengthMeters", config.singleLegTest.lowerLegLengthMeters);
        readOptionalNumber(*legObj, "limbHalfThicknessMeters", config.singleLegTest.limbHalfThicknessMeters);
        readOptionalNumber(*legObj, "footBackMeters", config.singleLegTest.footBackMeters);
        readOptionalNumber(*legObj, "footFrontMeters", config.singleLegTest.footFrontMeters);
        readOptionalNumber(*legObj, "footHalfWidthMeters", config.singleLegTest.footHalfWidthMeters);
        readOptionalNumber(*legObj, "footHalfThicknessMeters", config.singleLegTest.footHalfThicknessMeters);
        readOptionalNumber(*legObj, "upperLegMassKg", config.singleLegTest.upperLegMassKg);
        readOptionalNumber(*legObj, "lowerLegMassKg", config.singleLegTest.lowerLegMassKg);
        readOptionalNumber(*legObj, "footMassKg", config.singleLegTest.footMassKg);
        readOptionalNumber(*legObj, "hipMinAngleRadians", config.singleLegTest.hipMinAngleRadians);
        readOptionalNumber(*legObj, "hipMaxAngleRadians", config.singleLegTest.hipMaxAngleRadians);
        readOptionalNumber(*legObj, "hipMaxTorqueNm", config.singleLegTest.hipMaxTorqueNm);
        readOptionalNumber(*legObj, "hipMaxAngularSpeedRadiansPerSecond", config.singleLegTest.hipMaxAngularSpeedRadiansPerSecond);
        readOptionalNumber(*legObj, "hipStiffnessKp", config.singleLegTest.hipStiffnessKp);
        readOptionalNumber(*legObj, "hipDampingKd", config.singleLegTest.hipDampingKd);
        readOptionalNumber(*legObj, "hipTargetAngleRadians", config.singleLegTest.hipTargetAngleRadians);
        readOptionalNumber(*legObj, "kneeMinAngleRadians", config.singleLegTest.kneeMinAngleRadians);
        readOptionalNumber(*legObj, "kneeMaxAngleRadians", config.singleLegTest.kneeMaxAngleRadians);
        readOptionalNumber(*legObj, "kneeMaxTorqueNm", config.singleLegTest.kneeMaxTorqueNm);
        readOptionalNumber(*legObj, "kneeMaxAngularSpeedRadiansPerSecond", config.singleLegTest.kneeMaxAngularSpeedRadiansPerSecond);
        readOptionalNumber(*legObj, "kneeStiffnessKp", config.singleLegTest.kneeStiffnessKp);
        readOptionalNumber(*legObj, "kneeDampingKd", config.singleLegTest.kneeDampingKd);
        readOptionalNumber(*legObj, "kneeTargetAngleRadians", config.singleLegTest.kneeTargetAngleRadians);
        readOptionalNumber(*legObj, "ankleMinAngleRadians", config.singleLegTest.ankleMinAngleRadians);
        readOptionalNumber(*legObj, "ankleMaxAngleRadians", config.singleLegTest.ankleMaxAngleRadians);
        readOptionalNumber(*legObj, "ankleMaxTorqueNm", config.singleLegTest.ankleMaxTorqueNm);
        readOptionalNumber(*legObj, "ankleMaxAngularSpeedRadiansPerSecond", config.singleLegTest.ankleMaxAngularSpeedRadiansPerSecond);
        readOptionalNumber(*legObj, "ankleStiffnessKp", config.singleLegTest.ankleStiffnessKp);
        readOptionalNumber(*legObj, "ankleDampingKd", config.singleLegTest.ankleDampingKd);
        readOptionalNumber(*legObj, "ankleTargetAngleRadians", config.singleLegTest.ankleTargetAngleRadians);
    }

    if (const JsonValue* lbObj = root.find("lowerBodyTest"); lbObj != nullptr && lbObj->isObject()) {
        readOptionalBool(*lbObj, "enabled", config.lowerBodyTest.enabled);
        readOptionalNumber(*lbObj, "pelvisXMeters", config.lowerBodyTest.pelvisXMeters);
        readOptionalNumber(*lbObj, "pelvisYMeters", config.lowerBodyTest.pelvisYMeters);
        readOptionalNumber(*lbObj, "pelvisZMeters", config.lowerBodyTest.pelvisZMeters);
        readOptionalNumber(*lbObj, "hipWidthMeters", config.lowerBodyTest.hipWidthMeters);
        readOptionalNumber(*lbObj, "pelvisSizeXMeters", config.lowerBodyTest.pelvisSizeXMeters);
        readOptionalNumber(*lbObj, "pelvisSizeZMeters", config.lowerBodyTest.pelvisSizeZMeters);
        readOptionalNumber(*lbObj, "pelvisMassKg", config.lowerBodyTest.pelvisMassKg);
        readOptionalNumber(*lbObj, "upperLegLengthMeters", config.lowerBodyTest.upperLegLengthMeters);
        readOptionalNumber(*lbObj, "lowerLegLengthMeters", config.lowerBodyTest.lowerLegLengthMeters);
        readOptionalNumber(*lbObj, "limbHalfThicknessMeters", config.lowerBodyTest.limbHalfThicknessMeters);
        readOptionalNumber(*lbObj, "footBackMeters", config.lowerBodyTest.footBackMeters);
        readOptionalNumber(*lbObj, "footFrontMeters", config.lowerBodyTest.footFrontMeters);
        readOptionalNumber(*lbObj, "footHalfWidthMeters", config.lowerBodyTest.footHalfWidthMeters);
        readOptionalNumber(*lbObj, "footHalfThicknessMeters", config.lowerBodyTest.footHalfThicknessMeters);
        readOptionalNumber(*lbObj, "upperLegMassKg", config.lowerBodyTest.upperLegMassKg);
        readOptionalNumber(*lbObj, "lowerLegMassKg", config.lowerBodyTest.lowerLegMassKg);
        readOptionalNumber(*lbObj, "footMassKg", config.lowerBodyTest.footMassKg);
        readOptionalNumber(*lbObj, "hipMinAngleRadians", config.lowerBodyTest.hipMinAngleRadians);
        readOptionalNumber(*lbObj, "hipMaxAngleRadians", config.lowerBodyTest.hipMaxAngleRadians);
        readOptionalNumber(*lbObj, "hipMaxTorqueNm", config.lowerBodyTest.hipMaxTorqueNm);
        readOptionalNumber(*lbObj, "hipMaxAngularSpeedRadiansPerSecond", config.lowerBodyTest.hipMaxAngularSpeedRadiansPerSecond);
        readOptionalNumber(*lbObj, "hipStiffnessKp", config.lowerBodyTest.hipStiffnessKp);
        readOptionalNumber(*lbObj, "hipDampingKd", config.lowerBodyTest.hipDampingKd);
        readOptionalNumber(*lbObj, "kneeMinAngleRadians", config.lowerBodyTest.kneeMinAngleRadians);
        readOptionalNumber(*lbObj, "kneeMaxAngleRadians", config.lowerBodyTest.kneeMaxAngleRadians);
        readOptionalNumber(*lbObj, "kneeMaxTorqueNm", config.lowerBodyTest.kneeMaxTorqueNm);
        readOptionalNumber(*lbObj, "kneeMaxAngularSpeedRadiansPerSecond", config.lowerBodyTest.kneeMaxAngularSpeedRadiansPerSecond);
        readOptionalNumber(*lbObj, "kneeStiffnessKp", config.lowerBodyTest.kneeStiffnessKp);
        readOptionalNumber(*lbObj, "kneeDampingKd", config.lowerBodyTest.kneeDampingKd);
        readOptionalNumber(*lbObj, "ankleMinAngleRadians", config.lowerBodyTest.ankleMinAngleRadians);
        readOptionalNumber(*lbObj, "ankleMaxAngleRadians", config.lowerBodyTest.ankleMaxAngleRadians);
        readOptionalNumber(*lbObj, "ankleMaxTorqueNm", config.lowerBodyTest.ankleMaxTorqueNm);
        readOptionalNumber(*lbObj, "ankleMaxAngularSpeedRadiansPerSecond", config.lowerBodyTest.ankleMaxAngularSpeedRadiansPerSecond);
        readOptionalNumber(*lbObj, "ankleStiffnessKp", config.lowerBodyTest.ankleStiffnessKp);
        readOptionalNumber(*lbObj, "ankleDampingKd", config.lowerBodyTest.ankleDampingKd);
        readOptionalNumber(*lbObj, "defaultPlantarPressRadians", config.lowerBodyTest.defaultPlantarPressRadians);
    }

    if (const JsonValue* fbObj = root.find("fullBodyStand"); fbObj != nullptr && fbObj->isObject()) {
        readOptionalBool(*fbObj, "enabled", config.fullBodyStand.enabled);
        readOptionalNumber(*fbObj, "pelvisMassKg", config.fullBodyStand.pelvisMassKg);
        readOptionalNumber(*fbObj, "spineLowerMassKg", config.fullBodyStand.spineLowerMassKg);
        readOptionalNumber(*fbObj, "spineUpperMassKg", config.fullBodyStand.spineUpperMassKg);
        readOptionalNumber(*fbObj, "headMassKg", config.fullBodyStand.headMassKg);
        readOptionalNumber(*fbObj, "upperArmMassKg", config.fullBodyStand.upperArmMassKg);
        readOptionalNumber(*fbObj, "lowerArmMassKg", config.fullBodyStand.lowerArmMassKg);
        readOptionalNumber(*fbObj, "handMassKg", config.fullBodyStand.handMassKg);
        readOptionalNumber(*fbObj, "upperLegMassKg", config.fullBodyStand.upperLegMassKg);
        readOptionalNumber(*fbObj, "lowerLegMassKg", config.fullBodyStand.lowerLegMassKg);
        readOptionalNumber(*fbObj, "footMassKg", config.fullBodyStand.footMassKg);
        readOptionalNumber(*fbObj, "legJointMaxTorqueNm", config.fullBodyStand.legJointMaxTorqueNm);
        readOptionalNumber(*fbObj, "legJointStiffnessKp", config.fullBodyStand.legJointStiffnessKp);
        readOptionalNumber(*fbObj, "legJointDampingKd", config.fullBodyStand.legJointDampingKd);
        readOptionalNumber(*fbObj, "torsoJointMaxTorqueNm", config.fullBodyStand.torsoJointMaxTorqueNm);
        readOptionalNumber(*fbObj, "torsoJointStiffnessKp", config.fullBodyStand.torsoJointStiffnessKp);
        readOptionalNumber(*fbObj, "torsoJointDampingKd", config.fullBodyStand.torsoJointDampingKd);
        readOptionalNumber(*fbObj, "armJointMaxTorqueNm", config.fullBodyStand.armJointMaxTorqueNm);
        readOptionalNumber(*fbObj, "armJointStiffnessKp", config.fullBodyStand.armJointStiffnessKp);
        readOptionalNumber(*fbObj, "armJointDampingKd", config.fullBodyStand.armJointDampingKd);
        readOptionalNumber(*fbObj, "comHorizontalKp", config.fullBodyStand.comHorizontalKp);
        readOptionalNumber(*fbObj, "comHorizontalKd", config.fullBodyStand.comHorizontalKd);
        readOptionalNumber(*fbObj, "postureOrientationKp", config.fullBodyStand.postureOrientationKp);
        readOptionalNumber(*fbObj, "postureOrientationKd", config.fullBodyStand.postureOrientationKd);
        readOptionalNumber(*fbObj, "ankleComPitchFeedbackGain", config.fullBodyStand.ankleComPitchFeedbackGain);
        readOptionalNumber(*fbObj, "hipComPitchFeedbackGain", config.fullBodyStand.hipComPitchFeedbackGain);
        readOptionalNumber(*fbObj, "lateralPushForceYNewtons", config.fullBodyStand.lateralPushForceYNewtons);
        readOptionalNumber(*fbObj, "lateralPushDurationSeconds", config.fullBodyStand.lateralPushDurationSeconds);
        readOptionalNumber(*fbObj, "eyeMaxYawRadians", config.fullBodyStand.eyeMaxYawRadians);
        readOptionalNumber(*fbObj, "eyeMaxPitchUpRadians", config.fullBodyStand.eyeMaxPitchUpRadians);
        readOptionalNumber(*fbObj, "eyeMaxPitchDownRadians", config.fullBodyStand.eyeMaxPitchDownRadians);
        readOptionalNumber(*fbObj, "eyeResponseSpeedRadiansPerSecond", config.fullBodyStand.eyeResponseSpeedRadiansPerSecond);
        readOptionalNumber(*fbObj, "headDelaySeconds", config.fullBodyStand.headDelaySeconds);
        readOptionalNumber(*fbObj, "chestDelaySeconds", config.fullBodyStand.chestDelaySeconds);
        readOptionalNumber(*fbObj, "headMaxYawRadians", config.fullBodyStand.headMaxYawRadians);
        readOptionalNumber(*fbObj, "headMaxPitchRadians", config.fullBodyStand.headMaxPitchRadians);
        readOptionalNumber(*fbObj, "chestMaxYawRadians", config.fullBodyStand.chestMaxYawRadians);
        readOptionalNumber(*fbObj, "chestMaxPitchRadians", config.fullBodyStand.chestMaxPitchRadians);
        readOptionalNumber(*fbObj, "comfortableReachRatio", config.fullBodyStand.comfortableReachRatio);
        readOptionalNumber(*fbObj, "maximumReachRatio", config.fullBodyStand.maximumReachRatio);
        readOptionalNumber(*fbObj, "armExtendDelaySeconds", config.fullBodyStand.armExtendDelaySeconds);
        readOptionalNumber(*fbObj, "handApproachSpeedMetersPerSecond", config.fullBodyStand.handApproachSpeedMetersPerSecond);
        readOptionalNumber(*fbObj, "handNearSpeedMetersPerSecond", config.fullBodyStand.handNearSpeedMetersPerSecond);
        readOptionalNumber(*fbObj, "handSlowdownDistanceMeters", config.fullBodyStand.handSlowdownDistanceMeters);
        readOptionalNumber(*fbObj, "holdingDistanceThresholdMeters", config.fullBodyStand.holdingDistanceThresholdMeters);
        readOptionalNumber(*fbObj, "holdingSpeedThresholdMetersPerSecond", config.fullBodyStand.holdingSpeedThresholdMetersPerSecond);
        readOptionalNumber(*fbObj, "holdingPalmAngleThresholdRadians", config.fullBodyStand.holdingPalmAngleThresholdRadians);
        readOptionalNumber(*fbObj, "stepLengthMeters", config.fullBodyStand.stepLengthMeters);
        readOptionalNumber(*fbObj, "stepFootClearanceMeters", config.fullBodyStand.stepFootClearanceMeters);
        readOptionalNumber(*fbObj, "shiftWeightDurationSeconds", config.fullBodyStand.shiftWeightDurationSeconds);
        readOptionalNumber(*fbObj, "liftFootDurationSeconds", config.fullBodyStand.liftFootDurationSeconds);
        readOptionalNumber(*fbObj, "swingFootDurationSeconds", config.fullBodyStand.swingFootDurationSeconds);
        readOptionalNumber(*fbObj, "placeFootDurationSeconds", config.fullBodyStand.placeFootDurationSeconds);
        readOptionalNumber(*fbObj, "transferWeightDurationSeconds", config.fullBodyStand.transferWeightDurationSeconds);
        readOptionalNumber(*fbObj, "walkCruiseSpeedMetersPerSecond", config.fullBodyStand.walkCruiseSpeedMetersPerSecond);
        readOptionalNumber(*fbObj, "comVerticalSupportScale", config.fullBodyStand.comVerticalSupportScale);
        readOptionalNumber(*fbObj, "standingTargetStandoffMeters", config.fullBodyStand.standingTargetStandoffMeters);
        readOptionalNumber(*fbObj, "standingTargetLeftOffsetMeters", config.fullBodyStand.standingTargetLeftOffsetMeters);
        readOptionalNumber(*fbObj, "maxStrideLengthMeters", config.fullBodyStand.maxStrideLengthMeters);
        readOptionalNumber(*fbObj, "minStrideLengthMeters", config.fullBodyStand.minStrideLengthMeters);
        readOptionalNumber(*fbObj, "stopDistanceThresholdMeters", config.fullBodyStand.stopDistanceThresholdMeters);
        readOptionalNumber(*fbObj, "stopSpeedThresholdMetersPerSecond", config.fullBodyStand.stopSpeedThresholdMetersPerSecond);
        readOptionalNumber(*fbObj, "stabilizeHoldDurationSeconds", config.fullBodyStand.stabilizeHoldDurationSeconds);
        readOptionalNumber(*fbObj, "reachTimeoutSeconds", config.fullBodyStand.reachTimeoutSeconds);
    }

    std::string validationError;
    if (!validateSimulatorConfig(config, validationError)) {
        return ConfigLoadResult{false, {}, validationError};
    }

    return ConfigLoadResult{true, std::move(config), {}};
}

ConfigLoadResult loadConfigFromFile(const std::string& filePath) {
    std::ifstream input(filePath, std::ios::in | std::ios::binary);
    if (!input.is_open()) {
        return ConfigLoadResult{false, {}, "Could not open config file: " + filePath};
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return loadConfigFromJsonString(buffer.str());
}

} // namespace human_sim
