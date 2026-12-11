#include "core/config.hpp"
#include "core/logger.hpp"
#include "math/numeric.hpp"
#include "math/vec3.hpp"
#include "physics/balance_metrics.hpp"
#include "physics/floor_contact.hpp"
#include "physics/revolute_joint.hpp"
#include "physics/rigid_body.hpp"
#include "sim/drop_test.hpp"
#include "sim/full_body_stand.hpp"
#include "sim/lower_body_test.hpp"
#include "sim/pendulum_test.hpp"
#include "sim/simulation_controller.hpp"
#include "sim/single_leg_test.hpp"
#include "test_harness.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {

using human_sim::DropTestPhase;
using human_sim::DropTestScenario;
using human_sim::SimulatorConfig;
using human_sim::math::Quaternion;
using human_sim::math::Vec3;
using human_sim::test::nearlyEqual;
namespace physics = human_sim::physics;

constexpr double kFixedStepSeconds = 1.0 / 120.0;
constexpr double kDropRunSeconds = 35.0;

human_sim::Logger& silentLogger() {
    static human_sim::Logger logger;
    logger.setConsoleOutputEnabled(false);
    return logger;
}

SimulatorConfig loadProjectConfig() {
    const human_sim::ConfigLoadResult loaded =
        human_sim::loadConfigFromFile("config/simulator_config.json");
    TEST_CHECK(loaded.success);
    return loaded.config;
}

void testRigidBodyBoxInertiaAndFreeFall() {
    const auto body = physics::makeBoxRigidBody(
        Vec3{0.3, 0.2, 0.2}, 5.0, Vec3{0.0, 0.0, 10.0}, Quaternion::identity());
    TEST_CHECK(body.has_value());
    if (!body.has_value()) {
        return;
    }
    // Box inertia: Ix = m (sy^2 + sz^2) / 12
    TEST_CHECK(nearlyEqual(body->inertiaLocal.x, 5.0 * (0.04 + 0.04) / 12.0, 1e-12));
    TEST_CHECK(nearlyEqual(body->inertiaLocal.y, 5.0 * (0.09 + 0.04) / 12.0, 1e-12));
    TEST_CHECK(nearlyEqual(body->inverseMass, 0.2, 1e-12));

    physics::RigidBody falling = *body;
    const double g = -9.80665;
    const int steps = 60;
    for (int i = 0; i < steps; ++i) {
        falling.clearAccumulators();
        falling.applyCentralForce(Vec3{0.0, 0.0, g * falling.mass});
        falling.integrateVelocities(kFixedStepSeconds);
        TEST_CHECK(falling.integratePositions(kFixedStepSeconds));
    }
    const double t = steps * kFixedStepSeconds;
    // Velocity under constant gravity is exact for this integrator.
    TEST_CHECK(nearlyEqual(falling.linearVelocity.z, g * t, 1e-9));
    // Semi-implicit Euler overestimates the drop by about g*t*dt/2 relative to 0.5*g*t^2.
    const double analyticZ = 10.0 + 0.5 * g * t * t;
    TEST_CHECK(std::abs(falling.position.z - analyticZ) < std::abs(g) * t * kFixedStepSeconds);
    TEST_CHECK(human_sim::math::isUnitLength(falling.orientation));
}

void testBoxFallsLandsAndSettles() {
    SimulatorConfig config = loadProjectConfig();
    config.dropTest.initialZMeters = 2.0;
    DropTestScenario scenario(config, silentLogger());

    bool sawContact = false;
    double firstContactTime = -1.0;
    double minLowestCornerZ = std::numeric_limits<double>::infinity();
    double maxSpeedAfterContact = 0.0;
    double maxLinearSpeed = 0.0;
    double timeNow = 0.0;

    const int totalSteps = static_cast<int>(kDropRunSeconds / kFixedStepSeconds);
    for (int i = 0; i < totalSteps; ++i) {
        scenario.step(kFixedStepSeconds);
        timeNow += kFixedStepSeconds;
        if (scenario.hasError()) {
            std::cerr << "Unexpected numerical error: " << scenario.errorDetail() << '\n';
            TEST_CHECK(!scenario.hasError());
            break;
        }
        const double lowest = scenario.lowestCornerHeightMeters();
        minLowestCornerZ = std::min(minLowestCornerZ, lowest);
        const double speed = human_sim::math::length(scenario.body().linearVelocity);
        maxLinearSpeed = std::max(maxLinearSpeed, speed);
        // A contact event is a step in which the solver applied a normal impulse.
        bool impulseThisStep = false;
        for (const physics::FloorContact& contact : scenario.contacts()) {
            impulseThisStep = impulseThisStep || contact.normalImpulseNs > 0.0;
        }
        if (!sawContact && impulseThisStep) {
            sawContact = true;
            firstContactTime = timeNow;
        }
        if (sawContact) {
            maxSpeedAfterContact = std::max(maxSpeedAfterContact, speed);
        }
    }

    TEST_CHECK(!scenario.hasError());
    TEST_CHECK(sawContact);
    std::cout << "[info] first floor contact at t=" << firstContactTime << " s, peak speed "
              << maxLinearSpeed << " m/s\n";
    // Lowest corner starts ~1.88 m above the floor: free fall takes ~0.62 s.
    TEST_CHECK(firstContactTime > 0.55 && firstContactTime < 0.70);
    // Impact speed ~6 m/s; the solver must not inject energy (no explosion).
    TEST_CHECK(maxLinearSpeed < 8.0);
    TEST_CHECK(maxSpeedAfterContact < 6.5);
    // No corner sinks meaningfully into the floor.
    TEST_CHECK(minLowestCornerZ > -0.01);

    // After 35 s the box must have settled.
    TEST_CHECK(scenario.phase() == DropTestPhase::Resting);
    TEST_CHECK(human_sim::math::length(scenario.body().linearVelocity) < 0.02);
    TEST_CHECK(human_sim::math::length(scenario.body().angularVelocity) < 0.05);
    TEST_CHECK(std::abs(scenario.lowestCornerHeightMeters()) < 0.002);
    TEST_CHECK(human_sim::math::isFinite(scenario.body().position));
    TEST_CHECK(human_sim::math::isUnitLength(scenario.body().orientation));
}

void testBoxRestsFlatAfterSettling() {
    SimulatorConfig config = loadProjectConfig();
    DropTestScenario scenario(config, silentLogger());
    const int totalSteps = static_cast<int>(kDropRunSeconds / kFixedStepSeconds);
    for (int i = 0; i < totalSteps; ++i) {
        scenario.step(kFixedStepSeconds);
    }
    // Box local +Z axis (world-frame direction) should be nearly vertical when lying flat.
    const human_sim::math::Mat3 rotation = scenario.body().orientation.toMatrix();
    const double upComponent = rotation(2, 2);
    TEST_CHECK(upComponent > 0.99);
    // Center height = half of box height when lying flat.
    TEST_CHECK(nearlyEqual(scenario.body().position.z, config.dropTest.boxSizeZMeters * 0.5, 0.005));

    // Verify contact forces sum approximately to box weight (m * |g|) at rest.
    double totalNormalForceNewtons = 0.0;
    for (const physics::FloorContact& contact : scenario.contacts()) {
        totalNormalForceNewtons += contact.normalForceNewtons;
        TEST_CHECK(contact.penetrationMeters >= 0.0);
        TEST_CHECK(contact.slipSpeedMetersPerSecond < 0.02);
    }
    const double expectedWeightNewtons =
        config.dropTest.massKg * std::abs(config.physics.gravityZMetersPerSecondSquared);
    TEST_CHECK(nearlyEqual(totalNormalForceNewtons, expectedWeightNewtons, 1.0));
}

void testScenarioDeterministicReset() {
    SimulatorConfig config = loadProjectConfig();
    DropTestScenario scenario(config, silentLogger());
    for (int i = 0; i < 600; ++i) {
        scenario.step(kFixedStepSeconds);
    }
    scenario.reset();
    TEST_CHECK(scenario.phase() == DropTestPhase::Falling);
    TEST_CHECK(nearlyEqual(scenario.body().position.z, config.dropTest.initialZMeters, 1e-12));
    TEST_CHECK(scenario.contacts().empty());
}

void testNumericalGuardStopsOnSpeedLimit() {
    SimulatorConfig config = loadProjectConfig();
    // Impact speed is ~6 m/s; a limit of 1 m/s must trip the guard and stop integration.
    config.physics.maxSpeedMetersPerSecond = 1.0;
    DropTestScenario scenario(config, silentLogger());
    for (int i = 0; i < 2000 && !scenario.hasError(); ++i) {
        scenario.step(kFixedStepSeconds);
    }
    TEST_CHECK(scenario.hasError());
    TEST_CHECK(scenario.phase() == DropTestPhase::Error);
    TEST_CHECK(scenario.errorDetail().find("maxSpeedMetersPerSecond") != std::string::npos);
    TEST_CHECK(scenario.errorDetail().find("position=") != std::string::npos);
    const Vec3 frozenPosition = scenario.body().position;
    scenario.step(kFixedStepSeconds);
    TEST_CHECK(scenario.body().position.x == frozenPosition.x);
    TEST_CHECK(scenario.body().position.z == frozenPosition.z);
}

void testInvalidPhysicsConfigRejected() {
    std::string error;

    SimulatorConfig badIterations = loadProjectConfig();
    badIterations.physics.solverIterations = 0;
    TEST_CHECK(!human_sim::validateSimulatorConfig(badIterations, error));

    SimulatorConfig positiveGravity = loadProjectConfig();
    positiveGravity.physics.gravityZMetersPerSecondSquared = 9.8;
    TEST_CHECK(!human_sim::validateSimulatorConfig(positiveGravity, error));

    SimulatorConfig zeroMass = loadProjectConfig();
    zeroMass.dropTest.massKg = 0.0;
    TEST_CHECK(!human_sim::validateSimulatorConfig(zeroMass, error));

    SimulatorConfig nanRestitution = loadProjectConfig();
    nanRestitution.physics.restitution = std::numeric_limits<double>::quiet_NaN();
    TEST_CHECK(!human_sim::validateSimulatorConfig(nanRestitution, error));

    const human_sim::ConfigLoadResult fromJson = human_sim::loadConfigFromJsonString(R"({
        "dropTest": { "massKg": -1.0 }
    })");
    TEST_CHECK(!fromJson.success);
}

void testOffCenterForceTorqueAndRotation() {
    // Create a 0.3 x 0.2 x 0.2 m box of mass 5 kg centered at (1, 2, 3).
    const auto created = physics::makeBoxRigidBody(
        Vec3{0.3, 0.2, 0.2}, 5.0, Vec3{1.0, 2.0, 3.0}, Quaternion::identity());
    TEST_CHECK(created.has_value());
    if (!created.has_value()) {
        return;
    }

    // 1. Force applied along a line through the center of mass (r parallel to F) -> zero torque.
    {
        physics::RigidBody body = *created;
        const Vec3 r{0.15, 0.0, 0.0};
        const Vec3 forceParallel{20.0, 0.0, 0.0};
        body.applyForceAtWorldPoint(forceParallel, body.position + r);
        TEST_CHECK(nearlyEqual(human_sim::math::length(body.accumulatedTorque), 0.0, 1e-12));
        body.integrateVelocities(kFixedStepSeconds);
        TEST_CHECK(nearlyEqual(human_sim::math::length(body.angularVelocity), 0.0, 1e-12));
        TEST_CHECK(nearlyEqual(body.linearVelocity.x, (20.0 / 5.0) * kFixedStepSeconds, 1e-12));
    }

    // 2. Off-center force F = (0, 10, 0) N at local r = (+0.15, 0, 0) m:
    //    torque = Cross(r, F) = (0, 0, +1.5) N*m -> positive yaw (+Z) rotation.
    double positiveOmegaZ = 0.0;
    {
        physics::RigidBody body = *created;
        const Vec3 localOffset{0.15, 0.0, 0.0};
        const Vec3 force{0.0, 10.0, 0.0};
        body.applyForceAtLocalPoint(force, localOffset);

        const Vec3 expectedTorque = human_sim::math::cross(localOffset, force);
        TEST_CHECK(nearlyEqual(body.accumulatedTorque.x, 0.0, 1e-12));
        TEST_CHECK(nearlyEqual(body.accumulatedTorque.y, 0.0, 1e-12));
        TEST_CHECK(nearlyEqual(body.accumulatedTorque.z, 1.5, 1e-12));
        TEST_CHECK(nearlyEqual(body.accumulatedTorque.z, expectedTorque.z, 1e-12));

        body.integrateVelocities(kFixedStepSeconds);
        TEST_CHECK(body.isFiniteState());
        const double expectedAlphaZ = expectedTorque.z / body.inertiaLocal.z;
        TEST_CHECK(nearlyEqual(body.angularVelocity.z, expectedAlphaZ * kFixedStepSeconds, 1e-12));
        TEST_CHECK(nearlyEqual(body.angularVelocity.x, 0.0, 1e-12));
        TEST_CHECK(nearlyEqual(body.angularVelocity.y, 0.0, 1e-12));
        positiveOmegaZ = body.angularVelocity.z;

        // Advance 30 steps and verify body +X axis rotates toward +Y (right-hand rule around +Z).
        for (int i = 0; i < 30; ++i) {
            TEST_CHECK(body.integratePositions(kFixedStepSeconds));
        }
        const Vec3 rotatedXAxis = body.orientation.rotate(Vec3{1.0, 0.0, 0.0});
        TEST_CHECK(rotatedXAxis.y > 0.0);
        TEST_CHECK(human_sim::math::isUnitLength(body.orientation));
    }

    // 3. Same force at opposite lever arm r = (-0.15, 0, 0) m -> opposite angular velocity (-Z).
    {
        physics::RigidBody body = *created;
        body.applyForceAtLocalPoint(Vec3{0.0, 10.0, 0.0}, Vec3{-0.15, 0.0, 0.0});
        body.integrateVelocities(kFixedStepSeconds);
        TEST_CHECK(nearlyEqual(body.angularVelocity.z, -positiveOmegaZ, 1e-12));
    }
}

void testDropScenarioOffCenterForcePulse() {
    SimulatorConfig config = loadProjectConfig();
    DropTestScenario scenario(config, silentLogger());

    scenario.triggerDefaultOffCenterForcePulse();
    TEST_CHECK(scenario.isOffCenterPulseActive());
    TEST_CHECK(human_sim::math::length(scenario.lastGeneratedTorqueNm()) > 0.1);

    double peakAngularSpeed = 0.0;
    const int totalSteps = static_cast<int>(kDropRunSeconds / kFixedStepSeconds);
    for (int i = 0; i < totalSteps; ++i) {
        scenario.step(kFixedStepSeconds);
        peakAngularSpeed = std::max(
            peakAngularSpeed,
            human_sim::math::length(scenario.body().angularVelocity));
    }

    TEST_CHECK(!scenario.hasError());
    TEST_CHECK(peakAngularSpeed > 1.0);
    TEST_CHECK(scenario.phase() == DropTestPhase::Resting);
    TEST_CHECK(human_sim::math::isFinite(scenario.body().position));
    TEST_CHECK(human_sim::math::isUnitLength(scenario.body().orientation));
}

void testPassivePendulumSwingAndLimits() {
    SimulatorConfig config = loadProjectConfig();
    config.pendulumTest.motorEnabled = false;
    config.pendulumTest.limitsEnabled = true;
    config.pendulumTest.minAngleRadians = -35.0 * (human_sim::math::kPi / 180.0);
    config.pendulumTest.maxAngleRadians = 35.0 * (human_sim::math::kPi / 180.0);

    human_sim::PendulumScenario pendulum(config, silentLogger());
    // Release from +50 deg (outside upper limit +35 deg) with motor disabled.
    pendulum.resetWithInitialAngleRadians(30.0 * (human_sim::math::kPi / 180.0));

    double minAngleSeen = 100.0;
    double maxAngleSeen = -100.0;
    double maxAnchorSeparation = 0.0;

    for (int i = 0; i < 600; ++i) {
        pendulum.step(kFixedStepSeconds);
        const auto tel = pendulum.jointTelemetry();
        minAngleSeen = std::min(minAngleSeen, tel.currentAngleRadians);
        maxAngleSeen = std::max(maxAngleSeen, tel.currentAngleRadians);
        maxAnchorSeparation = std::max(maxAnchorSeparation, tel.anchorSeparationMeters);
    }

    TEST_CHECK(!pendulum.hasError());
    // Pendulum swings through negative angles under gravity.
    TEST_CHECK(minAngleSeen < -0.2);
    // Anchor point constraint keeps parent & child anchors together (< 3 mm).
    TEST_CHECK(maxAnchorSeparation < 0.003);

    // Now drive toward +80 deg with motor enabled while upper limit is +35 deg:
    // joint limit must prevent the pendulum from exceeding +35 deg (+small tolerance).
    pendulum.setMotorEnabled(true);
    pendulum.setTargetAngleRadians(80.0 * (human_sim::math::kPi / 180.0));
    for (int i = 0; i < 600; ++i) {
        pendulum.step(kFixedStepSeconds);
    }
    const auto limitedTel = pendulum.jointTelemetry();
    const double upperLimitRad = config.pendulumTest.maxAngleRadians;
    TEST_CHECK(limitedTel.currentAngleRadians <= upperLimitRad + 0.02);
    TEST_CHECK(limitedTel.currentAngleRadians >= upperLimitRad - 0.05);
}

void testPendulumPdMotorConvergesTo30Degrees() {
    SimulatorConfig config = loadProjectConfig();
    config.pendulumTest.motorEnabled = true;
    config.pendulumTest.limitsEnabled = true;
    const double target30Rad = 30.0 * (human_sim::math::kPi / 180.0);
    config.pendulumTest.initialAngleRadians = 0.0;
    config.pendulumTest.targetAngleRadians = target30Rad;

    human_sim::PendulumScenario pendulum(config, silentLogger());

    bool sawTorqueOrSpeedActivity = false;
    double maxObservedSpeed = 0.0;
    double maxObservedTorque = 0.0;

    // Simulate 10 seconds at 120 Hz
    const int totalSteps = static_cast<int>(10.0 / kFixedStepSeconds);
    for (int i = 0; i < totalSteps; ++i) {
        pendulum.step(kFixedStepSeconds);
        const auto tel = pendulum.jointTelemetry();
        maxObservedSpeed = std::max(maxObservedSpeed, std::abs(tel.angularVelocityRadiansPerSecond));
        maxObservedTorque = std::max(maxObservedTorque, std::abs(tel.appliedMotorTorqueNm));
        if (std::abs(tel.appliedMotorTorqueNm) > 0.1) {
            sawTorqueOrSpeedActivity = true;
        }
    }

    const auto finalTel = pendulum.jointTelemetry();
    const double finalAngleDeg = finalTel.currentAngleRadians * (180.0 / human_sim::math::kPi);
    std::cout << "[info] Phase 2D pendulum converged angle = " << finalAngleDeg
              << " deg (target 30.0 deg), final speed = "
              << finalTel.angularVelocityRadiansPerSecond
              << " rad/s, holding torque = " << finalTel.appliedMotorTorqueNm << " N*m\n";

    TEST_CHECK(!pendulum.hasError());
    TEST_CHECK(sawTorqueOrSpeedActivity);
    // Must respect maximum torque and maximum angular speed
    TEST_CHECK(maxObservedTorque <= config.pendulumTest.maxTorqueNm + 1e-9);
    TEST_CHECK(maxObservedSpeed <= config.pendulumTest.maxAngularSpeedRadiansPerSecond + 1e-6);
    // Must converge stably near 30 degrees (within ~2.5 deg due to gravity steady-state offset on pure PD)
    TEST_CHECK(std::abs(finalAngleDeg - 30.0) < 2.5);
    TEST_CHECK(std::abs(finalTel.angularVelocityRadiansPerSecond) < 0.01);
    TEST_CHECK(finalTel.anchorSeparationMeters < 0.002);
}

void testSingleLegJointsAndFootContact() {
    SimulatorConfig config = loadProjectConfig();
    human_sim::SingleLegScenario leg(config, silentLogger());

    // 1. Neutral stance (0, 0, 0 deg): foot rests flat on the floor at Z = 0, all joints aligned.
    for (int i = 0; i < 360; ++i) {
        leg.step(kFixedStepSeconds);
    }
    TEST_CHECK(!leg.hasError());
    TEST_CHECK(leg.touchingFootCornerCount() == 4);
    TEST_CHECK(leg.hipTelemetry().anchorSeparationMeters < 0.003);
    TEST_CHECK(leg.kneeTelemetry().anchorSeparationMeters < 0.003);
    TEST_CHECK(leg.ankleTelemetry().anchorSeparationMeters < 0.003);
    TEST_CHECK(std::abs(leg.hipTelemetry().currentAngleRadians) < 0.05);
    TEST_CHECK(std::abs(leg.kneeTelemetry().currentAngleRadians) < 0.05);
    TEST_CHECK(std::abs(leg.ankleTelemetry().currentAngleRadians) < 0.05);

    // 1b. Press the foot against the floor (Ankle = +10 deg plantarflexion) and verify floor contact force.
    constexpr double kDegToRad = human_sim::math::kPi / 180.0;
    leg.setJointTargetsRadians(0.0, 0.0, 10.0 * kDegToRad);
    for (int i = 0; i < 120; ++i) {
        leg.step(kFixedStepSeconds);
    }
    TEST_CHECK(leg.totalFootNormalForceNewtons() > 5.0);

    // 2. Lift and flex leg via joint motors: Hip = -25 deg (forward), Knee = +50 deg (bent), Ankle = -15 deg.
    leg.setJointTargetsRadians(-25.0 * kDegToRad, 50.0 * kDegToRad, -15.0 * kDegToRad);
    for (int i = 0; i < 600; ++i) {
        leg.step(kFixedStepSeconds);
    }
    TEST_CHECK(!leg.hasError());

    const double hipDeg = leg.hipTelemetry().currentAngleRadians / kDegToRad;
    const double kneeDeg = leg.kneeTelemetry().currentAngleRadians / kDegToRad;
    const double ankleDeg = leg.ankleTelemetry().currentAngleRadians / kDegToRad;
    std::cout << "[info] Phase 2E single leg flexed angles: Hip=" << hipDeg
              << " deg, Knee=" << kneeDeg << " deg, Ankle=" << ankleDeg << " deg\n";

    TEST_CHECK(std::abs(hipDeg - (-25.0)) < 4.0);
    TEST_CHECK(std::abs(kneeDeg - 50.0) < 4.0);
    TEST_CHECK(std::abs(ankleDeg - (-15.0)) < 4.0);
    // When flexed cleanly into the air, the foot is lifted above the floor.
    TEST_CHECK(leg.footBody().position.z > 0.08);

    // 3. Return to straight stance (0, 0, 0) and confirm foot re-establishes floor contact.
    leg.setJointTargetsRadians(0.0, 0.0, 0.0);
    for (int i = 0; i < 600; ++i) {
        leg.step(kFixedStepSeconds);
    }
    TEST_CHECK(!leg.hasError());
    TEST_CHECK(leg.touchingFootCornerCount() >= 2);
}

void testLowerBodyComSupportPolygonAndLoads() {
    SimulatorConfig config = loadProjectConfig();
    human_sim::LowerBodyScenario lowerBody(config, silentLogger());

    // 1. Symmetric double-leg stance
    for (int i = 0; i < 360; ++i) {
        lowerBody.step(kFixedStepSeconds);
    }
    TEST_CHECK(!lowerBody.hasError());

    const auto comSym = lowerBody.centerOfMass();
    const auto supSym = lowerBody.supportPolygon();
    // Total mass: pelvis(12) + 2*(upper(7) + lower(4) + foot(1.2)) = 36.4 kg
    TEST_CHECK(nearlyEqual(comSym.totalMassKg, 36.4, 1e-6));
    // Symmetric Y center of mass around 0.0
    TEST_CHECK(std::abs(comSym.positionMeters.y) < 0.005);
    TEST_CHECK(nearlyEqual(comSym.projectedFloorPositionMeters.z, 0.0, 1e-12));

    TEST_CHECK(supSym.hasSupport);
    TEST_CHECK(supSym.leftContactCount == 4);
    TEST_CHECK(supSym.rightContactCount == 4);
    TEST_CHECK(supSym.hullVerticesFloorMeters.size() >= 4);
    TEST_CHECK(supSym.isComInsideSupport);
    TEST_CHECK(supSym.stabilityMarginMeters > 0.02);
    // Symmetric left/right load ratio (~0.5 each)
    TEST_CHECK(supSym.totalNormalForceNewtons > 10.0);
    TEST_CHECK(std::abs(supSym.leftLoadRatio - 0.5) < 0.05);
    TEST_CHECK(std::abs(supSym.rightLoadRatio - 0.5) < 0.05);

    // 2. Shift weight to Left Leg (-Y): COM moves negative Y, Left Load > Right Load
    lowerBody.setMode(human_sim::LowerBodyMode::ShiftLeft);
    for (int i = 0; i < 360; ++i) {
        lowerBody.step(kFixedStepSeconds);
    }
    const auto comLeft = lowerBody.centerOfMass();
    const auto supLeft = lowerBody.supportPolygon();
    TEST_CHECK(comLeft.positionMeters.y < -0.04);
    TEST_CHECK(supLeft.isComInsideSupport);
    TEST_CHECK(supLeft.leftLoadRatio > 0.70);
    TEST_CHECK(supLeft.leftFootNormalForceNewtons > supLeft.rightFootNormalForceNewtons);

    // 3. Lift Right Leg: only Left Foot touches floor, Left Load Ratio == 1.0, COM stays inside left foot support
    lowerBody.setMode(human_sim::LowerBodyMode::LiftRightLeg);
    for (int i = 0; i < 480; ++i) {
        lowerBody.step(kFixedStepSeconds);
    }
    const auto comSingle = lowerBody.centerOfMass();
    const auto supSingle = lowerBody.supportPolygon();
    std::cout << "[info] Phase 2F single-support COM=(" << comSingle.positionMeters.x << ", "
              << comSingle.positionMeters.y << ", " << comSingle.positionMeters.z
              << "), margin=" << supSingle.stabilityMarginMeters
              << " m, leftLoadRatio=" << supSingle.leftLoadRatio << '\n';

    TEST_CHECK(!lowerBody.hasError());
    TEST_CHECK(supSingle.leftContactCount == 4);
    TEST_CHECK(supSingle.rightContactCount == 0);
    TEST_CHECK(supSingle.hullVerticesFloorMeters.size() == 4);
    TEST_CHECK(supSingle.isComInsideSupport);
    TEST_CHECK(supSingle.stabilityMarginMeters > 0.01);
}

void testFullBodyUpright35SecondsAndLateralPushRecovery() {
    SimulatorConfig config = loadProjectConfig();
    human_sim::FullBodyStandScenario fullBody(config, silentLogger());

    const double initialComY = fullBody.centerOfMass().positionMeters.y;

    // 1. Stand for 15 seconds without disturbance; verify upright posture and COM inside support
    const int prePushSteps = static_cast<int>(15.0 / kFixedStepSeconds);
    for (int i = 0; i < prePushSteps; ++i) {
        fullBody.step(kFixedStepSeconds);
    }
    TEST_CHECK(!fullBody.hasError());
    TEST_CHECK(fullBody.supportPolygon().isComInsideSupport);
    TEST_CHECK(fullBody.pelvisUpDotZ() > 0.99);
    TEST_CHECK(fullBody.chestUpDotZ() > 0.99);
    TEST_CHECK(fullBody.headUpDotZ() > 0.99);

    // 2. Apply lateral (+Y) push to Chest and verify displacement + recovery without moving feet
    fullBody.triggerLateralPush(1.0);
    TEST_CHECK(fullBody.isLateralPushActive());

    double maxComShiftY = 0.0;
    const int postPushSteps = static_cast<int>(20.0 / kFixedStepSeconds);
    for (int i = 0; i < postPushSteps; ++i) {
        fullBody.step(kFixedStepSeconds);
        const double shiftY = std::abs(fullBody.centerOfMass().positionMeters.y - initialComY);
        maxComShiftY = std::max(maxComShiftY, shiftY);
    }

    const auto finalCom = fullBody.centerOfMass();
    const auto finalSup = fullBody.supportPolygon();
    std::cout << "[info] Phase 3 full-body after 35 s (with lateral push): COM=("
              << finalCom.positionMeters.x << ", " << finalCom.positionMeters.y << ", "
              << finalCom.positionMeters.z << "), peakLateralShiftY=" << maxComShiftY
              << " m, margin=" << finalSup.stabilityMarginMeters
              << " m, feetDrift=" << fullBody.feetLateralDriftMeters() << " m\n";

    // Total simulated duration is 15 + 20 = 35 seconds (> 30 seconds required by Phase 3)
    TEST_CHECK(!fullBody.hasError());
    TEST_CHECK(maxComShiftY > 0.005);
    TEST_CHECK(std::abs(finalCom.positionMeters.y - initialComY) < 0.005);
    TEST_CHECK(human_sim::math::length(finalCom.velocityMetersPerSecond) < 0.01);
    TEST_CHECK(finalSup.isComInsideSupport);
    TEST_CHECK(finalSup.stabilityMarginMeters > 0.03);
    TEST_CHECK(fullBody.pelvisUpDotZ() > 0.995);
    TEST_CHECK(fullBody.chestUpDotZ() > 0.995);
    TEST_CHECK(fullBody.headUpDotZ() > 0.995);
    // Feet must not step or slide away during balance recovery
    TEST_CHECK(fullBody.feetLateralDriftMeters() < 0.015);
}

void testGazeHeadAndChestSequentialTracking() {
    SimulatorConfig config = loadProjectConfig();
    human_sim::FullBodyStandScenario fullBody(config, silentLogger());

    // Settle stance for 1 second
    for (int i = 0; i < 120; ++i) {
        fullBody.step(kFixedStepSeconds);
    }

    // Set a target at 45 degrees to the right (+Y = +X = 1.5 m, Z = 1.55 m)
    // In Phase 4 we test standing gaze/head/chest tracking without walking (allowAutoWalk = false).
    fullBody.setLookTarget(Vec3{1.5, 1.5, 1.55}, false);

    double eyeYawAt005s = 0.0;
    double headYawAt005s = 0.0;
    double chestYawAt005s = 0.0;

    double headYawAt018s = 0.0;
    double chestYawAt018s = 0.0;

    const int totalSteps = static_cast<int>(2.0 / kFixedStepSeconds);
    for (int i = 1; i <= totalSteps; ++i) {
        fullBody.step(kFixedStepSeconds);
        const double t = i * kFixedStepSeconds;
        if (std::abs(t - 0.05) < 0.5 * kFixedStepSeconds) {
            eyeYawAt005s = fullBody.leftEyeYawInHeadRadians();
            headYawAt005s = fullBody.headYawWorldRadians();
            chestYawAt005s = fullBody.chestYawWorldRadians();
        }
        if (std::abs(t - 0.18) < 0.5 * kFixedStepSeconds) {
            headYawAt018s = fullBody.headYawWorldRadians();
            chestYawAt018s = fullBody.chestYawWorldRadians();
        }
    }

    constexpr double kRadToDeg = 180.0 / human_sim::math::kPi;
    const double finalEyeInHeadDeg = fullBody.leftEyeYawInHeadRadians() * kRadToDeg;
    const double finalHeadYawDeg = fullBody.headYawWorldRadians() * kRadToDeg;
    const double finalChestYawDeg = fullBody.chestYawWorldRadians() * kRadToDeg;

    std::cout << "[info] Phase 4 tracking: at 0.05s eyeInHead=" << (eyeYawAt005s * kRadToDeg)
              << " deg, headYaw=" << (headYawAt005s * kRadToDeg)
              << " deg, chestYaw=" << (chestYawAt005s * kRadToDeg)
              << " deg | at 0.18s headYaw=" << (headYawAt018s * kRadToDeg)
              << " deg, chestYaw=" << (chestYawAt018s * kRadToDeg)
              << " deg | final eyeInHead=" << finalEyeInHeadDeg
              << " deg, headYaw=" << finalHeadYawDeg
              << " deg, chestYaw=" << finalChestYawDeg << " deg\n";

    TEST_CHECK(!fullBody.hasError());
    // 1. At t = 0.05 s (< 0.10 s head delay): eyes have reacted, head and chest have not turned yet
    TEST_CHECK(eyeYawAt005s > 0.30);
    TEST_CHECK(eyeYawAt005s <= config.fullBodyStand.eyeMaxYawRadians + 1e-6);
    TEST_CHECK(std::abs(headYawAt005s) < 0.01);
    TEST_CHECK(std::abs(chestYawAt005s) < 0.01);

    // 2. At t = 0.18 s (between 0.10 s head delay and 0.20 s chest delay): head is turning, chest has not started
    TEST_CHECK(headYawAt018s > 0.05);
    TEST_CHECK(std::abs(chestYawAt018s) < 0.01);

    // 3. At t = 2.0 s: head (~45 deg) and chest (~29 deg) face toward target, and eyes returned near center in head
    TEST_CHECK(std::abs(finalHeadYawDeg - 45.0) < 3.0);
    TEST_CHECK(finalChestYawDeg > 15.0);
    TEST_CHECK(std::abs(finalEyeInHeadDeg) < 3.0);
    // Balance is preserved throughout gaze/head/chest rotation
    TEST_CHECK(fullBody.supportPolygon().isComInsideSupport);
}

void testStandingRightArmReachAndHolding() {
    SimulatorConfig config = loadProjectConfig();
    human_sim::FullBodyStandScenario fullBody(config, silentLogger());

    // Settle upright stance for 0.5 s
    for (int i = 0; i < 60; ++i) {
        fullBody.step(kFixedStepSeconds);
    }

    // Reachable target in front of the right shoulder: X = 0.50 m, Y = 0.24 m, Z = 1.15 m
    // (distance from right shoulder (0, 0.18, 1.39) is ~0.56 m < maximumReach ~0.71 m)
    const Vec3 reachableTarget{0.50, 0.24, 1.15};
    fullBody.setLookTarget(reachableTarget);

    // Simulate up to 6 seconds at 120 Hz
    const int totalSteps = static_cast<int>(6.0 / kFixedStepSeconds);
    for (int i = 0; i < totalSteps; ++i) {
        fullBody.step(kFixedStepSeconds);
    }

    const double finalDist = fullBody.rightHandDistanceToTargetMeters();
    const double finalSpeed = fullBody.rightHandSpeedMetersPerSecond();
    const double palmErrDeg =
        fullBody.rightPalmAngleErrorRadians() * (180.0 / human_sim::math::kPi);

    std::cout << "[info] Phase 5 standing right-arm reach: finalDist=" << finalDist
              << " m (< 0.025 m), handSpeed=" << finalSpeed
              << " m/s, palmErr=" << palmErrDeg
              << " deg, holding=" << (fullBody.isHoldingTarget() ? "true" : "false") << '\n';

    TEST_CHECK(!fullBody.hasError());
    TEST_CHECK(fullBody.isTargetReachableWithoutWalking());
    TEST_CHECK(finalDist < 0.025);
    TEST_CHECK(finalSpeed < 0.10);
    TEST_CHECK(palmErrDeg < 30.0);
    TEST_CHECK(fullBody.isHoldingTarget());
    TEST_CHECK(fullBody.supportPolygon().isComInsideSupport);
}

void testSingleStepRightAndLeftFoot() {
    SimulatorConfig config = loadProjectConfig();
    human_sim::FullBodyStandScenario fullBody(config, silentLogger());

    // Settle initial standing posture for 0.5 s
    for (int i = 0; i < 60; ++i) {
        fullBody.step(kFixedStepSeconds);
    }

    const Vec3 rightStart = fullBody.rightFootPositionWorld();
    const Vec3 leftStart = fullBody.leftFootPositionWorld();

    // 1. Step Right Foot forward by +0.28 m through ShiftWeight -> LiftFoot -> SwingFoot -> PlaceFoot -> TransferWeight
    TEST_CHECK(fullBody.startSingleStep(true, 0.28));
    TEST_CHECK(fullBody.isStepping());
    TEST_CHECK(fullBody.stepSubPhase() == human_sim::StepSubPhase::ShiftWeight);

    bool sawLift = false;
    bool sawSwing = false;
    bool sawPlace = false;
    bool sawTransfer = false;
    double maxRightFootZ = rightStart.z;

    for (int i = 0; i < 240; ++i) {
        fullBody.step(kFixedStepSeconds);
        const auto sub = fullBody.stepSubPhase();
        if (sub == human_sim::StepSubPhase::LiftFoot) sawLift = true;
        if (sub == human_sim::StepSubPhase::SwingFoot) sawSwing = true;
        if (sub == human_sim::StepSubPhase::PlaceFoot) sawPlace = true;
        if (sub == human_sim::StepSubPhase::TransferWeight) sawTransfer = true;
        maxRightFootZ = std::max(maxRightFootZ, fullBody.rightFootPositionWorld().z);
    }

    const Vec3 rightAfterStep = fullBody.rightFootPositionWorld();
    std::cout << "[info] Phase 6 right step: startX=" << rightStart.x
              << " -> endX=" << rightAfterStep.x
              << " m, peakZ=" << maxRightFootZ << " m\n";

    TEST_CHECK(!fullBody.hasError());
    TEST_CHECK(!fullBody.isStepping());
    TEST_CHECK(sawLift && sawSwing && sawPlace && sawTransfer);
    TEST_CHECK(maxRightFootZ - rightStart.z > 0.05);
    TEST_CHECK(nearlyEqual(rightAfterStep.x - rightStart.x, 0.28, 0.02));
    TEST_CHECK(fullBody.supportPolygon().isComInsideSupport);

    // 2. Step Left Foot forward by +0.28 m to match Right Foot
    TEST_CHECK(fullBody.startSingleStep(false, 0.28));
    double maxLeftFootZ = leftStart.z;
    for (int i = 0; i < 240; ++i) {
        fullBody.step(kFixedStepSeconds);
        maxLeftFootZ = std::max(maxLeftFootZ, fullBody.leftFootPositionWorld().z);
    }

    const Vec3 leftAfterStep = fullBody.leftFootPositionWorld();
    std::cout << "[info] Phase 6 left step: startX=" << leftStart.x
              << " -> endX=" << leftAfterStep.x
              << " m, peakZ=" << maxLeftFootZ
              << " m, finalCOM_X=" << fullBody.centerOfMass().positionMeters.x << " m\n";

    TEST_CHECK(!fullBody.hasError());
    TEST_CHECK(!fullBody.isStepping());
    TEST_CHECK(maxLeftFootZ - leftStart.z > 0.05);
    TEST_CHECK(nearlyEqual(leftAfterStep.x - leftStart.x, 0.28, 0.02));
    TEST_CHECK(fullBody.centerOfMass().positionMeters.x > 0.24);
    TEST_CHECK(fullBody.supportPolygon().isComInsideSupport);
    TEST_CHECK(fullBody.pelvisUpDotZ() > 0.99);
}

void testContinuousWalkingToStandingTargetAndStabilize() {
    SimulatorConfig config = loadProjectConfig();
    human_sim::FullBodyStandScenario fullBody(config, silentLogger());

    // Settle initial standing posture for 0.5 s
    for (int i = 0; i < 60; ++i) {
        fullBody.step(kFixedStepSeconds);
    }

    // Start continuous walking to StandingTarget at (1.45, 0.20, 0.0) m
    const Vec3 standingGoal{1.45, 0.20, 0.0};
    fullBody.startWalkToStandingTarget(standingGoal);
    TEST_CHECK(fullBody.hasStandingTarget());
    TEST_CHECK(fullBody.isWalkingActive());
    TEST_CHECK(!fullBody.isWalkCompletedAndStable());

    int stepTransitions = 0;
    bool prevStepping = false;
    bool sawStabilizing = false;

    // Simulate up to 16 seconds at 120 Hz
    const int totalSteps = static_cast<int>(16.0 / kFixedStepSeconds);
    for (int i = 0; i < totalSteps; ++i) {
        fullBody.step(kFixedStepSeconds);
        if (fullBody.isStepping() && !prevStepping) {
            ++stepTransitions;
        }
        prevStepping = fullBody.isStepping();
        if (fullBody.isStabilizingAfterWalk()) {
            sawStabilizing = true;
        }
        if (fullBody.isWalkCompletedAndStable() && !fullBody.isStepping()) {
            break;
        }
    }

    const double distToStandingTarget = fullBody.pelvisDistanceToStandingTargetMeters();
    const double horizSpeed = fullBody.horizontalComSpeedMetersPerSecond();
    const auto sup = fullBody.supportPolygon();

    std::cout << "[info] Phase 7 continuous walk: steps=" << stepTransitions
              << ", finalDistToStandingTarget=" << distToStandingTarget
              << " m (< 0.08 m), horizComSpeed=" << horizSpeed
              << " m/s (< 0.08 m/s), stabilizeHold=" << fullBody.stabilizeHoldElapsedSeconds()
              << " s, completedAndStable=" << (fullBody.isWalkCompletedAndStable() ? "true" : "false") << '\n';

    TEST_CHECK(!fullBody.hasError());
    TEST_CHECK(stepTransitions >= 4);
    TEST_CHECK(sawStabilizing);
    TEST_CHECK(fullBody.isWalkCompletedAndStable());
    TEST_CHECK(distToStandingTarget < 0.08);
    TEST_CHECK(horizSpeed < 0.08);
    TEST_CHECK(sup.leftContactCount >= 2);
    TEST_CHECK(sup.rightContactCount >= 2);
    TEST_CHECK(sup.isComInsideSupport);
    TEST_CHECK(fullBody.pelvisUpDotZ() > 0.99);
}

void testPhase8FullSequenceWalkAndReachTarget2_0_0_4_1_2() {
    SimulatorConfig config = loadProjectConfig();
    human_sim::SimulationController controller(config, silentLogger());

    // Settle initial upright posture for 0.5 s
    for (int i = 0; i < 60; ++i) {
        TEST_CHECK(controller.stepOnce());
    }

    // Specify the Phase 8 completion target: X = 2.0, Y = 0.4, Z = 1.2
    const auto resp = controller.setReachTarget(1, 2.0, 0.4, 1.2);
    TEST_CHECK(resp.accepted);

    bool sawLookAt = false;
    bool sawTurnHead = false;
    bool sawTurnTorso = false;
    bool sawEvaluateReachability = false;
    bool sawPrepareToWalk = false;
    bool sawWalking = false;
    bool sawDecelerating = false;
    bool sawStabilizing = false;
    bool sawExtendArm = false;
    bool sawApproach = false;
    bool sawHolding = false;

    // Simulate up to 18 seconds at 120 Hz
    const int maxSteps = static_cast<int>(18.0 / kFixedStepSeconds);
    for (int i = 0; i < maxSteps; ++i) {
        TEST_CHECK(controller.stepOnce());
        switch (controller.reachState()) {
            case human_sim::ReachState::LookAtTarget:
                sawLookAt = true;
                break;
            case human_sim::ReachState::TurnHead:
                sawTurnHead = true;
                break;
            case human_sim::ReachState::TurnTorso:
                sawTurnTorso = true;
                break;
            case human_sim::ReachState::EvaluateReachability:
                sawEvaluateReachability = true;
                break;
            case human_sim::ReachState::PrepareToWalk:
                sawPrepareToWalk = true;
                break;
            case human_sim::ReachState::Walking:
                sawWalking = true;
                break;
            case human_sim::ReachState::Decelerating:
                sawDecelerating = true;
                break;
            case human_sim::ReachState::Stabilizing:
                sawStabilizing = true;
                break;
            case human_sim::ReachState::ExtendRightArm:
                sawExtendArm = true;
                break;
            case human_sim::ReachState::ApproachTarget:
            case human_sim::ReachState::CloseHand:
                sawApproach = true;
                break;
            case human_sim::ReachState::Holding:
                sawHolding = true;
                break;
            default:
                break;
        }
        if (sawHolding) {
            break;
        }
    }

    const human_sim::JsonValue snap = controller.buildSnapshotJsonValue();
    const human_sim::JsonValue* fb = snap.find("fullBodyStand");
    TEST_CHECK(fb != nullptr && fb->isObject());
    const double finalHandDist = fb->find("rightHandDistanceMeters")->asNumber();
    const double finalHandSpeed = fb->find("rightHandSpeedMetersPerSecond")->asNumber();
    const double finalStandDist = fb->find("pelvisDistanceToStandingTargetMeters")->asNumber();
    const bool finalComInside = fb->find("isComInsideSupport")->asBool();

    std::cout << "[info] Phase 8 full sequence to (2.0, 0.4, 1.2): reachState="
              << human_sim::reachStateToString(controller.reachState())
              << ", standDist=" << finalStandDist
              << " m, rightHandDist=" << finalHandDist
              << " m (< 0.025 m), handSpeed=" << finalHandSpeed
              << " m/s, simTime=" << controller.simulationTimeSeconds() << " s\n";

    TEST_CHECK(!controller.hasNumericalError());
    TEST_CHECK(sawLookAt);
    TEST_CHECK(sawTurnHead);
    TEST_CHECK(sawTurnTorso);
    TEST_CHECK(sawEvaluateReachability);
    TEST_CHECK(sawPrepareToWalk);
    TEST_CHECK(sawWalking);
    TEST_CHECK(sawDecelerating);
    TEST_CHECK(sawStabilizing);
    TEST_CHECK(sawExtendArm);
    TEST_CHECK(sawApproach);
    TEST_CHECK(sawHolding);
    TEST_CHECK(controller.reachState() == human_sim::ReachState::Holding);
    TEST_CHECK(finalHandDist < 0.025);
    TEST_CHECK(finalHandSpeed < 0.10);
    TEST_CHECK(finalStandDist < 0.08);
    TEST_CHECK(finalComInside);
}

void testPhase9TimeoutParameterUpdateRecordingReplayAndPerformance() {
    SimulatorConfig config = loadProjectConfig();
    human_sim::SimulationController controller(config, silentLogger());

    // 1. Parameter UI update validation: valid update succeeds, invalid update is rejected
    const auto validParamResp = controller.handleClientMessageJson(R"({
        "type": "update_parameters",
        "requestId": 100,
        "headDelaySeconds": 0.12,
        "chestDelaySeconds": 0.22,
        "handApproachSpeedMetersPerSecond": 0.40,
        "stepLengthMeters": 0.28,
        "reachTimeoutSeconds": 1.0
    })");
    TEST_CHECK(validParamResp.accepted);

    const auto invalidParamResp = controller.handleClientMessageJson(R"({
        "type": "update_parameters",
        "requestId": 101,
        "stepLengthMeters": -5.0
    })");
    TEST_CHECK(!invalidParamResp.accepted);

    // 2. Timeout transition to ReachState::Failed when target cannot be reached within reachTimeoutSeconds (1.0 s)
    const auto farTargetResp = controller.handleClientMessageJson(R"({
        "type": "set_reach_target",
        "requestId": 102,
        "target": { "x": 15.0, "y": 0.0, "z": 1.2 }
    })");
    TEST_CHECK(farTargetResp.accepted);
    for (int i = 0; i < 150; ++i) {
        TEST_CHECK(controller.stepOnce());
    }
    TEST_CHECK(controller.reachState() == human_sim::ReachState::Failed);

    // 3. Deterministic Recording & Replay + Performance Measurement verification
    controller.reset();
    // Restore normal 22 s timeout
    (void)controller.handleClientMessageJson(R"({
        "type": "update_parameters",
        "requestId": 103,
        "reachTimeoutSeconds": 22.0
    })");

    const auto recStartResp = controller.handleClientMessageJson(R"({
        "type": "start_recording",
        "requestId": 104
    })");
    TEST_CHECK(recStartResp.accepted);
    TEST_CHECK(controller.isRecordingCommands());

    for (int i = 0; i < 20; ++i) {
        TEST_CHECK(controller.stepOnce());
    }
    (void)controller.handleClientMessageJson(R"({
        "type": "set_reach_target",
        "requestId": 105,
        "target": { "x": 0.50, "y": 0.24, "z": 1.15 }
    })");
    for (int i = 0; i < 100; ++i) {
        TEST_CHECK(controller.stepOnce());
    }
    const auto recStopResp = controller.handleClientMessageJson(R"({
        "type": "stop_recording",
        "requestId": 106
    })");
    TEST_CHECK(recStopResp.accepted);
    TEST_CHECK(controller.recordedCommandCount() == 1);

    const human_sim::JsonValue snapRun1 = controller.buildSnapshotJsonValue();
    const double handDistRun1 =
        snapRun1.find("fullBodyStand")->find("rightHandDistanceMeters")->asNumber();

    // Replay the recorded session from t = 0 for the exact same total steps (120 steps)
    const auto replayResp = controller.handleClientMessageJson(R"({
        "type": "replay_recording",
        "requestId": 107
    })");
    TEST_CHECK(replayResp.accepted);
    for (int i = 0; i < 120; ++i) {
        TEST_CHECK(controller.stepOnce());
    }
    const human_sim::JsonValue snapRun2 = controller.buildSnapshotJsonValue();
    const double handDistRun2 =
        snapRun2.find("fullBodyStand")->find("rightHandDistanceMeters")->asNumber();

    const auto perf = controller.performanceStats();
    std::cout << "[info] Phase 9 replay determinism diff=" << std::abs(handDistRun1 - handDistRun2)
              << " m, avgStep=" << perf.averageStepMicroseconds
              << " us, maxStep=" << perf.maxStepMicroseconds << " us\n";

    TEST_CHECK(nearlyEqual(handDistRun1, handDistRun2, 1e-12));
    TEST_CHECK(perf.measuredSteps == 120);
    TEST_CHECK(perf.averageStepMicroseconds > 0.0 && std::isfinite(perf.averageStepMicroseconds));
}

void testPhasesAToICognitiveAgentAndFinalScenario() {
    SimulatorConfig config = loadProjectConfig();
    human_sim::SimulationController controller(config, silentLogger());

    for (int i = 0; i < 30; ++i) {
        TEST_CHECK(controller.stepOnce());
    }

    // ---- Phase A & Phase H: Same Target, different Task Conditions -> different Strategy Candidates ----
    {
        // Calm, energy-saving task -> selects WalkDirectAndReach
        (void)controller.handleClientMessageJson(R"({
            "type": "set_task",
            "requestId": 201,
            "goal": {
                "action": "grasp",
                "effector": "right_hand",
                "targetId": 100,
                "position": { "x": 1.80, "y": 0.25, "z": 1.18 }
            },
            "conditions": {
                "urgency": 0.1,
                "safetyPriority": 0.9,
                "energyPriority": 0.9,
                "allowRunning": true
            }
        })");
        TEST_CHECK(controller.stepOnce());
        const auto calmStrategy = controller.strategyPlanner().activeStrategy().kind;
        TEST_CHECK(calmStrategy == human_sim::agent::StrategyKind::WalkDirectAndReach);

        // Urgent task (urgency = 1.0, low energy priority) -> selects RunDirectAndReach
        controller.reset();
        for (int i = 0; i < 20; ++i) {
            TEST_CHECK(controller.stepOnce());
        }
        (void)controller.handleClientMessageJson(R"({
            "type": "set_task",
            "requestId": 202,
            "goal": {
                "action": "grasp",
                "effector": "right_hand",
                "targetId": 100,
                "position": { "x": 1.80, "y": 0.25, "z": 1.18 }
            },
            "conditions": {
                "urgency": 1.0,
                "safetyPriority": 0.2,
                "energyPriority": 0.0,
                "allowRunning": true
            }
        })");
        TEST_CHECK(controller.stepOnce());
        const auto urgentStrategy = controller.strategyPlanner().activeStrategy().kind;
        TEST_CHECK(urgentStrategy == human_sim::agent::StrategyKind::RunDirectAndReach);
    }

    // ---- Phase B: Perception FOV & Occlusion -> uncertainty grows when target is occluded ----
    {
        controller.reset();
        (void)controller.handleClientMessageJson(R"({
            "type": "set_reach_target",
            "requestId": 203,
            "target": { "x": 2.0, "y": 0.0, "z": 1.2 }
        })");
        TEST_CHECK(controller.stepOnce());
        TEST_CHECK(controller.worldModel().latestPerception().targetVisible);
        const double visibleUncertainty =
            controller.worldModel().targetEstimate().positionUncertaintyMeters;

        // Place a tall wall obstacle directly occluding the line of sight from both eyes
        human_sim::agent::EnvironmentObstacle wall{};
        wall.obstacleId = 99;
        wall.positionMeters = Vec3{0.80, 0.0, 1.35};
        wall.halfExtentsMeters = Vec3{0.15, 0.50, 0.60};
        controller.addOrUpdateObstacle(wall);
        for (int i = 0; i < 60; ++i) {
            TEST_CHECK(controller.stepOnce());
        }
        TEST_CHECK(!controller.worldModel().latestPerception().targetVisible);
        TEST_CHECK(controller.worldModel().latestPerception().targetOccludedByObstacle);
        TEST_CHECK(controller.worldModel().targetEstimate().positionUncertaintyMeters >
                   visibleUncertainty + 0.05);
    }

    // ---- Phase C: Moving Target velocity estimation & Intercept Point prediction ----
    {
        controller.reset();
        (void)controller.handleClientMessageJson(R"({
            "type": "set_task",
            "requestId": 204,
            "goal": {
                "action": "grasp",
                "effector": "right_hand",
                "targetId": 100,
                "position": { "x": 0.50, "y": 0.10, "z": 1.15 },
                "velocity": { "x": 0.0, "y": 0.12, "z": 0.0 }
            },
            "conditions": { "urgency": 0.6, "safetyPriority": 0.8 }
        })");
        for (int i = 0; i < 20; ++i) {
            TEST_CHECK(controller.stepOnce());
        }
        const auto est = controller.worldModel().targetEstimate();
        const auto strat = controller.strategyPlanner().activeStrategy();
        // Estimated velocity Y must match ~ +0.12 m/s and predicted intercept Y must lead current target Y
        TEST_CHECK(nearlyEqual(est.estimatedVelocityMetersPerSecond.y, 0.12, 0.02));
        TEST_CHECK(strat.interceptPointWorldMeters.y > est.estimatedPositionMeters.y + 0.02);
    }

    // ---- Phase D, E & F: Static/Moving Obstacle Avoidance & Whole-Body Swept Volume ----
    {
        controller.reset();
        // Narrow passage where pelvis clears (distance 0.22 m > 0.16 m) but full arm span (0.30 m) would touch
        human_sim::agent::EnvironmentObstacle sidePillar{};
        sidePillar.obstacleId = 5;
        sidePillar.positionMeters = Vec3{0.70, 0.36, 0.50};
        sidePillar.halfExtentsMeters = Vec3{0.15, 0.14, 0.50};
        controller.addOrUpdateObstacle(sidePillar);
        (void)controller.handleClientMessageJson(R"({
            "type": "set_reach_target",
            "requestId": 205,
            "target": { "x": 1.60, "y": 0.0, "z": 1.20 }
        })");
        for (int i = 0; i < 15; ++i) {
            TEST_CHECK(controller.stepOnce());
        }
        double pelvisClear = 0.0, armClear = 0.0, colRisk = 0.0;
        human_sim::agent::StrategyAndMotionPlanner::evaluateWholeBodyPathCollision(
            controller.worldModel(),
            Vec3{0.0, 0.0, 0.0},
            Vec3{1.10, 0.0, 0.0},
            2.0,
            pelvisClear,
            armClear,
            colRisk);
        // Pelvis clears (>= 0), but arm clearance is negative (< 0) -> detected by whole-body collision check!
        TEST_CHECK(pelvisClear >= 0.0);
        TEST_CHECK(armClear < 0.0);
    }

    // ---- Phase G, H, I & Final Scenario: Moving target + obstacle between agent and target + recovery ----
    {
        const auto finalResp = controller.handleClientMessageJson(R"({
            "type": "setup_final_scenario",
            "requestId": 206
        })");
        TEST_CHECK(finalResp.accepted);

        for (int i = 0; i < 30; ++i) {
            TEST_CHECK(controller.stepOnce());
        }
        // With an obstacle on the direct path, the planner selects a detour strategy (DetourLeft or DetourRight)
        const auto chosenKind = controller.strategyPlanner().activeStrategy().kind;
        TEST_CHECK(
            chosenKind == human_sim::agent::StrategyKind::DetourLeftAndReach ||
            chosenKind == human_sim::agent::StrategyKind::DetourRightAndReach);

        // Simulate recovery from an unexpected execution disturbance (Phase I)
        controller.triggerExecutionFailureAndRecover("SimulatedTargetSlip");
        TEST_CHECK(controller.strategyPlanner().recoveryCount() >= 1);

        // Run the full Final Scenario to completion (up to 20 seconds at 120 Hz)
        const int maxFinalSteps = static_cast<int>(20.0 / kFixedStepSeconds);
        for (int i = 0; i < maxFinalSteps; ++i) {
            TEST_CHECK(controller.stepOnce());
            if (controller.reachState() == human_sim::ReachState::Holding) {
                break;
            }
        }

        const human_sim::JsonValue snap = controller.buildSnapshotJsonValue();
        const human_sim::JsonValue* fb = snap.find("fullBodyStand");
        const double finalHandDist = fb->find("rightHandDistanceMeters")->asNumber();
        const bool comInside = fb->find("isComInsideSupport")->asBool();

        std::cout << "[info] Final Scenario (Moving Target + Obstacle + Recovery): reachState="
                  << human_sim::reachStateToString(controller.reachState())
                  << ", strategy="
                  << human_sim::agent::strategyKindToString(
                         controller.strategyPlanner().activeStrategy().kind)
                  << ", replans=" << controller.strategyPlanner().replanCount()
                  << ", recoveries=" << controller.strategyPlanner().recoveryCount()
                  << ", finalHandDist=" << finalHandDist << " m\n";

        TEST_CHECK(!controller.hasNumericalError());
        TEST_CHECK(controller.reachState() == human_sim::ReachState::Holding);
        TEST_CHECK(finalHandDist < 0.025);
        TEST_CHECK(comInside);
    }

    // ---- Rear Target Turn-in-Place + Forward Walk + Reach test ----
    {
        controller.reset();
        for (int i = 0; i < 30; ++i) {
            TEST_CHECK(controller.stepOnce());
        }
        // Place target behind the character at X = -1.50 m, Y = -0.30 m, Z = 1.15 m
        (void)controller.setReachTarget(207, -1.50, -0.30, 1.15);

        // Simulate up to 20 seconds at 120 Hz
        const int maxRearSteps = static_cast<int>(20.0 / kFixedStepSeconds);
        for (int i = 0; i < maxRearSteps; ++i) {
            TEST_CHECK(controller.stepOnce());
            if (controller.reachState() == human_sim::ReachState::Holding) {
                break;
            }
        }
        const human_sim::JsonValue snapRear = controller.buildSnapshotJsonValue();
        const human_sim::JsonValue* fbRear = snapRear.find("fullBodyStand");
        const double rearPelvisYawDeg = fbRear->find("pelvisYawWorldDegrees")->asNumber();
        const double rearHandDist = fbRear->find("rightHandDistanceMeters")->asNumber();
        std::cout << "[info] Rear target (-1.50, -0.30, 1.15): pelvisYaw=" << rearPelvisYawDeg
                  << " deg, reachState=" << human_sim::reachStateToString(controller.reachState())
                  << ", handDist=" << rearHandDist << " m\n";

        TEST_CHECK(!controller.hasNumericalError());
        // Character must have turned around (> 120 degrees yaw magnitude) to face the rear target!
        TEST_CHECK(std::abs(rearPelvisYawDeg) > 120.0);
        TEST_CHECK(controller.reachState() == human_sim::ReachState::Holding);
        TEST_CHECK(rearHandDist < 0.025);

        // Now test switching from a visible front target to a dead-center 180-deg rear target
        // WITHOUT calling reset() (verifying WorldModel clears the old front target and eyes/head turn!)
        controller.reset();
        for (int i = 0; i < 20; ++i) {
            TEST_CHECK(controller.stepOnce());
        }
        (void)controller.setReachTarget(2071, 0.50, 0.15, 1.18);
        for (int i = 0; i < 24; ++i) {
            TEST_CHECK(controller.stepOnce());
        }
        TEST_CHECK(controller.worldModel().targetEstimate().hasEstimate);
        // Switch directly to a dead-center 180-deg rear target (-1.50, 0.00, 1.15) without reset()
        (void)controller.setReachTarget(2072, -1.50, 0.00, 1.15);
        for (int i = 0; i < 6; ++i) { // t = 0.05 s
            TEST_CHECK(controller.stepOnce());
        }
        const double lEye005 = controller.fullBodyStand().leftEyeYawInHeadRadians();
        const double rEye005 = controller.fullBodyStand().rightEyeYawInHeadRadians();
        TEST_CHECK(std::abs(lEye005) > 0.35);
        TEST_CHECK(std::abs(rEye005) > 0.35);
        TEST_CHECK(lEye005 * rEye005 > 0.0); // Conjugate saccade in the same direction!
        for (int i = 0; i < 30; ++i) { // t = 0.30 s
            TEST_CHECK(controller.stepOnce());
        }
        TEST_CHECK(std::abs(controller.fullBodyStand().headYawWorldRadians()) > 0.50);

        // Also test switching to a CLOSE rear target (-0.50, 0.00, 1.15) (within 0.71 m Euclidean
        // distance of shoulder, but 180 deg behind the character): must turn around and grasp!
        (void)controller.setReachTarget(2073, -0.50, 0.00, 1.15);
        double maxTurnPrepMag = 0.0;
        double maxTurnLeftElbowFlexDeg = 0.0;
        for (int i = 0; i < maxRearSteps; ++i) {
            TEST_CHECK(controller.stepOnce());
            maxTurnPrepMag = std::max(
                maxTurnPrepMag, std::abs(controller.fullBodyStand().turnArmPrepSigned()));
            Vec3 uL{}, lL{};
            for (const auto& seg : controller.bodyPose().segments) {
                if (seg.name == "UpperArmLeft") uL = seg.axes[2];
                if (seg.name == "LowerArmLeft") lL = seg.axes[2];
            }
            const double elFlexDeg =
                std::acos(std::clamp(human_sim::math::dot(uL, lL), -1.0, 1.0)) * (180.0 / human_sim::math::kPi);
            maxTurnLeftElbowFlexDeg = std::max(maxTurnLeftElbowFlexDeg, elFlexDeg);
            if (controller.reachState() == human_sim::ReachState::Holding) {
                break;
            }
        }
        std::cout << "[info] Turn-around arm prep: maxTurnPrepMag=" << maxTurnPrepMag
                  << ", maxLeftElbowFlex=" << maxTurnLeftElbowFlexDeg << " deg\n";
        TEST_CHECK(maxTurnPrepMag >= 0.45);
        TEST_CHECK(maxTurnLeftElbowFlexDeg >= 32.0);
        TEST_CHECK(controller.reachState() == human_sim::ReachState::Holding);
        TEST_CHECK(controller.fullBodyStand().rightHandDistanceToTargetMeters() < 0.025);
    }

    // ---- Low Knee-Height Target: Walk -> Stop -> Crouch (bend knees/hips/trunk & arms) -> Stand-Up Arm Prep ----
    {
        controller.reset();
        for (int i = 0; i < 30; ++i) {
            TEST_CHECK(controller.stepOnce());
        }
        // Place target at knee height: X = 1.35 m, Y = 0.25 m, Z = 0.45 m
        (void)controller.setReachTarget(208, 1.35, 0.25, 0.45);

        double maxCrouchLeftElbowFlexDeg = 0.0;
        bool sawPreExtendedDuringFinalStep = false;
        const int maxLowSteps = static_cast<int>(18.0 / kFixedStepSeconds);
        for (int i = 0; i < maxLowSteps; ++i) {
            TEST_CHECK(controller.stepOnce());
            const auto& fb = controller.fullBodyStand();
            const double cd = fb.crouchDepthMeters();
            if (fb.isStepping() && fb.pelvisDistanceToStandingTargetMeters() < 0.35) {
                const Vec3 sh = fb.rightShoulderPositionWorld();
                const Vec3 tip = fb.rightHandTipPositionWorld();
                const Vec3 toTarg = human_sim::math::tryNormalize(Vec3{1.35, 0.25, 0.45} - sh).value_or(Vec3{1.0, 0.0, 0.0});
                if (human_sim::math::dot(tip - sh, toTarg) > 0.38) {
                    sawPreExtendedDuringFinalStep = true;
                }
            }
            if (cd > 0.02) {
                Vec3 uL{}, lL{};
                for (const auto& seg : controller.bodyPose().segments) {
                    if (seg.name == "UpperArmLeft") uL = seg.axes[2];
                    if (seg.name == "LowerArmLeft") lL = seg.axes[2];
                }
                const double lFlexDeg =
                    std::acos(std::clamp(human_sim::math::dot(uL, lL), -1.0, 1.0)) * (180.0 / human_sim::math::kPi);
                maxCrouchLeftElbowFlexDeg = std::max(maxCrouchLeftElbowFlexDeg, lFlexDeg);
            }
            if (controller.reachState() == human_sim::ReachState::Holding) {
                break;
            }
        }
        const human_sim::JsonValue snapLow = controller.buildSnapshotJsonValue();
        const human_sim::JsonValue* fbLow = snapLow.find("fullBodyStand");
        const double crouchDepth = fbLow->find("crouchDepthMeters")->asNumber();
        const double lowHandDist = fbLow->find("rightHandDistanceMeters")->asNumber();
        const double lowComZ = fbLow->find("centerOfMass")->asArray()[2].asNumber();

        std::cout << "[info] Low knee-height target (1.35, 0.25, 0.45): crouchDepth=" << crouchDepth
                  << " m, comZ=" << lowComZ
                  << " m, crouchLeftElbowFlex=" << maxCrouchLeftElbowFlexDeg
                  << " deg, preExtended=" << (sawPreExtendedDuringFinalStep ? "true" : "false")
                  << ", reachState=" << human_sim::reachStateToString(controller.reachState())
                  << ", handDist=" << lowHandDist << " m\n";

        TEST_CHECK(!controller.hasNumericalError());
        TEST_CHECK(crouchDepth > 0.15);
        TEST_CHECK(lowComZ < 0.80);
        TEST_CHECK(maxCrouchLeftElbowFlexDeg >= 45.0);
        TEST_CHECK(sawPreExtendedDuringFinalStep);
        TEST_CHECK(controller.reachState() == human_sim::ReachState::Holding);
        TEST_CHECK(lowHandDist < 0.025);

        // Now command a standing target from this deep crouch WITHOUT resetting to verify
        // Squat-to-Stand anticipatory arm thrust (standUpImpulseEnvelope & backward elbow drive)!
        (void)controller.setReachTarget(2081, 2.15, 0.20, 1.32);
        double maxStandUpEnv = 0.0;
        double maxStandUpElbowBackMeters = 0.0;
        for (int i = 0; i < 180; ++i) { // First 1.5 s during stand-up transition
            TEST_CHECK(controller.stepOnce());
            maxStandUpEnv = std::max(maxStandUpEnv, controller.fullBodyStand().standUpImpulseEnvelope());
            const double yaw = controller.fullBodyStand().pelvisYawWorldRadians();
            const Vec3 fwd{std::cos(yaw), std::sin(yaw), 0.0};
            Vec3 shL{}, elL{};
            for (const auto& jnt : controller.bodyPose().joints) {
                if (jnt.name == "ShoulderLeft") shL = jnt.position;
                if (jnt.name == "ElbowLeft") elL = jnt.position;
            }
            maxStandUpElbowBackMeters = std::max(
                maxStandUpElbowBackMeters, -human_sim::math::dot(elL - shL, fwd));
        }
        std::cout << "[info] Stand-up from crouch arm prep: maxStandUpEnv=" << maxStandUpEnv
                  << ", maxStandUpElbowBack=" << maxStandUpElbowBackMeters << " m\n";
        TEST_CHECK(maxStandUpEnv >= 0.50);
        TEST_CHECK(maxStandUpElbowBackMeters >= 0.06);

        // Also verify nearby low target (0.48, 0.22, 0.55): simultaneous anticipatory squat-and-reach
        // without walking and without ever pulling the hand backward before touching!
        controller.reset();
        for (int i = 0; i < 24; ++i) {
            TEST_CHECK(controller.stepOnce());
        }
        (void)controller.setReachTarget(2082, 0.48, 0.22, 0.55);
        bool sawSimultaneousSquatAndReach = false;
        double minCtrlTargetDist = 1e9;
        double maxBackwardRetractMeters = 0.0;
        const Vec3 nearLowGoal{0.48, 0.22, 0.55};
        for (int i = 0; i < 180; ++i) {
            TEST_CHECK(controller.stepOnce());
            const auto& fb = controller.fullBodyStand();
            if (fb.targetElapsedSeconds() >= 0.26) {
                const double ctrlDist = human_sim::math::length(nearLowGoal - fb.handControlTargetWorld());
                if (ctrlDist < minCtrlTargetDist) {
                    minCtrlTargetDist = ctrlDist;
                } else {
                    maxBackwardRetractMeters = std::max(maxBackwardRetractMeters, ctrlDist - minCtrlTargetDist);
                }
                if (fb.crouchDepthMeters() > 0.03 && fb.crouchDepthMeters() < 0.18 &&
                    fb.rightHandDistanceToTargetMeters() < 0.45) {
                    sawSimultaneousSquatAndReach = true;
                }
            }
            if (controller.reachState() == human_sim::ReachState::Holding) {
                break;
            }
        }
        std::cout << "[info] Nearby low target simultaneous squat-and-reach: time="
                  << controller.fullBodyStand().targetElapsedSeconds()
                  << " s, maxRetract=" << maxBackwardRetractMeters
                  << " m, simultaneous=" << (sawSimultaneousSquatAndReach ? "true" : "false") << "\n";
        TEST_CHECK(controller.reachState() == human_sim::ReachState::Holding);
        TEST_CHECK(controller.fullBodyStand().targetElapsedSeconds() < 1.65);
        TEST_CHECK(sawSimultaneousSquatAndReach);
        TEST_CHECK(maxBackwardRetractMeters < 0.015);
    }
}

void testPhaseJIndividualHumanProfilesAndCapabilities() {
    using namespace human_sim;
    using namespace human_sim::agent;

    const SimulatorConfig cfg = loadProjectConfig();
    SimulationController controller(cfg, silentLogger());

    // ---- 0. Validation & Invalid Profile Rejection Tests (Section 18) ----
    {
        std::string err;
        HumanProfile badMass = makeAverageSymmetricProfile(cfg);
        badMass.morphology.segment(BodyPartId::Pelvis).massKg = -5.0;
        TEST_CHECK(!validateHumanProfile(badMass, err));
        TEST_CHECK(!controller.applyCustomHumanProfile(badMass, err));

        HumanProfile badLen = makeAverageSymmetricProfile(cfg);
        badLen.morphology.segment(BodyPartId::RightUpperArm).lengthMeters = 0.0;
        TEST_CHECK(!validateHumanProfile(badLen, err));

        HumanProfile badInertia = makeAverageSymmetricProfile(cfg);
        badInertia.morphology.segment(BodyPartId::Head).inertiaSource = InertiaSource::ExplicitTensor;
        badInertia.morphology.segment(BodyPartId::Head).explicitInertiaTensorKgM2 =
            math::Mat3::diagonal(math::Vec3{0.0, 1.0, 1.0});
        TEST_CHECK(!validateHumanProfile(badInertia, err));

        HumanProfile badLimits = makeAverageSymmetricProfile(cfg);
        badLimits.mobility.joint(JointId::KneeRight).flexionExtension.minAngleRadians = 1.5;
        badLimits.mobility.joint(JointId::KneeRight).flexionExtension.maxAngleRadians = 0.5;
        TEST_CHECK(!validateHumanProfile(badLimits, err));

        HumanProfile badTorque = makeAverageSymmetricProfile(cfg);
        badTorque.strength.joint(JointId::ShoulderRight).flexionExtension.positiveMaxTorqueNm = -10.0;
        TEST_CHECK(!validateHumanProfile(badTorque, err));

        HumanProfile badCurve = makeAverageSymmetricProfile(cfg);
        badCurve.strength.joint(JointId::ElbowRight).flexionExtension.angleStrengthCurve.points = {
            {0.5, 1.0}, {-0.5, 0.8}}; // Non-monotonic x
        TEST_CHECK(!validateHumanProfile(badCurve, err));

        // Duplicate BodyPartId via WebSocket JSON command
        const auto dupResp = controller.handleClientMessageJson(
            R"({"type":"set_profile","requestId":901,"preset":"AverageSymmetric","segments":[{"id":"RightHand","massKg":0.6},{"id":"RightHand","massKg":0.7}]})");
        TEST_CHECK(!dupResp.accepted);
    }

    // ---- Test 1: AverageSymmetric Baseline Equivalence ----
    {
        std::string err;
        TEST_CHECK(controller.applyHumanProfilePreset("AverageSymmetric", err));
        const auto& prof = controller.humanProfile();
        const auto& cap = controller.capabilityFeedback();
        TEST_CHECK(nearlyEqual(prof.morphology.totalMassKg(), 70.8, 1e-4));
        TEST_CHECK(nearlyEqual(prof.morphology.leftArmLengthMeters(), 0.74, 1e-6));
        TEST_CHECK(nearlyEqual(prof.morphology.rightArmLengthMeters(), 0.74, 1e-6));
        TEST_CHECK(nearlyEqual(prof.morphology.leftLegLengthMeters(), 0.90, 1e-6));
        TEST_CHECK(nearlyEqual(prof.morphology.rightLegLengthMeters(), 0.90, 1e-6));
        TEST_CHECK(nearlyEqual(cap.leftArmReachCapability, 1.0, 0.02));
        TEST_CHECK(nearlyEqual(cap.rightArmReachCapability, 1.0, 0.02));
        TEST_CHECK(nearlyEqual(cap.leftSingleLegSupportCapacity, 1.0, 0.02));
        TEST_CHECK(nearlyEqual(cap.rightSingleLegSupportCapacity, 1.0, 0.02));
    }

    // ---- Test 2: StrongSymmetric vs WeakSymmetric (Reach Time, Torque Saturation & Push Recovery) ----
    {
        auto measureReachAndPush = [&](std::string_view preset,
                                       double& outReachTimeSec,
                                       double& outMaxSaturation,
                                       double& outPeakPushComY) {
            std::string err;
            TEST_CHECK(controller.applyHumanProfilePreset(preset, err));
            for (int i = 0; i < 24; ++i) {
                TEST_CHECK(controller.stepOnce());
            }
            (void)controller.setReachTarget(910, 0.50, 0.22, 1.16);
            outMaxSaturation = 0.0;
            outReachTimeSec = 10.0;
            for (int i = 0; i < 600; ++i) {
                TEST_CHECK(controller.stepOnce());
                outMaxSaturation = std::max(
                    outMaxSaturation, controller.capabilityFeedback().maxJointSaturationRatio);
                if (controller.reachState() == ReachState::Holding) {
                    outReachTimeSec = controller.simulationTimeSeconds();
                    break;
                }
            }

            // Now test lateral push recovery
            TEST_CHECK(controller.applyHumanProfilePreset(preset, err));
            for (int i = 0; i < 24; ++i) {
                TEST_CHECK(controller.stepOnce());
            }
            (void)controller.handleClientMessageJson(
                R"({"type":"apply_lateral_push","requestId":911,"directionY":1.0})");
            outPeakPushComY = 0.0;
            for (int i = 0; i < 240; ++i) {
                TEST_CHECK(controller.stepOnce());
                outPeakPushComY = std::max(
                    outPeakPushComY,
                    std::abs(controller.fullBodyStand().centerOfMass().positionMeters.y));
                outMaxSaturation = std::max(
                    outMaxSaturation, controller.capabilityFeedback().maxJointSaturationRatio);
            }
        };

        double strongReachSec = 0.0, strongSat = 0.0, strongPushY = 0.0;
        double weakReachSec = 0.0, weakSat = 0.0, weakPushY = 0.0;
        measureReachAndPush("StrongSymmetric", strongReachSec, strongSat, strongPushY);
        measureReachAndPush("WeakSymmetric", weakReachSec, weakSat, weakPushY);

        std::cout << "[info] Phase J Test 2 (Strong vs Weak): "
                  << "Strong(reach=" << strongReachSec << "s, maxSat=" << strongSat
                  << ", peakPushY=" << strongPushY << "m) vs "
                  << "Weak(reach=" << weakReachSec << "s, maxSat=" << weakSat
                  << ", peakPushY=" << weakPushY << "m)\n";

        TEST_CHECK(strongReachSec < weakReachSec);
        TEST_CHECK(strongSat < weakSat);
        TEST_CHECK(weakSat > 0.90);
        TEST_CHECK(strongPushY < weakPushY);

        // Also verify GeometricallyReachableButStrengthLimited on WeakSymmetric near max extension
        std::string err;
        TEST_CHECK(controller.applyHumanProfilePreset("WeakSymmetric", err));
        const math::Vec3 shoulder = controller.fullBodyStand().rightShoulderPositionWorld();
        const math::Vec3 nearLimitTarget = shoulder + math::Vec3{0.68, 0.0, 0.0};
        const ReachabilityClass weakClass =
            controller.fullBodyStand().evaluateTargetReachability(nearLimitTarget, false);
        TEST_CHECK(weakClass == ReachabilityClass::GeometricallyReachableButStrengthLimited);
    }

    // ---- Test 3: SmallSymmetric vs LargeSymmetric (Morphology, Reach, Step Length & Swept Volume) ----
    {
        std::string err;
        TEST_CHECK(controller.applyHumanProfilePreset("SmallSymmetric", err));
        const HumanProfile smallProf = controller.humanProfile();
        const PhysicalCapabilityFeedback smallCap = controller.capabilityFeedback();
        const double smallComZ = controller.fullBodyStand().centerOfMass().positionMeters.z;

        TEST_CHECK(controller.applyHumanProfilePreset("LargeSymmetric", err));
        const HumanProfile largeProf = controller.humanProfile();
        const PhysicalCapabilityFeedback largeCap = controller.capabilityFeedback();
        const double largeComZ = controller.fullBodyStand().centerOfMass().positionMeters.z;

        std::cout << "[info] Phase J Test 3 (Small vs Large): "
                  << "Small(H=" << smallProf.morphology.totalHeightMeters()
                  << "m, M=" << smallProf.morphology.totalMassKg()
                  << "kg, comZ=" << smallComZ
                  << "m, maxReach=" << smallCap.rightArmMaxReachMeters
                  << "m, maxStep=" << smallCap.maxFeasibleStepLengthMeters << "m) vs "
                  << "Large(H=" << largeProf.morphology.totalHeightMeters()
                  << "m, M=" << largeProf.morphology.totalMassKg()
                  << "kg, comZ=" << largeComZ
                  << "m, maxReach=" << largeCap.rightArmMaxReachMeters
                  << "m, maxStep=" << largeCap.maxFeasibleStepLengthMeters << "m)\n";

        TEST_CHECK(smallProf.morphology.totalHeightMeters() < largeProf.morphology.totalHeightMeters());
        TEST_CHECK(smallProf.morphology.totalMassKg() < largeProf.morphology.totalMassKg());
        TEST_CHECK(smallComZ < largeComZ);
        TEST_CHECK(smallCap.rightArmMaxReachMeters < largeCap.rightArmMaxReachMeters);
        TEST_CHECK(smallCap.maxFeasibleStepLengthMeters < largeCap.maxFeasibleStepLengthMeters);
        TEST_CHECK(
            smallProf.morphology.fullBodySpanRadiusMeters(1.0) <
            largeProf.morphology.fullBodySpanRadiusMeters(1.0));
    }

    // ---- Test 4: RightArmStrong (Asymmetric Arm Strength & Effector Selection vs PreferredHand) ----
    {
        std::string err;
        TEST_CHECK(controller.applyHumanProfilePreset("RightArmStrong", err));
        const auto& cap = controller.capabilityFeedback();
        TEST_CHECK(cap.rightArmReachCapability > cap.leftArmReachCapability * 1.35);

        // Give a BothHands grasp task where preferredHand is "left" (soft preference),
        // and verify the planner still chooses RightHand because RightArmStrong has much higher capability!
        TaskSpecification task{};
        task.active = true;
        task.requestId = 940;
        task.goal.action = TaskAction::Grasp;
        task.goal.effector = EffectorType::EitherHand;
        task.goal.initialTargetPositionMeters = math::Vec3{0.52, 0.0, 1.18};
        task.conditions.preferredHand = "left";
        task.conditions.urgency = 0.8;
        controller.setTaskSpecification(task);
        for (int i = 0; i < 15; ++i) {
            TEST_CHECK(controller.stepOnce());
        }
        const auto& strat = controller.strategyPlanner().activeStrategy();
        std::cout << "[info] Phase J Test 4 (RightArmStrong): leftCap=" << cap.leftArmReachCapability
                  << ", rightCap=" << cap.rightArmReachCapability
                  << ", chosenEffector="
                  << (strat.chosenEffector == EffectorType::RightHand ? "RightHand" : "LeftHand")
                  << "\n";
        TEST_CHECK(strat.chosenEffector == EffectorType::RightHand);
    }

    // ---- Test 5: RightArmLong (Asymmetric Arm Length -> StandAndReach vs Step Required) ----
    {
        std::string err;
        // Target at (0.76, 0.18, 1.17) is ~0.76 m in front of right shoulder:
        // Beyond AverageSymmetric max reach (~0.710 m), but inside RightArmLong max reach (~0.858 m)!
        TEST_CHECK(controller.applyHumanProfilePreset("AverageSymmetric", err));
        const double avgRightArmLen = controller.humanProfile().morphology.rightArmLengthMeters();
        const double avgLeftArmLen = controller.humanProfile().morphology.leftArmLengthMeters();
        TEST_CHECK(nearlyEqual(avgRightArmLen, avgLeftArmLen, 1e-6));

        TaskSpecification task{};
        task.active = true;
        task.requestId = 950;
        task.goal.action = TaskAction::Grasp;
        task.goal.effector = EffectorType::RightHand;
        task.goal.initialTargetPositionMeters = math::Vec3{0.76, 0.18, 1.17};
        controller.setTaskSpecification(task);
        for (int i = 0; i < 15; ++i) {
            TEST_CHECK(controller.stepOnce());
        }
        const StrategyKind avgStrat = controller.strategyPlanner().activeStrategy().kind;

        TEST_CHECK(controller.applyHumanProfilePreset("RightArmLong", err));
        const double longRightArmLen = controller.humanProfile().morphology.rightArmLengthMeters();
        const double longLeftArmLen = controller.humanProfile().morphology.leftArmLengthMeters();
        TEST_CHECK(longRightArmLen > longLeftArmLen * 1.18);

        controller.setTaskSpecification(task);
        for (int i = 0; i < 15; ++i) {
            TEST_CHECK(controller.stepOnce());
        }
        const StrategyKind longStrat = controller.strategyPlanner().activeStrategy().kind;

        std::cout << "[info] Phase J Test 5 (RightArmLong vs Average at dist ~0.76m): "
                  << "Average(armLen=" << avgRightArmLen
                  << "m -> strategy=" << strategyKindToString(avgStrat) << ") vs "
                  << "RightArmLong(armLen=" << longRightArmLen
                  << "m -> strategy=" << strategyKindToString(longStrat) << ")\n";

        TEST_CHECK(avgStrat != StrategyKind::StandAndReach);
        TEST_CHECK(longStrat == StrategyKind::StandAndReach);
    }

    // ---- Test 6: LeftLegWeak (Asymmetric Leg Strength -> Support Capacity & Stance Foot Preference) ----
    {
        std::string err;
        TEST_CHECK(controller.applyHumanProfilePreset("LeftLegWeak", err));
        const auto& cap = controller.capabilityFeedback();
        TEST_CHECK(cap.leftSingleLegSupportCapacity < 0.45);
        TEST_CHECK(nearlyEqual(cap.rightSingleLegSupportCapacity, 1.0, 0.02));
        TEST_CHECK(cap.rightStancePreference > 0.70);

        // Start walking forward to (1.45, 0.0, 0.0) and verify that on the first step from rest,
        // the character uses its strong Right Leg as stance support (swinging the left foot first: swingRightFoot == false)
        controller.fullBodyStandMutable().startWalkToStandingTarget(math::Vec3{1.45, 0.0, 0.0});
        bool observedFirstStep = false;
        bool firstStepSwungRight = true;
        for (int i = 0; i < 60; ++i) {
            TEST_CHECK(controller.stepOnce());
            if (controller.fullBodyStand().isStepping()) {
                observedFirstStep = true;
                firstStepSwungRight = controller.fullBodyStand().isSwingRightFoot();
                break;
            }
        }
        std::cout << "[info] Phase J Test 6 (LeftLegWeak): leftSupport="
                  << cap.leftSingleLegSupportCapacity
                  << ", rightSupport=" << cap.rightSingleLegSupportCapacity
                  << ", rightStancePref=" << cap.rightStancePreference
                  << ", safeWalkSpeed=" << cap.estimatedSafeWalkSpeedMps
                  << " m/s, firstStepSwungRight=" << (firstStepSwungRight ? "true" : "false")
                  << "\n";
        TEST_CHECK(observedFirstStep);
        TEST_CHECK(!firstStepSwungRight); // Right leg stays in stance, Left foot swings!
    }

    // ---- Test 7: AsymmetricCombined Full Scenario Execution & 9-Preset Summary Table ----
    {
        std::cout << "\n[info] === Phase J 9-Profile Capability Summary ===\n";
        for (std::string_view presetName : availableProfilePresetNames()) {
            std::string err;
            TEST_CHECK(controller.applyHumanProfilePreset(presetName, err));
            const auto& p = controller.humanProfile();
            const auto& c = controller.capabilityFeedback();
            std::cout << "  - " << presetName
                      << ": H=" << p.morphology.totalHeightMeters() << "m"
                      << ", M=" << p.morphology.totalMassKg() << "kg"
                      << ", ArmL/R=" << p.morphology.leftArmLengthMeters() << "/"
                      << p.morphology.rightArmLengthMeters() << "m"
                      << ", ArmCapL/R=" << c.leftArmReachCapability << "/"
                      << c.rightArmReachCapability
                      << ", LegCapL/R=" << c.leftSingleLegSupportCapacity << "/"
                      << c.rightSingleLegSupportCapacity
                      << ", SafeWalk=" << c.estimatedSafeWalkSpeedMps << "m/s"
                      << ", MaxStep=" << c.maxFeasibleStepLengthMeters << "m\n";
        }

        std::string err;
        TEST_CHECK(controller.applyHumanProfilePreset("AsymmetricCombined", err));
        (void)controller.setReachTarget(970, 1.55, 0.25, 1.18);
        const int maxSteps = static_cast<int>(18.0 / (1.0 / 120.0));
        for (int i = 0; i < maxSteps; ++i) {
            TEST_CHECK(controller.stepOnce());
            if (controller.reachState() == ReachState::Holding) {
                break;
            }
        }
        TEST_CHECK(!controller.hasNumericalError());
        TEST_CHECK(controller.reachState() == ReachState::Holding);
        TEST_CHECK(controller.fullBodyStand().rightHandDistanceToTargetMeters() < 0.025);

        // ---- Test 8: ExtremelyImpatient vs AverageSymmetric vs ExtremelyLaidBack ----
        auto runTempoTrial = [&](std::string_view presetName,
                                 double& outStandReachSec,
                                 double& outLocomotionReachSec,
                                 double& outPeakSpeedMps,
                                 bool& outSawRunOrJog) {
            std::string pErr;
            TEST_CHECK(controller.applyHumanProfilePreset(presetName, pErr));
            for (int i = 0; i < 24; ++i) {
                TEST_CHECK(controller.stepOnce());
            }
            (void)controller.setReachTarget(980, 0.50, 0.22, 1.16);
            outStandReachSec = 10.0;
            for (int i = 0; i < 600; ++i) {
                TEST_CHECK(controller.stepOnce());
                if (controller.reachState() == ReachState::Holding) {
                    outStandReachSec = controller.fullBodyStand().targetElapsedSeconds();
                    break;
                }
            }
            TEST_CHECK(controller.reachState() == ReachState::Holding);

            TEST_CHECK(controller.applyHumanProfilePreset(presetName, pErr));
            for (int i = 0; i < 24; ++i) {
                TEST_CHECK(controller.stepOnce());
            }
            (void)controller.setReachTarget(981, 2.60, 0.25, 1.18);
            outLocomotionReachSec = 20.0;
            outPeakSpeedMps = 0.0;
            outSawRunOrJog = false;
            for (int i = 0; i < 1800; ++i) {
                TEST_CHECK(controller.stepOnce());
                const auto& fb = controller.fullBodyStand();
                outPeakSpeedMps = std::max(outPeakSpeedMps, fb.horizontalComSpeedMetersPerSecond());
                if (fb.activeLocomotionGait() == LocomotionGait::Jog ||
                    fb.activeLocomotionGait() == LocomotionGait::Run) {
                    outSawRunOrJog = true;
                }
                if (controller.reachState() == ReachState::Holding) {
                    outLocomotionReachSec = fb.targetElapsedSeconds();
                    break;
                }
            }
            TEST_CHECK(!controller.hasNumericalError());
            TEST_CHECK(controller.reachState() == ReachState::Holding);
        };

        double impStandSec = 0.0, impLocoSec = 0.0, impPeakSpd = 0.0;
        bool impRunJog = false;
        double avgStandSec = 0.0, avgLocoSec = 0.0, avgPeakSpd = 0.0;
        bool avgRunJog = false;
        double laidStandSec = 0.0, laidLocoSec = 0.0, laidPeakSpd = 0.0;
        bool laidRunJog = false;

        runTempoTrial("ExtremelyImpatient", impStandSec, impLocoSec, impPeakSpd, impRunJog);
        runTempoTrial("AverageSymmetric", avgStandSec, avgLocoSec, avgPeakSpd, avgRunJog);
        runTempoTrial("ExtremelyLaidBack", laidStandSec, laidLocoSec, laidPeakSpd, laidRunJog);

        std::cout << "[info] Tempo Presets (StandReach / Loco2.6m / PeakSpeed / RunOrJog): "
                  << "ExtremelyImpatient(" << impStandSec << "s / " << impLocoSec << "s / " << impPeakSpd << "m/s / " << impRunJog << ") vs "
                  << "AverageSymmetric(" << avgStandSec << "s / " << avgLocoSec << "s / " << avgPeakSpd << "m/s / " << avgRunJog << ") vs "
                  << "ExtremelyLaidBack(" << laidStandSec << "s / " << laidLocoSec << "s / " << laidPeakSpd << "m/s / " << laidRunJog << ")\n";

        TEST_CHECK(impStandSec < avgStandSec - 0.15);
        TEST_CHECK(avgStandSec < laidStandSec - 0.50);
        TEST_CHECK(impLocoSec < avgLocoSec - 0.35);
        TEST_CHECK(avgLocoSec < laidLocoSec - 1.20);
        TEST_CHECK(impRunJog);
        TEST_CHECK(!laidRunJog);
        TEST_CHECK(impPeakSpd > 2.60);
        TEST_CHECK(laidPeakSpd < 1.20);
    }
}

void testSequentialTenRandomTargetsAndUnreachableGiveUp() {
    using namespace human_sim;

    const SimulatorConfig cfg = loadProjectConfig();
    SimulationController controller(cfg, silentLogger());

    auto runTenRandomTrials = [&](std::string_view presetName, std::uint32_t initialSeed) {
        std::string err;
        TEST_CHECK(controller.applyHumanProfilePreset(presetName, err));
        for (int i = 0; i < 24; ++i) {
            TEST_CHECK(controller.stepOnce());
        }

        std::uint32_t seed = initialSeed;
        auto rand01 = [&]() noexcept -> double {
            seed += 0x6D2B79F5U;
            std::uint32_t t = (seed ^ (seed >> 15U)) * (1U | seed);
            t = (t + ((t ^ (t >> 7U)) * (61U | t))) ^ t;
            return static_cast<double>(t ^ (t >> 14U)) / 4294967296.0;
        };
        auto round2 = [](double v) noexcept -> double {
            return std::round(v * 100.0) / 100.0;
        };

        int holdingCount = 0;
        int failedCount = 0;
        std::cout << "\n[info] === 10 Sequential Random Targets (" << presetName
                  << ", seed=" << initialSeed << ") ===\n";
        for (int trial = 1; trial <= 10; ++trial) {
            const double tx = round2(-2.2 + rand01() * 4.4);
            const double ty = round2(-2.2 + rand01() * 4.4);
            const double tz = round2(0.20 + rand01() * 1.90);

            const auto startCom = controller.fullBodyStand().centerOfMass().positionMeters;
            TEST_CHECK(controller.setReachTarget(1000 + trial, tx, ty, tz).accepted);

            const int maxTrialSteps = static_cast<int>(46.0 * 120.0);
            int reverseElbowBendTicks = 0;
            int headJitterFlipTicks = 0;
            double prevHeadYawRad = controller.fullBodyStand().headYawWorldRadians();
            double prevHeadDeltaYaw = 0.0;
            double maxCloseRangeEyeErrDeg = 0.0;
            int lostSightNearTargetTicks = 0;
            const math::Vec3 targetPt{tx, ty, tz};
            for (int s = 0; s < maxTrialSteps; ++s) {
                TEST_CHECK(controller.stepOnce());
                const auto& fb = controller.fullBodyStand();
                const double curHeadYawRad = fb.headYawWorldRadians();
                double dHeadYaw = curHeadYawRad - prevHeadYawRad;
                while (dHeadYaw > math::kPi) dHeadYaw -= 2.0 * math::kPi;
                while (dHeadYaw < -math::kPi) dHeadYaw += 2.0 * math::kPi;
                if (std::abs(dHeadYaw) > 0.006 && std::abs(prevHeadDeltaYaw) > 0.006 &&
                    (dHeadYaw * prevHeadDeltaYaw < 0.0)) {
                    ++headJitterFlipTicks;
                }
                prevHeadDeltaYaw = dHeadYaw;
                prevHeadYawRad = curHeadYawRad;
                // Verify gaze stays locked on target when approaching & reaching at close range
                if (fb.targetElapsedSeconds() > 0.85 && fb.pelvisDistanceToStandingTargetMeters() < 0.32) {
                    const math::Vec3 toTargL =
                        math::tryNormalize(targetPt - fb.leftEyeOriginWorld()).value_or(fb.leftEyeDirectionWorld());
                    const math::Vec3 toTargR =
                        math::tryNormalize(targetPt - fb.rightEyeOriginWorld()).value_or(fb.rightEyeDirectionWorld());
                    const double errLDeg =
                        std::acos(std::clamp(math::dot(fb.leftEyeDirectionWorld(), toTargL), -1.0, 1.0)) *
                        (180.0 / math::kPi);
                    const double errRDeg =
                        std::acos(std::clamp(math::dot(fb.rightEyeDirectionWorld(), toTargR), -1.0, 1.0)) *
                        (180.0 / math::kPi);
                    maxCloseRangeEyeErrDeg = std::max({maxCloseRangeEyeErrDeg, errLDeg, errRDeg});
                    if (!controller.worldModel().latestPerception().targetVisible) {
                        ++lostSightNearTargetTicks;
                    }
                }
                // Check rendered 3D arm segments & world joint positions on every step to ensure neither elbow
                // ever bends backward (hyperextends) or bows upward/forward into a reverse "jackknife" silhouette!
                math::Vec3 uArmLX{}, uArmLDist{}, lArmLDist{};
                math::Vec3 uArmRX{}, uArmRDist{}, lArmRDist{};
                math::Vec3 chestX{1.0, 0.0, 0.0}, chestY{0.0, 1.0, 0.0}, chestZ{0.0, 0.0, 1.0};
                for (const auto& seg : controller.bodyPose().segments) {
                    if (seg.hasFrame) {
                        if (seg.name == "SpineUpper") { chestX = seg.axes[0]; chestY = seg.axes[1]; chestZ = seg.axes[2]; }
                        if (seg.name == "UpperArmLeft") { uArmLX = seg.axes[0]; uArmLDist = -seg.axes[2]; }
                        if (seg.name == "LowerArmLeft") { lArmLDist = -seg.axes[2]; }
                        if (seg.name == "UpperArmRight") { uArmRX = seg.axes[0]; uArmRDist = -seg.axes[2]; }
                        if (seg.name == "LowerArmRight") { lArmRDist = -seg.axes[2]; }
                    }
                }
                math::Vec3 shR{}, elR{}, tipR{};
                for (const auto& jnt : controller.bodyPose().joints) {
                    if (jnt.name == "ShoulderRight") shR = jnt.position;
                    if (jnt.name == "ElbowRight") elR = jnt.position;
                    if (jnt.name == "HandTipRight") tipR = jnt.position;
                }
                // 1) Local upper-arm frame check: forearm must bend toward +X_local of upper arm
                if (math::dot(uArmLDist, lArmLDist) < 0.994 && math::dot(lArmLDist, uArmLX) < -0.02) {
                    ++reverseElbowBendTicks;
                }
                if (math::dot(uArmRDist, lArmRDist) < 0.994 && math::dot(lArmRDist, uArmRX) < -0.02) {
                    ++reverseElbowBendTicks;
                }
                // 2) World silhouette check on reaching arm: vector from Shoulder->HandTip chord to Elbow
                //    must point along anatomical pole, and when reaching up to a high target (tz > 1.45 m)
                //    with hand raised near/above shoulder height, the elbow must NEVER fold behind the shoulder!
                const math::Vec3 uST = math::tryNormalize(tipR - shR).value_or(chestX);
                const math::Vec3 elFromSh = elR - shR;
                const math::Vec3 elPerp = elFromSh - uST * math::dot(elFromSh, uST);
                if (math::length(elPerp) > 0.03) {
                    const math::Vec3 elPerpUnit = math::tryNormalize(elPerp).value_or(math::Vec3{});
                    const math::Vec3 uInCh{math::dot(uST, chestX), math::dot(uST, chestY), math::dot(uST, chestZ)};
                    const double highFactor = std::clamp((uInCh.z + 0.18) / 0.48, 0.0, 1.0);
                    const math::Vec3 sagPerp{uInCh.z, 0.0, -std::max(-0.20, uInCh.x)};
                    const double pBiasX = -0.22 * (1.0 - highFactor) + 0.34 * highFactor;
                    const double pBiasZ = -0.42 * (1.0 - highFactor) - 0.78 * highFactor;
                    const math::Vec3 anatPoleCh =
                        math::tryNormalize(sagPerp + math::Vec3{pBiasX, 0.22, pBiasZ}).value_or(math::Vec3{0.0, 0.0, -1.0});
                    const math::Vec3 elPerpCh{
                        math::dot(elPerpUnit, chestX),
                        math::dot(elPerpUnit, chestY),
                        math::dot(elPerpUnit, chestZ)};
                    if (math::dot(elPerpCh, anatPoleCh) < -0.05) {
                        ++reverseElbowBendTicks;
                    }
                }
                if (tz > 1.45 && tipR.z > shR.z - 0.10 && math::dot(elFromSh, chestX) < -0.02) {
                    ++reverseElbowBendTicks;
                }
                if (controller.reachState() == ReachState::Holding ||
                    controller.reachState() == ReachState::Failed) {
                    break;
                }
            }
            TEST_CHECK(reverseElbowBendTicks == 0);
            TEST_CHECK(headJitterFlipTicks == 0);
            TEST_CHECK(lostSightNearTargetTicks == 0);
            TEST_CHECK(maxCloseRangeEyeErrDeg < 2.0);

            const bool held = (controller.reachState() == ReachState::Holding);
            if (held) {
                ++holdingCount;
            } else {
                ++failedCount;
            }
            std::cout << "  Trial " << trial << ": start=(" << startCom.x << ", " << startCom.y
                      << ") -> target=(" << tx << ", " << ty << ", " << tz << ") => "
                      << reachStateToString(controller.reachState())
                      << " in " << controller.fullBodyStand().targetElapsedSeconds() << "s"
                      << " (handDist=" << controller.fullBodyStand().rightHandDistanceToTargetMeters()
                      << "m, standDist=" << controller.fullBodyStand().pelvisDistanceToStandingTargetMeters()
                      << "m, maxNearEyeErr=" << maxCloseRangeEyeErrDeg << "deg";
            if (!held) {
                std::cout << ", reason='" << controller.fullBodyStand().timeoutReason() << "'";
            }
            std::cout << ")\n";

            TEST_CHECK(!controller.hasNumericalError());
            TEST_CHECK(held);
        }
        TEST_CHECK(holdingCount == 10 && failedCount == 0);
    };

    runTenRandomTrials("AverageSymmetric", 20261113U);
    runTenRandomTrials("LeftLegWeak", 20261112U);

    // Verify fast, clean give-up on a physically impossible height (Z = 2.60 m), followed by recovery on next target
    {
        std::string err;
        TEST_CHECK(controller.applyHumanProfilePreset("AverageSymmetric", err));
        for (int i = 0; i < 20; ++i) {
            TEST_CHECK(controller.stepOnce());
        }
        TEST_CHECK(controller.setReachTarget(1099, 1.20, 0.30, 2.60).accepted);
        for (int s = 0; s < 120; ++s) { // Within 1.0 second
            TEST_CHECK(controller.stepOnce());
            if (controller.reachState() == ReachState::Failed) {
                break;
            }
        }
        TEST_CHECK(controller.reachState() == ReachState::Failed);
        TEST_CHECK(controller.fullBodyStand().targetElapsedSeconds() < 1.0);
        TEST_CHECK(controller.fullBodyStand().supportPolygon().isComInsideSupport);

        // Immediately set a reachable next target without resetting
        TEST_CHECK(controller.setReachTarget(1100, 1.35, -0.40, 1.96).accepted);
        for (int s = 0; s < 2400; ++s) {
            TEST_CHECK(controller.stepOnce());
            if (controller.reachState() == ReachState::Holding) {
                break;
            }
        }
        TEST_CHECK(controller.reachState() == ReachState::Holding);
        TEST_CHECK(controller.fullBodyStand().rightHandDistanceToTargetMeters() < 0.025);

        // Verify Continuous Random Target Demo WebSocket command ("set_random_demo")
        const auto startDemoResp = controller.handleClientMessageJson(
            R"({"type":"set_random_demo","requestId":1200,"enabled":true,"seed":202611})");
        TEST_CHECK(startDemoResp.accepted);
        TEST_CHECK(controller.isRandomTargetDemoActive());
        TEST_CHECK(controller.hasTarget());
        const auto firstDemoTarget = controller.targetPositionMeters();

        for (int s = 0; s < 5400; ++s) {
            TEST_CHECK(controller.stepOnce());
            if (controller.randomDemoReachedCount() + controller.randomDemoGaveUpCount() >= 3) {
                break;
            }
        }
        TEST_CHECK(!controller.hasNumericalError());
        TEST_CHECK(controller.randomDemoReachedCount() + controller.randomDemoGaveUpCount() >= 3);
        const auto laterDemoTarget = controller.targetPositionMeters();
        TEST_CHECK(
            std::hypot(
                laterDemoTarget.xMeters - firstDemoTarget.xMeters,
                laterDemoTarget.yMeters - firstDemoTarget.yMeters) > 0.10);

        const auto stopDemoResp = controller.handleClientMessageJson(
            R"({"type":"set_random_demo","requestId":1201,"enabled":false})");
        TEST_CHECK(stopDemoResp.accepted);
        TEST_CHECK(!controller.isRandomTargetDemoActive());
    }
}

void testSmoothWalkJogAndRunGaits() {
    using namespace human_sim;
    using namespace human_sim::agent;

    const SimulatorConfig cfg = loadProjectConfig();
    SimulationController controller(cfg, silentLogger());

    struct GaitTrialSummary {
        StrategyKind chosenStrategy{StrategyKind::WalkDirectAndReach};
        bool sawWalkGait{false};
        bool sawJogGait{false};
        bool sawRunGait{false};
        int flightFlagTicks{0};
        int zeroContactAirborneTicks{0};
        double cruiseMinSpeedMps{1e9};
        double cruiseMeanSpeedMps{0.0};
        double cruisePeakSpeedMps{0.0};
        int walkZeroContactTicks{0};
        double minPelvisUpDotZ{1.0};
        double maxChestLeanDeg{0.0};
        double minLocomotionKneeDeg{180.0};
        double maxLegTwistErrDeg{0.0};
        double minPelvisRelYawDeg{180.0};
        double maxPelvisRelYawDeg{-180.0};
        double minChestRelYawDeg{180.0};
        double maxChestRelYawDeg{-180.0};
        double maxTrunkCounterTwistDeg{0.0};
        double hipAssistCovariance{0.0};
        double antiPhaseCovariance{0.0};
        double maxCruiseHeadTargetYawErrDeg{0.0};
        double maxElbowBehindShoulderMeters{0.0};
        double maxElbowAheadOfShoulderMeters{0.0};
        double minPelvicListDeg{180.0};
        double maxPelvicListDeg{-180.0};
        double minFootPitchDeg{180.0};
        double maxFootPitchDeg{-180.0};
        double maxCrossBodyYawDeg{0.0};
        double maxFollowThroughDeg{0.0};
        double finishTimeSec{0.0};
        bool reachedHolding{false};
    };

    auto runGaitTrial = [&](double targetX,
                            double targetY,
                            double targetZ,
                            double urgency,
                            double safetyPriority,
                            double energyPriority,
                            const char* label) -> GaitTrialSummary {
        controller.reset();
        for (int i = 0; i < 30; ++i) {
            TEST_CHECK(controller.stepOnce());
        }

        TaskSpecification task{};
        task.active = true;
        task.requestId = 2000;
        task.goal.action = TaskAction::Grasp;
        task.goal.effector = EffectorType::RightHand;
        task.goal.targetId = 100;
        task.goal.initialTargetPositionMeters = math::Vec3{targetX, targetY, targetZ};
        task.conditions.urgency = urgency;
        task.conditions.safetyPriority = safetyPriority;
        task.conditions.energyPriority = energyPriority;
        task.conditions.allowRunning = true;
        controller.setTaskSpecification(task);

        GaitTrialSummary sum{};
        double speedAccum = 0.0;
        int speedSamples = 0;

        const int maxSteps = static_cast<int>(18.0 * 120.0);
        for (int s = 0; s < maxSteps; ++s) {
            TEST_CHECK(controller.stepOnce());
            const auto& fb = controller.fullBodyStand();
            if (s == 15) {
                sum.chosenStrategy = controller.strategyPlanner().activeStrategy().kind;
            }
            if (fb.isStepping() || fb.isWalkingActive()) {
                if (fb.activeLocomotionGait() == LocomotionGait::Walk) sum.sawWalkGait = true;
                if (fb.activeLocomotionGait() == LocomotionGait::Jog) sum.sawJogGait = true;
                if (fb.activeLocomotionGait() == LocomotionGait::Run) sum.sawRunGait = true;
            }
            if (fb.isInFlightPhase()) {
                ++sum.flightFlagTicks;
            }
            const auto& sup = fb.supportPolygon();
            if (sup.leftContactCount == 0 && sup.rightContactCount == 0) {
                ++sum.zeroContactAirborneTicks;
                if (fb.activeLocomotionGait() == LocomotionGait::Walk && !fb.isInFlightPhase()) {
                    ++sum.walkZeroContactTicks;
                }
            }
            sum.minPelvisUpDotZ = std::min(sum.minPelvisUpDotZ, fb.pelvisUpDotZ());
            constexpr double kRadToDegAll = 180.0 / math::kPi;
            sum.maxFollowThroughDeg = std::max(
                sum.maxFollowThroughDeg, fb.followThroughPitchRadians() * kRadToDegAll);
            const double chestLeanDeg =
                std::acos(std::clamp(fb.chestUpDotZ(), -1.0, 1.0)) * (180.0 / math::kPi);
            if (fb.isStepping() || fb.isWalkingActive()) {
                sum.maxChestLeanDeg = std::max(sum.maxChestLeanDeg, chestLeanDeg);
                const double pListDeg = fb.pelvicListRollRadians() * kRadToDegAll;
                sum.minPelvicListDeg = std::min(sum.minPelvicListDeg, pListDeg);
                sum.maxPelvicListDeg = std::max(sum.maxPelvicListDeg, pListDeg);
                const double lFPitchDeg = fb.leftFootPitchTargetRadians() * kRadToDegAll;
                const double rFPitchDeg = fb.rightFootPitchTargetRadians() * kRadToDegAll;
                sum.minFootPitchDeg = std::min({sum.minFootPitchDeg, lFPitchDeg, rFPitchDeg});
                sum.maxFootPitchDeg = std::max({sum.maxFootPitchDeg, lFPitchDeg, rFPitchDeg});
                sum.maxCrossBodyYawDeg = std::max(
                    sum.maxCrossBodyYawDeg, std::abs(fb.leftArmCrossBodyYawRadians()) * kRadToDegAll);

                // Measure rendered 3D knee angles & maximum axial twist of all 4 leg segments
                const double bodyYaw = fb.pelvisYawWorldRadians();
                const math::Vec3 refLatY{-std::sin(bodyYaw), std::cos(bodyYaw), 0.0};
                math::Vec3 uLegLZ{0.0, 0.0, 1.0}, lLegLZ{0.0, 0.0, 1.0};
                math::Vec3 uLegRZ{0.0, 0.0, 1.0}, lLegRZ{0.0, 0.0, 1.0};
                for (const auto& seg : controller.bodyPose().segments) {
                    if (seg.hasFrame) {
                        if (seg.name == "UpperLegLeft") uLegLZ = seg.axes[2];
                        if (seg.name == "LowerLegLeft") lLegLZ = seg.axes[2];
                        if (seg.name == "UpperLegRight") uLegRZ = seg.axes[2];
                        if (seg.name == "LowerLegRight") lLegRZ = seg.axes[2];
                        if (seg.name == "UpperLegLeft" || seg.name == "LowerLegLeft" ||
                            seg.name == "UpperLegRight" || seg.name == "LowerLegRight") {
                            const math::Vec3& boneZ = seg.axes[2];
                            const math::Vec3& segLatY = seg.axes[1];
                            const math::Vec3 projRef =
                                math::tryNormalize(refLatY - boneZ * math::dot(refLatY, boneZ)).value_or(segLatY);
                            const double cosTw = std::clamp(math::dot(segLatY, projRef), -1.0, 1.0);
                            const double twDeg = std::acos(cosTw) * (180.0 / math::kPi);
                            sum.maxLegTwistErrDeg = std::max(sum.maxLegTwistErrDeg, twDeg);
                        }
                    }
                }
                const double lKneeDeg = std::acos(std::clamp(math::dot(uLegLZ, lLegLZ), -1.0, 1.0)) * (180.0 / math::kPi);
                const double rKneeDeg = std::acos(std::clamp(math::dot(uLegRZ, lLegRZ), -1.0, 1.0)) * (180.0 / math::kPi);
                sum.minLocomotionKneeDeg = std::min({sum.minLocomotionKneeDeg, lKneeDeg, rKneeDeg});
            }

            // Measure steady mid-cruise speed & 3D pelvic/thoracic axial counter-rotation
            const double distRem = fb.pelvisDistanceToStandingTargetMeters();
            const double movedX = fb.pelvisPositionWorld().x;
            if (fb.isWalkingActive() && !fb.isDeceleratingWalk() && movedX > 0.85 && distRem > 0.90) {
                const double v = fb.horizontalComSpeedMetersPerSecond();
                sum.cruiseMinSpeedMps = std::min(sum.cruiseMinSpeedMps, v);
                sum.cruisePeakSpeedMps = std::max(sum.cruisePeakSpeedMps, v);
                speedAccum += v;
                ++speedSamples;

                auto wrapDeg180 = [](double d) {
                    while (d > 180.0) d -= 360.0;
                    while (d < -180.0) d += 360.0;
                    return d;
                };
                constexpr double kRad2Deg = 180.0 / math::kPi;
                const double baseYawDeg = fb.pelvisYawWorldRadians() * kRad2Deg;
                const double pelvYawDeg = fb.pelvisActualYawWorldRadians() * kRad2Deg;
                const double chestYawDeg = fb.chestYawWorldRadians() * kRad2Deg;
                const double headYawDeg = fb.headYawWorldRadians() * kRad2Deg;

                const double pelvRelDeg = wrapDeg180(pelvYawDeg - baseYawDeg);
                const double chestRelDeg = wrapDeg180(chestYawDeg - baseYawDeg);
                sum.minPelvisRelYawDeg = std::min(sum.minPelvisRelYawDeg, pelvRelDeg);
                sum.maxPelvisRelYawDeg = std::max(sum.maxPelvisRelYawDeg, pelvRelDeg);
                sum.minChestRelYawDeg = std::min(sum.minChestRelYawDeg, chestRelDeg);
                sum.maxChestRelYawDeg = std::max(sum.maxChestRelYawDeg, chestRelDeg);
                sum.maxTrunkCounterTwistDeg = std::max(
                    sum.maxTrunkCounterTwistDeg, std::abs(wrapDeg180(chestYawDeg - pelvYawDeg)));
                sum.antiPhaseCovariance += pelvRelDeg * chestRelDeg;

                // Verify swing-side hip socket advances forward with the leading foot
                const math::Vec3 fwdDir{std::cos(fb.pelvisYawWorldRadians()), std::sin(fb.pelvisYawWorldRadians()), 0.0};
                math::Vec3 hipL{}, hipR{}, shL{}, shR{}, elL{}, elR{};
                for (const auto& jnt : controller.bodyPose().joints) {
                    if (jnt.name == "HipLeft") hipL = jnt.position;
                    if (jnt.name == "HipRight") hipR = jnt.position;
                    if (jnt.name == "ShoulderLeft") shL = jnt.position;
                    if (jnt.name == "ShoulderRight") shR = jnt.position;
                    if (jnt.name == "ElbowLeft") elL = jnt.position;
                    if (jnt.name == "ElbowRight") elR = jnt.position;
                }
                const double footSplitFwd = math::dot(fb.rightFootPositionWorld() - fb.leftFootPositionWorld(), fwdDir);
                const double hipSplitFwd = math::dot(hipR - hipL, fwdDir);
                sum.hipAssistCovariance += footSplitFwd * hipSplitFwd;

                // Measure backward elbow drive relative to shoulder along travel direction
                const double leftElbowFwdFromSh = math::dot(elL - shL, fwdDir);
                const double rightElbowFwdFromSh = math::dot(elR - shR, fwdDir);
                sum.maxElbowBehindShoulderMeters = std::max({
                    sum.maxElbowBehindShoulderMeters,
                    -leftElbowFwdFromSh,
                    -rightElbowFwdFromSh});
                sum.maxElbowAheadOfShoulderMeters = std::max({
                    sum.maxElbowAheadOfShoulderMeters,
                    leftElbowFwdFromSh,
                    rightElbowFwdFromSh});

                // Verify head stays locked toward target in world space during mid-cruise
                const math::Vec3 headPos = fb.pelvisPositionWorld();
                const double targYawDeg =
                    std::atan2(targetY - headPos.y, targetX - headPos.x) * kRad2Deg;
                sum.maxCruiseHeadTargetYawErrDeg = std::max(
                    sum.maxCruiseHeadTargetYawErrDeg, std::abs(wrapDeg180(headYawDeg - targYawDeg)));
            }

            if (controller.reachState() == ReachState::Holding) {
                sum.reachedHolding = true;
                sum.finishTimeSec = fb.targetElapsedSeconds();
                break;
            }
        }
        if (speedSamples > 0) {
            sum.cruiseMeanSpeedMps = speedAccum / static_cast<double>(speedSamples);
        } else {
            sum.cruiseMinSpeedMps = 0.0;
        }

        std::cout << "[info] GaitTrial [" << label << "]: strategy="
                  << strategyKindToString(sum.chosenStrategy)
                  << ", cruiseSpeed(min/mean/peak)=" << sum.cruiseMinSpeedMps << " / "
                  << sum.cruiseMeanSpeedMps << " / " << sum.cruisePeakSpeedMps << " m/s"
                  << ", gaits(W/J/R)=" << sum.sawWalkGait << "/" << sum.sawJogGait << "/" << sum.sawRunGait
                  << ", flightTicks=" << sum.flightFlagTicks
                  << ", zeroContactTicks=" << sum.zeroContactAirborneTicks
                  << ", walkZeroContact=" << sum.walkZeroContactTicks
                  << ", maxChestLean=" << sum.maxChestLeanDeg << "deg"
                  << ", minKnee=" << sum.minLocomotionKneeDeg << "deg"
                  << ", maxLegTwist=" << sum.maxLegTwistErrDeg << "deg"
                  << ", pelvYawRange=[" << sum.minPelvisRelYawDeg << ", " << sum.maxPelvisRelYawDeg << "]deg"
                  << ", chestYawRange=[" << sum.minChestRelYawDeg << ", " << sum.maxChestRelYawDeg << "]deg"
                  << ", maxCounterTwist=" << sum.maxTrunkCounterTwistDeg << "deg"
                  << ", elbowBack/Fwd=" << sum.maxElbowBehindShoulderMeters << "/" << sum.maxElbowAheadOfShoulderMeters << "m"
                  << ", pelvicList=[" << sum.minPelvicListDeg << "," << sum.maxPelvicListDeg << "]deg"
                  << ", footPitch=[" << sum.minFootPitchDeg << "," << sum.maxFootPitchDeg << "]deg"
                  << ", crossArm=" << sum.maxCrossBodyYawDeg << "deg"
                  << ", followThrough=" << sum.maxFollowThroughDeg << "deg"
                  << ", maxHeadGazeErr=" << sum.maxCruiseHeadTargetYawErrDeg << "deg"
                  << ", finish=" << sum.finishTimeSec << " s, holding="
                  << (sum.reachedHolding ? "true" : "false") << "\n";
        return sum;
    };

    const auto walkSum = runGaitTrial(3.60, 0.20, 1.18, 0.20, 0.90, 0.80, "SmoothWalk_3.6m");
    const auto jogSum  = runGaitTrial(4.20, 0.20, 1.18, 0.75, 0.62, 0.38, "Jog_4.2m");
    const auto runSum  = runGaitTrial(5.00, 0.20, 1.18, 1.00, 0.20, 0.05, "Run_5.0m");

    // 1. Smooth Walk checks: no stop-and-go collapse (min cruise speed >= 0.85 m/s!), zero stance-lift (-100cm)
    TEST_CHECK(walkSum.chosenStrategy == StrategyKind::WalkDirectAndReach);
    TEST_CHECK(walkSum.reachedHolding);
    TEST_CHECK(walkSum.cruiseMeanSpeedMps >= 1.05 && walkSum.cruiseMeanSpeedMps <= 1.55);
    TEST_CHECK(walkSum.cruiseMinSpeedMps >= 0.85);
    TEST_CHECK(walkSum.walkZeroContactTicks == 0);

    // 2. Jog checks: selects JogDirectAndReach, cruises ~2.2-2.75 m/s, has real airborne flight phase, reaches Holding!
    TEST_CHECK(jogSum.chosenStrategy == StrategyKind::JogDirectAndReach);
    TEST_CHECK(jogSum.sawJogGait);
    TEST_CHECK(jogSum.reachedHolding);
    TEST_CHECK(jogSum.cruiseMeanSpeedMps >= 1.95 && jogSum.cruiseMeanSpeedMps <= 2.85);
    TEST_CHECK(jogSum.flightFlagTicks >= 8);
    TEST_CHECK(jogSum.zeroContactAirborneTicks >= 4);

    // 3. Run checks: selects RunDirectAndReach, cruises faster than Jog (~2.9-4.0 m/s), longer flight phase, reaches Holding!
    TEST_CHECK(runSum.chosenStrategy == StrategyKind::RunDirectAndReach);
    TEST_CHECK(runSum.sawRunGait);
    TEST_CHECK(runSum.reachedHolding);
    TEST_CHECK(runSum.cruiseMeanSpeedMps > jogSum.cruiseMeanSpeedMps + 0.45);
    TEST_CHECK(runSum.flightFlagTicks >= 12);
    TEST_CHECK(runSum.zeroContactAirborneTicks >= 6);

    // 4. Biomechanical realism checks (no bone-axis spinning, crisp leg extension, athletic forward lean)
    TEST_CHECK(walkSum.maxLegTwistErrDeg < 15.0);
    TEST_CHECK(jogSum.maxLegTwistErrDeg < 15.0);
    TEST_CHECK(runSum.maxLegTwistErrDeg < 15.0);
    TEST_CHECK(walkSum.minLocomotionKneeDeg <= 10.0);
    TEST_CHECK(jogSum.maxChestLeanDeg >= 12.0);
    TEST_CHECK(runSum.maxChestLeanDeg >= 18.0);

    // 5. 3D Pelvic Axial Rotation + Anti-Phase Shoulder/Thoracic Counter-Rotation + Gaze Stabilization:
    //    - Pelvis rotates both ways (+ and -) around travel heading (~8-14 deg peak-to-peak in Walk, larger in Jog/Run)
    //    - Hip socket advances forward on the leading leg side (hipAssistCovariance > 0)
    //    - Thorax/Shoulders rotate in opposite phase to Pelvis (antiPhaseCovariance < 0, peak counter-twist >= 12 deg)
    //    - Head stays smoothly aimed at target while pelvis & shoulders counter-rotate underneath!
    TEST_CHECK(walkSum.maxPelvisRelYawDeg - walkSum.minPelvisRelYawDeg >= 8.0);
    TEST_CHECK(jogSum.maxPelvisRelYawDeg - jogSum.minPelvisRelYawDeg >= 10.0);
    TEST_CHECK(runSum.maxPelvisRelYawDeg - runSum.minPelvisRelYawDeg >= 12.0);
    TEST_CHECK(walkSum.maxChestRelYawDeg - walkSum.minChestRelYawDeg >= 8.0);
    TEST_CHECK(jogSum.maxChestRelYawDeg - jogSum.minChestRelYawDeg >= 10.0);
    TEST_CHECK(runSum.maxChestRelYawDeg - runSum.minChestRelYawDeg >= 12.0);
    TEST_CHECK(walkSum.maxTrunkCounterTwistDeg >= 11.0);
    TEST_CHECK(jogSum.maxTrunkCounterTwistDeg >= 14.0);
    TEST_CHECK(runSum.maxTrunkCounterTwistDeg >= 16.0);
    TEST_CHECK(walkSum.hipAssistCovariance > 0.0);
    TEST_CHECK(jogSum.hipAssistCovariance > 0.0);
    TEST_CHECK(runSum.hipAssistCovariance > 0.0);
    TEST_CHECK(walkSum.antiPhaseCovariance < 0.0);
    TEST_CHECK(jogSum.antiPhaseCovariance < 0.0);
    TEST_CHECK(runSum.antiPhaseCovariance < 0.0);
    TEST_CHECK(walkSum.maxCruiseHeadTargetYawErrDeg < 8.0);
    TEST_CHECK(jogSum.maxCruiseHeadTargetYawErrDeg < 10.0);
    TEST_CHECK(runSum.maxCruiseHeadTargetYawErrDeg < 12.0);

    // Backward elbow drive check: elbows pull substantially further behind the shoulder than ahead of it
    TEST_CHECK(walkSum.maxElbowBehindShoulderMeters >= 0.09);
    TEST_CHECK(jogSum.maxElbowBehindShoulderMeters >= 0.14);
    TEST_CHECK(runSum.maxElbowBehindShoulderMeters >= 0.17);
    TEST_CHECK(walkSum.maxElbowBehindShoulderMeters > walkSum.maxElbowAheadOfShoulderMeters);
    TEST_CHECK(jogSum.maxElbowBehindShoulderMeters > jogSum.maxElbowAheadOfShoulderMeters);
    TEST_CHECK(runSum.maxElbowBehindShoulderMeters > runSum.maxElbowAheadOfShoulderMeters);

    // Coronal Pelvic List (#3), Heel-to-Toe Foot Rollover (#2), Cross-Body Arm Swing (#4), & Follow-Through (#5) checks:
    TEST_CHECK(walkSum.maxPelvicListDeg - walkSum.minPelvicListDeg >= 5.0);
    TEST_CHECK(jogSum.maxPelvicListDeg - jogSum.minPelvicListDeg >= 6.0);
    TEST_CHECK(runSum.maxPelvicListDeg - runSum.minPelvicListDeg >= 6.5);
    TEST_CHECK(walkSum.minFootPitchDeg <= -8.0 && walkSum.maxFootPitchDeg >= 12.0);
    TEST_CHECK(jogSum.minFootPitchDeg <= -6.0 && jogSum.maxFootPitchDeg >= 15.0);
    TEST_CHECK(runSum.minFootPitchDeg <= -5.0 && runSum.maxFootPitchDeg >= 20.0);
    TEST_CHECK(walkSum.maxCrossBodyYawDeg >= 3.5);
    TEST_CHECK(jogSum.maxCrossBodyYawDeg >= 8.0);
    TEST_CHECK(runSum.maxCrossBodyYawDeg >= 10.0);
    TEST_CHECK(walkSum.maxFollowThroughDeg >= 0.8);
    TEST_CHECK(jogSum.maxFollowThroughDeg >= 1.2);
    TEST_CHECK(runSum.maxFollowThroughDeg >= 1.5);

    // 6. Off-axis gaze decoupling while walking along a path (e.g. detouring past an obstacle):
    //    Face (Head) tracks the ~45 deg side target continuously, while Pelvis & Shoulders stay
    //    centered near the +X walking path (NOT frozen pointing at the target!) and counter-rotate!
    {
        FullBodyStandScenario fbSide(cfg, silentLogger());
        for (int i = 0; i < 30; ++i) {
            fbSide.step(kFixedStepSeconds);
        }
        const math::Vec3 sideLookTarget{2.40, 1.80, 1.30};
        const math::Vec3 forwardPathGoal{3.20, 0.00, 0.00};
        fbSide.setLookTarget(sideLookTarget, false);
        fbSide.startWalkToStandingTarget(forwardPathGoal);

        double sumPelvDeg = 0.0, sumChestDeg = 0.0, maxHeadErrDeg = 0.0, maxGazeErrDeg = 0.0;
        double minPelvDeg = 180.0, maxPelvDeg = -180.0;
        double minChestDeg = 180.0, maxChestDeg = -180.0;
        int samples = 0;
        constexpr double kR2D = 180.0 / math::kPi;
        auto wrap180 = [](double d) {
            while (d > 180.0) d -= 360.0;
            while (d < -180.0) d += 360.0;
            return d;
        };
        for (int s = 0; s < 300; ++s) {
            fbSide.step(kFixedStepSeconds);
            const double px = fbSide.pelvisPositionWorld().x;
            const double py = fbSide.pelvisPositionWorld().y;
            if (px > 0.65 && px < 2.20) {
                const double pelvDeg = fbSide.pelvisActualYawWorldRadians() * kR2D;
                const double chestDeg = fbSide.chestYawWorldRadians() * kR2D;
                const double headDeg = fbSide.headYawWorldRadians() * kR2D;
                const math::Vec3 eyeMid = (fbSide.leftEyeOriginWorld() + fbSide.rightEyeOriginWorld()) * 0.5;
                const double targDeg = std::atan2(sideLookTarget.y - py, sideLookTarget.x - px) * kR2D;
                const double targFromEyeDeg =
                    std::atan2(sideLookTarget.y - eyeMid.y, sideLookTarget.x - eyeMid.x) * kR2D;
                const math::Vec3 gazeDir = fbSide.gazeDirectionUnitWorld();
                const double gazeDeg = std::atan2(gazeDir.y, gazeDir.x) * kR2D;
                sumPelvDeg += pelvDeg;
                sumChestDeg += chestDeg;
                minPelvDeg = std::min(minPelvDeg, pelvDeg);
                maxPelvDeg = std::max(maxPelvDeg, pelvDeg);
                minChestDeg = std::min(minChestDeg, chestDeg);
                maxChestDeg = std::max(maxChestDeg, chestDeg);
                if (px < 1.75) {
                    maxHeadErrDeg = std::max(maxHeadErrDeg, std::abs(wrap180(headDeg - targDeg)));
                }
                maxGazeErrDeg = std::max(maxGazeErrDeg, std::abs(wrap180(gazeDeg - targFromEyeDeg)));
                ++samples;
            }
        }
        TEST_CHECK(!fbSide.hasError());
        TEST_CHECK(samples >= 60);
        const double meanPelvDeg = sumPelvDeg / samples;
        const double meanChestDeg = sumChestDeg / samples;
        std::cout << "[info] OffAxisGazeWalk (+X path, 44-84deg side target): meanPelv=" << meanPelvDeg
                  << "deg, pelvRange=[" << minPelvDeg << ", " << maxPelvDeg << "]deg"
                  << ", meanChest=" << meanChestDeg
                  << "deg, chestRange=[" << minChestDeg << ", " << maxChestDeg << "]deg"
                  << ", maxHeadTargetErr=" << maxHeadErrDeg
                  << "deg, maxEyeGazeErr=" << maxGazeErrDeg << "deg\n";
        TEST_CHECK(std::abs(meanPelvDeg) < 4.0);
        TEST_CHECK(meanChestDeg < 14.0);
        TEST_CHECK(maxPelvDeg - minPelvDeg >= 8.0);
        TEST_CHECK(maxChestDeg - minChestDeg >= 8.0);
        TEST_CHECK(maxHeadErrDeg < 5.0);
        TEST_CHECK(maxGazeErrDeg < 3.0);
    }

    // 7. Turning gait initiation (Turn-and-Walk vs Turn-and-Run toward a distant ~138-deg rear-diagonal target):
    //    Verify that the character shifts COM and steps toward the target WHILE turning (before completing
    //    the turn), and scales the turning step placement, COM drive, and trunk lean when launching into Run vs Walk!
    {
        struct TurnLaunchMetrics {
            double comAdvanceAt075s{0.0};
            double footAdvanceAt075s{0.0};
            double maxTurnChestLeanDeg{0.0};
            double maxBankRollDeg{0.0};
            double finishTimeSec{0.0};
            bool reachedHolding{false};
        };
        auto runTurnLaunchTrial = [&](double urgency, double safetyPrio, double energyPrio) {
            controller.reset();
            for (int i = 0; i < 24; ++i) {
                TEST_CHECK(controller.stepOnce());
            }
            const math::Vec3 startPelvis = controller.fullBodyStand().pelvisPositionWorld();
            const math::Vec3 rearDiagTarget{-2.10, -1.90, 1.18};
            const math::Vec3 goalDirUnit =
                math::tryNormalize(math::Vec3{rearDiagTarget.x - startPelvis.x, rearDiagTarget.y - startPelvis.y, 0.0})
                    .value_or(math::Vec3{-1.0, 0.0, 0.0});

            TaskSpecification task{};
            task.active = true;
            task.requestId = 2100;
            task.goal.action = TaskAction::Grasp;
            task.goal.effector = EffectorType::RightHand;
            task.goal.targetId = 101;
            task.goal.initialTargetPositionMeters = rearDiagTarget;
            task.conditions.urgency = urgency;
            task.conditions.safetyPriority = safetyPrio;
            task.conditions.energyPriority = energyPrio;
            task.conditions.allowRunning = true;
            controller.setTaskSpecification(task);

            TurnLaunchMetrics m{};
            for (int s = 1; s <= 1200; ++s) {
                TEST_CHECK(controller.stepOnce());
                const auto& fb = controller.fullBodyStand();
                const double t = fb.targetElapsedSeconds();
                if (t <= 0.78) {
                    const double leanDeg =
                        std::acos(std::clamp(fb.chestUpDotZ(), -1.0, 1.0)) * (180.0 / math::kPi);
                    m.maxTurnChestLeanDeg = std::max(m.maxTurnChestLeanDeg, leanDeg);
                }
                m.maxBankRollDeg = std::max(
                    m.maxBankRollDeg, std::abs(fb.centripetalBankRollRadians()) * (180.0 / math::kPi));
                if (std::abs(t - 0.75) < 0.5 * kFixedStepSeconds) {
                    const math::Vec3 curCom = fb.centerOfMass().positionMeters;
                    m.comAdvanceAt075s = math::dot(curCom - startPelvis, goalDirUnit);
                    const double lFootAdv = math::dot(fb.leftFootPositionWorld() - startPelvis, goalDirUnit);
                    const double rFootAdv = math::dot(fb.rightFootPositionWorld() - startPelvis, goalDirUnit);
                    m.footAdvanceAt075s = std::max(lFootAdv, rFootAdv);
                }
                if (controller.reachState() == ReachState::Holding) {
                    m.reachedHolding = true;
                    m.finishTimeSec = t;
                    break;
                }
            }
            return m;
        };

        const auto walkTurn = runTurnLaunchTrial(0.15, 0.90, 0.85);
        const auto runTurn  = runTurnLaunchTrial(1.00, 0.20, 0.05);
        std::cout << "[info] TurnLaunch (~138deg rear-diagonal): "
                  << "Walk(comAdv@0.75s=" << walkTurn.comAdvanceAt075s
                  << "m, footAdv@0.75s=" << walkTurn.footAdvanceAt075s
                  << "m, turnLean=" << walkTurn.maxTurnChestLeanDeg
                  << "deg, finish=" << walkTurn.finishTimeSec << "s) vs "
                  << "Run(comAdv@0.75s=" << runTurn.comAdvanceAt075s
                  << "m, footAdv@0.75s=" << runTurn.footAdvanceAt075s
                  << "m, turnLean=" << runTurn.maxTurnChestLeanDeg
                  << "deg, finish=" << runTurn.finishTimeSec << "s)\n";

        TEST_CHECK(walkTurn.reachedHolding);
        TEST_CHECK(runTurn.reachedHolding);
        TEST_CHECK(walkTurn.comAdvanceAt075s >= 0.06);
        TEST_CHECK(walkTurn.footAdvanceAt075s >= 0.14);
        TEST_CHECK(runTurn.comAdvanceAt075s > walkTurn.comAdvanceAt075s + 0.02);
        TEST_CHECK(runTurn.footAdvanceAt075s > walkTurn.footAdvanceAt075s + 0.03);
        TEST_CHECK(runTurn.maxTurnChestLeanDeg > walkTurn.maxTurnChestLeanDeg + 2.0);
        TEST_CHECK(runTurn.finishTimeSec < walkTurn.finishTimeSec - 0.50);
        TEST_CHECK(walkTurn.maxBankRollDeg >= 2.0);
        TEST_CHECK(runTurn.maxBankRollDeg >= 3.0);
    }
}

void testDogQuadruped() {
    using namespace human_sim;
    DogQuadrupedScenario dog(loadProjectConfig(), silentLogger());
    auto advance = [&](int steps) {
        for (int i = 0; i < steps; ++i) dog.step(kFixedStepSeconds);
        TEST_CHECK(!dog.hasError());
    };
    advance(3600);
    const auto dogPose = dog.buildCurrentBodyPose();
    TEST_CHECK(dogPose.segments.size() == DogQuadrupedScenario::kBodyCount + 10);
    {
        // Verify Muzzle is separated and both Eye origins sit strictly ahead of Cranium & above Muzzle (unoccluded!)
        const BodySegment* headSeg = nullptr;
        const BodySegment* muzzleSeg = nullptr;
        for (const auto& s : dogPose.segments) {
            if (s.name == "Head") headSeg = &s;
            if (s.name == "Muzzle") muzzleSeg = &s;
        }
        TEST_CHECK(headSeg != nullptr && muzzleSeg != nullptr);
        if (headSeg && muzzleSeg) {
            const Vec3 headFwd = headSeg->axes[0];
            const Vec3 headUp = headSeg->axes[2];
            for (const Vec3& eyePt : {dog.leftEyeOriginWorld(), dog.rightEyeOriginWorld()}) {
                TEST_CHECK(math::dot(eyePt - headSeg->center, headFwd) > headSeg->halfExtents.x + .005);
                TEST_CHECK(math::dot(eyePt - muzzleSeg->center, headUp) > muzzleSeg->halfExtents.z + .015);
            }
        }
    }
    TEST_CHECK(dog.groundedPawCount() == 4);
    TEST_CHECK(dog.supportPolygon().isComInsideSupport);
    // Phase D1: Verify canine 4-link digitigrade limb anatomy in neutral 4-paw stance:
    // - Forelimb elbow points caudally (behind shoulder) & carpus (wrist) floats >= 8 cm above floor
    // - Hindlimb stifle (knee) points cranially (ahead of hip) & hock (heel!) floats >= 11 cm above floor
    std::cout << "[dog] stand digitigrade: carpusZ=" << dog.foreCarpusPositionWorld(true).z
              << " hockZ=" << dog.hindHockPositionWorld(true).z << '\n';
    TEST_CHECK(dog.foreElbowPositionWorld(true).x < dog.rightShoulderPositionWorld().x - .02);
    TEST_CHECK(dog.foreCarpusPositionWorld(true).z > .08);
    TEST_CHECK(dog.hindStiflePositionWorld(true).x > dog.pelvisPositionWorld().x + .02);
    TEST_CHECK(dog.hindHockPositionWorld(true).z > .11);
    TEST_CHECK(dog.rightShoulderPositionWorld().z > dog.pelvisPositionWorld().z);

    dog.triggerLateralPush();
    advance(240);
    TEST_CHECK(dog.groundedPawCount() == 4);
    TEST_CHECK(dog.supportPolygon().stabilityMarginMeters > .035);

    // Phase D2: Verify Walk, Trot (Jog), and Gallop (Run) gaits, continuous cruise speed, and speed hierarchy
    std::array<double, 3> peakGaitSpeed{};
    std::array<double, 3> minMidCruiseSpeed{1e9, 1e9, 1e9};
    for (auto gait : {LocomotionGait::Walk, LocomotionGait::Jog, LocomotionGait::Run}) {
        const int gIdx = static_cast<int>(gait);
        dog.reset();
        const double reqSpd = gait == LocomotionGait::Run ? 1.85 : (gait == LocomotionGait::Jog ? 1.20 : .68);
        dog.setDesiredLocomotionSpeedAndGait(reqSpd, gait);
        dog.startWalkToStandingTarget({2.40, .18, 0});
        bool sawGaitContacts = false;
        double chestPitchMin = 1, chestPitchMax = -1;
        double minGaitHockZ = 1e9;
        for (int i = 0; i < 1500 && !dog.isWalkCompletedAndStable(); ++i) {
            dog.step(kFixedStepSeconds);
            minGaitHockZ = std::min(minGaitHockZ,
                std::min(dog.hindHockPositionWorld(false).z, dog.hindHockPositionWorld(true).z));
            const double spd = dog.horizontalComSpeedMetersPerSecond();
            peakGaitSpeed[gIdx] = std::max(peakGaitSpeed[gIdx], spd);
            const double comX = dog.centerOfMass().positionMeters.x;
            if (comX > .55 && comX < 1.65) {
                minMidCruiseSpeed[gIdx] = std::min(minMidCruiseSpeed[gIdx], spd);
            }
            if (!dog.isStepping() || dog.activeLocomotionGait() != gait) continue;
            const auto& p = dog.groundedPaws();
            if (gait == LocomotionGait::Walk) sawGaitContacts |= dog.groundedPawCount() == 3;
            if (gait == LocomotionGait::Jog) sawGaitContacts |= dog.groundedPawCount() == 2 && p[0] == p[3];
            if (gait == LocomotionGait::Run) sawGaitContacts |= dog.groundedPawCount() == 2 && p[0] == p[1];
            chestPitchMin = std::min(chestPitchMin, dog.chestDirectionWorld().z);
            chestPitchMax = std::max(chestPitchMax, dog.chestDirectionWorld().z);
        }
        std::cout << "[dog] gait " << locomotionGaitToString(gait)
                  << " arrived " << dog.isWalkCompletedAndStable()
                  << " peakSpd " << peakGaitSpeed[gIdx]
                  << " minMidSpd " << minMidCruiseSpeed[gIdx]
                  << " flight " << dog.sawAerialFlightPhase()
                  << " pitchSpan " << (chestPitchMax - chestPitchMin)
                  << " paws " << dog.groundedPawCount() << '\n';
        TEST_CHECK(dog.isWalkCompletedAndStable());
        TEST_CHECK(dog.pelvisDistanceToStandingTargetMeters() < .12);
        TEST_CHECK(sawGaitContacts);
        TEST_CHECK(minGaitHockZ > .095);
        TEST_CHECK(minMidCruiseSpeed[gIdx] > peakGaitSpeed[gIdx] * .50);
        TEST_CHECK(!dog.hasError());
        if (gait == LocomotionGait::Run) {
            TEST_CHECK(chestPitchMax - chestPitchMin > .08);
            TEST_CHECK(dog.sawAerialFlightPhase());
        }
    }
    TEST_CHECK(peakGaitSpeed[1] > peakGaitSpeed[0] + .25);
    TEST_CHECK(peakGaitSpeed[2] > peakGaitSpeed[1] + .25);

    // Phase D3: Verify C-bend lateral spine flexion & centripetal banking roll during a curved run
    {
        dog.reset();
        dog.setDesiredLocomotionSpeedAndGait(1.65, LocomotionGait::Run);
        dog.startWalkToStandingTarget({-.80, 1.65, 0});
        double maxSpineBendRad = 0.0;
        double maxBankRollRad = 0.0;
        for (int i = 0; i < 1200 && !dog.isWalkCompletedAndStable(); ++i) {
            dog.step(kFixedStepSeconds);
            maxSpineBendRad = std::max(maxSpineBendRad, std::abs(dog.spineLateralBendRadians()));
            maxBankRollRad = std::max(maxBankRollRad, std::abs(dog.bankRollRadians()));
        }
        std::cout << "[dog] curve turn: maxSpineBendDeg=" << (maxSpineBendRad * 180.0 / math::kPi)
                  << " maxBankRollDeg=" << (maxBankRollRad * 180.0 / math::kPi)
                  << " arrived=" << dog.isWalkCompletedAndStable() << '\n';
        TEST_CHECK(dog.isWalkCompletedAndStable());
        TEST_CHECK(maxSpineBendRad > .14);
        TEST_CHECK(maxBankRollRad > .04);
    }

    // Phase D4 & D5: Verify Play-Bow (low), Sit & Paw-Shake (mid), Rear-Up (high), VOR gaze & curious head tilt
    for (double z : {.20,.56,.98,1.18}) {
        dog.reset();
        const Vec3 targetPt{1.1, .12, z};
        dog.setLookTarget(targetPt);
        bool shifted = false;
        Vec3 shiftStart{};
        bool prepPassed = false;
        for (int i = 0; i < 1800 && !dog.isHoldingTarget(); ++i) {
            dog.step(kFixedStepSeconds);
            if (dog.isShiftingWeight() && dog.groundedPawCount() == 4) {
                if (!shifted) shiftStart = dog.centerOfMass().positionMeters;
                shifted = true;
                const Vec3 delta = dog.centerOfMass().positionMeters - shiftStart;
                prepPassed |= delta.x < -.045 && (z >= .72 || delta.y < -.02);
            }
        }
        const Vec3 eyeMid = .5 * (dog.leftEyeOriginWorld() + dog.rightEyeOriginWorld());
        const Vec3 expectedGaze = math::tryNormalize(targetPt - eyeMid).value_or(Vec3{1, 0, 0});
        const double gazeErrDeg =
            std::acos(std::clamp(math::dot(dog.gazeDirectionUnitWorld(), expectedGaze), -1.0, 1.0)) *
            (180.0 / math::kPi);
        std::cout << "[dog] reach " << z << " holding " << dog.isHoldingTarget()
                  << " paws " << dog.groundedPawCount() << " margin " << dog.supportPolygon().stabilityMarginMeters
                  << " shoulderZ " << dog.rightShoulderPositionWorld().z
                  << " pelvisZ " << dog.pelvisPositionWorld().z
                  << " headTiltDeg " << (dog.headTiltRollRadians() * 180.0 / math::kPi)
                  << " gazeErrDeg " << gazeErrDeg << '\n';
        TEST_CHECK(shifted);
        TEST_CHECK(prepPassed);
        TEST_CHECK(dog.isHoldingTarget());
        TEST_CHECK(gazeErrDeg < .05);
        TEST_CHECK(std::abs(dog.headTiltRollRadians()) > .05);
        const std::array expected{z < .72, false, true, true};
        TEST_CHECK(dog.groundedPaws() == expected);
        TEST_CHECK(dog.supportPolygon().isComInsideSupport);
        if (z < .35) {
            // Play-Bow: high rump, deep bowed chest
            TEST_CHECK(dog.playBowDepthAlpha() > .80);
            TEST_CHECK(dog.rightShoulderPositionWorld().z < dog.pelvisPositionWorld().z - .10);
        } else if (z < .72) {
            // Sit & Paw-Shake: lowered seated hindquarters, proud upright chest
            TEST_CHECK(dog.sitDepthAlpha() > .80);
            TEST_CHECK(dog.rightShoulderPositionWorld().z > dog.pelvisPositionWorld().z + .14);
        } else {
            // Rear-Up Begging Touch: torso upright & hocks lowered for plantigrade support
            TEST_CHECK(dog.chestDirectionWorld().z > .88);
            TEST_CHECK(dog.hindHockPositionWorld(true).z < .05);
        }
        TEST_CHECK(!dog.hasError());
    }
    dog.setLookTarget({1.1,.12,1.19});
    TEST_CHECK(dog.isTimedOut());

    SimulationController controller(loadProjectConfig(),silentLogger());
    TEST_CHECK(controller.species() == CharacterSpecies::Human);
    const auto humanSnapshot = controller.buildSnapshotJsonValue();
    TEST_CHECK(!controller.handleClientMessageJson(R"({"type":"set_species","species":"cat"})").accepted);
    TEST_CHECK(controller.handleClientMessageJson(R"({"type":"set_species","species":"dog"})").accepted);
    const auto snapshot = controller.buildSnapshotJsonValue();
    TEST_CHECK(snapshot.find("species")->asString() == "dog");
    for (const auto& entry : humanSnapshot.find("fullBodyStand")->asObject())
        TEST_CHECK(snapshot.find("fullBodyStand")->find(entry.first) != nullptr);

    // Phase D5: Verify moving-target + obstacle-detour Final Scenario in Dog mode
    TEST_CHECK(controller.handleClientMessageJson(R"({"type":"setup_final_scenario"})").accepted);
    bool dogFinalReached = false;
    double minObsDistXY = 1e9;
    for (int i = 0; i < 2400; ++i) {
        TEST_CHECK(controller.stepOnce());
        const Vec3 c = controller.dogQuadruped().centerOfMass().positionMeters;
        const double dx = std::max(0.0, std::abs(c.x - .55) - .15);
        const double dy = std::max(0.0, std::abs(c.y - (-.06)) - .15);
        minObsDistXY = std::min(minObsDistXY, std::hypot(dx, dy));
        if (controller.reachState() == ReachState::Holding) {
            dogFinalReached = true;
            break;
        }
    }
    std::cout << "[dog] final scenario (moving target + obstacle detour): reached=" << dogFinalReached
              << " minObsBoxClearanceXY=" << minObsDistXY << '\n';
    TEST_CHECK(dogFinalReached);
    TEST_CHECK(minObsDistXY > .08);

    controller.setRandomTargetDemoEnabled(true, 101u);
    for (int i = 0; i < 9600 && controller.randomDemoReachedCount()+controller.randomDemoGaveUpCount() < 3; ++i) {
        const auto target = controller.targetPositionMeters();
        if (!controller.stepOnce()) break;
        if (target.xMeters != controller.targetPositionMeters().xMeters ||
            target.yMeters != controller.targetPositionMeters().yMeters ||
            target.zMeters != controller.targetPositionMeters().zMeters) {
            std::cout << "[dog] demo finished " << target.xMeters << ',' << target.yMeters << ',' << target.zMeters
                      << " reached " << controller.randomDemoReachedCount()
                      << " gave up " << controller.randomDemoGaveUpCount() << '\n';
        }
    }
    std::cout << "[dog] demo reached " << controller.randomDemoReachedCount()
              << " gave up " << controller.randomDemoGaveUpCount() << '\n';
    TEST_CHECK(!controller.hasNumericalError());
    TEST_CHECK(controller.randomDemoReachedCount() == 3);

    // Hard Lateral Shove Catch-Step Recovery: verify paws are NOT glued to initial coordinates when shoved
    // outside support, and instead take reactive catch-steps underneath the displaced body!
    {
        dog.reset();
        advance(120);
        dog.triggerCustomPush({0.0, 165.0, 0.0}, .24);
        bool sawCatchStep = false;
        for (int i = 0; i < 240; ++i) {
            dog.step(kFixedStepSeconds);
            sawCatchStep |= dog.isStepping();
        }
        std::cout << "[dog] hard shove catch-step: sawCatchStep=" << sawCatchStep
                  << " finalComY=" << dog.centerOfMass().positionMeters.y
                  << " paws=" << dog.groundedPawCount()
                  << " margin=" << dog.supportPolygon().stabilityMarginMeters << '\n';
        TEST_CHECK(!dog.hasError());
        TEST_CHECK(sawCatchStep);
        TEST_CHECK(dog.centerOfMass().positionMeters.y > .08);
        TEST_CHECK(dog.groundedPawCount() == 4);
        TEST_CHECK(dog.supportPolygon().isComInsideSupport);
        TEST_CHECK(dog.pelvisUpDotZ() > .95);

        // Shove while reared up on 2 hind legs: verify dog drops front paws to catch itself on 4 legs!
        dog.reset();
        dog.setLookTarget({1.1, .12, .98});
        for (int i = 0; i < 1500 && !dog.isHoldingTarget(); ++i) dog.step(kFixedStepSeconds);
        TEST_CHECK(dog.isHoldingTarget() && dog.groundedPawCount() == 2);
        dog.triggerCustomPush({0.0, 120.0, 0.0}, .20);
        bool caughtOnFourPaws = false;
        for (int i = 0; i < 240; ++i) {
            dog.step(kFixedStepSeconds);
            caughtOnFourPaws |= (dog.groundedPawCount() == 4);
        }
        TEST_CHECK(!dog.hasError());
        TEST_CHECK(caughtOnFourPaws);
    }

    // ExtremelyImpatient Stress Test: verify zero torso sinking & zero sideways tipping across 10 rapid random targets
    {
        controller.clearObstacles();
        TEST_CHECK(controller.handleClientMessageJson(R"({"type":"set_profile","preset":"ExtremelyImpatient"})").accepted);
        TEST_CHECK(controller.handleClientMessageJson(R"({"type":"update_parameters","handApproachSpeedMetersPerSecond":0.62})").accepted);
        controller.setRandomTargetDemoEnabled(true, 2026u);
        double minWalkPelvisZ = 1e9;
        double minWalkShoulderZ = 1e9;
        double minWalkUpDotZ = 1.0;
        for (int i = 0; i < 18000 && controller.randomDemoReachedCount() + controller.randomDemoGaveUpCount() < 10; ++i) {
            if (!controller.stepOnce()) break;
            const auto& d = controller.dogQuadruped();
            if (d.isWalkingActive() && d.rearUpPitchRadians() < .15 && d.sitDepthAlpha() < .15 && d.playBowDepthAlpha() < .15) {
                minWalkPelvisZ = std::min(minWalkPelvisZ, d.pelvisPositionWorld().z);
                minWalkShoulderZ = std::min(minWalkShoulderZ, d.rightShoulderPositionWorld().z);
                minWalkUpDotZ = std::min(minWalkUpDotZ, std::min(d.pelvisUpDotZ(), d.chestUpDotZ()));
            }
        }
        std::cout << "[dog] ExtremelyImpatient 10-target stress: reached=" << controller.randomDemoReachedCount()
                  << " gaveUp=" << controller.randomDemoGaveUpCount()
                  << " minWalkPelvisZ=" << minWalkPelvisZ
                  << " minWalkShoulderZ=" << minWalkShoulderZ
                  << " minWalkUpDotZ=" << minWalkUpDotZ << '\n';
        TEST_CHECK(!controller.hasNumericalError());
        TEST_CHECK(controller.randomDemoReachedCount() >= 8);
        TEST_CHECK(minWalkPelvisZ > .31);
        TEST_CHECK(minWalkShoulderZ > .32);
        TEST_CHECK(minWalkUpDotZ > .82);
    }

    TEST_CHECK(controller.handleClientMessageJson(R"({"type":"set_species","species":"human"})").accepted);
    TEST_CHECK(controller.bodyPose().segments.size() == FullBodyStandScenario::kBodyCount);
}

void testDogBreedProfiles() {
    using namespace human_sim;
    SimulationController controller(loadProjectConfig(), silentLogger());
    TEST_CHECK(controller.handleClientMessageJson(R"({"type":"set_species","species":"dog"})").accepted);
    const auto& dog = controller.dogQuadruped();

    struct BreedStats {
        double massKg{};
        double shoulderZ{};
        double bodyLen{};
        double maxReachZ{};
        double comForwardRatio{};
        double sprintPeakMps{};
        double pushPeakRollSin{};
        double pushLateralShift{};
    };
    auto measureBreed = [&](const char* preset) -> BreedStats {
        std::string err;
        TEST_CHECK(controller.applyDogProfilePreset(preset, err));
        // Settle standing balance for 1.5 s
        for (int i = 0; i < 180; ++i) TEST_CHECK(controller.stepOnce());
        TEST_CHECK(!controller.hasNumericalError());
        TEST_CHECK(dog.groundedPawCount() == 4);
        TEST_CHECK(dog.supportPolygon().isComInsideSupport);
        TEST_CHECK(dog.hindHockPositionWorld(false).z > 0.055 * dog.legLengthScale());
        TEST_CHECK(dog.hindHockPositionWorld(true).z > 0.055 * dog.legLengthScale());

        BreedStats st{};
        st.massKg = dog.centerOfMass().totalMassKg;
        st.shoulderZ = dog.shoulderHeightMeters();
        st.bodyLen = dog.bodyLengthMeters();
        st.maxReachZ = dog.maxReachHeightMeters();
        st.comForwardRatio = dog.centerOfMass().positionMeters.x / std::max(0.1, st.bodyLen);

        // Lateral push rollover resistance test (identical 70 N pulse for 0.18 s)
        const double baseY = dog.centerOfMass().positionMeters.y;
        controller.dogQuadrupedMutable().triggerCustomPush({0.0, 70.0, 0.0}, 0.18);
        for (int i = 0; i < 200; ++i) {
            TEST_CHECK(controller.stepOnce());
            st.pushLateralShift = std::max(st.pushLateralShift, std::abs(dog.centerOfMass().positionMeters.y - baseY));
            const double upDot = std::min(dog.pelvisUpDotZ(), dog.chestUpDotZ());
            st.pushPeakRollSin = std::max(st.pushPeakRollSin, std::sqrt(std::max(0.0, 1.0 - upDot * upDot)));
        }
        TEST_CHECK(!controller.hasNumericalError());
        TEST_CHECK(dog.pelvisUpDotZ() > 0.85);
        TEST_CHECK(dog.groundedPawCount() == 4);

        // 2.2 m Gallop/Trot sprint test
        TEST_CHECK(controller.applyDogProfilePreset(preset, err));
        agent::TaskSpecification sprintTask{};
        sprintTask.active = true;
        sprintTask.goal.action = agent::TaskAction::Touch;
        sprintTask.goal.initialTargetPositionMeters = {2.30, 0.0, 0.90 * st.shoulderZ};
        sprintTask.conditions.urgency = 0.96;
        sprintTask.conditions.allowRunning = true;
        controller.setTaskSpecification(sprintTask);
        for (int i = 0; i < 900 && controller.reachState() != ReachState::Holding && controller.reachState() != ReachState::Failed; ++i) {
            TEST_CHECK(controller.stepOnce());
            st.sprintPeakMps = std::max(st.sprintPeakMps, dog.horizontalComSpeedMetersPerSecond());
        }
        TEST_CHECK(!controller.hasNumericalError());
        TEST_CHECK(controller.reachState() == ReachState::Holding || dog.rightHandDistanceToTargetMeters() < 0.025);

        std::cout << "[breed:" << preset << "] mass=" << st.massKg << "kg shoulderZ=" << st.shoulderZ
                  << "m bodyLen=" << st.bodyLen << "m maxReachZ=" << st.maxReachZ
                  << "m comFwd=" << st.comForwardRatio << " sprintPeak=" << st.sprintPeakMps
                  << "m/s pushShift=" << st.pushLateralShift << "m tipDist=" << dog.rightHandDistanceToTargetMeters()
                  << " paws=" << dog.groundedPawCount() << " margin=" << dog.supportPolygon().stabilityMarginMeters
                  << " com=(" << dog.centerOfMass().positionMeters.x << "," << dog.centerOfMass().positionMeters.y << ")"
                  << " state=" << reachStateToString(controller.reachState()) << '\n';
        return st;
    };

    const auto stdDog = measureBreed("StandardDog");
    const auto largeDog = measureBreed("LargeDog");
    const auto smallDog = measureBreed("SmallDog");
    const auto dachshund = measureBreed("Dachshund");
    const auto bulldog = measureBreed("Bulldog");

    // 1. Morphological & mass hierarchy checks
    TEST_CHECK(largeDog.massKg > bulldog.massKg && bulldog.massKg > dachshund.massKg && dachshund.massKg > smallDog.massKg);
    TEST_CHECK(largeDog.shoulderZ > stdDog.shoulderZ && stdDog.shoulderZ > bulldog.shoulderZ &&
               bulldog.shoulderZ > smallDog.shoulderZ && smallDog.shoulderZ > dachshund.shoulderZ);
    // Dachshund has shorter legs than SmallDog & StandardDog, yet a LONGER body than StandardDog & Bulldog!
    TEST_CHECK(dachshund.bodyLen > stdDog.bodyLen && dachshund.bodyLen > bulldog.bodyLen && dachshund.bodyLen > smallDog.bodyLen * 1.8);
    // Bulldog's massive chest & blocky head shift standing COM distinctly forward compared to StandardDog
    TEST_CHECK(bulldog.comForwardRatio > stdDog.comForwardRatio + 0.03);

    // 2. Froude locomotion speed & lateral stability physics checks
    TEST_CHECK(largeDog.sprintPeakMps > stdDog.sprintPeakMps && stdDog.sprintPeakMps > smallDog.sprintPeakMps);
    TEST_CHECK(stdDog.sprintPeakMps > bulldog.sprintPeakMps);
    // Wide-stanced heavy Bulldog resists the 70 N lateral push far more solidly than light SmallDog
    TEST_CHECK(bulldog.pushLateralShift < smallDog.pushLateralShift * 0.55);

    // 3. Breed-specific high-reach & "Dachshund Long-Body Meerkat Rear-Up" verification
    auto runHighReach = [&](const char* preset, double targetX, double targetZ) -> std::pair<bool, double> {
        std::string err;
        TEST_CHECK(controller.applyDogProfilePreset(preset, err));
        TEST_CHECK(controller.setReachTarget(1, targetX, 0.08, targetZ).accepted);
        double maxPitch = 0.0;
        double marginAtMaxPitch = 0.0;
        double minTipDist = 1e9;
        std::size_t pawsAtMaxPitch = 0;
        bool held = false;
        for (int i = 0; i < 1400; ++i) {
            TEST_CHECK(controller.stepOnce());
            minTipDist = std::min(minTipDist, dog.rightHandDistanceToTargetMeters());
            if (dog.rearUpPitchRadians() > maxPitch) {
                maxPitch = dog.rearUpPitchRadians();
                marginAtMaxPitch = dog.supportPolygon().stabilityMarginMeters;
                pawsAtMaxPitch = dog.groundedPawCount();
            }
            if (controller.reachState() == ReachState::Holding ||
                (dog.hasLookTarget() && dog.rightHandDistanceToTargetMeters() < 0.025 && !dog.isWalkingActive())) {
                held = true;
                break;
            }
            if (controller.reachState() == ReachState::Failed) break;
        }
        std::cout << "[highRun:" << preset << " z=" << targetZ << "] held=" << held
                  << " maxPitch=" << maxPitch << " marginAtPeak=" << marginAtMaxPitch << " pawsAtPeak=" << pawsAtMaxPitch
                  << " minTipDist=" << minTipDist
                  << " sh=(" << dog.rightShoulderPositionWorld().x << "," << dog.rightShoulderPositionWorld().y << "," << dog.rightShoulderPositionWorld().z << ")"
                  << " tip=(" << dog.rightHandTipPositionWorld().x << "," << dog.rightHandTipPositionWorld().y << "," << dog.rightHandTipPositionWorld().z << ")"
                  << " state=" << reachStateToString(controller.reachState()) << '\n';
        TEST_CHECK(!controller.hasNumericalError());
        return {held, maxPitch};
    };

    // At z = 0.98 m: LargeDog & StandardDog succeed (with LargeDog needing less rear-up pitch),
    // whereas SmallDog and front-heavy Bulldog physically cannot reach 0.98 m and cleanly give up!
    const auto [large98, largePitch98] = runHighReach("LargeDog", 0.72, 0.98);
    const auto [std98, stdPitch98] = runHighReach("StandardDog", 0.58, 0.98);
    const auto [small98, smallPitch98] = runHighReach("SmallDog", 0.45, 0.98);
    const auto [bull98, bullPitch98] = runHighReach("Bulldog", 0.52, 0.98);
    std::cout << "[highReach z=0.98m] Large=" << large98 << "(pitch=" << largePitch98
              << ") Std=" << std98 << "(pitch=" << stdPitch98
              << ") Small=" << small98 << " Bulldog=" << bull98 << '\n';
    TEST_CHECK(large98 && std98);
    TEST_CHECK(largePitch98 < stdPitch98);
    TEST_CHECK(!small98 && !bull98);

    // At z = 0.79 m (placed at x = 0.95 m cleanly ahead of both breeds):
    // SmallDog (shoulder 0.28m, short body) cannot reach 0.79 m,
    // whereas Dachshund (even shorter legs 0.25m, but long 1.28x trunk!) rears up into a meerkat posture and reaches 0.79 m!
    const auto [small79, smallPitch79] = runHighReach("SmallDog", 0.95, 0.79);
    const auto [dach79, dachPitch79] = runHighReach("Dachshund", 0.95, 0.79);
    std::cout << "[meerkat z=0.79m] Small=" << small79 << " Dachshund=" << dach79 << "(pitch=" << dachPitch79 << ")\n";
    TEST_CHECK(!small79);
    TEST_CHECK(dach79 && dachPitch79 > 0.75);

    // Low Play-Bow & Multi-target Random Demo stability across Dachshund & Bulldog
    for (const char* breed : {"Dachshund", "Bulldog", "SmallDog", "LargeDog"}) {
        std::string err;
        TEST_CHECK(controller.applyDogProfilePreset(breed, err));
        const double lowZ = std::max(0.08, 0.42 * dog.shoulderHeightMeters());
        TEST_CHECK(controller.setReachTarget(2, 0.65, -0.10, lowZ).accepted);
        bool lowReached = false;
        double minTipDist = 1e9;
        for (int i = 0; i < 1000; ++i) {
            TEST_CHECK(controller.stepOnce());
            minTipDist = std::min(minTipDist, dog.rightHandDistanceToTargetMeters());
            if (controller.reachState() == ReachState::Holding || dog.rightHandDistanceToTargetMeters() < 0.025) {
                lowReached = true;
                break;
            }
        }
        std::cout << "[lowBow:" << breed << "] lowZ=" << lowZ << " reached=" << lowReached
                  << " minTipDist=" << minTipDist << " state=" << reachStateToString(controller.reachState()) << '\n';
        TEST_CHECK(!controller.hasNumericalError());
        TEST_CHECK(lowReached);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--dog") {
        testDogQuadruped();
        testDogBreedProfiles();
        return human_sim::test::finishTestSuite("Dog quadruped");
    }
    std::cout << "Running Phase 2B..2F, Phase 3..9, Phase A..I & Phase J tests...\n";

    testRigidBodyBoxInertiaAndFreeFall();
    testBoxFallsLandsAndSettles();
    testBoxRestsFlatAfterSettling();
    testScenarioDeterministicReset();
    testNumericalGuardStopsOnSpeedLimit();
    testInvalidPhysicsConfigRejected();
    testOffCenterForceTorqueAndRotation();
    testDropScenarioOffCenterForcePulse();
    testPassivePendulumSwingAndLimits();
    testPendulumPdMotorConvergesTo30Degrees();
    testSingleLegJointsAndFootContact();
    testLowerBodyComSupportPolygonAndLoads();
    testFullBodyUpright35SecondsAndLateralPushRecovery();
    testGazeHeadAndChestSequentialTracking();
    testStandingRightArmReachAndHolding();
    testSingleStepRightAndLeftFoot();
    testContinuousWalkingToStandingTargetAndStabilize();
    testPhase8FullSequenceWalkAndReachTarget2_0_0_4_1_2();
    testPhase9TimeoutParameterUpdateRecordingReplayAndPerformance();
    testPhasesAToICognitiveAgentAndFinalScenario();
    testPhaseJIndividualHumanProfilesAndCapabilities();
    testSequentialTenRandomTargetsAndUnreachableGiveUp();
    testSmoothWalkJogAndRunGaits();
    testDogQuadruped();
    testDogBreedProfiles();

    return human_sim::test::finishTestSuite("Phase 2B..2F, Phase 3..9, Phase A..I & Phase J");
}
