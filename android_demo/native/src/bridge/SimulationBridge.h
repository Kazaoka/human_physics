#pragma once

#include <cstdint>
#include <vector>

#include "math/MathTypes.h"

namespace hpd {

// Standard 16-body human bone topology matching the production physics engine
enum BoneIndex : int {
    kBonePelvis = 0,
    kBoneSpine = 1,
    kBoneChest = 2,
    kBoneHead = 3,
    kBoneRUpperArm = 4,
    kBoneRForearm = 5,
    kBoneRHand = 6,
    kBoneLUpperArm = 7,
    kBoneLForearm = 8,
    kBoneLHand = 9,
    kBoneRThigh = 10,
    kBoneRShin = 11,
    kBoneRFoot = 12,
    kBoneLThigh = 13,
    kBoneLShin = 14,
    kBoneLFoot = 15,
    kBoneCount = 16
};

enum class AgentBehaviorState : int {
    IDLE_LOOK_AROUND = 0,
    WANDER_SLOW = 1,
    SOCIAL_AVOIDANCE = 2,
    MOVE_TO_USER_TARGET = 3,
    STUMBLE = 4,
    FALLEN = 5,
    GETTING_UP = 6,
};

struct AgentRenderData {
    int id = -1;
    AgentBehaviorState state = AgentBehaviorState::IDLE_LOOK_AROUND;
    Vec3 rootPosition{};
    Vec3 centerOfMass{};
    std::vector<Mat4> boneTransforms;      // Full-body world transforms (size = kBoneCount)
    std::vector<float> muscleActivations;  // Per-bone torque/load in [0.0, 1.0] for X-Ray glow
    bool leftFootGrounded = false;
    bool rightFootGrounded = false;
    Vec3 leftFootPos{};
    Vec3 rightFootPos{};
    Vec3 chestCenter{};
    float heightScale = 1.0f;
    float widthScale = 1.0f;
    int archetypeIndex = 0; // 0=Standard, 1=TallLean, 2=Petite, 3=Athletic, 4=Stocky, 5=TallBroad
    Vec3 shirtColor{0.30f, 0.48f, 0.72f};
};

struct BallRenderData {
    int id = -1;
    Vec3 position{};
    Quat rotation{};
    float radius = 0.14f;
    bool active = false;
};

struct TargetMarkerData {
    bool active = false;
    Vec3 position{};
    float pulsePhase = 0.0f;
};

enum ParticleEventType : int {
    kParticleDust = 0,
    kParticleSpark = 1,
    kParticleSlipSmoke = 2,
};

struct ParticleEmitEvent {
    Vec3 position{};
    Vec3 normal{0.0f, 1.0f, 0.0f};
    float impulse = 1.0f;
    int type = kParticleDust;
};

struct SimulationSnapshot {
    uint64_t frameIndex = 0;
    double simTimeSeconds = 0.0;
    float floorFriction = 1.0f;
    float earthquakeVisualOffset = 0.0f;
    Vec3 gravityVector{0.0f, -9.81f, 0.0f};
    std::vector<AgentRenderData> agents;
    std::vector<BallRenderData> balls;
    TargetMarkerData targetMarker;
    std::vector<ParticleEmitEvent> particleEvents;
};

// Pure virtual boundary between Platform/Renderer and Physics/RL core.
// Later replaced directly by the production C++ MuJoCo/AMP/GetUp core.
class ISimulationCore {
public:
    virtual ~ISimulationCore() = default;

    virtual void Step(float fixedDt) = 0;
    virtual void StepSimulation(float dt) { Step(dt); }
    virtual void WriteSnapshot(SimulationSnapshot& outSnapshot) = 0;

    // Input events (Platform / UI -> Simulation Core)
    virtual void SpawnAgent(Vec3 position) = 0;
    virtual void RemoveLastAgent() = 0;
    virtual void SetGlobalTarget(Vec3 worldPos) = 0;
    virtual void ClearTarget() = 0;
    virtual void ThrowBallAtAgent(int targetAgentId, Vec3 spawnPos, Vec3 initialVelocity) = 0;
    virtual void TriggerFloorImpulse(Vec3 worldImpulse) = 0;
    virtual void TriggerEarthquake(float intensity) { TriggerFloorImpulse({0.0f, intensity * 8.0f, 0.0f}); }
    virtual void SetFloorFriction(float friction) = 0;
    virtual void SetGravityVector(Vec3 gravity) = 0;
    virtual void GatherAllToCenter() {}
    virtual void SetRunMode(bool /*enabled*/) {}
    virtual void SetLocomotionMode(int mode) { SetRunMode(mode > 0); }
    virtual void TriggerJump(int /*agentId*/, int /*style*/ = -1) {}
    virtual void OnResume() {}
};

} // namespace hpd
