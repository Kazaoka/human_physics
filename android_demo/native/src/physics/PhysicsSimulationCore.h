#pragma once

#include <android/asset_manager.h>
#include <cstdint>
#include <mutex>
#include <vector>

#include "bridge/SimulationBridge.h"
#include "physics/MlpPolicy.h"

namespace hpd {

// 100% zero-animation, pure C++20 articulated rigid-body + active balance humanoid simulator.
// Every joint angle, foot step, stumble, fall, get-up, and earthquake brace emerges at 120 Hz
// from physical forces, impulses, capture-point balance control, and joint PD muscle torques.
class PhysicsSimulationCore : public ISimulationCore {
public:
    explicit PhysicsSimulationCore(AAssetManager* assets = nullptr);

    void Step(float fixedDt) override;
    void WriteSnapshot(SimulationSnapshot& outSnapshot) override;

    void SpawnAgent(Vec3 position) override;
    void RemoveLastAgent() override;
    void SetGlobalTarget(Vec3 worldPos) override;
    void ClearTarget() override;
    void ThrowBallAtAgent(int targetAgentId, Vec3 spawnPos, Vec3 initialVelocity) override;
    void TriggerEarthquake(float intensity) override;
    void SetFloorFriction(float friction) override;
    void SetGravityVector(Vec3 gravity) override;

    bool ArePoliciesLoaded() const { return ampPolicy_.IsLoaded() && getupPolicy_.IsLoaded(); }

private:
    enum class BalanceState {
        Upright,      // Walking / seeking / standing with active capture-point balance
        Bracing,      // Surviving earthquake or medium impact (wide stance, crouch, counter-torque)
        StumbleStep,  // Taking reactive recovery step to catch falling COM
        Fallen,       // Physically lying on floor after balance failure
        GetUpPush,    // Phase 1: rolling/tucking hands & feet under COM
        GetUpSquat,   // Phase 2: both-feet squat upward extension drive to standing
    };

    struct Agent {
        int id = 0;
        // Root rigid-body linear state
        Vec3 pos{};
        Vec3 vel{};
        float yaw = 0.0f;
        float yawVel = 0.0f;

        // Inverted-pendulum upper-body balance dynamics (local frame: +pitch forward, +roll right-drop)
        float tiltPitch = 0.0f;
        float tiltRoll = 0.0f;
        float pitchVel = 0.0f;
        float rollVel = 0.0f;
        float crouch = 0.0f;
        float crouchVel = 0.0f;
        float stanceWidth = 0.105f;

        // Active gait & reactive state
        float walkPhase = 0.0f;
        float targetSpeed = 1.25f;
        float stateTimer = 0.0f;
        float fallDirPitch = 1.0f; // +1 prone, -1 supine
        float impactEnergy = 0.0f;
        float torqueStress[kBoneCount]{};

        // Live 33-DOF neural policy state (exact phc_humanoid.xml joint ordering)
        static constexpr int kActDim = 33;
        float qpos[kActDim]{};
        float qvel[kActDim]{};
        float prevAct[kActDim]{};
        float filtAct[kActDim]{};
        float ctrlAccum = 0.0f;
        float lastActMag = 0.0f;
        bool usingGetupPolicy = false;

        // World-space desired recovery goal / wandering
        Vec3 wanderGoal{};
        float wanderTimer = 0.0f;
        BalanceState state = BalanceState::Upright;

        // Foot contact edge detection
        bool prevRightDown = false;
        bool prevLeftDown = false;

        // Output render snapshot
        AgentRenderData render;
    };

    struct Ball {
        int id = 0;
        Vec3 pos{};
        Vec3 vel{};
        Quat rot = Quat::identity();
        Vec3 angVel{};
        float radius = 0.14f;
        float life = 0.0f;
        bool active = false;
    };

    void SolveAgentPhysics(Agent& a, float dt, float quakeAx, float quakeAz, int& reachedCount);
    void RunPolicyControl(Agent& a, float dt);
    void BuildArticulatedPose(Agent& a, float dt, float quakeVisualY);
    void EmitEvent(const Vec3& pos, const Vec3& normal, float impulse, int type);
    float NextRand01();

    uint64_t policyCallCount_ = 0;
    float lastPolicyLogTime_ = 0.0f;
    float lastAvgActMag_ = 0.0f;

    std::mutex commandMutex_;
    std::vector<Agent> agents_;
    std::vector<Ball> balls_;
    std::vector<ParticleEmitEvent> pendingEvents_;

    MlpPolicy ampPolicy_;
    MlpPolicy getupPolicy_;

    bool targetActive_ = false;
    Vec3 targetPos_{};
    float targetPulse_ = 0.0f;

    float floorFriction_ = 1.0f;
    Vec3 gravity_{0.0f, -9.81f, 0.0f};
    float quakeIntensity_ = 0.0f;
    float quakeTimer_ = 0.0f;
    float quakeOffsetY_ = 0.0f;

    uint64_t frameIndex_ = 0;
    double simTime_ = 0.0;
    int nextAgentId_ = 1;
    int nextBallId_ = 1;
    uint32_t rngState_ = 0x9E3779B9u;
};

} // namespace hpd
