#pragma once

#include <mutex>
#include <vector>

#include "bridge/SimulationBridge.h"

namespace hpd {

// Self-contained procedural multi-agent mock implementing ISimulationCore.
// Used for end-to-end Android/Vulkan/interaction verification prior to integrating the real RL+physics core.
class MockSimulationCore final : public ISimulationCore {
public:
    MockSimulationCore();

    void Step(float fixedDt) override;
    void WriteSnapshot(SimulationSnapshot& outSnapshot) override;

    void SpawnAgent(Vec3 position) override;
    void RemoveLastAgent() override;
    void SetGlobalTarget(Vec3 worldPos) override;
    void ClearTarget() override;
    void ThrowBallAtAgent(int targetAgentId, Vec3 spawnPos, Vec3 initialVelocity) override;
    void TriggerFloorImpulse(Vec3 worldImpulse) override { TriggerEarthquake(clampf(worldImpulse.length() / 12.0f, 0.2f, 1.0f)); }
    void TriggerEarthquake(float intensity) override;
    void SetFloorFriction(float friction) override;
    void SetGravityVector(Vec3 gravity) override;

private:
    enum class AgentState : int {
        CalmWalk = 0,
        SeekTarget = 1,
        Stumble = 2,
        Fallen = 3,
        GetUp = 4,
        FallingSpawn = 5
    };

    struct Agent {
        int id = 0;
        Vec3 pos{};
        Vec3 vel{};
        float yaw = 0.0f;
        float walkPhase = 0.0f;
        float speed = 1.35f;
        AgentState state = AgentState::CalmWalk;
        float stateTimer = 0.0f;
        float fallPitch = 0.0f;
        float fallDirYaw = 0.0f;
        Vec3 wanderGoal{};
        float wanderTimer = 0.0f;
        float impactEnergy = 0.0f;
        bool prevLeftDown = false;
        bool prevRightDown = false;
        AgentRenderData render{};
    };

    struct Ball {
        int id = 0;
        Vec3 pos{};
        Vec3 vel{};
        Quat rot = Quat::identity();
        Vec3 angVel{0.0f, 0.0f, 0.0f};
        float radius = 0.14f;
        float life = 0.0f;
        bool active = false;
    };

    void BuildPose(Agent& a, float simTime, float quakeY);
    void EmitEvent(const Vec3& pos, const Vec3& normal, float impulse, int type);
    float NextRand01();

    std::mutex commandMutex_;
    std::vector<Agent> agents_;
    std::vector<Ball> balls_;
    std::vector<ParticleEmitEvent> pendingEvents_;

    bool targetActive_ = false;
    Vec3 targetPos_{};
    float targetPulse_ = 0.0f;

    float floorFriction_ = 1.0f;
    Vec3 gravity_{0.0f, -9.81f, 0.0f};
    float quakeIntensity_ = 0.0f;
    float quakeTimer_ = 0.0f;
    float quakeOffsetY_ = 0.0f;

    double simTime_ = 0.0;
    uint64_t frameIndex_ = 0;
    int nextAgentId_ = 1;
    int nextBallId_ = 1;
    uint32_t rngState_ = 0x12345678u;
};

} // namespace hpd
