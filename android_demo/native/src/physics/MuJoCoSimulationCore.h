#pragma once

#ifdef __ANDROID__
#include <android/asset_manager.h>
#endif
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "bridge/SimulationBridge.h"
#include "mujoco/mujoco.h"
#include "physics/MlpPolicy.h"

namespace hpd {

// 100% Pure MuJoCo 4.1.0 Rigid-Body Contact Physics + Live Neural Policy Core.
// ZERO animation data, ZERO scripted falls/stumbles/get-ups, ZERO fake states.
// Every joint angle, collision impulse, balance recovery, knockdown, and hand-assisted
// get-up emerges directly from MuJoCo implicitfast Newton LCP + AMPW/GETW inference.
class MuJoCoSimulationCore : public ISimulationCore {
public:
    static constexpr int kMaxAgents = 32;
    static constexpr int kMaxBalls = 48;
    static constexpr int kActDim = 33;
    static constexpr int kKpSites = 10;

#ifdef __ANDROID__
    explicit MuJoCoSimulationCore(AAssetManager* assets);
#endif
    explicit MuJoCoSimulationCore(const std::string& assetDir);
    ~MuJoCoSimulationCore() override;

    void Step(float fixedDt) override;
    void WriteSnapshot(SimulationSnapshot& outSnapshot) override;

    void SpawnAgent(Vec3 position) override;
    void RemoveLastAgent() override;
    void SetGlobalTarget(Vec3 worldPos) override;
    void ClearTarget() override;
    void SetLockedAgent(int agentId);
    void ThrowBallAtAgent(int targetAgentId, Vec3 spawnPos, Vec3 initialVelocity) override;
    void TriggerFloorImpulse(Vec3 worldImpulse) override;
    void TriggerEarthquake(float intensity) override;
    void SetFloorFriction(float friction) override;
    void SetGravityVector(Vec3 gravity) override;
    void GatherAllToCenter() override;
    void SetRunMode(bool enabled) override;
    void SetLocomotionMode(int mode) override;
    void TriggerJump(int agentId, int style = -1) override;
    void OnResume() override;

private:
    struct AgentSlot {
        bool active = false;
        int id = 0;
        int qposAdr = 0;
        int qvelAdr = 0;
        int actAdr = 0;
        int bodyIds[kBoneCount]{};
        int siteIds[kKpSites]{};
        int treeId = -1;
        std::vector<int> geomIds;

        float prevAct[kActDim]{};
        float filtAct[kActDim]{};
        float maxForce[kActDim]{};

        bool inGetup = false;
        bool hardImpact = false;
        bool postGetup = false;       // true strictly after GETTING_UP exit -> recovery_r3 (32/32 kicks, 0.26s settle!)
        int getupVariant = 0;         // 0=calm_v5, 1=crisp_r90, 2=subdued_v6 (chosen per fall for natural diversity)
        int getupRetryCount = 0;      // falls back to calm_v5/crisp_r90 on consecutive re-fall for rock-solid safety
        float getupTimer = 0.0f;      // switches get-up variant & yaw goal if stuck > 4.0s
        int getupSwitchCount = 0;
        float getupYawShift = 0.0f;
        float heightScale = 1.0f;
        float widthScale = 1.0f;
        Vec3 shirtColor{0.30f, 0.50f, 0.78f};
        bool gatherActive = false;
        float gatherGoalX = 0.0f;
        float gatherGoalY = 0.0f;
        float gatherTimer = 0.0f;
        bool useRunPolicy = false;
        bool useSprintPolicy = false;
        float runRampTimer = 0.0f;
        float hardImpactTimer = 0.0f;
        float wideStanceHold = 0.0f;  // hands off frozen wide-stance STUMBLE -> single-step narrow / recoveryPolicy_!
        float sprintDecelTimer = 0.0f; // 0.50s gradual 2.0*hS decel before stopPolicy_ when leaving SPRINT
        float jogDecelTimer = 0.0f;    // 0.14s gradual 1.25*hS decel before stopPolicy_ when leaving JOG
        float stopStyle = 0.0f;        // v2.14.0 stop_v6 style: 0.0=Crisp-Plant, 0.5=Deep-Knee Lunge, 1.0=Check-Turn
        float stopYawGoal = 0.0f;      // target facing yaw for stop_v6 (allows quarter-turn check-stop!)
        // Pure-physics unilateral weight-shift -> single lifted swing step wide->narrow (narrowPolicy_ RL + PD fallback)
        int narrowPhase = 0;           // 0=off, 1=active (RL or PD P1), 2=PD P2 fallback
        float narrowTimer = 0.0f;
        float narrowCalmTimer = 0.0f;  // requires 0.30s bilateral 50/50 calm dwell before IDLE_PD handoff
        float narrowSide = 1.0f;       // +1=L stance/R swing, -1=R stance/L swing
        float narrowYaw0 = 0.0f;
        float narrowSwHx0 = 0.0f;      // captured swing hip_x on Phase 1->2 entry for lift-first arc
        float narrowCooldown = 0.0f;   // cooldown after getup/abort/finish to prevent oscillation
        float narrowPrevSwLat = 0.0f;
        bool narrowPrevSwLatValid = false;
        // Pure-physics Anticipatory Postural Adjustment (APA) for natural Gait Initiation (0.20s * max(1, wS))
        bool apaPending = false;
        float apaTimer = 0.0f;
        float apaDur = 0.20f;
        float apaSide = 1.0f;
        AgentBehaviorState behavior = AgentBehaviorState::IDLE_LOOK_AROUND;
        float stateTimer = 4.5f;
        float stumbleTimer = 0.0f;
        float settleTimer = 0.0f;
        float crouch = 0.0f; // compliant knee/hip flexion while balance settles (0=upright, 0.5=~9deg soft bend)
        float lookTimer = 1.5f;
        float lookYawOffset = 0.0f;
        float lookPitchOffset = 0.0f;
        float lookYawSmooth = 0.0f;
        float lookPitchSmooth = 0.0f;
        float breathPhase = 0.0f;
        float wanderGoalX = 0.0f;
        float wanderGoalY = 0.0f;
        float wanderTimer = 0.0f;
        float targetSpeed = 0.75f;
        float targetYaw = 0.0f;
        // 3-stage human orienting sequence (gaze -> head/trunk -> body turn & departure)
        bool orientActive = false;
        float orientTimer = 0.0f;
        float orientGoalYaw = 0.0f;
        float orientSpeedRamp = 1.0f;
        float orientHeadYaw = 0.0f;
        // Walk pivot-then-straight hysteresis (W6: 8/8 arrivals, avgLat=0.31m, zero orbiting!)
        bool walkPivoting = false;
        float walkRamp = 0.0f;
        // Shuffle escalation detector: routes rare >=2 consecutive <=30cm STUMBLE steps to impactPolicy_
        bool shufRightAir = false;
        bool shufLeftAir = false;
        float shufLastX = 0.0f;
        float shufLastY = 0.0f;
        float shufLastTime = -10.0f;
        int shufStreak = 0;
        bool shufEscalate = false;
        // Pure-physics diverse jumps (0=HURDLE, 1=VERTICAL, 2=TUCK, 3=BROAD, 4=SPIN180; zero fake boost!)
        bool jumping = false;
        bool jumpHadAir = false;
        int jumpStyle = 0;
        float jumpTimer = 0.0f;
        float jumpCooldown = 0.0f;
        float jumpCmdSpeed = 1.5f;
        float jumpTargetYaw = 0.0f;
        int jumpObstacleId = -1;
        bool prevRightDown = false;
        bool prevLeftDown = false;

        AgentRenderData render;
    };

    struct BallSlot {
        bool active = false;
        int id = 0;
        int qposAdr = 0;
        int qvelAdr = 0;
        int geomId = -1;
        int treeId = -1;
        float radius = 0.145f;
        float life = 0.0f;
    };

    void WakeTree(int treeId, bool neverSleep);
    void SleepTree(int treeId);
    void SyncSleepArrays();
    void InitSceneAndStartupAgents();
    bool BuildMultiAgentScene();
    void ResetAgentPose(AgentSlot& a, float x, float y, float z, float yaw);
    void ParkAgent(AgentSlot& a, int slotIdx);
    void ParkBall(BallSlot& b, int slotIdx);
    void BeginCalmStop(AgentSlot& a, float curBodyYaw, float curSpd, float stateTimerSec, float settleSec);
    void RunAgentPolicy(AgentSlot& a);
    void EmitEvent(const Vec3& pos, const Vec3& normal, float impulse, int type);
    float NextRand01();

    std::mutex mutex_;
    mjModel* m_ = nullptr;
    mjData* d_ = nullptr;
    MlpPolicy ampPolicy_;
    MlpPolicy runPolicy_;
    MlpPolicy sprintPolicy_;
    MlpPolicy stopPolicy_;
    MlpPolicy narrowPolicy_;        // 149D AMPW pure-physics single-step wide->narrow weight-shift-and-close
    MlpPolicy idlePolicy_;
    MlpPolicy recoveryPolicy_;
    MlpPolicy impactPolicy_;
    MlpPolicy jumpPolicy_;          // 149D AMPW pure-physics forward/run hurdle jump over fallen agents
    MlpPolicy getupPolicy_;         // calm_v5 (default, 50/50 FSM, qa_med=65.7)
    MlpPolicy getupCrispPolicy_;    // crisp_r90 (50/50 FSM, fast 0.30s settle)
    MlpPolicy getupSubduedPolicy_;  // subdued_v6 (144/144, qa_med=45.6 [-47%], ultra-quiet)

    std::vector<AgentSlot> agents_;
    std::vector<BallSlot> balls_;
    std::vector<ParticleEmitEvent> pendingEvents_;

    bool targetActive_ = false;
    bool runMode_ = false;
    int locoMode_ = 0; // 0=Walk, 1=Jog (run_policy.bin), 2=Sprint (sprint_policy.bin)
    int autoJumpCycle_ = 0;
    int lockedAgentId_ = -1;
    Vec3 targetPos_{}; // Vulkan world (X left, Y up, Z fwd)
    float targetPulse_ = 0.0f;

    float floorFriction_ = 1.0f;
    Vec3 baseGravity_{0.0f, -9.81f, 0.0f};
    // Elastic 3-axis spring-floor state for direct back-tap vibration (no camera shake!)
    Vec3 floorDisp_{};
    Vec3 floorVel_{};
    float quakeIntensity_ = 0.0f;
    float quakeTimer_ = 0.0f;
    float quakeOffsetY_ = 0.0f;

    float stepAccum_ = 0.0f;
    int controlTick_ = 0;
    uint64_t frameIndex_ = 0;
    uint64_t policyCalls_ = 0;
    double simTime_ = 0.0;
    float lastLogTime_ = 0.0f;
    int nextAgentId_ = 1;
    int nextBallId_ = 1;
    uint32_t rngState_ = 0x51F2A3B7u;
};

} // namespace hpd
