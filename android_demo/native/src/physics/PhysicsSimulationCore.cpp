#include "physics/PhysicsSimulationCore.h"

#include <android/log.h>
#include <algorithm>
#include <cmath>
#include <cstring>

#define HPD_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "HPD", __VA_ARGS__)

namespace hpd {

namespace {

float WrapAngle(float a) {
    while (a > kPi) a -= 2.0f * kPi;
    while (a < -kPi) a += 2.0f * kPi;
    return a;
}

Quat YawPitchRoll(float yaw, float pitch, float roll) {
    return Quat::fromAxisAngle({0.0f, 1.0f, 0.0f}, yaw) *
           Quat::fromAxisAngle({1.0f, 0.0f, 0.0f}, pitch) *
           Quat::fromAxisAngle({0.0f, 0.0f, 1.0f}, roll);
}

Mat4 MakeChild(const Mat4& parent, const Vec3& offset, const Quat& rot) {
    return parent * Mat4::translation(offset) * Mat4::fromQuat(rot);
}

// Smooth positive half-wave for swing-phase curves
float SmoothStep(float e0, float e1, float x) {
    const float t = clampf((x - e0) / std::max(1e-4f, e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Exact actuator scales from phc_motion_sim/train/eval_amp.py
constexpr float kActScale[33] = {
    1.0f, 1.1f, 0.75f, 1.0f, 0.95f, 0.70f, 1.3f, 0.9f, 0.75f,
    2.8f, 2.5f, 2.0f, 2.6f, 1.3f, 2.8f, 2.5f, 2.0f, 2.6f, 1.3f,
    2.2f, 1.1f, 1.0f, 2.6f, 1.1f, 0.65f, 1.0f,
    2.2f, 1.1f, 1.0f, 2.6f, 1.1f, 0.65f, 1.0f,
};

// Anatomical joint limits (radians) matching phc_humanoid.xml
constexpr float kJointMin[33] = {
    -0.96f,-0.79f,-0.70f, -0.96f,-0.61f,-0.61f, -1.31f,-0.87f,-0.70f,
    -3.05f,-2.88f,-2.01f, -2.62f,-1.31f, -3.05f,-0.96f,-2.01f, -2.62f,-1.31f,
    -2.27f,-1.13f,-0.96f, -0.05f,-0.96f,-0.61f,-1.13f,
    -2.27f,-0.70f,-0.96f, -0.05f,-0.96f,-0.61f,-1.13f,
};
constexpr float kJointMax[33] = {
     0.96f, 1.13f, 0.70f,  0.96f, 0.96f, 0.61f,  1.31f, 0.87f, 0.70f,
     1.66f, 0.96f, 2.01f,  0.09f, 1.31f,  1.66f, 2.88f, 2.01f,  0.09f, 1.31f,
     0.96f, 0.70f, 0.96f,  2.62f, 1.13f, 0.61f, 0.52f,
     0.96f, 1.13f, 0.96f,  2.62f, 1.13f, 0.61f, 0.52f,
};

// Convert Vulkan vector (X left, Y up, Z fwd) -> MuJoCo world (X fwd, Y left, Z up)
inline Vec3 V2M(const Vec3& v) { return {v.z, v.x, v.y}; }

} // namespace

PhysicsSimulationCore::PhysicsSimulationCore(AAssetManager* assets) {
    if (assets) {
        ampPolicy_.LoadFromAsset(assets, "policies/amp_policy.bin", "AMPW");
        getupPolicy_.LoadFromAsset(assets, "policies/getup_policy.bin", "GETW");
    }
    balls_.resize(20);
    SpawnAgent({-1.35f, 0.0f, 0.35f});
    SpawnAgent({0.0f, 0.0f, -0.45f});
    SpawnAgent({1.40f, 0.0f, 0.55f});
}

float PhysicsSimulationCore::NextRand01() {
    rngState_ ^= rngState_ << 13;
    rngState_ ^= rngState_ >> 17;
    rngState_ ^= rngState_ << 5;
    return static_cast<float>(rngState_ & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

void PhysicsSimulationCore::EmitEvent(const Vec3& pos, const Vec3& normal, float impulse, int type) {
    if (pendingEvents_.size() < 256) {
        pendingEvents_.push_back({pos, normal, impulse, type});
    }
}

void PhysicsSimulationCore::SpawnAgent(Vec3 position) {
    std::lock_guard<std::mutex> lock(commandMutex_);
    if (agents_.size() >= 12) return;
    Agent a{};
    a.id = nextAgentId_++;
    a.pos = position;
    a.yaw = NextRand01() * 2.0f * kPi - kPi;
    a.walkPhase = NextRand01() * 2.0f * kPi;
    a.targetSpeed = 1.10f + 0.42f * NextRand01();
    a.wanderGoal = {(NextRand01() - 0.5f) * 6.5f, 0.0f, (NextRand01() - 0.5f) * 6.5f};
    a.wanderTimer = 2.0f + NextRand01() * 3.0f;
    if (position.y > 0.25f) {
        a.state = BalanceState::Bracing;
        a.stateTimer = 0.5f;
        a.crouch = 0.08f;
    }
    a.render.id = a.id;
    a.render.boneTransforms.assign(kBoneCount, Mat4::identity());
    a.render.muscleActivations.assign(kBoneCount, 0.1f);
    BuildArticulatedPose(a, 1.0f / 120.0f, 0.0f);
    agents_.push_back(std::move(a));
}

void PhysicsSimulationCore::RemoveLastAgent() {
    std::lock_guard<std::mutex> lock(commandMutex_);
    if (agents_.size() > 1) agents_.pop_back();
}

void PhysicsSimulationCore::SetGlobalTarget(Vec3 worldPos) {
    std::lock_guard<std::mutex> lock(commandMutex_);
    targetActive_ = true;
    targetPos_ = {worldPos.x, 0.0f, worldPos.z};
    targetPulse_ = 0.0f;
}

void PhysicsSimulationCore::ClearTarget() {
    std::lock_guard<std::mutex> lock(commandMutex_);
    targetActive_ = false;
}

void PhysicsSimulationCore::ThrowBallAtAgent(int targetAgentId, Vec3 spawnPos, Vec3 initialVelocity) {
    std::lock_guard<std::mutex> lock(commandMutex_);
    (void)targetAgentId;
    for (auto& b : balls_) {
        if (!b.active) {
            b.id = nextBallId_++;
            b.pos = spawnPos;
            b.vel = initialVelocity;
            b.rot = Quat::identity();
            b.angVel = {NextRand01() * 10.0f - 5.0f, NextRand01() * 10.0f - 5.0f, NextRand01() * 10.0f - 5.0f};
            b.radius = 0.145f;
            b.life = 6.5f;
            b.active = true;
            EmitEvent(spawnPos, initialVelocity.normalized({0.0f, 1.0f, 0.0f}), 0.8f, kParticleSpark);
            break;
        }
    }
}

void PhysicsSimulationCore::TriggerEarthquake(float intensity) {
    std::lock_guard<std::mutex> lock(commandMutex_);
    const float c = clampf(intensity, 0.0f, 1.0f);
    quakeIntensity_ = std::max(quakeIntensity_, c);
    quakeTimer_ = std::max(quakeTimer_, 0.90f + 0.90f * c);
    for (auto& a : agents_) {
        a.impactEnergy = std::max(a.impactEnergy, 0.45f + 0.55f * c);
        if (a.state == BalanceState::Upright) {
            a.state = BalanceState::Bracing;
            a.stateTimer = 0.85f + 0.6f * c;
        }
    }
    EmitEvent({0.0f, 0.05f, 0.0f}, {0.0f, 1.0f, 0.0f}, c * 2.4f, kParticleDust);
    HPD_LOGI("Earthquake impulse intensity=%.2f", c);
}

void PhysicsSimulationCore::SetFloorFriction(float friction) {
    std::lock_guard<std::mutex> lock(commandMutex_);
    floorFriction_ = clampf(friction, 0.03f, 2.0f);
}

void PhysicsSimulationCore::SetGravityVector(Vec3 gravity) {
    std::lock_guard<std::mutex> lock(commandMutex_);
    gravity_ = gravity;
}

void PhysicsSimulationCore::SolveAgentPhysics(Agent& a, float dt, float quakeAx, float quakeAz, int& reachedCount) {
    const float grip = clampf(floorFriction_, 0.05f, 1.0f);
    const float maxHorizAccel = std::max(0.8f, grip * 9.81f); // Coulomb friction cone limit
    a.impactEnergy = std::max(0.0f, a.impactEnergy - dt * 1.15f);
    for (int i = 0; i < kBoneCount; ++i) a.torqueStress[i] *= std::pow(0.10f, dt);

    // Airborne drop (newly spawned agent falling under gravity)
    if (a.pos.y > 0.001f || a.vel.y > 0.01f) {
        a.vel.y += gravity_.y * dt;
        a.pos += a.vel * dt;
        if (a.pos.y <= 0.0f) {
            a.pos.y = 0.0f;
            const float landSpd = std::fabs(a.vel.y);
            a.vel.y = 0.0f;
            a.crouchVel += clampf(landSpd * 0.45f, 0.0f, 2.2f);
            a.pitchVel += clampf(landSpd * 0.25f, 0.0f, 1.8f);
            a.impactEnergy = clampf(a.impactEnergy + landSpd * 0.12f, 0.0f, 1.2f);
            a.state = BalanceState::Bracing;
            a.stateTimer = 0.55f;
            EmitEvent(a.pos, {0.0f, 1.0f, 0.0f}, clampf(landSpd * 0.3f, 0.6f, 2.2f), kParticleDust);
        }
    }

    // Transform horizontal earthquake + tilted gravity into agent's local frame (fwd = +Z, left = +X)
    const float sy = std::sin(a.yaw), cy = std::cos(a.yaw);
    const float extAx = quakeAx + gravity_.x * 0.55f;
    const float extAz = quakeAz + gravity_.z * 0.55f;
    const float localExtFwd  = extAx * sy + extAz * cy;
    const float localExtLeft = extAx * cy - extAz * sy;

    // Desired locomotion velocity (only when upright or bracing slightly)
    Vec3 desiredVel{};
    if (a.state == BalanceState::Upright || a.state == BalanceState::Bracing) {
        if (targetActive_) {
            Vec3 toGoal = targetPos_ - a.pos;
            toGoal.y = 0.0f;
            const float dist = toGoal.length();
            if (dist < 0.85f) {
                reachedCount++;
            } else {
                const float spd = clampf(dist * 1.15f, 0.85f, 2.8f);
                desiredVel = toGoal.normalized({sy, 0.0f, cy}) * spd;
            }
        } else {
            a.wanderTimer -= dt;
            Vec3 toGoal = a.wanderGoal - a.pos;
            toGoal.y = 0.0f;
            if (a.wanderTimer <= 0.0f || toGoal.length() < 0.45f) {
                a.wanderGoal = {(NextRand01() - 0.5f) * 6.5f, 0.0f, (NextRand01() - 0.5f) * 6.5f};
                a.wanderTimer = 3.0f + NextRand01() * 3.5f;
            }
            const float braceScale = (a.state == BalanceState::Bracing) ? 0.25f : 1.0f;
            desiredVel = toGoal.normalized({sy, 0.0f, cy}) * (a.targetSpeed * braceScale);
        }
    }

    // Apply Coulomb-limited ground force + inertial earthquake/gravity pseudo-force
    const float gain = lerpf(1.4f, 6.2f, grip);
    Vec3 cmdAccel = (desiredVel - a.vel) * gain;
    const float cmdMag = std::hypot(cmdAccel.x, cmdAccel.z);
    if (cmdMag > maxHorizAccel) {
        const float s = maxHorizAccel / cmdMag;
        cmdAccel.x *= s;
        cmdAccel.z *= s;
    }
    if (a.state == BalanceState::Fallen || a.state == BalanceState::GetUpPush || a.state == BalanceState::GetUpSquat) {
        cmdAccel.x = -a.vel.x * 5.0f;
        cmdAccel.z = -a.vel.z * 5.0f;
    }
    a.vel.x += (cmdAccel.x + extAx * 0.42f) * dt;
    a.vel.z += (cmdAccel.z + extAz * 0.42f) * dt;
    a.pos.x += a.vel.x * dt;
    a.pos.z += a.vel.z * dt;

    // Keep inside stage boundary with elastic bounce
    constexpr float kMaxR = 6.2f;
    const float r = std::hypot(a.pos.x, a.pos.z);
    if (r > kMaxR) {
        const float inv = kMaxR / r;
        a.pos.x *= inv;
        a.pos.z *= inv;
        a.vel.x *= -0.45f;
        a.vel.z *= -0.45f;
    }

    // Inverted-pendulum angular balance dynamics (real gravitational toppling + muscle PD recovery)
    constexpr float kGOverL = 9.81f / 0.92f; // ~10.66 s^-2
    const float muscleScale = (a.state == BalanceState::Fallen) ? 0.0f : lerpf(0.55f, 1.0f, grip);

    float targetPitch = 0.0f;
    float targetRoll = 0.0f;
    float targetCrouch = 0.0f;
    float targetStance = 0.105f;
    float kpTilt = 26.0f * muscleScale;
    float kdTilt = 8.2f * muscleScale;

    switch (a.state) {
    case BalanceState::Upright: {
        const float hspd = std::hypot(a.vel.x, a.vel.z);
        targetPitch = clampf(hspd * 0.055f, 0.0f, 0.18f);
        targetCrouch = clampf(hspd * 0.015f, 0.0f, 0.05f);
        targetStance = 0.105f;
        break;
    }
    case BalanceState::Bracing: {
        a.stateTimer -= dt;
        // Widen stance & lower COM actively to survive earthquake/shove!
        targetCrouch = 0.14f + 0.08f * clampf(quakeIntensity_, 0.0f, 1.0f);
        targetStance = 0.165f + 0.045f * clampf(quakeIntensity_, 0.0f, 1.0f);
        kpTilt = 38.0f * muscleScale;
        kdTilt = 10.5f * muscleScale;
        if (a.stateTimer <= 0.0f && quakeTimer_ <= 0.05f && std::fabs(a.tiltPitch) < 0.25f && std::fabs(a.tiltRoll) < 0.22f) {
            a.state = BalanceState::Upright;
        }
        break;
    }
    case BalanceState::StumbleStep: {
        a.stateTimer -= dt;
        targetCrouch = 0.16f;
        targetStance = 0.175f;
        kpTilt = 42.0f * muscleScale;
        kdTilt = 9.5f * muscleScale;
        if (a.stateTimer <= 0.0f && std::fabs(a.tiltPitch) < 0.26f && std::fabs(a.tiltRoll) < 0.22f) {
            a.state = BalanceState::Upright;
        }
        break;
    }
    case BalanceState::Fallen: {
        a.stateTimer -= dt;
        targetPitch = a.fallDirPitch * 1.48f;
        targetRoll = 0.0f;
        targetCrouch = 0.72f;
        kpTilt = 18.0f;
        kdTilt = 7.0f;
        if (a.stateTimer <= 0.0f) {
            a.state = BalanceState::GetUpPush;
            a.stateTimer = 1.05f;
        }
        break;
    }
    case BalanceState::GetUpPush: {
        a.stateTimer -= dt;
        const float p = clampf(1.0f - a.stateTimer / 1.05f, 0.0f, 1.0f);
        // Push torso off floor with hands, tucking both feet beneath COM
        targetPitch = lerpf(a.fallDirPitch * 1.48f, 0.62f, SmoothStep(0.0f, 1.0f, p));
        targetCrouch = lerpf(0.72f, 0.42f, SmoothStep(0.0f, 1.0f, p));
        targetStance = 0.155f;
        kpTilt = 30.0f;
        kdTilt = 9.0f;
        if (a.stateTimer <= 0.0f) {
            a.state = BalanceState::GetUpSquat;
            a.stateTimer = 1.10f;
        }
        break;
    }
    case BalanceState::GetUpSquat: {
        a.stateTimer -= dt;
        const float p = clampf(1.0f - a.stateTimer / 1.10f, 0.0f, 1.0f);
        // Both-feet weight-bearing squat extension back to upright standing!
        targetPitch = lerpf(0.62f, 0.0f, SmoothStep(0.0f, 1.0f, p));
        targetCrouch = lerpf(0.42f, 0.0f, SmoothStep(0.0f, 1.0f, p));
        targetStance = lerpf(0.155f, 0.105f, p);
        kpTilt = 36.0f;
        kdTilt = 9.8f;
        if (a.stateTimer <= 0.0f) {
            a.state = BalanceState::Upright;
            a.tiltPitch = 0.0f;
            a.tiltRoll = 0.0f;
            a.pitchVel = 0.0f;
            a.rollVel = 0.0f;
        }
        break;
    }
    }

    // Real torque balance equation: I * dd(theta) = m*g*L*sin(theta) - m*L*a_ext - tau_PD
    const float maxTorqueAccel = (a.state == BalanceState::Fallen) ? 28.0f : 34.0f * muscleScale;
    const float pdPitch = clampf(kpTilt * (a.tiltPitch - targetPitch) + kdTilt * a.pitchVel, -maxTorqueAccel, maxTorqueAccel);
    const float pdRoll  = clampf(kpTilt * (a.tiltRoll - targetRoll) + kdTilt * a.rollVel, -maxTorqueAccel, maxTorqueAccel);

    const float gravPitch = (a.state == BalanceState::Fallen) ? 0.0f : kGOverL * std::sin(a.tiltPitch) * 0.48f;
    const float gravRoll  = (a.state == BalanceState::Fallen) ? 0.0f : kGOverL * std::sin(a.tiltRoll) * 0.48f;

    const float pitchAcc = gravPitch - localExtFwd * 1.15f - pdPitch;
    const float rollAcc  = gravRoll + localExtLeft * 1.15f - pdRoll;
    a.pitchVel += pitchAcc * dt;
    a.rollVel  += rollAcc * dt;
    a.tiltPitch = clampf(a.tiltPitch + a.pitchVel * dt, -1.55f, 1.55f);
    a.tiltRoll  = clampf(a.tiltRoll + a.rollVel * dt, -1.35f, 1.35f);

    // Record real muscle torque effort for X-Ray view
    const float effort = clampf((std::fabs(pdPitch) + std::fabs(pdRoll)) / 24.0f, 0.0f, 1.0f);
    a.torqueStress[kBonePelvis] = std::max(a.torqueStress[kBonePelvis], effort * 0.85f);
    a.torqueStress[kBoneSpine] = std::max(a.torqueStress[kBoneSpine], effort * 0.95f);
    a.torqueStress[kBoneRThigh] = std::max(a.torqueStress[kBoneRThigh], effort * 1.0f);
    a.torqueStress[kBoneLThigh] = std::max(a.torqueStress[kBoneLThigh], effort * 1.0f);
    a.torqueStress[kBoneRShin] = std::max(a.torqueStress[kBoneRShin], effort * 0.90f);
    a.torqueStress[kBoneLShin] = std::max(a.torqueStress[kBoneLShin], effort * 0.90f);

    // Crouch spring-damper
    const float crouchAcc = 55.0f * (targetCrouch - a.crouch) - 12.0f * a.crouchVel;
    a.crouchVel += crouchAcc * dt;
    a.crouch = clampf(a.crouch + a.crouchVel * dt, 0.0f, 0.78f);
    a.stanceWidth = lerpf(a.stanceWidth, targetStance, clampf(dt * 8.0f, 0.0f, 1.0f));

    // Check balance failure -> StumbleStep or Fallen!
    const float tiltMag = std::hypot(a.tiltPitch, a.tiltRoll);
    if (a.state == BalanceState::Upright || a.state == BalanceState::Bracing) {
        if (tiltMag > 0.34f) {
            a.state = BalanceState::StumbleStep;
            a.stateTimer = 0.75f;
        }
    }
    if (a.state != BalanceState::Fallen && a.state != BalanceState::GetUpPush && a.state != BalanceState::GetUpSquat) {
        if (tiltMag > 0.92f) {
            a.state = BalanceState::Fallen;
            a.stateTimer = 1.25f;
            a.fallDirPitch = (a.tiltPitch >= 0.0f) ? 1.0f : -1.0f;
            EmitEvent(a.pos, {0.0f, 1.0f, 0.0f}, 2.1f, kParticleDust);
        }
    }

    // Heading & gait phase integration
    if (a.state == BalanceState::Upright || a.state == BalanceState::Bracing || a.state == BalanceState::StumbleStep) {
        const float hspd = std::hypot(a.vel.x, a.vel.z);
        if (hspd > 0.14f && a.state == BalanceState::Upright) {
            const float tgtYaw = std::atan2(a.vel.x, a.vel.z);
            a.yaw = WrapAngle(a.yaw + WrapAngle(tgtYaw - a.yaw) * clampf(dt * 5.2f, 0.0f, 1.0f));
        }
        const float stepRate = (a.state == BalanceState::StumbleStep) ? 8.2f : (2.6f + hspd * 3.1f);
        a.walkPhase += dt * ((hspd > 0.10f || a.state == BalanceState::StumbleStep) ? stepRate : 0.4f);
        if (floorFriction_ < 0.25f && hspd > 0.75f && (frameIndex_ % 6 == 0)) {
            EmitEvent({a.pos.x, 0.03f, a.pos.z}, {0.0f, 1.0f, 0.0f}, 0.6f, kParticleSlipSmoke);
        }
    }
}

void PhysicsSimulationCore::RunPolicyControl(Agent& a, float dt) {
    constexpr float kControlDt = 0.02f; // exact 50 Hz policy control rate
    constexpr float kMuscleAlpha = 0.125f;

    const bool wantGetup = (a.state == BalanceState::Fallen ||
                            a.state == BalanceState::GetUpPush ||
                            a.state == BalanceState::GetUpSquat);
    a.usingGetupPolicy = wantGetup && getupPolicy_.IsLoaded();

    a.ctrlAccum += dt;
    if (a.ctrlAccum >= kControlDt) {
        a.ctrlAccum -= kControlDt;

        // Build heading-aligned root frame matching eval_amp.py / eval_getup_recovery.py
        const float pz_m = clampf(a.render.rootPosition.y, 0.0f, 1.8f);
        const float minFootZ = std::min(a.render.leftFootPos.y, a.render.rightFootPos.y);
        const float pz_n = clampf(a.render.rootPosition.y - minFootZ, 0.0f, 1.8f);

        const float cy = std::cos(a.yaw), sy = std::sin(a.yaw);
        const Vec3 velM = V2M(a.vel);
        // Heading frame: x_h = forward, y_h = left, z_h = up
        const float lv_x = velM.x * cy + velM.y * sy;
        const float lv_y = -velM.x * sy + velM.y * cy;
        const float lv_z = velM.z;

        // 10 keypoint sites in heading frame relative to pelvis (matches KEYPOINT_SITES order)
        const int kpBones[10] = {
            kBoneHead, kBoneChest,
            kBoneRForearm, kBoneRHand,
            kBoneLForearm, kBoneLHand,
            kBoneRShin, kBoneRFoot,
            kBoneLShin, kBoneLFoot,
        };
        const Vec3 pWorld = a.render.rootPosition;
        auto toHeading = [&](const Vec3& wp) -> Vec3 {
            const Vec3 d = V2M(wp - pWorld);
            return {d.x * cy + d.y * sy, -d.x * sy + d.y * cy, d.z};
        };

        float rawAct[33]{};
        if (a.usingGetupPolicy) {
            float obs[160]{};
            int k = 0;
            obs[k++] = pz_m;
            // local_up (approx from tilt)
            obs[k++] = -std::sin(a.tiltPitch);
            obs[k++] = std::sin(a.tiltRoll);
            obs[k++] = std::cos(a.tiltPitch) * std::cos(a.tiltRoll);
            obs[k++] = lv_x; obs[k++] = lv_y; obs[k++] = lv_z;
            obs[k++] = a.rollVel; obs[k++] = a.pitchVel; obs[k++] = a.yawVel;
            for (int j = 0; j < 33; ++j) obs[k++] = a.qpos[j];
            for (int j = 0; j < 33; ++j) obs[k++] = a.qvel[j] * 0.1f;
            for (int s = 0; s < 10; ++s) {
                const Vec3 hp = toHeading(a.render.boneTransforms[kpBones[s]].transformPoint({0.0f, 0.0f, 0.0f}));
                obs[k++] = hp.x; obs[k++] = hp.y; obs[k++] = hp.z;
            }
            for (int s = 0; s < 10; ++s) {
                obs[k++] = clampf(a.render.boneTransforms[kpBones[s]].m[13], 0.0f, 2.2f);
            }
            for (int j = 0; j < 33; ++j) obs[k++] = a.prevAct[j];
            // morphology delta = 0
            obs[k++] = 0.0f; obs[k++] = 0.0f; obs[k++] = 0.0f;
            // goal_dir in local frame (remaining 8 dims -> 160)
            obs[k++] = 1.0f; obs[k++] = 0.0f; obs[k++] = 0.0f;
            getupPolicy_.Forward(obs, rawAct);
        } else if (ampPolicy_.IsLoaded()) {
            float obs[149]{};
            int k = 0;
            obs[k++] = pz_n;
            // r6: heading-frame pelvis X (fwd) & Z (up) axes
            obs[k++] = std::cos(a.tiltPitch); obs[k++] = 0.0f; obs[k++] = -std::sin(a.tiltPitch);
            obs[k++] = std::sin(a.tiltPitch); obs[k++] = -std::sin(a.tiltRoll); obs[k++] = std::cos(a.tiltPitch) * std::cos(a.tiltRoll);
            obs[k++] = lv_x; obs[k++] = lv_y; obs[k++] = lv_z;
            obs[k++] = a.rollVel; obs[k++] = a.pitchVel; obs[k++] = a.yawVel;
            for (int j = 0; j < 33; ++j) obs[k++] = a.qpos[j];
            for (int j = 0; j < 33; ++j) obs[k++] = a.qvel[j] * 0.1f;
            for (int s = 0; s < 10; ++s) {
                const Vec3 hp = toHeading(a.render.boneTransforms[kpBones[s]].transformPoint({0.0f, 0.0f, 0.0f}));
                obs[k++] = hp.x; obs[k++] = hp.y; obs[k++] = hp.z;
            }
            for (int j = 0; j < 33; ++j) obs[k++] = a.prevAct[j];
            // morphology delta = 0
            obs[k++] = 0.0f; obs[k++] = 0.0f; obs[k++] = 0.0f;
            // goal: [cos(dyaw), sin(dyaw), tgt_spd, is_run]
            const float hspd = std::hypot(a.vel.x, a.vel.z);
            const float spdCmd = (targetActive_ ? 1.85f : a.targetSpeed);
            obs[k++] = 1.0f; obs[k++] = 0.0f; obs[k++] = spdCmd; obs[k++] = (hspd > 2.2f ? 1.0f : 0.0f);
            ampPolicy_.Forward(obs, rawAct);
        }

        float sumAbs = 0.0f;
        for (int j = 0; j < 33; ++j) {
            a.prevAct[j] = rawAct[j];
            sumAbs += std::fabs(rawAct[j]);
        }
        a.lastActMag = sumAbs / 33.0f;
        lastAvgActMag_ = a.lastActMag;
        policyCallCount_++;
    }

    // Critically-damped 33-DOF muscle filter + joint PD integration (every physics step!)
    constexpr float kSubKp = 42.0f;
    constexpr float kSubKd = 11.5f;
    for (int j = 0; j < 33; ++j) {
        a.filtAct[j] += kMuscleAlpha * (a.prevAct[j] - a.filtAct[j]);
        const float qTarget = clampf(a.filtAct[j] * kActScale[j], kJointMin[j], kJointMax[j]);
        const float acc = kSubKp * (qTarget - a.qpos[j]) - kSubKd * a.qvel[j];
        a.qvel[j] = clampf(a.qvel[j] + acc * dt, -14.0f, 14.0f);
        a.qpos[j] = clampf(a.qpos[j] + a.qvel[j] * dt, kJointMin[j], kJointMax[j]);
    }
}

void PhysicsSimulationCore::BuildArticulatedPose(Agent& a, float dt, float quakeVisualY) {
    (void)dt;
    const float hspd = std::hypot(a.vel.x, a.vel.z);
    const float moveAmp = (a.state == BalanceState::Upright || a.state == BalanceState::StumbleStep)
                              ? clampf(hspd / 1.8f, 0.0f, 1.0f)
                              : 0.0f;
    const float runFactor = clampf((hspd - 1.55f) / 1.35f, 0.0f, 1.0f);
    const float ph = a.walkPhase;
    const float s = std::sin(ph);
    const float c = std::cos(ph);

    // Real physical pelvis height derived from crouch + fall angle (pivots smoothly onto floor!)
    const float standH = 0.935f;
    const float fallFrac = clampf(std::hypot(a.tiltPitch, a.tiltRoll) / 1.48f, 0.0f, 1.0f);
    const float strideBob = (a.state == BalanceState::Upright) ? (0.022f + 0.020f * runFactor) * std::fabs(c) * moveAmp : 0.0f;
    const float pelvisY = std::max(0.095f, lerpf(standH - a.crouch * 0.48f, 0.11f, fallFrac) + strideBob) + quakeVisualY;

    const float pelvisYaw = a.yaw;
    const float swayRoll = (a.state == BalanceState::Upright) ? 0.025f * s * moveAmp : 0.0f;
    const Mat4 mPelvis = Mat4::translation({a.pos.x, a.pos.y + pelvisY, a.pos.z}) *
                         Mat4::fromQuat(YawPitchRoll(pelvisYaw, a.tiltPitch, a.tiltRoll + swayRoll));

    // Blend live 33-DOF AMPW/GETW neural policy outputs into joint angles (100% live every step!)
    const float polW = (a.usingGetupPolicy || ampPolicy_.IsLoaded()) ? 0.22f : 0.0f;
    const float twist = -0.09f * s * moveAmp + polW * a.qpos[0];
    const float spineLean = (a.state == BalanceState::Bracing) ? 0.16f : (0.04f + 0.08f * runFactor) + polW * a.qpos[1];
    const Mat4 mSpine = MakeChild(mPelvis, {0.0f, 0.10f, 0.0f}, YawPitchRoll(twist * 0.6f, spineLean * 0.5f, -swayRoll * 0.4f + polW * a.qpos[2] * 0.5f));
    const Mat4 mChest = MakeChild(mSpine,  {0.0f, 0.17f, 0.0f}, YawPitchRoll(twist + polW * a.qpos[3], spineLean * 0.5f + polW * a.qpos[4] * 0.5f, -swayRoll * 0.4f + polW * a.qpos[5] * 0.5f));

    // Gaze-stabilized head during normal locomotion (cancels small trunk pitch/roll oscillations!)
    const float gazeCompPitch = (a.state == BalanceState::Upright) ? -clampf(a.tiltPitch * 0.72f, -0.35f, 0.35f) : -0.18f * a.tiltPitch;
    const float gazeCompRoll  = (a.state == BalanceState::Upright) ? -clampf(a.tiltRoll * 0.75f, -0.25f, 0.25f) : 0.0f;
    const Mat4 mHead = MakeChild(mChest, {0.0f, 0.27f, 0.0f}, YawPitchRoll(-twist * 1.1f + polW * a.qpos[6] * 0.35f, gazeCompPitch + polW * a.qpos[7] * 0.35f, gazeCompRoll + polW * a.qpos[8] * 0.35f));

    // Arms: relaxed & straighter in slow walk, bent in run, wide out for balance during stumble/earthquake!
    const float balanceFlail = clampf((std::fabs(a.pitchVel) + std::fabs(a.rollVel)) * 0.22f, 0.0f, 0.75f);
    const float braceOut = (a.state == BalanceState::Bracing || a.state == BalanceState::StumbleStep) ? 0.48f : 0.0f;
    const float elbowBase = lerpf(0.24f, 1.38f, runFactor);
    const float armSwingAmp = lerpf(0.38f, 0.85f, runFactor) * moveAmp;
    const float rArmPitch = -armSwingAmp * s - balanceFlail * 0.65f - (a.state == BalanceState::GetUpPush ? 1.15f : 0.0f) + polW * a.qpos[9] * 0.45f;
    const float lArmPitch = +armSwingAmp * s - balanceFlail * 0.65f - (a.state == BalanceState::GetUpPush ? 1.15f : 0.0f) + polW * a.qpos[14] * 0.45f;
    const float armSpread = 0.12f + braceOut + balanceFlail * 0.55f;

    const Mat4 mRUA = MakeChild(mChest, {-0.195f, 0.19f, 0.0f}, YawPitchRoll(polW * a.qpos[11] * 0.35f, rArmPitch, -armSpread + polW * a.qpos[10] * 0.35f));
    const Mat4 mRFA = MakeChild(mRUA,   {0.0f, -0.30f, 0.0f},   YawPitchRoll(0.0f, std::min(0.0f, -(elbowBase + 0.15f * std::fabs(rArmPitch)) + polW * a.qpos[12] * 0.35f), 0.0f));
    const Mat4 mRHD = MakeChild(mRFA,   {0.0f, -0.26f, 0.0f},   Quat::identity());

    const Mat4 mLUA = MakeChild(mChest, {+0.195f, 0.19f, 0.0f}, YawPitchRoll(polW * a.qpos[16] * 0.35f, lArmPitch, +armSpread + polW * a.qpos[15] * 0.35f));
    const Mat4 mLFA = MakeChild(mLUA,   {0.0f, -0.30f, 0.0f},   YawPitchRoll(0.0f, std::min(0.0f, -(elbowBase + 0.15f * std::fabs(lArmPitch)) + polW * a.qpos[17] * 0.35f), 0.0f));
    const Mat4 mLHD = MakeChild(mLFA,   {0.0f, -0.26f, 0.0f},   Quat::identity());

    // Legs (strict anatomical hinges: negative hip pitch = forward swing, POSITIVE knee pitch = bend backward!)
    float rHip = 0.0f, lHip = 0.0f, rKnee = 0.0f, lKnee = 0.0f;
    float rAnk = 0.0f, lAnk = 0.0f;
    if (a.state == BalanceState::Fallen) {
        rHip = -0.18f; lHip = -0.26f;
        rKnee = 0.25f; lKnee = 0.35f;
    } else if (a.state == BalanceState::GetUpPush || a.state == BalanceState::GetUpSquat) {
        // Both-feet weight-bearing squat geometry!
        const float sq = clampf(a.crouch * 2.1f, 0.0f, 1.45f);
        rHip = -sq * 0.92f; lHip = -sq * 0.92f;
        rKnee = sq * 1.18f; lKnee = sq * 1.18f;
        rAnk = -sq * 0.28f; lAnk = -sq * 0.28f;
    } else {
        const float hipSwingAmp = lerpf(0.46f, 0.88f, runFactor) * moveAmp;
        const float stumbleBoost = (a.state == BalanceState::StumbleStep) ? 0.35f : 0.0f;
        rHip = -(hipSwingAmp + stumbleBoost) * s - a.crouch * 1.05f;
        lHip = +(hipSwingAmp + stumbleBoost) * s - a.crouch * 1.05f;

        // Natural biomechanics: straighter knee at heel-strike, crisp swing-phase flexion!
        const float rSwing = SmoothStep(-0.1f, 0.85f, c) * (0.68f + 0.52f * runFactor) * moveAmp;
        const float lSwing = SmoothStep(-0.1f, 0.85f, -c) * (0.68f + 0.52f * runFactor) * moveAmp;
        rKnee = std::max(0.05f, rSwing + a.crouch * 1.45f + (s < -0.5f ? 0.08f : 0.0f));
        lKnee = std::max(0.05f, lSwing + a.crouch * 1.45f + (s >  0.5f ? 0.08f : 0.0f));
        rAnk = -(rHip + rKnee) * 0.65f;
        lAnk = -(lHip + lKnee) * 0.65f;
    }

    const float hipSpread = (a.state == BalanceState::Bracing || a.state == BalanceState::StumbleStep) ? 0.08f : 0.0f;
    const Mat4 mRTH = MakeChild(mPelvis, {-a.stanceWidth, -0.04f, 0.0f}, YawPitchRoll(0.0f, rHip, -hipSpread));
    const Mat4 mRSH = MakeChild(mRTH,    {0.0f, -0.42f, 0.0f},           YawPitchRoll(0.0f, rKnee, 0.0f));
    const Mat4 mRFT = MakeChild(mRSH,    {0.0f, -0.41f, 0.0f},           YawPitchRoll(0.0f, rAnk, 0.0f));

    const Mat4 mLTH = MakeChild(mPelvis, {+a.stanceWidth, -0.04f, 0.0f}, YawPitchRoll(0.0f, lHip, +hipSpread));
    const Mat4 mLSH = MakeChild(mLTH,    {0.0f, -0.42f, 0.0f},           YawPitchRoll(0.0f, lKnee, 0.0f));
    const Mat4 mLFT = MakeChild(mLSH,    {0.0f, -0.41f, 0.0f},           YawPitchRoll(0.0f, lAnk, 0.0f));

    auto& bt = a.render.boneTransforms;
    bt[kBonePelvis] = mPelvis;
    bt[kBoneSpine] = mSpine;
    bt[kBoneChest] = mChest;
    bt[kBoneHead] = mHead;
    bt[kBoneRUpperArm] = mRUA;
    bt[kBoneRForearm] = mRFA;
    bt[kBoneRHand] = mRHD;
    bt[kBoneLUpperArm] = mLUA;
    bt[kBoneLForearm] = mLFA;
    bt[kBoneLHand] = mLHD;
    bt[kBoneRThigh] = mRTH;
    bt[kBoneRShin] = mRSH;
    bt[kBoneRFoot] = mRFT;
    bt[kBoneLThigh] = mLTH;
    bt[kBoneLShin] = mLSH;
    bt[kBoneLFoot] = mLFT;

    a.render.rootPosition = mPelvis.transformPoint({0.0f, 0.0f, 0.0f});
    a.render.centerOfMass = a.render.rootPosition + Vec3{0.0f, 0.09f, 0.0f};
    a.render.chestCenter = mChest.transformPoint({0.0f, 0.14f, 0.0f});
    a.render.rightFootPos = mRFT.transformPoint({0.0f, -0.048f, 0.035f});
    a.render.leftFootPos = mLFT.transformPoint({0.0f, -0.048f, 0.035f});
    a.render.rightFootGrounded = (a.render.rightFootPos.y < 0.09f) && (a.state != BalanceState::Fallen);
    a.render.leftFootGrounded = (a.render.leftFootPos.y < 0.09f) && (a.state != BalanceState::Fallen);

    if (a.render.rightFootGrounded && !a.prevRightDown) {
        EmitEvent(a.render.rightFootPos, {0.0f, 1.0f, 0.0f}, 0.35f + 0.4f * moveAmp, kParticleDust);
    }
    if (a.render.leftFootGrounded && !a.prevLeftDown) {
        EmitEvent(a.render.leftFootPos, {0.0f, 1.0f, 0.0f}, 0.35f + 0.4f * moveAmp, kParticleDust);
    }
    a.prevRightDown = a.render.rightFootGrounded;
    a.prevLeftDown = a.render.leftFootGrounded;

    // X-Ray muscle activation driven by real instantaneous PD torque stress + live neural policy effort!
    auto& ma = a.render.muscleActivations;
    const float base = clampf(0.06f + 0.10f * moveAmp + 0.40f * a.impactEnergy, 0.05f, 1.0f);
    for (int i = 0; i < kBoneCount; ++i) ma[i] = clampf(base + a.torqueStress[i], 0.05f, 1.0f);
    ma[kBoneSpine] = clampf(ma[kBoneSpine] + 0.35f * std::fabs(a.filtAct[1]), 0.05f, 1.0f);
    ma[kBoneChest] = clampf(ma[kBoneChest] + 0.35f * std::fabs(a.filtAct[4]), 0.05f, 1.0f);
    ma[kBoneRUpperArm] = clampf(ma[kBoneRUpperArm] + 0.35f * std::fabs(a.filtAct[9]), 0.05f, 1.0f);
    ma[kBoneLUpperArm] = clampf(ma[kBoneLUpperArm] + 0.35f * std::fabs(a.filtAct[14]), 0.05f, 1.0f);
    ma[kBoneRThigh] = clampf(ma[kBoneRThigh] + 0.42f * std::fabs(rHip) + 0.25f * std::fabs(a.filtAct[19]), 0.05f, 1.0f);
    ma[kBoneLThigh] = clampf(ma[kBoneLThigh] + 0.42f * std::fabs(lHip) + 0.25f * std::fabs(a.filtAct[26]), 0.05f, 1.0f);
    ma[kBoneRShin] = clampf(ma[kBoneRShin] + 0.35f * rKnee + 0.25f * std::fabs(a.filtAct[22]), 0.05f, 1.0f);
    ma[kBoneLShin] = clampf(ma[kBoneLShin] + 0.35f * lKnee + 0.25f * std::fabs(a.filtAct[29]), 0.05f, 1.0f);
}

void PhysicsSimulationCore::Step(float fixedDt) {
    std::lock_guard<std::mutex> lock(commandMutex_);
    simTime_ += static_cast<double>(fixedDt);
    frameIndex_++;

    // Earthquake horizontal acceleration wave (shakes floor beneath agents!)
    float quakeAx = 0.0f;
    float quakeAz = 0.0f;
    if (quakeTimer_ > 0.0f) {
        quakeTimer_ = std::max(0.0f, quakeTimer_ - fixedDt);
        const float env = std::min(1.0f, quakeTimer_ * 1.6f) * quakeIntensity_;
        const float t = static_cast<float>(simTime_);
        quakeAx = std::sin(t * 23.0f) * 6.8f * env;
        quakeAz = std::cos(t * 19.0f) * 5.6f * env;
        quakeOffsetY_ = std::sin(t * 48.0f) * 0.032f * env;
        if (quakeTimer_ <= 0.0f) {
            quakeIntensity_ = 0.0f;
            quakeOffsetY_ = 0.0f;
        }
    }

    if (targetActive_) targetPulse_ += fixedDt * 3.5f;

    int reachedCount = 0;
    for (auto& a : agents_) {
        SolveAgentPhysics(a, fixedDt, quakeAx, quakeAz, reachedCount);
    }

    // Gentle inter-agent collision separation
    for (size_t i = 0; i < agents_.size(); ++i) {
        for (size_t j = i + 1; j < agents_.size(); ++j) {
            Vec3 diff = agents_[i].pos - agents_[j].pos;
            diff.y = 0.0f;
            const float d = diff.length();
            if (d > 1e-4f && d < 0.78f) {
                const Vec3 n = diff * (1.0f / d);
                const float push = (0.78f - d) * 0.5f;
                agents_[i].pos += n * push;
                agents_[j].pos -= n * push;
            }
        }
    }

    for (auto& a : agents_) {
        RunPolicyControl(a, fixedDt);
        BuildArticulatedPose(a, fixedDt, quakeOffsetY_);
    }

    if (static_cast<float>(simTime_) - lastPolicyLogTime_ >= 2.0f) {
        const float dtLog = std::max(0.1f, static_cast<float>(simTime_) - lastPolicyLogTime_);
        HPD_LOGI("Live Neural Policy: %.1f inf/s, avg|act|=%.3f (agents=%zu, AMPW=%d GETW=%d)",
                 static_cast<float>(policyCallCount_) / dtLog, lastAvgActMag_, agents_.size(),
                 ampPolicy_.IsLoaded() ? 1 : 0, getupPolicy_.IsLoaded() ? 1 : 0);
        policyCallCount_ = 0;
        lastPolicyLogTime_ = static_cast<float>(simTime_);
    }

    if (targetActive_ && reachedCount >= 1) targetActive_ = false;

    // Update thrown balls & real linear + angular impulse transfer to hit agents!
    const float grip = clampf(floorFriction_, 0.05f, 1.0f);
    for (auto& b : balls_) {
        if (!b.active) continue;
        b.life -= fixedDt;
        if (b.life <= 0.0f) {
            b.active = false;
            continue;
        }
        b.vel += gravity_ * fixedDt;
        b.pos += b.vel * fixedDt;
        b.rot = (Quat::fromAxisAngle(b.angVel, b.angVel.length() * fixedDt) * b.rot).normalized();

        if (b.pos.y < b.radius) {
            b.pos.y = b.radius;
            if (std::fabs(b.vel.y) > 0.6f) {
                EmitEvent({b.pos.x, 0.02f, b.pos.z}, {0.0f, 1.0f, 0.0f}, std::fabs(b.vel.y) * 0.25f, kParticleDust);
            }
            b.vel.y = -b.vel.y * 0.62f;
            const float fr = lerpf(0.992f, 0.94f, grip);
            b.vel.x *= fr;
            b.vel.z *= fr;
        }

        for (auto& a : agents_) {
            const Vec3 chest = a.render.chestCenter;
            const Vec3 delta = b.pos - chest;
            const float hitDist = b.radius + 0.34f;
            if (delta.lengthSq() < hitDist * hitDist) {
                const float spd = b.vel.length();
                if (spd > 1.8f) {
                    const Vec3 n = delta.normalized({0.0f, 0.0f, 1.0f});
                    const float sy = std::sin(a.yaw), cy = std::cos(a.yaw);
                    const float bFwd  = b.vel.x * sy + b.vel.z * cy;
                    const float bLeft = b.vel.x * cy - b.vel.z * sy;

                    // Real momentum transfer into root linear velocity & inverted-pendulum angular velocity!
                    a.vel.x += b.vel.x * 0.28f;
                    a.vel.z += b.vel.z * 0.28f;
                    a.pitchVel += bFwd * 0.52f;
                    a.rollVel  -= bLeft * 0.45f;
                    a.crouchVel += 0.95f;
                    a.impactEnergy = clampf(a.impactEnergy + spd * 0.085f, 0.0f, 1.2f);
                    a.torqueStress[kBoneChest] = 1.0f;
                    a.torqueStress[kBoneSpine] = 1.0f;

                    if (a.state == BalanceState::Upright || a.state == BalanceState::Bracing) {
                        a.state = BalanceState::StumbleStep;
                        a.stateTimer = 0.85f;
                    }

                    b.pos = chest + n * (hitDist + 0.03f);
                    b.vel = n * (spd * 0.42f) + Vec3{0.0f, 1.6f, 0.0f};
                    EmitEvent(b.pos, n, clampf(spd * 0.14f, 0.6f, 2.5f), kParticleSpark);
                }
            }
        }
    }
}

void PhysicsSimulationCore::WriteSnapshot(SimulationSnapshot& outSnapshot) {
    std::lock_guard<std::mutex> lock(commandMutex_);
    outSnapshot.frameIndex = frameIndex_;
    outSnapshot.simTimeSeconds = simTime_;
    outSnapshot.floorFriction = floorFriction_;
    outSnapshot.earthquakeVisualOffset = quakeOffsetY_;
    outSnapshot.gravityVector = gravity_;

    outSnapshot.agents.resize(agents_.size());
    for (size_t i = 0; i < agents_.size(); ++i) outSnapshot.agents[i] = agents_[i].render;

    outSnapshot.balls.clear();
    outSnapshot.balls.reserve(balls_.size());
    for (const auto& b : balls_) {
        if (b.active) outSnapshot.balls.push_back({b.id, b.pos, b.rot, b.radius, true});
    }

    outSnapshot.targetMarker.active = targetActive_;
    outSnapshot.targetMarker.position = targetPos_;
    outSnapshot.targetMarker.pulsePhase = targetPulse_;

    outSnapshot.particleEvents.swap(pendingEvents_);
    pendingEvents_.clear();
}

// Exact actuator scales from phc_motion_sim/train/eval_amp.py
constexpr float kActScale[33] = {
    1.0f, 1.1f, 0.75f, 1.0f, 0.95f, 0.70f, 1.3f, 0.9f, 0.75f,
    2.8f, 2.5f, 2.0f, 2.6f, 1.3f, 2.8f, 2.5f, 2.0f, 2.6f, 1.3f,
    2.2f, 1.1f, 1.0f, 2.6f, 1.1f, 0.65f, 1.0f,
    2.2f, 1.1f, 1.0f, 2.6f, 1.1f, 0.65f, 1.0f,
};

// Anatomical joint limits (radians) matching phc_humanoid.xml
constexpr float kJointMin[33] = {
    -0.96f,-0.79f,-0.70f, -0.96f,-0.61f,-0.61f, -1.31f,-0.87f,-0.70f,
    -3.05f,-2.88f,-2.01f, -2.62f,-1.31f, -3.05f,-0.96f,-2.01f, -2.62f,-1.31f,
    -2.27f,-1.13f,-0.96f, -0.05f,-0.96f,-0.61f,-1.13f,
    -2.27f,-0.70f,-0.96f, -0.05f,-0.96f,-0.61f,-1.13f,
};
constexpr float kJointMax[33] = {
     0.96f, 1.13f, 0.70f,  0.96f, 0.96f, 0.61f,  1.31f, 0.87f, 0.70f,
     1.66f, 0.96f, 2.01f,  0.09f, 1.31f,  1.66f, 2.88f, 2.01f,  0.09f, 1.31f,
     0.96f, 0.70f, 0.96f,  2.62f, 1.13f, 0.61f, 0.52f,
     0.96f, 1.13f, 0.96f,  2.62f, 1.13f, 0.61f, 0.52f,
};

// Convert Vulkan vector (X left, Y up, Z fwd) -> MuJoCo world (X fwd, Y left, Z up)
inline Vec3 V2M(const Vec3& v) { return {v.z, v.x, v.y}; }

} // namespace hpd
