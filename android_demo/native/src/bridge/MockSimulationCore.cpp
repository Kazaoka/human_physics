#include "bridge/MockSimulationCore.h"
#include "bridge/TrainedMotionClips.h"

#include <algorithm>
#include <cmath>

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

Quat QuatNlerp(const Quat& a, const Quat& b, float t) {
    const float dot = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
    const float s = (dot < 0.0f) ? -1.0f : 1.0f;
    Quat r{
        a.x + (b.x * s - a.x) * t,
        a.y + (b.y * s - a.y) * t,
        a.z + (b.z * s - a.z) * t,
        a.w + (b.w * s - a.w) * t,
    };
    return r.normalized();
}

void SampleClip(const clips::TrainedFrame* clip, int count, float framePos, bool loop,
                Vec3 outPos[16], Quat outRot[16], float outMusc[16]) {
    if (loop) {
        while (framePos >= static_cast<float>(count)) framePos -= static_cast<float>(count);
        while (framePos < 0.0f) framePos += static_cast<float>(count);
    } else {
        framePos = clampf(framePos, 0.0f, static_cast<float>(count - 1));
    }
    const int i0 = static_cast<int>(std::floor(framePos)) % count;
    const int i1 = loop ? ((i0 + 1) % count) : std::min(i0 + 1, count - 1);
    const float f = framePos - std::floor(framePos);
    const auto& f0 = clip[i0];
    const auto& f1 = clip[i1];
    for (int bi = 0; bi < 16; ++bi) {
        const auto& b0 = f0.bones[bi];
        const auto& b1 = f1.bones[bi];
        outPos[bi] = {lerpf(b0.px, b1.px, f), lerpf(b0.py, b1.py, f), lerpf(b0.pz, b1.pz, f)};
        outRot[bi] = QuatNlerp({b0.qx, b0.qy, b0.qz, b0.qw}, {b1.qx, b1.qy, b1.qz, b1.qw}, f);
        outMusc[bi] = lerpf(f0.muscles[bi], f1.muscles[bi], f);
    }
}

} // namespace

MockSimulationCore::MockSimulationCore() {
    balls_.resize(16);
    SpawnAgent({-1.4f, 0.0f, 0.4f});
    SpawnAgent({0.0f, 0.0f, -0.5f});
    SpawnAgent({1.5f, 0.0f, 0.6f});
}

float MockSimulationCore::NextRand01() {
    rngState_ ^= rngState_ << 13;
    rngState_ ^= rngState_ >> 17;
    rngState_ ^= rngState_ << 5;
    return static_cast<float>(rngState_ & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

void MockSimulationCore::EmitEvent(const Vec3& pos, const Vec3& normal, float impulse, int type) {
    if (pendingEvents_.size() < 256) {
        pendingEvents_.push_back({pos, normal, impulse, type});
    }
}

void MockSimulationCore::SpawnAgent(Vec3 position) {
    std::lock_guard<std::mutex> lock(commandMutex_);
    if (agents_.size() >= 12) return;
    Agent a;
    a.id = nextAgentId_++;
    a.pos = position;
    a.yaw = NextRand01() * 2.0f * kPi - kPi;
    a.walkPhase = NextRand01() * 2.0f * kPi;
    a.speed = 1.15f + 0.45f * NextRand01();
    a.state = (position.y > 0.25f) ? AgentState::FallingSpawn : AgentState::CalmWalk;
    a.wanderGoal = {(NextRand01() - 0.5f) * 6.0f, 0.0f, (NextRand01() - 0.5f) * 6.0f};
    a.wanderTimer = 2.0f + NextRand01() * 3.0f;
    a.render.id = a.id;
    a.render.boneTransforms.assign(kBoneCount, Mat4::identity());
    a.render.muscleActivations.assign(kBoneCount, 0.1f);
    BuildPose(a, static_cast<float>(simTime_), 0.0f);
    agents_.push_back(std::move(a));
}

void MockSimulationCore::RemoveLastAgent() {
    std::lock_guard<std::mutex> lock(commandMutex_);
    if (agents_.size() > 1) {
        agents_.pop_back();
    }
}

void MockSimulationCore::SetGlobalTarget(Vec3 worldPos) {
    std::lock_guard<std::mutex> lock(commandMutex_);
    targetActive_ = true;
    targetPos_ = {worldPos.x, 0.0f, worldPos.z};
    targetPulse_ = 0.0f;
    for (auto& a : agents_) {
        if (a.state == AgentState::CalmWalk) {
            a.state = AgentState::SeekTarget;
        }
    }
}

void MockSimulationCore::ClearTarget() {
    std::lock_guard<std::mutex> lock(commandMutex_);
    targetActive_ = false;
    for (auto& a : agents_) {
        if (a.state == AgentState::SeekTarget) {
            a.state = AgentState::CalmWalk;
            a.wanderTimer = 0.0f;
        }
    }
}

void MockSimulationCore::ThrowBallAtAgent(int targetAgentId, Vec3 spawnPos, Vec3 initialVelocity) {
    std::lock_guard<std::mutex> lock(commandMutex_);
    (void)targetAgentId;
    for (auto& b : balls_) {
        if (!b.active) {
            b.id = nextBallId_++;
            b.pos = spawnPos;
            b.vel = initialVelocity;
            b.rot = Quat::identity();
            b.angVel = {NextRand01() * 8.0f - 4.0f, NextRand01() * 8.0f - 4.0f, NextRand01() * 8.0f - 4.0f};
            b.radius = 0.14f;
            b.life = 6.0f;
            b.active = true;
            EmitEvent(spawnPos, initialVelocity.normalized({0.0f, 1.0f, 0.0f}), 0.8f, kParticleSpark);
            break;
        }
    }
}

void MockSimulationCore::TriggerEarthquake(float intensity) {
    std::lock_guard<std::mutex> lock(commandMutex_);
    const float clamped = clampf(intensity, 0.0f, 1.0f);
    quakeIntensity_ = std::max(quakeIntensity_, clamped);
    quakeTimer_ = std::max(quakeTimer_, 0.65f + 0.55f * clamped);
    for (auto& a : agents_) {
        a.impactEnergy = std::max(a.impactEnergy, 0.5f + 0.5f * clamped);
        if (a.state == AgentState::CalmWalk || a.state == AgentState::SeekTarget) {
            if (clamped > 0.55f) {
                a.state = AgentState::Stumble;
                a.stateTimer = 0.8f;
                a.fallDirYaw = NextRand01() * 2.0f * kPi - kPi;
            }
        }
    }
    EmitEvent({0.0f, 0.05f, 0.0f}, {0.0f, 1.0f, 0.0f}, clamped * 2.5f, kParticleDust);
}

void MockSimulationCore::SetFloorFriction(float friction) {
    std::lock_guard<std::mutex> lock(commandMutex_);
    floorFriction_ = clampf(friction, 0.02f, 2.0f);
}

void MockSimulationCore::SetGravityVector(Vec3 gravity) {
    std::lock_guard<std::mutex> lock(commandMutex_);
    gravity_ = gravity;
}

void MockSimulationCore::Step(float fixedDt) {
    std::lock_guard<std::mutex> lock(commandMutex_);
    simTime_ += static_cast<double>(fixedDt);
    frameIndex_++;

    // Earthquake decay
    if (quakeTimer_ > 0.0f) {
        quakeTimer_ = std::max(0.0f, quakeTimer_ - fixedDt);
        quakeOffsetY_ = std::sin(static_cast<float>(simTime_) * 52.0f) * quakeIntensity_ * 0.045f * std::min(1.0f, quakeTimer_ * 2.0f);
        if (quakeTimer_ <= 0.0f) {
            quakeIntensity_ = 0.0f;
            quakeOffsetY_ = 0.0f;
        }
    }

    if (targetActive_) {
        targetPulse_ += fixedDt * 3.5f;
    }

    const Vec3 horizGrav{gravity_.x, 0.0f, gravity_.z};
    const float grip = clampf(floorFriction_, 0.05f, 1.0f);
    const float drag = lerpf(0.6f, 6.5f, grip);

    // Update agents
    int reachedCount = 0;
    for (size_t i = 0; i < agents_.size(); ++i) {
        Agent& a = agents_[i];
        a.impactEnergy = std::max(0.0f, a.impactEnergy - fixedDt * 1.4f);

        Vec3 desiredVel{};
        switch (a.state) {
        case AgentState::FallingSpawn: {
            a.vel.y += gravity_.y * fixedDt;
            a.pos += a.vel * fixedDt;
            a.impactEnergy = 0.65f;
            if (a.pos.y <= 0.0f) {
                a.pos.y = 0.0f;
                a.vel.y = 0.0f;
                a.state = AgentState::Stumble;
                a.stateTimer = 0.65f;
                EmitEvent(a.pos, {0.0f, 1.0f, 0.0f}, 1.4f, kParticleDust);
            }
            break;
        }
        case AgentState::CalmWalk: {
            a.wanderTimer -= fixedDt;
            Vec3 toGoal = a.wanderGoal - a.pos;
            toGoal.y = 0.0f;
            if (a.wanderTimer <= 0.0f || toGoal.length() < 0.45f) {
                a.wanderGoal = {(NextRand01() - 0.5f) * 7.0f, 0.0f, (NextRand01() - 0.5f) * 7.0f};
                a.wanderTimer = 3.0f + NextRand01() * 3.5f;
            }
            desiredVel = toGoal.normalized({std::sin(a.yaw), 0.0f, std::cos(a.yaw)}) * (0.75f * a.speed);
            if (targetActive_) a.state = AgentState::SeekTarget;
            break;
        }
        case AgentState::SeekTarget: {
            if (!targetActive_) {
                a.state = AgentState::CalmWalk;
                break;
            }
            Vec3 toGoal = targetPos_ - a.pos;
            toGoal.y = 0.0f;
            const float dist = toGoal.length();
            if (dist < 0.85f) {
                reachedCount++;
                desiredVel = {};
            } else {
                const float sp = clampf(dist * 1.1f, 0.8f, 2.5f);
                desiredVel = toGoal.normalized({0.0f, 0.0f, 1.0f}) * sp;
            }
            break;
        }
        case AgentState::Stumble: {
            a.stateTimer -= fixedDt;
            a.fallPitch = lerpf(a.fallPitch, 0.42f, clampf(fixedDt * 6.0f, 0.0f, 1.0f));
            if (a.stateTimer <= 0.0f) {
                if (a.impactEnergy > 0.45f) {
                    a.state = AgentState::Fallen;
                    a.stateTimer = 1.25f;
                    EmitEvent(a.pos, {0.0f, 1.0f, 0.0f}, 1.8f, kParticleDust);
                } else {
                    a.state = targetActive_ ? AgentState::SeekTarget : AgentState::CalmWalk;
                }
            }
            break;
        }
        case AgentState::Fallen: {
            a.stateTimer -= fixedDt;
            a.fallPitch = lerpf(a.fallPitch, 1.48f, clampf(fixedDt * 7.5f, 0.0f, 1.0f));
            if (a.stateTimer <= 0.0f) {
                a.state = AgentState::GetUp;
                a.stateTimer = 1.65f;
            }
            break;
        }
        case AgentState::GetUp: {
            a.stateTimer -= fixedDt;
            const float t = clampf(1.0f - a.stateTimer / 1.65f, 0.0f, 1.0f);
            a.fallPitch = lerpf(1.48f, 0.0f, t * t * (3.0f - 2.0f * t));
            if (a.stateTimer <= 0.0f) {
                a.fallPitch = 0.0f;
                a.state = targetActive_ ? AgentState::SeekTarget : AgentState::CalmWalk;
            }
            break;
        }
        }

        // Gentle inter-agent separation
        for (size_t j = 0; j < agents_.size(); ++j) {
            if (i == j) continue;
            Vec3 diff = a.pos - agents_[j].pos;
            diff.y = 0.0f;
            const float d = diff.length();
            if (d > 1e-4f && d < 0.95f) {
                desiredVel += diff.normalized({1.0f, 0.0f, 0.0f}) * ((0.95f - d) * 2.2f);
            }
        }

        if (a.state != AgentState::FallingSpawn) {
            // Apply tilted gravity + friction-limited acceleration
            Vec3 accel = (desiredVel - a.vel) * drag + horizGrav * 0.45f;
            a.vel.x += accel.x * fixedDt;
            a.vel.z += accel.z * fixedDt;
            a.pos.x += a.vel.x * fixedDt;
            a.pos.z += a.vel.z * fixedDt;

            // Keep inside stage bounds
            const float maxR = 6.5f;
            const float r = std::hypot(a.pos.x, a.pos.z);
            if (r > maxR) {
                const float inv = maxR / r;
                a.pos.x *= inv;
                a.pos.z *= inv;
                a.vel.x *= -0.4f;
                a.vel.z *= -0.4f;
            }

            if (a.state == AgentState::CalmWalk || a.state == AgentState::SeekTarget) {
                a.fallPitch = lerpf(a.fallPitch, 0.0f, clampf(fixedDt * 8.0f, 0.0f, 1.0f));
                const float hspd = std::hypot(a.vel.x, a.vel.z);
                if (hspd > 0.15f) {
                    const float targetYaw = std::atan2(a.vel.x, a.vel.z);
                    a.yaw = WrapAngle(a.yaw + WrapAngle(targetYaw - a.yaw) * clampf(fixedDt * 5.5f, 0.0f, 1.0f));
                    a.walkPhase += fixedDt * (3.2f + hspd * 2.8f);
                } else {
                    a.walkPhase += fixedDt * 0.6f;
                }
                if (floorFriction_ < 0.25f && hspd > 0.8f && (frameIndex_ % 6 == 0)) {
                    EmitEvent({a.pos.x, 0.03f, a.pos.z}, {0.0f, 1.0f, 0.0f}, 0.55f, kParticleSlipSmoke);
                }
            }
        }

        BuildPose(a, static_cast<float>(simTime_), quakeOffsetY_);
    }

    if (targetActive_ && !agents_.empty() && reachedCount >= 1) {
        targetActive_ = false;
        for (auto& a : agents_) {
            if (a.state == AgentState::SeekTarget) a.state = AgentState::CalmWalk;
        }
    }

    // Update balls & collisions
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
                if (spd > 2.2f) {
                    const Vec3 n = delta.normalized({0.0f, 0.0f, 1.0f});
                    a.vel += Vec3{b.vel.x, 0.0f, b.vel.z} * 0.32f;
                    a.impactEnergy = clampf(a.impactEnergy + spd * 0.09f, 0.0f, 1.2f);
                    a.fallDirYaw = std::atan2(-b.vel.x, -b.vel.z);
                    a.state = (spd > 9.0f) ? AgentState::Fallen : AgentState::Stumble;
                    a.stateTimer = (spd > 9.0f) ? 1.35f : 0.75f;
                    b.pos = chest + n * (hitDist + 0.03f);
                    b.vel = n * (spd * 0.45f) + Vec3{0.0f, 1.8f, 0.0f};
                    EmitEvent(b.pos, n, clampf(spd * 0.14f, 0.6f, 2.5f), kParticleSpark);
                }
            }
        }
    }
}

void MockSimulationCore::BuildPose(Agent& a, float simTime, float quakeY) {
    (void)simTime;
    const float hspd = std::hypot(a.vel.x, a.vel.z);
    const float runBlend = clampf((hspd - clips::kWalkSpeed) / std::max(0.1f, clips::kRunSpeed - clips::kWalkSpeed), 0.0f, 1.0f);

    Vec3 poseP[16];
    Quat poseQ[16];
    float poseM[16];

    if (a.state == AgentState::GetUp) {
        const float progress = clampf(1.0f - a.stateTimer / 1.65f, 0.0f, 1.0f);
        const float fPos = progress * static_cast<float>(clips::kGetUpClipCount - 1);
        SampleClip(clips::kGetUpClip, clips::kGetUpClipCount, fPos, false, poseP, poseQ, poseM);
    } else if (a.state == AgentState::Fallen) {
        // First frame of trained prone get-up rollout (lying naturally on the floor)
        SampleClip(clips::kGetUpClip, clips::kGetUpClipCount, 0.0f, false, poseP, poseQ, poseM);
    } else {
        // Real amp_auto_r84_eq pure-physics locomotion rollout!
        const float phaseNorm = a.walkPhase / (2.0f * kPi);
        const float wFrame = phaseNorm * static_cast<float>(clips::kWalkClipCount);
        const float rFrame = phaseNorm * static_cast<float>(clips::kRunClipCount);
        Vec3 wp[16], rp[16];
        Quat wq[16], rq[16];
        float wm[16], rm[16];
        SampleClip(clips::kWalkClip, clips::kWalkClipCount, wFrame, true, wp, wq, wm);
        SampleClip(clips::kRunClip, clips::kRunClipCount, rFrame, true, rp, rq, rm);
        for (int bi = 0; bi < 16; ++bi) {
            poseP[bi] = lerpVec3(wp[bi], rp[bi], runBlend);
            poseQ[bi] = QuatNlerp(wq[bi], rq[bi], runBlend);
            poseM[bi] = lerpf(wm[bi], rm[bi], runBlend);
        }
    }

    // Apply agent world placement, heading yaw, and stumble pitch tilt
    const float stumblePitch = (a.state == AgentState::Stumble) ? clampf(a.fallPitch, 0.0f, 0.55f) : 0.0f;
    const Quat rootYawQ = YawPitchRoll(a.yaw, stumblePitch, 0.0f);
    const Mat4 rootWorld = Mat4::translation({a.pos.x, a.pos.y + quakeY, a.pos.z}) * Mat4::fromQuat(rootYawQ);

    auto& bt = a.render.boneTransforms;
    for (int bi = 0; bi < kBoneCount; ++bi) {
        bt[bi] = rootWorld * Mat4::translation(poseP[bi]) * Mat4::fromQuat(poseQ[bi]);
    }

    a.render.rootPosition = bt[kBonePelvis].transformPoint({0.0f, 0.0f, 0.0f});
    a.render.centerOfMass = a.render.rootPosition + Vec3{0.0f, 0.09f, 0.0f};
    a.render.chestCenter = bt[kBoneChest].transformPoint({0.0f, 0.14f, 0.0f});
    a.render.rightFootPos = bt[kBoneRFoot].transformPoint({0.0f, -0.048f, 0.035f});
    a.render.leftFootPos = bt[kBoneLFoot].transformPoint({0.0f, -0.048f, 0.035f});
    a.render.rightFootGrounded = (a.render.rightFootPos.y < 0.075f) && (a.state != AgentState::Fallen);
    a.render.leftFootGrounded = (a.render.leftFootPos.y < 0.075f) && (a.state != AgentState::Fallen);

    const float amp = clampf(hspd / 1.8f, 0.0f, 1.0f);
    if (a.render.rightFootGrounded && !a.prevRightDown) {
        EmitEvent(a.render.rightFootPos, {0.0f, 1.0f, 0.0f}, 0.35f + 0.4f * amp, kParticleDust);
    }
    if (a.render.leftFootGrounded && !a.prevLeftDown) {
        EmitEvent(a.render.leftFootPos, {0.0f, 1.0f, 0.0f}, 0.35f + 0.4f * amp, kParticleDust);
    }
    a.prevRightDown = a.render.rightFootGrounded;
    a.prevLeftDown = a.render.leftFootGrounded;

    // Real MuJoCo actuator effort ratio drives X-Ray muscle glow!
    auto& ma = a.render.muscleActivations;
    const float stress = clampf(a.impactEnergy * 0.45f, 0.0f, 0.65f);
    for (int i = 0; i < kBoneCount; ++i) {
        ma[i] = clampf(poseM[i] + stress, 0.05f, 1.0f);
    }
}

void MockSimulationCore::WriteSnapshot(SimulationSnapshot& outSnapshot) {
    std::lock_guard<std::mutex> lock(commandMutex_);
    outSnapshot.frameIndex = frameIndex_;
    outSnapshot.simTimeSeconds = simTime_;
    outSnapshot.floorFriction = floorFriction_;
    outSnapshot.earthquakeVisualOffset = quakeOffsetY_;
    outSnapshot.gravityVector = gravity_;

    outSnapshot.agents.resize(agents_.size());
    for (size_t i = 0; i < agents_.size(); ++i) {
        outSnapshot.agents[i] = agents_[i].render;
    }

    outSnapshot.balls.clear();
    outSnapshot.balls.reserve(balls_.size());
    for (const auto& b : balls_) {
        if (b.active) {
            outSnapshot.balls.push_back({b.id, b.pos, b.rot, b.radius, true});
        }
    }

    outSnapshot.targetMarker.active = targetActive_;
    outSnapshot.targetMarker.position = targetPos_;
    outSnapshot.targetMarker.pulsePhase = targetPulse_;

    outSnapshot.particleEvents.swap(pendingEvents_);
    pendingEvents_.clear();
}

} // namespace hpd
