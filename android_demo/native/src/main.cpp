#include <android/log.h>
#include <android_native_app_glue.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <thread>

#include "physics/MuJoCoSimulationCore.h"
#include "gfx/VulkanContext.h"
#include "gfx/VulkanRenderer.h"
#include "platform/InputHandler.h"
#include "platform/SensorHandler.h"

#define HPD_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "HPD", __VA_ARGS__)

namespace hpd {

namespace {

constexpr int kSensorLooperIdent = LOOPER_ID_USER + 1;

struct SnapshotBuffer {
    mutable std::mutex mutex;
    SimulationSnapshot latest;
    bool hasNew = false;

    void PublishSwap(SimulationSnapshot& src) {
        std::lock_guard<std::mutex> lock(mutex);
        // Zero-allocation swap! src receives the stale snapshot buffer to reuse its vector capacity.
        latest.agents.swap(src.agents);
        latest.balls.swap(src.balls);
        latest.particleEvents.swap(src.particleEvents);
        latest.frameIndex = src.frameIndex;
        latest.simTimeSeconds = src.simTimeSeconds;
        latest.floorFriction = src.floorFriction;
        latest.earthquakeVisualOffset = src.earthquakeVisualOffset;
        latest.gravityVector = src.gravityVector;
        latest.targetMarker = src.targetMarker;
        hasNew = true;
    }

    void TakeLatest(SimulationSnapshot& dst) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!hasNew) return;
        dst.agents.swap(latest.agents);
        dst.balls.swap(latest.balls);
        dst.particleEvents.swap(latest.particleEvents);
        dst.frameIndex = latest.frameIndex;
        dst.simTimeSeconds = latest.simTimeSeconds;
        dst.floorFriction = latest.floorFriction;
        dst.earthquakeVisualOffset = latest.earthquakeVisualOffset;
        dst.gravityVector = latest.gravityVector;
        dst.targetMarker = latest.targetMarker;
        hasNew = false;
    }
};

struct AppContext {
    android_app* app = nullptr;
    std::unique_ptr<MuJoCoSimulationCore> simCore;
    int userSelectedAgentId = -1;
    SnapshotBuffer snapshotBuf;
    SimulationSnapshot renderSnap;
    SimulationSnapshot simScratch;
    std::atomic<bool> simRunning{false};
    std::atomic<bool> simPaused{false};
    std::atomic<bool> simResumeReset{false};
    std::atomic<float> simTimeScale{1.0f};
    std::thread simThread;
    bool appActive = true;
    bool hasFocus = true;
    bool resetRenderClock = false;
    Vec3 camTargetSmooth{0.0f, 0.85f, 0.0f};
    float gatherFocusTimer = 0.0f;

    VulkanContext vkCtx;
    VulkanRenderer renderer;
    InputHandler input;
    SensorHandler sensors;
    RenderSettings settings;
    bool gfxReady = false;

    void StartSimThread() {
        if (simRunning.exchange(true)) return;
        simCore = std::make_unique<MuJoCoSimulationCore>(app ? app->activity->assetManager : nullptr);
        simCore->WriteSnapshot(simScratch);
        snapshotBuf.PublishSwap(simScratch);
        simThread = std::thread([this]() {
            // 60 Hz outer publish tick (matches 60 FPS display; inner physics stays EXACT 200 Hz / 50 Hz policy!)
            constexpr float kOuterDt = 1.0f / 60.0f;
            auto nextTick = std::chrono::steady_clock::now();
            while (simRunning.load(std::memory_order_relaxed)) {
                if (simPaused.load(std::memory_order_relaxed)) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    nextTick = std::chrono::steady_clock::now();
                    continue;
                }
                if (simResumeReset.exchange(false, std::memory_order_relaxed)) {
                    if (simCore) simCore->OnResume();
                    nextTick = std::chrono::steady_clock::now();
                }
                const auto now = std::chrono::steady_clock::now();
                // Prevent post-sleep / Doze catch-up spin if OS froze process for >50ms!
                if (now - nextTick > std::chrono::milliseconds(50)) {
                    nextTick = now;
                }
                const float scale = simTimeScale.load(std::memory_order_relaxed);
                simCore->Step(kOuterDt * scale);
                simCore->WriteSnapshot(simScratch);
                snapshotBuf.PublishSwap(simScratch);
                nextTick += std::chrono::microseconds(16667);
                std::this_thread::sleep_until(nextTick);
            }
        });
    }

    void StopSimThread() {
        if (!simRunning.exchange(false)) return;
        if (simThread.joinable()) simThread.join();
    }

    void InitGraphics() {
        if (gfxReady || !app || !app->window) return;
        HPD_LOGI("InitGraphics starting...");
        if (vkCtx.Init(app->window, app->activity->assetManager)) {
            if (renderer.Init(vkCtx)) {
                const auto ext = vkCtx.SwapchainExtent();
                input.SetViewport(static_cast<float>(ext.width), static_cast<float>(ext.height));
                gfxReady = true;
                HPD_LOGI("InitGraphics complete (%ux%u)", ext.width, ext.height);
            } else {
                HPD_LOGI("InitGraphics: renderer.Init FAILED");
            }
        } else {
            HPD_LOGI("InitGraphics: vkCtx.Init FAILED");
        }
    }

    void ShutdownGraphics() {
        if (!gfxReady) return;
        renderer.Shutdown(vkCtx);
        vkCtx.Shutdown();
        gfxReady = false;
    }
};

void HandleCmd(android_app* app, int32_t cmd) {
    auto* ctx = static_cast<AppContext*>(app->userData);
    switch (cmd) {
    case APP_CMD_INIT_WINDOW:
        ctx->InitGraphics();
        ctx->resetRenderClock = true;
        ctx->simResumeReset.store(true, std::memory_order_relaxed);
        if (ctx->appActive) ctx->simPaused.store(false, std::memory_order_relaxed);
        break;
    case APP_CMD_TERM_WINDOW:
        ctx->simPaused.store(true, std::memory_order_relaxed);
        ctx->input.ResetTouches();
        ctx->ShutdownGraphics();
        break;
    case APP_CMD_RESUME:
    case APP_CMD_START:
        ctx->appActive = true;
        ctx->resetRenderClock = true;
        ctx->input.ResetTouches();
        ctx->sensors.OnResume();
        ctx->simResumeReset.store(true, std::memory_order_relaxed);
        ctx->simPaused.store(!ctx->hasFocus, std::memory_order_relaxed);
        break;
    case APP_CMD_PAUSE:
    case APP_CMD_STOP:
        ctx->appActive = false;
        ctx->simPaused.store(true, std::memory_order_relaxed);
        ctx->input.ResetTouches();
        ctx->sensors.OnPause();
        break;
    case APP_CMD_GAINED_FOCUS:
        ctx->hasFocus = true;
        ctx->resetRenderClock = true;
        ctx->input.ResetTouches();
        ctx->sensors.OnResume();
        if (ctx->appActive) {
            ctx->simResumeReset.store(true, std::memory_order_relaxed);
            ctx->simPaused.store(false, std::memory_order_relaxed);
        }
        break;
    case APP_CMD_LOST_FOCUS:
        ctx->hasFocus = false;
        ctx->simPaused.store(true, std::memory_order_relaxed);
        ctx->input.ResetTouches();
        ctx->sensors.OnPause();
        break;
    case APP_CMD_WINDOW_RESIZED:
    case APP_CMD_CONFIG_CHANGED:
        if (ctx->gfxReady && app->window) {
            if (ctx->vkCtx.RecreateSwapchain(app->window)) {
                ctx->renderer.OnResize(ctx->vkCtx);
                const auto ext = ctx->vkCtx.SwapchainExtent();
                ctx->input.SetViewport(static_cast<float>(ext.width), static_cast<float>(ext.height));
                HPD_LOGI("Viewport resized to %ux%u", ext.width, ext.height);
            }
        }
        break;
    default:
        break;
    }
}

int32_t HandleInput(android_app* app, AInputEvent* event) {
    auto* ctx = static_cast<AppContext*>(app->userData);
    return ctx->input.HandleEvent(event);
}

} // namespace

} // namespace hpd

void android_main(android_app* state) {
    hpd::AppContext ctx;
    ctx.app = state;
    state->userData = &ctx;
    state->onAppCmd = hpd::HandleCmd;
    state->onInputEvent = hpd::HandleInput;

    ctx.StartSimThread();
    ctx.sensors.Init(state->looper, hpd::kSensorLooperIdent);

    auto prevTime = std::chrono::steady_clock::now();

    while (!state->destroyRequested) {
        int events = 0;
        android_poll_source* source = nullptr;
        hpd::Vec3 localImpulseSum{};
        bool hadFloorImpulse = false;
        int ident = 0;
        int pollCount = 0;
        while (pollCount < 64 && (ident = ALooper_pollOnce(0, nullptr, &events, reinterpret_cast<void**>(&source))) >= 0) {
            ++pollCount;
            if (ident == hpd::kSensorLooperIdent) {
                hpd::Vec3 imp{};
                if (ctx.sensors.PollFloorImpulse(ctx.input.State().isDragging, imp)) {
                    localImpulseSum += imp;
                    hadFloorImpulse = true;
                }
            } else if (source) {
                source->process(state, source);
            }
            if (state->destroyRequested) break;
        }
        if (state->destroyRequested) break;

        const auto now = std::chrono::steady_clock::now();
        if (ctx.resetRenderClock) {
            prevTime = now;
            ctx.resetRenderClock = false;
        }
        const float rawDt = hpd::clampf(std::chrono::duration<float>(now - prevTime).count(), 0.001f, 0.05f);
        prevTime = now;

        // Avoid busy-spinning while asleep/paused without a window
        if (!ctx.appActive || !ctx.hasFocus || !ctx.gfxReady) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }

        // Also drain any residual 3-axis back-tap sensor events (allow stacking!)
        {
            hpd::Vec3 imp{};
            if (ctx.sensors.PollFloorImpulse(ctx.input.State().isDragging, imp)) {
                localImpulseSum += imp;
                hadFloorImpulse = true;
            }
        }
        auto devToScreen = [&](const hpd::Vec3& dv) -> hpd::Vec3 {
            switch (ctx.vkCtx.CurrentTransform()) {
            case VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR:
                return {-dv.y, dv.x, dv.z};
            case VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR:
                return {-dv.x, -dv.y, dv.z};
            case VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR:
                return {dv.y, -dv.x, dv.z};
            default:
                return dv;
            }
        };
        const float cy = std::cos(ctx.input.State().cameraYaw);
        const float sy = std::sin(ctx.input.State().cameraYaw);
        const hpd::Vec3 worldRight{cy, 0.0f, -sy};
        const hpd::Vec3 worldFwd{-sy, 0.0f, -cy};
        if (hadFloorImpulse && ctx.simCore) {
            // Convert device-local 3-axis impulse -> screen-oriented -> camera-Yaw-aligned worldImpulse
            const hpd::Vec3 si = devToScreen(localImpulseSum);
            const hpd::Vec3 worldImpulse = worldRight * si.x + worldFwd * si.y + hpd::Vec3{0.0f, si.z, 0.0f};
            ctx.simCore->TriggerFloorImpulse(worldImpulse);
        }
        // ZERO camera shake (Master Plan v5 Requirement C-3 strictly enforced!)
        ctx.settings.quakeStrength = 0.0f;
        static hpd::Vec3 lastSentGravity{0.0f, -9.81f, 0.0f};
        static int lastSentLockedId = -999;
        if (ctx.simCore) {
            const hpd::Vec3 desiredG = ctx.settings.tiltOn
                ? [&]() {
                    // Horizontal face-up baseline: device (0, 0, -9.81) -> world (0, -9.81, 0) (straight down!)
                    const hpd::Vec3 gs = devToScreen(ctx.sensors.Gravity());
                    return worldRight * gs.x + worldFwd * gs.y + hpd::Vec3{0.0f, gs.z, 0.0f};
                }()
                : hpd::Vec3{0.0f, -9.81f, 0.0f};
            if (std::fabs(desiredG.x - lastSentGravity.x) > 1e-3f ||
                std::fabs(desiredG.y - lastSentGravity.y) > 1e-3f ||
                std::fabs(desiredG.z - lastSentGravity.z) > 1e-3f) {
                ctx.simCore->SetGravityVector(desiredG);
                lastSentGravity = desiredG;
            }
        }

        // Handle UI actions
        bool pendingButtonBall = false;
        switch (ctx.input.ConsumeUIAction()) {
        case hpd::UIAction::SpawnAgent:
            ctx.simCore->SpawnAgent({0.0f, 2.2f, 0.0f});
            break;
        case hpd::UIAction::RemoveAgent:
            ctx.simCore->RemoveLastAgent();
            break;
        case hpd::UIAction::GatherAll:
            ctx.userSelectedAgentId = -1;
            ctx.gatherFocusTimer = 2.0f;
            ctx.simCore->GatherAllToCenter();
            break;
        case hpd::UIAction::ToggleRun:
            ctx.settings.locoMode = (ctx.settings.locoMode + 1) % 3;
            ctx.settings.runOn = (ctx.settings.locoMode > 0);
            ctx.simCore->SetLocomotionMode(ctx.settings.locoMode);
            break;
        case hpd::UIAction::ToggleXRay:
            ctx.settings.xrayTargetOn = !ctx.settings.xrayTargetOn;
            break;
        case hpd::UIAction::ToggleXmas:
            ctx.settings.xmasOn = !ctx.settings.xmasOn;
            if (ctx.settings.xmasOn) ctx.settings.nwyrOn = false;
            break;
        case hpd::UIAction::ToggleNwyr:
            ctx.settings.nwyrOn = !ctx.settings.nwyrOn;
            if (ctx.settings.nwyrOn) ctx.settings.xmasOn = false;
            break;
        case hpd::UIAction::ToggleIce:
            ctx.settings.iceOn = !ctx.settings.iceOn;
            ctx.simCore->SetFloorFriction(ctx.settings.iceOn ? 0.05f : 1.0f);
            break;
        case hpd::UIAction::ToggleGravityTilt:
            ctx.settings.tiltOn = !ctx.settings.tiltOn;
            break;
        case hpd::UIAction::ThrowBall:
            pendingButtonBall = true;
            break;
        case hpd::UIAction::ClearTarget:
            ctx.simCore->ClearTarget();
            break;
        default:
            break;
        }

        // Smooth blends & REAL simulation slow-motion timescale
        ctx.settings.slowMoHeld = ctx.input.State().slowMoHeld;
        ctx.simTimeScale.store(ctx.settings.slowMoHeld ? 0.25f : 1.0f, std::memory_order_relaxed);
        ctx.settings.xrayBlend = hpd::lerpf(ctx.settings.xrayBlend, ctx.settings.xrayTargetOn ? 1.0f : 0.0f, hpd::clampf(rawDt * 8.0f, 0.0f, 1.0f));
        ctx.settings.xmasBlend = hpd::lerpf(ctx.settings.xmasBlend, ctx.settings.xmasOn ? 1.0f : 0.0f, hpd::clampf(rawDt * 4.5f, 0.0f, 1.0f));
        ctx.settings.nwyrBlend = hpd::lerpf(ctx.settings.nwyrBlend, ctx.settings.nwyrOn ? 1.0f : 0.0f, hpd::clampf(rawDt * 4.5f, 0.0f, 1.0f));
        ctx.settings.iceBlend = hpd::lerpf(ctx.settings.iceBlend, ctx.settings.iceOn ? 1.0f : 0.0f, hpd::clampf(rawDt * 5.0f, 0.0f, 1.0f));
        ctx.settings.slowMoBlend = hpd::lerpf(ctx.settings.slowMoBlend, ctx.settings.slowMoHeld ? 1.0f : 0.0f, hpd::clampf(rawDt * 12.0f, 0.0f, 1.0f));

        if (!ctx.gfxReady) continue;

        // Guard against asynchronous Android portrait/landscape rotation resize (aspect ratio fix!)
        if (state->window && ctx.vkCtx.SwapchainNeedsRecreate(state->window)) {
            if (ctx.vkCtx.RecreateSwapchain(state->window)) {
                ctx.renderer.OnResize(ctx.vkCtx);
                const auto rext = ctx.vkCtx.SwapchainExtent();
                ctx.input.SetViewport(static_cast<float>(rext.width), static_cast<float>(rext.height));
                HPD_LOGI("Swapchain synced to %ux%u", rext.width, rext.height);
            } else {
                continue;
            }
        }

        ctx.snapshotBuf.TakeLatest(ctx.renderSnap);
        const auto& snap = ctx.renderSnap;
        const auto ext = ctx.vkCtx.SwapchainExtent();
        const float aspect = static_cast<float>(ext.width) / std::max(1.0f, static_cast<float>(ext.height));

        // Smooth camera focus tracking: follow user-selected agent, else group centroid (never loses wandered people!)
        if (ctx.gatherFocusTimer > 0.0f) ctx.gatherFocusTimer = std::max(0.0f, ctx.gatherFocusTimer - rawDt);
        hpd::Vec3 desiredTarget{0.0f, 0.85f, 0.0f};
        bool trackedSelected = false;
        const float selClamp = (ctx.settings.locoMode == 2) ? 5.2f : ((ctx.settings.locoMode == 1) ? 3.6f : 2.8f);
        const float grpClamp = (ctx.settings.locoMode == 2) ? 4.4f : ((ctx.settings.locoMode == 1) ? 3.0f : 2.0f);
        if (ctx.userSelectedAgentId >= 0) {
            for (const auto& a : snap.agents) {
                if (a.id == ctx.userSelectedAgentId) {
                    desiredTarget = {
                        hpd::clampf(a.rootPosition.x, -selClamp, selClamp),
                        hpd::clampf(a.rootPosition.y, 0.55f, 1.05f),
                        hpd::clampf(a.rootPosition.z, -selClamp, selClamp)
                    };
                    trackedSelected = true;
                    break;
                }
            }
        }
        if (!trackedSelected && ctx.gatherFocusTimer <= 0.0f && !snap.agents.empty()) {
            hpd::Vec3 sum{};
            for (const auto& a : snap.agents) {
                sum.x += a.rootPosition.x;
                sum.z += a.rootPosition.z;
            }
            const float invN = 1.0f / static_cast<float>(snap.agents.size());
            desiredTarget = {
                hpd::clampf(sum.x * invN, -grpClamp, grpClamp),
                0.85f,
                hpd::clampf(sum.z * invN, -grpClamp, grpClamp)
            };
        }
        const float followRate = trackedSelected ? 3.8f : 2.0f;
        const float followAlpha = hpd::clampf(rawDt * followRate, 0.0f, 1.0f);
        ctx.camTargetSmooth = hpd::lerpVec3(ctx.camTargetSmooth, desiredTarget, followAlpha);
        ctx.input.SetCameraTarget(ctx.camTargetSmooth);
        const auto& ist = ctx.input.State();

        // Camera strictly fixed against back-tap impacts (NO camera shake per v5 Req C-3!)
        const hpd::Vec3 camOffset{
            std::sin(ist.cameraYaw) * std::cos(ist.cameraPitch) * ist.cameraDistance,
            std::sin(ist.cameraPitch) * ist.cameraDistance,
            std::cos(ist.cameraYaw) * std::cos(ist.cameraPitch) * ist.cameraDistance
        };
        const hpd::Vec3 camPos = ist.cameraTarget + camOffset;
        const hpd::Mat4 view = hpd::Mat4::lookAt(camPos, ist.cameraTarget, {0.0f, 1.0f, 0.0f});
        const float fovDeg = (aspect < 1.0f) ? 62.0f : 48.0f;
        const hpd::Mat4 proj = hpd::Mat4::perspectiveVulkan(fovDeg * hpd::kPi / 180.0f, aspect, 0.1f, 60.0f);
        const hpd::Mat4 viewProj = proj * view;

        // Agent lock-on: prefer user tap-selected agent if still alive, else center lock-on
        bool selectedAlive = false;
        if (ctx.userSelectedAgentId >= 0) {
            for (const auto& a : snap.agents) {
                if (a.id == ctx.userSelectedAgentId) { selectedAlive = true; break; }
            }
        }
        ctx.settings.lockedAgentId = selectedAlive
                                         ? ctx.userSelectedAgentId
                                         : ctx.renderer.FindLockedAgent(snap, viewProj);
        if (ctx.simCore && ctx.settings.lockedAgentId != lastSentLockedId) {
            ctx.simCore->SetLockedAgent(ctx.settings.lockedAgentId);
            lastSentLockedId = ctx.settings.lockedAgentId;
        }
        ctx.settings.focusDepth = ist.cameraDistance;

        // 1-finger tap: tap ON an agent -> select that agent; tap on GROUND -> set target beacon!
        const auto tap = ctx.input.ConsumeTapGround();
        if (tap.valid) {
            int pickedAgent = -1;
            float bestD2 = 0.085f * 0.085f;
            for (const auto& a : snap.agents) {
                const hpd::Vec4 clip = viewProj.transform({a.chestCenter.x, a.chestCenter.y, a.chestCenter.z, 1.0f});
                if (clip.w <= 0.1f) continue;
                const float sx = (clip.x / clip.w) * 0.5f + 0.5f;
                const float sy = (clip.y / clip.w) * 0.5f + 0.5f;
                const float dx = sx - tap.screenNorm.x;
                const float dy = sy - tap.screenNorm.y;
                const float d2 = dx * dx + dy * dy;
                if (d2 < bestD2) { bestD2 = d2; pickedAgent = a.id; }
            }
            if (pickedAgent >= 0) {
                ctx.userSelectedAgentId = pickedAgent;
                ctx.settings.lockedAgentId = pickedAgent;
                if (ctx.simCore) ctx.simCore->SetLockedAgent(pickedAgent);
                HPD_LOGI("User locked onto agent %d", pickedAgent);
            } else {
                hpd::Vec3 hit{};
                if (ctx.renderer.ScreenToGround(tap.screenNorm, viewProj, hit)) {
                    ctx.simCore->SetGlobalTarget(hit);
                    HPD_LOGI("Ground target set: (%.2f, %.2f)", hit.x, hit.z);
                }
            }
        }

        // Fast swipe OR [BALL] button -> Throw ball at lockedAgentId chest
        const auto swipe = ctx.input.ConsumeSwipeBall();
        if ((swipe.valid || pendingButtonBall) && ctx.settings.lockedAgentId >= 0) {
            hpd::Vec3 chest{0.0f, 1.15f, 0.0f};
            for (const auto& a : snap.agents) {
                if (a.id == ctx.settings.lockedAgentId) {
                    chest = a.chestCenter;
                    break;
                }
            }
            const hpd::Vec3 spawnDir = swipe.valid
                ? swipe.spawnOffsetDir
                : hpd::Vec3{std::sin(ist.cameraYaw), 0.0f, std::cos(ist.cameraYaw)}.normalized({0.0f, 0.0f, 1.0f});
            const float spawnH = swipe.valid ? swipe.spawnHeight : 1.25f;
            const float speed = swipe.valid ? swipe.speedMetersPerSec : 13.5f;
            const hpd::Vec3 spawnPos{
                chest.x + spawnDir.x * 1.85f,
                spawnH,
                chest.z + spawnDir.z * 1.85f
            };
            const hpd::Vec3 vel = (chest - spawnPos).normalized({0.0f, 0.0f, -1.0f}) * speed;
            ctx.simCore->ThrowBallAtAgent(ctx.settings.lockedAgentId, spawnPos, vel);
        }

        const float renderDt = rawDt * (ctx.settings.slowMoHeld ? 0.25f : 1.0f);
        ctx.renderer.RenderFrame(ctx.vkCtx, snap, ctx.input, ctx.settings, viewProj, camPos, renderDt);
        static uint64_t frameCount = 0;
        if (frameCount == 0 || (frameCount % 120) == 0) {
            HPD_LOGI("Frame %llu rendered (agents=%zu, locked=%d, cam=(%.2f,%.2f,%.2f))",
                     static_cast<unsigned long long>(frameCount), snap.agents.size(),
                     ctx.settings.lockedAgentId, camPos.x, camPos.y, camPos.z);
        }
        ++frameCount;
    }

    ctx.ShutdownGraphics();
    ctx.sensors.Shutdown();
    ctx.StopSimThread();
    HPD_LOGI("HumanPhysicsDemo exited cleanly");
}
