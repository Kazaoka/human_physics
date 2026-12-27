#pragma once

#include <android/input.h>
#include <cstdint>

#include "math/MathTypes.h"

namespace hpd {

struct UIButtonRect {
    float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
    bool contains(float x, float y) const { return x >= x0 && x <= x1 && y >= y0 && y <= y1; }
};

enum class UIAction : int {
    None = 0,
    SpawnAgent,
    RemoveAgent,
    GatherAll,
    ToggleRun,
    ToggleXRay,
    ToggleXmas,
    ToggleNwyr,
    ToggleIce,
    ToggleGravityTilt,
    ThrowBall,
    ClearTarget,
};

struct InputState {
    float cameraYaw = 0.35f;
    float cameraPitch = 0.36f;
    float cameraDistance = 6.4f;
    Vec3 cameraTarget{0.0f, 0.85f, 0.0f};
    bool isDragging = false;
    bool slowMoHeld = false;
};

struct SwipeBallEvent {
    bool valid = false;
    Vec3 spawnOffsetDir{0.0f, 0.0f, 1.0f};
    float speedMetersPerSec = 12.0f;
    float spawnHeight = 1.2f;
};

struct TapGroundEvent {
    bool valid = false;
    Vec2 screenNorm{0.5f, 0.5f};
};

class InputHandler {
public:
    void SetViewport(float width, float height);
    void SetCameraTarget(const Vec3& target) { state_.cameraTarget = target; }
    void ResetTouches();
    int32_t HandleEvent(const AInputEvent* event);

    const InputState& State() const { return state_; }
    UIAction ConsumeUIAction();
    SwipeBallEvent ConsumeSwipeBall();
    TapGroundEvent ConsumeTapGround();

    // Aspect-aware UI button rects in normalized screen coordinates [0..1]
    bool IsPortrait() const { return height_ > width_; }
    UIButtonRect BtnPlus() const    { return IsPortrait() ? UIButtonRect{0.03f, 0.055f, 0.16f, 0.115f} : UIButtonRect{0.025f, 0.055f, 0.095f, 0.145f}; }
    UIButtonRect BtnMinus() const   { return IsPortrait() ? UIButtonRect{0.175f, 0.055f, 0.305f, 0.115f} : UIButtonRect{0.105f, 0.055f, 0.175f, 0.145f}; }
    UIButtonRect BtnGather() const  { return IsPortrait() ? UIButtonRect{0.33f, 0.055f, 0.52f, 0.115f} : UIButtonRect{0.560f, 0.055f, 0.695f, 0.145f}; }
    UIButtonRect BtnRun() const     { return IsPortrait() ? UIButtonRect{0.54f, 0.055f, 0.72f, 0.115f} : UIButtonRect{0.705f, 0.055f, 0.830f, 0.145f}; }
    UIButtonRect BtnXRay() const    { return IsPortrait() ? UIButtonRect{0.74f, 0.055f, 0.97f, 0.115f} : UIButtonRect{0.840f, 0.055f, 0.975f, 0.145f}; }
    UIButtonRect BtnXmas() const    { return IsPortrait() ? UIButtonRect{0.74f, 0.125f, 0.97f, 0.180f} : UIButtonRect{0.415f, 0.055f, 0.550f, 0.145f}; }
    UIButtonRect BtnNwyr() const    { return IsPortrait() ? UIButtonRect{0.74f, 0.190f, 0.97f, 0.245f} : UIButtonRect{0.270f, 0.055f, 0.405f, 0.145f}; }
    UIButtonRect BtnIce() const     { return IsPortrait() ? UIButtonRect{0.03f, 0.865f, 0.25f, 0.930f} : UIButtonRect{0.025f, 0.830f, 0.145f, 0.925f}; }
    UIButtonRect BtnTilt() const    { return IsPortrait() ? UIButtonRect{0.27f, 0.865f, 0.49f, 0.930f} : UIButtonRect{0.155f, 0.830f, 0.285f, 0.925f}; }
    UIButtonRect BtnBall() const    { return IsPortrait() ? UIButtonRect{0.51f, 0.865f, 0.73f, 0.930f} : UIButtonRect{0.675f, 0.830f, 0.815f, 0.925f}; }
    UIButtonRect BtnSlowMo() const  { return IsPortrait() ? UIButtonRect{0.75f, 0.865f, 0.97f, 0.930f} : UIButtonRect{0.825f, 0.830f, 0.975f, 0.925f}; }

private:
    float width_ = 1280.0f;
    float height_ = 720.0f;
    InputState state_{};

    // Strict 1-finger vs 2-finger separation state machine
    bool singleTouchActive_ = false;
    bool twoFingerLocked_ = false;   // Locked until ALL fingers lift (last ACTION_UP)
    bool touchOnSlowMo_ = false;
    bool touchOnUI_ = false;
    int64_t downTimeNs_ = 0;
    Vec2 downPos_{};
    Vec2 prevMid_{};
    float lastPinchDist_ = 0.0f;

    UIAction pendingAction_ = UIAction::None;
    SwipeBallEvent pendingSwipe_{};
    TapGroundEvent pendingTap_{};
};

} // namespace hpd
