#include "platform/InputHandler.h"

#include <algorithm>
#include <cmath>

namespace hpd {

void InputHandler::SetViewport(float width, float height) {
    width_ = (width > 1.0f) ? width : 1.0f;
    height_ = (height > 1.0f) ? height : 1.0f;
}

void InputHandler::ResetTouches() {
    twoFingerLocked_ = false;
    singleTouchActive_ = false;
    touchOnSlowMo_ = false;
    touchOnUI_ = false;
    lastPinchDist_ = 0.0f;
    state_.isDragging = false;
    state_.slowMoHeld = false;
    pendingAction_ = UIAction::None;
    pendingSwipe_.valid = false;
    pendingTap_.valid = false;
}

UIAction InputHandler::ConsumeUIAction() {
    UIAction a = pendingAction_;
    pendingAction_ = UIAction::None;
    return a;
}

SwipeBallEvent InputHandler::ConsumeSwipeBall() {
    SwipeBallEvent e = pendingSwipe_;
    pendingSwipe_.valid = false;
    return e;
}

TapGroundEvent InputHandler::ConsumeTapGround() {
    TapGroundEvent e = pendingTap_;
    pendingTap_.valid = false;
    return e;
}

int32_t InputHandler::HandleEvent(const AInputEvent* event) {
    if (AInputEvent_getType(event) != AINPUT_EVENT_TYPE_MOTION) {
        return 0;
    }

    const int32_t action = AMotionEvent_getAction(event);
    const int32_t actionMasked = action & AMOTION_EVENT_ACTION_MASK;
    const size_t ptrCount = AMotionEvent_getPointerCount(event);
    const int64_t evTime = AMotionEvent_getEventTime(event);

    auto isInsideAnyUI = [&](float nx, float ny) {
        return BtnPlus().contains(nx, ny) || BtnMinus().contains(nx, ny) ||
               BtnGather().contains(nx, ny) || BtnRun().contains(nx, ny) ||
               BtnXRay().contains(nx, ny) || BtnXmas().contains(nx, ny) ||
               BtnNwyr().contains(nx, ny) ||
               BtnIce().contains(nx, ny) ||
               BtnTilt().contains(nx, ny) || BtnBall().contains(nx, ny) ||
               BtnSlowMo().contains(nx, ny);
    };

    switch (actionMasked) {
    case AMOTION_EVENT_ACTION_DOWN: {
        const float x = AMotionEvent_getX(event, 0);
        const float y = AMotionEvent_getY(event, 0);
        const float nx = x / width_;
        const float ny = y / height_;

        twoFingerLocked_ = false;
        singleTouchActive_ = true;
        downTimeNs_ = evTime;
        downPos_ = {x, y};
        lastPinchDist_ = 0.0f;
        touchOnSlowMo_ = BtnSlowMo().contains(nx, ny);
        touchOnUI_ = isInsideAnyUI(nx, ny);
        state_.isDragging = true; // Suppress back-tap false positives while touching screen
        if (touchOnSlowMo_) {
            state_.slowMoHeld = true;
        }
        return 1;
    }

    case AMOTION_EVENT_ACTION_POINTER_DOWN: {
        // 2nd finger touched -> immediately lock into CAMERA mode & cancel 1-finger tap/ball throw!
        if (ptrCount >= 2) {
            twoFingerLocked_ = true;
            singleTouchActive_ = false;
            touchOnUI_ = false;
            if (touchOnSlowMo_) {
                state_.slowMoHeld = false;
                touchOnSlowMo_ = false;
            }
            const float x0 = AMotionEvent_getX(event, 0);
            const float y0 = AMotionEvent_getY(event, 0);
            const float x1 = AMotionEvent_getX(event, 1);
            const float y1 = AMotionEvent_getY(event, 1);
            prevMid_ = {0.5f * (x0 + x1), 0.5f * (y0 + y1)};
            lastPinchDist_ = std::hypot(x1 - x0, y1 - y0);
            state_.isDragging = true;
        }
        return 1;
    }

    case AMOTION_EVENT_ACTION_MOVE: {
        // 2-finger mode ONLY moves the camera (orbit + pinch zoom). 1-finger NEVER moves camera!
        if (twoFingerLocked_ && ptrCount >= 2) {
            const float x0 = AMotionEvent_getX(event, 0);
            const float y0 = AMotionEvent_getY(event, 0);
            const float x1 = AMotionEvent_getX(event, 1);
            const float y1 = AMotionEvent_getY(event, 1);
            const Vec2 mid{0.5f * (x0 + x1), 0.5f * (y0 + y1)};
            const float dist = std::hypot(x1 - x0, y1 - y0);

            // Orbit rotation from midpoint drag
            const float dx = mid.x - prevMid_.x;
            const float dy = mid.y - prevMid_.y;
            state_.cameraYaw -= dx * 0.0055f;
            state_.cameraPitch = clampf(state_.cameraPitch + dy * 0.0045f, 0.08f, 1.25f);
            prevMid_ = mid;

            // Pinch zoom from finger distance change
            if (lastPinchDist_ > 1.0f && dist > 1.0f) {
                const float delta = (lastPinchDist_ - dist) / height_;
                state_.cameraDistance = clampf(state_.cameraDistance + delta * 9.0f, 3.0f, 16.0f);
            }
            lastPinchDist_ = dist;
        }
        return 1;
    }

    case AMOTION_EVENT_ACTION_POINTER_UP: {
        // Keep twoFingerLocked_ true until the VERY LAST finger lifts (anti-misfire lock!)
        lastPinchDist_ = 0.0f;
        return 1;
    }

    case AMOTION_EVENT_ACTION_UP:
    case AMOTION_EVENT_ACTION_CANCEL: {
        const float x = AMotionEvent_getX(event, 0);
        const float y = AMotionEvent_getY(event, 0);
        const float nx = x / width_;
        const float ny = y / height_;

        if (touchOnSlowMo_) {
            state_.slowMoHeld = false;
            touchOnSlowMo_ = false;
        }

        // Only allow 1-finger tap / swipe if we were NEVER in 2-finger camera mode
        if (!twoFingerLocked_ && singleTouchActive_) {
            const float dtMs = std::max(1.0f, static_cast<float>(evTime - downTimeNs_) * 1e-6f);
            const Vec2 disp{x - downPos_.x, y - downPos_.y};
            const float distPx = disp.length();

            if (touchOnUI_) {
                if (distPx < 40.0f) {
                    if (BtnPlus().contains(nx, ny))       pendingAction_ = UIAction::SpawnAgent;
                    else if (BtnMinus().contains(nx, ny)) pendingAction_ = UIAction::RemoveAgent;
                    else if (BtnGather().contains(nx, ny)) pendingAction_ = UIAction::GatherAll;
                    else if (BtnRun().contains(nx, ny))   pendingAction_ = UIAction::ToggleRun;
                    else if (BtnXRay().contains(nx, ny))  pendingAction_ = UIAction::ToggleXRay;
                    else if (BtnXmas().contains(nx, ny))  pendingAction_ = UIAction::ToggleXmas;
                    else if (BtnNwyr().contains(nx, ny))  pendingAction_ = UIAction::ToggleNwyr;
                    else if (BtnIce().contains(nx, ny))   pendingAction_ = UIAction::ToggleIce;
                    else if (BtnTilt().contains(nx, ny))  pendingAction_ = UIAction::ToggleGravityTilt;
                    else if (BtnBall().contains(nx, ny))  pendingAction_ = UIAction::ThrowBall;
                }
            } else if (distPx < 15.0f && dtMs < 250.0f) {
                // Strict 1-finger tap: place global target marker
                pendingTap_.valid = true;
                pendingTap_.screenNorm = {nx, ny};
            } else if (distPx >= 15.0f && actionMasked == AMOTION_EVENT_ACTION_UP) {
                // Strict 1-finger swipe/flick: launch ball toward lockedAgentId
                const float speedPxMs = distPx / dtMs;
                const Vec2 dir2 = disp * (1.0f / std::max(distPx, 1e-4f));
                const float cy = std::cos(state_.cameraYaw);
                const float sy = std::sin(state_.cameraYaw);
                const Vec3 worldRight{cy, 0.0f, -sy};
                const Vec3 worldFwd{-sy, 0.0f, -cy};
                const Vec3 throwDir = (worldRight * dir2.x + worldFwd * (-dir2.y)).normalized({0.0f, 0.0f, -1.0f});
                pendingSwipe_.valid = true;
                pendingSwipe_.spawnOffsetDir = -throwDir;
                pendingSwipe_.speedMetersPerSec = clampf(5.0f + speedPxMs * 6.5f, 5.0f, 25.0f);
                pendingSwipe_.spawnHeight = 1.1f;
            }
        }

        // All fingers lifted: release all locks
        twoFingerLocked_ = false;
        singleTouchActive_ = false;
        touchOnUI_ = false;
        lastPinchDist_ = 0.0f;
        state_.isDragging = false;
        return 1;
    }

    default:
        return 0;
    }
}

} // namespace hpd
