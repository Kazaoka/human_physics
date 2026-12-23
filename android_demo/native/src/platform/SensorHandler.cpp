#include "platform/SensorHandler.h"

#include <android/log.h>
#include <algorithm>
#include <cmath>

#define HPD_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "HPD", __VA_ARGS__)

namespace hpd {

SensorHandler::~SensorHandler() {
    Shutdown();
}

void SensorHandler::Init(ALooper* looper, int ident) {
    manager_ = ASensorManager_getInstanceForPackage("com.humanphysics.demo");
    if (!manager_) {
        HPD_LOGI("SensorHandler: manager unavailable");
        return;
    }
    linearAccelSensor_ = ASensorManager_getDefaultSensor(manager_, ASENSOR_TYPE_LINEAR_ACCELERATION);
    if (!linearAccelSensor_) {
        accelSensor_ = ASensorManager_getDefaultSensor(manager_, ASENSOR_TYPE_ACCELEROMETER);
    }
    gravitySensor_ = ASensorManager_getDefaultSensor(manager_, ASENSOR_TYPE_GRAVITY);
    queue_ = ASensorManager_createEventQueue(manager_, looper, ident, nullptr, nullptr);
    HPD_LOGI("SensorHandler: linAccel=%d accelFallback=%d gravity=%d",
             linearAccelSensor_ ? 1 : 0, accelSensor_ ? 1 : 0, gravitySensor_ ? 1 : 0);
    OnResume();
}

void SensorHandler::Shutdown() {
    if (manager_ && queue_) {
        OnPause();
        ASensorManager_destroyEventQueue(manager_, queue_);
    }
    queue_ = nullptr;
    manager_ = nullptr;
    linearAccelSensor_ = nullptr;
    accelSensor_ = nullptr;
    gravitySensor_ = nullptr;
}

void SensorHandler::OnResume() {
    if (!queue_) return;
    // Reset spike detector & cooldowns cleanly after sleep/focus return
    hasLastZ_ = false;
    lastZ_ = 0.0f;
    hpBaselineZ_ = 0.0f;
    spikeStartNs_ = 0;
    peakZ_ = 0.0f;
    cooldownUntilNs_ = 0;
    filteredGravity_ = {0.0f, 0.0f, -9.81f}; // Device-local flat face-up baseline (-Z_dev = down)
    ignoreUntilSteady_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(600);
    // Drain stale events queued while paused/asleep
    ASensorEvent stale[16];
    while (ASensorEventQueue_getEvents(queue_, stale, 16) > 0) {}
    if (linearAccelSensor_) {
        ASensorEventQueue_enableSensor(queue_, linearAccelSensor_);
        ASensorEventQueue_setEventRate(queue_, linearAccelSensor_, 10000); // 100 Hz
    } else if (accelSensor_) {
        ASensorEventQueue_enableSensor(queue_, accelSensor_);
        ASensorEventQueue_setEventRate(queue_, accelSensor_, 10000); // 100 Hz fallback
    }
    if (gravitySensor_) {
        ASensorEventQueue_enableSensor(queue_, gravitySensor_);
        ASensorEventQueue_setEventRate(queue_, gravitySensor_, 20000); // 50 Hz
    }
}

void SensorHandler::OnPause() {
    if (!queue_) return;
    if (linearAccelSensor_) ASensorEventQueue_disableSensor(queue_, linearAccelSensor_);
    if (accelSensor_) ASensorEventQueue_disableSensor(queue_, accelSensor_);
    if (gravitySensor_) ASensorEventQueue_disableSensor(queue_, gravitySensor_);
}

bool SensorHandler::PollFloorImpulse(bool touchActive, Vec3& outLocalImpulse) {
    outLocalImpulse = {};
    if (!queue_) return false;
    bool triggered = false;
    Vec3 accumulated{};
    ASensorEvent events[16];
    ssize_t count = 0;

    while ((count = ASensorEventQueue_getEvents(queue_, events, 16)) > 0) {
        for (ssize_t i = 0; i < count; ++i) {
            const ASensorEvent& e = events[i];
            if (e.type == ASENSOR_TYPE_GRAVITY) {
                const Vec3 gRaw{-e.acceleration.x, -e.acceleration.y, -e.acceleration.z};
                filteredGravity_ = lerpVec3(filteredGravity_, gRaw, 0.15f);
            } else if (e.type == ASENSOR_TYPE_LINEAR_ACCELERATION || e.type == ASENSOR_TYPE_ACCELEROMETER) {
                float ax = e.acceleration.x;
                float ay = e.acceleration.y;
                float az = e.acceleration.z;
                if (e.type == ASENSOR_TYPE_ACCELEROMETER) {
                    hpBaselineZ_ = lerpf(hpBaselineZ_, az, 0.15f);
                    az = az - hpBaselineZ_;
                }
                const int64_t tNs = e.timestamp;
                if (!hasLastZ_) {
                    hasLastZ_ = true;
                    lastZ_ = az;
                    continue;
                }
                const float dz = std::fabs(az - lastZ_);
                lastZ_ = az;

                // Exclude touch interaction false positives, post-resume settling, & minimal 70ms refractory period
                if (touchActive || tNs < cooldownUntilNs_ || std::chrono::steady_clock::now() < ignoreUntilSteady_) {
                    spikeStartNs_ = 0;
                    peakZ_ = 0.0f;
                    continue;
                }

                constexpr float kSpikeThresh = 3.2f;
                const float mag = std::max(dz, std::fabs(az));
                if (mag > kSpikeThresh) {
                    // Extract full 3-axis impulse vector (device local frame) & allow stacking!
                    accumulated += Vec3{ax, ay, az};
                    triggered = true;
                    cooldownUntilNs_ = tNs + 70000000LL; // 70ms minimal cooldown so 2/3-tap rhythms pass straight through!
                    HPD_LOGI("3-axis back-tap impulse: (%.2f, %.2f, %.2f) dz=%.2f", ax, ay, az, dz);
                }
            }
        }
    }
    if (triggered) {
        outLocalImpulse = accumulated;
    }
    return triggered;
}

float SensorHandler::Poll(bool touchDragging) {
    Vec3 imp{};
    if (!PollFloorImpulse(touchDragging, imp)) return 0.0f;
    return clampf(imp.length() / 12.0f, 0.25f, 1.0f);
}

} // namespace hpd
