#pragma once

#include <android/looper.h>
#include <android/sensor.h>
#include <chrono>

#include "math/MathTypes.h"

namespace hpd {

class SensorHandler {
public:
    SensorHandler() = default;
    ~SensorHandler();

    void Init(ALooper* looper, int ident);
    void Shutdown();
    void OnResume();
    void OnPause();

    // Poll queued sensor events; returns true and fills outLocalImpulse (ax, ay, az)
    // whenever a Z-axis back-tap spike is detected. Minimal cooldown allows rapid multi-tap stacking.
    bool PollFloorImpulse(bool touchActive, Vec3& outLocalImpulse);
    float Poll(bool touchDragging);

    Vec3 Gravity() const { return filteredGravity_; }

private:
    ASensorManager* manager_ = nullptr;
    const ASensor* linearAccelSensor_ = nullptr;
    const ASensor* accelSensor_ = nullptr;
    const ASensor* gravitySensor_ = nullptr;
    ASensorEventQueue* queue_ = nullptr;

    Vec3 filteredGravity_{0.0f, 0.0f, -9.81f}; // Device-local flat face-up baseline (-Z_dev = down)
    bool hasLastZ_ = false;
    float lastZ_ = 0.0f;
    float hpBaselineZ_ = 0.0f;
    int64_t spikeStartNs_ = 0;
    float peakZ_ = 0.0f;
    int64_t cooldownUntilNs_ = 0;
    std::chrono::steady_clock::time_point ignoreUntilSteady_{};
};

} // namespace hpd
