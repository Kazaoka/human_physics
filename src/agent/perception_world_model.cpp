#include "agent/perception_world_model.hpp"
#include "math/numeric.hpp"

#include <algorithm>
#include <cmath>

namespace human_sim::agent {

namespace {

// Half-angle of visual field of view (105 degrees from gaze center, total 210 deg binocular FOV)
constexpr double kMaxFieldOfViewHalfAngleRad = 105.0 * (math::kPi / 180.0);
constexpr std::size_t kMaxTargetHistorySamples = 20;

// Checks whether the line segment from eyePos to targetPos intersects an axis-aligned box obstacle
// inflated by safetyMarginMeters in the XY plane and Z range.
bool segmentIntersectsObstacle(
    const math::Vec3& startPos,
    const math::Vec3& endPos,
    const EnvironmentObstacle& obs) noexcept {
    const math::Vec3 minCorner = obs.positionMeters - obs.halfExtentsMeters;
    const math::Vec3 maxCorner = obs.positionMeters + obs.halfExtentsMeters;
    const math::Vec3 dir = endPos - startPos;

    double tMin = 0.0;
    double tMax = 1.0;
    const double p[3] = {startPos.x, startPos.y, startPos.z};
    const double d[3] = {dir.x, dir.y, dir.z};
    const double bMin[3] = {minCorner.x, minCorner.y, minCorner.z};
    const double bMax[3] = {maxCorner.x, maxCorner.y, maxCorner.z};

    for (int axis = 0; axis < 3; ++axis) {
        if (std::abs(d[axis]) < 1e-9) {
            if (p[axis] < bMin[axis] || p[axis] > bMax[axis]) {
                return false;
            }
        } else {
            double t1 = (bMin[axis] - p[axis]) / d[axis];
            double t2 = (bMax[axis] - p[axis]) / d[axis];
            if (t1 > t2) {
                std::swap(t1, t2);
            }
            tMin = std::max(tMin, t1);
            tMax = std::min(tMax, t2);
            if (tMin > tMax) {
                return false;
            }
        }
    }
    return tMin < 0.98 && tMax > 0.02;
}

} // namespace

void WorldModel::reset() noexcept {
    latestPerception_ = PerceptionSnapshot{};
    targetEstimate_ = EstimatedTargetState{};
    targetHistory_.clear();
    estimatedObstacles_.clear();
    currentTask_ = TaskSpecification{};
}

PerceptionSnapshot WorldModel::observe(const EnvironmentGroundTruth& gt) const {
    PerceptionSnapshot snap{};
    snap.observationTimeSeconds = gt.simulationTimeSeconds;
    snap.selfPelvisPositionMeters = gt.pelvisPositionMeters;
    snap.selfComPositionMeters = gt.comPositionMeters;
    snap.selfComVelocityMetersPerSecond = gt.comVelocityMetersPerSecond;
    snap.selfRightShoulderPositionMeters = gt.rightShoulderPositionMeters;
    snap.selfRightHandPositionMeters = gt.rightHandPositionMeters;
    snap.selfRightHandVelocityMetersPerSecond = gt.rightHandVelocityMetersPerSecond;
    snap.leftEyePositionMeters = gt.leftEyePositionMeters;
    snap.rightEyePositionMeters = gt.rightEyePositionMeters;
    snap.gazeDirectionUnitWorld = gt.gazeDirectionUnitWorld;
    snap.stabilityMarginMeters = gt.stabilityMarginMeters;
    snap.comInsideSupport = gt.comInsideSupport;
    snap.leftFootGrounded = gt.leftFootGrounded;
    snap.rightFootGrounded = gt.rightFootGrounded;

    snap.targetExists = gt.hasTarget;
    snap.observedTargetRadiusMeters = gt.targetRadiusMeters;

    if (gt.hasTarget) {
        const math::Vec3 eyeMid = (gt.leftEyePositionMeters + gt.rightEyePositionMeters) * 0.5;
        const math::Vec3 toTargetUnit =
            math::tryNormalize(gt.targetPositionMeters - eyeMid)
                .value_or(math::Vec3{1.0, 0.0, 0.0});
        const double cosEcc =
            std::clamp(math::dot(gt.gazeDirectionUnitWorld, toTargetUnit), -1.0, 1.0);
        snap.gazeEccentricityRadians = std::acos(cosEcc);
        snap.targetInFieldOfView =
            (snap.gazeEccentricityRadians <= kMaxFieldOfViewHalfAngleRad);

        bool leftBlocked = false;
        bool rightBlocked = false;
        for (const EnvironmentObstacle& obs : gt.obstacles) {
            if (segmentIntersectsObstacle(gt.leftEyePositionMeters, gt.targetPositionMeters, obs)) {
                leftBlocked = true;
            }
            if (segmentIntersectsObstacle(gt.rightEyePositionMeters, gt.targetPositionMeters, obs)) {
                rightBlocked = true;
            }
        }
        snap.visibleFromLeftEye = snap.targetInFieldOfView && !leftBlocked;
        snap.visibleFromRightEye = snap.targetInFieldOfView && !rightBlocked;
        snap.targetOccludedByObstacle = leftBlocked && rightBlocked;
        snap.targetVisible = snap.visibleFromLeftEye || snap.visibleFromRightEye;

        if (snap.targetVisible) {
            snap.observedTargetPositionMeters = gt.targetPositionMeters;
            snap.observedTargetVelocityMetersPerSecond = gt.targetVelocityMetersPerSecond;
        }
    }

    snap.observedObstacles.reserve(gt.obstacles.size());
    for (const EnvironmentObstacle& obs : gt.obstacles) {
        ObservedObstacle o{};
        o.obstacleId = obs.obstacleId;
        o.shape = obs.shape;
        o.observedPositionMeters = obs.positionMeters;
        o.observedVelocityMetersPerSecond = obs.linearVelocityMetersPerSecond;
        o.halfExtentsMeters = obs.halfExtentsMeters;
        o.radiusMeters = obs.radiusMeters;
        o.isDynamic = obs.isDynamic;
        o.allowContact = obs.allowContact;
        o.hazardWeight = obs.hazardWeight;
        o.observationTimeSeconds = gt.simulationTimeSeconds;
        snap.observedObstacles.push_back(o);
    }

    return snap;
}

void WorldModel::updateFromPerception(
    const PerceptionSnapshot& perception,
    const TaskSpecification& currentTask) {
    latestPerception_ = perception;
    currentTask_ = currentTask;
    estimatedObstacles_ = perception.observedObstacles;

    if (!perception.targetExists) {
        targetEstimate_ = EstimatedTargetState{};
        targetHistory_.clear();
        return;
    }

    if (perception.targetVisible) {
        targetHistory_.push_back(TargetObservationSample{
            perception.observationTimeSeconds,
            perception.observedTargetPositionMeters});
        while (targetHistory_.size() > kMaxTargetHistorySamples) {
            targetHistory_.pop_front();
        }

        // Estimate velocity from observation history (finite difference over stored window,
        // clamped to physically plausible object speed <= 5.0 m/s so target jump/reset does not spike)
        math::Vec3 estimatedVel = perception.observedTargetVelocityMetersPerSecond;
        if (targetHistory_.size() >= 2) {
            const auto& prev = targetHistory_[targetHistory_.size() - 2];
            const auto& newest = targetHistory_.back();
            const double dt = newest.timestampSeconds - prev.timestampSeconds;
            const double stepDist = math::length(newest.positionMeters - prev.positionMeters);
            if (dt > 1e-4 && stepDist < 0.25) {
                const auto& oldest = targetHistory_.front();
                const double totalDt = newest.timestampSeconds - oldest.timestampSeconds;
                if (totalDt > 1e-4) {
                    const math::Vec3 rawVel = (newest.positionMeters - oldest.positionMeters) / totalDt;
                    if (math::length(rawVel) <= 5.0) {
                        estimatedVel = rawVel;
                    }
                }
            } else if (stepDist >= 0.25) {
                // Discontinuous target jump (new target placed): reset history window
                targetHistory_.clear();
                targetHistory_.push_back(newest);
            }
        }

        targetEstimate_.hasEstimate = true;
        targetEstimate_.currentlyVisible = true;
        targetEstimate_.lastSeenTimeSeconds = perception.observationTimeSeconds;
        targetEstimate_.timeSinceLastSeenSeconds = 0.0;
        targetEstimate_.estimatedPositionMeters = perception.observedTargetPositionMeters;
        targetEstimate_.estimatedVelocityMetersPerSecond = estimatedVel;
        // Small baseline sensory uncertainty (~1 cm + eccentricity factor)
        targetEstimate_.positionUncertaintyMeters =
            0.008 + 0.015 * (perception.gazeEccentricityRadians / math::kPi);
    } else if (targetEstimate_.hasEstimate) {
        // Target lost / occluded: dead-reckon for a short period and grow uncertainty with time
        const double dtSinceSeen =
            std::max(0.0, perception.observationTimeSeconds - targetEstimate_.lastSeenTimeSeconds);
        const double stepDt =
            std::max(0.0, dtSinceSeen - targetEstimate_.timeSinceLastSeenSeconds);
        targetEstimate_.currentlyVisible = false;
        targetEstimate_.timeSinceLastSeenSeconds = dtSinceSeen;
        targetEstimate_.estimatedPositionMeters +=
            targetEstimate_.estimatedVelocityMetersPerSecond * stepDt;
        // Uncertainty grows at 0.25 m/s plus velocity-dependent diffusion
        const double speed = math::length(targetEstimate_.estimatedVelocityMetersPerSecond);
        targetEstimate_.positionUncertaintyMeters =
            0.02 + dtSinceSeen * (0.25 + 0.35 * speed);
    }
}

math::Vec3 WorldModel::predictTargetPosition(double deltaTimeSeconds) const noexcept {
    if (!targetEstimate_.hasEstimate) {
        return math::Vec3{};
    }
    const double clampedDt = std::clamp(deltaTimeSeconds, 0.0, 10.0);
    return targetEstimate_.estimatedPositionMeters +
           targetEstimate_.estimatedVelocityMetersPerSecond * clampedDt;
}

math::Vec3 WorldModel::predictObstaclePosition(
    const ObservedObstacle& obstacle,
    double deltaTimeSeconds) const noexcept {
    const double clampedDt = std::clamp(deltaTimeSeconds, 0.0, 10.0);
    return obstacle.observedPositionMeters +
           obstacle.observedVelocityMetersPerSecond * clampedDt;
}

JsonValue WorldModel::toJson() const {
    constexpr double kRadToDeg = 180.0 / math::kPi;
    JsonArray obsArray;
    for (const ObservedObstacle& o : estimatedObstacles_) {
        JsonObject oObj;
        oObj["id"] = JsonValue(o.obstacleId);
        oObj["position"] = vec3ToJson(o.observedPositionMeters);
        oObj["velocity"] = vec3ToJson(o.observedVelocityMetersPerSecond);
        oObj["halfExtents"] = vec3ToJson(o.halfExtentsMeters);
        oObj["isDynamic"] = JsonValue(o.isDynamic);
        obsArray.push_back(JsonValue(std::move(oObj)));
    }

    JsonObject obj;
    obj["targetVisible"] = JsonValue(latestPerception_.targetVisible);
    obj["targetInFieldOfView"] = JsonValue(latestPerception_.targetInFieldOfView);
    obj["targetOccluded"] = JsonValue(latestPerception_.targetOccludedByObstacle);
    obj["gazeEccentricityDegrees"] =
        JsonValue(latestPerception_.gazeEccentricityRadians * kRadToDeg);
    obj["hasTargetEstimate"] = JsonValue(targetEstimate_.hasEstimate);
    obj["timeSinceLastSeenSeconds"] = JsonValue(targetEstimate_.timeSinceLastSeenSeconds);
    obj["estimatedTargetPosition"] = vec3ToJson(targetEstimate_.estimatedPositionMeters);
    obj["estimatedTargetVelocity"] = vec3ToJson(targetEstimate_.estimatedVelocityMetersPerSecond);
    obj["targetUncertaintyMeters"] = JsonValue(targetEstimate_.positionUncertaintyMeters);
    obj["obstacles"] = JsonValue(std::move(obsArray));
    return JsonValue(std::move(obj));
}

} // namespace human_sim::agent
