#include "agent/task_goal.hpp"

#include <algorithm>
#include <cmath>

namespace human_sim::agent {

std::string_view strategyKindToString(StrategyKind kind) noexcept {
    switch (kind) {
        case StrategyKind::StandAndReach:
            return "StandAndReach";
        case StrategyKind::SingleStepAndReach:
            return "SingleStepAndReach";
        case StrategyKind::WalkDirectAndReach:
            return "WalkDirectAndReach";
        case StrategyKind::JogDirectAndReach:
            return "JogDirectAndReach";
        case StrategyKind::RunDirectAndReach:
            return "RunDirectAndReach";
        case StrategyKind::DetourLeftAndReach:
            return "DetourLeftAndReach";
        case StrategyKind::DetourRightAndReach:
            return "DetourRightAndReach";
        case StrategyKind::WaitAndIntercept:
            return "WaitAndIntercept";
        case StrategyKind::CrouchAndReach:
            return "CrouchAndReach";
        case StrategyKind::JumpAndReach:
            return "JumpAndReach";
        case StrategyKind::SearchTarget:
            return "SearchTarget";
        case StrategyKind::RecoverSafeStance:
            return "RecoverSafeStance";
        case StrategyKind::Unreachable:
            return "Unreachable";
    }
    return "Unknown";
}

TaskParseResult parseTaskFromJsonObject(
    const JsonValue& rootObj,
    std::int64_t requestId) {
    TaskSpecification spec{};
    spec.active = true;
    spec.requestId = requestId;

    const JsonValue* goalVal = rootObj.find("goal");
    if (goalVal == nullptr || !goalVal->isObject()) {
        return TaskParseResult{false, {}, "set_task requires a 'goal' object"};
    }

    if (const JsonValue* actVal = goalVal->find("action"); actVal != nullptr && actVal->isString()) {
        const std::string& actStr = actVal->asString();
        if (actStr == "grasp") {
            spec.goal.action = TaskAction::Grasp;
        } else if (actStr == "touch") {
            spec.goal.action = TaskAction::Touch;
        } else if (actStr == "inspect") {
            spec.goal.action = TaskAction::Inspect;
        } else {
            return TaskParseResult{false, {}, "Unknown goal.action: " + actStr};
        }
    }

    if (const JsonValue* effVal = goalVal->find("effector"); effVal != nullptr && effVal->isString()) {
        const std::string& effStr = effVal->asString();
        if (effStr == "right_hand") {
            spec.goal.effector = EffectorType::RightHand;
        } else if (effStr == "left_hand") {
            spec.goal.effector = EffectorType::LeftHand;
        } else if (effStr == "either_hand") {
            spec.goal.effector = EffectorType::EitherHand;
        } else {
            return TaskParseResult{false, {}, "Unknown goal.effector: " + effStr};
        }
    }

    if (const JsonValue* idVal = goalVal->find("targetId"); idVal != nullptr) {
        if (!idVal->isNumber() || !std::isfinite(idVal->asNumber())) {
            return TaskParseResult{false, {}, "goal.targetId must be a finite number"};
        }
        spec.goal.targetId = static_cast<std::int64_t>(idVal->asNumber());
    }

    if (const JsonValue* posVal = goalVal->find("position"); posVal != nullptr && posVal->isObject()) {
        const JsonValue* px = posVal->find("x");
        const JsonValue* py = posVal->find("y");
        const JsonValue* pz = posVal->find("z");
        if (px == nullptr || py == nullptr || pz == nullptr ||
            !px->isNumber() || !py->isNumber() || !pz->isNumber() ||
            !std::isfinite(px->asNumber()) || !std::isfinite(py->asNumber()) || !std::isfinite(pz->asNumber())) {
            return TaskParseResult{false, {}, "goal.position requires finite x, y, z"};
        }
        if (std::abs(px->asNumber()) > 100.0 || std::abs(py->asNumber()) > 100.0 ||
            pz->asNumber() < -2.0 || pz->asNumber() > 10.0) {
            return TaskParseResult{false, {}, "goal.position coordinates out of bounds"};
        }
        spec.goal.initialTargetPositionMeters =
            math::Vec3{px->asNumber(), py->asNumber(), pz->asNumber()};
    }

    if (const JsonValue* velVal = goalVal->find("velocity"); velVal != nullptr && velVal->isObject()) {
        const JsonValue* vx = velVal->find("x");
        const JsonValue* vy = velVal->find("y");
        const JsonValue* vz = velVal->find("z");
        if (vx == nullptr || vy == nullptr || vz == nullptr ||
            !vx->isNumber() || !vy->isNumber() || !vz->isNumber() ||
            !std::isfinite(vx->asNumber()) || !std::isfinite(vy->asNumber()) || !std::isfinite(vz->asNumber())) {
            return TaskParseResult{false, {}, "goal.velocity requires finite x, y, z"};
        }
        if (std::hypot(vx->asNumber(), std::hypot(vy->asNumber(), vz->asNumber())) > 15.0) {
            return TaskParseResult{false, {}, "goal.velocity magnitude exceeds 15 m/s limit"};
        }
        spec.goal.targetVelocityMetersPerSecond =
            math::Vec3{vx->asNumber(), vy->asNumber(), vz->asNumber()};
    }

    if (const JsonValue* condVal = rootObj.find("conditions"); condVal != nullptr && condVal->isObject()) {
        auto readUnitWeight = [&](const char* key, double& target) -> bool {
            const JsonValue* v = condVal->find(key);
            if (v == nullptr) {
                return true;
            }
            if (!v->isNumber() || !std::isfinite(v->asNumber()) ||
                v->asNumber() < 0.0 || v->asNumber() > 1.0) {
                return false;
            }
            target = v->asNumber();
            return true;
        };
        if (!readUnitWeight("urgency", spec.conditions.urgency) ||
            !readUnitWeight("safetyPriority", spec.conditions.safetyPriority) ||
            !readUnitWeight("energyPriority", spec.conditions.energyPriority)) {
            return TaskParseResult{
                false,
                {},
                "conditions urgency, safetyPriority, energyPriority must be finite in [0.0, 1.0]"};
        }
        if (const JsonValue* ph = condVal->find("preferredHand"); ph != nullptr && ph->isString()) {
            spec.conditions.preferredHand = ph->asString();
        }
        if (const JsonValue* ar = condVal->find("allowRunning"); ar != nullptr && ar->isBool()) {
            spec.conditions.allowRunning = ar->asBool();
        }
        if (const JsonValue* aj = condVal->find("allowJumping"); aj != nullptr && aj->isBool()) {
            spec.conditions.allowJumping = aj->asBool();
        }
        if (const JsonValue* ac = condVal->find("avoidContact"); ac != nullptr && ac->isBool()) {
            spec.conditions.avoidObstacleContact = ac->asBool();
        }
        if (const JsonValue* rf = condVal->find("retryOnFailure"); rf != nullptr && rf->isBool()) {
            spec.conditions.retryOnFailure = rf->asBool();
        }
        if (const JsonValue* at = condVal->find("allowedTimeSeconds");
            at != nullptr && at->isNumber() && std::isfinite(at->asNumber()) && at->asNumber() > 0.1) {
            spec.conditions.allowedTimeSeconds = std::clamp(at->asNumber(), 0.5, 300.0);
        }
        if (const JsonValue* pt = condVal->find("positionToleranceMeters");
            pt != nullptr && pt->isNumber() && std::isfinite(pt->asNumber()) && pt->asNumber() > 0.002) {
            spec.conditions.positionToleranceMeters = std::clamp(pt->asNumber(), 0.005, 0.25);
        }
    }

    return TaskParseResult{true, std::move(spec), {}};
}

JsonValue taskSpecificationToJson(const TaskSpecification& task) {
    JsonObject goalObj;
    goalObj["action"] = JsonValue(
        task.goal.action == TaskAction::Grasp
            ? "grasp"
            : task.goal.action == TaskAction::Touch
                  ? "touch"
                  : "inspect");
    goalObj["effector"] = JsonValue(
        task.goal.effector == EffectorType::RightHand
            ? "right_hand"
            : task.goal.effector == EffectorType::LeftHand
                  ? "left_hand"
                  : "either_hand");
    goalObj["targetId"] = JsonValue(task.goal.targetId);
    goalObj["position"] = vec3ToJson(task.goal.initialTargetPositionMeters);
    goalObj["velocity"] = vec3ToJson(task.goal.targetVelocityMetersPerSecond);

    JsonObject condObj;
    condObj["urgency"] = JsonValue(task.conditions.urgency);
    condObj["safetyPriority"] = JsonValue(task.conditions.safetyPriority);
    condObj["energyPriority"] = JsonValue(task.conditions.energyPriority);
    condObj["preferredHand"] = JsonValue(task.conditions.preferredHand);
    condObj["allowRunning"] = JsonValue(task.conditions.allowRunning);
    condObj["allowJumping"] = JsonValue(task.conditions.allowJumping);
    condObj["avoidContact"] = JsonValue(task.conditions.avoidObstacleContact);
    condObj["retryOnFailure"] = JsonValue(task.conditions.retryOnFailure);
    condObj["allowedTimeSeconds"] = JsonValue(task.conditions.allowedTimeSeconds);
    condObj["positionToleranceMeters"] = JsonValue(task.conditions.positionToleranceMeters);

    JsonObject obj;
    obj["active"] = JsonValue(task.active);
    obj["requestId"] = JsonValue(task.requestId);
    obj["goal"] = JsonValue(std::move(goalObj));
    obj["conditions"] = JsonValue(std::move(condObj));
    return JsonValue(std::move(obj));
}

} // namespace human_sim::agent
