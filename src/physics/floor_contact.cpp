#include "physics/floor_contact.hpp"

#include <algorithm>
#include <cmath>

namespace human_sim::physics {

namespace {

using math::cross;
using math::dot;

struct SolverContact {
    Vec3 leverWorld{};          // from body center to contact point, world frame
    double separationMeters{0.0};
    double restitutionTargetVelocity{0.0};
    double minNormalVelocity{0.0};
    double normalEffectiveMass{1.0};
    double normalImpulseAccumulated{0.0};
    double tangentEffectiveMass[2]{1.0, 1.0};
    double frictionImpulseAccumulated[2]{0.0, 0.0};
};

// Effective inverse mass along a unit direction d at lever arm r.
double effectiveMass(const RigidBody& body, const Mat3& invInertiaWorld, const Vec3& lever, const Vec3& d) {
    const Vec3 rotational = cross(invInertiaWorld * cross(lever, d), lever);
    return body.inverseMass + dot(d, rotational);
}

void applyImpulse(RigidBody& body, const Mat3& invInertiaWorld, const Vec3& lever, const Vec3& impulse) {
    body.linearVelocity += impulse * body.inverseMass;
    body.angularVelocity += invInertiaWorld * cross(lever, impulse);
}

} // namespace

FloorContactSolver::FloorContactSolver(const FloorContactParams& params) noexcept
    : params_(params) {}

std::vector<FloorContact> FloorContactSolver::solve(
    RigidBody& body,
    const std::vector<Vec3>& localCorners,
    double dtSeconds) const {
    if (!std::isfinite(dtSeconds) || dtSeconds <= 0.0) {
        return {};
    }

    const Mat3 invInertiaWorld = body.inverseInertiaWorld();
    const Vec3 xAxis{1.0, 0.0, 0.0};
    const Vec3 yAxis{0.0, 1.0, 0.0};
    const Vec3 zAxis{0.0, 0.0, 1.0};

    std::vector<SolverContact> contacts;
    contacts.reserve(localCorners.size());

    for (const Vec3& localCorner : localCorners) {
        const Vec3 lever = body.orientation.rotate(localCorner);
        const double separation = (body.position + lever).z;
        if (separation > params_.contactDistanceMeters) {
            continue;
        }

        SolverContact contact;
        contact.leverWorld = lever;
        contact.separationMeters = separation;

        // Speculative limit: do not let the corner pass the floor within this step.
        // Penetrating corners are pushed out with Baumgarte bias.
        const double normalVelocity0 = body.velocityAtWorldOffset(lever).z;
        if (separation >= 0.0) {
            contact.minNormalVelocity = -separation / dtSeconds;
        } else {
            contact.minNormalVelocity =
                params_.positionCorrectionBaumgarte * (-separation - params_.contactSlopMeters) / dtSeconds;
        }
        if (normalVelocity0 < -params_.restitutionThresholdMetersPerSecond) {
            contact.restitutionTargetVelocity = -params_.restitution * normalVelocity0;
            contact.minNormalVelocity = std::max(contact.minNormalVelocity, contact.restitutionTargetVelocity);
        }

        contact.normalEffectiveMass = effectiveMass(body, invInertiaWorld, lever, zAxis);
        contact.tangentEffectiveMass[0] = effectiveMass(body, invInertiaWorld, lever, xAxis);
        contact.tangentEffectiveMass[1] = effectiveMass(body, invInertiaWorld, lever, yAxis);
        contacts.push_back(contact);
    }

    for (int iteration = 0; iteration < params_.solverIterations; ++iteration) {
        for (SolverContact& contact : contacts) {
            // Normal constraint: normal velocity >= minNormalVelocity, impulses are non-negative.
            const double normalVelocity = body.velocityAtWorldOffset(contact.leverWorld).z;
            const double delta = (contact.minNormalVelocity - normalVelocity) / contact.normalEffectiveMass;
            const double newAccumulated = std::max(0.0, contact.normalImpulseAccumulated + delta);
            const double appliedNormal = newAccumulated - contact.normalImpulseAccumulated;
            contact.normalImpulseAccumulated = newAccumulated;
            applyImpulse(body, invInertiaWorld, contact.leverWorld, zAxis * appliedNormal);

            // Isotropic Coulomb friction in the XY floor plane, radially clamped to mu * normalImpulse.
            const Vec3 relVel = body.velocityAtWorldOffset(contact.leverWorld);
            const double deltaFx = -relVel.x / contact.tangentEffectiveMass[0];
            const double deltaFy = -relVel.y / contact.tangentEffectiveMass[1];

            double nextFx = contact.frictionImpulseAccumulated[0] + deltaFx;
            double nextFy = contact.frictionImpulseAccumulated[1] + deltaFy;
            const double maxFriction = params_.friction * contact.normalImpulseAccumulated;
            const double frictionMagnitude = std::hypot(nextFx, nextFy);
            if (frictionMagnitude > maxFriction && frictionMagnitude > math::kDegenerateEpsilon) {
                const double scale = maxFriction / frictionMagnitude;
                nextFx *= scale;
                nextFy *= scale;
            }

            const Vec3 appliedFriction{
                nextFx - contact.frictionImpulseAccumulated[0],
                nextFy - contact.frictionImpulseAccumulated[1],
                0.0};
            contact.frictionImpulseAccumulated[0] = nextFx;
            contact.frictionImpulseAccumulated[1] = nextFy;
            applyImpulse(body, invInertiaWorld, contact.leverWorld, appliedFriction);
        }
    }

    std::vector<FloorContact> report;
    report.reserve(contacts.size());
    const double invDt = 1.0 / dtSeconds;
    for (const SolverContact& contact : contacts) {
        const Vec3 postVelocity = body.velocityAtWorldOffset(contact.leverWorld);
        FloorContact entry;
        entry.worldPosition = body.position + contact.leverWorld;
        entry.contactNormal = zAxis;
        entry.separationMeters = contact.separationMeters;
        entry.penetrationMeters = std::max(0.0, -contact.separationMeters);
        entry.normalImpulseNs = contact.normalImpulseAccumulated;
        entry.frictionImpulseNs = std::hypot(
            contact.frictionImpulseAccumulated[0], contact.frictionImpulseAccumulated[1]);
        entry.normalForceNewtons = entry.normalImpulseNs * invDt;
        entry.frictionForceNewtons = entry.frictionImpulseNs * invDt;
        entry.slipSpeedMetersPerSecond = std::hypot(postVelocity.x, postVelocity.y);
        report.push_back(entry);
    }
    return report;
}

} // namespace human_sim::physics
