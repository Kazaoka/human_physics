"""Physiological Human Musculoskeletal Limits, Energetics & Motor-Control Objective Library.

Single source of truth for both CPU MuJoCo evaluators/ES trainers (NumPy) and GPU Warp PPO trainers (PyTorch).
Every parameter and law is grounded in peer-reviewed human biomechanics literature:
  1. Asymmetric Human Isometric Peak Joint Torques (Anderson et al. 2007; Rajagopal et al. 2016 OpenSim; Winter 2009):
     - Knee extension (quadriceps ~230 Nm) vs flexion (hamstrings ~135 Nm)
     - Ankle plantarflexion (triceps surae ~155 Nm) vs dorsiflexion (tibialis anterior ~48 Nm)
     - Hip extension (glute/ham ~250 Nm) vs flexion (iliopsoas ~170 Nm)
     - Trunk extension (~230 Nm) vs flexion (~160 Nm); Elbow flexion (~75 Nm) vs extension (~55 Nm)
  2. Hill Force-Velocity Torque Ceiling (Hill 1938; Zajac 1989; Anderson et al. 2007):
     - Concentric shortening (tau * qvel > 0) loses force hyperbolically: (1 - v/vmax) / (1 + 2.5 v/vmax)
     - Eccentric braking (tau * qvel < 0) enhances capacity up to ~1.35x isometric
  3. Crowninshield & Brand (1981) Muscle Endurance / Cubic Fatigue Law:
     - Minimizing sum((|tau_i| / tau_FV_i)^3) prevents localized muscle overload & crouched-knee quadriceps burn
  4. Margaria (1968) / Kuo (2005) / Falisse et al. (2019) Metabolic Cost of Transport (CoT):
     - Positive concentric work efficiency eta_+ = 0.25, negative eccentric work efficiency eta_- = 1.20
     - Naturally selects straight-knee inverted-pendulum stance vaulting & passive pendular swing
  5. Uno, Kawato & Suzuki (1989) Minimum Torque-Change Model & Physiological Rate of Force Development (RFD):
     - Minimizing RMS((d_tau / dt) / tau_iso) produces smooth bell-shaped human velocity profiles without robotic jitter.

Joint index order (33 DOF, verified against models/phc_humanoid.xml):
  0..2  abdomen_z/y/x (+y=flex, -y=ext)     3..5  chest_z/y/x (+y=flex, -y=ext)    6..8  neck_z/y/x
  9..11 r_shoulder_y/x/z                    12    r_elbow (-q=flex, +q=ext)        13    r_wrist_y
  14..16 l_shoulder_y/x/z                   17    l_elbow (-q=flex, +q=ext)        18    l_wrist_y
  19..21 r_hip_y/x/z (+y=ext, -y=flex)      22    r_knee (+q=flex, -q=ext)         23..24 r_ankle_y/x (+y=PF, -y=DF)  25 r_toe_y
  26..28 l_hip_y/x/z (+y=ext, -y=flex)      29    l_knee (+q=flex, -q=ext)         30..31 l_ankle_y/x (+y=PF, -y=DF)  32 l_toe_y
"""

from __future__ import annotations

import numpy as np

# Physiological peak isometric torque (Nm) for ~74 kg healthy young adult in MuJoCo +q / -q joint sign conventions
TAU_POS_MAX = np.array([
    # abdomen z, y(+flex), x | chest z, y(+flex), x | neck z, y, x
    140.0, 160.0, 140.0, 120.0, 135.0, 120.0, 35.0, 35.0, 30.0,
    # r_sh y, x, z | r_elbow (+ext) | r_wrist
    105.0, 90.0, 70.0, 55.0, 22.0,
    # l_sh y, x, z | l_elbow (+ext) | l_wrist
    105.0, 90.0, 70.0, 55.0, 22.0,
    # r_hip y(+ext), x, z | r_knee (+flex) | r_ankle y(+PF), x | r_toe
    250.0, 160.0, 110.0, 135.0, 155.0, 60.0, 28.0,
    # l_hip y(+ext), x, z | l_knee (+flex) | l_ankle y(+PF), x | l_toe
    250.0, 160.0, 110.0, 135.0, 155.0, 60.0, 28.0,
], dtype=np.float64)

TAU_NEG_MAX = np.array([
    # abdomen z, y(-ext), x | chest z, y(-ext), x | neck z, y, x
    140.0, 230.0, 140.0, 120.0, 195.0, 120.0, 35.0, 45.0, 30.0,
    # r_sh y, x, z | r_elbow (-flex) | r_wrist
    105.0, 90.0, 70.0, 75.0, 22.0,
    # l_sh y, x, z | l_elbow (-flex) | l_wrist
    105.0, 90.0, 70.0, 75.0, 22.0,
    # r_hip y(-flex), x, z | r_knee (-ext) | r_ankle y(-DF), x | r_toe
    170.0, 160.0, 110.0, 230.0, 48.0, 60.0, 18.0,
    # l_hip y(-flex), x, z | l_knee (-ext) | l_ankle y(-DF), x | l_toe
    170.0, 160.0, 110.0, 230.0, 48.0, 60.0, 18.0,
], dtype=np.float64)

# Physiological unloaded maximum joint angular velocity (rad/s) for Hill Force-Velocity hyperbola
OMEGA_MAX = np.array([
    # abdomen, chest, neck
    7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 10.0, 10.0, 10.0,
    # r_arm, l_arm
    15.0, 15.0, 15.0, 16.0, 18.0,
    15.0, 15.0, 15.0, 16.0, 18.0,
    # r_leg (hip, knee, ankle, toe), l_leg
    11.5, 10.0, 10.0, 14.0, 12.5, 10.0, 15.0,
    11.5, 10.0, 10.0, 14.0, 12.5, 10.0, 15.0,
], dtype=np.float64)

TAU_ISO_SCALE = 0.5 * (TAU_POS_MAX + TAU_NEG_MAX)
KNEE_IDXS = (22, 29)
ANKLE_Y_IDXS = (23, 30)


def hill_fv_ceiling_np(tau: np.ndarray, qvel: np.ndarray) -> np.ndarray:
    """Dynamic physiological joint torque capacity tau_FV(qvel, direction) in Nm."""
    tau_iso = np.where(tau >= 0.0, TAU_POS_MAX, TAU_NEG_MAX)
    power = tau * qvel
    vr = np.abs(qvel) / OMEGA_MAX
    fv_conc = np.maximum(0.15, (1.0 - np.minimum(vr, 0.95)) / (1.0 + 2.5 * vr))
    fv_ecc = 1.0 + 0.35 * np.minimum(vr, 1.0)
    return tau_iso * np.where(power >= 0.0, fv_conc, fv_ecc)


def compute_muscle_metrics_np(
    tau_seq: np.ndarray,
    qvel_seq: np.ndarray,
    dt: float = 0.02,
    dist_m: float | None = None,
    body_mass: float = 74.0,
) -> dict[str, float]:
    """Compute human physiological muscle effort, Hill F-V violation, CoT, and Min Torque-Change metrics.

    Args:
        tau_seq: (T, 33) joint actuator torques in Nm.
        qvel_seq: (T, 33) joint angular velocities in rad/s.
        dt: control step period in seconds.
        dist_m: optional horizontal distance covered over T*dt seconds (for Cost of Transport).
        body_mass: humanoid mass in kg (~74 kg for hs=ms=1.0).
    """
    tau = np.asarray(tau_seq, dtype=np.float64)
    qv = np.asarray(qvel_seq, dtype=np.float64)
    if tau.ndim != 2 or tau.shape[0] < 3:
        return dict(
            fatigue_cubic=0.0,
            fv_excess=0.0,
            torque_rate=0.0,
            metabolic_w_kg=0.0,
            cot=0.0,
            knee_ext_fatigue=0.0,
            ankle_df_excess=0.0,
            peak_util=0.0,
        )

    tau_fv = hill_fv_ceiling_np(tau, qv)
    util = np.abs(tau) / np.maximum(tau_fv, 1.0)

    # 1. Crowninshield & Brand (1981) cubic muscle endurance cost
    fatigue_cubic = float(np.mean(util ** 3))
    # 2. Hill Force-Velocity physiological ceiling excess (penalizes superhuman fast-velocity torque spikes)
    fv_excess = float(np.mean(np.maximum(0.0, util - 0.85) ** 2))
    peak_util = float(np.percentile(util, 99))

    # 3. Uno, Kawato & Suzuki (1989) Minimum Torque-Change (normalized RFD in 1/s)
    dtau_norm = np.diff(tau, axis=0) / (max(dt, 1e-4) * TAU_ISO_SCALE)
    torque_rate = float(np.sqrt(np.mean(dtau_norm ** 2)))

    # 4. Margaria (1968) / Falisse (2019) Metabolic Power & Cost of Transport (CoT)
    power = tau * qv
    pos_w = np.maximum(power, 0.0) / 0.25   # concentric metabolic efficiency ~25%
    neg_w = np.maximum(-power, 0.0) / 1.20  # eccentric braking metabolic cost ~3-5x cheaper
    # Isometric activation maintenance heat (~15 W per unit squared utilization across all 33 joints)
    iso_w = 18.0 * np.sum(util ** 2, axis=1)
    met_w = np.sum(pos_w + neg_w, axis=1) + iso_w
    metabolic_w_kg = float(np.mean(met_w) / max(body_mass, 1.0))

    dur_s = tau.shape[0] * dt
    if dist_m is not None and dist_m > 0.5 and dur_s > 0.2:
        # J / (kg * m) = (W / kg) / (m / s); human walking ~3.2-4.5, running ~4.0-5.5
        avg_spd = dist_m / dur_s
        cot = float(metabolic_w_kg / max(avg_spd, 0.2))
    else:
        cot = 0.0

    # 5. Joint-specific clinical physiology checks:
    # Quadriceps extension (-tau on knee) cubic fatigue (exposes bent-knee crouch!)
    kn_ext_tau = np.maximum(0.0, -tau[:, list(KNEE_IDXS)])
    kn_fv = tau_fv[:, list(KNEE_IDXS)]
    knee_ext_fatigue = float(np.mean((kn_ext_tau / np.maximum(kn_fv, 1.0)) ** 3))

    # Ankle dorsiflexion (-tau on ankle_y, human max ~48 Nm) overload
    ank_df_tau = np.maximum(0.0, -tau[:, list(ANKLE_Y_IDXS)])
    ankle_df_excess = float(np.mean(np.maximum(0.0, ank_df_tau / 48.0 - 0.85) ** 2))

    return dict(
        fatigue_cubic=fatigue_cubic,
        fv_excess=fv_excess,
        torque_rate=torque_rate,
        metabolic_w_kg=metabolic_w_kg,
        cot=cot,
        knee_ext_fatigue=knee_ext_fatigue,
        ankle_df_excess=ankle_df_excess,
        peak_util=peak_util,
    )


def compute_muscle_penalties_torch(tau, prev_tau, qvel, dt: float = 0.02):
    """Vectorized PyTorch GPU equivalent of Hill F-V, Crowninshield fatigue, and Min Torque-Change.

    Args:
        tau: (N, 33) float32 tensor of joint torques (Nm)
        prev_tau: (N, 33) float32 tensor of previous step joint torques (Nm)
        qvel: (N, 33) float32 tensor of joint velocities (rad/s)
    Returns:
        dict of per-env (N,) float32 penalty terms: fatigue_cubic, fv_excess, torque_rate_sq, mech_power_norm
    """
    import torch

    dev = tau.device
    if not hasattr(compute_muscle_penalties_torch, "_cache") or compute_muscle_penalties_torch._cache[0] != dev:
        compute_muscle_penalties_torch._cache = (
            dev,
            torch.tensor(TAU_POS_MAX, dtype=torch.float32, device=dev),
            torch.tensor(TAU_NEG_MAX, dtype=torch.float32, device=dev),
            torch.tensor(OMEGA_MAX, dtype=torch.float32, device=dev),
            torch.tensor(TAU_ISO_SCALE, dtype=torch.float32, device=dev),
        )
    _, t_pos, t_neg, w_max, t_iso_s = compute_muscle_penalties_torch._cache

    t_iso = torch.where(tau >= 0.0, t_pos, t_neg)
    power = tau * qvel
    vr = qvel.abs() / w_max
    fv_conc = torch.clamp((1.0 - torch.clamp(vr, max=0.95)) / (1.0 + 2.5 * vr), min=0.15)
    fv_ecc = 1.0 + 0.35 * torch.clamp(vr, max=1.0)
    t_fv = t_iso * torch.where(power >= 0.0, fv_conc, fv_ecc)

    util = torch.clamp(tau.abs() / t_fv.clamp(min=1.0), max=4.0)
    fatigue_cubic = (util ** 3).mean(dim=-1)
    fv_excess = (torch.clamp(util - 0.85, min=0.0) ** 2).mean(dim=-1)
    dtau_norm = (tau - prev_tau) / (max(dt, 1e-4) * t_iso_s)
    torque_rate_sq = torch.clamp(dtau_norm ** 2, max=400.0).mean(dim=-1)
    # Margaria asymmetric metabolic work rate normalized by body weight (~740 N)
    met_w = (torch.clamp(power, min=0.0) / 0.25 + torch.clamp(-power, min=0.0) / 1.20).sum(dim=-1) / 740.0
    return dict(
        fatigue_cubic=fatigue_cubic,
        fv_excess=fv_excess,
        torque_rate_sq=torque_rate_sq,
        mech_power_norm=torch.clamp(met_w, max=12.0),
    )
