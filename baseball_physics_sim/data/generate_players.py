"""Generate 1,000 synthetic baseball players (and umpires) for Contextual RL.

Outputs:
    data/synthetic_players_1000.csv

Each row defines anthropometric, strength, neural reaction delay, and fatigue
parameters used both to build per-player MuJoCo MJCF bodies and to condition
the shared PPO policy at training and inference time.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np


ROLE_PROFILES = {
    # (probability, height_mean, height_std, bmi_mean, bmi_std,
    #  leg_str, core_str, arm_str, react_ms_mean)
    "pitcher": (0.28, 1.84, 0.065, 25.5, 2.0, 1.05, 1.08, 1.18, 175.0),
    "catcher": (0.10, 1.79, 0.055, 26.8, 2.1, 1.12, 1.12, 1.10, 165.0),
    "infielder": (0.30, 1.77, 0.055, 24.5, 1.8, 1.08, 1.05, 1.02, 158.0),
    "outfielder": (0.26, 1.81, 0.060, 24.8, 1.9, 1.14, 1.04, 1.12, 162.0),
    "umpire": (0.06, 1.78, 0.065, 27.5, 2.8, 0.88, 0.90, 0.82, 205.0),
}

FIELDNAMES = [
    "player_id",
    "role",
    "throwing_hand",
    "height_m",
    "weight_kg",
    "arm_length_ratio",
    "leg_length_ratio",
    "shoulder_width_ratio",
    "leg_strength",
    "core_strength",
    "arm_strength",
    "grip_strength",
    "flexibility",
    "reaction_delay_ms",
    "stamina_capacity",
    "fatigue_rate",
    "fatigue_recovery_rate",
    "fatigue_torque_drop",
    "fatigue_delay_increase_ms",
]


def generate_players(num_players: int = 1000, seed: int = 42) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    roles = list(ROLE_PROFILES.keys())
    probs = [ROLE_PROFILES[r][0] for r in roles]

    chosen_roles = rng.choice(roles, size=num_players, p=probs)
    rows: list[dict[str, object]] = []

    for pid, role in enumerate(chosen_roles):
        (
            _,
            h_mean,
            h_std,
            bmi_mean,
            bmi_std,
            leg_mean,
            core_mean,
            arm_mean,
            react_mean,
        ) = ROLE_PROFILES[str(role)]

        height_m = float(np.clip(rng.normal(h_mean, h_std), 1.60, 2.05))
        bmi = float(np.clip(rng.normal(bmi_mean, bmi_std), 19.5, 34.5))
        weight_kg = float(np.clip(bmi * (height_m ** 2), 56.0, 125.0))

        # Body proportions (1.0 = reference humanoid proportions)
        arm_length_ratio = float(np.clip(rng.normal(1.0, 0.035), 0.90, 1.12))
        leg_length_ratio = float(np.clip(rng.normal(1.0, 0.035), 0.90, 1.12))
        shoulder_width_ratio = float(
            np.clip(rng.normal(1.0 + 0.015 * (bmi - 25.0), 0.045), 0.88, 1.18)
        )

        # Correlated athletic latent factor
        athleticism = float(rng.normal(0.0, 0.12))
        leg_strength = float(np.clip(rng.normal(leg_mean + athleticism, 0.13), 0.60, 1.55))
        core_strength = float(np.clip(rng.normal(core_mean + athleticism, 0.13), 0.60, 1.55))
        arm_strength = float(np.clip(rng.normal(arm_mean + athleticism * 0.8, 0.15), 0.55, 1.60))
        grip_strength = float(np.clip(rng.normal(1.0 + athleticism * 0.6, 0.12), 0.65, 1.45))
        flexibility = float(np.clip(rng.normal(1.0 - 0.012 * (bmi - 25.0), 0.07), 0.80, 1.20))

        reaction_delay_ms = float(
            np.clip(rng.normal(react_mean - athleticism * 45.0, 22.0), 120.0, 280.0)
        )

        # Fatigue characteristics
        stamina_capacity = float(np.clip(rng.normal(1.0 + athleticism * 0.5, 0.16), 0.65, 1.45))
        fatigue_rate = float(np.clip(rng.normal(1.0 - athleticism * 0.4, 0.15), 0.65, 1.45))
        fatigue_recovery_rate = float(np.clip(rng.normal(1.0 + athleticism * 0.4, 0.15), 0.65, 1.45))
        fatigue_torque_drop = float(np.clip(rng.normal(0.32, 0.07), 0.18, 0.52))
        fatigue_delay_increase_ms = float(np.clip(rng.normal(48.0, 14.0), 18.0, 95.0))

        # Left-handed probability is slightly lower for catchers/infielders
        left_prob = 0.02 if role == "catcher" else (0.10 if role == "infielder" else 0.24)
        throwing_hand = "L" if rng.random() < left_prob else "R"

        rows.append(
            {
                "player_id": pid,
                "role": str(role),
                "throwing_hand": throwing_hand,
                "height_m": round(height_m, 4),
                "weight_kg": round(weight_kg, 2),
                "arm_length_ratio": round(arm_length_ratio, 4),
                "leg_length_ratio": round(leg_length_ratio, 4),
                "shoulder_width_ratio": round(shoulder_width_ratio, 4),
                "leg_strength": round(leg_strength, 4),
                "core_strength": round(core_strength, 4),
                "arm_strength": round(arm_strength, 4),
                "grip_strength": round(grip_strength, 4),
                "flexibility": round(flexibility, 4),
                "reaction_delay_ms": round(reaction_delay_ms, 2),
                "stamina_capacity": round(stamina_capacity, 4),
                "fatigue_rate": round(fatigue_rate, 4),
                "fatigue_recovery_rate": round(fatigue_recovery_rate, 4),
                "fatigue_torque_drop": round(fatigue_torque_drop, 4),
                "fatigue_delay_increase_ms": round(fatigue_delay_increase_ms, 2),
            }
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic baseball player dataset.")
    parser.add_argument("--num-players", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "synthetic_players_1000.csv",
    )
    args = parser.parse_args()

    rows = generate_players(num_players=args.num_players, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    # Summary statistics
    heights = np.array([float(r["height_m"]) for r in rows])
    weights = np.array([float(r["weight_kg"]) for r in rows])
    reacts = np.array([float(r["reaction_delay_ms"]) for r in rows])
    role_counts: dict[str, int] = {}
    for r in rows:
        role_counts[str(r["role"])] = role_counts.get(str(r["role"]), 0) + 1

    print(f"Generated {len(rows)} players -> {args.output}")
    print(f"Roles: {role_counts}")
    print(
        f"Height: {heights.mean():.3f}m (min={heights.min():.3f}, max={heights.max():.3f}) | "
        f"Weight: {weights.mean():.1f}kg (min={weights.min():.1f}, max={weights.max():.1f}) | "
        f"Reaction: {reacts.mean():.1f}ms (min={reacts.min():.1f}, max={reacts.max():.1f})"
    )


if __name__ == "__main__":
    main()
