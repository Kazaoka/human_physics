"""Build player-specific MuJoCo MJCF XML from base_humanoid.xml and CSV specs."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET


BASE_XML_PATH = Path(__file__).resolve().parent / "base_humanoid.xml"
REF_HEIGHT_M = 1.80
REF_WEIGHT_KG = 80.0


@dataclass(frozen=True)
class PlayerSpec:
    player_id: int
    role: str
    throwing_hand: str
    height_m: float
    weight_kg: float
    arm_length_ratio: float
    leg_length_ratio: float
    shoulder_width_ratio: float
    leg_strength: float
    core_strength: float
    arm_strength: float
    grip_strength: float
    flexibility: float
    reaction_delay_ms: float
    stamina_capacity: float
    fatigue_rate: float
    fatigue_recovery_rate: float
    fatigue_torque_drop: float
    fatigue_delay_increase_ms: float

    def to_feature_vector(self) -> list[float]:
        """Normalized 16-dim player spec vector fed to the Contextual RL policy."""
        return [
            (self.height_m - REF_HEIGHT_M) / 0.15,
            (self.weight_kg - REF_WEIGHT_KG) / 20.0,
            (self.arm_length_ratio - 1.0) / 0.1,
            (self.leg_length_ratio - 1.0) / 0.1,
            (self.shoulder_width_ratio - 1.0) / 0.1,
            self.leg_strength - 1.0,
            self.core_strength - 1.0,
            self.arm_strength - 1.0,
            self.grip_strength - 1.0,
            (self.flexibility - 1.0) / 0.15,
            (self.reaction_delay_ms - 170.0) / 50.0,
            self.stamina_capacity - 1.0,
            self.fatigue_rate - 1.0,
            self.fatigue_recovery_rate - 1.0,
            (self.fatigue_torque_drop - 0.32) / 0.15,
            1.0 if self.throwing_hand == "R" else -1.0,
        ]


def load_player_specs(csv_path: Path) -> list[PlayerSpec]:
    specs: list[PlayerSpec] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            specs.append(
                PlayerSpec(
                    player_id=int(row["player_id"]),
                    role=row["role"],
                    throwing_hand=row["throwing_hand"],
                    height_m=float(row["height_m"]),
                    weight_kg=float(row["weight_kg"]),
                    arm_length_ratio=float(row["arm_length_ratio"]),
                    leg_length_ratio=float(row["leg_length_ratio"]),
                    shoulder_width_ratio=float(row["shoulder_width_ratio"]),
                    leg_strength=float(row["leg_strength"]),
                    core_strength=float(row["core_strength"]),
                    arm_strength=float(row["arm_strength"]),
                    grip_strength=float(row["grip_strength"]),
                    flexibility=float(row["flexibility"]),
                    reaction_delay_ms=float(row["reaction_delay_ms"]),
                    stamina_capacity=float(row["stamina_capacity"]),
                    fatigue_rate=float(row["fatigue_rate"]),
                    fatigue_recovery_rate=float(row["fatigue_recovery_rate"]),
                    fatigue_torque_drop=float(row["fatigue_torque_drop"]),
                    fatigue_delay_increase_ms=float(row["fatigue_delay_increase_ms"]),
                )
            )
    return specs


def _fmt(vals: list[float]) -> str:
    return " ".join(f"{v:.5f}" for v in vals)


def _scale_vec(text: str, sx: float, sy: float, sz: float) -> str:
    nums = [float(x) for x in text.split()]
    if len(nums) == 3:
        return _fmt([nums[0] * sx, nums[1] * sy, nums[2] * sz])
    if len(nums) == 6:
        return _fmt([
            nums[0] * sx, nums[1] * sy, nums[2] * sz,
            nums[3] * sx, nums[4] * sy, nums[5] * sz,
        ])
    return text


def build_player_mjcf(
    spec: PlayerSpec,
    base_xml_path: Path = BASE_XML_PATH,
    with_bat: bool = False,
) -> str:
    """Return a customized MJCF XML string scaled to `spec`."""
    tree = ET.parse(base_xml_path)
    root = tree.getroot()
    root.set("model", f"baseball_player_{spec.player_id}")

    h_scale = spec.height_m / REF_HEIGHT_M
    mass_scale = spec.weight_kg / REF_WEIGHT_KG
    radius_scale = (mass_scale / max(h_scale, 0.5)) ** 0.5
    leg_scale = h_scale * spec.leg_length_ratio
    arm_scale = h_scale * spec.arm_length_ratio
    sh_scale = h_scale * spec.shoulder_width_ratio

    # Scale pelvis initial height by leg_scale
    pelvis = root.find(".//body[@name='pelvis']")
    if pelvis is not None:
        pelvis.set("pos", _fmt([0.0, 0.0, 0.96 * leg_scale]))

    # Scale body positions
    body_scales = {
        "torso": (h_scale, h_scale, h_scale),
        "chest": (h_scale, h_scale, h_scale),
        "head": (h_scale, h_scale, h_scale),
        "r_upper_arm": (h_scale, sh_scale, h_scale),
        "l_upper_arm": (h_scale, sh_scale, h_scale),
        "r_forearm": (arm_scale, arm_scale, arm_scale),
        "l_forearm": (arm_scale, arm_scale, arm_scale),
        "r_hand": (arm_scale, arm_scale, arm_scale),
        "l_hand": (arm_scale, arm_scale, arm_scale),
        "r_thigh": (h_scale, sh_scale, h_scale),
        "l_thigh": (h_scale, sh_scale, h_scale),
        "r_shin": (leg_scale, leg_scale, leg_scale),
        "l_shin": (leg_scale, leg_scale, leg_scale),
        "r_foot": (leg_scale, leg_scale, leg_scale),
        "l_foot": (leg_scale, leg_scale, leg_scale),
        "r_toe": (h_scale, h_scale, h_scale),
        "l_toe": (h_scale, h_scale, h_scale),
    }
    for body in root.findall(".//body"):
        bname = body.get("name", "")
        if bname in body_scales and "pos" in body.attrib:
            sx, sy, sz = body_scales[bname]
            body.set("pos", _scale_vec(body.attrib["pos"], sx, sy, sz))

    # Scale humanoid geom dimensions and masses (exclude ground & ball)
    for geom in root.findall(".//body[@name='pelvis']//geom"):
        gname = geom.get("name", "")
        if "mass" in geom.attrib:
            geom.set("mass", f"{float(geom.attrib['mass']) * mass_scale:.4f}")

        if "fromto" in geom.attrib:
            if "arm" in gname or "forearm" in gname:
                geom.set("fromto", _scale_vec(geom.attrib["fromto"], arm_scale, arm_scale, arm_scale))
            elif "thigh" in gname or "shin" in gname:
                geom.set("fromto", _scale_vec(geom.attrib["fromto"], leg_scale, leg_scale, leg_scale))
            else:
                geom.set("fromto", _scale_vec(geom.attrib["fromto"], h_scale, sh_scale, h_scale))

        if "size" in geom.attrib:
            sizes = [float(x) for x in geom.attrib["size"].split()]
            if len(sizes) == 1:
                if "glove" not in gname:
                    geom.set("size", f"{sizes[0] * radius_scale:.5f}")
            elif len(sizes) == 3:
                geom.set("size", _fmt([sizes[0] * h_scale, sizes[1] * radius_scale, sizes[2] * h_scale]))

        if "pos" in geom.attrib:
            if "hand" in gname or "glove" in gname:
                geom.set("pos", _scale_vec(geom.attrib["pos"], arm_scale, arm_scale, arm_scale))
            elif "foot" in gname:
                geom.set("pos", _scale_vec(geom.attrib["pos"], h_scale, h_scale, h_scale))
            else:
                geom.set("pos", _scale_vec(geom.attrib["pos"], h_scale, h_scale, h_scale))

    # Scale sites on arms/feet
    for site in root.findall(".//body[@name='pelvis']//site"):
        sname = site.get("name", "")
        if "pos" in site.attrib:
            if "hand" in sname or "glove" in sname:
                site.set("pos", _scale_vec(site.attrib["pos"], arm_scale, arm_scale, arm_scale))
            else:
                site.set("pos", _scale_vec(site.attrib["pos"], h_scale, h_scale, h_scale))

    # Scale joint range by flexibility (except elbows/knees unilateral stop at 0)
    for joint in root.findall(".//body[@name='pelvis']//joint"):
        if joint.get("type") == "hinge" and "range" in joint.attrib:
            lo, hi = [float(x) for x in joint.attrib["range"].split()]
            lo_scaled = lo * spec.flexibility if lo < 0 else lo
            hi_scaled = hi * spec.flexibility if hi > 0 else hi
            joint.set("range", f"{lo_scaled:.2f} {hi_scaled:.2f}")

    # Scale actuator gears by body-part strength * mass_scale^0.67
    size_torque_factor = mass_scale ** 0.67
    for motor in root.findall(".//actuator/motor"):
        mname = motor.get("name", "")
        base_gear = float(motor.attrib["gear"])
        if "abdomen" in mname or "chest" in mname or "neck" in mname:
            strength = spec.core_strength
        elif "shoulder" in mname or "elbow" in mname or "wrist" in mname:
            strength = spec.arm_strength
        else:
            strength = spec.leg_strength
        motor.set("gear", f"{base_gear * strength * size_torque_factor:.3f}")

    # Optional physical maple baseball bat (0.88kg, 0.84m) on r_hand for authentic batting inertia
    if with_bat:
        r_hand = root.find(".//body[@name='r_hand']")
        if r_hand is not None:
            ET.SubElement(
                r_hand,
                "geom",
                {
                    "name": "bat_geom",
                    "type": "capsule",
                    "fromto": "0.02 0.0 -0.03 0.72 0.0 -0.03",
                    "size": "0.028",
                    "mass": "0.88",
                    "rgba": "0.78 0.58 0.34 1",
                    "contype": "0",
                    "conaffinity": "0",
                },
            )
            ET.SubElement(
                r_hand,
                "site",
                {
                    "name": "bat_barrel_site",
                    "pos": "0.58 0.0 -0.03",
                    "size": "0.04",
                    "rgba": "1 0.8 0.2 0.4",
                },
            )

    return ET.tostring(root, encoding="unicode")
