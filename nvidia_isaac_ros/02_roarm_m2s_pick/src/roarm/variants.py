"""RoArm-M2 hardware variants: RoArm-M2-S and RoArm-M2-Pro.

Both share one kinematic model. Waveshare ships a single firmware for "RoArm-M2-S, RoArm-M2-Pro" (github.com/waveshareteam/
roarm_m2, RoArm-M2_config.h) with one set of link lengths, and those match assets/robots/roarm_m2s/urdf (see
assets/robots/roarm_m2s/SOURCE.md). The Pro differs in its servos (all-metal ST3235 instead of plastic-gear ST3215) and
weight (873 g vs 826 g), so a variant only changes drive settings and link masses, never the geometry.

Select with the ROARM_VARIANT environment variable (m2pro | m2s; default m2pro, the arm being bought).
"""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Variant:
    name: str
    servo: str
    mass_kg: float          # whole arm, Waveshare spec
    stiffness: tuple        # base, shoulder, elbow, claw (sim position drive)
    damping: tuple
    max_effort: tuple       # N*m; claw kept gentle so cubes are not crushed
    backlash_rad: float     # for real-robot notes / future randomisation; metal gears have less play


VARIANTS = {
    "m2s": Variant("RoArm-M2-S", "ST3215", 0.826, (60.0, 60.0, 60.0, 8.0), (3.0, 3.0, 3.0, 0.4),
                   (3.0, 3.0, 3.0, 0.6), 0.010),
    # ST3235 rated torque is not published on the Waveshare pages we could read; the same 30 kg*cm class is assumed.
    # Shoulder is dual-driven on both variants (servo IDs 12+13 in the firmware).
    "m2pro": Variant("RoArm-M2-Pro", "ST3235", 0.873, (60.0, 60.0, 60.0, 8.0), (3.0, 3.0, 3.0, 0.4),
                     (3.0, 3.0, 3.0, 0.6), 0.005),
}


def current() -> Variant:
    key = os.environ.get("ROARM_VARIANT", "m2pro").lower().replace("-", "").replace("_", "")
    if key not in VARIANTS:
        raise ValueError(f"ROARM_VARIANT={key!r}: use one of {sorted(VARIANTS)}")
    return VARIANTS[key]


def mass_ratio(v: Variant) -> float:
    """The URDF was authored for the M2-S, so masses are scaled by the weight ratio, not to an absolute total."""
    return v.mass_kg / VARIANTS["m2s"].mass_kg


def scale_link_masses(stage, robot_path: str, ratio: float) -> int:
    """Multiply every authored link mass under robot_path by ratio. Returns how many links were changed."""
    from pxr import Usd, UsdPhysics

    apis = [UsdPhysics.MassAPI(p) for p in Usd.PrimRange(stage.GetPrimAtPath(robot_path)) if p.HasAPI(UsdPhysics.MassAPI)]
    masses = [(a, a.GetMassAttr().Get() or 0.0) for a in apis]
    n = 0
    for a, m in masses:
        if m > 0:
            a.GetMassAttr().Set(m * ratio)
            n += 1
    return n
