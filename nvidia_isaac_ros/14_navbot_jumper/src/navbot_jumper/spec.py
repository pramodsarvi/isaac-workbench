"""Design spec of the scaled jumper. Everything here is a design choice for the sim, not a measured robot.

Geometry: NavBot-EN01's measured four-bar leg (../04_navbot_en01, from its CAD), scaled by SCALE in every length.
Structure mass scales with volume (SCALE**3, same materials), inertia with SCALE**5. Actuators are added on top.
Why SCALE = 2: at 1x even a 4 N*m hip servo (9x the original) only lifted the wheels ~9 mm (04 HISTORY 2026-12-05);
the 40 mm leg stroke and leg speed cap the jump. 2x gives an 80 mm stroke and a 37 mm wheel for 4-5 cm obstacles.
"""
import os

SCALE = 2.0

# Hip: quasi-direct-drive (QDD) class actuator, the type small legged robots use (BLDC + ~6:1-9:1 planetary).
# Values are a class-typical assumption, not one product's datasheet.
HIP_PEAK_TORQUE = 8.0       # N*m
HIP_MAX_SPEED = 25.0        # rad/s (enforced as the joint's max velocity in PhysX)
HIP_MASS = 0.35             # kg each, mounted in the body at the hip axis
HIP_KP, HIP_KD = 60.0, 1.2  # position-servo stiffness [N*m/rad] / damping [N*m*s/rad]

# Wheels: BLDC hub motors (their mass is in the scaled wheel link, 8 x 33 g = 0.27 kg each)
WHEEL_PEAK_TORQUE = 2.0     # N*m

# Leg-length range (hip axis -> wheel axle) at 1x was 45..85 mm for control; scaled:
LEG_MIN, LEG_MAX, LEG_NOMINAL = 0.045 * SCALE, 0.085 * SCALE, 0.065 * SCALE

WB_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
SRC_PROJECT = os.path.join(WB_ROOT, "nvidia_isaac_ros", "04_navbot_en01")   # source of the measured geometry/CAD
PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
