"""Data contract shared by demo collection, dataset conversion, the policy server, evaluation and the safety governor.

The VLA does not fly the drone. It reads a top-down map image + a 9-number state + a text task and outputs ONE high-level
command per step: a world-frame velocity setpoint and a yaw rate. `safety.Governor` clamps it (geofence, no-fly zones,
altitude band, speed/accel limits, low battery -> land) and the result is fed to the EXISTING controller
(`CascadedPID.update(vel_sp=..., yaw_sp=...)`, sim) or the cflib high-level commander (real drone, not written for the VLA).
Takeoff and landing are scripted (the episode starts hovering at START_Z; the governor lands the drone on any abort).

Observation image (decision, see HISTORY): a SYNTHETIC top-down render of the room (coloured floor markers, no-fly boxes,
drone dot + heading, altitude bar), not the AI-deck camera. It makes colour-grounded language testable without a camera
pipeline; a real onboard camera is a next step.
"""
NAME = "crazyflie_vla"
ROBOT_TYPE = "crazyflie"
FPS = 10
IMG = 256
IMAGE_KEY = "observation.images.camera1"
STATE_KEYS = ("x", "y", "z", "yaw_sin", "yaw_cos", "vx", "vy", "vz", "battery")   # world frame m, m/s; battery 0..1
ACTION_KEYS = ("vx", "vy", "vz", "yaw_rate")                                      # world-frame velocity setpoint, yaw rate rad/s
STATE_DIM, ACTION_DIM = len(STATE_KEYS), len(ACTION_KEYS)

# Controller limits (controller.Gains: v_max_xy 1.0, v_max_z 0.8; tests/test_vla_safety.py compares). A VLA may ask for much less.
CTRL_LIMITS = {"vx": (-1.0, 1.0), "vy": (-1.0, 1.0), "vz": (-0.8, 0.8), "yaw_rate": (-3.0, 3.0)}
VLA_LIMITS = {"vx": (-0.5, 0.5), "vy": (-0.5, 0.5), "vz": (-0.3, 0.3), "yaw_rate": (-0.8, 0.8)}

# Default demo room (metres; the real room is config/warehouse.yaml via safety.WarehouseFence). x right, y up.
ROOM = {"bounds": (0.0, 6.0, 0.0, 5.0), "margin": 0.4, "min_alt": 0.3, "max_alt": 2.2, "clearance": 0.2,
        "no_fly": ((2.5, 3.5, 1.7, 3.2),)}          # xmin, xmax, ymin, ymax of a forbidden column (people, a door, a rack)
START_Z = 0.6
TARGET_Z = 1.0
FLIGHT_TIME_S = 270.0                                 # config/warehouse.yaml battery.flight_time_s (linear drain model)

COLOURS = {"red": (220, 40, 40), "green": (40, 180, 60), "blue": (50, 90, 220)}
TEMPLATES_TRAIN = ("fly to the {c} marker", "go to the {c} marker", "hover over the {c} pad")
TEMPLATES_HELDOUT = ("head over to the {c} spot", "please reach the {c} marker")
MAX_SECONDS = 40.0
SUCCESS_RADIUS = 0.25
SUCCESS_ALT_TOL = 0.20
SUCCESS_SPEED = 0.15
TRAIN_SEED_LIMIT = 1000
ABORT_GRACE_STEPS = 150                                # 15 s: time to land in place from max_alt at 0.2 m/s after a latched abort


def task_text(colour, template_idx=0, heldout=False):
    t = (TEMPLATES_HELDOUT if heldout else TEMPLATES_TRAIN)
    return t[template_idx % len(t)].format(c=colour)


def parse_colour(task):
    words = task.lower().replace(",", " ").split()
    for c in COLOURS:
        if c in words:
            return c
    return None
