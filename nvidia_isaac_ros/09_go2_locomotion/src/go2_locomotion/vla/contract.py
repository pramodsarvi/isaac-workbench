"""Data contract shared by demo collection, dataset conversion, the policy server, evaluation and the safety governor.

The VLA never touches joints. It reads a top-down map image + a 7-number state + a text task and outputs ONE high-level
command per step: base-frame velocity (vx, vy, wz). That command goes through `safety.Governor` and then into the frozen
RL locomotion policy (`task.OBS_LAYOUT` cmd slot), which does the walking.

Observation image (decision, see HISTORY): a SYNTHETIC top-down render of the arena (coloured floor markers + robot
triangle) built from sim state, not an onboard camera. It makes colour-grounded language ("walk to the red marker")
testable without a camera pipeline. A real onboard camera is the documented next step.
"""
NAME = "go2_vla"
ROBOT_TYPE = "go2"
FPS = 10                                  # VLA rate; the walking policy runs at 50 Hz (5 sub-steps per VLA step)
IMG = 256                                 # SmolVLA base input size
IMAGE_KEY = "observation.images.camera1"  # smolvla_base camera name; our single top-down view goes in camera1
STATE_KEYS = ("x", "y", "yaw_sin", "yaw_cos", "vx", "vy", "wz")   # arena frame metres; body-frame velocity m/s, rad/s
ACTION_KEYS = ("vx", "vy", "wz")                                  # body-frame velocity command, m/s, m/s, rad/s
STATE_DIM, ACTION_DIM = len(STATE_KEYS), len(ACTION_KEYS)

ARENA_HALF = 3.0                          # m: arena is [-3, 3]^2 around the env origin
# Command ranges the RL policy was trained on (task.TaskCfg lin_x, lin_y, ang_z). tests/test_vla_safety.py compares
# them with TaskCfg when torch is available.
TRAIN_RANGE = {"vx": (-1.0, 1.0), "vy": (-0.5, 0.5), "wz": (-1.0, 1.0)}
# What a VLA may ask for: strictly inside the training range (slower, no fast backwards, mostly forward + turn).
VLA_LIMITS = {"vx": (-0.4, 0.8), "vy": (-0.3, 0.3), "wz": (-0.8, 0.8)}

COLOURS = {"red": (220, 40, 40), "green": (40, 180, 60), "blue": (50, 90, 220)}
TEMPLATES_TRAIN = ("walk to the {c} marker", "go to the {c} marker", "move to the {c} cone")
TEMPLATES_HELDOUT = ("head over to the {c} spot", "please reach the {c} marker")   # unseen-phrasing eval split
MAX_SECONDS = 30.0
SUCCESS_RADIUS = 0.40                     # m from the marker centre, and standing (speed < SUCCESS_SPEED)
SUCCESS_SPEED = 0.20
TRAIN_SEED_LIMIT = 1000                   # training seeds < 1000, evaluation seeds >= 1000


def task_text(colour, template_idx=0, heldout=False):
    t = (TEMPLATES_HELDOUT if heldout else TEMPLATES_TRAIN)
    return t[template_idx % len(t)].format(c=colour)


def parse_colour(task):
    """Target colour named in a task string, or None."""
    words = task.lower().replace(",", " ").split()
    for c in COLOURS:
        if c in words:
            return c
    return None
