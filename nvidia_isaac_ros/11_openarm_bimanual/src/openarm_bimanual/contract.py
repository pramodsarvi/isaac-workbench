"""Data contract: what every dataset, policy server and eval in this project agrees on (pattern from 07_so101_vla).

- State and action are both 16-D, in this order: left arm joint1..7 (rad), left gripper (0 = closed .. 1 = open),
  right arm joint1..7 (rad), right gripper. Joint names are the URDF's (`openarm_<side>_joint<i>`); the gripper is
  `openarm_<side>_finger_joint1` (finger_joint2 mimics it) normalised by its 0.7854 rad range, because the two sides
  have opposite signs (left 0..+0.7854, right -0.7854..0) and both use 0 = fingers touching.
- Arm joints stay in radians in the dataset (no LeRobot motor units exist for OpenArm in LeRobot 0.7.0).
- 30 fps; cameras head (ZED Mini left eye) + wrist_left + wrist_right at 256x256 (SmolVLA base: 3 cameras).
"""
import numpy as np

from openarm_bimanual import kinematics as K

FPS = 30
IMG = 256
ACTION_NAMES = tuple(list(K.ARM_JOINTS["left"]) + ["left_gripper"] + list(K.ARM_JOINTS["right"]) + ["right_gripper"])
STATE_KEYS = tuple(f"{n}.pos" for n in ACTION_NAMES)
DIM = len(ACTION_NAMES)                               # 16
SL = {"left": slice(0, 7), "right": slice(8, 15)}     # arm joints of each side in the 16-vector
GI = {"left": 7, "right": 15}                         # gripper index of each side
CAMERAS = {"head": "observation.images.head", "wrist_left": "observation.images.wrist_left",
           "wrist_right": "observation.images.wrist_right"}
SMOLVLA_RENAME = {"observation.images.head": "observation.images.camera1",
                  "observation.images.wrist_left": "observation.images.camera2",
                  "observation.images.wrist_right": "observation.images.camera3"}


def finger_sign(side):
    lo, hi = K.arm(side).finger_lim
    return 1.0 if hi > 0 else -1.0


def gripper_to_joint(side, g):
    """Normalised opening (0..1) -> finger_joint1 angle (rad) for that side."""
    lo, hi = K.arm(side).finger_lim
    return finger_sign(side) * float(np.clip(g, 0.0, 1.0)) * max(abs(lo), abs(hi))


def joint_to_gripper(side, a):
    lo, hi = K.arm(side).finger_lim
    return float(np.clip(finger_sign(side) * a / max(abs(lo), abs(hi)), 0.0, 1.0))


def limits():
    """(lo, hi) of the 16-D vector: URDF arm limits, gripper 0..1."""
    lo, hi = np.zeros(DIM), np.ones(DIM)
    for s in K.SIDES:
        lo[SL[s]], hi[SL[s]] = K.arm(s).lo, K.arm(s).hi
    return lo, hi


def pack(q_left, g_left, q_right, g_right):
    return np.r_[q_left, g_left, q_right, g_right].astype(np.float64)


def rest(g=1.0):
    return pack(K.rest("left"), g, K.rest("right"), g)


# ---- policy I/O (pure numpy; used by the dataset export, the policy server and evaluate.py) ----
CAMERA_KEYS = tuple(CAMERAS)                                             # request/sim keys, SmolVLA camera1..3 order
DATASET_CAMERAS = tuple(SMOLVLA_RENAME[CAMERAS[k]] for k in CAMERA_KEYS)  # observation.images.camera1..3


def clip_action(a):
    """Clamp a 16-D target to the URDF arm limits and the 0..1 gripper range."""
    lo, hi = limits()
    return np.clip(np.asarray(a, np.float64), lo, hi)


def check_vec(a, name="vector"):
    a = np.asarray(a, np.float64)
    if a.shape != (DIM,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be {DIM} finite numbers, got shape {a.shape}")
    return a
