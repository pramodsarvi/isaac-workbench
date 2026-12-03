"""Data contract: what every dataset, policy server and eval in this project agrees on.

Matches the LeRobot SO-101 follower and the pretrained checkpoints so community data and base weights stay usable:
- joints/order: LeRobot `so101_follower` motors (shoulder_pan ... gripper); dataset keys "<joint>.pos".
- units: LeRobot normalised motor units, arm joints -100..100, gripper 0..100 (MotorNormMode RANGE_M100_100 /
  RANGE_0_100). Sim <-> LeRobot is the linear map LeIsaac uses (leisaac/utils/robot_utils.py), with LeIsaac's USD
  limits (assets/robots/lerobot.py, Apache-2.0). On a real arm the units depend on its own calibration, so expect a
  small offset per joint.
- policy I/O: lerobot/smolvla_base config.json: state 6, action 6, images 3x256x256 (camera1..3), chunk 50.
"""
import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
STATE_KEYS = tuple(f"{j}.pos" for j in JOINTS)
FPS = 30                       # LeRobot record default for SO-101
IMG = 256                      # SmolVLA base input size
CAMERAS = {"front": "observation.images.front", "wrist": "observation.images.wrist"}
# SmolVLA base was trained with camera1..3; map ours onto them at inference (rename_map in the policy server)
SMOLVLA_RENAME = {"observation.images.front": "observation.images.camera1",
                  "observation.images.wrist": "observation.images.camera2"}

SIM_LIMITS_DEG = {  # LeIsaac SO101_FOLLOWER_USD_JOINT_LIMLITS
    "shoulder_pan": (-110.0, 110.0), "shoulder_lift": (-100.0, 100.0), "elbow_flex": (-100.0, 90.0),
    "wrist_flex": (-95.0, 95.0), "wrist_roll": (-160.0, 160.0), "gripper": (-10.0, 100.0)}
MOTOR_LIMITS = {j: (-100.0, 100.0) for j in JOINTS[:-1]} | {"gripper": (0.0, 100.0)}

_S = np.array([SIM_LIMITS_DEG[j] for j in JOINTS])
_M = np.array([MOTOR_LIMITS[j] for j in JOINTS])


def sim_to_lerobot(q_rad):
    """Sim joint positions (rad, JOINTS order, shape (...,6)) -> LeRobot units."""
    deg = np.degrees(np.asarray(q_rad, dtype=np.float64))
    return (deg - _S[:, 0]) / (_S[:, 1] - _S[:, 0]) * (_M[:, 1] - _M[:, 0]) + _M[:, 0]


def lerobot_to_sim(u):
    """LeRobot units -> sim joint positions (rad), clipped to the sim limits."""
    u = np.asarray(u, dtype=np.float64)
    deg = (u - _M[:, 0]) / (_M[:, 1] - _M[:, 0]) * (_S[:, 1] - _S[:, 0]) + _S[:, 0]
    return np.radians(np.clip(deg, _S[:, 0], _S[:, 1]))


REST_DEG = {"shoulder_pan": 0.0, "shoulder_lift": -100.0, "elbow_flex": 90.0, "wrist_flex": 50.0, "wrist_roll": 0.0,
            "gripper": -10.0}  # LeIsaac SO101_FOLLOWER_REST_POSE_RANGE centres: folded rest pose
REST = np.radians([REST_DEG[j] for j in JOINTS])


def joint_limits():
    """(lo, hi) in rad, 6 joints: the tighter of the URDF and LeIsaac tables, so every target survives the sim's clamp
    and maps into LeRobot's range without clipping."""
    from so101_vla import kinematics as K
    c = K.arm()
    urdf = {n: c.limits[n] for n in K.ARM} | {"gripper": (np.radians(-10.0), np.radians(100.0))}
    lo = np.array([max(urdf[j][0], np.radians(SIM_LIMITS_DEG[j][0])) for j in JOINTS])
    hi = np.array([min(urdf[j][1], np.radians(SIM_LIMITS_DEG[j][1])) for j in JOINTS])
    return lo, hi
