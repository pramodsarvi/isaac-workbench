"""RoArm-M2-S kinematics straight from the Waveshare URDF (no simulator needed).

Joint order (same as the URDF / real arm): q = [base, shoulder, elbow, gripper].
fk(q) gives 4x4 transforms of link frames in the robot base frame; ik_position() solves base/shoulder/elbow
for a TCP position (the 4-DOF arm cannot set the tool orientation independently).
"""
import numpy as np
from scipy.optimize import least_squares

DOF_NAMES = ["base_link_to_link1", "link1_to_link2", "link2_to_link3", "link3_to_gripper_link"]
LOWER = np.array([-3.1416, -1.5708, -1.0, 0.0])
UPPER = np.array([3.1416, 1.5708, 3.1416, 1.5])


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _tf(xyz, rpy):
    T = np.eye(4)
    T[:3, :3] = _rpy(*rpy)
    T[:3, 3] = xyz
    return T


def _rotz(a):
    T = np.eye(4)
    T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return T


H = np.pi / 2
J1 = _tf([0.0100000008759151, 0, 0.123059270461044], [0, 0, 0])
J2 = _tf([0, 0, 0], [-H, -H, 0])
J3 = _tf([0.236815132922094, 0.0300023995170449, 0], [0, 0, H])
J4 = _tf([0.002906, -0.21599, -0.00066683], [-H, 0, -H])
TCP = _tf([0.002, -0.2802, 0], [-H, 0, -H])


def fk(q):
    """Return dict of link-frame transforms in the base frame."""
    l1 = J1 @ _rotz(-q[0])
    l2 = l1 @ J2 @ _rotz(-q[1])
    l3 = l2 @ J3 @ _rotz(q[2])
    out = {"link1": l1, "link2": l2, "link3": l3, "hand_tcp": l3 @ TCP}
    if len(q) > 3:
        out["gripper_link"] = l3 @ J4 @ _rotz(q[3])
    return out


def tcp(q):
    return fk(q)["hand_tcp"][:3, 3]


def ik_position(target, q0=None, gripper=0.0):
    """Base/shoulder/elbow for a TCP position (base frame). Returns (q[4], error_m)."""
    target = np.asarray(target, float)
    yaw = np.arctan2(target[1], target[0])
    seeds = [q0[:3]] if q0 is not None else []
    seeds += [np.array([-yaw, s, e]) for s in (0.0, 0.6, -0.4) for e in (1.2, 2.0, 0.6)]
    best = None
    for s in seeds:
        r = least_squares(lambda x: tcp(np.r_[x, 0]) - target, s, bounds=(LOWER[:3], UPPER[:3]))
        if best is None or r.cost < best.cost:
            best = r
    q = np.r_[best.x, gripper]
    return q, float(np.linalg.norm(tcp(q) - target))
