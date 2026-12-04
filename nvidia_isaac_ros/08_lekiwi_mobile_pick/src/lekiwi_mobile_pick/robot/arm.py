"""SO-101 arm on the LeKiwi body: mount transform, FK in the room frame, scripted pick / hand-over trajectories.

The IK is 07's (so101_vla.kinematics via so101_vla.expert.solve/chain: damped least squares on 07's bundled SO-101
URDF, tool pointing down when reachable). Only the mount (LeKiwi body -> SO-101 base_link) is new; it is an ESTIMATE
in config/app.yaml (robot.arm_mount) until measured on the robot or the imported USD.
"""
import numpy as np

from lekiwi_mobile_pick import paths  # noqa: F401
from so101_vla import contract as C
from so101_vla import expert as E
from so101_vla import kinematics as K

GRASP_DZ = 0.012             # tool point above the object's support surface + its rest height when closing (07)
ABOVE, LIFT = 0.07, 0.09
HANDOVER_ARM = np.array([0.24, 0.0, 0.22])   # arm-frame tool point held out in front for the person (m)


class Mount:
    def __init__(self, x=0.067, y=0.0, z=0.10, yaw_deg=0.0):
        self.t = np.array([x, y, z], float)
        self.yaw = np.radians(yaw_deg)

    @classmethod
    def from_cfg(cls, cfg):
        return cls(**(cfg or {}))

    def _R(self, yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

    def world_to_arm(self, p_world, base_pose):
        """Room-frame point -> SO-101 base_link frame, given the base pose (x, y, yaw)."""
        x, y, th = base_pose
        p_body = self._R(th).T @ (np.asarray(p_world, float) - np.array([x, y, 0.0]))
        return self._R(self.yaw).T @ (p_body - self.t)

    def arm_to_world(self, p_arm, base_pose):
        x, y, th = base_pose
        p_body = self._R(self.yaw) @ np.asarray(p_arm, float) + self.t
        return self._R(th) @ p_body + np.array([x, y, 0.0])

    def tcp_world(self, q6, base_pose):
        return self.arm_to_world(K.fk(np.asarray(q6, float)[:5])[:3, 3], base_pose)


def limits():
    return C.joint_limits()


def _smooth(n):
    return [0.5 - 0.5 * np.cos(np.pi * (i + 1) / n) for i in range(max(n, 1))]


def joint_move(q_from, q_to, n):
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    return [q_from + s * (q_to - q_from) for s in _smooth(n)]


def reachable(p_arm, tol=3e-3):
    q, e, _ = E.solve(np.asarray(p_arm, float), np.array([np.arctan2(p_arm[1], p_arm[0]), 0.0, 0.3, 1.2, 0.0]))
    return e < tol, q, e


def plan_pick(q_start, obj_arm, obj_yaw_arm=0.0, fps=15, tick=None):
    """-> (list of q6 targets, info). obj_arm = object grasp point in the arm frame (support surface + rest height).
    Sequence as 07's expert: over the object with jaws open, straight down, close, hold, lift, fold to the stow pose
    keeping the jaws closed. Raises ValueError if the grasp point is out of reach.
    tick(): called between IK solves (the executor's safety heartbeat; planning can take ~0.5 s on a laptop)."""
    tick = tick or (lambda: None)
    lo, hi = C.joint_limits()
    grasp = np.asarray(obj_arm, float)
    seed = np.array([np.arctan2(grasp[1], grasp[0]), 0.0, 0.3, 1.2, 0.0])
    roll = E.roll_for(seed, obj_yaw_arm)
    seed[4] = roll
    n = lambda s: max(2, int(round(s * fps)))  # noqa: E731
    down = [grasp + [0, 0, ABOVE * (1 - s)] for s in _smooth(n(0.9))]
    up = [grasp + [0, 0, LIFT * s] for s in _smooth(n(0.7))]
    for pitch in E.TILTS:
        q_above5, e, _ = E.solve(grasp + [0, 0, ABOVE], seed, pitch=pitch, roll=roll)
        tick()
        if e > 3e-3:
            continue
        qs_down, ok1 = E.chain(down, q_above5, pitch, roll=roll)
        tick()
        qs_up, ok2 = E.chain(up, qs_down[-1], pitch, roll=roll)
        tick()
        if ok1 and ok2:
            break
    else:
        q_above5, e, _ = E.solve(grasp + [0, 0, ABOVE], seed, roll=roll)
        q_grasp5, e2, _ = E.solve(grasp, q_above5, roll=roll)
        if max(e, e2) > 3e-3:
            raise ValueError(f"grasp point {np.round(grasp, 3).tolist()} (arm frame) out of reach (err {max(e, e2):.3f} m)")
        q_lift5, _, _ = E.solve(grasp + [0, 0, LIFT], q_grasp5, roll=roll)
        qs_down = joint_move(q_above5, q_grasp5, n(0.9))
        qs_up = joint_move(q_grasp5, q_lift5, n(0.7))
        pitch = None
    clip = lambda q5, g: np.clip(np.r_[q5, g], lo, hi)  # noqa: E731
    traj = []
    q_above = clip(q_above5, E.GRIPPER_OPEN)
    traj += joint_move(q_start, q_above, n(1.4))
    traj += [clip(q, E.GRIPPER_OPEN) for q in qs_down]
    closed = traj[-1].copy()
    closed[5] = E.GRIPPER_CLOSED
    traj += joint_move(traj[-1], closed, n(0.45))
    traj += [closed.copy() for _ in range(n(0.3))]
    traj += [clip(q, E.GRIPPER_CLOSED) for q in qs_up]
    stow = np.clip(C.REST.copy(), lo, hi)
    stow[5] = E.GRIPPER_CLOSED
    traj += joint_move(traj[-1], np.clip(stow, lo, hi), n(1.3))
    close_at = len(joint_move(q_start, q_above, n(1.4))) + len(qs_down)
    return traj, {"pitch": pitch, "roll": roll, "close_index": close_at}


def plan_handover(q_start, fps=15):
    """-> (extend trajectory, open trajectory, back-to-stow trajectory)."""
    lo, hi = C.joint_limits()
    q5, e, _ = E.solve(HANDOVER_ARM, np.array([0.0, 0.0, 0.3, 0.8, 0.0]), pitch=0.0)
    q_out = np.clip(np.r_[q5, E.GRIPPER_CLOSED], lo, hi)
    n = lambda s: max(2, int(round(s * fps)))  # noqa: E731
    extend = joint_move(q_start, q_out, n(1.5))
    opened = q_out.copy()
    opened[5] = E.GRIPPER_OPEN
    release = joint_move(q_out, np.clip(opened, lo, hi), n(0.5))
    stow = np.clip(C.REST.copy(), lo, hi)
    back = joint_move(release[-1], stow, n(1.5))
    return extend, release, back
