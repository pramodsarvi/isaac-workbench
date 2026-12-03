"""Scripted pick-and-place expert that emits one joint target per control step (FPS).

It uses the simulator's ground-truth cube pose (privileged information). The VLA trained on its demonstrations
only sees the camera images, the joint state and the instruction.
"""
import numpy as np

from roarm import kinematics as K
from roarm import scene

DROP_SLOTS = [np.array([0.022, -0.022]), np.array([-0.022, 0.022]), np.array([0.022, 0.022]),
              np.array([-0.022, -0.022]), np.array([0.0, 0.0])]


def _smooth(n):
    return [0.5 - 0.5 * np.cos(np.pi * (i + 1) / n) for i in range(n)]


def plan(q_start, cube_xy, cube_yaw, slot_index=0, fps=15, rng=None, place_xyz=None, grasp_z=None, y_off=None):
    """Generator of joint targets (float32[4]) for one pick-and-place.

    place_xyz: where the held cube's centre should be released (default: a slot in the tray, 9 cm up).
    y_off: sideways claw offset (default: kinematics.grasp_offset for a cube; plan_object passes the object's own).
    """
    rng = rng or np.random.default_rng()
    j = lambda lo, hi: int(round(rng.uniform(lo, hi) * fps))  # noqa: E731  (randomised segment durations)
    grasp = np.array([cube_xy[0], cube_xy[1], 0.6 * scene.CUBE if grasp_z is None else grasp_z])
    above = grasp + [0, 0, 0.07]
    if y_off is None:
        y_off = K.grasp_offset(cube_yaw, np.arctan2(cube_xy[1], cube_xy[0]), scene.CUBE)
    q = np.asarray(q_start, float)

    def joint_move(q_from, q_to, n):
        for s in _smooth(n):
            yield (q_from + s * (q_to - q_from)).astype(np.float32)

    def line(p_from, p_to, g, n, q_seed):
        out = q_seed
        for s in _smooth(n):
            out, _ = K.ik_grasp(p_from + s * (p_to - p_from), gripper=g, q0=out, y_off=y_off)
            yield out.astype(np.float32)

    # 1. open the claw while moving above the cube
    q_above, _ = K.ik_grasp(above, gripper=K.GRIPPER_OPEN, q0=q, y_off=y_off)
    for t in joint_move(q, q_above, j(1.2, 1.6)):
        q = t
        yield t
    # 2. straight down
    for t in line(above, grasp, K.GRIPPER_OPEN, j(0.8, 1.0), q):
        q = t
        yield t
    # 3. close and hold
    closed = q.copy()
    closed[3] = K.GRIPPER_CLOSED
    for t in joint_move(q, closed, j(0.4, 0.5)):
        yield t
    for _ in range(j(0.3, 0.4)):
        yield closed
    q = closed
    # 4. lift
    for t in line(grasp, grasp + [0, 0, 0.10], K.GRIPPER_CLOSED, j(0.7, 0.9), q):
        q = t
        yield t
    # 5. carry above the tray slot
    if place_xyz is None:
        slot = scene.TRAY_CENTER + DROP_SLOTS[slot_index % len(DROP_SLOTS)]
        place_xyz = np.array([*slot, 0.09])
    q_drop, _ = K.ik_grasp(np.asarray(place_xyz, float), gripper=K.GRIPPER_CLOSED, q0=q, y_off=y_off)
    for t in joint_move(q, q_drop, j(1.3, 1.7)):
        q = t
        yield t
    # 6. release
    opened = q.copy()
    opened[3] = K.GRIPPER_OPEN
    for t in joint_move(q, opened, j(0.3, 0.4)):
        yield t
    for _ in range(j(0.3, 0.4)):
        yield opened
    # 7. back home (claw closed so it does not hide the wrist camera)
    home = K.survey_pose()          # = sim_env.home_pose(), without importing Isaac Sim
    home[3] = K.GRIPPER_CLOSED
    for t in joint_move(opened, home.astype(float), j(1.2, 1.5)):
        yield t


def object_grasp(entry, pos, quat):
    """Grasp point (xyz), sideways offset and the object's width across the jaws, for a catalog object at pos/quat.
    The jaw direction depends on where the arm points, so solve, read the claw's +y axis, and repeat once."""
    from roarm import objects as O

    xy = np.asarray(pos, float)[:2]
    y_off, q = K.GRASP_Y, None
    for _ in range(2):
        q, _ = K.ik_grasp(np.array([xy[0], xy[1], 0.03]), q0=q, y_off=y_off)
        geo = O.grasp_geometry(entry, pos, quat, K.fk(q)["hand_tcp"][:3, 1])
        xy, y_off = geo["xy"], geo["y_off"]
    z = O.grasp_height(entry, geo)
    return np.array([xy[0], xy[1], z]), y_off, geo


def plan_object(q_start, entry, pos, quat, fps=15, rng=None):
    """Pick-and-place for a catalog object (task "objects") into the objects-task tray. Generator like plan()."""
    from roarm import objects as O

    rng = rng or np.random.default_rng()
    g, y_off, geo = object_grasp(entry, pos, quat)
    slot = O.TRAY_CENTER + rng.uniform(-0.025, 0.025, 2)
    drop_z = max(0.09, g[2] - geo["bottom"] + 0.05)   # object's underside >= 5 cm above the tray floor
    yield from plan(q_start, g[:2], 0.0, fps=fps, rng=rng, place_xyz=np.array([*slot, drop_z]), grasp_z=g[2],
                    y_off=y_off)
