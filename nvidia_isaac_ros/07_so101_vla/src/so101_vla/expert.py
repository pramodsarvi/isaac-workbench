"""Scripted pick-and-place expert: one 6-joint target (rad, contract.JOINTS order) per control step.

Uses the simulator's true cube pose (privileged); the VLA trained on its demos sees only images, state and the
instruction. Pure numpy (kinematics + contract), so the whole plan is CPU-testable (tests/test_expert.py).
"""
import numpy as np

from so101_vla import contract as C
from so101_vla import kinematics as K

GRIPPER_OPEN = np.radians(60.0)      # URDF gripper range -10..100 deg
GRIPPER_CLOSED = np.radians(-8.0)    # commanded past contact so the drive keeps squeezing
GRASP_Z = 0.012                      # tool point height when closing (cube is 3 cm, centre at 1.5 cm)
ABOVE, LIFT, CARRY_Z = 0.07, 0.09, 0.11
JAW_ROLL_OFFSET = 0.0                # wrist_roll that makes the jaws close across +-y of the tool; CHECK on GPU box
TILTS = (np.pi / 2, np.radians(70), np.radians(55))  # try straight down first, tilt toward the robot if unreachable


def _smooth(n):
    return [0.5 - 0.5 * np.cos(np.pi * (i + 1) / n) for i in range(max(n, 1))]


def solve(pos, q0, tol=3e-3):
    """5 arm joints with the tool as close to vertical as reach allows. -> (q5, err, pitch used)."""
    for pitch in TILTS:
        q, e = K.ik(pos, q0=q0, pitch=pitch)
        if e < tol:
            return q, e, pitch
    return q, e, pitch


def roll_for(q5, cube_yaw):
    """wrist_roll so the jaws close on two opposite faces: cube yaw relative to the arm's heading, mod 90 deg."""
    rel = cube_yaw - q5[0] + JAW_ROLL_OFFSET
    rel = (rel + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return float(np.clip(rel, *K.arm().limits["wrist_roll"]))


def plan(q_start, cube_xy, cube_yaw, bowl_xy, fps=C.FPS, rng=None):
    """Generator of float32[6] joint targets for one pick-and-place, ending back at the rest pose."""
    rng = rng or np.random.default_rng()
    n = lambda lo, hi: int(round(rng.uniform(lo, hi) * fps))  # noqa: E731  randomised segment lengths
    q = np.asarray(q_start, float).copy()
    seed = np.array([np.arctan2(cube_xy[1], cube_xy[0]), 0.0, 0.3, 1.2, 0.0])

    def pose(p, g, q_seed, roll):
        q5, _, _ = solve(p, q_seed)
        q5[4] = roll
        return np.r_[q5, g]

    def joint_move(q_to, steps):
        nonlocal q
        q_from = q.copy()
        for s in _smooth(steps):
            q = q_from + s * (q_to - q_from)
            yield q.astype(np.float32)

    def line(p_from, p_to, g, steps, roll):
        nonlocal q
        for s in _smooth(steps):
            q = pose(p_from + s * (p_to - p_from), g, q[:5], roll)
            yield q.astype(np.float32)

    grasp = np.array([cube_xy[0], cube_xy[1], GRASP_Z])
    q_above = pose(grasp + [0, 0, ABOVE], GRIPPER_OPEN, seed, 0.0)
    roll = roll_for(q_above, cube_yaw)
    q_above[4] = roll
    yield from joint_move(q_above, n(1.2, 1.6))                                   # 1. over the cube, jaws open
    yield from line(grasp + [0, 0, ABOVE], grasp, GRIPPER_OPEN, n(0.8, 1.0), roll)  # 2. straight down
    closed = q.copy()
    closed[5] = GRIPPER_CLOSED
    yield from joint_move(closed, n(0.4, 0.5))                                    # 3. close
    for _ in range(n(0.3, 0.4)):
        yield closed.astype(np.float32)
    yield from line(grasp, grasp + [0, 0, LIFT], GRIPPER_CLOSED, n(0.6, 0.8), roll)  # 4. lift
    drop = np.array([bowl_xy[0], bowl_xy[1], CARRY_Z])
    q_drop = pose(drop, GRIPPER_CLOSED, q[:5], q[4])
    yield from joint_move(q_drop, n(1.2, 1.6))                                    # 5. carry over the bowl
    opened = q.copy()
    opened[5] = GRIPPER_OPEN
    yield from joint_move(opened, n(0.3, 0.4))                                    # 6. release
    for _ in range(n(0.3, 0.4)):
        yield opened.astype(np.float32)
    yield from joint_move(C.REST.astype(float), n(1.2, 1.5))                      # 7. back to rest
