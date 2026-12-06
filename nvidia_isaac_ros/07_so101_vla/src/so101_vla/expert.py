"""Scripted pick-and-place expert: one 6-joint target (rad, contract.JOINTS order) per control step.

Uses the simulator's true cube pose (privileged); the VLA trained on its demos sees only images, state and the
instruction. Pure numpy (kinematics + contract), so the whole plan is CPU-testable (tests/test_expert.py).
"""
import numpy as np

from so101_vla import contract as C
from so101_vla import kinematics as K

GRIPPER_OPEN = np.radians(60.0)      # URDF gripper range -10..100 deg
GRIPPER_CLOSED = np.radians(-8.0)    # commanded past contact so the drive keeps squeezing
GRASP_Z = 0.010                      # tool point height when closing (cube is 3 cm, centre at 1.5 cm)
ABOVE, LIFT, CARRY_Z = 0.07, 0.09, 0.11
JAW_ROLL_OFFSET = 0.0                # wrist_roll that makes the jaws close across +-y of the tool; CHECK on GPU box
TILTS = (np.pi / 2, np.radians(70), np.radians(55))  # try straight down first, tilt toward the robot if unreachable
# The tool point (gripper_frame_link) lies on the FIXED jaw's inner face (tool-frame x = 0, measured from the URDF meshes
# on 2026-12-05); the moving jaw opens toward -x. Aiming the tool point at the cube centre landed the fixed jaw on the
# cube top in PhysX (tool stuck at z 0.038, 0/1 grasps). The cube centre must sit half a cube (+1.5 mm clearance) along
# -x: jaw_centre() is that point, and the plan aims it, not the tool point, at the cube and the bowl.
JAW_CENTRE_X = -0.026
# 2026-12-06: -0.0165 stalled the descent at jaw z 41 mm (2/10 on training seeds): with the tool tilted ~20 deg (70 deg
# fallback pitch) the fixed-jaw body (wrist_roll_follower mesh) lands on the cube's edge. Aiming the cube 26 mm from the
# fixed jaw's inner face clears it (15/20 on seeds 0-19; -0.023: 14/20, -0.029: 13/20; moving jaw is open 60 deg).


def _smooth(n):
    return [0.5 - 0.5 * np.cos(np.pi * (i + 1) / n) for i in range(max(n, 1))]


def _lim5(roll=None):
    """Arm limits; roll pins wrist_roll (lo = hi) so IK solves the other 4 joints around the chosen jaw angle."""
    lo, hi = C.joint_limits()
    lo, hi = lo[:5].copy(), hi[:5].copy()
    if roll is not None:
        lo[4] = hi[4] = roll
    return lo, hi


def jaw_centre(q5):
    """Where a gripped cube's centre is (base frame) for arm joints q5."""
    T = K.fk(np.asarray(q5, float)[:5])
    return T[:3, 3] + JAW_CENTRE_X * T[:3, 0]


def tool_offset(q5):
    """Tool point minus jaw centre for this pose (depends on heading, pitch and roll, not on small moves)."""
    return -JAW_CENTRE_X * K.fk(np.asarray(q5, float)[:5])[:3, 0]


def solve(pos, q0, tol=3e-3, pitch=None, roll=None):
    """5 arm joints with the tool as close to vertical as reach allows (or at the given pitch). -> (q5, err, pitch)."""
    lo, hi = _lim5(roll)
    for p in ((pitch,) if pitch is not None else TILTS):
        q, e = K.ik(pos, q0=q0, pitch=p, lo=lo, hi=hi)
        if e < tol:
            return q, e, p
    return q, e, p


MAX_STEP = np.radians(8.0)   # largest joint change allowed per control step on a pre-solved Cartesian line


def chain(points, q_seed, pitch, tol=3e-3, roll=None):
    """IK along consecutive points, each seeded with the previous solution. -> (list of q5, ok). ok means every point
    is within tol AND no joint moves more than MAX_STEP between neighbours (no branch flips, no limit-induced drift)."""
    lo, hi = _lim5(roll)
    qs, q, ok = [], np.asarray(q_seed, float), True
    for pt in points:
        q_new, e = K.ik(pt, q0=q, pitch=pitch, lo=lo, hi=hi)
        if e > tol or np.abs(q_new - q).max() > MAX_STEP and qs:
            ok = False
        qs.append(q_new)
        q = q_new
    return qs, ok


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

    lo, hi = C.joint_limits()

    def pose(p, g, q_seed, roll, pitch=None):
        q5, _, _ = solve(p, q_seed, pitch=pitch, roll=roll)
        return np.clip(np.r_[q5, g], lo, hi)

    def joint_move(q_to, steps):
        nonlocal q
        q_from = q.copy()
        for s in _smooth(steps):
            q = q_from + s * (q_to - q_from)
            yield q.astype(np.float32)

    def play(qs5, g, roll):
        nonlocal q
        for q5 in qs5:
            q = np.clip(np.r_[q5, g], lo, hi)
            yield q.astype(np.float32)

    grasp_c = np.array([cube_xy[0], cube_xy[1], GRASP_Z])   # where the jaw centre must close
    n_down, n_close, n_hold, n_lift = n(0.8, 1.0), n(0.4, 0.5), n(0.3, 0.4), n(0.6, 0.8)
    roll = roll_for(seed, cube_yaw)   # jaw angle from the cube's yaw relative to the arm heading; pinned in every IK
    seed[4] = roll
    # pre-solve the vertical descent and lift for each pitch; take the most vertical one that is clean end to end
    for pitch in TILTS:
        q_c5, e, _ = solve(grasp_c + [0, 0, ABOVE], seed, pitch=pitch, roll=roll)
        if e > 3e-3:
            continue
        grasp = grasp_c + tool_offset(q_c5)            # tool-point target that puts the jaw centre on the cube
        q_above5, e, _ = solve(grasp + [0, 0, ABOVE], q_c5, pitch=pitch, roll=roll)
        if e > 3e-3:
            continue
        down = [grasp + [0, 0, ABOVE * (1 - s)] for s in _smooth(n_down)]
        up = [grasp + [0, 0, LIFT * s] for s in _smooth(n_lift)]
        qs_down, ok1 = chain(down, q_above5, pitch, roll=roll)
        qs_up, ok2 = chain(up, qs_down[-1], pitch, roll=roll)
        if ok1 and ok2:
            break
    else:  # nothing clean: move in joint space between the endpoint solutions (smooth, slightly curved path)
        pitch = TILTS[-1]
        q_c5, _, _ = solve(grasp_c + [0, 0, ABOVE], seed, roll=roll)
        grasp = grasp_c + tool_offset(q_c5)
        q_above5, _, _ = solve(grasp + [0, 0, ABOVE], q_c5, roll=roll)
        q_grasp5, _, _ = solve(grasp, q_above5, roll=roll)
        q_lift5, _, _ = solve(grasp + [0, 0, LIFT], q_grasp5, roll=roll)
        qs_down = [q_above5 + s * (q_grasp5 - q_above5) for s in _smooth(n_down)]
        qs_up = [q_grasp5 + s * (q_lift5 - q_grasp5) for s in _smooth(n_lift)]
    q_above = np.clip(np.r_[q_above5, GRIPPER_OPEN], lo, hi)
    yield from joint_move(q_above, n(1.2, 1.6))                                   # 1. over the cube, jaws open
    yield from play(qs_down, GRIPPER_OPEN, roll)                                  # 2. straight down
    closed = q.copy()
    closed[5] = GRIPPER_CLOSED
    yield from joint_move(closed, n_close)                                        # 3. close
    for _ in range(n_hold):
        yield closed.astype(np.float32)
    yield from play(qs_up, GRIPPER_CLOSED, roll)                                  # 4. lift
    drop = np.array([bowl_xy[0], bowl_xy[1], CARRY_Z])
    q_drop = pose(drop, GRIPPER_CLOSED, q[:5], q[4])
    q_drop = pose(drop + tool_offset(q_drop[:5]), GRIPPER_CLOSED, q_drop[:5], q[4])   # jaw centre (cube) over the bowl
    yield from joint_move(q_drop, n(1.2, 1.6))                                    # 5. carry over the bowl
    opened = q.copy()
    opened[5] = GRIPPER_OPEN
    yield from joint_move(opened, n(0.3, 0.4))                                    # 6. release
    for _ in range(n(0.3, 0.4)):
        yield opened.astype(np.float32)
    yield from joint_move(np.clip(C.REST, lo, hi), n(1.2, 1.5))                      # 7. back to rest
