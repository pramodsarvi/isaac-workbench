"""Scripted bimanual expert: one 16-D target (contract order) per control step, plus a phase label per step.

Uses the true object pose (privileged); the VLA trained on its demos sees only images, state and the instruction.
Pure numpy, so the whole plan is CPU-testable (tests/test_expert.py).

Grasp family ("pitched pinch"): the tool approaches pitched PITCH below horizontal along a heading in the table plane,
fingers closing horizontally (TCP y axis level). Top-down pinches are almost never reachable on OpenArm (joint6 is
only +-45 deg), while ~30 deg forward-down covers the table band in front of the robot (HISTORY 2026-12-03).
Moves with an object in hand or near the other hand are Cartesian lines solved point by point (seeded by the previous
solution, rejected if any joint jumps > MAX_STEP); free moves are smooth joint-space interpolations.
"""
from dataclasses import dataclass, field

import numpy as np

from openarm_bimanual import contract as C
from openarm_bimanual import kinematics as K
from openarm_bimanual import tasks as T

G_OPEN = 0.65                 # normalised opening for approach (~8 cm between pads)
G_CLOSED = 0.0                # commanded fully closed: the object keeps the fingers apart, the drive keeps squeezing
PITCHES = np.radians([30.0, 40.0, 20.0, 50.0, 10.0])
PRE = 0.08                    # pregrasp: back off along the approach direction, m
HOVER = 0.05                  # lift: free moves end this far above the pregrasp
RETREAT = 0.065                # open fingers clear the baton (3.2 cm of finger past the TCP + radius <= 2.4 cm)
LIFT_UP = 0.06                # handover: lift the baton off the table before carrying it
MEET = np.array([0.33, 0.0])  # handover meeting point x, y (the baton axis)
MEET_Z_LEFT = 0.47            # left TCP height at the meeting point
MAX_STEP = np.radians(6.0)    # largest joint change per control step on a Cartesian line
TOL_P, TOL_R = 2e-3, np.radians(1.0)
CONTACT_PHASES = ("handover_reach", "handover_grasp", "handover_release", "handover_retreat")
CLEARANCE = 0.11              # min TCP-TCP distance outside CONTACT_PHASES, m
CONTACT_CLEARANCE = 0.07      # ... and inside them (the hands pinch the same baton 10-12 cm apart)


def approach_dir(heading, pitch):
    return np.array([np.cos(pitch) * np.cos(heading), np.cos(pitch) * np.sin(heading), -np.sin(pitch)])


def pinch_pose(p, heading, pitch, flip=False):
    """TCP 4x4: z = -approach, y = horizontal closing axis (flip turns the hand 180 deg about the approach)."""
    z = -approach_dir(heading, pitch)
    y = np.array([-np.sin(heading), np.cos(heading), 0.0]) * (-1.0 if flip else 1.0)
    return K.pose(np.c_[np.cross(y, z), y, z], p)


def _smooth(n):
    return [0.5 - 0.5 * np.cos(np.pi * (i + 1) / n) for i in range(max(int(n), 1))]


def line(side, poses, q_seed):
    """IK along consecutive TCP poses, each seeded with the previous solution. -> (list of q7, ok)."""
    a = K.arm(side)
    qs, q, ok = [], np.asarray(q_seed, float), True
    q_home = q.copy()                    # null-space target: stay on the start configuration's branch
    for P in poses:
        q_new, pe, re = a.ik(P, q0=q, q_rest=q_home)
        if pe > TOL_P or re > TOL_R or np.abs(q_new - q).max() > MAX_STEP:
            ok = False
        qs.append(q_new)
        q = q_new
    return qs, ok


def solve(side, P, q0=None):
    q, pe, re = K.ik(side, P, q0=q0)
    return q, pe < TOL_P and re < TOL_R


def interp_poses(P0, P1, n):
    """Straight line between two TCP poses; orientation by yaw interpolation (pitch/roll are shared in this file)."""
    y0, y1 = np.arctan2(P0[1, 0], P0[0, 0]), np.arctan2(P1[1, 0], P1[0, 0])
    dy = (y1 - y0 + np.pi) % (2 * np.pi) - np.pi
    out = []
    for s in _smooth(n):
        R = K.rot_z(s * dy) @ P0[:3, :3]
        out.append(K.pose(R, P0[:3, 3] + s * (P1[:3, 3] - P0[:3, 3])))
    return out


def retreat_line(side, P, q7, n, heading, pitch):
    """Back the open hand away from a grasp pose: straight back along the approach, else back horizontally, else
    straight up. -> (list of q7, ok, end pose)."""
    a = approach_dir(heading, pitch)
    flat = np.r_[a[:2], 0.0] / max(np.linalg.norm(a[:2]), 1e-9)
    for d in (a, flat, np.array([0, 0, -1.0])):
        Q = P.copy()
        Q[:3, 3] -= RETREAT * d
        qs, ok = line(side, interp_poses(P, Q, n), q7)
        if ok:
            return qs, ok, Q
    return qs, False, Q


def find_grip(side, p, headings, n_pre=20, n_post=0, post=None, q_seed=None, flat_pre=False):
    """First (pitch, heading, flip) whose pregrasp -> grasp line (and optional grasp -> post line) solves cleanly.
    flat_pre: back off horizontally instead of along the (downward) approach, i.e. stay at the grasp height.
    -> dict(pose, pre, q_pre, down=[q7], up=[q7], heading, pitch, flip) or None."""
    q_seed = K.rest(side) if q_seed is None else q_seed
    for pitch in PITCHES:
        for h in headings:
            for flip in (False, True):
                P = pinch_pose(p, h, pitch, flip)
                Pre = P.copy()
                a = approach_dir(h, pitch)
                Pre[:3, 3] -= PRE * (np.r_[a[:2], 0] / np.linalg.norm(a[:2]) if flat_pre else a)
                q_pre, ok = solve(side, Pre, q_seed)
                if not ok:
                    continue
                down, ok = line(side, interp_poses(Pre, P, n_pre), q_pre)
                if not ok:
                    continue
                up = []
                if post is not None:
                    Q = P.copy()
                    Q[:3, 3] = post
                    up, ok = line(side, interp_poses(P, Q, n_post), down[-1])
                    if not ok:
                        continue
                return dict(pose=P, pre=Pre, q_pre=q_pre, down=down, up=up, heading=h, pitch=pitch, flip=flip)
    return None


@dataclass
class Plan:
    actions: list = field(default_factory=list)     # float32[16] per control step
    phases: list = field(default_factory=list)      # phase label per step
    keyframes: list = field(default_factory=list)   # (phase, 16-D target at the end of the phase)
    q: np.ndarray = None
    ok: bool = True
    why: str = ""                                   # first failure, for debugging

    def fail(self, why):
        self.ok = False
        self.why = self.why or why
        return self

    def emit(self, q16, phase):
        self.q = np.asarray(q16, float).copy()
        self.actions.append(self.q.astype(np.float32))
        self.phases.append(phase)

    def end(self, phase):
        self.keyframes.append((phase, self.q.copy()))

    def joint_move(self, q_to, n, phase):
        q0 = self.q.copy()
        for s in _smooth(n):
            self.emit(q0 + s * (np.asarray(q_to, float) - q0), phase)
        self.end(phase)

    def arm_line(self, side, qs, phase, other=None):
        """Play pre-solved q7 lists: this side's qs and optionally (other_side, other_qs) in lockstep."""
        for i, q7 in enumerate(qs):
            q = self.q.copy()
            q[C.SL[side]] = q7
            if other is not None:
                q[C.SL[other[0]]] = other[1][i]
            self.emit(q, phase)
        self.end(phase)

    def grip(self, sides, g, n, phase, hold=0):
        q1 = self.q.copy()
        for s in sides:
            q1[C.GI[s]] = g
        self.joint_move(q1, n, phase)
        for _ in range(hold):
            self.emit(self.q, phase)

    def set_arm(self, side, q7):
        q = self.q.copy()
        q[C.SL[side]] = q7
        return q

    def arrays(self):
        return np.array(self.actions), np.array(self.phases)


def _dur(rng, lo, hi, fps=C.FPS):
    return int(round(rng.uniform(lo, hi) * fps))


def plan_handover(task, q_start=None, rng=None):
    """Left picks the baton, carries it to MEET, right pinches it lower, left lets go and backs off, right stands it
    on place_xy and backs off; both return to rest."""
    rng = rng or np.random.default_rng()
    pl = Plan(q=C.rest() if q_start is None else np.asarray(q_start, float).copy())
    hl = np.radians([-30.0, -15.0, -45.0, 0.0])   # left headings: forward-right (inward)
    hr = -hl                                      # right: mirror image
    z_bot = T.TABLE_Z
    p_pick = np.r_[task.xy, z_bot + task.grip_left]
    g = find_grip("left", p_pick, hl, n_pre=_dur(rng, 0.6, 0.8), n_post=_dur(rng, 0.5, 0.7),
                  post=p_pick + [0, 0, LIFT_UP])
    if g is None:
        return pl.fail("left pick")
    pl.grip(["left", "right"], G_OPEN, 6, "open")
    pl.joint_move(pl.set_arm("left", g["q_pre"]), _dur(rng, 1.2, 1.5), "approach")
    pl.arm_line("left", g["down"], "pregrasp")
    pl.grip(["left"], G_CLOSED, _dur(rng, 0.4, 0.5), "grasp", hold=_dur(rng, 0.2, 0.3))
    pl.arm_line("left", g["up"], "lift")

    # carry to the meeting point: baton axis at MEET, yaw-only orientation change keeps it upright
    p_meet_l = np.r_[MEET, MEET_Z_LEFT]
    p_meet_r = p_meet_l - [0, 0, task.grip_left - task.grip_right]
    P_lift = K.pose(g["pose"][:3, :3], p_pick + [0, 0, LIFT_UP])
    best = None
    for h in hl:
        P_meet = pinch_pose(p_meet_l, h, g["pitch"], g["flip"])
        qs, ok = line("left", interp_poses(P_lift, P_meet, _dur(rng, 1.4, 1.8)), pl.q[C.SL["left"]])
        if ok:
            best = (h, qs)
            break
    if best is None:
        return pl.fail("left carry to meet")
    h_meet_l, carry = best
    pl.arm_line("left", carry, "meet")

    # right hand: pregrasp -> pinch the lower part
    gr = find_grip("right", p_meet_r, hr, n_pre=_dur(rng, 0.7, 0.9), flat_pre=True)
    if gr is None:
        return pl.fail("right handover grasp")
    pl.joint_move(pl.set_arm("right", gr["q_pre"]), _dur(rng, 1.2, 1.5), "handover_approach")
    pl.arm_line("right", gr["down"], "handover_reach")
    pl.grip(["right"], G_CLOSED, _dur(rng, 0.4, 0.5), "handover_grasp", hold=_dur(rng, 0.2, 0.3))
    pl.grip(["left"], G_OPEN, _dur(rng, 0.3, 0.4), "handover_release", hold=_dur(rng, 0.2, 0.3))
    P_l = pinch_pose(p_meet_l, h_meet_l, g["pitch"], g["flip"])
    back, ok, _ = retreat_line("left", P_l, pl.q[C.SL["left"]], _dur(rng, 0.5, 0.7), h_meet_l, g["pitch"])
    if not ok:
        pl.fail("left retreat")
    pl.arm_line("left", back, "handover_retreat")
    pl.joint_move(pl.set_arm("left", K.rest("left")), _dur(rng, 1.0, 1.3), "left_home")

    # right carries the baton to the mark and stands it down (bottom 5 mm above the table, then released)
    p_place = np.r_[task.place_xy, z_bot + task.grip_right + 0.005]
    P_r = gr["pose"]
    best = None
    for h in hr:
        P_above = pinch_pose(p_place + [0, 0, LIFT_UP], h, gr["pitch"], gr["flip"])
        P_place = pinch_pose(p_place, h, gr["pitch"], gr["flip"])
        qs1, ok1 = line("right", interp_poses(P_r, P_above, _dur(rng, 1.4, 1.8)), pl.q[C.SL["right"]])
        if not ok1:
            continue
        qs2, ok2 = line("right", interp_poses(P_above, P_place, _dur(rng, 0.6, 0.8)), qs1[-1])
        if ok2:
            best = (h, qs1, qs2, P_place)
            break
    if best is None:
        return pl.fail("right carry/place")
    h_place, qs1, qs2, P_place = best
    pl.arm_line("right", qs1, "carry")
    pl.arm_line("right", qs2, "place")
    pl.grip(["right"], G_OPEN, _dur(rng, 0.3, 0.4), "release", hold=_dur(rng, 0.2, 0.3))
    back, ok, _ = retreat_line("right", P_place, pl.q[C.SL["right"]], _dur(rng, 0.5, 0.7), h_place, gr["pitch"])
    if not ok:
        pl.fail("right retreat")
    pl.arm_line("right", back, "retreat")
    pl.joint_move(pl.set_arm("right", K.rest("right")), _dur(rng, 1.0, 1.3), "home")
    return pl


def plan_lift(task, q_start=None, rng=None):
    """Both hands pinch their side wall's grip tab, lift LIFT_H together, hold, lower, release."""
    rng = rng or np.random.default_rng()
    pl = Plan(q=C.rest() if q_start is None else np.asarray(q_start, float).copy())
    n_pre, n_up = _dur(rng, 0.7, 0.9), _dur(rng, 1.2, 1.5)
    grips = {}
    for side in K.SIDES:
        p = task.grip_point(side)
        # fingers straddle the tab: closing axis across the wall = tote y axis; approach along the wall (tote x)
        g = find_grip(side, p, [task.yaw], n_pre=n_pre, n_post=n_up, post=p + [0, 0, T.LIFT_H])
        if g is None:
            return pl.fail(f"{side} wall grasp")
        grips[side] = g
    # hover HOVER above each pregrasp: free joint-space moves end/start there, and the last few cm to the
    # pregrasp are a vertical line, so the open fingers never sweep through the tote walls
    hover = {}
    n_h = _dur(rng, 0.5, 0.6)
    for side, g in grips.items():
        H = g["pre"].copy()
        H[:3, 3] += [0, 0, HOVER]
        q_h, ok = solve(side, H, g["q_pre"])
        qs, ok2 = line(side, interp_poses(H, g["pre"], n_h), q_h) if ok else ([], False)
        if not (ok and ok2):
            return pl.fail(f"{side} hover")
        hover[side] = (q_h, qs)
    gl, gr = grips["left"], grips["right"]
    pl.grip(["left", "right"], G_OPEN, 6, "open")
    q = pl.set_arm("left", hover["left"][0])
    q[C.SL["right"]] = hover["right"][0]
    pl.joint_move(q, _dur(rng, 1.3, 1.6), "approach")
    pl.arm_line("left", hover["left"][1], "approach", other=("right", hover["right"][1]))
    pl.arm_line("left", gl["down"], "pregrasp", other=("right", gr["down"]))
    pl.grip(["left", "right"], G_CLOSED, _dur(rng, 0.4, 0.5), "grasp", hold=_dur(rng, 0.2, 0.3))
    pl.arm_line("left", gl["up"], "lift", other=("right", gr["up"]))
    for _ in range(int(T.HOLD_S * C.FPS) + _dur(rng, 0.3, 0.6)):
        pl.emit(pl.q, "hold")
    pl.end("hold")
    pl.arm_line("left", gl["up"][::-1], "lower", other=("right", gr["up"][::-1]))
    pl.grip(["left", "right"], G_OPEN, _dur(rng, 0.3, 0.4), "release", hold=_dur(rng, 0.2, 0.3))
    pl.arm_line("left", gl["down"][::-1], "retreat", other=("right", gr["down"][::-1]))
    pl.arm_line("left", hover["left"][1][::-1] + [hover["left"][0]], "retreat",
                other=("right", hover["right"][1][::-1] + [hover["right"][0]]))
    pl.joint_move(C.rest(G_OPEN), _dur(rng, 1.2, 1.5), "home")
    return pl


def plan(task, q_start=None, rng=None):
    return {"handover": plan_handover, "lift": plan_lift}[task.kind](task, q_start, rng)
