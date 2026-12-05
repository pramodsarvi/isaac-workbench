"""Microduck trick library: periodic reference motions for the 14 actuated joints (offsets from HOME), no simulator.

Used three ways: scripts/preview_tricks.py plays them open-loop in Isaac Sim (stiff DEMO gains, to look at them);
trick_task.py turns them into imitation targets for RL with the REAL servo model (scripts/train_tricks.py); a deployed
policy needs reference() at run time too (its action is a residual on top of the reference).

Joint conventions (checked with MuJoCo forward kinematics on robot_walk.xml @ the pinned commit, 2026-12-05):
- left/right leg joints are mirrored: a symmetric pose has right = -left offsets.
- flat-footed squat: knee dk, hip_pitch +0.52*dk, ankle +0.48*dk keeps the foot flat and the ankle under the hip
  (residual < 1e-15); left dk > 0 bends the knee further back (it is a backward, bird-like knee) and lowers the hip,
  0.6 rad -> -15 mm. Right leg: same with all three signs flipped.
- neck_pitch < 0 moves the head forward (-0.3 -> +20 mm); head_pitch > 0 tips the head forward.
- hip_roll with the SAME sign on both legs shifts the trunk sideways (the feet tilt by the same angle: keep it small).
"""
import math
import numpy as np
from microduck.model import ACTUATED

SQUAT_HIP, SQUAT_ANKLE = 0.52, 0.48       # hip/ankle per rad of knee for a flat-footed squat (MuJoCo FK, above)
SQUAT_DZ_PER_RAD = -0.025                 # trunk height change per rad of (left) knee bend, linearised (0.6 rad -> -15 mm)


def _squat(s):
    """Symmetric flat-footed squat of depth s (rad of knee bend, >= 0) -> joint offsets."""
    return {"left_knee": s, "left_hip_pitch": SQUAT_HIP * s, "left_ankle": SQUAT_ANKLE * s,
            "right_knee": -s, "right_hip_pitch": -SQUAT_HIP * s, "right_ankle": -SQUAT_ANKLE * s}


def _sin(f, t, ph=0.0): return math.sin(2 * math.pi * f * t + ph)
def _bump(t, period): return math.sin(math.pi * (t % period) / period) ** 2     # 0 -> 1 -> 0 over one period


# Each trick: (period [s], f(t) -> (joint offsets dict, trunk height offset [m])). f must be periodic with that period.
def stand(t): return {}, 0.0
def nod(t): return {"head_pitch": 0.2 * _sin(0.8, t)}, 0.0
def shake_no(t): return {"head_yaw": 0.7 * _sin(0.6, t)}, 0.0
def tilt(t): return {"head_roll": 0.3 * _sin(0.5, t)}, 0.0
def look_around(t):
    return {"head_yaw": 1.0 * _sin(0.2, t), "head_pitch": 0.2 * _sin(0.4, t), "neck_pitch": -0.15 * _sin(0.2, t, 1.0)}, 0.0
def squat(t):
    s = 0.6 * 0.5 * (1 - math.cos(2 * math.pi * 0.4 * t))
    return _squat(s), SQUAT_DZ_PER_RAD * s
def bow(t):
    b = _bump(t, 3.0)
    return {**_squat(0.35 * b), "neck_pitch": -0.25 * b, "head_pitch": 0.25 * b}, SQUAT_DZ_PER_RAD * 0.35 * b
def sway(t):
    r = 0.06 * _sin(0.5, t)
    return {"left_hip_roll": r, "right_hip_roll": r}, 0.0
def dance(t):
    s = 0.25 * 0.5 * (1 - math.cos(2 * math.pi * 2.0 * t))          # bounce on the beat (2 Hz)
    r = 0.05 * _sin(1.0, t)
    return {**_squat(s), "left_hip_roll": r, "right_hip_roll": r, "head_yaw": 0.4 * _sin(1.0, t),
            "head_roll": 0.2 * _sin(1.0, t, math.pi / 2), "neck_pitch": -0.1 * _sin(2.0, t)}, SQUAT_DZ_PER_RAD * s

TRICKS = {  # name: (period s, function)
    "stand": (1.0, stand), "nod": (1.25, nod), "shake_no": (1 / 0.6, shake_no), "tilt": (2.0, tilt),
    "look_around": (5.0, look_around), "squat": (2.5, squat), "bow": (3.0, bow), "sway": (2.0, sway), "dance": (1.0, dance)}
NAMES = list(TRICKS)
SHOW = [("stand", 2), ("nod", 4), ("shake_no", 4), ("tilt", 4), ("look_around", 6), ("squat", 6), ("bow", 6),
        ("sway", 6), ("dance", 6), ("stand", 2)]


def reference(name, t):
    """-> (14 offsets from HOME in ACTUATED order, trunk height offset [m]) at time t of trick `name`."""
    period, f = TRICKS[name]
    off, dz = f(t % period)
    unknown = set(off) - set(ACTUATED)
    assert not unknown, f"trick {name} uses unknown joints {unknown}"
    return np.array([off.get(j, 0.0) for j in ACTUATED]), dz


def table(name, n=100):
    """One period sampled at n points: (offsets [n, 14], dz [n]). Used by the training env (torch lookup)."""
    period, _ = TRICKS[name]
    rows = [reference(name, period * i / n) for i in range(n)]
    return np.stack([r[0] for r in rows]), np.array([r[1] for r in rows])


def show(t):
    """The preview playlist: (trick name, time within that trick) at global time t (loops)."""
    total = sum(d for _, d in SHOW); t %= total
    for name, dur in SHOW:
        if t < dur: return name, t
        t -= dur
    return "stand", 0.0
