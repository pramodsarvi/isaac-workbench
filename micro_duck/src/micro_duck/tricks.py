"""Pure-numpy joint-space tricks for Open Duck Mini v2. No simulator dependency (runs on a Mac).

A trick is a function t(seconds) -> dict {joint_name: target_rad}; unspecified joints stay at STAND.
Stand pose was verified to stay upright under PD control (MuJoCo check on CPU, trunk ~0.152 m).
"""
import numpy as np

JOINTS = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
          "neck_pitch", "head_pitch", "head_yaw", "head_roll", "left_antenna", "right_antenna",
          "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]

STAND = dict.fromkeys(JOINTS, 0.0)
STAND.update(left_hip_pitch=-0.63, right_hip_pitch=0.63, left_knee=1.37, right_knee=1.37,
             left_ankle=-0.79, right_ankle=-0.79)
# NOTE: leg joint signs follow the URDF (left pitch range [-1.22,0.52], right [-0.52,1.22]).

LIMITS = {  # (lo, hi) rad, from the URDF
    "left_hip_yaw": (-.52, .52), "right_hip_yaw": (-.52, .52), "left_hip_roll": (-.44, .44),
    "right_hip_roll": (-.44, .44), "left_hip_pitch": (-1.22, .52), "right_hip_pitch": (-.52, 1.22),
    "left_knee": (-1.57, 1.57), "right_knee": (-1.57, 1.57), "left_ankle": (-1.57, 1.57),
    "right_ankle": (-1.57, 1.57), "neck_pitch": (-.35, 1.13), "head_pitch": (-.79, .79),
    "head_yaw": (-2.79, 2.79), "head_roll": (-.52, .52), "left_antenna": (-1.57, 1.57),
    "right_antenna": (-1.57, 1.57)}

def stand(t): return {}
def head_nod(t): return {"head_pitch": 0.5 * np.sin(2 * np.pi * 0.8 * t)}
def head_no(t): return {"head_yaw": 0.9 * np.sin(2 * np.pi * 0.6 * t)}
def head_tilt(t): return {"head_roll": 0.4 * np.sin(2 * np.pi * 0.5 * t)}
def antenna_wave(t):
    w = 2 * np.pi * 1.5 * t
    return {"left_antenna": 0.9 * np.sin(w), "right_antenna": 0.9 * np.sin(w + np.pi)}
def curious_look(t):
    return {"head_yaw": 1.2 * np.sin(2 * np.pi * 0.25 * t), "head_pitch": 0.3 * np.sin(2 * np.pi * 0.5 * t),
            "head_roll": 0.25 * np.sin(2 * np.pi * 0.25 * t + 1.0)}
def squat(t):  # slow knee-bend; ankle compensation 0.5 found stable by a CPU sweep (tipped over with 1.0)
    s = 0.5 * (1 - np.cos(2 * np.pi * 0.3 * t)) * 0.2
    return {"left_knee": STAND["left_knee"] + s, "right_knee": STAND["right_knee"] + s,
            "left_ankle": STAND["left_ankle"] - 0.5 * s, "right_ankle": STAND["right_ankle"] - 0.5 * s}
def happy_wiggle(t):  # head + antennas + a little hip-roll sway
    r = 0.12 * np.sin(2 * np.pi * 1.0 * t)
    return {**antenna_wave(t), **head_tilt(t), "left_hip_roll": r, "right_hip_roll": r}

TRICKS = {"stand": stand, "head_nod": head_nod, "head_no": head_no, "head_tilt": head_tilt,
          "antenna_wave": antenna_wave, "curious_look": curious_look, "squat": squat,
          "happy_wiggle": happy_wiggle}
SHOW = [("stand", 2), ("head_nod", 4), ("head_no", 4), ("antenna_wave", 4), ("curious_look", 6),
        ("squat", 7), ("happy_wiggle", 6), ("stand", 2)]

def targets(name, t, ramp=0.5):
    """Full 16-vector (JOINTS order), clipped to limits, blended in from STAND over `ramp` seconds."""
    a = min(1.0, t / ramp) if ramp > 0 else 1.0
    q = dict(STAND)
    for k, v in TRICKS[name](t).items():
        q[k] = STAND[k] + a * (v - STAND[k])
    return np.array([np.clip(q[j], *LIMITS[j]) for j in JOINTS])

def show_targets(t):
    for name, dur in SHOW:
        if t < dur: return name, targets(name, t)
        t -= dur
    return "stand", targets("stand", 99)

SHOW_DURATION = sum(d for _, d in SHOW)
