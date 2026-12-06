"""What the simulator, the policy server and the tests agree on. Pure Python/numpy, no Isaac Sim, no torch.

Embodiment: DROID = Franka Panda (7 DOF) + Robotiq 2F-85 parallel gripper, 3 RGB cameras.
Sources: LeRobot Cosmos3 docs (DROID recipe) and the nvidia/Cosmos3-Nano-Policy-DROID card. Values marked [doc] come from those
pages; [assumed] are ours and unverified against the real server.
- observation: wrist_left, exterior_1_left, exterior_2_left RGB uint8 [360, 640, 3] [doc] + state float[8] + instruction text
- state/action layout: joint_0..joint_6 (rad), gripper_0 -> 8D joint-position targets [doc]
- gripper: 0 = open, 1 = closed [assumed, DROID convention]
- chunk of 32 actions at 15 FPS [doc]; how many to execute per query is N_EXECUTE [assumed, not stated]
"""
import numpy as np

FPS = 15
CHUNK = 32
N_EXECUTE = 8
STATE_DIM = ACTION_DIM = 8
CAMERAS = ("wrist_left", "exterior_1_left", "exterior_2_left")
H, W = 360, 640
Q_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])     # Franka Panda datasheet
Q_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
QD_MAX = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])                     # rad/s, datasheet
SAFE_SPEED = 0.5                  # fraction of QD_MAX the safety clamp allows between consecutive targets
HOME = np.array([0.0, -np.pi / 5, 0.0, -4 * np.pi / 5, 0.0, 3 * np.pi / 5, 0.0])    # common DROID-like ready pose
EVAL_SEED_MIN = 1000
COLOURS = {"red": (0.85, 0.08, 0.06), "green": (0.1, 0.7, 0.15), "blue": (0.08, 0.2, 0.9)}
TEMPLATES = ("pick up the {c} cube", "grab the {c} cube", "lift the {c} cube off the table", "pick the {c} cube")


def instruction(colour, idx=0):
    return TEMPLATES[idx % len(TEMPLATES)].format(c=colour)


def parse_colour(text):
    hits = [c for c in COLOURS if c in text.lower().replace(",", " ").split()]
    return hits[0] if len(hits) == 1 else None


def clip_chunk(chunk, state, safe_speed=SAFE_SPEED):
    """float[N, 8] -> safe float[N, 8]: finite, inside joint limits, each step at most safe_speed*QD_MAX/FPS from the previous
    (the first from `state`), gripper in [0, 1]. A bad model output can therefore never command a jump."""
    a = np.nan_to_num(np.asarray(chunk, np.float64).reshape(-1, ACTION_DIM), nan=0.0, posinf=0.0, neginf=0.0)
    prev = np.nan_to_num(np.asarray(state, np.float64).reshape(-1)[:ACTION_DIM], nan=0.0)
    step = safe_speed * QD_MAX / FPS
    out = np.empty_like(a)
    for i, row in enumerate(a):
        q = np.clip(row[:7], Q_LO, Q_HI)
        q = np.clip(q, prev[:7] - step, prev[:7] + step)
        out[i, :7], out[i, 7] = q, np.clip(row[7], 0.0, 1.0)
        prev = out[i]
    return out
