"""What the simulator, the policy server and the tests agree on. Pure Python/numpy, no Isaac Sim, no torch.

Task: "go to the {colour} box" for a differential-drive robot with one front RGB camera.
- observation: camera image uint8[IMG, IMG, 3] + instruction text (state is measured (v, w), unused by Alpamayo)
- action: base command (v m/s, w rad/s) at FPS Hz, clipped to the limits below
"""
import numpy as np

FPS = 10
IMG = 256
V_MIN, V_MAX, W_MAX = -0.2, 0.6, 1.0           # conservative diff-drive limits (camera stays usable, 10 Hz control safe)
STATE_DIM = ACTION_DIM = 2
MAX_SECONDS = 60.0
EVAL_SEED_MIN = 1000
COLOURS = {"red": (0.85, 0.08, 0.06), "green": (0.1, 0.7, 0.15), "blue": (0.08, 0.2, 0.9)}
TEMPLATES = ("go to the {c} box", "drive to the {c} box", "navigate to the {c} box", "head over to the {c} box")


def instruction(colour, idx=0):
    return TEMPLATES[idx % len(TEMPLATES)].format(c=colour)


def parse_colour(text):
    """The one colour named in an instruction, or None."""
    hits = [c for c in COLOURS if c in text.lower().replace(",", " ").split()]
    return hits[0] if len(hits) == 1 else None


def clip_action(a):
    a = np.nan_to_num(np.asarray(a, dtype=np.float64).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    return float(np.clip(a[0], V_MIN, V_MAX)), float(np.clip(a[1], -W_MAX, W_MAX))
