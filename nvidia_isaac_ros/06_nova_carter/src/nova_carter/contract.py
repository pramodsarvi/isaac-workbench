"""Data contract of the language-conditioned navigation task ("go to the red box") on the Nova Carter: what every dataset,
policy server and evaluation in this project agrees on. Pure Python/numpy (CPU-tested, no Isaac Sim, no torch).

Same pattern as 07_so101_vla/contract.py, adapted to a wheeled robot:
- policy I/O follows lerobot/smolvla_base (config.json): state and action are padded to 32 dims inside the policy, so
  any size <= 32 works; chunk 50; images 256x256, camera slot `camera1` (camera2/3 stay empty).
- state (2)  = measured v (m/s), w (rad/s) from the ground-truth pose difference. No lidar: the camera is the only
  perception, so the policy has to avoid the crates from vision alone (a lidar vector can be added later: STATE_KEYS).
- action (2) = base command v (m/s), w (rad/s), physical units; the policy's own MEAN_STD normalisation scales them.
- rate 10 Hz.
"""
import numpy as np

PROJECT = "nova_carter"
DATASET_NAME = "carter_goto"
FPS = 10
IMG = 256
CAMERA_KEY = "observation.images.camera1"          # smolvla_base slot; camera2/3 are masked (--policy.empty_cameras=2)
COLOURS = {"red": (0.85, 0.08, 0.06), "green": (0.1, 0.7, 0.15), "blue": (0.08, 0.2, 0.9)}

# Nova Carter drive limits used for the task (the robot can do more; slow motion keeps the camera usable and 10 Hz control safe)
V_MIN, V_MAX, W_MAX = -0.2, 0.6, 1.0
ACTION_KEYS = ("linear.vel", "angular.vel")
STATE_KEYS = ACTION_KEYS
STATE_DIM, ACTION_DIM = len(STATE_KEYS), len(ACTION_KEYS)
MAX_SECONDS = 60.0
STOP_TAIL_STEPS = FPS // 2                          # demos end with 0.5 s of zero commands so the policy learns to stop

TRAIN_TEMPLATES = ("go to the {c} box", "drive to the {c} box", "navigate to the {c} box", "move to the {c} box")
HELDOUT_TEMPLATES = ("head over to the {c} box", "find the {c} box and stop next to it")
CANONICAL = TRAIN_TEMPLATES[0]

EVAL_SEED_MIN = 1000     # evaluation episode seeds are >= 1000; training attempts use a different RNG stream (below)


def instruction(colour, idx=0):
    """Training phrasing number idx (wraps)."""
    return TRAIN_TEMPLATES[idx % len(TRAIN_TEMPLATES)].format(c=colour)


def eval_instruction(colour, phrasing="canonical"):
    """canonical = the first training phrasing; heldout = phrasings never used in training data."""
    if phrasing == "canonical":
        return CANONICAL.format(c=colour)
    if phrasing == "heldout":
        return HELDOUT_TEMPLATES[0].format(c=colour)
    raise ValueError(f"phrasing must be canonical or heldout, got {phrasing!r}")


def parse_colour(text):
    """Colour named in an instruction, or None. Used by the fake test policy and the demo viewer."""
    words = text.lower().replace(",", " ").split()
    hits = [c for c in COLOURS if c in words]
    return hits[0] if len(hits) == 1 else None


def train_rng(run_seed, attempt):
    """RNG of training attempt `attempt` of collection run `run_seed` (< 1000). Disjoint from eval_rng by construction
    (first entropy word 0 vs 1), so a training layout can never equal an evaluation layout."""
    if not 0 <= run_seed < EVAL_SEED_MIN:
        raise ValueError(f"training run seeds must be < {EVAL_SEED_MIN}, got {run_seed}")
    return np.random.default_rng([0, int(run_seed), int(attempt)])


def eval_rng(seed):
    if seed < EVAL_SEED_MIN:
        raise ValueError(f"evaluation seeds must be >= {EVAL_SEED_MIN}, got {seed}")
    return np.random.default_rng([1, int(seed)])


def pack_state(v, w):
    """Measured base velocity -> float32[STATE_DIM]."""
    return np.array([v, w], np.float32)


def clip_action(a):
    """Policy output -> (v, w) inside the robot's limits."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    return float(np.clip(a[0], V_MIN, V_MAX)), float(np.clip(a[1], -W_MAX, W_MAX))
