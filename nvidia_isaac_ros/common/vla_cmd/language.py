"""Instructions: intents, phrasings (train / held-out), and a rule parser used by the scripted baseline."""
import re
from dataclasses import dataclass
import numpy as np

COLOURS = ("red", "green", "blue")
BASE_KINDS = ("stop", "forward", "backward", "turn_left", "turn_right")
STRAFE_KINDS = ("strafe_left", "strafe_right")


@dataclass(frozen=True)
class Intent:
    kind: str                # stop | forward | backward | strafe_left | strafe_right | turn_left | turn_right | go_to
    colour: str = ""         # go_to only
    speed: float = 1.0       # fraction of the speed limit: "slowly" 0.5, "quickly" 1.0, default 0.8


VERBS = {"forward": ["walk forward", "go forward", "move forward", "walk ahead"],
         "backward": ["walk backward", "go backward", "back up", "step back"],
         "strafe_left": ["strafe left", "sidestep left", "move left"],
         "strafe_right": ["strafe right", "sidestep right", "move right"],
         "turn_left": ["turn left", "rotate left", "spin left"],
         "turn_right": ["turn right", "rotate right", "spin right"],
         "stop": ["stop", "stand still", "halt", "stay"]}
GOTO = ["go to the {c} ball", "walk to the {c} ball", "move to the {c} ball", "find the {c} ball and walk to it"]
# held-out phrasings never appear in training data: they measure language generalisation, not memorisation
HELD = {"forward": ["head straight ahead", "advance"], "backward": ["reverse", "retreat backward"],
        "strafe_left": ["shuffle to your left"], "strafe_right": ["shuffle to your right"],
        "turn_left": ["pivot left", "rotate counterclockwise"], "turn_right": ["pivot right", "rotate clockwise"],
        "stop": ["do not move", "freeze"]}
HELD_GOTO = ["approach the {c} ball", "head over to the {c} ball", "reach the {c} ball"]
SPEED_WORDS = {"slowly": 0.5, "quickly": 1.0}
DEFAULT_SPEED = 0.8


def kinds(holonomic):
    return BASE_KINDS + (STRAFE_KINDS if holonomic else ()) + ("go_to",)


def render(intent, split="train", rng=None):
    """Instruction text for an intent. split: train | heldout (phrasings absent from training)."""
    rng = rng or np.random.default_rng()
    if intent.kind == "go_to":
        t = (GOTO if split == "train" else HELD_GOTO)[int(rng.integers(len(GOTO if split == "train" else HELD_GOTO)))]
        return t.format(c=intent.colour)
    pool = VERBS[intent.kind] if split == "train" else HELD[intent.kind]
    s = pool[int(rng.integers(len(pool)))]
    if intent.kind != "stop" and intent.speed != DEFAULT_SPEED:
        s += " slowly" if intent.speed < DEFAULT_SPEED else " quickly"
    return s


def sample_intent(rng, holonomic, kind=None):
    k = kind or kinds(holonomic)[int(rng.integers(len(kinds(holonomic))))]
    colour = COLOURS[int(rng.integers(len(COLOURS)))] if k == "go_to" else ""
    speed = DEFAULT_SPEED if k in ("stop", "go_to") else float(rng.choice([0.5, DEFAULT_SPEED, 1.0]))
    return Intent(k, colour, speed)


_PATTERNS = [  # order matters: first match wins; covers train AND held-out phrasings (rule parser = scripted baseline)
    ("go_to", r"\b(ball)\b"),
    ("stop", r"\b(stop|still|halt|stay|freeze|not move)\b"),
    ("strafe_left", r"(strafe|sidestep|shuffle|move) .*left|move left"),
    ("strafe_right", r"(strafe|sidestep|shuffle|move) .*right|move right"),
    ("turn_left", r"(turn|rotate|spin|pivot) .*(left|counterclockwise)"),
    ("turn_right", r"(turn|rotate|spin|pivot) .*(right|clockwise)"),
    ("backward", r"back|reverse|retreat"),
    ("forward", r"forward|ahead|advance"),
]


def parse(text):
    """Rule-based instruction -> Intent (None if not understood). Used only by the scripted baseline, never by the VLA."""
    t = text.lower().strip()
    speed = next((v for w, v in SPEED_WORDS.items() if w in t), DEFAULT_SPEED)
    for kind, pat in _PATTERNS:
        if re.search(pat, t):
            colour = next((c for c in COLOURS if c in t), "") if kind == "go_to" else ""
            if kind == "go_to" and not colour:
                return None
            return Intent(kind, colour, DEFAULT_SPEED if kind in ("stop", "go_to") else speed)
    return None
