"""Task model: the cell (bins), pick tasks and outcomes."""
import dataclasses
import os

import numpy as np
import yaml

from desk_sorter import paths

CELL_PATH = os.path.join(paths.CONFIG, "cell.yaml")

# pick outcomes
SUCCESS = "success"
FAILED = "failed"              # tried (with retry), object did not end up in the bin
NOT_FOUND = "not_found"        # "I can't find the X"
WRONG_OBJECT = "wrong_object"  # something else ended up in a bin
ESTOPPED = "estopped"
UNVERIFIED = "unverified"      # executed, but this world cannot see the result (real arm without camera)
ERROR = "error"
OUTCOMES = (SUCCESS, FAILED, NOT_FOUND, WRONG_OBJECT, ESTOPPED, UNVERIFIED, ERROR)


@dataclasses.dataclass
class Bin:
    id: int
    name: str
    names: list
    center: np.ndarray
    size: np.ndarray
    drop_z: float = 0.09
    vla: bool = False

    def contains(self, xy, margin=0.0):
        return bool(np.all(np.abs(np.asarray(xy, float)[:2] - self.center) <= self.size / 2 + margin))

    def label(self):
        return f"bin {self.id} ({self.name})"


@dataclasses.dataclass
class PickTask:
    object: str
    bin: int
    text: str = ""          # the clause it came from

    def as_dict(self):
        return dataclasses.asdict(self)


class Cell:
    def __init__(self, cfg):
        self.cfg = cfg
        self.bins = {int(b["id"]): Bin(int(b["id"]), b["name"], list(b.get("names", [])),
                                       np.asarray(b["center"], float), np.asarray(b["size"], float),
                                       float(b.get("drop_z", 0.09)), bool(b.get("vla", False)))
                     for b in cfg["bins"]}
        self.default_bin = int(cfg.get("default_bin", min(self.bins)))
        self.object_area = cfg.get("object_area", {"r_min": 0.16, "r_max": 0.26, "a_min": -0.75, "a_max": 0.5})
        self.fixed_layout = cfg.get("fixed_layout") or {}
        self.safety = cfg.get("safety") or {}
        self.executor = cfg.get("executor") or {}

    @classmethod
    def load(cls, path=CELL_PATH):
        with open(path) as f:
            return cls(yaml.safe_load(f))

    def bin_of(self, xy):
        for b in self.bins.values():
            if b.contains(xy):
                return b.id
        return None

    def validate(self):
        """-> list of problems: bin unreachable for the claw, or overlapping the object area. Empty = fine."""
        from roarm import kinematics as K

        probs = []
        a = self.object_area
        for b in self.bins.values():
            q, err = K.ik_grasp(np.array([*b.center, b.drop_z]), gripper=K.GRIPPER_CLOSED)
            if err > 0.005:
                probs.append(f"{b.label()}: drop point unreachable (IK error {err * 1000:.0f} mm)")
            for dx in (-0.5, 0.5):
                for dy in (-0.5, 0.5):
                    c = b.center + [dx * b.size[0], dy * b.size[1]]
                    r, ang = np.hypot(*c), np.arctan2(c[1], c[0])
                    if a["r_min"] <= r <= a["r_max"] and a["a_min"] <= ang <= a["a_max"]:
                        probs.append(f"{b.label()}: corner {np.round(c, 3).tolist()} inside the object area")
        return probs
