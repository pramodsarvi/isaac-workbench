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
class Tray:
    """A kit tray: a rectangle split into rows x cols slots. Each slot is registered in Cell.bins as its own Bin
    (id = tray id * 10 + slot number), so bin_of()/where() report the slot and the executor drops into the slot."""
    id: int
    name: str
    names: list
    center: np.ndarray
    size: np.ndarray
    rows: int
    cols: int
    drop_z: float = 0.09

    @property
    def n_slots(self):
        return self.rows * self.cols

    def slot_bin(self, k):
        """slot number (1-based) -> bin id in Cell.bins."""
        if not 1 <= int(k) <= self.n_slots:
            raise ValueError(f"{self.name} has slots 1-{self.n_slots}, not {k}")
        return self.id * 10 + int(k)

    def slot_of_bin(self, bin_id):
        k = int(bin_id) - self.id * 10 if isinstance(bin_id, (int, np.integer)) else -1
        return k if 1 <= k <= self.n_slots else None

    def slot_rects(self):
        """[(slot, center[2], size[2])]: slot 1 = row nearest the robot (smallest x), leftmost (largest y);
        numbered row-major (left to right, as seen from the robot), then the next row away from the robot."""
        pitch = self.size / np.array([self.rows, self.cols])
        out = []
        for r in range(self.rows):
            for c in range(self.cols):
                ctr = self.center + np.array([(r - (self.rows - 1) / 2) * pitch[0], ((self.cols - 1) / 2 - c) * pitch[1]])
                out.append((r * self.cols + c + 1, ctr, pitch.copy()))
        return out

    def contains(self, xy, margin=0.0):
        return bool(np.all(np.abs(np.asarray(xy, float)[:2] - self.center) <= self.size / 2 + margin))

    def label(self):
        return f"{self.name} (bin {self.id}, {self.n_slots} slots)"


@dataclasses.dataclass
class PickTask:
    object: str
    bin: int
    text: str = ""          # the clause it came from
    source: int = None      # pick it from this bin/slot instead of the table (kit rejects / relocations)
    any_instance: bool = False   # identical parts: take any copy on the table, do not ask "which one?"
    kit: str = None         # kit job this pick belongs to
    slot: int = None        # kit tray slot number (1-based) it is meant for (or was taken from, for a reject)
    role: str = ""          # kit: pick | reject | relocate

    def as_dict(self):
        return dataclasses.asdict(self)


class Cell:
    def __init__(self, cfg):
        self.cfg = cfg
        self.bins, self.trays = {}, {}
        for b in cfg["bins"]:
            bid, ctr, size = int(b["id"]), np.asarray(b["center"], float), np.asarray(b["size"], float)
            if b.get("slots"):     # a kit tray: register its slots, not the tray, as bins
                sl = b["slots"]
                t = Tray(bid, b["name"], list(b.get("names", [])), ctr, size, int(sl.get("rows", 1)),
                         int(sl.get("cols", 1)), float(b.get("drop_z", 0.09)))
                self.trays[bid] = t
                for k, c, sz in t.slot_rects():
                    self.bins[t.slot_bin(k)] = Bin(t.slot_bin(k), f"{t.name} slot {k}", [f"{t.name} slot {k}"], c, sz,
                                                   t.drop_z, False)
                continue
            self.bins[bid] = Bin(bid, b["name"], list(b.get("names", [])), ctr, size, float(b.get("drop_z", 0.09)),
                                 bool(b.get("vla", False)))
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

    def tray_slot(self, bin_id):
        """bin id -> (tray, slot number) if it is a kit tray slot, else (None, None)."""
        for t in self.trays.values():
            k = t.slot_of_bin(bin_id)
            if k is not None:
                return t, k
        return None, None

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
