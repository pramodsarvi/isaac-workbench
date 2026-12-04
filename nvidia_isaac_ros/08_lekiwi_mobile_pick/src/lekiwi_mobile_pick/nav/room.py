"""Room map (config/room.yaml): bounds polygon, thick walls, furniture boxes, named places. Pure numpy.

clearance(xy) = distance from a point to the nearest wall / obstacle / bounds edge (negative inside an obstacle or
outside the bounds). Everything (planner grid, geofence, tests) uses this one analytic function, so the planner and
the safety layer can never disagree about where the walls are.
"""
import dataclasses
import re

import numpy as np

from lekiwi_mobile_pick import paths


@dataclasses.dataclass
class Box:
    name: str
    center: np.ndarray
    size: np.ndarray
    height: float = 0.0


@dataclasses.dataclass
class Place:
    name: str
    aliases: list
    kind: str
    pose: np.ndarray                 # standoff (x, y, yaw rad) in free space, facing the furniture
    furniture: str = None
    objects: dict = dataclasses.field(default_factory=dict)        # name -> (x, y, yaw rad)
    expected_stock: dict = dataclasses.field(default_factory=dict)  # sku -> count
    actual_stock: list = dataclasses.field(default_factory=list)    # "sku#serial" (mock/sim world content)


def _seg_dist(p, a, b):
    """Distance from points p (N,2) to segment ab."""
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / max(float((ab * ab).sum()), 1e-12), 0.0, 1.0)  # no matmul: macOS Accelerate warns spuriously
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def _box_sdist(p, c, half):
    """Signed distance from points p (N,2) to an axis-aligned box (negative inside)."""
    d = np.abs(p - c) - half
    outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
    inside = np.minimum(np.max(d, axis=1), 0.0)
    return outside + inside


def _inside_poly(p, poly):
    """Even-odd rule, points p (N,2)."""
    x, y = p[:, 0], p[:, 1]
    inside = np.zeros(len(p), bool)
    n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        cross = (y0 > y) != (y1 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
        inside ^= cross & (x < xi)
    return inside


def wall_box(seg, thickness, name="wall"):
    """Axis-aligned thick segment -> Box (walls in this map are axis-aligned)."""
    x0, y0, x1, y1 = seg
    if abs(x0 - x1) > 1e-9 and abs(y0 - y1) > 1e-9:
        raise ValueError(f"wall {name}: only axis-aligned walls are supported")
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    size = np.array([abs(x1 - x0), abs(y1 - y0)]) + thickness
    return Box(name, c, size, 2.0)


class RoomMap:
    def __init__(self, cfg):
        self.cfg = cfg
        self.res = float(cfg.get("resolution", 0.05))
        self.robot_radius = float(cfg.get("robot_radius", 0.17))
        self.nav_clearance = float(cfg.get("nav_clearance", 0.12))
        self.bounds = np.asarray(cfg["bounds"], float)
        self.walls = [wall_box(w["seg"], w["thickness"], w.get("name", "wall")) for w in cfg.get("walls", [])]
        self.obstacles = {n: Box(n, np.asarray(o["center"], float), np.asarray(o["size"], float),
                                 float(o.get("height", 0.0))) for n, o in (cfg.get("obstacles") or {}).items()}
        h = cfg["home"]
        self.home = Place("home", [a.lower() for a in h.get("aliases", ["home"])], "home", self._pose(h["pose"]))
        self.places = {}
        for name, p in (cfg.get("places") or {}).items():
            objs = {o: np.array([v[0], v[1], np.radians(v[2] if len(v) > 2 else 0.0)])
                    for o, v in (p.get("objects") or {}).items()}
            self.places[name] = Place(name, [a.lower() for a in p.get("aliases", [name])] + [name.lower()],
                                      p.get("kind", "table"), self._pose(p["pose"]), p.get("furniture"), objs,
                                      dict(p.get("expected_stock") or {}), list(p.get("actual_stock") or []))
        lo, hi = self.bounds.min(0), self.bounds.max(0)
        self.origin = lo
        self.shape = tuple(np.ceil((hi - lo) / self.res).astype(int))   # (nx, ny)
        xs = lo[0] + (np.arange(self.shape[0]) + 0.5) * self.res
        ys = lo[1] + (np.arange(self.shape[1]) + 0.5) * self.res
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        self.cell_xy = np.stack([X, Y], -1)
        self.clear_grid = self.clearance(self.cell_xy.reshape(-1, 2)).reshape(self.shape)
        self.validate()

    @staticmethod
    def _pose(v):
        return np.array([float(v[0]), float(v[1]), np.radians(float(v[2]) if len(v) > 2 else 0.0)])

    @classmethod
    def load(cls, path="room.yaml"):
        return cls(paths.load_yaml(path))

    # ---------------- geometry ----------------
    def all_boxes(self):
        return self.walls + list(self.obstacles.values())

    def clearance(self, xy):
        """Signed distance (m) from point(s) to the nearest wall/obstacle/bounds edge. (N,2) -> (N,), (2,) -> float."""
        p = np.atleast_2d(np.asarray(xy, float))
        n = len(self.bounds)
        d = np.min([_seg_dist(p, self.bounds[i], self.bounds[(i + 1) % n]) for i in range(n)], axis=0)
        d = np.where(_inside_poly(p, self.bounds), d, -d)
        for b in self.all_boxes():
            d = np.minimum(d, _box_sdist(p, b.center, b.size / 2))
        return d if np.ndim(xy) > 1 else float(d[0])

    def footprint_ok(self, xy, radius=None):
        return self.clearance(xy) >= (self.robot_radius if radius is None else radius) - 1e-9

    def segment_clearance(self, a, b, step=None):
        a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / (step or self.res / 2))) + 1)
        return float(self.clearance(a + np.linspace(0, 1, n)[:, None] * (b - a)).min())

    def to_cell(self, xy):
        ij = np.floor((np.asarray(xy, float)[:2] - self.origin) / self.res).astype(int)
        return tuple(np.clip(ij, 0, np.array(self.shape) - 1))

    def cell_center(self, ij):
        return self.origin + (np.asarray(ij, float) + 0.5) * self.res

    # ---------------- places ----------------
    def all_places(self):
        return {"home": self.home, **self.places}

    def find_place(self, text):
        """Longest alias that occurs in `text` (word boundaries) -> Place or None."""
        t = text.lower()
        best = None
        for p in self.all_places().values():
            for a in p.aliases:
                if re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", t) and (best is None or len(a) > len(best[0])):
                    best = (a, p)
        return best[1] if best else None

    def dock_pose(self, place, target_xy=None, shoulder_x=0.067, robot_front=None, reach=0.20, edge_clear=0.03):
        """Pose right at the furniture, facing it with the place's yaw. With target_xy: centred on the object
        sideways and the shoulder `reach` behind it (scene.pregrasp_pose, generalised to any yaw), but never closer
        than edge_clear to the furniture. robot_front defaults to robot_radius."""
        front = self.robot_radius if robot_front is None else robot_front
        yaw = place.pose[2]
        u = np.array([np.cos(yaw), np.sin(yaw)])          # approach direction
        v = np.array([-u[1], u[0]])
        box = self.obstacles[place.furniture]
        h = box.size / 2
        corners = box.center + np.array([[sx * h[0], sy * h[1]] for sx in (-1, 1) for sy in (-1, 1)])
        edge = float((corners @ u).min())                 # near face along u
        tgt = np.asarray(target_xy, float) if target_xy is not None else place.pose[:2]
        along = edge - front - edge_clear
        if target_xy is not None:
            along = min(float(tgt @ u) - shoulder_x - reach, along)
        side = float(tgt @ v) if target_xy is not None else float(place.pose[:2] @ v)
        xy = along * u + side * v
        return np.array([xy[0], xy[1], yaw])

    def validate(self):
        """Every place's standoff must be reachable comfortably; its dock pose must still be legal."""
        problems = []
        for p in self.all_places().values():
            c = self.clearance(p.pose[:2])
            if c < self.robot_radius:
                problems.append(f"{p.name}: standoff {p.pose[:2].tolist()} has clearance {c:.3f} < robot_radius")
            if p.furniture:
                if p.furniture not in self.obstacles:
                    problems.append(f"{p.name}: furniture {p.furniture!r} not in obstacles")
                    continue
                d = self.dock_pose(p)
                if not self.footprint_ok(d[:2]):
                    problems.append(f"{p.name}: dock pose {np.round(d, 3).tolist()} collides")
        if problems:
            raise ValueError("room map invalid:\n  " + "\n  ".join(problems))
