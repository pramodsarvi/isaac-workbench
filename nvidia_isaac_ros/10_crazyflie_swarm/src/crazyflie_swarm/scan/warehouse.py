"""Warehouse map (config/warehouse.yaml): shelves, faces, bays, labels, no-fly zones, pad, battery, camera.

Geometry conventions (shared by planner, renderer, perception and the Isaac scene):
- Shelf local x = along the shelf (yaw), local y = depth; `front` face is at local +y, `back` at local -y.
- A face's outward normal n points into the aisle. The drone looks along -n, so its yaw is atan2(-n_y, -n_x).
- Bay b (1-based) spans local x in [(b-1)*w, b*w] measured from the shelf's -x end; level l (1-based) is the l-th
  beam from the floor. Bay id = "<shelf>.<face>.<bay>.<level>".
"""
import os
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DEFAULT_CONFIG = os.path.join(PROJECT, "config", "warehouse.yaml")


@dataclass
class Label:
    payload: str          # "SKU:<name>#<serial>" (item) or "LOC:<bay id>" (location)
    center: np.ndarray    # world (3,)
    normal: np.ndarray    # outward face normal (3,)
    right: np.ndarray     # in-plane horizontal unit vector, = image right for a drone facing the face
    size: float
    bay: str
    text: str = ""


@dataclass
class Face:
    shelf: str
    side: str             # front | back
    center: np.ndarray    # centre of the face rectangle at z = 0 (3,)
    normal: np.ndarray    # (3,), horizontal
    right: np.ndarray     # (3,), horizontal: image-right direction for a drone facing the face
    ex: np.ndarray        # shelf local x (3,)
    length: float
    height: float
    bays: int
    levels: list

    @property
    def id(self):
        return f"{self.shelf}.{self.side}"

    @property
    def yaw(self):
        """Drone yaw that points the camera at this face."""
        return float(np.arctan2(-self.normal[1], -self.normal[0]))

    def point(self, s, z, off=0.0):
        """World point at along-coordinate s (0..length, along `right`), height z, `off` metres out along the normal."""
        return self.center + self.right * (s - self.length / 2) + np.array([0, 0, z]) + self.normal * off

    def s_of(self, p):
        return float((np.asarray(p, float) - self.center) @ self.right + self.length / 2)

    def local_x(self, p):
        """Shelf local x from the -x end (0..length), the coordinate bays are numbered in."""
        return float((np.asarray(p, float) - self.center) @ self.ex + self.length / 2)

    def bay_of(self, p, label_dz=0.0):
        """-> (bay, level) 1-based for a point on the face, or None if outside."""
        p = np.asarray(p, float)
        lx = self.local_x(p)
        if not (-0.05 <= lx <= self.length + 0.05) or not (0 <= p[2] <= self.height + 0.1):
            return None
        b = int(np.clip(np.floor(lx / (self.length / self.bays)), 0, self.bays - 1)) + 1
        lv = [i for i, z in enumerate(self.levels) if p[2] >= z - 0.05]
        return (b, (lv[-1] + 1) if lv else 1)

    def bay_id(self, b, lv):
        return f"{self.shelf}.{self.side}.{b}.{lv}"


@dataclass
class Box:
    name: str
    center: np.ndarray    # (2,)
    size: np.ndarray      # (2,)
    yaw: float = 0.0      # rad

    def corners(self):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        h = self.size / 2
        loc = np.array([[-h[0], -h[1]], [h[0], -h[1]], [h[0], h[1]], [-h[0], h[1]]])
        return loc @ np.array([[c, s], [-s, c]]) + self.center

    def contains(self, xy, margin=0.0):
        d = np.asarray(xy, float) - self.center
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        lx, ly = d[0] * c + d[1] * s, -d[0] * s + d[1] * c
        return abs(lx) <= self.size[0] / 2 + margin and abs(ly) <= self.size[1] / 2 + margin


@dataclass
class Warehouse:
    name: str
    bounds: np.ndarray
    geofence_margin: float
    min_alt: float
    max_alt: float
    drone_radius: float
    clearance: float
    min_sep: float
    pad: np.ndarray                    # (k, 2) spots
    shelves: dict                      # name -> Box
    shelf_cfg: dict
    faces: list
    no_fly: dict                       # name -> Box
    labels: list
    label_cfg: dict
    camera: dict
    camera_name: str
    scan: dict
    battery: dict
    expected: dict                     # bay id -> {sku: n}
    actual: dict                       # bay id -> [payload]
    raw: dict = field(default_factory=dict)

    # --- geofence --------------------------------------------------------------------------------------------------
    def inside_fence(self, p, margin=None):
        """Point (x, y[, z]) inside the bounds polygon shrunk by `margin` (default geofence_margin)."""
        m = self.geofence_margin if margin is None else margin
        x, y = float(p[0]), float(p[1])
        B = self.bounds
        if not _point_in_poly(x, y, B):
            return False
        for i in range(len(B)):
            if _seg_dist(np.array([x, y]), B[i], B[(i + 1) % len(B)]) < m - 1e-9:
                return False
        if len(p) > 2 and not (self.min_alt - 1e-6 <= p[2] <= self.max_alt + 1e-6):
            return False
        return True

    def in_no_fly(self, xy, margin=0.0):
        return [n for n, b in self.no_fly.items() if b.contains(xy, margin)]

    def in_shelf(self, xy, margin=0.0):
        return [n for n, b in self.shelves.items() if b.contains(xy, margin)]

    def face(self, fid):
        return next(f for f in self.faces if f.id == fid)

    def bay_ids(self):
        """Every bay id on every scanned face."""
        return [f.bay_id(b, lv) for f in self.faces for lv in range(1, len(f.levels) + 1) for b in range(1, f.bays + 1)]

    def camera_cfg(self, name=None):
        return self.raw["cameras"][name or self.camera_name]


def _point_in_poly(x, y, poly):
    inside, n = False, len(poly)
    for i in range(n):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _seg_dist(p, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1)
    return float(np.linalg.norm(p - (a + t * (b - a))))


def item_positions(n, bay_w, loc_label=True, q=0.12):
    """Local-x centres (from the bay's -x edge) of n item labels of side q, 0.10 m apart edge to edge when they fit;
    the location label (if any) sits first at q/2 + 0.06."""
    start = (q + 0.06) + 0.10 + q / 2 if loc_label else q / 2 + 0.06
    if n <= 0:
        return []
    sp = min(q + 0.10, (bay_w - start - q / 2 - 0.02) / max(n - 1, 1))
    return [start + k * sp for k in range(n)]


def loc_position(q=0.12):
    return q / 2 + 0.06


def load(path_or_dict=None):
    if isinstance(path_or_dict, dict):
        cfg = path_or_dict
    else:
        import yaml
        with open(path_or_dict or DEFAULT_CONFIG) as f:
            cfg = yaml.safe_load(f)
    lab = dict(cfg.get("labels", {}))
    lab.setdefault("label_dz", 0.15); lab.setdefault("qr_size", 0.12); lab.setdefault("location_labels", True)
    shelves, faces = {}, []
    for name, s in cfg["shelves"].items():
        yaw = np.radians(s.get("yaw", 0.0))
        c = np.asarray(s["center"], float)
        shelves[name] = Box(name, c, np.array([s["length"], s["depth"]], float), yaw)
        ex = np.array([np.cos(yaw), np.sin(yaw), 0.0]); ey = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        for side in s.get("faces", ["front"]):
            n = ey if side == "front" else -ey
            right = np.array([-n[1], n[0], 0.0])      # camera x (image right) when yaw = atan2(-n_y, -n_x)
            faces.append(Face(name, side, np.r_[c, 0.0] + n * s["depth"] / 2, n, right, ex, float(s["length"]),
                              float(s["height"]), int(s["bays"]), [float(z) for z in s["levels"]]))
    stock = cfg.get("stock", {}) or {}
    expected = {k: {sku: int(c) for sku, c in (v.get("expected") or {}).items()} for k, v in stock.items()}
    actual = {k: list(v.get("actual") or []) for k, v in stock.items()}
    wh = Warehouse(
        name=cfg.get("name", "warehouse"), bounds=np.asarray(cfg["bounds"], float),
        geofence_margin=float(cfg.get("geofence_margin", 0.4)), min_alt=float(cfg.get("min_alt", 0.3)),
        max_alt=float(cfg.get("max_alt", 2.0)), drone_radius=float(cfg.get("drone_radius", 0.1)),
        clearance=float(cfg.get("clearance", 0.2)), min_sep=float(cfg.get("min_sep", 0.5)),
        pad=np.asarray(cfg["pad"]["spots"], float), shelves=shelves, shelf_cfg=cfg["shelves"], faces=faces,
        no_fly={n: Box(n, np.asarray(b["center"], float), np.asarray(b["size"], float), np.radians(b.get("yaw", 0)))
                for n, b in (cfg.get("no_fly") or {}).items()},
        labels=[], label_cfg=lab, camera=None, camera_name=cfg.get("camera", "sim"), scan=dict(cfg.get("scan", {})),
        battery=dict(cfg.get("battery", {})), expected=expected, actual=actual, raw=cfg)
    wh.camera = wh.camera_cfg()
    for k, v in {"standoff": 0.55, "min_px_per_module": 4.0, "views_per_code": 2, "edge_margin": 0.04,
                 "v_transit": 0.5, "v_scan": 0.3, "v_z": 0.3, "yaw_rate": 1.0, "settle_s": 1.0,
                 "takeoff_z": 0.6}.items():
        wh.scan.setdefault(k, v)
    for k, v in {"flight_time_s": 270, "reserve_frac": 0.25, "swap_s": 60, "low_frac": 0.2}.items():
        wh.battery.setdefault(k, v)
    unknown = [b for b in list(expected) + list(actual) if b not in set(wh.bay_ids())]
    if unknown:
        raise ValueError(f"stock refers to bays that are not on a scanned face: {sorted(set(unknown))}")
    wh.labels = build_labels(wh)
    return wh


def build_labels(wh):
    """World labels (ground truth for the mock renderer / Isaac textures): location labels + the `actual` items."""
    out, q, dz = [], wh.label_cfg["qr_size"], wh.label_cfg["label_dz"]
    for f in wh.faces:
        bw = f.length / f.bays
        for lv, zb in enumerate(f.levels, 1):
            for b in range(1, f.bays + 1):
                bid = f.bay_id(b, lv)
                z = zb + dz

                def at(lx):
                    return f.center + f.ex * (lx - f.length / 2) + np.array([0, 0, z]) + f.normal * 0.003
                if wh.label_cfg["location_labels"]:
                    out.append(Label(f"LOC:{bid}", at((b - 1) * bw + loc_position(q)), f.normal, f.right, q, bid, bid))
                items = wh.actual.get(bid, [])
                for p, off in zip(items, item_positions(len(items), bw, wh.label_cfg["location_labels"], q)):
                    out.append(Label(f"SKU:{p}", at((b - 1) * bw + off), f.normal, f.right, q, bid, p.split("#")[0]))
    return out
