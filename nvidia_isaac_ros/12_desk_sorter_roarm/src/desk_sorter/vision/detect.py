"""Object detection on the table camera -> [(name, score, bbox, table_xy, yaw)] in the robot base frame.

Backends (all share the same measurement step: blob/mask -> table footprint -> centre + long-axis yaw):
  color   classical HSV colour + contour shape (fast, CPU, ~10 ms at 1080p). Knows only objects with a distinctive
          colour (02 catalog: the 4 cubes, 2 cans, orange ball, strawberry/plum/foam brick (red), banana/lemon
          (yellow), marker (black, via camera.yaml `colors`)). Same-colour objects are told apart by footprint size and
          fill (square 1.0 vs round 0.79). White objects (golf ball, dice) are not detectable on a light table.
  owlv2   open-vocabulary OWLv2 (google/owlv2-base-patch16-ensemble, Apache-2.0) via transformers; lazy import; CPU OK
          but slow (seconds per image, see HANDOFF); mask = colour difference to the box's border inside the box.
  vlm     02's Qwen2.5-VL server (POST /ground), one request per object name; it returns one box, no score.

Why yaw: the RoArm claw closes along a fixed axis (02 objects.grasp_geometry), so the expert needs the object's yaw;
it comes from the minimum-area rectangle of the footprint (mod pi; mod pi/2 for cubes; 0 for round objects).

`choose()` turns detections into a decision: ok | not_found (best score < min_score) | ambiguous (two different
blobs within `ambiguity_margin` of each other -> ask the user).
"""
import base64
import dataclasses
import json
import time
import urllib.request

import numpy as np

from desk_sorter import paths  # noqa: F401
from roarm import objects as O

# name: (render RGB, list of HSV ranges (OpenCV H 0-180) as (hlo, hhi, smin, vmin, vmax))
COLORS = {
    "red": ((210, 30, 30), [(0, 8, 110, 60, 255), (172, 180, 110, 60, 255)]),
    "orange": ((245, 130, 20), [(9, 19, 130, 90, 255)]),
    "yellow": ((240, 210, 30), [(20, 34, 110, 90, 255)]),
    "green": ((40, 170, 60), [(35, 85, 90, 50, 255)]),
    "blue": ((40, 70, 220), [(95, 128, 110, 50, 255)]),
    "purple": ((130, 50, 170), [(129, 165, 70, 40, 255)]),
    "black": ((25, 25, 25), [(0, 180, 0, 0, 55)]),
}
ROUND_KINDS = ("sphere", "cylinder")


@dataclasses.dataclass
class Detection:
    name: str
    score: float
    bbox: tuple                 # pixels (x0, y0, x1, y1)
    table_xy: np.ndarray        # object-frame origin in the robot base frame (what locate() returns)
    yaw: float                  # object yaw (rad), for O.yaw_quat
    backend: str = ""
    blob: int = -1              # same blob id = same image region (several candidate names)
    footprint: tuple = ()       # measured (length, width, fill) on the table, metres
    color: str = ""

    def as_tuple(self):
        return (self.name, round(float(self.score), 3), tuple(int(v) for v in self.bbox),
                tuple(np.round(self.table_xy, 4)), round(float(self.yaw), 3))


# ---------------- name matching (02 catalog aliases) ----------------
def resolve_name(label, catalog):
    """Free text label ('Red Blocks', 'a yellow banana') -> catalog name or None (longest alias wins)."""
    from desk_sorter.app import parser

    hits, _ = parser._find(parser.normalize(label or ""), parser._alias_table(catalog))
    return hits[0][2] if hits else None


def object_color(entry, overrides=None):
    if overrides and entry["name"] in overrides:
        return overrides[entry["name"]]
    return next((g for g in entry.get("groups", []) if g in COLORS), None)


# ---------------- footprint model per catalog entry ----------------
_FOOT = {}


def footprint(entry):
    """-> dict(L, W, fill, a_obj (long-axis angle in the object frame), c_obj (footprint centre, object frame), round,
    square, h). Cached."""
    key = (entry["name"], entry.get("kind"), tuple(np.round(np.asarray(entry["extent"], float), 5)))
    if key in _FOOT:
        return _FOOT[key]
    import cv2

    xy = np.asarray(entry["support"], float)[:, :2]
    ext = np.asarray(entry["extent"], float)
    rnd = entry.get("kind") in ROUND_KINDS or bool(entry.get("round"))
    cube = entry.get("kind") == "cube"
    if rnd:
        d = float(max(ext[0], ext[1]))
        f = dict(L=d, W=d, fill=np.pi / 4, a_obj=0.0, c_obj=np.zeros(2))
    elif cube:
        f = dict(L=float(ext[0]), W=float(ext[1]), fill=1.0, a_obj=0.0, c_obj=np.zeros(2))
    else:
        hull = cv2.convexHull(xy.astype(np.float32))
        (cx, cy), (w, h), ang = cv2.minAreaRect(hull)
        a = np.radians(ang) + (0 if w >= h else np.pi / 2)
        L, W = max(w, h), min(w, h)
        f = dict(L=float(L), W=float(W), fill=float(cv2.contourArea(hull) / max(L * W, 1e-9)), a_obj=float(a),
                 c_obj=np.array([cx, cy]))
    f.update(round=rnd, square=cube or (not rnd and f["W"] / f["L"] > 0.87), h=float(ext[2]))
    _FOOT[key] = f
    return f


def _wrap(a, period):
    return (a + period / 2) % period - period / 2


def measure(contour_px, model, entry, z_frac=0.5):
    """Pixel contour -> (score-free) measurement for this catalog entry: footprint on the plane at z = z_frac * h.
    Returns dict(xy, yaw, L, W, fill)."""
    import cv2

    f = footprint(entry)
    pts = model.unproject(np.asarray(contour_px, float).reshape(-1, 2), z=z_frac * f["h"]).astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    L, W = max(w, h), min(w, h)
    area = abs(cv2.contourArea(pts))
    fill = area / max(L * W, 1e-12)
    a_meas = np.radians(ang) + (0 if w >= h else np.pi / 2)
    if f["round"]:
        yaw = 0.0
    elif f["square"]:
        yaw = float(_wrap(a_meas - f["a_obj"], np.pi / 2))
    else:
        yaw = float(_wrap(a_meas - f["a_obj"], np.pi))
    c, s = np.cos(yaw), np.sin(yaw)
    origin = np.array([cx, cy]) - np.array([[c, -s], [s, c]]) @ f["c_obj"]
    return dict(xy=origin, yaw=yaw, L=float(L), W=float(W), fill=float(fill))


def shape_score(m, entry):
    f = footprint(entry)
    eL = (m["L"] - f["L"]) / (0.2 * f["L"] + 0.006)
    eW = (m["W"] - f["W"]) / (0.2 * f["W"] + 0.006)
    eF = (m["fill"] - f["fill"]) / 0.15
    return float(np.exp(-0.5 * (eL ** 2 + eW ** 2 + eF ** 2)))


def choose(dets, name, min_score=0.5, margin=0.15, same_place=0.02):
    """-> (status, [detections]): ('ok', [best]) | ('not_found', [best or nothing]) | ('ambiguous', [d1, d2]).
    A blob whose best name is something else (by more than `margin`) is not a candidate for `name`."""
    best_of_blob = {}
    for d in dets:
        best_of_blob[d.blob] = max(best_of_blob.get(d.blob, 0.0), d.score)
    c = sorted([d for d in dets if d.name == name and d.score >= best_of_blob[d.blob] - margin],
               key=lambda d: -d.score)
    if not c or c[0].score < min_score:
        return "not_found", c[:1]
    for d in c[1:]:
        if d.score >= min_score and c[0].score - d.score < margin and \
                np.linalg.norm(np.asarray(d.table_xy) - c[0].table_xy) > same_place:
            return "ambiguous", [c[0], d]
    return "ok", [c[0]]


# ---------------- backends ----------------
class Detector:
    backend = "base"

    def __init__(self, model, catalog, cfg=None):
        self.model, self.catalog, self.cfg = model, catalog, dict(cfg or {})
        self.min_score = float(self.cfg.get("min_score", 0.5))
        self.margin = float(self.cfg.get("ambiguity_margin", 0.15))
        self.z_frac = float(self.cfg.get("unproject_height", 0.5))
        self.last_ms = 0.0

    def detect(self, rgb, names=None):
        """-> list[Detection] for the requested catalog names (None = all)."""
        raise NotImplementedError

    def find(self, rgb, name):
        return choose(self.detect(rgb, [name]), name, self.min_score, self.margin)


class ColorDetector(Detector):
    """Classical: HSV mask per colour -> contours -> footprint on the table -> score each same-colour catalog entry."""
    backend = "color"

    def __init__(self, model, catalog, cfg=None):
        super().__init__(model, catalog, cfg)
        self.overrides = dict(self.cfg.get("colors") or {})
        self.min_px = int(self.cfg.get("min_blob_px", 40))
        self.roi = self.cfg.get("table_roi")      # optional [xmin, xmax, ymin, ymax] robot frame (ignore elsewhere)

    def masks(self, rgb, colors):
        import cv2

        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        out = {}
        k = np.ones((3, 3), np.uint8)
        for c in colors:
            m = np.zeros(rgb.shape[:2], np.uint8)
            for hlo, hhi, smin, vmin, vmax in COLORS[c][1]:
                m |= cv2.inRange(hsv, (hlo, smin, vmin), (hhi, 255, vmax))
            out[c] = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
        return out

    def detect(self, rgb, names=None):
        import cv2

        t0 = time.time()
        names = list(self.catalog) if names is None else [n for n in names if n in self.catalog]
        by_color = {}
        for n in self.catalog:                 # all same-colour entries compete for a blob, not just the asked one
            c = object_color(self.catalog[n], self.overrides)
            if c in COLORS:
                by_color.setdefault(c, []).append(n)
        wanted = {object_color(self.catalog[n], self.overrides) for n in names} & set(by_color)
        dets, blob = [], 0
        for c, m in self.masks(rgb, wanted).items():
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for cnt in cnts:
                if cv2.contourArea(cnt) < self.min_px:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                for n in by_color[c]:
                    e = self.catalog[n]
                    ms = measure(cnt.reshape(-1, 2), self.model, e, self.z_frac)
                    if self.roi and not (self.roi[0] <= ms["xy"][0] <= self.roi[1]
                                         and self.roi[2] <= ms["xy"][1] <= self.roi[3]):
                        continue
                    dets.append(Detection(n, shape_score(ms, e), (x, y, x + w, y + h), ms["xy"], ms["yaw"],
                                          self.backend, blob, (ms["L"], ms["W"], ms["fill"]), c))
                blob += 1
        self.last_ms = 1000 * (time.time() - t0)
        return dets   # all same-colour competitors are kept: choose() needs them


def mask_in_box(rgb, box, thresh=28.0):
    """Foreground contour inside a pixel box: pixels whose Lab colour differs from the box border's median.
    -> contour (N,2) pixels or None."""
    import cv2

    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0 - 4), max(0, y0 - 4), min(w, x1 + 4), min(h, y1 + 4)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    lab = cv2.cvtColor(np.ascontiguousarray(rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2LAB).astype(np.float32)
    ring = np.concatenate([lab[:2].reshape(-1, 3), lab[-2:].reshape(-1, 3), lab[:, :2].reshape(-1, 3),
                           lab[:, -2:].reshape(-1, 3)])
    d = np.linalg.norm(lab - np.median(ring, 0), axis=2)
    m = (d > thresh).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2)
    return c + [x0, y0]


def _box_detection(rgb, box, name, score, model, entry, backend, blob, z_frac):
    cnt = mask_in_box(rgb, box)
    if cnt is None or len(cnt) < 5:      # fall back to the box itself
        x0, y0, x1, y1 = box
        cnt = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    ms = measure(cnt, model, entry, z_frac)
    return Detection(name, float(score), tuple(float(v) for v in box), ms["xy"], ms["yaw"], backend, blob,
                     (ms["L"], ms["W"], ms["fill"]))


class OWLv2Detector(Detector):
    """Open-vocabulary detection. Model google/owlv2-base-patch16-ensemble (Apache-2.0, ~620 MB). Text queries are the
    catalog aliases ('a photo of a red cube'). Scores are low by nature (0.1-0.6): min_score default 0.15."""
    backend = "owlv2"
    DEFAULT_MODEL = "google/owlv2-base-patch16-ensemble"

    def __init__(self, model, catalog, cfg=None):
        cfg = dict(cfg or {})
        cfg.setdefault("min_score", cfg.get("owlv2_min_score", 0.15))
        cfg.setdefault("ambiguity_margin", 0.05)
        super().__init__(model, catalog, cfg)
        self.model_id = self.cfg.get("owlv2_model", self.DEFAULT_MODEL)
        self._net = None

    def _load(self):
        if self._net is None:
            import torch  # noqa: F401  (lazy: transformers + torch are an optional extra)
            from transformers import Owlv2ForObjectDetection, Owlv2Processor

            self.proc = Owlv2Processor.from_pretrained(self.model_id)
            self._net = Owlv2ForObjectDetection.from_pretrained(self.model_id).eval()
        return self._net

    def queries(self, names):
        q, owner = [], []
        for n in names:
            for a in sorted(set([n] + list(self.catalog[n].get("aliases") or []))):
                q.append(f"a photo of a {a}")
                owner.append(n)
        return q, owner

    def raw(self, rgb, texts):
        """-> list of (text index, score, box) above 0.05, boxes in pixels of rgb."""
        import torch
        from PIL import Image

        net = self._load()
        img = Image.fromarray(rgb)
        inputs = self.proc(text=[texts], images=img, return_tensors="pt")
        with torch.no_grad():
            out = net(**inputs)
        S = max(rgb.shape[:2])          # OWLv2 pads to a square (bottom/right): boxes are relative to that square
        post = getattr(self.proc, "post_process_grounded_object_detection", None) or \
            self.proc.post_process_object_detection          # transformers >= 4.47 vs older
        res = post(out, threshold=0.05, target_sizes=torch.tensor([[S, S]]))[0]
        return [(int(l), float(s), [float(v) for v in b]) for s, l, b in
                zip(res["scores"], res["labels"], res["boxes"])]

    def detect(self, rgb, names=None):
        t0 = time.time()
        names = list(self.catalog) if names is None else [n for n in names if n in self.catalog]
        texts, owner = self.queries(names)
        dets = []
        for i, (li, s, box) in enumerate(self.raw(rgb, texts)):
            n = owner[li]
            dets.append(_box_detection(rgb, box, n, s, self.model, self.catalog[n], self.backend, i, self.z_frac))
        self.last_ms = 1000 * (time.time() - t0)
        return _group_blobs(_nms_by_name(dets))


def _group_blobs(dets, iou=0.7):
    """Boxes of different names on the same object share a blob id (so choose() lets the best name win)."""
    reps = []
    for d in dets:
        for r in reps:
            if _iou(r.bbox, d.bbox) > iou:
                d.blob = r.blob
                break
        else:
            d.blob = len(reps)
            reps.append(d)
    return dets


def _nms_by_name(dets, iou=0.5):
    """Keep the best box per (name, place); different aliases of one name hit the same object."""
    out = []
    for d in sorted(dets, key=lambda d: -d.score):
        if any(o.name == d.name and _iou(o.bbox, d.bbox) > iou for o in out):
            continue
        out.append(d)
    return out


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class VLMDetector(Detector):
    """02's Qwen2.5-VL grounding server (src/roarm/vlm_server.py, GPU box). One POST per name. No score: 0.9 when
    the returned label resolves to the asked name, 0.4 if it names something else. Cannot report ambiguity."""
    backend = "vlm"

    def __init__(self, model, catalog, cfg=None, ground=None):
        super().__init__(model, catalog, cfg)
        self.url = self.cfg.get("vlm_server", "http://127.0.0.1:8767").rstrip("/")
        self._ground = ground       # injectable for tests: (png_bytes, instruction) -> server JSON

    def ground(self, png, instruction):
        if self._ground:
            return self._ground(png, instruction)
        body = json.dumps({"image": base64.b64encode(png).decode(), "instruction": instruction}).encode()
        req = urllib.request.Request(self.url + "/ground", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=float(self.cfg.get("vlm_timeout", 60))) as r:
            return json.loads(r.read())

    def detect(self, rgb, names=None):
        from desk_sorter.app.world import png_bytes

        t0 = time.time()
        names = list(self.catalog) if names is None else [n for n in names if n in self.catalog]
        png = png_bytes(rgb)
        dets = []
        for i, n in enumerate(names):
            pick = (self.ground(png, f"pick up the {n} and put it in the tray") or {}).get("pick") or {}
            if not pick.get("box"):
                continue
            got = resolve_name(pick.get("label", ""), self.catalog)
            s = 0.9 if got == n else 0.4
            dets.append(_box_detection(rgb, pick["box"], n, s, self.model, self.catalog[n], self.backend, i,
                                       self.z_frac))
        self.last_ms = 1000 * (time.time() - t0)
        return dets


BACKENDS = {"color": ColorDetector, "owlv2": OWLv2Detector, "vlm": VLMDetector}


def make_detector(kind, model, catalog, cfg=None):
    if kind not in BACKENDS:
        raise ValueError(f"unknown detector {kind!r} (choose from {sorted(BACKENDS)})")
    return BACKENDS[kind](model, catalog, cfg)


def annotate(rgb, dets, model=None, cell=None, highlight=None):
    """Copy of rgb with bins (projected outlines), detection boxes, names, scores and the yaw axis drawn."""
    import cv2

    img = np.ascontiguousarray(rgb.copy())
    sc = max(1, img.shape[1] // 640)
    if model is not None and cell is not None:
        for b in cell.bins.values():
            c = np.array([[sx, sy] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) * b.size / 2 + b.center
            uv = model.project(c)
            if np.all(np.isfinite(uv)):
                cv2.polylines(img, [uv.astype(np.int32)], True, (90, 90, 255), sc)
                cv2.putText(img, f"bin {b.id}", tuple(uv.mean(0).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * sc,
                            (90, 90, 255), sc)
    for d in dets:
        col = (255, 200, 0) if d.name != highlight else (0, 255, 0)
        x0, y0, x1, y1 = [int(v) for v in d.bbox]
        cv2.rectangle(img, (x0, y0), (x1, y1), col, sc)
        cv2.putText(img, f"{d.name} {d.score:.2f}", (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * sc, col,
                    sc)
        if model is not None:
            a = np.asarray(d.table_xy) + 0.03 * np.array([[0, 0], [np.cos(d.yaw), np.sin(d.yaw)]])
            uv = model.project(a).astype(int)
            cv2.arrowedLine(img, tuple(uv[0]), tuple(uv[1]), col, sc)
    return img


def best_per_blob(dets):
    """One detection per blob (its best name): for visible() and the snapshot."""
    best = {}
    for d in dets:
        if d.blob not in best or d.score > best[d.blob].score:
            best[d.blob] = d
    return list(best.values())


__all__ = ["Detection", "ColorDetector", "OWLv2Detector", "VLMDetector", "choose", "resolve_name", "make_detector",
           "annotate", "best_per_blob", "footprint", "measure", "COLORS", "O"]
