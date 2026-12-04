"""Where are the objects, and where did they end up? One interface, three implementations.

The scripted expert needs object poses (privileged in sim); "can't find X" and the retry decision both come from here.
  MockWorld   numpy world: objects follow the claw when it closes on them, drop where it opens (tests, UI dev)
  SimWorld    02's RoArmSim ground truth (GPU box)
  FixedWorld  real arm without perception: objects on measured spots (cell.yaml fixed_layout); results unknown
              -> outcome "unverified", the operator scores trials with eval/record_trial.py.
  CameraWorld fixed table camera (USB webcam, replay, synthetic, or the Isaac scene camera) + a vision Detector:
              poses from the image (ArUco-calibrated table plane), results verified after each pick.
"""
import struct
import zlib

import numpy as np

from desk_sorter import paths  # noqa: F401
from roarm import kinematics as K
from roarm import objects as O


def png_bytes(rgb):
    """uint8 HxWx3 -> PNG bytes (stdlib only, so the mock app needs no PIL)."""
    a = np.ascontiguousarray(rgb, np.uint8)
    h, w = a.shape[:2]
    raw = b"".join(b"\x00" + a[i].tobytes() for i in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


class World:
    def locate(self, name, any_instance=False, source=None):
        """-> (pos[3], quat[4]) of an object lying on the table, or None (not seen / already put away).
        source: a bin id: locate it inside that bin/slot instead (kit rejects). any_instance: identical copies are
        fine, take one (kit parts), never "which one?"."""
        raise NotImplementedError

    def in_bin(self, name, bin_id):
        """Is (a copy of) `name` inside bin_id? None if this world cannot tell."""
        w = self.where(name)
        return None if w is None else w == bin_id

    def count_on_table(self):
        """{name: copies on the table} (kit stock)."""
        out = {}
        for n in self.visible():
            out[n] = out.get(n, 0) + 1
        return out

    def visible(self):
        """Names of objects on the table (candidates for 'clear the desk')."""
        raise NotImplementedError

    def where(self, name):
        """-> bin id, "table", "held", or None if this world cannot tell."""
        raise NotImplementedError

    def update(self, q):
        """Called after every joint command (mock physics)."""

    def observe(self):
        """-> {"scene": uint8 HxWx3, "wrist": uint8 HxWx3} for a VLA policy."""
        raise NotImplementedError

    def snapshot_png(self):
        return png_bytes(np.full((120, 160, 3), 60, np.uint8))


COLORS = {"red": (220, 40, 30), "green": (40, 170, 60), "blue": (40, 70, 220), "yellow": (240, 210, 40),
          "white": (235, 235, 235), "orange": (250, 140, 30), "purple": (130, 50, 160), "fruit": (200, 120, 60)}


class MockWorld(World):
    def __init__(self, catalog, cell, layout, slip=()):
        """layout: {name: (pos[3] or xy, quat)}. slip: names whose first grasp fails (retry tests)."""
        self.catalog, self.cell = catalog, cell
        self.pose = {}
        for n, (p, q) in layout.items():
            p = np.asarray(p, float)
            if p.shape[0] == 2:
                p = np.r_[p, O.rest_z(catalog[n])]
            self.pose[n] = [p, np.asarray(q, float)]
        self.held = None
        self.slip = set(slip)
        self.prev_g = None
        self.hidden = set()          # objects the "camera" cannot see (not-found tests)

    @classmethod
    def random(cls, catalog, cell, rng, n=4, split="seen", heldout=()):
        ep = O.sample_episode(catalog, list(heldout), rng, split=split, n_min=n, n_max=n)
        return cls(catalog, cell, ep["layout"])

    def _jaw(self, q):
        return K.grasp_point(q, 0.012)

    def locate(self, name, any_instance=False, source=None):
        if name in self.hidden or name not in self.pose or name == self.held or \
                self.where(name) != ("table" if source is None else source):
            return None
        p, q = self.pose[name]
        return p.copy(), q.copy()

    def visible(self):
        return [n for n in self.pose if n not in self.hidden and n != self.held and self.where(n) == "table"]

    def where(self, name):
        if name == self.held:
            return "held"
        p = self.pose[name][0]
        b = self.cell.bin_of(p[:2])
        return b if b is not None else "table"

    def update(self, q):
        q = np.asarray(q, float)
        g = q[3]
        jaw = self._jaw(q)
        closing = self.prev_g is not None and self.prev_g > 0.3 >= g
        opening = self.prev_g is not None and self.prev_g < 0.5 <= g
        self.prev_g = g
        if self.held is None and closing:
            best, bd = None, 0.035
            for n, (p, _) in self.pose.items():
                h = float(self.catalog[n]["extent"][2])
                d = np.hypot(*(p[:2] - jaw[:2]))
                w = self.where(n)       # on the table, or in a kit tray slot (kit rejects / relocations)
                if d < bd and abs(jaw[2] - p[2]) < h / 2 + 0.02 and (w == "table" or
                                                                    self.cell.tray_slot(w)[0] is not None):
                    best, bd = n, d
            if best is not None:
                if best in self.slip:
                    self.slip.discard(best)
                    self.pose[best][0][:2] += [0.01, 0.0]  # nudged, still on the table
                else:
                    self.held = best
        if self.held is not None:
            self.pose[self.held][0] = jaw.copy()
            if opening:
                n = self.held
                self.held = None
                self.pose[n][0] = np.r_[jaw[:2], O.rest_z(self.catalog[n])]

    def observe(self):
        img = np.full((32, 32, 3), 90, np.uint8)
        return {"scene": img, "wrist": img}

    def snapshot_png(self, px=240):
        """Top-down map: bins grey, object area outline, objects as coloured dots, robot base black."""
        img = np.full((px, px, 3), 245, np.uint8)
        span = 0.8   # metres across, robot at bottom-centre facing up (+x up, +y left)

        def to_px(x, y):
            return int(px / 2 - y / span * px), int(px - 10 - x / span * px)

        for b in self.cell.bins.values():
            (u0, v0), (u1, v1) = to_px(*(b.center + b.size / 2)), to_px(*(b.center - b.size / 2))
            img[max(0, min(v0, v1)):max(v0, v1), max(0, min(u0, u1)):max(u0, u1)] = (190, 190, 200)
        u, v = to_px(0, 0)
        img[max(0, v - 6):v + 6, u - 6:u + 6] = 20
        for n, (p, _) in self.pose.items():
            u, v = to_px(p[0], p[1])
            grp = self.catalog[n].get("groups", [])
            col = next((COLORS[c] for c in grp if c in COLORS), (120, 120, 120))
            img[max(0, v - 4):v + 4, max(0, u - 4):u + 4] = col
        return png_bytes(img)


class SimWorld(World):
    """02 RoArmSim ground truth. Bins other than the tray are just marked areas of the table in the sim."""

    def __init__(self, sim, cell):
        self.sim, self.cell = sim, cell
        self._visible, self._png = [], None

    @staticmethod
    def _main():
        import threading

        return threading.current_thread() is threading.main_thread()

    def locate(self, name, any_instance=False, source=None):
        if name not in self.sim.active:
            return None
        p, q = self.sim.object_pose(name)
        if self.cell.bin_of(p[:2]) != source or p[2] < -0.5:
            return None
        return np.asarray(p, float), np.asarray(q, float)

    def visible(self):
        """Off the main thread (web UI) -> the list cached by the last main-thread call (Isaac is not thread-safe)."""
        if self._main():
            self._visible = [n for n in self.sim.active if self.locate(n) is not None]
        return list(self._visible)

    def where(self, name):
        if name not in self.sim.active:
            return None
        p, _ = self.sim.object_pose(name)
        if p[2] > 0.12:
            return "held"
        b = self.cell.bin_of(p[:2])
        return b if b is not None else "table"

    def observe(self):
        o = self.sim.observe()
        return {"scene": o["scene"], "wrist": o["wrist"]}

    def snapshot_png(self):
        if self._main():
            self._png = png_bytes(self.sim.observe()["scene"])
        return self._png if self._png is not None else World.snapshot_png(self)


class FixedWorld(World):
    """Real arm, no camera: objects on measured spots. Each object is picked at most once per reset()."""

    def __init__(self, catalog, cell):
        self.catalog, self.cell = catalog, cell
        self.reset()

    def reset(self):
        self.done = set()

    def locate(self, name, any_instance=False, source=None):
        spot = self.cell.fixed_layout.get(name)
        if source is not None or spot is None or name in self.done or name not in self.catalog:
            return None
        e = self.catalog[name]
        return np.r_[np.asarray(spot["pos"], float)[:2], O.rest_z(e)], O.yaw_quat(float(spot.get("yaw", 0.0)))

    def visible(self):
        return [n for n in self.cell.fixed_layout if n not in self.done and n in self.catalog]

    def where(self, name):
        return None

    def mark_done(self, name):
        self.done.add(name)

    def observe(self):
        raise RuntimeError("FixedWorld has no camera: VLA policies need a camera world (not built yet)")


class CameraWorld(World):
    """Poses from a calibrated table camera + detector (desk_sorter.vision). Used with the real arm (or mock/sim).

    locate(name): fresh frame -> detector -> choose(): ok -> (x, y, rest_z), yaw | not_found | ambiguous (two
                  candidates within the margin: explain() asks the user which one).
    where(name):  re-detects after the pick: a bin id if it is seen inside a bin, "table" if still on the table,
                  "gone" if it is not seen anywhere. bins_visible: false in camera.yaml (bins outside the image)
                  makes the executor report "gone" as unverified instead of failed.
    Detections are cached until the arm moves (update()) or `max_age_s` passes. Isaac cameras are read only on the
    main thread; other threads (web UI) get the last frame.
    """

    def __init__(self, catalog, cell, camera, model, detector, cfg=None, on_update=None):
        import threading

        self.catalog, self.cell, self.camera, self.model, self.detector = catalog, cell, camera, model, detector
        cfg = dict(cfg or {})
        self.bins_visible = bool(cfg.get("bins_visible", True))
        self.max_age = float(cfg.get("max_age_s", 2.0))
        self.frames = max(1, int(cfg.get("frames_per_scan", 1)))
        self.names = [n for n in (cfg.get("objects") or catalog) if n in catalog]
        self.on_update = on_update
        self.frame, self.dets, self.t, self.dirty = None, [], 0.0, True
        self.issue = {}              # name -> user-facing sentence (not found / ambiguous)
        self.last_status = {}
        self.highlight = None
        self.lock = threading.RLock()

    def _can_read(self):
        if not getattr(self.camera, "main_thread_only", False):
            return True
        import threading

        return threading.current_thread() is threading.main_thread()

    def scan(self, force=False):
        import time

        with self.lock:
            stale = self.dirty or time.time() - self.t > self.max_age or self.frame is None
            if (force or stale) and self._can_read():
                for _ in range(self.frames):        # last of N frames (lets auto-exposure / motion settle)
                    self.frame = self.camera.read()
                self.dets = self.detector.detect(self.frame, self.names)
                self.t, self.dirty = time.time(), False
            return self.dets

    def _choose(self, name, fresh=False):
        from desk_sorter.vision.detect import choose

        return choose(self.scan(force=fresh), name, self.detector.min_score, self.detector.margin)

    def _on_table(self, d):
        return self.cell.bin_of(d.table_xy) is None

    def _accepted(self, dets, name):
        """Detections of `name` that are their blob's best name (within the ambiguity margin), score >= min."""
        best = {}
        for d in dets:
            best[d.blob] = max(best.get(d.blob, 0.0), d.score)
        return sorted([d for d in dets if d.name == name and d.score >= self.detector.min_score and
                       d.score >= best[d.blob] - self.detector.margin], key=lambda d: -d.score)

    def locate(self, name, any_instance=False, source=None):
        if name not in self.catalog:
            return None
        if any_instance or source is not None:          # kit parts: any copy in the wanted place
            dets = self.scan(force=True)
            c = [d for d in self._accepted(dets, name) if self.cell.bin_of(d.table_xy) == source]
            self.highlight = name
            if not c:
                where = "on the table" if source is None else f"in bin {source}"
                self.issue[name] = f"I can't find the {name} {where}"
                return None
            self.issue.pop(name, None)
            return np.r_[c[0].table_xy, O.rest_z(self.catalog[name])], O.yaw_quat(c[0].yaw)
        status, c = self._choose(name, fresh=True)     # always a fresh frame before deciding where to grasp
        self.last_status[name] = (status, c)
        self.highlight = name
        if status == "ok" and self._on_table(c[0]):
            self.issue.pop(name, None)
            d = c[0]
            return np.r_[d.table_xy, O.rest_z(self.catalog[name])], O.yaw_quat(d.yaw)
        if status == "ambiguous":
            a, b = c
            self.issue[name] = (f"I see two things that could be the {name} (at x={a.table_xy[0]:.2f} "
                                f"y={a.table_xy[1]:.2f} and x={b.table_xy[0]:.2f} y={b.table_xy[1]:.2f}, scores "
                                f"{a.score:.2f}/{b.score:.2f}). Which one? Move the other away and ask again.")
        elif status == "ok":
            self.issue[name] = f"The {name} is already in bin {self.cell.bin_of(c[0].table_xy)}."
        else:
            best = f" (best guess score {c[0].score:.2f})" if c else ""
            self.issue[name] = f"I can't find the {name}{best}"
        return None

    def explain(self, name):
        return self.issue.get(name)

    def visible(self):
        from desk_sorter.vision.detect import best_per_blob

        dets = [d for d in best_per_blob(self.scan()) if d.score >= self.detector.min_score and self._on_table(d)]
        return sorted({d.name for d in dets}, key=self.names.index)

    def where(self, name):
        status, c = self._choose(name)
        if status in ("ok", "ambiguous") and c:
            b = self.cell.bin_of(c[0].table_xy)
            return b if b is not None else "table"
        return "gone"

    def in_bin(self, name, bin_id):
        return any(self.cell.bin_of(d.table_xy) == bin_id for d in self._accepted(self.scan(), name))

    def count_on_table(self):
        from desk_sorter.vision.detect import best_per_blob

        out = {}
        for d in best_per_blob(self.scan()):
            if d.score >= self.detector.min_score and self._on_table(d):
                out[d.name] = out.get(d.name, 0) + 1
        return out

    def update(self, q):
        self.dirty = True
        if self.on_update is not None:
            self.on_update(q)

    def observe(self):
        raise RuntimeError("CameraWorld has a fixed table camera only: 02's VLA also needs the wrist camera")

    def annotated(self):
        from desk_sorter.vision.detect import annotate, best_per_blob

        with self.lock:
            if self.frame is None:
                self.scan()
            if self.frame is None:
                return None
            return annotate(self.frame, best_per_blob(self.dets), self.model, self.cell, self.highlight)

    def snapshot_png(self, max_w=640):
        import cv2

        try:
            if self._can_read() and self.dirty:
                self.scan()
            img = self.annotated()
        except Exception:
            img = None
        if img is None:
            return World.snapshot_png(self)
        if img.shape[1] > max_w:
            img = cv2.resize(img, (max_w, int(img.shape[0] * max_w / img.shape[1])), interpolation=cv2.INTER_AREA)
        return png_bytes(img)


def make_camera_world(catalog, cell, cam_cfg, source=None, detector=None, sim=None, mock_world=None):
    """Build a CameraWorld from config/camera.yaml (dict). source / detector override the config (CLI).
    mock_world: a MockWorld whose state a synthetic camera renders (Mac demo, tests)."""
    from desk_sorter.vision import camera as C
    from desk_sorter.vision import detect as D
    from desk_sorter.vision import synthetic as Syn
    from desk_sorter.vision.geometry import CameraModel

    src = source or cam_cfg.get("source") or {"kind": "opencv", "index": 0}
    kind = src if isinstance(src, str) else src.get("kind")
    dcfg = dict(cam_cfg.get("detector") or {})
    dcfg.setdefault("colors", cam_cfg.get("colors") or {})
    render = None
    if kind == "synthetic":
        if mock_world is None:
            raise ValueError("synthetic camera needs the mock world")
        model = CameraModel.look_at(**(cam_cfg.get("synthetic_camera") or
                                       {"eye": (0.02, -0.02, 0.62), "target": (0.10, 0.0, 0.0)}))
        seed = [0]

        def render():
            seed[0] += 1
            held = {mock_world.held} if mock_world.held else set()
            return Syn.render(model, {n: (p, q) for n, (p, q) in mock_world.pose.items()}, catalog, cell,
                              dcfg["colors"], seed=seed[0], hidden=held | set(mock_world.hidden))
    elif kind == "sim":
        model = C.SimCamera.model()
    else:
        model = CameraModel.from_dict(cam_cfg)
        if not cam_cfg.get("calibrated") or not model.calibrated:
            raise SystemExit("config/camera.yaml is not calibrated: run tools/calibrate_camera.py (README, "
                             "'Camera') or use --camera synthetic with the mock backend")
    cam = C.make_camera(src, sim=sim, synthetic_render=render)
    det = D.make_detector(detector or dcfg.get("backend", "color"), model, catalog, dcfg)
    on_update = mock_world.update if mock_world is not None else None
    return CameraWorld(catalog, cell, cam, model, det, cam_cfg.get("verify") or {}, on_update=on_update)
