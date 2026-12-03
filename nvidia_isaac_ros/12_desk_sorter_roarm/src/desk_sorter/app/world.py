"""Where are the objects, and where did they end up? One interface, three implementations.

The scripted expert needs object poses (privileged in sim); "can't find X" and the retry decision both come from here.
  MockWorld   numpy world: objects follow the claw when it closes on them, drop where it opens (tests, UI dev)
  SimWorld    02's RoArmSim ground truth (GPU box)
  FixedWorld  real arm without perception: objects on measured spots (cell.yaml fixed_layout); results unknown
              -> outcome "unverified", the operator scores trials with eval/record_trial.py.
A camera-based real world (detector + table-plane unprojection, or 02's Qwen grounding) is NOT built yet.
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
    def locate(self, name):
        """-> (pos[3], quat[4]) of an object lying on the table, or None (not seen / already put away)."""
        raise NotImplementedError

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

    def locate(self, name):
        if name in self.hidden or name not in self.pose or name == self.held or self.where(name) != "table":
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
                if d < bd and abs(jaw[2] - p[2]) < h / 2 + 0.02 and self.where(n) == "table":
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

    def locate(self, name):
        if name not in self.sim.active:
            return None
        p, q = self.sim.object_pose(name)
        if self.cell.bin_of(p[:2]) is not None or p[2] < -0.5:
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

    def locate(self, name):
        spot = self.cell.fixed_layout.get(name)
        if spot is None or name in self.done or name not in self.catalog:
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
