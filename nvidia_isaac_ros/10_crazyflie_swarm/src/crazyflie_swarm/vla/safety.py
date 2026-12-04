"""Safety governor: EVERY VLA command passes through `Governor.apply` before it reaches the controller. There is no code
path from the policy server to the controller that skips it (runner.run_episode, run_vla.py and the Isaac env all call it)
and there is no `--no-safety` flag. It enforces the same limits as the Phase D runner (scan/runner.py `_safety`): geofence,
no-fly zones, altitude band, low battery.

Latched LAND (the drone descends in place at `land_vz`, horizontally braked; stays latched until `reset()`), triggered by:
  e-stop request | battery < low_frac | position outside the fence shrunk by margin/2 (hard breach, same as the runner)
  | inside a no-fly zone | above max_alt + 0.2 | tilt > max_tilt_deg | no command for `link_lost_s`
Otherwise, per step:
  1. validity: None (no fresh command) -> hold the last command for `stale_s`, then zero velocity (hover); wrong shape /
     NaN / inf -> zero velocity.   2. clip to VLA_LIMITS (well inside the controller's own limits)
  3. rate limit (accelerate gently, brake hard)
  4. horizontal fence: the position `lookahead_s` ahead (sampled along the path) must stay inside the fence shrunk by
     `margin` and outside every no-fly zone grown by `clearance`; otherwise the horizontal velocity is scaled down
     (0.75 / 0.5 / 0.25 / 0) until it does. Already inside the margin band: only motion along `escape_dir` is allowed.
  5. vertical band: z + vz*lookahead stays within [min_alt, max_alt - 0.1].
Each stage only ever REDUCES a velocity, so the output is always inside every limit. Result.flags names each intervention.
The governor is the safety net of the simulation and of a first indoor test, not a certified safety system: keep the net,
the mats, the hand-held kill switch and the checklist in 10's HANDOFF.md.
"""
from dataclasses import dataclass

import numpy as np

from . import contract as C

LO = np.array([C.VLA_LIMITS[k][0] for k in C.ACTION_KEYS])
HI = np.array([C.VLA_LIMITS[k][1] for k in C.ACTION_KEYS])


class RectFence:
    """Axis-aligned room + no-fly boxes. Same interface as WarehouseFence (the real map)."""
    def __init__(self, bounds=None, margin=None, min_alt=None, max_alt=None, no_fly=None, clearance=None,
                 low_frac=0.2, flight_time_s=C.FLIGHT_TIME_S):
        r = C.ROOM
        self.bounds = tuple(bounds or r["bounds"])
        self.margin = r["margin"] if margin is None else margin
        self.min_alt = r["min_alt"] if min_alt is None else min_alt
        self.max_alt = r["max_alt"] if max_alt is None else max_alt
        self.no_fly = tuple(r["no_fly"] if no_fly is None else no_fly)
        self.clearance = r["clearance"] if clearance is None else clearance
        self.low_frac, self.flight_time_s = low_frac, flight_time_s
        x0, x1, y0, y1 = self.bounds
        self.center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])

    def inside(self, xy, margin=None):
        m = self.margin if margin is None else margin
        x0, x1, y0, y1 = self.bounds
        return x0 + m <= xy[0] <= x1 - m and y0 + m <= xy[1] <= y1 - m

    def in_no_fly(self, xy, clearance=0.0):
        return any(a - clearance <= xy[0] <= b + clearance and c - clearance <= xy[1] <= d + clearance for a, b, c, d in self.no_fly)

    def escape_dir(self, xy):
        """Unit vector pointing to safety: away from a no-fly box we are too close to, else toward the room centre."""
        for a, b, c, d in self.no_fly:
            if self.in_no_fly(xy, self.clearance):
                e = np.asarray(xy[:2]) - np.array([(a + b) / 2, (c + d) / 2])
                return e / max(np.linalg.norm(e), 1e-9)
        e = self.center - np.asarray(xy[:2])
        return e / max(np.linalg.norm(e), 1e-9)

    def segment_clear(self, a, b, clearance):
        return not any(self.in_no_fly(np.asarray(a) + s * (np.asarray(b) - np.asarray(a)), clearance) for s in np.linspace(0, 1, 41))


class WarehouseFence:
    """Adapter for scan.warehouse.Warehouse (config/warehouse.yaml): the geofence, no-fly zones, altitude limits and battery
    thresholds are the ones the Phase D mission runner enforces."""
    def __init__(self, wh):
        self.wh = wh
        self.margin, self.min_alt, self.max_alt = wh.geofence_margin, wh.min_alt, wh.max_alt
        self.clearance = wh.clearance
        self.low_frac, self.flight_time_s = wh.battery["low_frac"], wh.battery["flight_time_s"]
        B = np.asarray(wh.bounds, float)
        self.center = B.mean(0)
        self.bounds = (float(B[:, 0].min()), float(B[:, 0].max()), float(B[:, 1].min()), float(B[:, 1].max()))   # bbox (env sampling, render)
        boxes = [np.asarray(b.corners(), float)[:, :2] for b in wh.no_fly.values()]
        self.no_fly = tuple((float(c[:, 0].min()), float(c[:, 0].max()), float(c[:, 1].min()), float(c[:, 1].max())) for c in boxes)   # bbox of each zone (display, expert route)

    segment_clear = RectFence.segment_clear

    def inside(self, xy, margin=None):
        return bool(self.wh.inside_fence(np.asarray(xy[:2], float), margin))

    def in_no_fly(self, xy, clearance=0.0):
        return bool(self.wh.in_no_fly(np.asarray(xy[:2], float), clearance))

    def escape_dir(self, xy):
        for n in self.wh.in_no_fly(np.asarray(xy[:2], float), self.clearance):
            e = np.asarray(xy[:2]) - np.asarray(self.wh.no_fly[n].center)[:2]
            return e / max(np.linalg.norm(e), 1e-9)
        e = self.center - np.asarray(xy[:2])
        return e / max(np.linalg.norm(e), 1e-9)


@dataclass
class GovernorCfg:
    accel: tuple = (1.0, 1.0, 0.8, 3.0)      # max increase of |cmd| per second (vx, vy, vz, yaw_rate)
    decel: tuple = (3.0, 3.0, 2.0, 6.0)
    lookahead_s: float = 1.0
    stale_s: float = 0.5
    link_lost_s: float = 3.0
    max_tilt_deg: float = 45.0
    land_vz: float = 0.2
    floor_z: float = 0.12                    # below this the drone is "on the ground": zero command, no fence checks


@dataclass
class Result:
    cmd: np.ndarray
    flags: tuple = ()
    abort: bool = False
    reason: str = ""


class Governor:
    def __init__(self, fence=None, cfg=None):
        self.fence = fence or RectFence()
        self.c = cfg or GovernorCfg()
        self.reset()

    def reset(self):
        self.prev = np.zeros(4)
        self.stale = 0.0
        self.latched = ""

    def estop(self, reason="estop"):
        """Request a controlled landing. (A real motor-cut E-STOP is the separate hand-held / web button, not this.)"""
        self.latched = self.latched or reason

    def _land(self, info, dt, flags):
        v = np.array([0.0, 0.0, -self.c.land_vz, 0.0])
        if float(info["pos"][2]) < self.c.floor_z:
            v[2] = 0.0
        dn = np.array(self.c.decel) * dt
        v[[0, 1, 3]] = self.prev[[0, 1, 3]] + np.clip(-self.prev[[0, 1, 3]], -dn[[0, 1, 3]], dn[[0, 1, 3]])
        v[2] = float(np.clip(v[2], self.prev[2] - 2.0 * dt, self.prev[2] + 2.0 * dt)) if v[2] != 0 else 0.0
        self.prev = v.copy()
        return Result(v, tuple(flags) + ("latched:" + self.latched,), True, self.latched)

    def apply(self, raw, info, dt):
        c, f, flags = self.c, self.fence, []
        p = np.asarray(info["pos"], float)
        z = float(p[2])
        # --- latched landing triggers
        if not self.latched:
            if info.get("estop"):
                self.latched = "estop"
            elif float(info.get("battery", 1.0)) < f.low_frac:
                self.latched = "low_battery"
            elif float(info.get("tilt_deg", 0.0)) > c.max_tilt_deg:
                self.latched = "tilt"
            elif z >= c.floor_z and (not f.inside(p, f.margin * 0.5) or f.in_no_fly(p, 0.0) or z > f.max_alt + 0.2):
                self.latched = "geofence"
            elif self.stale > c.link_lost_s:
                self.latched = "link_lost"
        if self.latched:
            return self._land(info, dt, flags)
        # --- validity
        if raw is None:
            self.stale += dt
            flags.append("no_command")
            if self.stale > c.stale_s:
                flags.append("stale")
                v = np.zeros(4)
            else:
                v = self.prev.copy()
        else:
            try:
                v = np.asarray(raw, float)
                ok = v.shape == (4,) and bool(np.all(np.isfinite(v)))
            except (TypeError, ValueError):
                ok = False
            if ok:
                self.stale = 0.0
            else:
                flags.append("invalid")
                v = np.zeros(4)
        # --- clip, rate limit
        cl = np.clip(v, LO, HI)
        if np.any(cl != v):
            flags.append("clip")
        v = cl
        up, dn = np.array(c.accel) * dt, np.array(c.decel) * dt
        lim = np.where(np.abs(v) > np.abs(self.prev) + 1e-12, up, dn)
        lim = np.where(np.sign(v) * np.sign(self.prev) < 0, dn, lim)
        rl = self.prev + np.clip(v - self.prev, -lim, lim)
        if np.any(np.abs(rl - v) > 1e-9):
            flags.append("rate")
        v = rl
        # --- horizontal fence / no-fly
        T, vxy = c.lookahead_s, v[:2].copy()
        if np.hypot(*vxy) > 1e-9:
            ok_now = f.inside(p) and not f.in_no_fly(p, f.clearance)
            if ok_now:
                s_ok = 0.0
                for s in (1.0, 0.75, 0.5, 0.25):
                    pts = [p[:2] + s * vxy * T * k for k in (0.25, 0.5, 0.75, 1.0)]
                    if all(f.inside(q) and not f.in_no_fly(q, f.clearance) for q in pts):
                        s_ok = s
                        break
            else:                                          # already in the margin band / clearance: only escape motion
                e = f.escape_dir(p)
                along = float(vxy @ e)
                vxy = e * max(along, 0.0)
                s_ok = 1.0
            if s_ok < 1.0 or not ok_now:
                flags.append("fence")
            v[:2] = vxy * s_ok
        # --- vertical band
        vz0 = v[2]
        if v[2] > 0:
            v[2] = min(v[2], max(0.0, (f.max_alt - 0.1 - z) / T))
        elif v[2] < 0:
            v[2] = max(v[2], -max(0.0, (z - f.min_alt) / T))
        if abs(v[2] - vz0) > 1e-9:
            flags.append("altitude")
        self.prev = v.copy()
        return Result(v, tuple(flags))
