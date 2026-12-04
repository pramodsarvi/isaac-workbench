"""Scan route planner: shelves -> photo stations (lawnmower per face, one row per level, camera facing the face) ->
ordered tour -> split over N drones and battery-sized sorties, with time / battery estimates and a validator.

Photo spacing: a code of side q is "covered" by a photo if the whole code (plus `edge_margin`) lies in the frame. At
standoff d the frame is 2*d*tan(hfov/2) wide, so a code is wholly inside for stations within
u = d*tan(hfov/2) - q/2 - edge_margin of it. Stations from s=0 to s=L spaced <= 2u / views_per_code therefore put
every code on the row inside >= views_per_code photos (`coverage()` checks this with the real projection).

Transit between faces: A* on a 2D grid (shelves and no-fly zones inflated by drone radius + clearance, geofence
shrunk by its margin), line-of-sight shortcut, flown at the current altitude; altitude changes happen only at photo
stations, which are in free space by construction (and validated).
"""
import heapq
import math
from dataclasses import dataclass, field

import numpy as np

from .camera import Camera, qr_modules


@dataclass
class Action:
    kind: str                          # takeoff | goto | photo | land
    pos: np.ndarray = None             # target (3,)
    yaw: float = 0.0
    duration: float = 0.0              # planned seconds (go_to duration; photo = settle + capture)
    face: str = None
    level: int = None
    s: float = None

    def as_dict(self):
        return {"kind": self.kind, "pos": None if self.pos is None else [round(float(v), 3) for v in self.pos],
                "yaw": round(self.yaw, 3), "duration": round(self.duration, 2), "face": self.face, "level": self.level}


@dataclass
class Row:
    face: object
    level: int                         # 1-based
    z: float
    stations: list                     # [(s, xyz)]

    @property
    def key(self):
        return f"{self.face.id}.L{self.level}"


@dataclass
class Sortie:
    drone: int
    actions: list
    rows: list                         # row keys scanned
    est_s: float = 0.0

    def as_dict(self):
        return {"drone": self.drone, "rows": self.rows, "est_s": round(self.est_s, 1), "n_photos":
                sum(a.kind == "photo" for a in self.actions), "actions": [a.as_dict() for a in self.actions]}


@dataclass
class Mission:
    n_drones: int
    sorties: list                      # per drone: [Sortie]
    rows: list
    unscannable: list = field(default_factory=list)   # bay ids no station can photograph
    warnings: list = field(default_factory=list)
    params: dict = field(default_factory=dict)

    @property
    def est_s(self):
        """Wall time: drones fly in parallel; a drone's sorties run back to back with a battery swap in between."""
        return max((self.drone_time(i) for i in range(self.n_drones)), default=0.0)

    def drone_time(self, i):
        s = self.sorties[i]
        return sum(x.est_s for x in s) + max(len(s) - 1, 0) * self.params.get("swap_s", 0)

    def summary(self):
        return {"n_drones": self.n_drones, "est_total_s": round(self.est_s, 1),
                "n_sorties": sum(len(s) for s in self.sorties),
                "n_photos": sum(a.kind == "photo" for ss in self.sorties for s in ss for a in s.actions),
                "per_drone": [{"drone": i, "sorties": [round(s.est_s, 1) for s in ss], "time_s": round(self.drone_time(i), 1)}
                              for i, ss in enumerate(self.sorties)],
                "unscannable": self.unscannable, "warnings": self.warnings, **self.params}


# ---------------------------------------------------------------------------------------------------------------------
class Grid:
    """Occupancy grid for transit planning. free = inside the fence and outside inflated shelves / no-fly zones."""

    def __init__(self, wh, res=0.1):
        self.wh, self.res = wh, res
        self.inflate = wh.drone_radius + wh.clearance
        lo, hi = wh.bounds.min(0), wh.bounds.max(0)
        self.lo = lo
        self.nx, self.ny = int(np.ceil((hi[0] - lo[0]) / res)) + 1, int(np.ceil((hi[1] - lo[1]) / res)) + 1
        self.free = np.zeros((self.nx, self.ny), bool)
        for i in range(self.nx):
            for j in range(self.ny):
                self.free[i, j] = self.is_free(self.xy(i, j))

    def xy(self, i, j):
        return self.lo + np.array([i, j]) * self.res

    def ij(self, xy):
        k = np.round((np.asarray(xy[:2], float) - self.lo) / self.res).astype(int)
        return int(np.clip(k[0], 0, self.nx - 1)), int(np.clip(k[1], 0, self.ny - 1))

    def is_free(self, xy, slack=0.0):
        wh = self.wh
        return (wh.inside_fence(xy[:2], wh.geofence_margin - slack) and not wh.in_shelf(xy[:2], self.inflate - slack)
                and not wh.in_no_fly(xy[:2], self.inflate - slack))

    def segment_free(self, a, b, step=0.04, slack=0.02):
        a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
        n = max(int(np.linalg.norm(b - a) / step), 1)
        return all(self.is_free(a + (b - a) * k / n, slack) for k in range(n + 1))

    def astar(self, a, b):
        """-> list of xy waypoints from a to b (excluding a), shortcut by line of sight; None if no path."""
        s, g = self.ij(a), self.ij(b)
        if not self.free[s] or not self.free[g]:
            s, g = self._nearest_free(s), self._nearest_free(g)
        nb = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        h = lambda c: math.hypot(c[0] - g[0], c[1] - g[1])
        openq, came, cost = [(h(s), s)], {s: None}, {s: 0.0}
        while openq:
            _, c = heapq.heappop(openq)
            if c == g:
                break
            for dx, dy in nb:
                n = (c[0] + dx, c[1] + dy)
                if not (0 <= n[0] < self.nx and 0 <= n[1] < self.ny) or not self.free[n]:
                    continue
                if dx and dy and not (self.free[c[0] + dx, c[1]] and self.free[c[0], c[1] + dy]):
                    continue
                nc = cost[c] + math.hypot(dx, dy)
                if nc < cost.get(n, np.inf):
                    cost[n], came[n] = nc, c
                    heapq.heappush(openq, (nc + h(n), n))
        if g not in came:
            return None
        cells, c = [], g
        while c is not None:
            cells.append(c); c = came[c]
        pts = [np.asarray(a[:2], float)] + [self.xy(*c) for c in reversed(cells[:-1])] + [np.asarray(b[:2], float)]
        out, i = [], 0                                     # line-of-sight shortcut
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self.segment_free(pts[i], pts[j]):
                j -= 1
            out.append(pts[j]); i = j
        return out

    def _nearest_free(self, c):
        idx = np.argwhere(self.free)
        k = np.argmin(((idx - np.array(c)) ** 2).sum(1))
        return tuple(idx[k])


# ---------------------------------------------------------------------------------------------------------------------
class Planner:
    def __init__(self, wh, camera=None, grid=None):
        self.wh, self.sc, self.bat = wh, wh.scan, wh.battery
        self.cam = camera or Camera(**wh.camera)
        self.grid = grid or Grid(wh)
        self.q = wh.label_cfg["qr_size"]
        self.d = float(self.sc["standoff"])
        hw, _ = self.cam.half_footprint(self.d)
        self.u = hw - self.q / 2 - self.sc["edge_margin"]        # code wholly visible within +-u of a station
        if self.u <= 0:
            raise ValueError(f"standoff {self.d} m too close: a {self.q} m code does not fit in the frame")
        self.step = 2 * self.u / self.sc["views_per_code"]
        self.warnings = []
        payloads = [l.payload for l in wh.labels] or ["SKU:example item#1"]
        self.modules = max(qr_modules(p) for p in payloads)
        dmax = self.cam.max_standoff(self.q, self.modules, self.sc["min_px_per_module"])
        if self.d > dmax:
            self.warnings.append(f"standoff {self.d:.2f} m > {dmax:.2f} m max for {self.q*100:.0f} cm codes "
                                 f"({self.modules} modules) at {self.cam.W} px / {np.degrees(self.cam.hfov):.0f} deg: "
                                 f"QR decoding will be unreliable; move closer or print bigger codes")

    # --- stations ---------------------------------------------------------------------------------------------------
    def rows(self):
        wh, dz = self.wh, self.wh.label_cfg["label_dz"]
        rows, unscannable = [], []
        for f in wh.faces:
            for lv, zb in enumerate(f.levels, 1):
                z = zb + dz
                bays = [f.bay_id(b, lv) for b in range(1, f.bays + 1)]
                if not (wh.min_alt <= z <= wh.max_alt):
                    unscannable += bays
                    self.warnings.append(f"{f.id} level {lv}: labels at z={z:.2f} m outside altitude limits "
                                         f"[{wh.min_alt}, {wh.max_alt}] - not scanned")
                    continue
                n = int(np.ceil(f.length / self.step)) + 1
                st = []
                for s in np.linspace(0.0, f.length, n):
                    p = f.point(s, z, off=self.d)
                    if self.grid.is_free(p, slack=0.05):
                        st.append((float(s), p))
                    else:
                        self.warnings.append(f"{f.id} L{lv} station s={s:.2f} blocked (fence/no-fly/shelf) - dropped")
                if st:
                    rows.append(Row(f, lv, z, st))
                else:
                    unscannable += bays
        return rows, unscannable

    # --- coverage check (uses the real projection) -------------------------------------------------------------------
    def coverage(self, rows, sample=0.05, px_margin=2):
        """-> {bay id: min number of photos that contain a whole code, over code positions sampled along the bay}."""
        out = {}
        for r in rows:
            f, bw = r.face, r.face.length / r.face.bays
            for b in range(1, f.bays + 1):
                worst = np.inf
                for lx in np.arange((b - 1) * bw + self.q / 2, b * bw - self.q / 2 + 1e-9, sample):
                    c = f.center + f.ex * (lx - f.length / 2) + np.array([0, 0, r.z])
                    corners = np.array([c + f.right * dx * self.q / 2 + np.array([0, 0, dy * self.q / 2])
                                        for dx in (-1, 1) for dy in (-1, 1)])
                    k = 0
                    for _, p in r.stations:
                        uv, z = self.cam.project(corners, p, f.yaw)
                        if np.all(z > 0) and np.all((uv >= px_margin) & (uv <= [self.cam.W - 1 - px_margin, self.cam.H - 1 - px_margin])):
                            k += 1
                    worst = min(worst, k)
                out[f.bay_id(b, r.level)] = int(worst)
        return out

    # --- timing ---------------------------------------------------------------------------------------------------
    def leg_time(self, a, b, yaw_a, yaw_b, v):
        a, b = np.asarray(a, float), np.asarray(b, float)
        dyaw = abs((yaw_b - yaw_a + np.pi) % (2 * np.pi) - np.pi)
        return max(np.linalg.norm(b[:2] - a[:2]) / v, abs(b[2] - a[2]) / self.sc["v_z"],
                   dyaw / self.sc["yaw_rate"], 0.3) + 0.2

    def photo_time(self):
        return self.sc["settle_s"] + 0.2

    def transit(self, a, b, yaw_a, yaw_b):
        """Actions from a (3,) to b (3,): A* in xy at a's altitude, last leg changes altitude and yaw."""
        path = self.grid.astar(a, b)
        if path is None:
            raise RuntimeError(f"no transit path from {np.round(a, 2)} to {np.round(b, 2)}")
        acts, cur, yaw = [], np.asarray(a, float), yaw_a
        for k, xy in enumerate(path):
            last = k == len(path) - 1
            p = np.r_[xy, b[2] if last else cur[2]]
            y = yaw_b if last else yaw
            if np.linalg.norm(p - cur) < 1e-6 and abs(y - yaw) < 1e-6:
                continue
            acts.append(Action("goto", p, y, self.leg_time(cur, p, yaw, y, self.sc["v_transit"])))
            cur, yaw = p, y
        return acts

    def row_actions(self, row, reverse, start, yaw0):
        st = row.stations[::-1] if reverse else row.stations
        acts = self.transit(start, st[0][1], yaw0, row.face.yaw) if np.linalg.norm(np.asarray(start) - st[0][1]) > 1e-6 else []
        cur = st[0][1]
        for k, (s, p) in enumerate(st):
            if k:
                acts.append(Action("goto", p, row.face.yaw, self.leg_time(cur, p, row.face.yaw, row.face.yaw, self.sc["v_scan"])))
            acts.append(Action("photo", p, row.face.yaw, self.photo_time(), row.face.id, row.level, s))
            cur = p
        return acts, cur

    @staticmethod
    def t(actions):
        return sum(a.duration for a in actions)

    # --- tour, split, sorties -----------------------------------------------------------------------------------------
    def tour(self, rows, start):
        """Order faces nearest-neighbour from `start`; within a face rows boustrophedon (lowest level first), entering
        the face at its nearer end. -> [(row, reverse)]."""
        by_face = {}
        for r in rows:
            by_face.setdefault(r.face.id, []).append(r)
        out, cur, left = [], np.asarray(start, float), dict(by_face)
        while left:
            def entry(fid):
                rs = left[fid]
                a, b = rs[0].stations[0][1], rs[0].stations[-1][1]
                da, db = np.linalg.norm(a[:2] - cur[:2]), np.linalg.norm(b[:2] - cur[:2])
                return min(da, db), da > db
            fid = min(left, key=lambda k: entry(k)[0])
            rev = entry(fid)[1]
            for r in sorted(left.pop(fid), key=lambda r: r.level):
                out.append((r, rev))
                cur = (r.stations[0] if rev else r.stations[-1])[1]
                rev = not rev
        return out

    def plan(self, n_drones=1, spots=None):
        wh, bat = self.wh, self.bat
        spots = np.asarray(spots if spots is not None else wh.pad[:n_drones], float)
        if len(spots) < n_drones:
            raise ValueError(f"{n_drones} drones but only {len(spots)} pad spots in the map")
        rows, unscannable = self.rows()
        budget = bat["flight_time_s"] * (1 - bat["reserve_frac"])
        tz = self.sc["takeoff_z"]
        tour = self.tour(rows, np.r_[spots.mean(0), tz])
        # 1) contiguous chunks of the tour, balanced by scan work (rows' own photo + station legs)
        work = []
        for r, rev in tour:
            acts, _ = self.row_actions(r, rev, (r.stations[-1] if rev else r.stations[0])[1], r.face.yaw)
            work.append(self.t(acts))
        chunks, total, acc, k = [[] for _ in range(n_drones)], sum(work), 0.0, 0
        for (r, rev), w in zip(tour, work):
            if k < n_drones - 1 and acc + w / 2 > total * (k + 1) / n_drones and chunks[k]:
                k += 1
            chunks[k].append((r, rev)); acc += w
        # 2) each chunk -> battery-sized sorties from the drone's own pad spot
        sorties = []
        for i in range(n_drones):
            home = np.r_[spots[i], 0.0]
            out, todo = [], list(chunks[i])
            while todo:
                acts = [Action("takeoff", np.r_[spots[i], tz], 0.0, tz / self.sc["v_z"] + 1.0)]
                cur, yaw, done_rows = acts[0].pos, 0.0, []
                while todo:
                    r, rev = todo[0]
                    ra, end = self.row_actions(r, rev, cur, yaw)
                    back = self.transit(end, np.r_[spots[i], tz], r.face.yaw, r.face.yaw)
                    land_t = tz / self.sc["v_z"] + 1.0
                    if self.t(acts) + self.t(ra) + self.t(back) + land_t > budget:
                        if done_rows:
                            break
                        # a single row does not fit a pack: split its stations in half and retry
                        if len(r.stations) < 2:
                            raise RuntimeError(f"row {r.key} cannot be scanned within one battery")
                        h = len(r.stations) // 2
                        todo[0:1] = [(Row(r.face, r.level, r.z, r.stations[:h]), rev), (Row(r.face, r.level, r.z, r.stations[h:]), rev)]
                        self.warnings.append(f"row {r.key} split across sorties (battery)")
                        continue
                    acts += ra; cur, yaw = end, r.face.yaw; done_rows.append(r.key); todo.pop(0)
                acts += self.transit(cur, np.r_[spots[i], tz], yaw, yaw)
                acts.append(Action("land", home, acts[-1].yaw, tz / self.sc["v_z"] + 1.0))
                out.append(Sortie(i, acts, done_rows, self.t(acts)))
            sorties.append(out)
        params = {"standoff": self.d, "photo_step": round(self.step, 3), "qr_size": self.q, "qr_modules": self.modules,
                  "px_per_module": round(self.cam.px_per_m(self.d) * self.q / self.modules, 2),
                  "camera": f"{self.cam.W}x{self.cam.H} hfov {np.degrees(self.cam.hfov):.0f}",
                  "battery_budget_s": round(budget, 1), "swap_s": bat["swap_s"]}
        return Mission(n_drones, sorties, rows, sorted(set(unscannable)), list(dict.fromkeys(self.warnings)), params)


def validate(wh, mission, grid=None):
    """Check every straight leg of every sortie: inside the fence, outside inflated shelves / no-fly zones, within
    altitude limits (takeoff / land legs vertical over the pad). -> list of violation strings (empty = ok)."""
    grid = grid or Grid(wh)
    bad = []
    for ss in mission.sorties:
        for s in ss:
            cur = None
            for a in s.actions:
                if a.kind == "takeoff":
                    cur = a.pos; continue
                if a.kind == "land":
                    if np.linalg.norm(a.pos[:2] - cur[:2]) > 1e-6:
                        bad.append(f"drone {s.drone}: lands away from its spot"); 
                    continue
                if not (wh.min_alt - 1e-6 <= a.pos[2] <= wh.max_alt + 1e-6):
                    bad.append(f"drone {s.drone}: altitude {a.pos[2]:.2f} at {np.round(a.pos, 2)}")
                if not grid.segment_free(cur, a.pos):
                    bad.append(f"drone {s.drone}: leg {np.round(cur, 2)} -> {np.round(a.pos, 2)} not free")
                cur = a.pos
    return bad


def resume_sortie(planner, drone, spot, photos, start_yaw=0.0):
    """New sortie from pad spot `spot` (2,) over the remaining photo actions (e.g. after a low-battery return).
    Splits again if it does not fit one pack (returns a list of Sorties)."""
    tz, budget = planner.sc["takeoff_z"], planner.bat["flight_time_s"] * (1 - planner.bat["reserve_frac"])
    out, todo = [], list(photos)
    while todo:
        acts = [Action("takeoff", np.r_[spot, tz], start_yaw, tz / planner.sc["v_z"] + 1.0)]
        cur, yaw = acts[0].pos, start_yaw
        while todo:
            ph = todo[0]
            leg = planner.transit(cur, ph.pos, yaw, ph.yaw) if np.linalg.norm(cur - ph.pos) > 1e-6 else []
            back = planner.transit(ph.pos, np.r_[spot, tz], ph.yaw, ph.yaw)
            if planner.t(acts) + planner.t(leg) + ph.duration + planner.t(back) + tz / planner.sc["v_z"] + 1 > budget and len(acts) > 1:
                break
            acts += leg + [ph]; cur, yaw = ph.pos, ph.yaw; todo.pop(0)
        acts += planner.transit(cur, np.r_[spot, tz], yaw, yaw)
        acts.append(Action("land", np.r_[spot, 0.0], yaw, tz / planner.sc["v_z"] + 1.0))
        out.append(Sortie(drone, acts, sorted({f"{p.face}.L{p.level}" for p in photos}), planner.t(acts)))
    return out
