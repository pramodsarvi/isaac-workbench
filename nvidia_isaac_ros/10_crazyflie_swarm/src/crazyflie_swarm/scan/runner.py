"""Mission runner: executes a planned Mission on any backend (mock / cflib / Isaac), step by step, with the safety
layer, photo capture -> perception, and the inventory report at the end.

Per drone: sorties in order; between sorties land on its pad spot and wait `swap_s` (battery swap; mock recharges).
Takeoffs are staggered (`stagger_s`) so neighbouring pad spots do not lift at once.

Safety (checked every tick on the estimated pose):
- geofence: outside bounds shrunk by half the margin, above max_alt + 0.2, or inside a no-fly zone -> LAND ALL
  (latched abort; drones descend in place).
- low battery: below `low_frac`, or remaining flight time < 1.5 x time to fly home and land -> this drone returns to
  its pad now; its unfinished photo stations become a new sortie after the swap (re-planned, not lost).
- action timeout (duration + 10 s without reaching the target) -> this drone returns to pad, stations re-queued.
- separation: min pairwise distance tracked; below `sep_abort` (0.15 m) -> LAND ALL.
- E-STOP: motors off for every drone immediately (latched). LAND ALL: controlled descent in place (latched).
Unvisited bays are reported as not_scanned (never as missing).
"""
import time

import numpy as np

from .inventory import make_scan_report
from .perception import Aggregator
from .planner import resume_sortie


class Runner:
    def __init__(self, wh, backend, mission, planner, log=None, stagger_s=3.0, pos_tol=0.08, yaw_tol=0.15,
                 sep_abort=0.15, keep_frames=False):
        self.wh, self.b, self.m, self.pl = wh, backend, mission, planner
        self.n = mission.n_drones
        self.queue = [list(s) for s in mission.sorties]
        self.cur = [None] * self.n                  # current Sortie
        self.ai = [0] * self.n                      # action index
        self.t_act = [0.0] * self.n                 # time current action started
        self.sent = [False] * self.n
        self.phase = ["waiting"] * self.n           # waiting | flying | returning | swap | done | aborted
        self.t_swap = [0.0] * self.n
        self.start_at = [i * stagger_s for i in range(self.n)]
        self.t = 0.0
        self.agg = Aggregator(wh)
        self.done_st = set()                        # (face, level, round(s, 3))
        self.photos_total = sum(a.kind == "photo" for ss in mission.sorties for s in ss for a in s.actions)
        self.events, self.log = [], log
        self.pos_tol, self.yaw_tol, self.sep_abort = pos_tol, yaw_tol, sep_abort
        self.aborted = None                         # None | "land_all: ..." | "estop: ..."
        self.min_sep = np.inf
        self.last_frame, self.keep_frames, self.frames = None, keep_frames, []
        self.report = None
        self.trace = [[] for _ in range(self.n)]   # true positions every ~0.5 s (mock) for map + tests
        self._trace_t = -1.0

    # --- control -----------------------------------------------------------------------------------------------------
    def event(self, kind, **kw):
        e = {"t": round(self.t, 2), "event": kind, **kw}
        self.events.append(e)
        if self.log:
            self.log(e)

    def land_all(self, reason):
        if self.aborted:
            return
        self.aborted = f"land_all: {reason}"
        for i in range(self.n):
            if self.b.airborne(i):
                self.b.land(i, 4.0)
            self.phase[i] = "aborted"
        self.event("land_all", reason=reason)

    def estop(self, reason):
        self.b.stop_all()
        self.aborted = f"estop: {reason}"
        self.phase = ["aborted"] * self.n
        self.event("estop", reason=reason)

    @property
    def finished(self):
        if self.aborted:
            return all(not self.b.airborne(i) for i in range(self.n))
        return all(p == "done" for p in self.phase)

    # --- main loop ---------------------------------------------------------------------------------------------------
    def run(self, dt=0.02, max_t=3600.0, realtime=0.0, stop=None):
        """Tick until finished. realtime: 0 = as fast as possible (mock), 1 = wall clock, k = k x faster."""
        while not self.finished and self.t < max_t:
            if stop is not None and stop():
                break
            t0 = time.time()
            self.tick(dt)
            if realtime:
                time.sleep(max(0.0, dt / realtime - (time.time() - t0)))
        if not self.finished:
            self.land_all("mission time limit" if self.t >= max_t else "stopped")
            for _ in range(int(10 / dt)):
                if self.finished:
                    break
                self.tick(dt)
        for _ in range(int(5 / dt)):                    # e-stopped drones are still falling: wait for the ground
            if all(self.b.landed(i) for i in range(self.n)):
                break
            self.b.advance(dt); self.t += dt
        return self.make_report()

    def tick(self, dt):
        self.b.advance(dt)
        self.t += dt
        poses = [self.b.pose(i) for i in range(self.n)]
        if self.t - self._trace_t >= 0.5:
            self._trace_t = self.t
            for i in range(self.n):
                self.trace[i].append(np.round(self.b.true_pose(i)[0], 3).tolist())
        self._safety(poses)
        if self.aborted:
            return
        for i in range(self.n):
            self._drone(i, poses[i], dt)

    def _safety(self, poses):
        wh = self.wh
        air = [i for i in range(self.n) if self.b.airborne(i)]
        if len(air) > 1:
            P = np.array([self.b.true_pose(i)[0] for i in air])
            d = np.linalg.norm(P[:, None] - P[None], axis=-1) + np.eye(len(air)) * 1e9
            self.min_sep = min(self.min_sep, float(d.min()))
            if d.min() < self.sep_abort and not self.aborted:
                self.land_all(f"separation {d.min():.2f} m")
        if self.aborted:
            return
        for i in air:
            p, _ = poses[i]
            if p[2] < 0.15:                                 # takeoff / landing near the pad: fence does not apply
                continue
            if not wh.inside_fence(p[:2], wh.geofence_margin * 0.5) or p[2] > wh.max_alt + 0.2:
                return self.land_all(f"geofence: drone {i} at {np.round(p, 2).tolist()}")
            nf = wh.in_no_fly(p[:2])
            if nf:
                return self.land_all(f"no-fly zone {nf[0]}: drone {i}")
            if self.phase[i] == "flying":
                home = np.r_[self.b.spots[i] if hasattr(self.b, "spots") else wh.pad[i], p[2]]
                t_home = np.linalg.norm(home[:2] - p[:2]) * 1.4 / self.pl.sc["v_transit"] + p[2] / self.pl.sc["v_z"] + 3
                remaining = self.b.battery(i) * wh.battery["flight_time_s"]
                if self.b.battery(i) < wh.battery["low_frac"] or remaining < 1.5 * t_home:
                    self._return_home(i, f"low battery {self.b.battery(i):.0%}")

    def _return_home(self, i, why):
        """Replace the rest of drone i's sortie with transit home + land; re-queue its unfinished photos."""
        s = self.cur[i]
        rest = [a for a in s.actions[self.ai[i]:] if a.kind == "photo"]
        p, yaw = self.b.pose(i)
        spot = self.b.spots[i]
        try:
            home = self.pl.transit(p, np.r_[spot, max(p[2], self.wh.min_alt)], yaw, yaw)
        except RuntimeError:
            home = []
        from .planner import Action
        s.actions = s.actions[:self.ai[i]] + home + [Action("land", np.r_[spot, 0.0], yaw, 4.0)]
        self.sent[i] = False
        self.phase[i] = "returning"
        if rest:
            self.queue[i] = resume_sortie(self.pl, i, spot, rest, yaw) + self.queue[i]
        self.event("return_home", drone=i, reason=why, requeued_photos=len(rest))

    def _drone(self, i, pose, dt):
        b, ph = self.b, self.phase[i]
        if ph in ("done", "aborted"):
            return
        if ph == "swap":
            if self.t - self.t_swap[i] >= self.wh.battery["swap_s"]:
                b.recharge(i)
                ph = self.phase[i] = "waiting"
            else:
                return
        if ph == "waiting":
            if self.t < self.start_at[i]:
                return
            if not self.queue[i]:
                self.phase[i] = "done"; self.event("drone_done", drone=i); return
            self.cur[i], self.ai[i], self.sent[i] = self.queue[i].pop(0), 0, False
            self.phase[i] = "flying"
            self.event("sortie_start", drone=i, rows=self.cur[i].rows, est_s=round(self.cur[i].est_s, 1))
        s = self.cur[i]
        if self.ai[i] >= len(s.actions):
            self.phase[i] = "swap" if self.queue[i] else "done"
            self.t_swap[i] = self.t
            self.event("sortie_end", drone=i)
            if self.phase[i] == "done":
                self.event("drone_done", drone=i)
            return
        a = s.actions[self.ai[i]]
        if not self.sent[i]:
            if a.kind == "takeoff":
                b.takeoff(i, a.pos[2], a.duration)
            elif a.kind == "land":
                b.land(i, a.duration)
            else:
                b.go_to(i, a.pos, a.yaw, a.duration if a.kind == "goto" else 0.5)
            self.sent[i], self.t_act[i] = True, self.t
        el = self.t - self.t_act[i]
        p, yaw = pose
        if a.kind == "land":
            if b.landed(i):
                self.ai[i] += 1; self.sent[i] = False
            return
        near = np.linalg.norm(p - a.pos) < self.pos_tol and abs((yaw - a.yaw + np.pi) % (2 * np.pi) - np.pi) < self.yaw_tol
        if a.kind in ("takeoff", "goto"):
            if el >= a.duration * 0.9 and near:
                self.ai[i] += 1; self.sent[i] = False
            elif el > a.duration + 10 and self.phase[i] == "flying":
                self._return_home(i, f"stuck on {a.kind} to {np.round(a.pos, 2).tolist()}")
            return
        # photo: hold settle_s (pose near + slow), then capture
        if el >= self.pl.sc["settle_s"] and near and b.speed(i) < 0.15:
            img = b.capture(i)
            if img is not None:
                self.agg.add_frame(img, self.pl.cam, p, yaw, drone=i)
                self.last_frame = img
                if self.keep_frames:
                    self.frames.append((img, p, yaw))
            self.done_st.add((a.face, a.level, round(a.s, 3)))
            self.ai[i] += 1; self.sent[i] = False
        elif el > a.duration + 10 and self.phase[i] == "flying":
            self._return_home(i, "could not settle for photo")

    # --- report ------------------------------------------------------------------------------------------------------
    def scanned_bays(self):
        """A bay is scanned when every planned station of its row that can see any part of the bay was photographed."""
        out, u = [], self.pl.u + self.pl.q / 2
        for r in self.m.rows:
            f = r.face
            bw = f.length / f.bays
            for b in range(1, f.bays + 1):
                ends = [f.s_of(f.center + f.ex * ((b - 1 + k) * bw - f.length / 2)) for k in (0, 1)]
                lo, hi = min(ends) - u, max(ends) + u
                need = [round(s, 3) for s, _ in r.stations if lo <= s <= hi]
                if need and all((f.id, r.level, s) in self.done_st for s in need):
                    out.append(f.bay_id(b, r.level))
        return out

    def make_report(self):
        poses = [np.round(self.b.pose(i)[0], 2).tolist() for i in range(self.n)]
        rep = make_scan_report(self.wh, self.agg.per_bay(), self.scanned_bays(),
                               payloads={c.payload for c in self.agg.codes}, frames=self.agg.frames, poses=poses,
                               drones=self.n, extra={
                                   "mission": {"flight_s": round(self.t, 1), "est_s": round(self.m.est_s, 1),
                                               "photos": len(self.done_st), "photos_planned": self.photos_total,
                                               "aborted": self.aborted,
                                               "min_separation_m": None if not np.isfinite(self.min_sep) else round(self.min_sep, 3)},
                                   "location_mismatch": self.agg.location_check(),
                                   "events": [e for e in self.events if e["event"] in ("land_all", "estop", "return_home")]})
        if self.aborted:
            rep["partial"] = True; rep["all_ok"] = False
        self.report = rep
        return rep

    def status(self):
        drones = []
        for i in range(self.n):
            p, y = self.b.pose(i)
            s, k = self.cur[i], self.ai[i]
            a = s.actions[k] if s and k < len(s.actions) else None
            drones.append({"id": i, "pos": np.round(p, 2).tolist(), "yaw": round(float(y), 2),
                           "battery": round(self.b.battery(i), 2), "phase": self.phase[i],
                           "action": a.kind if a else None,
                           "target": None if a is None or a.pos is None else np.round(a.pos, 2).tolist(),
                           "sorties_left": len(self.queue[i])})
        return {"t": round(self.t, 1), "drones": drones, "photos": len(self.done_st), "photos_planned": self.photos_total,
                "codes": len(self.agg.codes), "aborted": self.aborted, "finished": self.finished,
                "min_separation": None if not np.isfinite(self.min_sep) else round(self.min_sep, 3)}
