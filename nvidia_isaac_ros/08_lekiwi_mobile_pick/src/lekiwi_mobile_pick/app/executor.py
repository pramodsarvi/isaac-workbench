"""Runs Tasks on a SafeLeKiwi: navigate -> look -> pick (scripted expert or VLA hook) -> return -> hand over;
inventory = navigate -> look (QR) -> report; goto = navigate.

Structure mirrors 12_desk_sorter_roarm/src/desk_sorter/app/executor.py (outcomes, retry once, progress callback,
streaming with heartbeat), re-written for a mobile base.

Fetch, step by step
 1. A* + GoToPose to the place's standoff, then a slow straight dock to the furniture (Navigator.dock).
 2. Look: front camera frame -> detector (mock: ground truth; sim/real: room.yaml layout or the VLM hook).
    Not there -> back to home, outcome not_found ("I can't find the lemon on the kitchen table").
 3. Re-dock centred on the object (RoomMap.dock_pose = scene.pregrasp_pose generalised) and pick: 07's IK expert
    (robot/arm.plan_pick) or, with policy=vla, 07's policy server (/act, arm only, 6-D) for up to vla_max_s.
 4. Gripper says empty -> look again and retry once (executor.retries).
 5. Undock, drive to deliver_to (home = the person), extend the arm, wait for "Take it" (or the timeout), open.
"""
import base64
import json
import time
import urllib.request

import numpy as np

from lekiwi_mobile_pick import omni_base as B
from lekiwi_mobile_pick.app import inventory as INV
from lekiwi_mobile_pick.app import perception as PER
from lekiwi_mobile_pick.app import tasks as T
from lekiwi_mobile_pick.app.runlog import NullLog
from lekiwi_mobile_pick.nav.navigator import Navigator
from lekiwi_mobile_pick.robot import arm as A
from lekiwi_mobile_pick.robot.base import EStopError, RobotError, stow_pose
from lekiwi_mobile_pick.robot.mock import grasp_height
from lekiwi_mobile_pick.robot.safety import SafetyViolation, with_heartbeat


class VLAClient:
    """07's policy server (src/so101_vla/policy_server.py): POST /act {front, wrist, state, task} -> {action: [6]}
    in LeRobot SO-101 units (07 contract). Arm only; a 9-D base+arm LeKiwi policy is a later stage (README)."""

    def __init__(self, url="http://127.0.0.1:8770", timeout=10.0, post=None):
        self.url, self.timeout, self._post = url.rstrip("/"), timeout, post

    def _call(self, path, body):
        if self._post:
            return self._post(path, body)
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def reset(self):
        self._call("/reset", {})

    def act(self, front, wrist, q6, task):
        import cv2

        from so101_vla import contract as C

        enc = lambda im: base64.b64encode(cv2.imencode(".png", cv2.resize(im, (C.IMG, C.IMG)))[1].tobytes()).decode()  # noqa
        r = self._call("/act", {"front": enc(front), "wrist": enc(wrist if wrist is not None else front),
                                "state": C.sim_to_lerobot(q6).tolist(), "task": task})
        return C.lerobot_to_sim(r["action"])


class Executor:
    def __init__(self, robot, room, catalog, cfg=None, detector=None, log=None, pace=None, on_progress=None,
                 mount=None, vla=None, should_stop=None):
        cfg = dict(cfg or {})
        self.robot, self.room, self.catalog, self.cfg = robot, room, catalog, cfg
        self.policy = cfg.get("policy", "expert")
        self.retries = int(cfg.get("retries", 1))
        self.pace = bool(cfg.get("pace", True)) if pace is None else pace
        self.handover_timeout = float(cfg.get("handover_timeout_s", 20))
        self.vla_max_s = float(cfg.get("vla_max_s", 20))
        self.reach, self.edge_clear = float(cfg.get("reach", 0.20)), float(cfg.get("edge_clear", 0.03))
        self.vla = vla if vla is not None else (VLAClient(cfg.get("vla_server", "http://127.0.0.1:8770"))
                                                if self.policy == "vla" else None)
        self.detector = detector or PER.LayoutDetector(room)
        self.log = log or NullLog()
        self.on_progress = on_progress or (lambda d: None)
        self.mount = mount or A.Mount()
        self.should_stop = should_stop or (lambda: False)
        self.nav = Navigator(robot, room, timeout_s=float(cfg.get("nav_timeout_s", 120)), pace=self.pace,
                             should_stop=self.should_stop)
        self.docked_at = None          # place name while at the furniture (must undock before planning)
        self.handover_ok = False       # set by the UI ("Take it")
        self.last_report = None
        self.reports = {}
        self.last_frame = None

    # ---------------- helpers ----------------
    def _progress(self, task, phase, **kw):
        d = {"id": task.id, "kind": task.kind, "place": task.place, "object": task.object, "phase": phase, **kw}
        self.on_progress(d)
        self.log.event("progress", **d)

    def _stream(self, traj):
        for q in traj:
            t0 = time.time()
            if self.should_stop():
                raise EStopError("cancelled")
            self.robot.send_arm(q)
            self.robot.step()
            self.robot.kick()
            if self.pace:
                time.sleep(max(0.0, self.robot.dt - (time.time() - t0)))

    def _hold(self, seconds):
        for _ in range(max(1, int(seconds / self.robot.dt))):
            t0 = time.time()
            self.robot.step()
            self.robot.kick()
            if self.pace:
                time.sleep(max(0.0, self.robot.dt - (time.time() - t0)))

    def _stow(self):
        q0 = self.robot.get_arm()
        target = stow_pose()
        target[5] = q0[5]
        n = max(2, int(np.ceil(np.max(np.abs(target[:5] - q0[:5])) / 0.15)))
        self._stream(A.joint_move(q0, target, n))

    def _check_nav(self, r, what):
        if r.get("status") == "estopped":
            raise EStopError("e-stop during navigation")
        if not r.ok:
            raise NavError(f"{what}: {r.get('status')} {r.get('detail', '')}".strip())

    def undock(self):
        if self.docked_at:
            self.stow_if_needed()
            p = self.room.all_places()[self.docked_at]
            self._check_nav(self.nav.dock(p.pose), f"undock from {p.name}")
            self.docked_at = None

    def stow_if_needed(self, tol=0.05):
        """Fold the arm (interpolated, gripper kept) before any base motion: after an e-stop mid-pick, on a real
        robot at start-up, or after a VLA pick the arm can be anywhere."""
        q = self.robot.get_arm()
        if np.max(np.abs(q[:5] - stow_pose()[:5])) > tol:
            self._stow()

    def navigate(self, task, place_name):
        p = self.room.all_places()[place_name]
        self.stow_if_needed()
        self.undock()
        self._progress(task, "navigating", to=place_name)
        self._check_nav(self.nav.go_to(p.pose), f"drive to {place_name}")
        return p

    def look(self, task, place, pan_deg=(0.0,)):
        """Frames from the front camera, panning the base by small yaw offsets in place. -> (frames, payloads)."""
        frames, payloads = [], set()
        here = self.robot.get_pose()
        for d in pan_deg:
            if d:
                self._check_nav(self.nav.dock(np.r_[here[:2], B.wrap(here[2] + np.radians(d))]), "pan")
            self.robot.stop_base()
            f = self.robot.get_frame("front")
            if f is not None:
                frames.append(f)
                self.robot.kick()
                payloads |= set(with_heartbeat(self.robot, PER.decode_qr, f))  # 0.3-0.6 s
            self.robot.kick()
        if pan_deg and any(pan_deg):
            self._check_nav(self.nav.dock(here), "pan back")
        if frames:
            self.last_frame = frames[len(frames) // 2]
        self._progress(task, "looking", labels=len(payloads))
        return frames, sorted(payloads)

    # ---------------- tasks ----------------
    def run_task(self, task):
        t0 = time.time()
        res = {"id": task.id, "kind": task.kind, "place": task.place, "object": task.object, "text": task.text,
               "deliver_to": task.deliver_to if task.kind == T.FETCH else None, "attempts": 0}
        try:
            with self.robot.armed():
                if task.kind == T.GOTO:
                    self.navigate(task, task.place)
                    res.update(outcome=T.SUCCESS, detail=f"at {task.place}")
                elif task.kind == T.INVENTORY:
                    res.update(self._inventory(task))
                elif task.kind == T.FETCH:
                    res.update(self._fetch(task))
                else:
                    raise ValueError(task.kind)
        except EStopError as e:
            res.update(outcome=T.ESTOPPED if "cancel" not in str(e) else T.CANCELLED, detail=str(e))
        except SafetyViolation as e:
            res.update(outcome=T.FAILED, detail=f"safety: {e}")
        except NavError as e:
            res.update(outcome=T.NAV_FAILED, detail=str(e))
        except (RobotError, ValueError) as e:
            res.update(outcome=T.ERROR, detail=f"{type(e).__name__}: {e}")
        try:
            self.robot.stop_base()
        except Exception:
            pass
        res["seconds"] = round(time.time() - t0, 1)
        res["pose"] = [round(float(v), 3) for v in self.robot.get_pose()]
        self.log.event("result", **res)
        self._progress(task, "done", **{k: v for k, v in res.items() if k not in ("id", "kind", "place", "object")})
        return res

    def _inventory(self, task):
        place = self.navigate(task, task.place)
        frames, payloads = self.look(task, place, pan_deg=(0.0, -12.0, 12.0))
        rep = INV.make_report(place.name, place.expected_stock, PER.count_skus(payloads), payloads, len(frames),
                              [round(float(v), 3) for v in self.robot.get_pose()])
        rep["change_since_last"] = INV.change_since(self.reports.get(place.name), rep)
        try:
            rep["files"] = list(INV.save(rep, self.cfg.get("reports_dir")))
        except OSError as e:
            rep["files"] = [f"not saved: {e}"]
        self.reports[place.name] = rep
        self.last_report = rep
        s = rep["summary"]
        detail = "all stock as expected" if rep["all_ok"] else \
            f"{s['missing']} missing, {s['low']} low, {s['unexpected']} unexpected, {s['over']} over"
        return {"outcome": T.SUCCESS if frames else T.FAILED, "detail": detail if frames else "no camera frame",
                "report": rep}

    def _locate(self, task, place):
        frames, _ = self.look(task, place)
        found = self.detector.detect(frames[0] if frames else None, place)
        self.robot.kick()
        return found.get(task.object)

    def _fetch(self, task):
        place = self.navigate(task, task.place)
        self._progress(task, "docking")
        self.stow_if_needed()
        self._check_nav(self.nav.dock(self.room.dock_pose(place, reach=self.reach, edge_clear=self.edge_clear)),
                        f"dock at {place.name}")
        self.docked_at = place.name
        attempts = 0
        holding = False
        while attempts <= self.retries:
            obj = self._locate(task, place)
            if obj is None:
                detail = f"I can't find the {task.object} on the {place.name}."
                self._go_home_quietly(task)
                return {"outcome": T.NOT_FOUND, "detail": detail, "attempts": attempts}
            attempts += 1
            dock = self.room.dock_pose(place, obj[:2], shoulder_x=self.mount.t[0], reach=self.reach,
                                       edge_clear=self.edge_clear)
            self._progress(task, "approaching", attempt=attempts)
            self._check_nav(self.nav.dock(dock), f"pre-grasp at {place.name}")
            self._progress(task, "picking", attempt=attempts, policy=self.policy)
            self._pick(task, obj)
            holding = self.robot.gripper_has_object()
            if holding or holding is None:
                break
            self._progress(task, "missed", attempt=attempts)
        if holding is False:
            self._go_home_quietly(task)
            return {"outcome": T.FAILED, "detail": f"could not grasp the {task.object} after {attempts} tries",
                    "attempts": attempts}
        self.undock()
        dest = self.room.all_places()[task.deliver_to]
        self.navigate(task, dest.name)
        self._progress(task, "handing over", to=dest.name)
        self._handover(task)
        note = "" if holding else " (grasp not verifiable on this backend)"
        return {"outcome": T.SUCCESS, "detail": f"delivered the {task.object} to {dest.name}{note}",
                "attempts": attempts}

    def _pick(self, task, obj):
        x, y, z_surf, yaw = obj
        grasp_world = np.array([x, y, z_surf + grasp_height(self.catalog.get(task.object))])
        pose = self.robot.get_pose()
        g_arm = self.mount.world_to_arm(grasp_world, pose)
        yaw_arm = B.wrap(yaw - pose[2] - self.mount.yaw)
        if self.policy == "vla" and self.vla is not None:
            try:
                return self._pick_vla(task)
            except (OSError, KeyError) as e:
                self.log.event("vla_unavailable", error=str(e))
        self.robot.stop_base()
        self.robot.kick()
        traj, info = with_heartbeat(self.robot, A.plan_pick, self.robot.get_arm(), g_arm, yaw_arm,
                                    fps=1.0 / self.robot.dt)   # IK: 0.1 s (laptop) to 3 s (loaded EPYC)
        self.robot.kick()
        self.log.event("pick_plan", grasp_arm=g_arm, **info)
        self._stream(traj)

    def _pick_vla(self, task):
        self.vla.reset()
        instr = f"pick up the {task.object}"
        for _ in range(int(self.vla_max_s / self.robot.dt)):
            q = self.vla.act(self.robot.get_frame("front"), self.robot.get_frame("wrist"), self.robot.get_arm(), instr)
            self._stream([q])
        self._stow()

    def _handover(self, task):
        self.robot.kick()
        extend, release, back = A.plan_handover(self.robot.get_arm(), fps=1.0 / self.robot.dt)
        self.robot.kick()
        self._stream(extend)
        self.handover_ok = False
        self._progress(task, "waiting for you to take it", timeout_s=self.handover_timeout)
        t_end = time.time() + self.handover_timeout
        while not self.handover_ok and time.time() < t_end:
            self._hold(0.2 if self.pace else self.robot.dt)
        self._stream(release)
        self._hold(0.5)
        self._stream(back)

    def _go_home_quietly(self, task):
        try:
            self.undock()
            self.navigate(task, "home")
        except NavError as e:
            self.log.event("return_failed", error=str(e))


class NavError(RuntimeError):
    pass
