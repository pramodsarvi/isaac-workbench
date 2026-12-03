"""Executor on MockRobot + MockWorld (expert and a fake VLA server), outcomes, run logs, app queue and web UI."""
import base64
import json
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from desk_sorter.app import tasks as T
from desk_sorter.app.executor import Executor
from desk_sorter.app.policy import VLAClient, expert_to_bin
from desk_sorter.app.runlog import RunLog
from desk_sorter.app.service import SorterApp
from desk_sorter.app.tasks import Cell, PickTask
from desk_sorter.app.web import serve
from desk_sorter.app.world import FixedWorld, MockWorld
from desk_sorter.robot import MockRobot, SafeRobot
from roarm import objects as O

CAT, HELD = O.load_catalog()
CELL = Cell.load()
LAYOUT = {"lemon": ((0.20, 0.0), O.yaw_quat(0.0)), "marker": ((0.17, -0.12), O.yaw_quat(0.0)),
          "red cube": ((0.19, 0.12), O.yaw_quat(0.3))}


def setup(slip=(), policy="expert", vla=None, log=None):
    world = MockWorld(CAT, CELL, LAYOUT, slip=slip)
    robot = SafeRobot(MockRobot(), CELL.safety)
    ex = Executor(robot, world, CELL, CAT, policy=policy, vla=vla, log=log, pace=False)
    return world, robot, ex


def test_cell_bins_reachable_and_clear_of_objects():
    assert CELL.validate() == []
    assert CELL.bins[1].vla and np.allclose(CELL.bins[1].center, O.TRAY_CENTER)


@pytest.mark.parametrize("obj, b", [("lemon", 2), ("marker", 3), ("red cube", 1)])
def test_happy_path(obj, b, tmp_path):
    log = RunLog("test", directory=str(tmp_path))
    world, robot, ex = setup(log=log)
    r = ex.run_task(PickTask(obj, b))
    assert r["outcome"] == T.SUCCESS and r["attempts"] == 1 and r["policy"] == "expert", r
    assert world.where(obj) == b
    assert all(world.where(n) == "table" for n in LAYOUT if n != obj)
    ev = [e["event"] for e in log.read()]
    assert ev[0] == "run_start" and "pick_start" in ev and ev[-1] == "pick_result"
    assert not robot.violations


def test_retry_once_then_success():
    world, robot, ex = setup(slip={"lemon"})
    r = ex.run_task(PickTask("lemon", 2))
    assert r["outcome"] == T.SUCCESS and r["attempts"] == 2


def test_fails_after_retry():
    world, robot, ex = setup()
    world.slip = {"lemon"}

    def update(q, orig=world.update):     # every grasp slips
        world.slip.add("lemon")
        orig(q)
    world.update = update
    r = ex.run_task(PickTask("lemon", 2))
    assert r["outcome"] == T.FAILED and r["attempts"] == 2


def test_cant_find():
    world, robot, ex = setup()
    world.hidden.add("marker")
    r = ex.run_task(PickTask("marker", 2))
    assert r["outcome"] == T.NOT_FOUND and "can't find the marker" in r["detail"] and r["attempts"] == 0
    r = ex.run_task(PickTask("banana", 2))          # in the catalog, not on the table
    assert r["outcome"] == T.NOT_FOUND


def test_wrong_object():
    # the lemon sits where the marker should be grasped: the claw closes on the wrong thing
    world, robot, ex = setup()
    world.pose["marker"][0][:2] = [0.30, -0.2]      # marker reported here ...
    real_locate = world.locate
    world.locate = lambda n: (np.r_[0.20, 0.0, world.pose["marker"][0][2]], O.yaw_quat(0.0)) if n == "marker" \
        else real_locate(n)                          # ... but "perceived" on top of the lemon
    r = ex.run_task(PickTask("marker", 2))
    assert r["outcome"] == T.WRONG_OBJECT and "lemon" in r["detail"]


def test_estop_mid_pick():
    world, robot, ex = setup()
    n = {"k": 0}
    orig = robot.inner._send

    def send(q, speed):
        n["k"] += 1
        if n["k"] == 30:
            robot.estop("test")
        orig(q, speed)
    robot.inner._send = send
    r = ex.run_task(PickTask("lemon", 2))
    assert r["outcome"] == T.ESTOPPED
    assert ex.run_task(PickTask("marker", 2))["outcome"] == T.ESTOPPED
    assert world.where("lemon") != 2


def test_fixed_world_is_unverified():
    world = FixedWorld(CAT, CELL)
    robot = SafeRobot(MockRobot(), CELL.safety)
    ex = Executor(robot, world, CELL, CAT, pace=False)
    r = ex.run_task(PickTask("lemon", 2))
    assert r["outcome"] == T.UNVERIFIED
    assert ex.run_task(PickTask("lemon", 2))["outcome"] == T.NOT_FOUND   # already picked
    assert ex.run_task(PickTask("banana", 2))["outcome"] == T.NOT_FOUND  # not on a marked spot


class FakePolicy:
    """Speaks 02's vla_server protocol; 'the model' is the expert replayed from the first /act state."""

    def __init__(self, world, target):
        self.world, self.target, self.traj, self.i, self.tasks = world, target, None, 0, []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                if self.path == "/reset":
                    outer.traj, outer.i = None, 0
                    body = {"ok": True}
                else:
                    assert base64.b64decode(req["scene"])[:4] == b"\x89PNG" and len(req["state"]) == 4
                    outer.tasks.append(req["task"])
                    if outer.traj is None:
                        pose = outer.world.locate(outer.target)
                        outer.traj = list(expert_to_bin(np.array(req["state"]), CAT[outer.target], *pose,
                                                        CELL.bins[1], rng=np.random.default_rng(0)))
                    a = outer.traj[min(outer.i, len(outer.traj) - 1)]
                    outer.i += 1
                    body = {"action": [float(v) for v in a], "ms": 1.0}
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"


def test_vla_policy_server_tray_and_fallback():
    world = MockWorld(CAT, CELL, LAYOUT)
    fake = FakePolicy(world, "lemon")
    robot = SafeRobot(MockRobot(), CELL.safety)
    ex = Executor(robot, world, CELL, CAT, policy="vla", vla=VLAClient(fake.url), pace=False)
    r = ex.run_task(PickTask("lemon", 1))
    assert r["outcome"] == T.SUCCESS and r["policy"] == "vla", r
    assert fake.tasks[0] == "pick up the lemon and put it in the tray"     # 02's training wording
    assert fake.i < ex.vla_max_steps                                      # stopped once the lemon was in
    n = len(fake.tasks)
    r = ex.run_task(PickTask("marker", 2))                                # bin 2: not in VLA training data
    assert r["outcome"] == T.SUCCESS and r["policy"] == "expert" and "expert used" in r["detail"]
    assert len(fake.tasks) == n
    fake.srv.shutdown()


def _req(url, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(url + path, data, {"Content-Type": "application/json"}),
                                timeout=10) as r:
        raw = r.read()
        return json.loads(raw) if r.headers.get("Content-Type") == "application/json" else raw


def test_app_queue_and_web_ui(tmp_path):
    world = MockWorld(CAT, CELL, LAYOUT)
    robot = SafeRobot(MockRobot(), CELL.safety)
    log = RunLog("test", directory=str(tmp_path))
    ex = Executor(robot, world, CELL, CAT, log=log, pace=False)
    app = SorterApp(robot, world, CELL, CAT, ex, log)
    srv = serve(app, "127.0.0.1", 0, block=False)
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert b"E-STOP" in _req(url, "/")
        assert _req(url, "/snapshot.png")[:4] == b"\x89PNG"
        p = _req(url, "/request", {"text": "put the stapler in bin 2"})
        assert p["clarification"] and not p["tasks"]
        p = _req(url, "/request", {"text": "put the lemon in bin 2 then the marker in bin 3"})
        assert [t["object"] for t in p["tasks"]] == ["lemon", "marker"]
        assert app.wait_idle(60)
        s = _req(url, "/status")
        assert [h["outcome"] for h in s["history"]] == ["success", "success"]
        assert world.where("lemon") == 2 and world.where("marker") == 3
        p = _req(url, "/request", {"text": "clear the desk"})
        assert [t["object"] for t in p["tasks"]] == ["red cube"]
        assert app.wait_idle(60) and world.where("red cube") == CELL.default_bin
        assert _req(url, "/estop", {})["estopped"]
        p = _req(url, "/request", {"text": "put the lemon in bin 1"})
        assert "E-stop" in p["clarification"]
        assert _req(url, "/status")["estopped"]
        _req(url, "/reset_estop", {})
        assert not _req(url, "/status")["estopped"]
        events = [e["event"] for e in log.read()]
        for k in ("request", "plan", "pick_result", "estop", "estop_reset"):
            assert k in events
    finally:
        srv.shutdown()
        app.close()


def test_vla_overshoot_is_clipped_not_rejected():
    world = MockWorld(CAT, CELL, LAYOUT)
    fake = FakePolicy(world, "lemon")
    real_act = VLAClient.act

    def act(self, *a):       # the "model" squeezes the claw past closed (below the URDF limit 0.0)
        q = real_act(self, *a)
        if q[3] < 0.3:
            q[3] -= 0.05
        return q
    robot = SafeRobot(MockRobot(), CELL.safety)
    ex = Executor(robot, world, CELL, CAT, policy="vla", vla=VLAClient(fake.url), pace=False)
    ex.vla.act = act.__get__(ex.vla)
    r = ex.run_task(PickTask("lemon", 1))
    assert r["outcome"] == T.SUCCESS and not robot.violations, (r, robot.violations[:1])
    fake.srv.shutdown()


def test_errors_become_outcomes_and_queue_survives(tmp_path):
    """VLA server down -> 'error' outcome, the worker keeps serving the next request."""
    world = MockWorld(CAT, CELL, LAYOUT)
    robot = SafeRobot(MockRobot(), CELL.safety)
    log = RunLog("test", directory=str(tmp_path))
    ex = Executor(robot, world, CELL, CAT, policy="vla", vla=VLAClient("http://127.0.0.1:9", timeout=1), log=log,
                  pace=False)
    app = SorterApp(robot, world, CELL, CAT, ex, log)
    try:
        app.submit("put the lemon in the tray")          # bin 1 -> VLA -> connection refused
        assert app.wait_idle(30)
        app.submit("put the marker in bin 2")            # bin 2 -> expert
        assert app.wait_idle(30)
        h = {x["object"]: x for x in app.status()["history"]}
        assert h["lemon"]["outcome"] == T.ERROR and "URLError" in h["lemon"]["detail"]
        assert h["marker"]["outcome"] == T.SUCCESS
        assert "pick_exception" in [e["event"] for e in log.read()]
    finally:
        app.close()
