"""End to end on the mock: fetch (navigate -> look -> dock -> IK pick -> return -> hand over), inventory from
rendered QR pixels, not-found, e-stop, the threaded FetchApp, the LeRobot backend against a fake client, VLA hook."""
import threading

import numpy as np
import pytest

from lekiwi_mobile_pick.app import perception as PER
from lekiwi_mobile_pick.app import tasks as T
from lekiwi_mobile_pick.app.executor import Executor, VLAClient
from lekiwi_mobile_pick.app.parser import parse
from lekiwi_mobile_pick.app.runlog import NullLog
from lekiwi_mobile_pick.app.service import FetchApp
from lekiwi_mobile_pick.robot.arm import Mount


@pytest.fixture
def ex(mock_robot, room, catalog, app_cfg, tmp_path):
    cfg = dict(app_cfg["executor"], pace=False, handover_timeout_s=0.0, reports_dir=str(tmp_path))
    return Executor(mock_robot, room, catalog, cfg, detector=PER.MockDetector(mock_robot.inner),
                    mount=Mount.from_cfg(app_cfg["robot"]["arm_mount"]))


def run(ex, text, catalog, room):
    p = parse(text, catalog, room)
    assert p.tasks, p.clarification
    return [ex.run_task(t) for t in p.tasks]


def test_fetch_lemon_end_to_end(ex, catalog, room):
    m = ex.robot.inner
    (r,) = run(ex, "bring me the lemon from the kitchen table", catalog, room)
    assert r["outcome"] == T.SUCCESS, r
    assert r["attempts"] == 1
    assert [d[0] for d in m.delivered] == ["lemon"]
    assert np.linalg.norm(m.delivered[0][1][:2] - room.home.pose[:2]) < 0.03      # handed over at home
    assert m.objects["lemon"]["place"] == "handed over" and m.held is None
    assert m.objects["banana"]["place"] == "kitchen table"                        # nothing else moved
    tr = np.array(m.trajectory)
    assert room.clearance(tr[:, :2]).min() >= room.robot_radius - 1e-6
    assert not ex.robot.violations and not ex.robot.estopped


def test_fetch_to_another_place_and_two_objects(ex, catalog, room):
    m = ex.robot.inner
    rs = run(ex, "take the banana to shelf B, and bring me the marker", catalog, room)
    assert [r["outcome"] for r in rs] == [T.SUCCESS, T.SUCCESS], rs
    assert [d[0] for d in m.delivered] == ["banana", "marker"]
    assert np.linalg.norm(m.delivered[0][1][:2] - room.places["shelf B"].pose[:2]) < 0.03


def test_not_found(ex, catalog, room):
    m = ex.robot.inner
    m.objects["lemon"]["place"] = "fridge"      # someone took it
    (r,) = run(ex, "bring me the lemon from the kitchen table", catalog, room)
    assert r["outcome"] == T.NOT_FOUND and "can't find the lemon" in r["detail"]
    assert np.linalg.norm(m.true_pose[:2] - room.home.pose[:2]) < 0.03          # came back
    assert not m.delivered


def test_missed_grasp_retries_then_fails(ex, catalog, room, monkeypatch):
    from lekiwi_mobile_pick.robot import mock as M

    monkeypatch.setattr(M, "GRASP_RADIUS", 0.0)       # the jaws close on air
    (r,) = run(ex, "bring me the lemon from the kitchen table", catalog, room)
    assert r["outcome"] == T.FAILED and r["attempts"] == 2
    assert ex.robot.inner.objects["lemon"]["place"] == "kitchen table"
    assert np.linalg.norm(ex.robot.inner.true_pose[:2] - room.home.pose[:2]) < 0.03


def test_inventory_from_qr_pixels(ex, catalog, room, tmp_path):
    (r,) = run(ex, "check shelf A", catalog, room)
    assert r["outcome"] == T.SUCCESS, r
    rep = r["report"]
    st = {x["sku"]: (x["expected"], x["seen"], x["status"]) for x in rep["rows"]}
    assert st == {"AA batteries": (3, 2, "low"), "M3 screws": (2, 2, "ok"), "pipette tips": (1, 0, "missing"),
                  "zip ties": (0, 1, "unexpected")}
    assert rep["frames"] == 3 and len(rep["labels"]) == 5
    assert all(f.startswith(str(tmp_path)) for f in rep["files"])
    # restock, check again: diff vs the previous report
    ex.robot.inner.stock["shelf A"] = ["AA batteries#1", "AA batteries#2", "AA batteries#3", "M3 screws#1",
                                       "M3 screws#2", "pipette tips#1"]
    (r2,) = run(ex, "check shelf A", catalog, room)
    assert r2["report"]["all_ok"]
    assert r2["report"]["change_since_last"] == {"AA batteries": (2, 3), "pipette tips": (0, 1), "zip ties": (1, 0)}


def test_inventory_shelf_b_all_ok(ex, catalog, room):
    (r,) = run(ex, "inventory shelf B", catalog, room)
    assert r["outcome"] == T.SUCCESS and r["report"]["all_ok"], r["report"]["rows"]


def test_goto(ex, catalog, room):
    (r,) = run(ex, "go to shelf B", catalog, room)
    assert r["outcome"] == T.SUCCESS
    assert np.linalg.norm(ex.robot.inner.true_pose[:2] - room.places["shelf B"].pose[:2]) < 0.02


def test_estop_mid_fetch(ex, catalog, room):
    n = {"k": 0}
    orig = ex.robot.inner.step

    def step():
        n["k"] += 1
        if n["k"] == 120:
            ex.robot.estop("test")
        orig()

    ex.robot.inner.step = step
    (r,) = run(ex, "bring me the lemon from the kitchen table", catalog, room)
    assert r["outcome"] == T.ESTOPPED
    assert np.allclose(ex.robot.inner.get_twist(), 0)


def test_app_threaded_queue(mock_robot, room, catalog, ex):
    app = FetchApp(mock_robot, room, catalog, ex, NullLog(), threaded=True)
    try:
        assert app.submit("bring me the stapler")["clarification"]
        p = app.submit("check shelf A then bring me the lemon from the kitchen table")
        assert len(p["tasks"]) == 2
        assert app.wait_idle(60)
        outs = [h["outcome"] for h in reversed(app.history)]
        assert outs == [T.SUCCESS, T.SUCCESS], list(app.history)
        s = app.status()
        assert s["last_report"]["place"] == "shelf A" and not s["estopped"] and s["queue"] == []
        assert app.map_json()["places"]["shelf A"]["kind"] == "shelf"
        app.estop()
        assert app.submit("go to shelf B")["clarification"].startswith("E-stop is latched")
        app.reset_estop()
        assert app.i_am_home()
    finally:
        app.close()


def test_vla_hook_used_when_selected(mock_robot, room, catalog, app_cfg):
    calls = []

    def post(path, body):
        calls.append(path)
        if path == "/act":
            assert set(body) == {"front", "wrist", "state", "task"} and len(body["state"]) == 6
            return {"action": body["state"]}           # hold still
        return {"ok": True}

    cfg = dict(app_cfg["executor"], pace=False, handover_timeout_s=0.0, policy="vla", vla_max_s=0.5)
    ex = Executor(mock_robot, room, catalog, cfg, detector=PER.MockDetector(mock_robot.inner),
                  vla=VLAClient(post=post))
    (r,) = [ex.run_task(t) for t in parse("bring me the lemon from the kitchen table", catalog, room).tasks]
    assert calls[0] == "/reset" and calls.count("/act") >= 5
    assert r["outcome"] == T.FAILED          # a policy that does nothing does not grasp: retried, then failed


# ---------------------------------------------------------------- real backend against a fake LeKiwiClient
class FakeClient:
    """Speaks the lerobot (main @ 56d1c5b) LeKiwiClient dict API (keys/units from lekiwi_client.py) with an ideal base."""

    def __init__(self):
        self.sent = []
        self.state = {"arm_shoulder_pan.pos": 0.0, "arm_shoulder_lift.pos": -90.0, "arm_elbow_flex.pos": 85.0,
                      "arm_wrist_flex.pos": 50.0, "arm_wrist_roll.pos": 0.0, "arm_gripper.pos": 0.0,
                      "x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0}

    def get_observation(self):
        return dict(self.state, front=np.zeros((480, 640, 3), np.uint8))

    def send_action(self, a):
        self.sent.append(dict(a))
        for k in ("x.vel", "y.vel", "theta.vel"):
            self.state[k] = a[k]
        return a

    def disconnect(self):
        pass


def test_lerobot_backend_units_and_keys(app_cfg):
    from lekiwi_mobile_pick.robot.lerobot_real import ARM_KEYS, LeKiwiLeRobot, Units

    u = Units()
    q = np.array([0.1, -0.5, 0.7, 1.0, -0.2, 0.5])
    assert np.allclose(u.from_lerobot(u.to_lerobot(q)), q)
    c = FakeClient()
    r = LeKiwiLeRobot(app_cfg["lerobot"], control_hz=50, client=c)
    r.dt = 0.0                                   # no sleeping in the test
    r.send_base([0.1, 0.0, np.radians(30)])
    a = c.sent[-1]
    assert set(a) == set(ARM_KEYS) | {"x.vel", "y.vel", "theta.vel"}
    assert np.isclose(a["theta.vel"], 30.0) and np.isclose(a["x.vel"], 0.1)   # deg/s on the wire
    r._t_last -= 0.5
    r.step()                                     # integrates the measured twist into odometry
    assert r.get_pose()[0] > 0.04 and r.get_pose()[2] > 0.2
    assert r.get_frame("front").shape == (480, 640, 3)
    r.estop()
    assert c.sent[-1]["x.vel"] == 0 and c.sent[-1]["theta.vel"] == 0


def test_real_clock_watchdog_never_fires_during_tasks(room, catalog, app_cfg):
    """Wall-clock watchdog thread live with a tight 0.35 s deadline: slow steps (QR decoding, IK, A*) must run inside
    a bounded computing() hold (safety.with_heartbeat) and everything else must kick often, else a real run would
    e-stop itself mid-pick. (Before 2026-12-05 kicks went between calls; on a loaded shared box one IK solve alone
    took > 1 s.)"""
    import contextlib
    import time

    from lekiwi_mobile_pick.robot import make_robot

    cfg = dict(app_cfg, safety=dict(app_cfg["safety"], watchdog_s=0.35))
    r = make_robot("mock", room, cfg, catalog=catalog)
    gaps, last, held = [], [time.time()], [False]
    kick, computing = r.kick, r.computing

    def timed_kick():
        now = time.time()
        if not held[0]:                     # the gap that ends a computing() hold is covered by the hold
            gaps.append(now - last[0])
        held[0] = False
        last[0] = now
        kick()

    @contextlib.contextmanager
    def timed_computing(max_s):
        with computing(max_s):
            held[0] = True
            yield r

    r.kick, r.computing = timed_kick, timed_computing
    try:
        ex = Executor(r, room, catalog, dict(app_cfg["executor"], pace=False, handover_timeout_s=0.0),
                      detector=PER.MockDetector(r.inner))
        outs = [ex.run_task(t)["outcome"] for t in
                parse("check shelf A then bring me the lemon from the kitchen table", catalog, room).tasks]
        assert outs == [T.SUCCESS, T.SUCCESS], (outs, r.estop_reason, max(gaps))
        assert not r.estopped and max(gaps) < 0.35
    finally:
        r.close()


def test_arm_stowed_before_driving(ex, catalog, room):
    from lekiwi_mobile_pick.robot.base import stow_pose

    m = ex.robot.inner
    m.q = np.array([0.4, 0.3, -0.2, 0.5, 0.0, 0.3])          # e.g. left out after an e-stop mid-pick
    moved_with_arm_out = []
    orig = m.step

    def step():
        if np.linalg.norm(m.get_twist()) > 0 and np.max(np.abs(m.q[:5] - stow_pose()[:5])) > 0.05:
            moved_with_arm_out.append(m.true_pose.copy())
        orig()

    m.step = step
    (r,) = run(ex, "go to shelf B", catalog, room)
    assert r["outcome"] == T.SUCCESS and not moved_with_arm_out
