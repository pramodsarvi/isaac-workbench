"""Phase B kitting & QC (CPU): kits.yaml, tray slots, kit planner, slot ROI, QC on synthetic renders, mock
end-to-end build + QC through SorterApp, web endpoints, kit trial bookkeeping."""
import json
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from desk_sorter import stats
from desk_sorter.app import kitting, qc
from desk_sorter.app import tasks as T
from desk_sorter.app.executor import Executor
from desk_sorter.app.runlog import NullLog, RunLog
from desk_sorter.app.service import SorterApp
from desk_sorter.app.tasks import Cell
from desk_sorter.app.world import MockWorld
from desk_sorter.robot import MockRobot, SafeRobot
from roarm import kinematics as K
from roarm import objects as O

CAT, _ = O.load_catalog()
CELL = Cell.load()
BOOK = kitting.KitBook.load(CELL, CAT)
TRAY = BOOK.tray
KIT_A = BOOK.kits["repair kit A"]
DEMO = {n: (v["pos"], O.yaw_quat(v["yaw"])) for n, v in BOOK.demo_layout.items()}


# ---------------- config ----------------
def test_tray_slots_registered_reachable_and_numbered():
    assert CELL.validate() == []
    assert TRAY.n_slots == 4 and sorted(b for b in CELL.bins if b > 40) == [41, 42, 43, 44]
    rects = {k: c for k, c, _ in TRAY.slot_rects()}
    assert rects[1][0] < rects[3][0] and rects[1][1] > rects[2][1]     # 1 near-left, 2 near-right, 3 far-left
    for k, c, sz in TRAY.slot_rects():
        assert CELL.bin_of(c) == TRAY.slot_bin(k) and CELL.tray_slot(TRAY.slot_bin(k)) == (TRAY, k)
        _, err = K.ik_grasp(np.array([*c, TRAY.drop_z]), gripper=K.GRIPPER_CLOSED)
        assert err < 0.005
    assert CELL.tray_slot(2) == (None, None)
    with pytest.raises(ValueError):
        TRAY.slot_bin(5)


def test_kits_yaml_loads_and_validates():
    assert BOOK.default == "repair kit A" and BOOK.reject_bin == 3
    assert KIT_A.slots == {1: "red cube", 2: "blue cube", 3: "green can", 4: "lemon"}
    assert BOOK.kits["repair kit B"].bill() == {"green can": 1, "red cube": 2}
    bad = {"tray": 4, "kits": {"x": {"items": [{"object": "lemon", "qty": 2, "slot": 1}]}}}
    with pytest.raises(ValueError, match="qty 2"):
        kitting.KitBook(bad, CELL, CAT)
    with pytest.raises(ValueError, match="slot 9"):
        kitting.KitBook({"tray": 4, "kits": {"x": {"items": [{"object": "lemon", "slot": 9}]}}}, CELL, CAT)
    with pytest.raises(ValueError, match="unknown object"):
        kitting.KitBook({"tray": 4, "kits": {"x": {"items": [{"object": "stapler", "slot": 1}]}}}, CELL, CAT)
    with pytest.raises(ValueError, match="reject_bin"):
        kitting.KitBook({"tray": 4, "reject_bin": 41, "kits": {}}, CELL, CAT)


@pytest.mark.parametrize("text, cmd, kit", [
    ("build repair kit A", "build", "repair kit A"), ("Build kit B", "build", "repair kit B"),
    ("please assemble the fruit kit", "build", "fruit kit"), ("make repair kit a.", "build", "repair kit A"),
    ("check kit", "check", None), ("check the kit", "check", None), ("inspect repair kit B", "check", "repair kit B"),
    ("qc kit a", "check", "repair kit A"), ("list kits", "list", None), ("which kits do you know", "list", None)])
def test_parse_kit_commands(text, cmd, kit):
    c = kitting.parse_command(text, BOOK)
    assert c["cmd"] == cmd and c.get("kit") == kit and not c.get("unknown")


def test_parse_kit_commands_do_not_hijack_picks():
    for t in ("put the lemon in bin 2", "clear the desk", "continue", "yes", "put the red cube in the tray"):
        assert kitting.parse_command(t, BOOK) is None
    assert kitting.parse_command("continue", BOOK, pending=True)["cmd"] == "continue"
    assert kitting.parse_command("cancel", BOOK, pending=True)["cmd"] == "cancel"
    c = kitting.parse_command("build the space kit", BOOK)
    assert c["cmd"] == "build" and c["kit"] is None and c["unknown"]


# ---------------- planner ----------------
STOCK_A = {"red cube": 1, "blue cube": 1, "green can": 1, "lemon": 1, "plum": 1}


def acts(plan):
    return [(s.action, s.object, s.slot) + ((s.source_slot,) if s.action == "relocate" else ()) for s in plan.steps]


def test_plan_clean_kit_in_slot_order():
    p = kitting.plan_kit(KIT_A, {}, STOCK_A, 4)
    assert acts(p) == [("pick", "red cube", 1), ("pick", "blue cube", 2), ("pick", "green can", 3),
                       ("pick", "lemon", 4)]
    assert not p.partial and p.already == []


def test_plan_shortage_partial_kit():
    p = kitting.plan_kit(KIT_A, {}, {**STOCK_A, "green can": 0}, 4)
    assert p.partial and p.shortages == [{"object": "green can", "slot": 3}]
    assert [a[1] for a in acts(p)] == ["red cube", "blue cube", "lemon"]
    assert "green can for slot 3" in kitting.shortage_question(p)
    # qty 2 of the same part, only one in stock
    pb = kitting.plan_kit(BOOK.kits["repair kit B"], {}, {"green can": 1, "red cube": 1}, 4)
    assert acts(pb) == [("pick", "green can", 1), ("pick", "red cube", 2)]
    assert pb.shortages == [{"object": "red cube", "slot": 3}]
    pb2 = kitting.plan_kit(BOOK.kits["repair kit B"], {}, {"green can": 1, "red cube": 2}, 4)
    assert not pb2.partial and len(pb2.steps) == 3


def test_plan_already_placed_items_are_kept():
    p = kitting.plan_kit(KIT_A, {1: ["red cube"], 4: ["lemon"]}, {"blue cube": 1, "green can": 1}, 4)
    assert p.already == [1, 4] and acts(p) == [("pick", "blue cube", 2), ("pick", "green can", 3)]
    full = kitting.plan_kit(KIT_A, {1: ["red cube"], 2: ["blue cube"], 3: ["green can"], 4: ["lemon"]}, {}, 4)
    assert full.steps == [] and not full.partial


def test_plan_rejects_wrong_and_extra_items():
    p = kitting.plan_kit(KIT_A, {2: ["plum"], 3: ["green can", "strawberry"], 4: ["unknown"]}, STOCK_A, 4)
    a = acts(p)
    assert a[:2] == [("reject", "plum", 2), ("reject", "strawberry", 3)]
    assert a[2:] == [("pick", "red cube", 1), ("pick", "blue cube", 2)]     # slot 4: unidentified thing, by hand
    assert p.already == [3] and p.blocked == [4] and p.partial and any("unrecognised" in n for n in p.notes)
    assert "cannot identify" in kitting.shortage_question(p)
    # a duplicate of the right part in its own slot is an extra
    p2 = kitting.plan_kit(KIT_A, {1: ["red cube", "red cube"]}, STOCK_A, 4)
    assert acts(p2)[0] == ("reject", "red cube", 1) and p2.already == [1]


def test_plan_relocates_misplaced_parts_and_breaks_swaps():
    # the lemon sits in slot 2 (blue cube's): move it to slot 4 (after nothing blocks), no table lemon needed
    p = kitting.plan_kit(KIT_A, {2: ["lemon"]}, {**STOCK_A, "lemon": 0}, 4)
    assert ("relocate", "lemon", 4, 2) in acts(p) and not p.partial
    assert acts(p).index(("relocate", "lemon", 4, 2)) < acts(p).index(("pick", "blue cube", 2))
    # chain: slot 4 holds the red cube (slot 1's), slot 1 holds the lemon (slot 4's) -> a swap: one reject breaks it
    p2 = kitting.plan_kit(KIT_A, {1: ["lemon"], 4: ["red cube"]}, {"blue cube": 1, "green can": 1}, 4)
    a2 = acts(p2)
    assert a2[0][0] == "reject" and any(x[0] == "relocate" for x in a2) and any("swap" in n for n in p2.notes)
    # the rejected part leaves its own slot unfilled -> shortage (no stock on the table)
    assert p2.partial and len(p2.shortages) == 1
    # chain without a cycle: unused slot content moves in
    p3 = kitting.plan_kit(BOOK.kits["fruit kit"], {4: ["plum"]}, {"lemon": 1, "strawberry": 1}, 4)
    assert acts(p3) == [("relocate", "plum", 2, 4), ("pick", "lemon", 1), ("pick", "strawberry", 3)]


def test_steps_to_tasks():
    p = kitting.plan_kit(KIT_A, {2: ["plum"], 1: ["lemon"]}, STOCK_A, 4)
    ts = kitting.steps_to_tasks(p, TRAY, BOOK.reject_bin)
    rej = [t for t in ts if t.role == "reject"][0]
    assert rej.object == "plum" and rej.bin == 3 and rej.source == 42 and rej.slot == 2
    rel = [t for t in ts if t.role == "relocate"][0]
    assert rel.object == "lemon" and rel.bin == 44 and rel.source == 41
    pk = [t for t in ts if t.role == "pick"]
    assert all(t.any_instance and t.source is None and t.kit == "repair kit A" for t in pk)
    assert [t.bin for t in pk] == [41, 42, 43]


# ---------------- slot ROI + QC on synthetic renders ----------------
def _render_setup():
    from desk_sorter.vision import detect as D
    from desk_sorter.vision import synthetic as Syn
    from desk_sorter.vision.geometry import CameraModel

    model = CameraModel.look_at(eye=(0.0, -0.02, 0.62), target=(0.03, 0.0, 0.0), image_size=(960, 960), hfov_deg=70)
    det = D.ColorDetector(model, CAT, {"colors": {"marker": "black"}})
    return model, det, Syn


def slot_xy(k, d=(0.0, 0.0)):
    return tuple(np.asarray({s: c for s, c, _ in TRAY.slot_rects()}[k]) + d)


def test_slot_roi_mapping():
    pytest.importorskip("cv2")
    model, _, _ = _render_setup()
    polys = qc.slot_polygons(model, TRAY)
    assert sorted(polys) == [1, 2, 3, 4]
    for k, c, sz in TRAY.slot_rects():
        uv = model.project(np.asarray(c)[None])[0]
        assert qc.slot_of_pixel(model, TRAY, uv) == k
        x0, y0 = polys[k].min(0)
        x1, y1 = polys[k].max(0)
        assert x0 < uv[0] < x1 and y0 < uv[1] < y1
    assert qc.slot_of_xy(TRAY, (0.20, 0.0)) is None and qc.slot_of_xy(TRAY, slot_xy(3, (0.035, -0.035))) == 3


def _qc(scene, kit=KIT_A):
    model, det, Syn = _render_setup()
    objs = {n: (np.r_[xy, O.rest_z(CAT[n])], O.yaw_quat(yaw)) for n, (xy, yaw) in scene.items()}
    img = Syn.render(model, objs, CAT, CELL, {"marker": "black"}, seed=3)
    insp = qc.Inspector(CELL, CAT, TRAY, "synthetic", lambda: (img, det.detect(img, None)), det, model)
    return insp.inspect(kit, save=False)


CORRECT = {"red cube": (slot_xy(1, (0.01, -0.005)), 0.3), "blue cube": (slot_xy(2), -0.2),
           "green can": (slot_xy(3, (-0.01, 0.01)), 0.0), "lemon": (slot_xy(4), 0.0),
           "plum": ((0.18, 0.0), 0.0)}      # distractor on the table: ignored by QC


def status(rep):
    return {r["slot"]: r["status"] for r in rep["slots"]}


def test_qc_correct_kit_passes():
    pytest.importorskip("cv2")
    rep = _qc(CORRECT)
    assert rep["verdict"] == "pass", rep["slots"]
    assert status(rep) == {1: "ok", 2: "ok", 3: "ok", 4: "ok"} and rep["_image"].shape == (960, 960, 3)


def test_qc_swapped_items_fail_both_slots():
    pytest.importorskip("cv2")
    s = dict(CORRECT, **{"red cube": (slot_xy(2), 0.0), "blue cube": (slot_xy(1), 0.0)})
    rep = _qc(s)
    assert rep["verdict"] == "fail" and status(rep) == {1: "wrong", 2: "wrong", 3: "ok", 4: "ok"}
    r1 = rep["slots"][0]
    assert r1["found"][0]["name"] == "blue cube" and "expected red cube" in r1["detail"]


def test_qc_missing_item_fails_its_slot():
    pytest.importorskip("cv2")
    s = {k: v for k, v in CORRECT.items() if k != "green can"}
    rep = _qc(s)
    assert rep["verdict"] == "fail" and status(rep) == {1: "ok", 2: "ok", 3: "missing", 4: "ok"}


def test_qc_wrong_object_and_extra_item():
    pytest.importorskip("cv2")
    s = {k: v for k, v in CORRECT.items() if k != "lemon"}
    s["plum"] = (slot_xy(4), 0.0)                          # a plum where the lemon belongs
    assert status(_qc(s))[4] == "wrong"
    s2 = dict(CORRECT, **{"orange ball": (slot_xy(2, (0.0, -0.025)), 0.0),
                          "blue cube": (slot_xy(2, (0.0, 0.02)), 0.0)})     # extra item next to the right one
    rep = _qc(s2)
    assert rep["verdict"] == "fail" and status(rep) == {1: "ok", 2: "extra", 3: "ok", 4: "ok"}
    assert "orange ball" in rep["slots"][1]["detail"]


def test_qc_unused_slot_and_uncheckable_object():
    pytest.importorskip("cv2")
    fruit = BOOK.kits["fruit kit"]                          # uses slots 1-3; slot 4 must stay empty
    s = {"lemon": (slot_xy(1), 0.0), "plum": (slot_xy(2), 0.0), "strawberry": (slot_xy(3), 0.0)}
    assert _qc(s, fruit)["verdict"] == "pass"
    rep = _qc(dict(s, **{"blue cube": (slot_xy(4), 0.0)}), fruit)
    assert rep["verdict"] == "fail" and status(rep)[4] == "unexpected"
    golf = kitting.Kit("golf", [], 4, {1: "golf ball"})     # white: invisible to the colour detector
    rep = _qc({"golf ball": (slot_xy(1), 0.0)}, golf)
    assert rep["verdict"] == "check_by_hand" and status(rep)[1] == "uncheckable"


def test_qc_judge_ground_truth_and_report_files(tmp_path):
    f = {1: [{"name": "red cube", "score": 1.0, "accepted": ["red cube"]}],
         2: [{"name": "lemon", "score": 1.0, "accepted": ["lemon"]}]}
    verdict, rows = qc.judge(KIT_A.slots, f, 4)
    assert verdict == "fail" and [r["status"] for r in rows] == ["ok", "wrong", "missing", "missing"]
    w = MockWorld(CAT, CELL, {"red cube": (slot_xy(1), O.yaw_quat(0)), "lemon": (slot_xy(4), O.yaw_quat(0))})
    insp = qc.Inspector(CELL, CAT, TRAY, "ground_truth", world=w)
    rep = insp.inspect(KIT_A, backend="mock", directory=str(tmp_path))
    assert status(rep) == {1: "ok", 2: "missing", 3: "missing", 4: "ok"}
    assert "image" not in rep
    md = open(rep["markdown"]).read()
    assert "| 2 | blue cube | missing |" in md and "FAIL" in md
    assert json.load(open(rep["json"]))["verdict"] == "fail"
    insp.inspect(KIT_A, backend="mock", directory=str(tmp_path))
    h = qc.history("repair kit A", directory=str(tmp_path))
    assert len(h) == 2 and h[0]["failed_slots"] == [2, 3]
    assert qc.report_path(rep["id"], "json", directory=str(tmp_path)) == rep["json"]
    assert qc.report_path("../etc/passwd", "json", str(tmp_path)) is None
    assert qc.report_path(rep["id"], "exe", str(tmp_path)) is None


# ---------------- mock end-to-end via the service ----------------
def make_app(layout=None, tmp_path=None, threaded=True):
    w = MockWorld(CAT, CELL, layout or DEMO)
    robot = SafeRobot(MockRobot(), CELL.safety)
    log = RunLog("test", directory=str(tmp_path)) if tmp_path else NullLog()
    ex = Executor(robot, w, CELL, CAT, log=log, pace=False)
    insp = qc.make_inspector(w, CELL, CAT, TRAY)
    return SorterApp(robot, w, CELL, CAT, ex, log, kits=BOOK, inspector=insp, threaded=threaded), w


@pytest.fixture
def kits_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(qc, "KITS_LOG", str(tmp_path / "kits"))
    return tmp_path / "kits"


def wait_job(app, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if app.wait_idle(1) and app.kit_job is not None and app.kit_job.state not in ("building", "qc"):
            return app.kit_job
    raise AssertionError(f"kit job stuck: {app.kit_job.as_dict() if app.kit_job else None}")


def test_e2e_build_repair_kit_a_then_check(kits_dir, tmp_path):
    app, w = make_app(tmp_path=tmp_path)
    try:
        r = app.submit("build repair kit A")
        assert r["clarification"] is None and [t["slot"] for t in r["tasks"]] == [1, 2, 3, 4]
        job = wait_job(app)
        assert job.state == "done" and all(s["state"] == "placed" for s in job.as_dict()["slots"])
        assert all(x["outcome"] == T.SUCCESS for x in job.results)
        assert {n: w.where(n) for n in KIT_A.slots.values()} == {"red cube": 41, "blue cube": 42, "green can": 43,
                                                                  "lemon": 44}
        assert w.where("plum") == "table"
        assert app.last_qc["verdict"] == "pass" and app.last_qc["method"] in ("synthetic", "ground_truth")
        assert app.last_qc["build"]["results"] and app.status()["kit"]["last_qc"]["verdict"] == "pass"
        # check kit alone, after a person swaps two parts
        w.pose["red cube"][0][:2], w.pose["blue cube"][0][:2] = (w.pose["blue cube"][0][:2].copy(),
                                                                 w.pose["red cube"][0][:2].copy())
        r = app.submit("check kit")
        assert r["tasks"][0]["role"] == "qc"
        assert app.wait_idle(30)
        assert app.last_qc["verdict"] == "fail" and [s["status"] for s in app.last_qc["slots"]][:2] == ["wrong"] * 2
        assert len(qc.history("repair kit A")) == 2
        ev = [e["event"] for e in app.log.read()]
        assert "kit_plan" in ev and ev.count("kit_qc") == 2
    finally:
        app.close()


def test_e2e_shortage_continue_and_rebuild_fixes_tray(kits_dir):
    app, w = make_app()
    try:
        r = app.submit("build repair kit B")            # needs 2 red cubes, the demo table has 1
        assert r["tasks"] == [] and r["awaiting"] == "continue" and "red cube for slot 3" in r["clarification"]
        assert app.status()["kit"]["pending_question"]
        assert app.submit("cancel")["clarification"] == "Kit build cancelled."
        app.submit("build kit b")
        r = app.submit("continue")
        assert [t["slot"] for t in r["tasks"]] == [1, 2]
        job = wait_job(app)
        assert job.slots[3]["state"] == "short"
        assert app.last_qc["verdict"] == "fail" and app.last_qc["slots"][2]["status"] == "missing"
        # now build kit A on the same tray: red cube (slot 2) and green can (slot 1) are in the wrong slots for A
        r = app.submit("build repair kit A")
        roles = [(t["role"], t["object"]) for t in r["tasks"]]
        assert ("relocate", "red cube") in roles and ("relocate", "green can") in roles, roles
        job = wait_job(app)
        assert app.last_qc["verdict"] == "pass", (job.as_dict(), app.last_qc["slots"])
    finally:
        app.close()


def test_e2e_wrong_item_in_tray_goes_to_reject_bin(kits_dir):
    lay = dict(DEMO)
    lay["plum"] = (slot_xy(2), O.yaw_quat(0.0))         # someone left a plum in the blue cube's slot
    app, w = make_app(lay)
    try:
        r = app.submit("build repair kit A")
        assert r["tasks"][0]["role"] == "reject" and r["tasks"][0]["object"] == "plum"
        wait_job(app)
        assert w.where("plum") == BOOK.reject_bin and app.last_qc["verdict"] == "pass"
    finally:
        app.close()


def test_kit_commands_errors_and_estop(kits_dir):
    app, w = make_app()
    try:
        assert "don't know the kit" in app.submit("build the space kit")["clarification"]
        assert app.submit("list kits")["clarification"].startswith("Kits: repair kit A")
        app.estop("test")
        assert "E-stop" in app.submit("build repair kit A")["clarification"]
        app.reset_estop()
        app.inspector = None
        assert "no camera" in app.submit("check kit")["clarification"]
        assert app.submit("put the plum in bin 2")["tasks"][0]["object"] == "plum"   # normal picks still work
    finally:
        app.close()


def test_web_kit_endpoints(kits_dir):
    from desk_sorter.app.web import serve

    app, w = make_app()
    srv = serve(app, "127.0.0.1", 0, block=False)
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def get(p):
        with urllib.request.urlopen(base + p, timeout=10) as r:
            return r.read(), r.headers.get("Content-Type")

    def post(p, body=None):
        req = urllib.request.Request(base + p, json.dumps(body or {}).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            return {"code": e.code, **json.loads(e.read() or b"{}")}

    try:
        page, _ = get("/")
        assert b"kitcard" in page and b"/kit/report" in page
        kits = json.loads(get("/kits")[0])
        assert kits["n_slots"] == 4 and "repair kit A" in kits["kits"]
        assert post("/kit/build", {"kit": "nope"})["code"] == 400
        assert post("/kit/continue")["code"] == 400
        r = post("/kit/build", {"kit": "kit a"})
        assert len(r["tasks"]) == 4
        wait_job(app)
        st = json.loads(get("/kit/status")[0])["kit"]
        assert st["job"]["state"] == "done" and st["last_qc"]["verdict"] == "pass"
        rid = st["last_qc"]["id"]
        rep = json.loads(get(f"/kit/report?id={rid}&fmt=json")[0])
        assert rep["verdict"] == "pass"
        md, ct = get(f"/kit/report?id={rid}&fmt=md")
        assert b"# Kit QC: repair kit A" in md and ct.startswith("text/markdown")
        if rep["method"] == "synthetic":
            png, ct = get(f"/kit/report?id={rid}&fmt=png")
            assert png[:4] == b"\x89PNG" and ct == "image/png"
        with pytest.raises(urllib.error.HTTPError):
            get("/kit/report?id=../../etc&fmt=json")
        h = json.loads(get("/kit/history?kit=repair%20kit%20A")[0])
        assert h["history"][-1]["verdict"] == "pass"
        assert post("/kit/check", {"kit": "repair kit A"})["tasks"][0]["role"] == "qc"
        assert app.wait_idle(30)
        assert post("/kit/build", {"kit": "repair kit B"})["awaiting"] == "continue"
        assert post("/kit/cancel")["clarification"] == "Kit build cancelled."
    finally:
        srv.shutdown()
        app.close()


# ---------------- camera world kit picks (identical parts, picks out of a slot) ----------------
def test_camera_world_kit_locate_and_in_bin():
    pytest.importorskip("cv2")
    import yaml

    from desk_sorter import paths
    from desk_sorter.app.world import make_camera_world

    cfg = yaml.safe_load(open(f"{paths.CONFIG}/camera.yaml"))
    mw = MockWorld(CAT, CELL, {"plum": (slot_xy(2), O.yaw_quat(0)), "lemon": ((0.2, 0.0), O.yaw_quat(0))})
    cw = make_camera_world(CAT, CELL, cfg, source="synthetic", mock_world=mw)
    assert cw.locate("plum") is None                                  # not on the table
    p = cw.locate("plum", any_instance=True, source=42)
    assert p is not None and np.linalg.norm(p[0][:2] - slot_xy(2)) < 0.01
    assert cw.in_bin("plum", 42) and not cw.in_bin("plum", 41)
    assert cw.locate("lemon", any_instance=True) is not None and cw.count_on_table() == {"lemon": 1}


# ---------------- kit trial bookkeeping ----------------
def test_kit_trial_schedule_add_summary(tmp_path):
    import record_trial as R

    sched = R.make_kit_schedule(["repair kit A", "repair kit B"], per_condition=2, seed=1)
    assert len(sched) == 10 and {s["condition"] for s in sched} == set(stats.KIT_CONDITIONS)
    assert sched == R.make_kit_schedule(["repair kit A", "repair kit B"], per_condition=2, seed=1)
    hc = [s for s in sched if s["condition"] == "human_check"]
    assert all(s["say"].startswith("check ") and s["human_correct"] is not None for s in hc)
    d = str(tmp_path)
    json.dump(sched, open(R._kit_paths("k", d)[0], "w"))
    rep = {"kit": "repair kit A", "verdict": "pass", "slots": [{"expected": "x"}] * 4,
           "build": {"seconds": 80.0, "shortages": []}}
    rp = tmp_path / "r_qc.json"
    rp.write_text(json.dumps(rep))
    row = R.kit_add("k", "complete", d, qc_report=str(rp), slot_errors=0, condition="clean")
    assert row["slots"] == 4 and row["seconds"] == 80.0 and row["operator_verdict"] == "pass"
    R.kit_add("k", "fail", d, slot_errors=1, slots=4, qc_verdict="pass", seconds=120, condition="clean")  # false pass
    # a correct partial kit after a shortage: complete for the robot, 'fail' for "is the full kit there" = QC agrees
    r3 = R.kit_add("k", "complete", d, slot_errors=0, slots=3, qc_verdict="fail", seconds=60, condition="shortage")
    assert r3["operator_verdict"] == "fail"
    with pytest.raises(ValueError, match="operator-verdict"):
        R.kit_add("k", "complete", d, qc_verdict="pass", condition="human_check")
    R.kit_add("k", "fail", d, qc_verdict="fail", operator_verdict="fail", slot_errors=2, slots=4,
              condition="human_check")       # a wrongly packed human tray: QC metric only, not a robot error
    R.kit_add("k", "skip", d, slots=4, condition="clean")
    _, rows = R.kit_load("k", d)
    S = stats.summarize_kits(rows)
    rb, a = S["robot"], S["all"]
    assert rb["n"] == 3 and rb["complete"] == 2 and rb["slot_errors"] == 1 and rb["slots"] == 11
    assert rb["mean_seconds"] == pytest.approx(260 / 3)
    assert a["qc_n"] == 4 and a["qc_agree"] == 3 and a["qc_false_pass"] == 1 and S["human_check"]["n"] == 0
    crit = stats.kit_exit_criteria(S)
    assert crit["qc_no_false_pass"] is False and crit["slot_error_ok"] is False and crit["clean_n_ok"] is False
    with pytest.raises(ValueError):
        R.kit_add("k", "great", d)


def test_perfect_system_meets_kit_exit_criteria():
    rows = [{"condition": "clean", "outcome": "complete", "slots": 4, "slot_errors": 0, "qc_verdict": "pass",
             "operator_verdict": "pass", "seconds": 90}] * 20
    rows += [{"condition": "shortage", "outcome": "complete", "slots": 3, "slot_errors": 0, "qc_verdict": "fail",
              "operator_verdict": "fail"}] * 5
    rows += [{"condition": "human_check", "outcome": "fail", "slot_errors": 1, "slots": 4, "qc_verdict": "fail",
              "operator_verdict": "fail"}] * 5
    assert all(stats.kit_exit_criteria(stats.summarize_kits(rows)).values())


# ---------------- review fixes ----------------
def test_parser_kit_tray_without_slot_asks_which_slot():
    from desk_sorter.app import parser

    p = parser.parse("put the lemon in the kit tray", CAT, CELL)
    assert p.tasks == [] and "Which slot of the kit tray" in p.clarification
    assert parser.parse("put the lemon in bin 4", CAT, CELL).clarification.startswith("Which slot")
    p = parser.parse("put the lemon in kit tray slot 2", CAT, CELL)
    assert [(t.object, t.bin) for t in p.tasks] == [("lemon", 42)]
    assert [(t.object, t.bin) for t in parser.parse("put the lemon in the tray", CAT, CELL).tasks] == [("lemon", 1)]


def test_qc_same_colour_wrong_parts_fail():
    pytest.importorskip("cv2")
    s = {k: v for k, v in CORRECT.items() if k not in ("green can", "red cube", "plum")}
    s.update({"green cube": (slot_xy(3), 0.0), "strawberry": (slot_xy(1), 0.0)})
    rep = _qc(s)
    assert status(rep) == {1: "wrong", 2: "ok", 3: "wrong", 4: "ok"}, rep["slots"]
    s.update({"foam brick": (slot_xy(1), 0.0)})
    del s["strawberry"]
    assert status(_qc(s))[1] == "wrong"


def test_qc_runner_up_name_is_uncertain_not_ok():
    f = {1: [{"name": "strawberry", "score": 0.8, "accepted": ["red cube", "strawberry"]}]}
    verdict, rows = qc.judge({1: "red cube"}, f, 1)
    assert rows[0]["status"] == "uncertain" and verdict == "check_by_hand"


def test_stale_shortage_question_is_dropped(kits_dir):
    app, w = make_app()
    try:
        assert app.submit("build repair kit B")["awaiting"] == "continue"
        assert app.submit("build repair kit A")["clarification"] is None      # replaces the question
        assert app.kit_pending is None
        wait_job(app)
        assert kitting.parse_command("ok", BOOK, pending=app.kit_pending is not None) is None
        assert app.submit("build repair kit B")["awaiting"] == "continue"
        app.estop("test")
        assert app.kit_pending is None
        app.reset_estop()
    finally:
        app.close()


def test_failed_reject_blocks_the_slot(kits_dir):
    lay = dict(DEMO)
    lay["plum"] = (slot_xy(2), O.yaw_quat(0.0))
    app, w = make_app(lay)
    real = w.locate

    def no_plum_in_tray(name, any_instance=False, source=None):    # the plum cannot be grasped out of the slot
        return None if (name == "plum" and source is not None) else real(name, any_instance, source)

    w.locate = no_plum_in_tray
    try:
        r = app.submit("build repair kit A")
        assert r["tasks"][0]["role"] == "reject"
        job = wait_job(app)
        assert job.slots[2]["state"] == "blocked"
        assert w.where("blue cube") == "table"                          # never dropped onto the plum
        assert all(w.where(n) == CELL.trays[4].slot_bin(k) for k, n in KIT_A.slots.items() if k != 2)
        assert app.last_qc["verdict"] == "fail" and app.last_qc["slots"][1]["status"] == "wrong"
    finally:
        app.close()


def test_unthreaded_app_plans_and_checks_on_the_caller_thread(kits_dir):
    app, w = make_app(threaded=False)
    import threading

    seen = []
    real = app.inspector.observe
    app.inspector.observe = lambda: (seen.append(threading.current_thread().name), real())[1]
    out = {}
    t = threading.Thread(target=lambda: out.update(r=app.submit("build repair kit A")), name="web")
    t.start()
    t.join()
    assert out["r"]["deferred"] and seen == []                     # the web thread did not look
    for _ in range(20):
        if app.process_next() is None and app.kit_job is not None and app.kit_job.state == "done":
            break
    assert app.kit_job.state == "done" and app.last_qc["verdict"] == "pass"
    assert seen and set(seen) == {threading.current_thread().name}


def test_clear_during_last_pick_does_not_leave_job_in_qc(kits_dir):
    app, w = make_app(threaded=False)
    app.submit("build fruit kit")          # demo table has lemon + plum, no strawberry -> question
    app.process_next()
    assert app.kit_pending is not None
    app.submit("continue")
    app.process_next()                     # plan (deferred)
    real = app.executor.run_task

    def run_then_clear(task):
        r = real(task)
        if task.object == "plum":
            app.clear_queue("test")
        return r

    app.executor.run_task = run_then_clear
    while app.process_next() is not None:
        pass
    assert app.kit_job.state == "aborted"


def test_camera_world_build_with_reject_into_a_full_reject_bin(kits_dir):
    """Whole camera path: synthetic table camera + colour detector plan, pick, verify, reject and QC. The reject
    bin already holds a red foam brick, so the rejected plum may merge with it and not be re-identified there."""
    pytest.importorskip("cv2")
    import yaml

    from desk_sorter import paths
    from desk_sorter.app.world import make_camera_world

    cfg = yaml.safe_load(open(f"{paths.CONFIG}/camera.yaml"))
    lay = {k: v for k, v in DEMO.items() if k != "plum"}
    lay["plum"] = (slot_xy(2), O.yaw_quat(0.0))
    lay["foam brick"] = (tuple(CELL.bins[3].center), O.yaw_quat(0.0))
    mw = MockWorld(CAT, CELL, lay)
    cw = make_camera_world(CAT, CELL, cfg, source="synthetic", mock_world=mw)
    robot = SafeRobot(MockRobot(), CELL.safety)
    ex = Executor(robot, cw, CELL, CAT, pace=False)
    insp = qc.make_inspector(cw, CELL, CAT, TRAY, cfg)
    assert insp.method == "camera"
    app = SorterApp(robot, cw, CELL, CAT, ex, NullLog(), kits=BOOK, inspector=insp)
    try:
        r = app.submit("build repair kit A")
        assert [t["role"] for t in r["tasks"]] == ["reject", "pick", "pick", "pick", "pick"], r
        job = wait_job(app, 120)
        assert [x["outcome"] for x in job.results] == [T.SUCCESS] * 5, job.results
        assert mw.where("plum") == 3
        assert app.last_qc["verdict"] == "pass", app.last_qc["slots"]
    finally:
        app.close()


def test_kit_build_refused_while_the_arm_is_busy(kits_dir):
    app, w = make_app(threaded=False)
    app.submit("put the plum in bin 2")
    assert "busy" in app.submit("build repair kit A")["clarification"]
    app.process_next()
    assert app.submit("build repair kit A")["deferred"]
    app.process_next()                                   # plans + queues
    assert "Still building" in app.submit("build fruit kit")["clarification"]
