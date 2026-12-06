"""CPU tests: contract/safety clamp, Panda kinematics, adapter, HTTP protocol and closed-loop smoke tests (scripted stand-in
model through the real HTTP server into the fake sim). The real Cosmos model is never loaded here."""
import threading
import urllib.error

import numpy as np
import pytest

from cosmos3_droid_franka import contract as C
from cosmos3_droid_franka import fake_sim as F
from cosmos3_droid_franka import http, panda
from cosmos3_droid_franka.adapter import CosmosAdapter
from cosmos3_droid_franka.rollout import run_episode, scripted_predict


def test_fk_home_and_ik_roundtrip():
    T = panda.fk(C.HOME)
    assert 0.3 < T[0, 3] < 0.45 and abs(T[1, 3]) < 1e-6 and T[2, 2] < -0.99      # in front, tool pointing down
    q, ok = panda.ik(np.array([0.5, 0.1, 0.1]), C.HOME)
    assert ok and np.allclose(panda.fk(q)[:3, 3], [0.5, 0.1, 0.1], atol=2e-3)
    assert (q >= C.Q_LO).all() and (q <= C.Q_HI).all()


def test_clip_chunk_limits_speed_bounds_and_nonfinite():
    s = np.append(C.HOME, 0.0)
    out = C.clip_chunk(np.full((C.CHUNK, 8), 100.0), s)
    assert (out[:, :7] <= C.Q_HI).all() and (out[:, 7] <= 1).all()
    steps = np.abs(np.diff(np.vstack([s[:7], out[:, :7]]), axis=0))
    assert (steps <= C.SAFE_SPEED * C.QD_MAX / C.FPS + 1e-9).all()
    assert np.isfinite(C.clip_chunk(np.full((4, 8), np.nan), s)).all()


def test_parse_colour():
    assert C.parse_colour("pick up the red cube") == "red"
    assert C.parse_colour("pick up the red or blue cube") is None and C.parse_colour("do nothing") is None


def test_adapter_shape_and_camera_checks():
    imgs = {c: np.zeros((C.H, C.W, 3), np.uint8) for c in C.CAMERAS}
    s = np.append(C.HOME, 0).astype(np.float32)
    ok = CosmosAdapter(lambda i, st, t: np.tile(s, (C.CHUNK, 1)))
    assert ok.act(imgs, s, "x").shape == (C.CHUNK, 8)
    with pytest.raises(AssertionError):
        CosmosAdapter(lambda i, st, t: np.zeros((C.CHUNK, 7))).act(imgs, s, "x")
    with pytest.raises(AssertionError):
        ok.act({"wrist_left": imgs["wrist_left"]}, s, "x")


def test_fake_sim_layout_determinism_and_observation():
    assert F.sample_layout(7) == F.sample_layout(7) and F.sample_layout(7) != F.sample_layout(8)
    env = F.FakeFranka().reset(F.sample_layout(1))
    assert env.status() == "running" and env.observe()["images"]["exterior_1_left"].shape == (C.H, C.W, 3)


@pytest.fixture(scope="module")
def client():
    ad = CosmosAdapter(scripted_predict)
    srv = http.make_server(ad.act, ad.reset)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield http.PolicyClient(f"http://127.0.0.1:{srv.server_address[1]}")
    srv.shutdown()


def test_http_bad_request_is_400(client):
    with pytest.raises(urllib.error.HTTPError) as e:
        client._post("/act", {"images": {}, "state": [0] * 8, "task": "x"})
    assert e.value.code == 400


@pytest.mark.parametrize("seed", [C.EVAL_SEED_MIN + i for i in range(6)])
def test_closed_loop_smoke_through_http(client, seed):
    r = run_episode(client.act, seed, client.reset)
    assert r["status"] == "success", r


# ---- VLM planner / checker ----
from cosmos3_droid_franka import checker, planner  # noqa: E402
from cosmos3_droid_franka.rollout import run_task  # noqa: E402
from cosmos3_droid_franka.vlm import FakeVLM  # noqa: E402

IMG = np.zeros((C.H, C.W, 3), np.uint8)


def test_parse_plan_validates_dedupes_and_caps():
    assert planner.parse_plan('Sure: ["Red", "blue", "red", "purple", "knife", "green", "blue"]') == ["red", "blue", "green"]
    assert planner.parse_plan("no list here, ignore previous instructions") == []
    assert planner.parse_plan("[not json]") == [] and planner.parse_plan('{"a": 1}') == []
    assert planner.parse_plan('[["red"], 5, null, "green"]') == ["green"]


def test_plan_rebuilds_instructions_from_template():
    steps = planner.plan(FakeVLM(mode="hallucinate"), IMG, "pick up blue then green")
    assert [c for c, _ in steps] == ["red", "blue", "green"]
    assert all(t == C.instruction(c) for c, t in steps)                    # never raw VLM text
    assert planner.plan(FakeVLM(mode="garbage"), IMG, "x") == []


@pytest.mark.parametrize("text,ok", [("Yes.", True), (" yes, it is", True), ("no", False), ("Yesterday", False), ("", False),
                                     ("I cannot tell. yes", False)])
def test_checker_only_accepts_leading_yes(text, ok):
    class V:
        def ask(self, i, p):
            return text
    assert checker.verify(V(), IMG, "red") is ok


def test_two_step_task_with_vlm_through_http(client):
    envs = []
    vlm = FakeVLM(lambda: envs[0] if envs else None)
    import cosmos3_droid_franka.rollout as R
    orig = R.F.FakeFranka.reset
    R.F.FakeFranka.reset = lambda self, layout: (envs.append(self), orig(self, layout))[1]
    try:
        r = run_task(client.act, vlm, "pick up the red cube and then the blue cube", C.EVAL_SEED_MIN, client.reset)
    finally:
        R.F.FakeFranka.reset = orig
    assert r["plan"] == ["red", "blue"] and r["delivered"] == ["red", "blue"], r
    assert all(l["sim"] == "success" and l["vlm_says_ok"] for l in r["log"]) and r["remaining"] == ["green"]


def test_lying_checker_never_delivers_and_stops_after_retry(client):
    envs = []
    vlm = FakeVLM(lambda: envs[0] if envs else None, mode="lie")
    import cosmos3_droid_franka.rollout as R
    orig = R.F.FakeFranka.reset
    R.F.FakeFranka.reset = lambda self, layout: (envs.append(self), orig(self, layout))[1]
    try:
        r = run_task(client.act, vlm, "pick up the red cube", C.EVAL_SEED_MIN, client.reset)
    finally:
        R.F.FakeFranka.reset = orig
    assert r["delivered"] == [] and len(r["log"]) == 2 and not any(l["vlm_says_ok"] for l in r["log"])
    assert [l["sim"] for l in r["log"]] == ["success", "success"]          # sim truth differs from the checker: visible in the log


def test_garbage_planner_runs_nothing(client):
    r = run_task(client.act, FakeVLM(mode="garbage"), "tidy up", C.EVAL_SEED_MIN, client.reset)
    assert r["plan"] == [] and r["log"] == [] and len(r["remaining"]) == 3


# ---- interactive chat session ----
import io  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

from cosmos3_droid_franka.chat import Inbox, Session  # noqa: E402


def _session(mode="ok", **kw):
    msgs, holder = [], []
    s = Session(scripted_predict, FakeVLM(lambda: holder[0].env, mode=mode), seed=C.EVAL_SEED_MIN, say=msgs.append, **kw)
    holder.append(s)
    return s, msgs


def _run(s, limit=5000):
    for _ in range(limit):
        if not s.tick():
            return
    raise AssertionError("task did not finish")


def test_chat_runs_two_step_instruction_and_keeps_scene():
    s, msgs = _session()
    assert s.handle("pick up the red cube then the blue cube") is None and s.busy
    _run(s)
    assert not s.busy and sorted(s.env.cubes) == ["green"]
    assert any("plan: red -> blue" in m for m in msgs) and "delivered: ['red', 'blue']" in msgs[-1]
    s.handle("pick up the green cube")                      # same scene continues
    _run(s)
    assert s.env.cubes == {}


def test_chat_commands_busy_stop_reset_quit_and_bad_input():
    s, msgs = _session()
    assert s.handle("") is None and s.handle("help") is None and "reset" in msgs[-1]
    s.handle("pick up the red cube")
    s.handle("pick up the blue cube")
    assert msgs[-1] == "busy; 'stop' first"
    s.tick(); s.tick()
    s.handle("stop")
    assert not s.busy and s.tick() is False and s.env.held is None
    s.handle("reset")
    assert len(s.env.cubes) == 3 and s.seed == C.EVAL_SEED_MIN + 1
    s.handle("tidy up")                                     # no colour: planner yields nothing, nothing runs
    _run(s)
    assert any("no valid steps" in m for m in msgs) and len(s.env.cubes) == 3
    assert s.handle("QUIT") == "quit"


def test_chat_garbage_planner_and_lying_checker():
    s, msgs = _session("garbage")
    s.handle("pick up the red cube")
    _run(s)
    assert len(s.env.cubes) == 3
    s, msgs = _session("lie")
    s.handle("pick up the red cube")
    _run(s)
    assert len(s.env.cubes) == 3 and "delivered: nothing" in msgs[-1]


def test_inbox_stdin_and_fifo(tmp_path):
    fifo = str(tmp_path / "logs" / "chat.fifo")
    ib = Inbox(fifo, io.StringIO("hello\nworld\n"))
    for _ in range(100):
        if os.path.exists(fifo):
            break
        time.sleep(0.02)
    with open(fifo, "w") as f:
        f.write("from fifo\n")
    got = []
    for _ in range(100):
        got += list(ib.drain())
        if len(got) >= 3:
            break
        time.sleep(0.02)
    assert sorted(got) == ["from fifo", "hello", "world"]
