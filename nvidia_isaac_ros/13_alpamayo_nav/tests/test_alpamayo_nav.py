"""CPU tests: waypoint controller, frame history, HTTP protocol, and integration smoke tests that drive the fake sim through
the real HTTP server with a fake waypoint model standing in for Alpamayo (the real model is never loaded here)."""
import json
import math
import threading

import numpy as np
import pytest

from alpamayo_nav import contract as C
from alpamayo_nav import fake_sim as F
from alpamayo_nav import http
from alpamayo_nav.adapter import AlpamayoAdapter, default_history, waypoints_to_cmd

RGB = {c: np.array(v) for c, v in F.RGB.items()}


def line(heading, step=0.25):
    return np.array([[step * k * math.cos(heading), step * k * math.sin(heading), heading] for k in range(1, 9)], np.float32)


def fake_predict(goal, frames, frame_indices, embodiment, seed=0):
    """Same signature/output as WaypointPolicy.predict: waypoints toward the pillar named in `goal`, seen in the newest frame."""
    assert embodiment == "indoor" and len(frames) == len(frame_indices) and frame_indices == sorted(frame_indices)
    img, colour = frames[-1], C.parse_colour(goal)
    if colour is None:
        return np.zeros((8, 3), np.float32)
    mask = np.abs(img.astype(int) - RGB[colour]).sum(-1) < 30
    if mask.sum() < 20:                                          # not visible: yaw-only plan, 15 deg per step
        return np.array([[0, 0, math.radians(15) * k] for k in range(1, 9)], np.float32)
    cols = np.nonzero(mask.any(0))[0]
    if cols.max() - cols.min() + 1 > 110:                        # close (inside SUCCESS_R): stop
        return np.zeros((8, 3), np.float32)
    off = (cols.mean() - C.IMG / 2) / (C.IMG / 2)
    return line(math.atan(-off * math.tan(F.HFOV / 2)))


def test_waypoints_to_cmd_cases():
    v, w = waypoints_to_cmd(line(0.0))
    assert v > 0.3 and abs(w) < 1e-9                             # straight ahead
    v, w = waypoints_to_cmd(line(math.radians(20)))
    assert v > 0 and w > 0                                       # left curve
    v, w = waypoints_to_cmd(line(math.radians(150)))
    assert v == 0.0 and w > 0                                    # target behind-left: turn in place
    assert waypoints_to_cmd(np.zeros((8, 3))) == (0.0, 0.0)       # stop
    v, w = waypoints_to_cmd(np.array([[0, 0, -0.26 * k] for k in range(1, 9)]))
    assert v == 0.0 and w < 0                                    # yaw-only plan: spin right
    assert waypoints_to_cmd(np.full((8, 3), np.nan)) == (0.0, 0.0)  # non-finite output never moves the robot
    v, w = waypoints_to_cmd(line(0.0) * 100)
    assert C.V_MIN <= v <= C.V_MAX and abs(w) <= C.W_MAX


def test_adapter_history_pruning_reset_and_shape_check():
    seen = []

    def predict(**kw):
        seen.append(kw["frame_indices"])
        return np.zeros((8, 3), np.float32)
    a = AlpamayoAdapter(predict)
    img = np.zeros((C.IMG, C.IMG, 3), np.uint8)
    for _ in range(35):
        a.act(img, np.zeros(2), "go to the red box")
    assert seen[0] == [0] and seen[-1] == default_history(34) and seen[-1][-1] == 34
    assert min(a.frames) == seen[-1][0]                          # frames older than the history window are dropped
    a.reset()
    a.act(img, np.zeros(2), "go")
    assert seen[-1] == [0]
    with pytest.raises(AssertionError, match="shape"):
        AlpamayoAdapter(lambda **kw: np.zeros((4, 2))).act(img, np.zeros(2), "go")


def test_layouts_are_seeded_and_valid():
    assert F.sample_layout(1000) == F.sample_layout(1000) != F.sample_layout(1001)
    for s in range(1000, 1050):
        lay = F.sample_layout(s)
        assert F.judge(lay, lay["start"][:2]) == "running" and lay["colour"] in lay["boxes"]


@pytest.fixture
def client():
    adapter = AlpamayoAdapter(fake_predict)
    srv = http.make_server(adapter.act, adapter.reset)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield http.PolicyClient(f"http://127.0.0.1:{srv.server_address[1]}")
    srv.shutdown()


def test_http_round_trip_and_language_conditioning(client):
    img = np.random.default_rng(0).integers(0, 255, (C.IMG, C.IMG, 3), dtype=np.uint8)
    assert np.array_equal(http.decode_png(http.encode_png(img)), img)
    lay = {"start": (0, 0, 0), "boxes": {"red": (3.0, 1.5), "green": (3.0, -1.5), "blue": (-3, 0)}, "colour": "red", "template": 0}
    view = F.render(lay, (0.0, 0.0, 0.0))
    client.reset()
    (_, w_red), (_, w_green) = client.act(view, [0, 0], "go to the red box"), client.act(view, [0, 0], "go to the green box")
    assert w_red > 0.1 and w_green < -0.1                       # red is left, green is right: the text changes the action


def evaluate(client, seeds):
    rows = []
    for s in seeds:
        lay = F.sample_layout(s)
        task = C.instruction(lay["colour"], lay["template"])
        client.reset()
        r = F.run_episode(F.FakeNavSim(), lay, lambda o: client.act(o["image"], o["state"], task))
        rows.append({"seed": s, "task": task, **r})
    return rows


def test_integration_smoke_server_drives_fake_sim_to_the_named_box(client):
    """Fake sim camera -> PNG over HTTP -> AlpamayoAdapter -> waypoints -> (v, w) -> sim -> judge, on 20 seeded eval layouts."""
    rows = evaluate(client, range(C.EVAL_SEED_MIN, C.EVAL_SEED_MIN + 20))
    json.dumps(rows)
    outcomes = [r["status"] for r in rows]
    assert "timeout" not in outcomes or outcomes.count("timeout") <= 2, outcomes
    assert outcomes.count("success") >= 16, outcomes


def test_integration_smoke_wrong_instruction_does_not_succeed(client):
    """Same layouts, but asking for a colour that is not the target: the robot must not be judged a success."""
    for s in range(C.EVAL_SEED_MIN, C.EVAL_SEED_MIN + 5):
        lay = F.sample_layout(s)
        other = next(c for c in sorted(C.COLOURS) if c != lay["colour"])
        client.reset()
        r = F.run_episode(F.FakeNavSim(), lay, lambda o: client.act(o["image"], o["state"], C.instruction(other)))
        assert r["status"] != "success", (s, r)
