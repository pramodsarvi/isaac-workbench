"""Alpamayo backend on CPU: waypoint controller, frame-history bookkeeping, and an integration smoke test that drives the
FakeNavSim through the real HTTP server with a fake waypoint model (the real model is never loaded here)."""
import math
import threading

import numpy as np
import pytest

from nova_carter import contract as C
from nova_carter import evalkit
from nova_carter import fake_sim as F
from nova_carter import policy_http
from nova_carter import rollout as R
from nova_carter import task as T
from nova_carter.alpamayo import AlpamayoAdapter, default_history, waypoints_to_cmd

RGB = {c: np.array([int(255 * v) for v in rgb]) for c, rgb in C.COLOURS.items()}


def line(heading, step=0.25):
    return np.array([[step * k * math.cos(heading), step * k * math.sin(heading), heading] for k in range(1, 9)], np.float32)


def fake_predict(goal, frames, frame_indices, embodiment, seed=0):
    """Waypoints toward the pillar named in `goal`, seen in the newest frame (what Alpamayo indoor is asked to do)."""
    assert embodiment == "indoor" and len(frames) == len(frame_indices) and frame_indices == sorted(frame_indices)
    img, colour = frames[-1], C.parse_colour(goal)
    if colour is None:
        return np.zeros((8, 3), np.float32)
    mask = np.abs(img.astype(int) - RGB[colour]).sum(-1) < 30
    if mask.sum() < 20:                                          # not visible: yaw-only plan, 15 deg per step
        return np.array([[0, 0, math.radians(15) * k] for k in range(1, 9)], np.float32)
    cols = np.nonzero(mask.any(0))[0]
    if cols.max() - cols.min() + 1 > 110:                        # close enough (inside SUCCESS_R): stop
        return np.zeros((8, 3), np.float32)
    off = (cols.mean() - C.IMG / 2) / (C.IMG / 2)
    return line(math.atan(-off * math.tan(T.HFOV / 2)))


def test_waypoints_to_cmd_cases():
    v, w = waypoints_to_cmd(line(0.0))
    assert v > 0.3 and abs(w) < 1e-9                             # straight ahead
    v, w = waypoints_to_cmd(line(math.radians(20)))
    assert v > 0 and w > 0                                       # left curve: positive yaw rate
    assert waypoints_to_cmd(line(math.radians(150)))[0] == 0.0 and waypoints_to_cmd(line(math.radians(150)))[1] > 0
    assert waypoints_to_cmd(np.zeros((8, 3))) == (0.0, 0.0)       # stop
    v, w = waypoints_to_cmd(np.array([[0, 0, -0.26 * k] for k in range(1, 9)]))
    assert v == 0.0 and w < 0                                    # yaw-only plan: spin right
    bad = np.full((8, 3), np.nan)
    assert waypoints_to_cmd(bad) == (0.0, 0.0)                   # non-finite output never moves the robot
    v, w = waypoints_to_cmd(line(0.0) * 100)
    assert C.V_MIN <= v <= C.V_MAX and abs(w) <= C.W_MAX


def test_adapter_history_and_shape_check():
    seen = []

    def predict(**kw):
        seen.append(kw["frame_indices"])
        return np.zeros((8, 3), np.float32)
    a = AlpamayoAdapter(predict)
    img = np.zeros((C.IMG, C.IMG, 3), np.uint8)
    for _ in range(35):
        a.act(img, np.zeros(C.STATE_DIM), "go to the red box")
    assert seen[0] == [0] and seen[-1] == default_history(34) and seen[-1][-1] == 34
    assert min(a.frames) == seen[-1][0] and len(a.frames) <= 35   # old frames pruned
    a.reset()
    a.act(img, np.zeros(C.STATE_DIM), "go")
    assert seen[-1] == [0]
    with pytest.raises(AssertionError, match="shape"):
        AlpamayoAdapter(lambda **kw: np.zeros((4, 2))).act(img, np.zeros(C.STATE_DIM), "go")


# Clear corridor of world 0 (y ~ -3): the fake camera does not render the static crates, so any vision-only policy
# (the fake_policy baseline too: 0/12 on the seeded eval layouts) hits them; here the path to the target is free.
CLEAR = {"red": (0.5, -3.0), "green": (-4.0, -0.5), "blue": (4.0, -3.2)}
CASES = [("red", 0.0), ("red", math.pi), ("green", 0.0)]     # ahead, behind (spin first), 90 deg left


@pytest.fixture
def alpamayo_client():
    adapter = AlpamayoAdapter(fake_predict)
    srv = policy_http.make_server(adapter.act, adapter.reset)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    client = policy_http.PolicyClient(f"http://127.0.0.1:{srv.server_address[1]}")

    def make(lay, task):
        client.reset()
        return lambda obs: client.act(obs["image"], obs["state"], task)
    yield make
    srv.shutdown()


@pytest.mark.parametrize("colour,yaw", CASES)
def test_integration_smoke_alpamayo_reaches_the_named_box(alpamayo_client, colour, yaw):
    """Full path: FakeNavSim camera -> PNG over HTTP -> AlpamayoAdapter -> waypoints -> (v, w) -> sim -> judge."""
    lay = {"world": 0, "start": (-4.0, -3.0, yaw), "boxes": CLEAR, "colour": colour, "template": 0}
    r = R.run_episode(F.FakeNavSim(), lay, alpamayo_client(lay, C.instruction(colour)))
    assert r["status"] == "success", r


def test_integration_smoke_alpamayo_eval_protocol(alpamayo_client):
    """Seeded eval protocol runs end to end through the server, is JSON-serialisable and is not worse than fake_policy."""
    import json
    import fake_policy
    r = evalkit.evaluate(F.FakeNavSim(), alpamayo_client, episodes=6, name="alpamayo_fake", policy="alpamayo",
                         log=lambda *_: None)
    base = evalkit.evaluate(F.FakeNavSim(), lambda lay, task: (lambda o: fake_policy.act(o["image"], o["state"], task)),
                            episodes=6, log=lambda *_: None)
    assert r["episodes"] == 6 and sum(r["outcomes"].values()) == 6 and r["successes"] >= base["successes"]
    json.dumps(r)
