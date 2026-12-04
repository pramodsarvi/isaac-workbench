"""Collection (resumable), LeRobot export round trip, policy HTTP protocol and the evaluation loop, all on CPU with the
fake simulator and a fake policy. Nothing here touches Isaac Sim, LeRobot or torch."""
import json
import os
import threading

import numpy as np
import pytest

import fake_policy
from nova_carter import contract as C
from nova_carter import dataset as D
from nova_carter import evalkit
from nova_carter import expert as E
from nova_carter import fake_sim as F
from nova_carter import policy_http, rollout as R
from nova_carter import task as T


def test_wilson_interval():
    lo, hi = evalkit.wilson(0, 10)
    assert lo == 0.0 and 0.25 < hi < 0.33
    lo, hi = evalkit.wilson(50, 100)
    assert abs(lo - 0.404) < 0.003 and abs(hi - 0.596) < 0.003
    lo, hi = evalkit.wilson(100, 100)
    assert hi == pytest.approx(1.0) and 0.95 < lo < 0.97
    assert evalkit.wilson(0, 0) == (0.0, 0.0)


def test_collect_writes_expert_demos_in_contract_units_with_a_stop_tail(tmp_path):
    out = str(tmp_path / "run0")
    R.collect(F.FakeNavSim(), out, episodes=2, run_seed=0, log=lambda *_: None)
    files = D.list_episodes(out)
    assert len(files) == 2
    e = np.load(files[0], allow_pickle=True)
    t = len(e["state"])
    assert e["state"].shape == (t, C.STATE_DIM) and e["action"].shape == (t, C.ACTION_DIM) and len(e["image"]) == t
    assert D.unjpeg(e["image"][0]).shape == (C.IMG, C.IMG, 3)
    assert str(e["split"]) == "train" and int(e["run_seed"]) == 0
    assert str(e["task"]) == C.instruction(str(e["colour"]), int(e["template"]))
    assert (e["action"][-C.STOP_TAIL_STEPS:] == 0).all() and np.abs(e["action"][:-C.STOP_TAIL_STEPS]).max() > 0.1
    assert np.abs(e["action"][:, 0]).max() <= C.V_MAX + 1e-6 and np.abs(e["state"][:, 0]).max() <= C.V_MAX + 0.05


def test_collection_is_resumable_and_deterministic(tmp_path):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    log = lambda *_: None  # noqa: E731
    R.collect(F.FakeNavSim(), a, episodes=3, run_seed=7, log=log)
    R.collect(F.FakeNavSim(), b, episodes=2, run_seed=7, log=log)
    # a crash between attempts leaves .tmp files and a stale progress file at worst; resuming continues, not restarts
    open(os.path.join(b, "ep_00002.npz.part"), "wb").write(b"half written")
    prog = D.read_progress(b)
    assert prog == {"tried": 2, "ok": 2}
    R.collect(F.FakeNavSim(), b, episodes=3, run_seed=7, log=log)
    fa, fb = D.list_episodes(a), D.list_episodes(b)
    assert [os.path.basename(f) for f in fa] == [os.path.basename(f) for f in fb] == ["ep_00000.npz", "ep_00001.npz", "ep_00002.npz"]
    for x, y in zip(fa, fb):                       # resumed run == uninterrupted run
        ex, ey = np.load(x, allow_pickle=True), np.load(y, allow_pickle=True)
        assert (ex["action"] == ey["action"]).all() and str(ex["task"]) == str(ey["task"])
    R.collect(F.FakeNavSim(), b, episodes=3, run_seed=7, log=log)            # already done: no new work
    assert len(D.list_episodes(b)) == 3


def test_collection_refuses_eval_seeds_and_a_broken_expert(tmp_path):
    with pytest.raises(ValueError):
        R.collect(F.FakeNavSim(), str(tmp_path / "x"), 1, run_seed=1000, log=lambda *_: None)

    class Blind(F.FakeNavSim):
        def step(self, v, w):
            super().step(0.0, 0.0)                  # never moves: the expert can never succeed
    with pytest.raises(RuntimeError, match="below 25%"):
        R.collect(Blind(), str(tmp_path / "y"), 1, run_seed=0, make_act=lambda l: (lambda o: (0.0, 0.0)), log=lambda *_: None)


class RecordingSink:
    """Stands in for LeRobotDataset: same add_frame / save_episode contract."""

    def __init__(self):
        self.episodes, self.cur = [], []

    def add_frame(self, f):
        assert set(f) == set(D.features()) | {"task"}
        self.cur.append(f)

    def save_episode(self):
        self.episodes.append(self.cur)
        self.cur = []


def test_export_round_trip_matches_raw_and_features(tmp_path):
    out = str(tmp_path / "run")
    R.collect(F.FakeNavSim(), out, episodes=2, run_seed=1, log=lambda *_: None)
    files = D.list_episodes(str(tmp_path))                                # also finds run directories one level down
    sink = RecordingSink()
    s = D.export(files, sink, log=lambda *_: None)
    assert s["episodes"] == 2 and s["run_seeds"] == [1] and len(sink.episodes) == 2
    assert s["frames"] == sum(len(ep) for ep in sink.episodes)
    raw = np.load(files[1], allow_pickle=True)
    ep = sink.episodes[1]
    assert len(ep) == len(raw["state"])
    for t in (0, len(ep) // 2, len(ep) - 1):
        f = ep[t]
        assert f[C.CAMERA_KEY].shape == (C.IMG, C.IMG, 3) and f[C.CAMERA_KEY].dtype == np.uint8
        assert np.array_equal(f["observation.state"], raw["state"][t]) and np.array_equal(f["action"], raw["action"][t])
        assert f["task"] == str(raw["task"])
    ft = D.features()
    assert ft[C.CAMERA_KEY]["shape"] == (C.IMG, C.IMG, 3) and ft["observation.state"]["shape"] == (C.STATE_DIM,)
    assert ft["action"]["names"] == list(C.ACTION_KEYS) and ft["observation.state"]["names"] == list(C.STATE_KEYS)
    # the camera name matches the smolvla_base slot the training recipe keeps
    assert C.CAMERA_KEY == "observation.images.camera1"
    # JPEG round trip keeps the box colours recognisable
    assert np.abs(D.unjpeg(D.jpeg(F.render(T.sample_layout(C.train_rng(0, 0)), (0, 0, 0)))).astype(int)
                  - F.render(T.sample_layout(C.train_rng(0, 0)), (0, 0, 0)).astype(int)).mean() < 6


def test_export_rejects_eval_split_and_wrong_dims(tmp_path):
    out = str(tmp_path / "run")
    R.collect(F.FakeNavSim(), out, episodes=1, run_seed=2, log=lambda *_: None)
    f = D.list_episodes(out)[0]
    e = dict(np.load(f, allow_pickle=True))
    e["split"] = np.asarray("eval")
    bad = str(tmp_path / "bad" / "ep_00000.npz")
    os.makedirs(os.path.dirname(bad))
    np.savez(bad, **e)
    with pytest.raises(AssertionError, match="non-training"):
        D.export([bad], RecordingSink(), log=lambda *_: None)
    e["split"], e["state"] = np.asarray("train"), e["state"][:, :1]
    np.savez(bad, **e)
    with pytest.raises(AssertionError, match="state"):
        D.export([bad], RecordingSink(), log=lambda *_: None)


@pytest.fixture
def server():
    calls = {"reset": 0, "tasks": []}

    def act(image, state, task):
        calls["tasks"].append(task)
        assert image.shape == (C.IMG, C.IMG, 3) and state.shape == (C.STATE_DIM,)
        return fake_policy.act(image, state, task)

    srv = policy_http.make_server(act, lambda: calls.__setitem__("reset", calls["reset"] + 1))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield policy_http.PolicyClient(f"http://127.0.0.1:{srv.server_address[1]}"), calls
    srv.shutdown()


def test_http_protocol_round_trip_and_clipping(server):
    client, calls = server
    client.reset()
    assert calls["reset"] == 1
    img = np.random.default_rng(0).integers(0, 255, (C.IMG, C.IMG, 3), dtype=np.uint8)
    assert np.array_equal(policy_http.decode_png(policy_http.encode_png(img)), img)       # lossless over the wire
    v, w = client.act(F.render(T.sample_layout(C.train_rng(0, 0)), (0, 0, 0)), np.zeros(C.STATE_DIM), "go to the red box")
    assert C.V_MIN <= v <= C.V_MAX and abs(w) <= C.W_MAX and calls["tasks"] == ["go to the red box"]


def test_the_instruction_changes_the_action(server):
    """Language conditioning end to end: the same image, two instructions, two different actions."""
    client, _ = server
    lay = {"world": 0, "boxes": {"red": (3.0, 1.5), "green": (3.0, -1.5), "blue": (9, 9)}, "colour": "red", "template": 0}
    img = F.render(lay, (0.0, 0.0, 0.0))
    s = np.zeros(C.STATE_DIM)
    (_, w_red), (_, w_green) = client.act(img, s, "go to the red box"), client.act(img, s, "go to the green box")
    assert w_red > 0.1 and w_green < -0.1            # red is on the left, green on the right


def test_evaluate_expert_baseline_and_fake_vla_through_the_server(server):
    client, calls = server
    sim = F.FakeNavSim()
    logs = []
    ex = evalkit.evaluate(sim, lambda lay, task: E.Expert(lay).act, episodes=8, name="expert", policy="expert", log=logs.append)
    assert ex["episodes"] == 8 and ex["successes"] >= 7 and len(logs) == 8
    lo, hi = ex["ci95"]
    assert lo <= ex["success_rate"] <= hi and sum(ex["outcomes"].values()) == 8
    assert [r["seed"] for r in ex["episodes_detail"]] == list(range(1000, 1008))
    json.dumps(ex)                                                    # serialisable as logs/eval_<name>.json

    def vla(lay, task):
        client.reset()
        return lambda obs: client.act(obs["image"], obs["state"], task)
    r = evalkit.evaluate(sim, vla, episodes=6, name="fake_vla", policy="vla", phrasing="heldout", log=lambda *_: None)
    assert r["phrasing"] == "heldout" and r["episodes"] == 6 and calls["reset"] == 6
    assert all("the" in t and "box" in t for t in {row["task"] for row in r["episodes_detail"]})
    # same seeds -> same layouts and colours for every policy (the protocol)
    again = evalkit.evaluate(sim, lambda lay, task: E.Expert(lay).act, episodes=8, log=lambda *_: None)
    assert [x["colour"] for x in again["episodes_detail"]] == [x["colour"] for x in ex["episodes_detail"]]


def test_random_floor_baseline_is_deterministic_and_far_below_the_expert():
    import numpy as np
    sim = F.FakeNavSim()
    def run():
        rng = np.random.default_rng([2, 1000])
        return evalkit.evaluate(sim, lambda lay, task: evalkit.random_act(rng), episodes=10, name="random", policy="random",
                                log=lambda *_: None)
    a, b = run(), run()
    assert [r["status"] for r in a["episodes_detail"]] == [r["status"] for r in b["episodes_detail"]]
    assert a["successes"] <= 5 and sum(a["outcomes"].values()) == 10
