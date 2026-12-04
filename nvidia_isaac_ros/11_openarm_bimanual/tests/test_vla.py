"""CPU tests for the VLA pipeline (contract I/O, episode files, resumable collection, export round-trip, policy server
and client, evaluation with Wilson CIs). No Isaac, no LeRobot, no GPU: fake sim and fake policy."""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
from fake_sim import FakeSim, stub_planner  # noqa: E402
from openarm_bimanual import contract as C  # noqa: E402
from openarm_bimanual import rollout as R  # noqa: E402
from openarm_bimanual import tasks as T  # noqa: E402
from openarm_bimanual import vla_io as V  # noqa: E402


def fake_episode(n=6, seed=3, kind="lift"):
    rng = np.random.default_rng(seed)
    img = lambda: [rng.integers(0, 255, (C.IMG, C.IMG, 3), dtype=np.uint8) for _ in range(n)]  # noqa: E731
    return {"images": {k: img() for k in C.CAMERA_KEYS}, "state": rng.normal(size=(n, C.DIM)).astype(np.float32),
            "action": rng.normal(size=(n, C.DIM)).astype(np.float32), "phase": ["a"] * n,
            "task": "lift the red box with both hands", "kind": kind, "color": "red", "seed": seed}


# ---------------------------------------------------------------- contract
def test_contract_spec():
    assert C.DIM == 16 and len(C.STATE_KEYS) == 16 and len(C.ACTION_NAMES) == 16
    assert C.DATASET_CAMERAS == ("observation.images.camera1", "observation.images.camera2", "observation.images.camera3")
    assert C.CAMERA_KEYS == ("head", "wrist_left", "wrist_right")
    assert C.GI == {"left": 7, "right": 15}


def test_clip_and_check():
    lo, hi = C.limits()
    a = C.clip_action(np.full(C.DIM, 99.0))
    assert np.allclose(a, hi) and np.allclose(C.clip_action(np.full(C.DIM, -99.0)), lo)
    assert C.clip_action(C.rest()).shape == (16,)
    with pytest.raises(ValueError):
        C.check_vec(np.zeros(15))
    with pytest.raises(ValueError):
        C.check_vec(np.r_[np.nan, np.zeros(15)])


def test_rest_inside_limits():
    lo, hi = C.limits()
    r = C.rest()
    assert np.all(r >= lo - 1e-9) and np.all(r <= hi + 1e-9)


# ---------------------------------------------------------------- episode files + export round trip
def test_episode_roundtrip(tmp_path):
    ep = fake_episode()
    p = str(tmp_path / "e.npz")
    V.save_episode(p, ep)
    back = V.load_episode(p)
    assert back["task"] == ep["task"] and back["seed"] == 3 and back["kind"] == "lift"
    assert np.array_equal(back["state"], ep["state"]) and np.array_equal(back["action"], ep["action"])
    for k in C.CAMERA_KEYS:
        assert len(back["images"][k]) == 6
        assert V.unjpeg(back["images"][k][0]).shape == (C.IMG, C.IMG, 3)


def test_lerobot_frames_roundtrip(tmp_path):
    ep = fake_episode(n=5)
    V.save_episode(str(tmp_path / "e.npz"), ep)
    back = V.load_episode(str(tmp_path / "e.npz"))
    frames = list(V.lerobot_frames(back))
    feats = V.lerobot_features()
    assert len(frames) == 5
    assert set(feats) == set(C.DATASET_CAMERAS) | {"observation.state", "action"}
    for fr in frames:
        assert set(fr) == set(feats) | {"task"}
        assert fr["task"] == ep["task"]
        for k, f in feats.items():
            if k.startswith("observation.images"):
                assert fr[k].shape == f["shape"] and fr[k].dtype == np.uint8
            else:
                assert fr[k].shape == f["shape"] and fr[k].dtype == np.float32
    assert np.array_equal(np.stack([f["observation.state"] for f in frames]), ep["state"])
    assert np.array_equal(np.stack([f["action"] for f in frames]), ep["action"])
    # camera order: head -> camera1 ... (JPEG is lossy: compare against the decoded original)
    for t in range(5):
        for k, dk in zip(C.CAMERA_KEYS, C.DATASET_CAMERAS):
            assert np.array_equal(frames[t][dk], V.unjpeg(back["images"][k][t]))
    assert feats["observation.state"]["names"] == list(C.STATE_KEYS)


def test_lerobot_frames_rejects_wrong_dim(tmp_path):
    ep = fake_episode()
    ep["state"] = ep["state"][:, :6]
    ep["action"] = ep["action"][:, :6]
    with pytest.raises(AssertionError):
        list(V.lerobot_frames(ep))


def test_to_lerobot_tool_imports_without_lerobot():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import to_lerobot  # noqa: F401  (lerobot is imported only inside main())


def test_no_isaac_or_lerobot_imports_in_cpu_modules():
    code = ("import sys; sys.path.insert(0, %r)\n"
            "import openarm_bimanual.contract, openarm_bimanual.vla_io, openarm_bimanual.rollout\n"
            "bad = [m for m in sys.modules if m.split('.')[0] in ('omni', 'isaacsim', 'pxr', 'lerobot', 'torch')]\n"
            "print('BAD', bad) if bad else print('CLEAN')\n" % os.path.join(ROOT, "src"))
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True).stdout
    assert out.strip() == "CLEAN", out


# ---------------------------------------------------------------- collection (resumable)
def test_collect_resumable_and_failures(tmp_path):
    out = str(tmp_path / "raw")
    sim = FakeSim(succeed=lambda task: task.color != "green")        # green layouts "fail" in the fake sim
    R.collect(sim, out, "lift", 3, seed0=0, planner=stub_planner, log=lambda *_: None)
    ok, failed = V.scan_done(out, "lift")
    assert len(ok) == 3 and all(s < 1000 for s in ok) and not (ok & failed)
    files = {p: os.path.getmtime(p) for p in glob.glob(out + "/ep_lift_*.npz")}
    assert len(files) == 3 and not glob.glob(out + "/*.tmp.npz")
    # resume asking for 5: keeps the first 3 untouched, tries only unseen seeds
    R.collect(sim, out, "lift", 5, seed0=0, planner=stub_planner, log=lambda *_: None)
    ok2, failed2 = V.scan_done(out, "lift")
    assert len(ok2) == 5 and ok <= ok2 and failed <= failed2
    for p, m in files.items():
        assert os.path.getmtime(p) == m
    # nothing left to do: no new attempts
    n_before = len(glob.glob(out + "/*"))
    R.collect(sim, out, "lift", 5, seed0=0, planner=stub_planner, log=lambda *_: None)
    assert len(glob.glob(out + "/*")) == n_before
    ep = V.load_episode(V.episode_path(out, "lift", sorted(ok2)[0]))
    assert len(ep["state"]) == len(ep["action"]) == len(ep["images"]["head"]) == 12
    assert ep["task"] == R.sample_task("lift", ep["seed"]).instruction()


def test_collect_records_plan_failure(tmp_path):
    from fake_sim import StubPlan
    out = str(tmp_path / "raw")
    n_ok, n_fail = R.collect(FakeSim(), out, "handover", 1, planner=lambda *a, **k: StubPlan(ok=False), max_tries=2,
                             log=lambda *_: None)
    assert n_ok == 0 and n_fail == 2
    assert V.scan_done(out, "handover")[1] == {0, 1}


def test_collect_rejects_eval_seeds(tmp_path):
    with pytest.raises(ValueError):
        R.collect(FakeSim(), str(tmp_path), "lift", 1, seed0=1000, planner=stub_planner)


def test_collect_with_real_expert_lift(tmp_path):
    """One real expert plan (~5 s CPU) through the fake sim: states/actions are 16-D and the plan is recorded."""
    out = str(tmp_path / "raw")
    R.collect(FakeSim(), out, "lift", 1, seed0=0, max_tries=3, log=lambda *_: None)
    ok, _ = V.scan_done(out, "lift")
    assert len(ok) == 1
    ep = V.load_episode(V.episode_path(out, "lift", ok.pop()))
    assert ep["state"].shape[1] == ep["action"].shape[1] == 16 and len(ep["phase"]) == len(ep["state"]) > 100


# ---------------------------------------------------------------- policy server + client
@pytest.fixture
def server():
    backend = V.HoldPolicy()
    srv, url = V.serve_in_thread(backend)
    yield backend, url
    srv.shutdown()


def obs(state=None):
    o = {k: np.full((C.IMG, C.IMG, 3), 80, np.uint8) for k in C.CAMERA_KEYS}
    o["state"] = C.rest(0.5) if state is None else state
    return o


def test_server_client_roundtrip(server):
    backend, url = server
    cl = V.PolicyClient(url)
    cl.reset()
    a, ms = cl.act(obs(), "lift the red box with both hands")
    assert a.shape == (16,) and np.allclose(a, C.rest(0.5)) and ms >= 0
    assert backend.resets == 1
    assert backend.seen[0] == (sorted(C.CAMERA_KEYS), (16,), "lift the red box with both hands")


def test_server_rejects_bad_requests(server):
    import urllib.error
    import urllib.request
    _, url = server
    for payload in ({"head": "x"}, {"state": [0] * 6}):
        req = urllib.request.Request(url + "/act", json.dumps(payload).encode(), {"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req)
        assert e.value.code == 400
    cl = V.PolicyClient(url)
    with pytest.raises(urllib.error.HTTPError):        # 6-D state through the client -> server answers 400
        cl.act(obs(np.zeros(6)), "x")


def test_server_rejects_wrong_dim_action():
    class Bad(V.HoldPolicy):
        def act(self, images, state, task):
            return [0.0] * 6
    import urllib.error
    srv, url = V.serve_in_thread(Bad())
    try:
        with pytest.raises(urllib.error.HTTPError):
            V.PolicyClient(url).act(obs(), "x")
    finally:
        srv.shutdown()


# ---------------------------------------------------------------- evaluation
def test_wilson():
    assert V.wilson(0, 0) == (0.0, 0.0)
    lo, hi = V.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    lo, hi = V.wilson(100, 100)
    assert hi == pytest.approx(1.0, abs=1e-9) and lo == pytest.approx(0.9630, abs=1e-3)
    lo, hi = V.wilson(0, 10)
    assert lo == pytest.approx(0.0, abs=1e-9) and hi == pytest.approx(0.2775, abs=1e-3)


def test_evaluate_expert_baseline_and_json(tmp_path):
    sim = FakeSim(succeed=lambda task: task.color in ("red", "green"))
    pol = R.ExpertPolicy(planner=stub_planner)
    s = R.evaluate(sim, "handover", pol, "expert_test", episodes=8, expert=True, out_dir=str(tmp_path), log=lambda *_: None)
    rows = s["episodes_detail"]
    assert [r["seed"] for r in rows] == list(range(1000, 1008))
    assert s["successes"] == sum(r["success"] for r in rows) and 0 < s["successes"] < 8
    assert s["ci95"][0] <= s["success_rate"] <= s["ci95"][1]
    assert json.load(open(tmp_path / "eval_expert_test.json"))["episodes"] == 8
    assert all(r["steps"] == 12 for r in rows)          # expert plan length drives the episode


def test_evaluate_unseen_colours_and_seed_guard(tmp_path):
    sim = FakeSim()
    s = R.evaluate(sim, "lift", R.ExpertPolicy(planner=stub_planner), "u", episodes=6, colors=T.UNSEEN_COLORS,
                   split="unseen_colors", expert=True, log=lambda *_: None)
    assert {r["color"] for r in s["episodes_detail"]} <= set(T.UNSEEN_COLORS) and s["split"] == "unseen_colors"
    with pytest.raises(ValueError):
        R.evaluate(sim, "lift", None, "bad", episodes=1, first_seed=999)


def test_evaluate_with_vla_client_over_http(server):
    backend, url = server
    sim = FakeSim(succeed=lambda task: True)
    s = R.evaluate(sim, "lift", V.PolicyClient(url), "vla_fake", episodes=2, max_seconds=0.5, log=lambda *_: None)
    assert s["successes"] == 2 and backend.resets == 2
    assert all(r["policy_ms"] is not None for r in s["episodes_detail"])
    assert len(sim.targets) > 0 and all(np.isfinite(t).all() and t.shape == (16,) for t in sim.targets)


def test_sampling_is_deterministic():
    a, b = R.sample_task("handover", 1234), R.sample_task("handover", 1234)
    assert a.color == b.color and np.allclose(a.xy, b.xy) and a.mark == b.mark
