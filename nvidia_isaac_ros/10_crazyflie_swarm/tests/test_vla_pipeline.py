"""Contract, env, expert, collection (resumable), dataset conversion, HTTP protocol, statistics. numpy + PIL only."""
import json
import os
import urllib.error

import numpy as np
import pytest

from crazyflie_swarm.vla import contract as C, dataset as D, protocol as P
from crazyflie_swarm.vla.env import MockCfEnv
from crazyflie_swarm.vla.expert import ExpertActor
from crazyflie_swarm.vla.runner import collect, jpeg_pack, jpeg_unpack, run_episode, summarize, wilson
from crazyflie_swarm.vla.safety import Governor


def test_task_text_and_colour_parsing():
    for c in C.COLOURS:
        for h in (False, True):
            for i in range(5):
                assert C.parse_colour(C.task_text(c, i, h)) == c
    assert C.parse_colour("do a backflip") is None
    assert not set(C.TEMPLATES_TRAIN) & set(C.TEMPLATES_HELDOUT)


def test_env_is_deterministic_and_observation_matches_contract():
    a, b = MockCfEnv(), MockCfEnv()
    assert a.reset(7) == b.reset(7)
    oa, ob = a.observe(), b.observe()
    assert oa["image"].shape == (C.IMG, C.IMG, 3) and oa["image"].dtype == np.uint8
    assert oa["state"].shape == (C.STATE_DIM,) and oa["state"].dtype == np.float32
    assert np.array_equal(oa["image"], ob["image"])
    for c, rgb in C.COLOURS.items():                                  # every marker is visible in the image
        assert np.all(oa["image"] == rgb, axis=-1).sum() > 100
    assert np.hypot(oa["state"][3], oa["state"][4]) == pytest.approx(1.0, abs=1e-5) and oa["state"][8] == pytest.approx(1.0, abs=1e-3)


def test_markers_are_apart_and_inside_arena():
    env = MockCfEnv()
    for s in range(30):
        env.reset(s)
        pts = list(env.markers.values())
        assert all(env.fence.inside(p, env.fence.margin + 0.5) and not env.fence.in_no_fly(p, env.fence.clearance + 0.3) for p in pts)
        assert all(np.linalg.norm(p - q) > 1.3 for i, p in enumerate(pts) for q in pts[i + 1:])
        assert C.parse_colour(env.task) == env.target


def test_expert_succeeds_through_the_governor():
    env, rows = MockCfEnv(), []
    for s in range(1000, 1030):
        rows.append(run_episode(env, ExpertActor(), Governor(), C, s))
    assert sum(r["success"] for r in rows) >= 29, [r["reason"] for r in rows]
    assert not any(r["aborted"] for r in rows)


def test_wilson_interval():
    assert wilson(0, 0) == (0.0, 0.0)
    lo, hi = wilson(10, 10); assert lo == pytest.approx(0.7225, abs=1e-3) and hi == 1.0
    lo, hi = wilson(5, 10); assert (lo, hi) == (pytest.approx(0.2366, abs=1e-3), pytest.approx(0.7634, abs=1e-3))
    lo, hi = wilson(0, 20); assert lo == 0.0 and hi == pytest.approx(0.161, abs=2e-3)


def test_summarize_counts_and_ci():
    rows = [{"seed": i, "task": "t", "target": "red", "success": i < 6, "reason": "success" if i < 6 else "timeout", "steps": 10,
             "safety_steps": 1 if i == 0 else 0, "flags": {"rate": 1} if i == 0 else {}, "aborted": False} for i in range(10)]
    s = summarize(rows, "x", "expert")
    assert (s["successes"], s["episodes"]) == (6, 10) and s["ci95"][0] < 0.6 < s["ci95"][1]
    assert s["reasons"] == {"success": 6, "timeout": 4} and s["safety"]["flag_counts"] == {"rate": 1}
    assert s["safety"]["episodes_with_intervention"] == 1 and s["by_target"]["red"]["episodes"] == 10
    json.dumps(s)


def test_jpeg_pack_roundtrip():
    imgs = [np.random.default_rng(i).integers(0, 255, (32, 32, 3), dtype=np.uint8) for i in range(3)]
    buf, off = jpeg_pack(imgs)
    out = jpeg_unpack(buf, off)
    assert len(out) == 3 and out[0].shape == (32, 32, 3)


def _collect(path, n, seed0=0):
    return collect(MockCfEnv(), ExpertActor(), Governor(), C, str(path), n, seed0, log=lambda *a: None)


def test_collect_is_resumable_and_never_reuses_a_seed(tmp_path):
    out = tmp_path / "run0"
    _collect(out, 3)
    first = sorted(os.listdir(out))
    stamp = {f: os.path.getmtime(out / f) for f in first if f.startswith("ep_")}
    assert [f for f in first if f.startswith("ep_")] == [f"ep_{i:05d}.npz" for i in range(3)]
    _collect(out, 3)                                                  # nothing left to do: no new files, none rewritten
    assert {f: os.path.getmtime(out / f) for f in os.listdir(out) if f.startswith("ep_")} == stamp
    _collect(out, 5)                                                  # continue to 5
    eps = sorted(f for f in os.listdir(out) if f.startswith("ep_"))
    assert len(eps) == 5
    seeds = [int(np.load(out / f)["seed"]) for f in eps]
    assert len(set(seeds)) == 5 and all(s < C.TRAIN_SEED_LIMIT for s in seeds)
    os.remove(out / "progress.json")                                  # lost progress file: still no seed reuse
    _collect(out, 7)
    seeds = [int(np.load(out / f)["seed"]) for f in sorted(os.listdir(out)) if f.startswith("ep_")]
    assert len(seeds) == 7 and len(set(seeds)) == 7
    assert not [f for f in os.listdir(out) if f.startswith(".tmp")]


def test_collect_refuses_evaluation_seeds(tmp_path):
    with pytest.raises(SystemExit):
        _collect(tmp_path / "r", 5, seed0=C.TRAIN_SEED_LIMIT)


def test_dataset_conversion_roundtrip(tmp_path):
    _collect(tmp_path / "run0", 2)
    files = D.list_episodes(str(tmp_path))
    assert len(files) == 2
    ep = D.load_episode(files[0], C)
    T = len(ep["images"])
    assert ep["state"].shape == (T, C.STATE_DIM) and ep["action"].shape == (T, C.ACTION_DIM) and C.parse_colour(ep["task"])
    fr = list(D.frames(ep, C))
    assert len(fr) == T and set(fr[0]) == {C.IMAGE_KEY, "observation.state", "action", "task"}
    f = D.features(C)
    assert f["observation.state"]["shape"] == (9,) and f["action"]["names"] == ["vx", "vy", "vz", "yaw_rate"] and f[C.IMAGE_KEY]["shape"] == (256, 256, 3)
    assert np.all(np.abs(ep["action"]) <= np.array([C.VLA_LIMITS[k][1] for k in C.ACTION_KEYS]) + 1e-6)   # demos are governed commands
    D.check_no_eval_seeds([ep["seed"]], C)
    with pytest.raises(ValueError):
        D.check_no_eval_seeds([5, 1000], C)


def test_dataset_rejects_corrupt_episode(tmp_path):
    _collect(tmp_path / "run0", 1)
    f = D.list_episodes(str(tmp_path))[0]
    e = dict(np.load(f)); e["action"] = e["action"][:, :2]
    bad = tmp_path / "ep_bad.npz"; np.savez(bad, **e)
    with pytest.raises(ValueError):
        D.load_episode(str(bad), C)
    e = dict(np.load(f)); e["action"] = np.full_like(e["action"], np.nan)
    np.savez(bad, **e)
    with pytest.raises(ValueError):
        D.load_episode(str(bad), C)


# ----------------------------------------------------------------------------------------------- HTTP protocol
def _server(act):
    state = {"resets": 0}
    srv, url = P.serve_in_thread(P.make_handler(act, lambda: state.__setitem__("resets", state["resets"] + 1), C.STATE_DIM))
    return srv, url, state


def _obs():
    env = MockCfEnv(); env.reset(1)
    return env.observe()


def test_http_roundtrip_and_reset():
    seen = {}
    def act(image, state, task):
        seen.update(image=image, state=state, task=task); return [0.3, 0.0, 0.1, -0.2]
    srv, url, state = _server(act)
    try:
        actor = P.HttpActor(url, C.ACTION_DIM)
        obs = _obs()
        actor.reset()
        a = actor.act(obs, "fly to the red marker")
        assert np.allclose(a, [0.3, 0, 0.1, -0.2]) and state["resets"] == 1 and actor.errors == 0
        assert np.array_equal(seen["image"], obs["image"]) and seen["task"] == "fly to the red marker"
        assert np.allclose(seen["state"], obs["state"])
    finally:
        srv.shutdown()


@pytest.mark.parametrize("answer", [[float("nan"), 0, 0, 0], [0.1, 0.2], [1, 2, 3]])
def test_bad_server_answers_become_no_command(answer):
    srv, url, _ = _server(lambda *a: answer)
    try:
        actor = P.HttpActor(url, C.ACTION_DIM)
        assert actor.act(_obs(), "x") is None and actor.errors == 1
    finally:
        srv.shutdown()


def test_server_down_is_no_command_and_governor_stops():
    actor = P.HttpActor("http://127.0.0.1:9", C.ACTION_DIM, timeout=0.5)
    assert actor.act(_obs(), "x") is None and actor.errors == 1
    env = MockCfEnv()
    r = run_episode(env, actor, Governor(), C, 1000, max_steps=40)
    assert not r["success"] and "stale" in r["flags"] and r["aborted"]
    assert "latched:link_lost" in r["flags"] and np.allclose(env.v[:2], 0, atol=0.1) and env.v[2] < -0.1   # hovered, then landed in place


def test_server_rejects_malformed_requests():
    srv, url, _ = _server(lambda *a: [0, 0, 0, 0])
    try:
        for payload in ({"image": "zz", "state": [0] * 9, "task": "t"}, {"image": P.encode_png(_obs()["image"]), "state": [0] * 3, "task": "t"}):
            import urllib.request
            req = urllib.request.Request(url + "/act", json.dumps(payload).encode(), {"Content-Type": "application/json"})
            with pytest.raises(urllib.error.HTTPError) as ei:
                urllib.request.urlopen(req)
            assert ei.value.code == 400
    finally:
        srv.shutdown()


def _pixel_policy(image, state, task):
    """A 'VLA' that sees only what the real one sees (image, state, text): find the named colour in the image."""
    rgb = np.array(C.COLOURS[C.parse_colour(task)])
    ys, xs = np.nonzero(np.all(image == rgb, axis=-1))
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.5]
    x0, x1, y0, y1 = ROOM_BOUNDS
    n = image.shape[0]
    wx = x0 + (xs.mean() + 0.5) / n * (x1 - x0)
    wy = y1 - (ys.mean() + 0.5) / n * (y1 - y0)
    d = np.array([wx - state[0], wy - state[1]])
    dist = np.hypot(*d)
    v = d / max(dist, 1e-9) * min(0.4, dist)                 # straight line, ignores the no-fly column: the governor must stop it
    return [float(v[0]), float(v[1]), float(np.clip(C.TARGET_Z - state[2], -0.25, 0.25)), 0.0]


ROOM_BOUNDS = C.ROOM["bounds"]


def test_end_to_end_over_http_with_an_image_only_policy():
    """Seeds whose straight line is clear must succeed; the others (line crosses the no-fly column) must never violate it."""
    srv, url, _ = _server(_pixel_policy)
    try:
        env, actor, clear, blocked = MockCfEnv(), P.HttpActor(url, C.ACTION_DIM), [], []
        for s in range(1000, 1024):
            r = run_episode(env, actor, Governor(), C, s)
            env.reset(s)
            straight = env.fence.segment_clear(env._pose()[0][:2], env.markers[env.target], env.fence.clearance + 0.1)
            (clear if straight else blocked).append(r)
        assert len(clear) >= 6 and len(blocked) >= 3
        assert sum(r["success"] for r in clear) >= len(clear) - 1, [r["reason"] for r in clear]
        assert all(r["reason"] not in ("no_fly_violation", "out_of_bounds", "crashed") for r in clear + blocked)
        assert actor.errors == 0 and clear[0]["policy_ms"] >= 0
    finally:
        srv.shutdown()


def test_adversarial_server_over_http_stays_in_arena():
    srv, url, _ = _server(lambda *a: [9, 9, 9, 9])
    try:
        env, actor = MockCfEnv(), P.HttpActor(url, C.ACTION_DIM)
        for s in range(1000, 1004):
            r = run_episode(env, actor, Governor(), C, s)
            assert r["reason"] not in ("out_of_bounds", "no_fly_violation", "crashed") and not r["success"]
    finally:
        srv.shutdown()
