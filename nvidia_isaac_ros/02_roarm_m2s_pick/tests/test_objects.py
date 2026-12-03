"""CPU tests for the objects task: catalog, scene sampling, splits, grasp geometry, expert reachability.

  python -m pytest tests          (numpy, scipy; expert tests import scene -> pxr, skipped if missing)
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from roarm import kinematics as K  # noqa: E402
from roarm import objects as O  # noqa: E402

CAT, HELD = O.load_catalog()


def test_catalog():
    assert len(CAT) >= 12
    for n, e in CAT.items():
        assert e["support"].shape[1] == 3 and np.isfinite(e["support"]).all(), n
        assert np.allclose(e["support"].max(0) + e["support"].min(0), 0, atol=2e-3), f"{n} frame not centred"
        if e["kind"] == "ycb":
            assert os.path.exists(os.path.join(O.ROOT, e["usd"])), n
    assert set(HELD) <= set(CAT)


def test_episodes_valid_and_split_clean():
    rng = np.random.default_rng(0)
    targets = set()
    for _ in range(300):
        ep = O.sample_episode(CAT, HELD, rng, split="train")
        O.check_train_episode(ep["target"], ep["template"], HELD)
        assert ep["target"] in ep["layout"] and 3 <= len(ep["layout"]) <= 5
        assert any(a in ep["task"] for a in CAT[ep["target"]]["aliases"])
        pts = [O.world_points(CAT[n], *pq) for n, pq in ep["layout"].items()]
        for i in range(len(pts)):
            assert np.linalg.norm(pts[i][:, :2], axis=1).min() >= O.BASE_CLEAR - 1e-9
            for j in range(i):
                d = np.linalg.norm(pts[i][:, None, :2] - pts[j][None, :, :2], axis=2).min()
                assert d >= O.GAP - 1e-9
        targets.add(ep["target"])
    assert targets == set(CAT) - set(HELD), "every non-held-out object is a training target"
    for _ in range(30):
        assert O.sample_episode(CAT, HELD, rng, split="unseen_object")["target"] in HELD
        assert O.sample_episode(CAT, HELD, rng, split="unseen_phrasing")["template"] in O.EVAL_ONLY_TEMPLATES
    with pytest.raises(ValueError):
        O.check_train_episode(HELD[0], O.TEMPLATES[0], HELD)


def test_claw_zone_kept_clear():
    rng = np.random.default_rng(4)
    for _ in range(80):
        ep = O.sample_episode(CAT, HELD, rng)
        t = ep["target"]
        zone = O.claw_zone(CAT[t], *ep["layout"][t])
        for n, pq in ep["layout"].items():
            if n != t:
                assert not O.in_zone(O.world_points(CAT[n], *pq), zone), (t, n)


def test_confusable_distractors_common():
    rng = np.random.default_rng(1)
    hits = n = 0
    for _ in range(200):
        ep = O.sample_episode(CAT, HELD, rng)
        g = set(CAT[ep["target"]].get("groups", []))
        if any(g & set(CAT[k].get("groups", [])) for k in ep["layout"] if k != ep["target"]):
            hits += 1
        n += 1
    assert hits / n > 0.6


def test_grasp_geometry_matches_cube_formula():
    e = CAT["red cube"]
    for az in (-0.6, 0.0, 0.4):
        for yaw in (0.0, 0.3, -0.5):
            jaw = np.array([-np.sin(az), np.cos(az)])
            geo = O.grasp_geometry(e, [0.2, 0.0, 0.018], O.yaw_quat(az + yaw), jaw)
            assert geo["y_off"] == pytest.approx(K.grasp_offset(az + yaw, az, 0.035), abs=1e-4)
            assert np.allclose(geo["xy"], [0.2, 0.0], atol=1e-6)


def test_every_target_fits_the_claw():
    for n, e in CAT.items():
        geo = O.grasp_geometry(e, [0.2, 0, O.rest_z(e)], O.yaw_quat(0.0), [0, 1.0])
        assert geo["width"] <= O.CLAW_MAX_WIDTH + 1e-6, (n, geo["width"])


def test_expert_reaches_every_grasp():
    pytest.importorskip("pxr")
    from roarm import expert
    rng = np.random.default_rng(2)
    worst = 0.0
    for _ in range(60):
        ep = O.sample_episode(CAT, HELD, rng)
        e = CAT[ep["target"]]
        pos, quat = ep["layout"][ep["target"]]
        g, y_off, geo = expert.object_grasp(e, pos, quat)
        for p in (g, g + [0, 0, 0.07], g + [0, 0, 0.10]):
            _, err = K.ik_grasp(p, q0=None, y_off=y_off)
            worst = max(worst, err)
        assert geo["width"] + 0.006 < 0.062, ep["target"]     # opened claw ~6.2 cm
    assert worst < 3e-3, worst


def test_plan_object_ends_over_tray():
    pytest.importorskip("pxr")
    from roarm import expert
    rng = np.random.default_rng(3)
    ep = O.sample_episode(CAT, HELD, rng)
    e = CAT[ep["target"]]
    q0 = np.array([0.0, -0.2, 1.6, 0.0])
    traj, phase = [], 0          # 0 before opening, 1 opened, 2 closed on the object, 3 released
    for q in expert.plan_object(q0, e, *ep["layout"][ep["target"]], rng=rng):
        traj.append(q)
        if (phase in (0, 2) and q[3] > 0.9) or (phase == 1 and q[3] < 0.05):
            phase += 1
        if phase == 3:
            break
    _, y_off, _ = expert.object_grasp(e, *ep["layout"][ep["target"]])
    p = K.grasp_point(traj[-1], 0.012, y_off)
    assert O.in_tray([p[0], p[1], 0.0]), p
