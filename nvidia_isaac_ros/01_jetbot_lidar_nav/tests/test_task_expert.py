"""Layout sampler, judge, analytic lidar, planner and the scripted expert, on the CPU fake simulator."""
import math

import numpy as np

from jetbot_nav import contract as C
from jetbot_nav import expert as E
from jetbot_nav import fake_sim as F
from jetbot_nav import task as T


def layouts(n, world=0, run=0):
    return [T.sample_layout(C.train_rng(run, k), world) for k in range(n)]


def test_layouts_are_free_spaced_and_reproducible():
    for lay in layouts(25):
        static = T.static_aabbs(lay["world"])
        pts = list(lay["boxes"].values())
        assert sorted(lay["boxes"]) == sorted(C.COLOURS) and lay["colour"] in C.COLOURS
        for p in pts:
            assert all(T.dist_to_aabb(p, b) > 0.45 for b in static)
        assert all(math.dist(p, q) > 1.0 for i, p in enumerate(pts) for q in pts[i + 1:])
        assert all(math.dist(lay["start"][:2], p) > 1.0 for p in pts)
        assert T.judge(lay, lay["start"][:2]) == "running"
    a, b = T.sample_layout(C.train_rng(3, 4), 1), T.sample_layout(C.train_rng(3, 4), 1)
    assert a == b and a != T.sample_layout(C.train_rng(3, 5), 1)


def test_all_three_colours_get_chosen_and_phrasings_vary():
    ls = layouts(60)
    assert {l["colour"] for l in ls} == set(C.COLOURS)
    assert {l["template"] for l in ls} == set(range(len(C.TRAIN_TEMPLATES)))


def test_judge_outcomes():
    lay = layouts(1)[0]
    tgt, other = lay["colour"], next(c for c in lay["boxes"] if c != lay["colour"])
    near = lambda c: (lay["boxes"][c][0] + 0.5, lay["boxes"][c][1])  # noqa: E731  (inside SUCCESS_R, outside the box)
    assert T.judge(lay, near(tgt)) in ("success", "collision")        # a wall may be right behind the box
    assert T.judge(lay, lay["boxes"][other]) == "collision"           # inside a box
    assert T.judge(lay, (-5.0, 0.0)) == "collision"                   # on the west wall


def test_lidar_matches_geometry_and_pooling():
    lay = layouts(1)[0]
    r = T.lidar_ranges(lay, (-2.0, 0.0, 0.0))
    assert r.shape == (36,) and r.min() >= 0.05 and r.max() <= C.LIDAR_MAX_R + 1e-9
    # a robot facing a wall from 1 m sees ~1 m straight ahead (bins 0 and 35 straddle forward)
    empty = {"world": 0, "boxes": {}, "colour": ""}
    ahead = T.lidar_ranges(empty, (4.0, -3.0, 0.0), aabbs=[(4.925, -4.2, 5.075, 4.2)])  # east wall 0.925 m ahead
    assert abs(ahead[0] - 0.925) < 0.02 and abs(ahead[35] - 0.925) < 0.05
    assert ahead[18] == C.LIDAR_MAX_R                                  # nothing behind


def test_velocity_from_poses():
    v, w = T.velocity((0, 0, 0), (0.03, 0, 0.05), 0.1)
    assert abs(v - 0.3) < 1e-9 and abs(w - 0.5) < 1e-9
    v, _ = T.velocity((0, 0, math.pi / 2), (0, 0.03, math.pi / 2), 0.1)
    assert abs(v - 0.3) < 1e-9


def test_planner_routes_around_obstacles():
    from jetbot_nav import planner
    g = planner.Grid((-3, -3, 3, 3), [(-0.2, -3, 0.2, 1.0)], [], 0.25)    # a wall with a gap at the top
    p = planner.find_path(g, (-2, -2), (2, -2), 0.3)
    assert p is not None and max(q[1] for q in p) > 1.2                   # had to go round the top
    assert planner.find_path(planner.Grid((-3, -3, 3, 3), [(-0.2, -3, 0.2, 3)], [], 0.25), (-2, 0), (2, 0), 0.3) is None


def test_expert_succeeds_on_nearly_all_layouts_and_never_picks_the_wrong_box():
    sim, out = F.FakeNavSim(), []
    for lay in layouts(40, world=0) + layouts(10, world=3, run=1):
        sim.reset(lay)
        ex = E.Expert(lay)
        while sim.status() == "running":
            sim.step(*ex.act(sim.observe()))
        out.append(sim.status())
    assert out.count("success") >= 0.95 * len(out), {s: out.count(s) for s in set(out)}
    assert "wrong_box" not in out


def test_expert_commands_stay_inside_limits():
    sim = F.FakeNavSim()
    lay = layouts(1)[0]
    sim.reset(lay)
    ex = E.Expert(lay)
    for _ in range(60):
        v, w = ex.act(sim.observe())
        assert C.V_MIN <= v <= C.V_MAX and abs(w) <= C.W_MAX
        sim.step(v, w)


def test_ppo_expert_adapter_with_a_stub_network():
    seen = []

    def net(o):
        seen.append(o.shape)
        return np.array([1.0, 0.0], np.float32)       # "full speed ahead"

    sim, lay = F.FakeNavSim(), layouts(1)[0]
    sim.reset(lay)
    ex = E.PPOExpert(lay, net)
    v, w = ex.act(sim.observe())
    assert seen == [(41,)] and abs(v - C.V_MAX) < 1e-6 and w == 0.0       # 41 = the PPO observation size


def test_fake_camera_shows_the_box_in_the_right_place():
    lay = {"world": 0, "boxes": {"red": (3.0, 1.0), "green": (9, 9), "blue": (9, -9)}, "colour": "red", "template": 0}
    img = F.render(lay, (0.0, 0.0, 0.0))
    red = (np.abs(img.astype(int) - np.array([216, 20, 15])).sum(-1) < 30)
    cols = np.nonzero(red.any(0))[0]
    assert len(cols) > 5 and cols.mean() < C.IMG / 2                      # box is to the left (y > 0) of the heading
    assert not (np.abs(F.render(lay, (0.0, 0.0, math.pi)).astype(int) - np.array([216, 20, 15])).sum(-1) < 30).any()


def test_camera_mount_looks_along_robot_x_with_z_up():
    m = np.array(T.forward_camera_rows((0.06, 0.0, 0.1)))
    fwd = np.array([0.0, 0.0, -1.0, 0.0]) @ m          # USD camera looks down -z (row-vector convention)
    up = np.array([0.0, 1.0, 0.0, 0.0]) @ m
    right = np.array([1.0, 0.0, 0.0, 0.0]) @ m
    assert np.allclose(fwd[:3], [1, 0, 0]) and np.allclose(up[:3], [0, 0, 1]) and np.allclose(right[:3], [0, -1, 0])
    assert np.isclose(np.linalg.det(m[:3, :3]), 1.0)   # a proper rotation, not a mirror


def test_visible_needs_field_of_view_and_a_clear_line():
    lay = {"world": 0, "boxes": {"red": (3.0, 0.0), "green": (9.0, 9.0), "blue": (9.0, -9.0)}, "colour": "red", "template": 0}
    assert T.visible(lay, (-2.0, 0.0, 0.0))                       # straight ahead, nothing in between
    assert not T.visible(lay, (-2.0, 0.0, math.pi))               # behind the robot
    assert not T.visible(lay, (-2.0, 0.0, 1.0))                   # 57 deg off the heading: outside the 90 deg view
    lay["boxes"]["green"] = (0.5, 0.0)                          # another pillar right in the line of sight
    assert not T.visible(lay, (-2.0, 0.0, 0.0))


def test_expert_searches_until_the_target_is_in_view_then_drives():
    sim, checked = F.FakeNavSim(), 0
    for lay in layouts(30):
        if T.visible(lay, lay["start"]):
            continue
        sim.reset(lay)
        ex = E.Expert(lay)
        first = ex.act(sim.observe())
        assert first[0] == 0.0 and first[1] > 0.0                   # spins left in place, does not head for the hidden pillar
        sim.reset(lay)
        ex = E.Expert(lay)
        moved = False
        while sim.status() == "running":
            v, w = ex.act(sim.observe())
            if v > 0.01 and not moved:
                moved = True
                assert ex.found and (T.visible(lay, sim.pose) or ex.searched >= 2 * math.pi)
            sim.step(v, w)
        assert sim.status() == "success"
        checked += 1
        if checked == 3:
            break
    assert checked == 3
