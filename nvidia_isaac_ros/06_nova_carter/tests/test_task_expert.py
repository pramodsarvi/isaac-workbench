"""Layout sampler, judge, planner and the scripted expert, on the CPU fake simulator."""
import math

import numpy as np

from nova_carter import contract as C
from nova_carter import expert as E
from nova_carter import fake_sim as F
from nova_carter import task as T


def layouts(n, world=0, run=0):
    return [T.sample_layout(C.train_rng(run, k), world) for k in range(n)]


def test_layouts_are_free_spaced_and_reproducible():
    for lay in layouts(25):
        static = T.static_aabbs(lay["world"])
        pts = list(lay["boxes"].values())
        assert sorted(lay["boxes"]) == sorted(C.COLOURS) and lay["colour"] in C.COLOURS
        for p in pts:
            assert all(T.dist_to_aabb(p, b) > T.BOX_SIZE / 2 + 0.8 for b in static)
        assert all(math.dist(p, q) > 2.5 for i, p in enumerate(pts) for q in pts[i + 1:])
        assert all(math.dist(lay["start"][:2], p) > 2.0 for p in pts)
        assert T.judge(lay, lay["start"][:2]) == "running"
    a, b = T.sample_layout(C.train_rng(3, 4), 1), T.sample_layout(C.train_rng(3, 4), 1)
    assert a == b and a != T.sample_layout(C.train_rng(3, 5), 1)


def test_all_three_colours_get_chosen_and_phrasings_vary():
    ls = layouts(60)
    assert {l["colour"] for l in ls} == set(C.COLOURS)
    assert {l["template"] for l in ls} == set(range(len(C.TRAIN_TEMPLATES)))


def test_arena_worlds_differ_only_in_crates():
    w0, w1 = T.static_aabbs(0), T.static_aabbs(1)
    assert w0[:4] == w1[:4] and w0[4:] != w1[4:] and len(w0) == 4 + len(T.CRATES)
    assert T.static_aabbs(0) == w0                                   # deterministic per world


def test_judge_outcomes():
    lay = layouts(1)[0]
    tgt = lay["colour"]
    other = next(c for c in lay["boxes"] if c != tgt)
    tx, ty = lay["boxes"][tgt]
    ok = T.Judge(lay)
    assert T.judge(lay, lay["start"][:2]) == "running"
    assert T.judge(lay, lay["boxes"][other]) == "collision"          # inside a pillar
    assert T.judge(lay, (T.ARENA[0], 0.0)) == "collision"            # on the west wall
    # a point 0.9 m from the target's centre that touches nothing is a success
    for ang in np.linspace(0, 2 * math.pi, 16, endpoint=False):
        p = (tx + 0.9 * math.cos(ang), ty + 0.9 * math.sin(ang))
        if all(T.dist_to_aabb(p, b) >= T.ROBOT_R for b in ok.all) and all(math.dist(p, q) >= T.SUCCESS_R for c, q in lay["boxes"].items() if c != tgt):
            assert ok(p) == "success"
            break
    else:
        raise AssertionError("no free approach point found")


def test_velocity_from_poses():
    v, w = T.velocity((0, 0, 0), (0.06, 0, 0.05), 0.1)
    assert abs(v - 0.6) < 1e-9 and abs(w - 0.5) < 1e-9
    v, _ = T.velocity((0, 0, math.pi / 2), (0, 0.06, math.pi / 2), 0.1)
    assert abs(v - 0.6) < 1e-9


def test_planner_routes_around_obstacles():
    from nova_carter import planner
    g = planner.Grid((-3, -3, 3, 3), [(-0.2, -3, 0.2, 1.0)], [], 0.25)    # a wall with a gap at the top
    p = planner.find_path(g, (-2, -2), (2, -2), 0.3)
    assert p is not None and max(q[1] for q in p) > 1.2                   # had to go round the top
    assert planner.find_path(planner.Grid((-3, -3, 3, 3), [(-0.2, -3, 0.2, 3)], [], 0.25), (-2, 0), (2, 0), 0.3) is None


def test_expert_succeeds_on_nearly_all_layouts_and_never_picks_the_wrong_pillar():
    sim, out = F.FakeNavSim(), []
    for lay in layouts(40, world=0) + layouts(15, world=3, run=1):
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


def test_fake_camera_shows_the_pillar_in_the_right_place():
    lay = {"world": 0, "boxes": {"red": (4.0, 1.5), "green": (9, 9), "blue": (9, -9)}, "colour": "red", "template": 0}
    img = F.render(lay, (0.0, 0.0, 0.0))
    is_red = lambda im: (np.abs(im.astype(int) - np.array([216, 20, 15])).sum(-1) < 30)  # noqa: E731
    cols = np.nonzero(is_red(img).any(0))[0]
    assert len(cols) > 5 and cols.mean() < C.IMG / 2                      # pillar is to the left (y > 0) of the heading
    assert not is_red(F.render(lay, (0.0, 0.0, math.pi))).any()           # behind the robot


def test_camera_mount_looks_along_robot_x_with_z_up():
    m = np.array(T.forward_camera_rows(T.CAM_POS))
    fwd, up, right = (np.array(v) @ m for v in ([0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]))
    assert np.allclose(fwd[:3], [1, 0, 0]) and np.allclose(up[:3], [0, 0, 1]) and np.allclose(right[:3], [0, -1, 0])
    assert np.isclose(np.linalg.det(m[:3, :3]), 1.0)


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
