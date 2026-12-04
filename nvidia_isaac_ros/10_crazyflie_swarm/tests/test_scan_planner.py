"""Route planning: coverage with overlap, camera facing the face, geofence / no-fly / shelves, altitude limits,
battery-sized sorties and the split across drones."""
import numpy as np
import pytest
from scan_fixtures import tiny

from crazyflie_swarm.scan import warehouse
from crazyflie_swarm.scan.planner import Grid, Planner, validate


@pytest.fixture(scope="module")
def main_wh():
    return warehouse.load()


@pytest.fixture(scope="module")
def main_planner(main_wh):
    return Planner(main_wh)


def test_every_bay_face_covered_with_overlap(main_wh, main_planner):
    rows, unscannable = main_planner.rows()
    assert not unscannable
    cov = main_planner.coverage(rows)
    assert set(cov) == set(main_wh.bay_ids())                      # every bay of every scanned face
    assert min(cov.values()) >= main_wh.scan["views_per_code"]     # every whole code in >= 2 photos


def test_photos_face_the_shelf_at_standoff(main_wh, main_planner):
    m = main_planner.plan(2)
    photos = [a for ss in m.sorties for s in ss for a in s.actions if a.kind == "photo"]
    assert len(photos) == sum(len(r.stations) for r in m.rows)
    for a in photos:
        f = main_wh.face(a.face)
        look = np.array([np.cos(a.yaw), np.sin(a.yaw), 0])
        assert look @ -f.normal > 0.999                           # camera axis into the face
        assert abs((a.pos - f.center) @ f.normal - main_wh.scan["standoff"]) < 1e-6
        assert main_wh.min_alt <= a.pos[2] <= main_wh.max_alt


@pytest.mark.parametrize("n", [1, 2, 3])
def test_plan_valid_avoids_no_fly_and_fence(main_wh, main_planner, n):
    m = main_planner.plan(n)
    assert validate(main_wh, m, main_planner.grid) == []
    for ss in m.sorties:
        for s in ss:
            pts = [a.pos for a in s.actions if a.pos is not None and a.kind != "land"]
            for a, b in zip(pts, pts[1:]):
                for t in np.linspace(0, 1, 30):
                    p = a + (b - a) * t
                    assert not main_wh.in_no_fly(p[:2], main_wh.drone_radius), (s.drone, p)
                    assert not main_wh.in_shelf(p[:2], main_wh.drone_radius), (s.drone, p)


def test_transit_routes_around_no_fly_zone():
    """No-fly wall across the room with a gap: the straight line is blocked, A* must go through the gap."""
    wh = warehouse.load(tiny(no_fly={"wall": {"center": [2.0, 1.6], "size": [0.2, 3.2]}}))
    g = Grid(wh)
    a, b = np.array([1.0, 1.0, 1.0]), np.array([3.0, 1.0, 1.0])
    assert not g.segment_free(a, b)
    pl = Planner(wh, grid=g)
    acts = pl.transit(a, b, 0.0, 0.0)
    pts = [a] + [x.pos for x in acts]
    assert all(g.segment_free(p, q) for p, q in zip(pts, pts[1:]))
    assert max(p[1] for p in pts) > 3.2 - 0.05                   # went round the end of the wall
    assert np.allclose(pts[-1], b)


def test_labels_below_min_alt_are_unscannable_not_flown():
    wh = warehouse.load(tiny(min_alt=0.5))                          # level 1 labels at 0.35 m
    pl = Planner(wh)
    m = pl.plan(1)
    assert set(m.unscannable) == {"S.front.1.1", "S.front.2.1", "S.back.1.1", "S.back.2.1"}
    assert any("altitude" in w for w in m.warnings)
    assert validate(wh, m, pl.grid) == []


def test_battery_split_into_sorties_within_budget():
    wh = warehouse.load(tiny(battery={"flight_time_s": 60, "reserve_frac": 0.25, "swap_s": 30}))
    pl = Planner(wh)
    m = pl.plan(1)
    budget = 60 * 0.75
    assert len(m.sorties[0]) >= 2
    assert all(s.est_s <= budget + 1e-6 for s in m.sorties[0])
    n_ph = sum(a.kind == "photo" for s in m.sorties[0] for a in s.actions)
    assert n_ph == sum(len(r.stations) for r in m.rows)              # nothing dropped by the split
    assert m.est_s == pytest.approx(sum(s.est_s for s in m.sorties[0]) + 30 * (len(m.sorties[0]) - 1))
    for s in m.sorties[0]:                                          # every sortie starts and ends on the pad spot
        assert s.actions[0].kind == "takeoff" and s.actions[-1].kind == "land"
        assert np.allclose(s.actions[-1].pos[:2], wh.pad[0])


def test_more_drones_less_time_balanced(main_planner):
    t = [main_planner.plan(n).est_s for n in (1, 2, 3)]
    assert t[0] > t[1] > t[2]
    m = main_planner.plan(3)
    per = [m.drone_time(i) for i in range(3)]
    assert max(per) < 1.3 * min(per)


def test_too_close_standoff_rejected_and_aideck_warning():
    with pytest.raises(ValueError):
        Planner(warehouse.load(tiny(scan={"standoff": 0.08})))
    pl = Planner(warehouse.load(tiny(camera="aideck")))
    assert any("unreliable" in w for w in pl.warnings)
