"""Mock end-to-end missions on the tiny warehouse: numpy dynamics + CascadedPID per drone, rendered photos, QR
decode, report. Also low-battery return, LAND ALL, E-STOP, multi-drone separation."""
import sys

import numpy as np
import pytest
from scan_fixtures import TRUTH, tiny

from crazyflie_swarm.scan import warehouse
from crazyflie_swarm.scan.backends import MockSwarm
from crazyflie_swarm.scan.planner import Planner
from crazyflie_swarm.scan.runner import Runner


def mission(n=1, cfg=None, drain=1.0, stop=None, max_t=900):
    wh = warehouse.load(cfg or tiny())
    pl = Planner(wh)
    m = pl.plan(n)
    b = MockSwarm(wh, n, drain=drain, seed=n)
    r = Runner(wh, b, m, pl)
    rep = r.run(max_t=max_t, stop=(lambda: stop(r)) if stop else None)
    return wh, m, b, r, rep


def seen(rep):
    return {r["sku"]: r["seen"] for r in rep["rows"] if r["seen"]}


def assert_flown_path_safe(wh, r):
    for tr in r.trace:
        for p in tr:
            if p[2] < 0.15:
                continue
            assert wh.inside_fence(p[:2], wh.geofence_margin * 0.5), p
            assert not wh.in_no_fly(p[:2], wh.drone_radius), p
            assert not wh.in_shelf(p[:2], wh.drone_radius), p
            assert p[2] <= wh.max_alt + 0.1


@pytest.fixture(scope="module")
def single():
    return mission(1)


def test_single_drone_end_to_end(single):
    wh, m, b, r, rep = single
    assert rep["mission"]["aborted"] is None and not rep["partial"]
    assert seen(rep) == TRUTH
    st = {x["sku"]: x["status"] for x in rep["rows"]}
    assert st == {"bolts": "ok", "pallet wrap": "ok", "gloves": "ok", "tape": "missing", "glue": "unexpected"}
    assert rep["coverage"]["bays_scanned"] == rep["coverage"]["bays_total"] == 8
    assert rep["mission"]["photos"] == rep["mission"]["photos_planned"]
    assert all(b.landed(i) for i in range(b.n))
    assert np.linalg.norm(b.true_pose(0)[0][:2] - wh.pad[0]) < 0.1          # back on its pad spot
    assert_flown_path_safe(wh, r)


def test_time_estimate_matches_mock_flight(single):
    _, m, _, r, rep = single
    assert 0.75 * m.est_s <= rep["mission"]["flight_s"] <= 1.25 * m.est_s, (rep["mission"]["flight_s"], m.est_s)


def test_two_drones_keep_separation():
    wh, m, b, r, rep = mission(2)
    assert seen(rep) == TRUTH and not rep["partial"]
    assert rep["mission"]["min_separation_m"] > 0.25                       # incl. takeoff / landing on adjacent spots
    assert len({s.drone for ss in m.sorties for s in ss}) == 2
    assert_flown_path_safe(wh, r)


def test_low_battery_returns_home_and_requeues():
    """Battery drains 4x faster than planned: drones come home early, swap, and finish the remaining photos."""
    wh, m, b, r, rep = mission(1, drain=4.0)
    ev = [e for e in r.events if e["event"] == "return_home"]
    assert ev and ev[0]["requeued_photos"] > 0
    assert min(t for t in [b.battery(0)] + [1.0]) >= 0                      # never ran flat in the air
    assert not any(b.crashed)
    assert not rep["partial"] and seen(rep) == TRUTH


def test_land_all_mid_mission_gives_partial_report():
    def stop(r):
        if r.t > 25 and not r.aborted:
            r.land_all("test")
        return False
    wh, m, b, r, rep = mission(1, stop=stop)
    assert rep["mission"]["aborted"].startswith("land_all") and rep["partial"] and not rep["all_ok"]
    assert all(b.landed(i) for i in range(b.n)) and not any(b.crashed)
    assert rep["coverage"]["bays_scanned"] < rep["coverage"]["bays_total"]
    assert all(r_["status"] != "missing" or r_["sku"] not in
               {s for v in rep["coverage"]["unscanned_expected"].values() for s in v} for r_ in rep["rows"])


def test_estop_cuts_motors():
    def stop(r):
        if r.t > 8 and not r.aborted:
            r.estop("test")
        return False
    wh, m, b, r, rep = mission(1, stop=stop, max_t=60)
    assert rep["mission"]["aborted"].startswith("estop")
    assert not any(b.armed) and b.true_pose(0)[0][2] < 0.02


def test_geofence_breach_lands_all():
    wh = warehouse.load(tiny())
    pl = Planner(wh)
    m = pl.plan(1)
    b = MockSwarm(wh, 1)
    r = Runner(wh, b, m, pl)
    for _ in range(300):
        r.tick(0.02)
    b.go_to(0, [0.1, 2.0, 1.0], 0.0, 1.0)                                    # fly into the wall margin by hand
    for _ in range(400):
        r.tick(0.02)
        if r.aborted:
            break
    assert r.aborted and "geofence" in r.aborted


def test_backend_import_does_not_import_cflib():
    import crazyflie_swarm.scan.backends  # noqa: F401
    import crazyflie_swarm.scan.service  # noqa: F401
    assert "cflib" not in sys.modules
