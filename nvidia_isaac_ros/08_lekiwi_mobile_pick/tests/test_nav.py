"""Room map, A* planner, navigator on the mock base: goals reached, walls never crossed (true trajectory)."""
import numpy as np
import pytest

from lekiwi_mobile_pick import scene as S
from lekiwi_mobile_pick.nav import planner as P
from lekiwi_mobile_pick.nav.navigator import Navigator, export_nav2_map


def test_kitchen_table_matches_isaac_scene(room):
    t = room.obstacles["kitchen table"]
    assert np.allclose(t.center, S.TABLE_CENTER) and np.allclose(t.size, S.TABLE_SIZE)
    assert np.isclose(t.height, S.TABLE_H)
    for name, v in room.places["kitchen table"].objects.items():
        assert name in S.load_catalog()
        assert S.TABLE_EDGE_X + S.STRIP[0] - 1e-9 <= v[0] <= S.TABLE_EDGE_X + S.STRIP[1] + 1e-9   # scene's strip
        assert abs(v[1]) <= S.STRIP_Y + 1e-9


def test_clearance_signs(room):
    assert room.clearance([2.2, -1.0]) < 0            # inside the partition wall
    assert room.clearance([1.3, 0.0]) < 0             # inside the table
    assert room.clearance([6.0, 0.0]) < 0             # outside the room
    assert room.clearance([0.0, 0.0]) > 0.3
    assert np.isclose(room.clearance([0.55, 0.0]), 1.05 - 0.55)


def test_place_poses_valid(room):
    room.validate()
    for p in room.all_places().values():
        assert room.footprint_ok(p.pose[:2])


@pytest.mark.parametrize("a,b", [("home", "shelf A"), ("home", "shelf B"), ("kitchen table", "shelf A"),
                                 ("shelf A", "shelf B"), ("shelf B", "home"), ("home", "kitchen table")])
def test_planned_path_clear_of_walls(room, a, b):
    pa, pb = room.all_places()[a].pose, room.all_places()[b].pose
    path = P.plan(room, pa[:2], pb[:2])
    assert np.allclose(path[0], pa[:2]) and np.allclose(path[-1], pb[:2])
    for u, v in zip(path[:-1], path[1:]):
        assert room.segment_clearance(u, v) >= room.robot_radius - 1e-9
    if (pa[0] < 2.2) != (pb[0] < 2.2):                # crossing rooms: must use the doorway (y > 0.6)
        xs = [(u, v) for u, v in zip(path[:-1], path[1:]) if (u[0] - 2.2) * (v[0] - 2.2) <= 0]
        for u, v in xs:
            t = (2.2 - u[0]) / (v[0] - u[0])
            assert u[1] + t * (v[1] - u[1]) > 0.6 + room.robot_radius - 1e-6


def test_goal_in_obstacle_has_no_path(room):
    with pytest.raises(P.NoPath):
        P.plan(room, room.home.pose[:2], [1.3, 0.0])
    with pytest.raises(P.NoPath):
        P.plan(room, room.home.pose[:2], [2.2, -1.0])


def test_mock_navigation_reaches_every_place_without_touching_walls(mock_robot, room):
    m = mock_robot.inner
    nav = Navigator(mock_robot, room)
    for name in ["shelf A", "kitchen table", "shelf B", "home", "shelf B", "kitchen table", "home"]:
        goal = room.all_places()[name].pose
        r = nav.go_to(goal)
        assert r.ok, (name, r)
        assert np.linalg.norm(m.true_pose[:2] - goal[:2]) < 0.02
        assert abs(np.degrees(m.true_pose[2] - goal[2])) < 2.5
    tr = np.array(m.trajectory)
    assert len(tr) > 500
    assert room.clearance(tr[:, :2]).min() >= room.robot_radius - 1e-6
    assert not mock_robot.violations


def test_dock_matches_stage1_pregrasp(room):
    """RoomMap.dock_pose generalises scene.pregrasp_pose (facing +x) to any place yaw."""
    kt = room.places["kitchen table"]
    for xy in ([1.13, 0.12], [1.18, -0.25], [1.11, 0.0]):
        d = room.dock_pose(kt, xy, shoulder_x=S.SHOULDER_X, robot_front=S.ROBOT_FRONT, reach=S.REACH,
                           edge_clear=S.EDGE_CLEAR)
        assert np.allclose(d, S.pregrasp_pose(np.array(xy)))


def test_dock_pose_is_legal_and_reached(mock_robot, room):
    nav = Navigator(mock_robot, room)
    kt = room.places["kitchen table"]
    assert nav.go_to(kt.pose).ok
    d = room.dock_pose(kt, [1.13, 0.12])
    assert room.footprint_ok(d[:2])
    assert nav.dock(d).ok
    assert np.linalg.norm(mock_robot.inner.true_pose[:2] - d[:2]) < 0.02


def test_odometry_drift_is_visible(room, catalog, app_cfg, fake_clock):
    """With a 3% scale error + yaw bias the odometry reaches the goal but the true robot does not (documented
    limitation: no localisation; the 'Robot is at home' button re-anchors)."""
    from lekiwi_mobile_pick.robot import make_robot

    cfg = dict(app_cfg)
    cfg["robot"] = dict(cfg["robot"], odom_drift={"scale": 0.03, "yaw_rate": 0.005, "noise": 0.0})
    r = make_robot("mock", room, cfg, catalog=catalog, clock=fake_clock)
    try:
        nav = Navigator(r, room)
        assert nav.go_to(room.places["shelf A"].pose).ok
        err = np.linalg.norm(r.inner.true_pose[:2] - r.get_pose()[:2])
        dist = P.path_length(nav.last_path)
        assert 0.01 < err < 0.10 * dist
        r.set_pose(r.inner.true_pose)           # re-anchor
        assert np.allclose(r.get_pose(), r.inner.true_pose)
    finally:
        r.close()


def test_export_nav2_map(room, tmp_path):
    y = export_nav2_map(room, str(tmp_path / "room"))
    data = (tmp_path / "room.pgm").read_bytes()
    assert data.startswith(b"P5\n120 80\n255\n") and len(data) == len(b"P5\n120 80\n255\n") + 120 * 80
    assert "resolution: 0.05" in open(y).read()
