"""Safety layer: speed caps, geofence (virtual bumper), watchdog, deadman, arm limits, e-stop latch."""
import threading

import numpy as np
import pytest

from lekiwi_mobile_pick import omni_base as B
from lekiwi_mobile_pick.nav.navigator import Navigator
from lekiwi_mobile_pick.robot.base import EStopError, stow_pose
from lekiwi_mobile_pick.robot.safety import SafetyViolation


def test_speed_caps(mock_robot):
    mock_robot.send_base([1.0, 0.0, 0.0])
    tw = mock_robot.get_twist()
    # 0.25 m/s cap, then the 4 rad/s wheel cap binds first for pure forward motion (~0.235 m/s)
    assert np.linalg.norm(tw[:2]) <= mock_robot.cfg["max_lin"] + 1e-9
    assert np.isclose(np.abs(B.OmniKinematics().inverse(tw)).max(), B.MAX_WHEEL_SPEED)
    assert tw[1] == 0 and tw[0] > 0.2
    mock_robot.send_base([0.0, 0.0, 5.0])
    assert np.isclose(abs(mock_robot.get_twist()[2]), mock_robot.cfg["max_ang"])
    assert np.abs(B.OmniKinematics().inverse(mock_robot.get_twist())).max() <= B.MAX_WHEEL_SPEED + 1e-9
    assert mock_robot.speed_clamps == 2


def test_geofence_stops_before_wall(mock_robot, room):
    m = mock_robot.inner
    m.true_pose = np.array([1.6, -1.0, 0.0])     # facing the partition wall at x = 2.15
    m.odom = m.true_pose.copy()
    with pytest.raises(SafetyViolation, match="geofence"):
        for _ in range(400):
            mock_robot.send_base([0.25, 0.0, 0.0])
            mock_robot.step()
            mock_robot.kick()
    assert np.allclose(m.get_twist(), 0)
    assert room.clearance(np.array(m.trajectory)[:, :2]).min() >= room.robot_radius - 1e-6
    assert m.true_pose[0] < 2.15 - room.robot_radius
    # backing away is allowed
    mock_robot.send_base([-0.1, 0.0, 0.0])


def test_geofence_room_edge(mock_robot, room):
    m = mock_robot.inner
    m.true_pose = m.odom = np.array([-0.5, 1.0, np.pi / 2])
    with pytest.raises(SafetyViolation):
        for _ in range(400):
            mock_robot.send_base([0.2, 0.0, 0.0])      # forward = +y here, toward the y = 2 wall
            mock_robot.step()
    assert m.true_pose[1] <= 2.0 - room.robot_radius + 1e-6


def test_moving_away_when_too_close_is_allowed(mock_robot):
    m = mock_robot.inner
    m.true_pose = m.odom = np.array([2.15 - 0.16, -1.0, 0.0])   # odometry drifted: 1 cm inside the footprint
    mock_robot.send_base([-0.1, 0.0, 0.0])
    with pytest.raises(SafetyViolation):
        mock_robot.send_base([0.1, 0.0, 0.0])


def test_watchdog_estops_and_base_stops(mock_robot, fake_clock):
    m = mock_robot.inner
    with mock_robot.armed():
        mock_robot.send_base([0.1, 0.0, 0.0])
        mock_robot.step()
        mock_robot.check_watchdog()
        assert not mock_robot.estopped
        fake_clock.t += mock_robot.cfg["watchdog_s"] + 0.01      # executor hung: no kick
        mock_robot.check_watchdog()
        assert mock_robot.estopped and "watchdog" in mock_robot.estop_reason
        assert np.allclose(m.get_twist(), 0)
        p = m.true_pose.copy()
        for _ in range(10):
            mock_robot.step()
        assert np.allclose(m.true_pose, p)                        # it really stopped
        with pytest.raises(EStopError):
            mock_robot.send_base([0.1, 0, 0])
        with pytest.raises(EStopError):
            mock_robot.send_arm(stow_pose())
    mock_robot.reset_estop()
    mock_robot.send_base([0.1, 0, 0])


def test_watchdog_computing_hold_is_bounded(mock_robot, fake_clock):
    """computing(max_s) (slow IK / A* / QR, 2026-12-05) stretches the heartbeat deadline to max_s, no further."""
    from lekiwi_mobile_pick.robot.safety import with_heartbeat

    wd = mock_robot.cfg["watchdog_s"]

    def slow(dt):
        fake_clock.t += dt
        mock_robot.check_watchdog()
        return dt

    with mock_robot.armed():
        assert with_heartbeat(mock_robot, slow, 3 * wd, max_s=5 * wd) == 3 * wd   # longer than watchdog_s: fine
        assert not mock_robot.estopped
        fake_clock.t += wd + 0.01                                                  # hold ended: normal deadline
        mock_robot.check_watchdog()
        assert mock_robot.estopped
    mock_robot.reset_estop()
    with mock_robot.armed():
        with_heartbeat(mock_robot, slow, 2 * wd, max_s=wd)                         # over max_s: e-stop
        assert mock_robot.estopped
    mock_robot.reset_estop()


def test_watchdog_idle_when_not_armed(mock_robot, fake_clock):
    fake_clock.t += 100
    mock_robot.check_watchdog()
    assert not mock_robot.estopped


def test_deadman_twist_expires(mock_robot):
    m = mock_robot.inner
    mock_robot.send_base([0.1, 0.0, 0.0])
    n_live = int(np.floor(mock_robot.cfg["cmd_timeout_s"] / m.dt))
    for _ in range(n_live + 5):
        mock_robot.step()
    p = m.true_pose.copy()
    for _ in range(10):
        mock_robot.step()
    assert np.allclose(m.true_pose, p)
    assert 0.0 < p[0] - m.room.home.pose[0] <= 0.1 * (n_live + 1) * m.dt + 1e-9


def test_arm_limits_and_jump(mock_robot):
    q = stow_pose()
    mock_robot.send_arm(q)
    bad = q.copy()
    bad[0] = 3.0
    with pytest.raises(SafetyViolation, match="limit"):
        mock_robot.send_arm(bad)
    jump = q.copy()
    jump[0] += 0.9
    with pytest.raises(SafetyViolation, match="jump"):
        mock_robot.send_arm(jump)
    with pytest.raises(SafetyViolation):
        mock_robot.send_base([np.nan, 0, 0])


def test_estop_from_another_thread_stops_navigation(mock_robot, room):
    m = mock_robot.inner
    steps = {"n": 0}

    def on_step():
        steps["n"] += 1
        if steps["n"] == 50:
            threading.Thread(target=mock_robot.estop, args=("test",)).start()

    nav = Navigator(mock_robot, room, on_step=on_step)
    r = nav.go_to(room.places["shelf A"].pose)
    assert r["status"] == "estopped"
    assert np.allclose(m.get_twist(), 0)
    assert steps["n"] < 60
