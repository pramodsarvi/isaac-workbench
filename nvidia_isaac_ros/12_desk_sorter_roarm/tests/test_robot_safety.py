"""MockRobot + safety layer: limits / workspace / table / jump rejected, e-stop latches, watchdog, expert passes."""
import threading
import time

import numpy as np
import pytest

from desk_sorter.app.policy import expert_to_bin
from desk_sorter.app.tasks import Cell
from desk_sorter.robot import EStopError, MockRobot, SafeRobot, SafetyViolation, home_pose
from roarm import kinematics as K
from roarm import objects as O

CELL = Cell.load()


def safe(**kw):
    return SafeRobot(MockRobot(**kw), CELL.safety)


def test_mock_instant_and_ramped():
    r = MockRobot()
    q = home_pose() + [0.1, 0, 0, 0]
    r.send_joints(q)
    assert np.allclose(r.get_joints(), q) and not r.is_moving()
    rt = MockRobot(realtime=True)
    rt.send_joints(home_pose() + [0.3, 0, 0, 0], speed=1.0)
    assert rt.is_moving()
    assert rt.wait(timeout=3)
    assert np.allclose(rt.get_joints(), home_pose() + [0.3, 0, 0, 0], atol=1e-3)
    rt.close()


def test_home_is_safe():
    r = safe()
    assert r.check(home_pose()) is None
    r.home()
    r.close()


@pytest.mark.parametrize("bad, why", [
    (np.r_[0.0, 2.0, 1.0, 0.0], "joint limit"),         # shoulder beyond URDF limit
    (np.r_[0.0, -1.5, 0.0, 0.0], "workspace"),          # arm straight out 52 cm: outside the box
    (np.r_[0.0, -1.2, 2.2, 0.0], "table collision"),    # claw driven into the table
])
def test_rejected_targets(bad, why):
    r = safe()
    r.inner.q = np.array(bad)  # no jump check influence: start there
    with pytest.raises(SafetyViolation, match=why):
        r.send_joints(bad)
    assert len(r.violations) == 1 and why in r.violations[0][1]
    r.close()


def test_table_collision_detected_by_fk():
    q, _ = K.ik_grasp(np.array([0.2, 0.0, -0.01]))     # grasp point 1 cm below the table
    assert "table" in safe().check(q)


def test_jump_and_speed():
    r = safe()
    far = home_pose() + [1.5, 0, 0, 0]
    with pytest.raises(SafetyViolation, match="jump"):
        r.send_joints(far)
    r.send_joints(home_pose() + [0.1, 0, 0, 0], speed=99.0)
    assert r.speed_clamps == 1 and r.inner.log[-1][3] == CELL.safety["max_speed"]
    with pytest.raises(SafetyViolation):
        r.send_joints(home_pose(), speed=0.0)
    r.close()


def test_violation_never_reaches_backend():
    r = safe()
    n = len(r.inner.log)
    with pytest.raises(SafetyViolation):
        r.send_joints(np.r_[0.0, 2.0, 1.0, 0.0])
    assert len(r.inner.log) == n
    r.close()


def test_estop_latches_until_reset():
    r = safe()
    r.estop("test")
    assert r.estopped and r.inner.estopped
    for _ in range(2):
        with pytest.raises(EStopError):
            r.send_joints(home_pose())
    with pytest.raises(EStopError):
        r.gripper(True)
    r.reset_estop()
    r.send_joints(home_pose())
    r.close()


def test_estop_from_other_thread_stops_ramp():
    r = safe(realtime=True)
    r.send_joints(home_pose() + [0.8, 0, 0, 0], speed=0.5)
    time.sleep(0.2)
    threading.Thread(target=r.estop, args=("ui",)).start()
    time.sleep(0.1)
    q1 = r.get_joints()
    time.sleep(0.3)
    assert np.allclose(r.get_joints(), q1), "arm kept moving after e-stop"
    assert q1[0] - home_pose()[0] < 0.5
    r.close()


def test_watchdog_estops_when_not_kicked():
    r = SafeRobot(MockRobot(), {**CELL.safety, "watchdog_s": 0.2})
    with r.armed():
        for _ in range(5):
            r.kick()
            time.sleep(0.05)
        assert not r.estopped
        time.sleep(0.5)
    assert r.estopped and "watchdog" in r.estop_reason
    r.close()


def test_watchdog_estops_on_lost_feedback():
    class Flaky(MockRobot):
        broken = False

        def get_joints(self):
            if self.broken:
                raise OSError("serial gone")
            return super().get_joints()

    inner = Flaky()
    r = SafeRobot(inner, CELL.safety)
    with r.armed():
        inner.broken = True
        r.kick()
        time.sleep(0.3)
    assert r.estopped and "feedback" in r.estop_reason
    r.close()


def test_expert_trajectories_pass_safety():
    """02's expert, retargeted to every bin, on random scenes: zero rejections (the limits are not too tight)."""
    cat, held = O.load_catalog()
    rng = np.random.default_rng(3)
    checked = 0
    ids = sorted(CELL.bins)               # plain bins and kit tray slots
    for i in range(max(6, len(ids))):
        ep = O.sample_episode(cat, held, rng, "seen")
        t = ep["target"]
        b = CELL.bins[ids[i % len(ids)]]
        r = safe()
        for q in expert_to_bin(r.get_joints(), cat[t], *ep["layout"][t], b, rng=rng):
            r.send_joints(q, speed=2.0)
            checked += 1
        assert not r.violations, (t, b.id, r.violations[:1])
        r.close()
    assert checked > 400


def test_home_and_big_moves_are_interpolated():
    """A bin pose -> home is a 1.65 rad base swing: one command would break max_jump, move_to() splits it."""
    r = safe()
    r.inner.q = np.array([1.65, 0.1, 1.8, 0.0])
    with pytest.raises(SafetyViolation, match="jump"):
        r.send_joints(home_pose())
    assert r.home()
    assert np.allclose(r.get_joints(), home_pose())
    assert r.move_to(np.r_[0.0, 0.0, np.pi / 2, 0.0])      # calibrate.py --verify: home -> L-shape (1.31 rad elbow)
    r.close()
