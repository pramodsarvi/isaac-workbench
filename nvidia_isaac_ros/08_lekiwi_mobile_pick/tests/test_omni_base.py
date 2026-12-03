"""CPU tests (no Isaac Sim):  python -m pytest tests"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from lekiwi_mobile_pick import omni_base as B  # noqa: E402
from lekiwi_mobile_pick import scene as S  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
URDF = os.environ.get("LEKIWI_URDF", os.path.join(HERE, "..", "assets/robots/lekiwi/upstream/URDF/LeKiwi.urdf"))


def test_inverse_forward_identity():
    k = B.OmniKinematics()
    rng = np.random.default_rng(0)
    tw = rng.uniform(-1, 1, (100, 3))
    assert np.allclose(k.forward(k.inverse(tw)), tw)
    w = rng.uniform(-5, 5, (100, 3))
    assert np.allclose(k.inverse(k.forward(w)), w)


def test_pure_rotation_spins_wheels_same_direction():
    k = B.OmniKinematics()
    w = k.inverse([0, 0, 1.0])
    assert np.all(np.sign(w) == np.sign(w[0]))
    # side wheels share a lever arm; the URDF's back wheel sits 2 cm further out (0.142 vs 0.122 m)
    assert np.isclose(w[0], w[2], rtol=1e-2)
    assert np.allclose(np.abs(w), np.linalg.norm(B.WHEEL_POS_URDF, axis=1) / B.WHEEL_RADIUS, rtol=1e-2)


def test_symmetric_base_spins_all_wheels_equally():
    r = 0.12
    ang = np.radians([150, 270, 30])
    pos = r * np.c_[np.cos(ang), np.sin(ang)]
    w = B.OmniKinematics(pos, pos / r, 0.05).inverse([0, 0, 1.0])
    assert np.allclose(w, w[0]) and np.isclose(abs(w[0]), r / 0.05)


def test_forward_drive_leaves_back_wheel_still():
    k = B.OmniKinematics()
    w = k.inverse([0.2, 0, 0])               # body +x: back wheel axle is along x, so it only slides on rollers
    assert abs(w[1]) < 1e-3 and np.isclose(w[0], -w[2])


def test_rolling_direction_sign():
    """Spin one wheel alone: its centre must move w*r along a x z (rolling without slip)."""
    k = B.OmniKinematics()
    for i in range(3):
        w = np.zeros(3)
        w[i] = 1.0
        tw = k.forward(w)
        p = k.pos[i]
        v_center = tw[:2] + tw[2] * np.array([-p[1], p[0]])
        assert np.isclose(v_center @ k.roll_dir[i], B.WHEEL_RADIUS)


def test_limit_scales_to_max_wheel():
    k = B.OmniKinematics()
    tw = k.limit([2.0, 1.0, 3.0], 4.0)
    assert np.isclose(np.abs(k.inverse(tw)).max(), 4.0)
    assert np.allclose(np.cross(tw, [2.0, 1.0, 3.0]), 0, atol=1e-9)


def test_integrate_full_circle_and_straight():
    p = np.zeros(3)
    for _ in range(1000):
        p = B.integrate(p, [0.5, 0, 2 * np.pi], 1e-3)
    assert np.allclose(p, 0, atol=1e-9)
    assert np.allclose(B.integrate([1, 1, np.pi / 2], [1, 0, 0], 1.0), [1, 2, np.pi / 2])


@pytest.mark.parametrize("seed", range(20))
def test_controller_converges_from_random_starts(seed):
    rng = np.random.default_rng(seed)
    k = B.OmniKinematics()
    ctl = B.GoToPose(k)
    pose = np.r_[rng.uniform(-2, 2, 2), rng.uniform(-np.pi, np.pi)]
    goal = np.r_[rng.uniform(-2, 2, 2), rng.uniform(-np.pi, np.pi)]
    dt = 1 / 60
    for t in range(60 * 60):
        tw, done = ctl.step(pose, goal)
        if done:
            break
        wheels = k.inverse(tw)
        assert np.abs(wheels).max() <= ctl.max_wheel + 1e-9
        assert np.linalg.norm(tw[:2]) <= ctl.v_max + 1e-9
        pose = B.integrate(pose, k.forward(wheels), dt)   # round trip through wheel space, as the sim does
    assert done, f"no convergence in 60 s: {pose} -> {goal}"
    e, eth = ctl.error(pose, goal)
    assert np.linalg.norm(e) < ctl.pos_tol and abs(eth) < ctl.yaw_tol


def test_pregrasp_pose_faces_table_and_clears_it():
    pose = S.pregrasp_pose(np.array([S.TABLE_CENTER[0] - S.TABLE_SIZE[0] / 2 + 0.08, 0.1]))
    assert np.isclose(pose[2], 0) and np.isclose(pose[1], 0.1)
    front = pose[0] + S.ROBOT_FRONT
    assert front < S.TABLE_CENTER[0] - S.TABLE_SIZE[0] / 2


def test_layout_on_table_and_separated():
    rng = np.random.default_rng(3)
    lay = S.sample_layout(rng, S.DEFAULT_OBJECTS)
    xs = np.array([v[:2] for v in lay.values()])
    lo = S.TABLE_CENTER - S.TABLE_SIZE / 2
    hi = S.TABLE_CENTER + S.TABLE_SIZE / 2
    assert np.all(xs > lo) and np.all(xs < hi)
    d = np.linalg.norm(xs[:, None] - xs[None], axis=-1) + np.eye(len(xs))
    assert d.min() > S.MIN_GAP


@pytest.mark.skipif(not os.path.exists(URDF), reason="URDF not fetched (tools/fetch_assets.sh or LEKIWI_URDF)")
def test_constants_match_urdf():
    g = B.geometry_from_urdf(URDF)
    assert np.isclose(g["radius"], B.WHEEL_RADIUS, atol=5e-4)
    assert np.allclose(g["pos"], B.WHEEL_POS_URDF, atol=5e-4)
    assert np.allclose(g["axis"], B.WHEEL_AXIS_URDF, atol=1e-4)
    assert np.isclose(g["axle_z"], B.WHEEL_AXLE_Z, atol=5e-4)
