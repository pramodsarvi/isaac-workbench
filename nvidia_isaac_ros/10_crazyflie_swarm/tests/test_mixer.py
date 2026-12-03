import numpy as np
from crazyflie_swarm import params as P
from crazyflie_swarm.mixer import motors_from_wrench, wrench_from_motors, A


def test_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(200):
        f = rng.uniform(0.02, 0.12, 4)
        w = wrench_from_motors(f)
        f2, sat = motors_from_wrench(w[0], w[1:])
        assert not sat and np.allclose(f, f2)


def test_hover_equal_motors():
    f, sat = motors_from_wrench(P.MASS * P.G, np.zeros(3))
    assert not sat and np.allclose(f, P.MASS * P.G / 4)
    assert np.isclose(f.sum(), 0.027 * 9.81)


def test_signs():
    # positive roll torque (about +x) needs more thrust on the left (+y) motors M3, M4
    f, _ = motors_from_wrench(0.3, [1e-4, 0, 0]); assert f[2] > f[1] and f[3] > f[0]
    # positive pitch torque (nose down about +y) needs more thrust on the back motors M2, M3
    f, _ = motors_from_wrench(0.3, [0, 1e-4, 0]); assert f[1] > f[0] and f[2] > f[3]
    assert np.linalg.matrix_rank(A) == 4


def test_saturation_keeps_roll_pitch_drops_yaw():
    T, tau = 0.3, np.array([2e-3, 0, 8e-3])
    f, sat = motors_from_wrench(T, tau)
    assert sat and np.all(f >= 0) and np.all(f <= P.MOTOR_MAX + 1e-12)
    w = wrench_from_motors(f)
    assert np.isclose(w[1], tau[0], rtol=1e-6) and abs(w[3]) < tau[2]


def test_saturation_bounds_random():
    rng = np.random.default_rng(1)
    for _ in range(500):
        f, _ = motors_from_wrench(rng.uniform(0, 1.0), rng.normal(0, 5e-3, 3))
        assert np.all(f >= -1e-12) and np.all(f <= P.MOTOR_MAX + 1e-12)
