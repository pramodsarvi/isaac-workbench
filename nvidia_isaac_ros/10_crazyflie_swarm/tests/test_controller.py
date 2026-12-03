import numpy as np
import pytest
from crazyflie_swarm import params as P
from crazyflie_swarm.controller import CascadedPID
from crazyflie_swarm.dynamics import Quadrotor, State, quat_from_euler, quat_to_rot
from crazyflie_swarm.swarm import WaypointSequencer, square


def run(s, ctrl, quad, T, dt, target_fn, log=None):
    for k in range(int(T / dt)):
        tgt, yaw = target_fn(s, dt)
        f, _, _ = ctrl.update(s.p, s.v, s.q, s.w, dt, target=tgt, yaw_sp=yaw)
        s = quad.step(s, f, dt)
        if log is not None: log.append(s.p.copy())
    return s


def test_hover_equilibrium_thrust():
    ctrl = CascadedPID()
    s = State(p=np.array([0, 0, 1.0]))
    f, T, tau = ctrl.update(s.p, s.v, s.q, s.w, 0.002, target=s.p)
    assert np.isclose(T, P.MASS * P.G) and np.allclose(tau, 0) and np.allclose(f, P.MASS * P.G / 4)
    assert P.HOVER_THRUST < 4 * P.MOTOR_MAX and P.HOVER_THRUST < P.MENAGERIE_MAX_THRUST


def test_open_loop_hover_stays_put():
    quad = Quadrotor()
    s = State(p=np.array([0, 0, 1.0]))
    for _ in range(500):
        s = quad.step(s, np.full(4, P.MASS * P.G / 4), 0.002)
    assert np.allclose(s.p, [0, 0, 1.0], atol=1e-6)


@pytest.mark.parametrize("rate_hz", [200, 500])
def test_recovers_from_perturbation(rate_hz):
    dt = 1.0 / rate_hz
    quad, ctrl = Quadrotor(drag=1e-3), CascadedPID()
    s = State(p=np.array([0.3, -0.2, 0.7]), v=np.array([0.5, 0.3, -0.4]),
              q=quat_from_euler(0.4, -0.3, 0.8), w=np.array([3.0, -2.0, 1.0]))
    tgt = np.array([0, 0, 1.0])
    log = []
    s = run(s, ctrl, quad, 6.0, dt, lambda s, dt: (tgt, 0.0), log)
    assert np.linalg.norm(s.p - tgt) < 0.02
    assert np.linalg.norm(s.v) < 0.02 and np.linalg.norm(s.w) < 0.05
    assert quat_to_rot(s.q)[2, 2] > 0.999                 # level
    assert min(p[2] for p in log) > 0.2                  # never fell near the ground


def test_rejects_constant_wind():
    dt, quad, ctrl = 0.002, Quadrotor(), CascadedPID()
    s = State(p=np.array([0, 0, 1.0])); tgt = s.p.copy()
    for _ in range(int(8 / dt)):
        f, _, _ = ctrl.update(s.p, s.v, s.q, s.w, dt, target=tgt)
        s = quad.step(s, f, dt, f_ext=np.array([0.02, -0.01, 0]))   # ~8 % of weight sideways
    assert np.linalg.norm(s.p - tgt) < 0.02


def test_tracks_waypoint_square():
    dt, quad, ctrl = 0.002, Quadrotor(drag=1e-3), CascadedPID()
    wps = [(0, 0, 1.0)] + square(1.0, 1.0) + [(0, 0, 1.0)]
    seq = WaypointSequencer(wps, radius=0.08, hold=0.3)
    s = State(p=np.array([0, 0, 0.0]))
    visited, t = set(), 0.0
    while not seq.done and t < 40:
        tgt, yaw = seq.update(s.p, dt)
        visited.add(seq.i)
        f, _, _ = ctrl.update(s.p, s.v, s.q, s.w, dt, target=tgt, yaw_sp=yaw)
        s = quad.step(s, f, dt); t += dt
    assert seq.done, f"stuck at waypoint {seq.i} after {t:.1f}s"
    assert visited == set(range(len(wps))) and t < 25
    assert np.linalg.norm(s.p - np.array([0, 0, 1.0])) < 0.08


def test_yaw_tracking():
    dt, quad, ctrl = 0.002, Quadrotor(), CascadedPID()
    s = State(p=np.array([0, 0, 1.0]))
    s = run(s, ctrl, quad, 5.0, dt, lambda s, dt: (np.array([0, 0, 1.0]), np.radians(90)))
    R = quat_to_rot(s.q)
    assert np.degrees(abs(np.arctan2(R[1, 0], R[0, 0]) - np.pi / 2)) < 2.0
