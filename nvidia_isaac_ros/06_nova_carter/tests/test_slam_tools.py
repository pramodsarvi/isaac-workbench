"""CPU tests: explore route and the SLAM error metric (no Isaac Sim / ROS needed)."""
import math
import os
import sys

import numpy as np

H = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(H, "src"))
sys.path.insert(0, os.path.join(H, "tools"))
from nova_carter import drive  # noqa: E402
import slam_error  # noqa: E402


def integrate(dt=0.05):
    x = y = th = 0.0
    out, t = [(0.0, 0.0, 0.0, 0.0)], 0.0
    while True:
        v, w = drive.explore_cmd(t)
        if v is None:
            return np.array(out)
        x += v * math.cos(th) * dt; y += v * math.sin(th) * dt; th += w * dt; t += dt
        out.append((t, x, y, th))


def test_explore_route_comes_back_near_start():
    tr = integrate()
    assert drive.explore_cmd(drive.route_seconds() + 1) == (None, None)
    assert np.abs(tr[:, 1]).max() > 8          # really goes somewhere (~10 m out)
    assert np.hypot(*tr[-1, 1:3]) < 2.0 + drive.V * 6  # returns to the start area for loop closure
    assert abs(tr[:, 2]).max() < 3.0           # stays in a narrow band (aisle-sized)


def test_error_zero_after_any_rigid_offset():
    gt = integrate()
    a, off = 0.7, np.array([3.0, -2.0])
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    est = gt.copy()
    est[:, 1:3] = gt[:, 1:3] @ R.T + off
    est[:, 3] = gt[:, 3] + a
    r = slam_error.errors(gt, est[::2])
    assert r["ate_rmse_m"] < 1e-6 and r["yaw_rmse_deg"] < 1e-4


def test_error_sees_a_constant_offset_after_half_way():
    gt = integrate()
    est = gt.copy()
    est[len(est) // 2:, 1] += 0.2
    r = slam_error.errors(gt, est)
    assert 0.05 < r["ate_rmse_m"] < 0.2 and r["max_err_m"] > 0.09
