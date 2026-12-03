"""Scripted driving for mapping runs and pose helpers. Pure Python (CPU-tested); no simulator imports.

explore_cmd(t): an open-loop route of timed (v, w) segments: out along an aisle, a wide U-turn, back, then a slow
full turn at the start so slam_toolbox sees the same place twice (loop closure). It has NO obstacle avoidance:
the default warehouse_navigation scene starts the robot in an aisle; if it bumps into shelves, shorten LEG_S
or drive with teleop / Nav2 instead.
"""
import math

LEG_S = 25.0            # seconds per straight leg at V
V, W_TURN = 0.4, 0.25   # m/s, rad/s (slow: 2D lidar SLAM and scan matching like gentle motion)
ROUTE = [  # (duration s, v, w)
    (3.0, 0.0, 0.0),                       # settle, let slam_toolbox take its first scan
    (LEG_S, V, 0.0),                       # out
    (math.pi / W_TURN, 0.3, W_TURN),       # 180 deg U-turn, radius 1.2 m
    (LEG_S, V, 0.0),                       # back
    (math.pi / W_TURN, 0.3, W_TURN),       # turn again: re-observe the start area
    (6.0, V, 0.0),
    (2 * math.pi / 0.3, 0.0, 0.3),         # full spin in place: 360 deg of revisited scans
    (3.0, 0.0, 0.0),
]


def route_seconds():
    return sum(d for d, _, _ in ROUTE)


def explore_cmd(t):
    """(v, w) at sim time t; (None, None) when the route is done."""
    for d, v, w in ROUTE:
        if t < d:
            return v, w
        t -= d
    return None, None


def pose2d(m):
    """(x, y, yaw) from a 4x4 row-major USD world matrix (Gf.Matrix4d: translation in row 3, x axis in row 0)."""
    return float(m[3][0]), float(m[3][1]), math.atan2(float(m[0][1]), float(m[0][0]))
