"""Top-down synthetic observation image (numpy only). x to the right, y up. Identical copy lives in 10_crazyflie_swarm."""
import numpy as np


def render_topdown(size, bounds, markers, robot_xy, robot_yaw=None, boxes=(), alt_frac=None):
    """bounds (xmin, xmax, ymin, ymax) m; markers [(xy, rgb, radius_m)]; boxes [(xmin, xmax, ymin, ymax, rgb)] drawn first;
    alt_frac in [0,1] draws an altitude bar on the left edge (drones). Returns uint8 (size, size, 3)."""
    x0, x1, y0, y1 = bounds
    img = np.full((size, size, 3), 235, np.uint8)
    xs = x0 + (np.arange(size) + 0.5) / size * (x1 - x0)
    ys = y1 - (np.arange(size) + 0.5) / size * (y1 - y0)          # row 0 = top = +y
    X, Y = np.meshgrid(xs, ys)
    grid = max(1.0, round((x1 - x0) / 6))
    img[((np.abs(X / grid - np.round(X / grid)) * grid < 0.02) | (np.abs(Y / grid - np.round(Y / grid)) * grid < 0.02))] = 215
    for bx0, bx1, by0, by1, rgb in boxes:
        img[(X >= bx0) & (X <= bx1) & (Y >= by0) & (Y <= by1)] = rgb
    for xy, rgb, r in markers:
        img[(X - xy[0]) ** 2 + (Y - xy[1]) ** 2 <= r * r] = rgb
    if robot_xy is not None:
        r = 0.18 * (x1 - x0) / 6
        m = (X - robot_xy[0]) ** 2 + (Y - robot_xy[1]) ** 2 <= r * r
        img[m] = (30, 30, 30)
        if robot_yaw is not None:                                  # heading: white dots along the nose
            for k in range(1, 6):
                px, py = robot_xy[0] + np.cos(robot_yaw) * r * k / 2.5, robot_xy[1] + np.sin(robot_yaw) * r * k / 2.5
                img[(X - px) ** 2 + (Y - py) ** 2 <= (r * 0.22) ** 2] = (255, 255, 255)
    img[:2], img[-2:], img[:, :2], img[:, -2:] = 90, 90, 90, 90    # arena border
    if alt_frac is not None:
        h = int(np.clip(alt_frac, 0, 1) * (size - 8))
        img[size - 4 - h:size - 4, 4:10] = (255, 255, 255)
        img[4:size - 4, 3] = 120
    return img
