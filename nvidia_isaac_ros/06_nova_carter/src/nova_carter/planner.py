"""Grid A* on a 2D occupancy map built from axis-aligned boxes and discs. Pure numpy/heapq (CPU-tested).

Generic: the project's task.py supplies the obstacles. Used by the scripted expert (privileged: it knows the true
layout) and by the layout sampler to reject layouts the expert could not solve.
"""
import heapq
import math

import numpy as np

RES = 0.1  # m per cell


class Grid:
    def __init__(self, bounds, aabbs, discs, inflate):
        """bounds (x0,y0,x1,y1); aabbs [(x0,y0,x1,y1)]; discs [(x,y,r)]; every obstacle grows by `inflate`.
        blocked[i, j]: cell centre i along x, j along y."""
        self.x0, self.y0 = bounds[0], bounds[1]
        self.nx = int(math.ceil((bounds[2] - bounds[0]) / RES))
        self.ny = int(math.ceil((bounds[3] - bounds[1]) / RES))
        xs = self.x0 + (np.arange(self.nx) + 0.5) * RES
        ys = self.y0 + (np.arange(self.ny) + 0.5) * RES
        self.blocked = np.zeros((self.nx, self.ny), bool)
        for a, b, c, d in aabbs:
            self.blocked |= ((xs[:, None] > a - inflate) & (xs[:, None] < c + inflate) &
                             (ys[None] > b - inflate) & (ys[None] < d + inflate))
        for x, y, r in discs:
            self.blocked |= (xs[:, None] - x) ** 2 + (ys[None] - y) ** 2 < (r + inflate) ** 2
        self.xs, self.ys = xs, ys

    def cell(self, p):
        return int((p[0] - self.x0) // RES), int((p[1] - self.y0) // RES)

    def centre(self, c):
        return float(self.xs[c[0]]), float(self.ys[c[1]])

    def ok(self, c):
        return 0 <= c[0] < self.nx and 0 <= c[1] < self.ny and not self.blocked[c]

    def line_free(self, p, q):
        n = max(2, int(math.hypot(q[0] - p[0], q[1] - p[1]) / (RES / 2)))
        for k in range(n + 1):
            f = k / n
            if not self.ok(self.cell((p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])))):
                return False
        return True


def _nearest_free(g, c, radius=4):
    best = None
    for di in range(-radius, radius + 1):
        for dj in range(-radius, radius + 1):
            n = (c[0] + di, c[1] + dj)
            if g.ok(n) and (best is None or di * di + dj * dj < best[0]):
                best = (di * di + dj * dj, n)
    return None if best is None else best[1]


def find_path(g, start, goal, goal_r):
    """A* (8-connected, no corner cutting) from start xy to any free cell within goal_r of goal xy.
    -> list of xy waypoints (start first, line-of-sight simplified) or None."""
    s = _nearest_free(g, g.cell(start))
    if s is None:
        return None
    def h(c):
        x, y = g.centre(c)
        return max(0.0, math.hypot(x - goal[0], y - goal[1]) - goal_r)
    openq, best, parent = [(h(s), 0.0, s)], {s: 0.0}, {s: None}
    moves = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    end = None
    while openq:
        _, cost, c = heapq.heappop(openq)
        if cost > best.get(c, 1e9) + 1e-9:
            continue
        if h(c) == 0.0:
            end = c
            break
        for di, dj in moves:
            n = (c[0] + di, c[1] + dj)
            if not g.ok(n) or (di and dj and not (g.ok((c[0] + di, c[1])) and g.ok((c[0], c[1] + dj)))):
                continue
            nc = cost + (1.4142 if di and dj else 1.0) * RES
            if nc < best.get(n, 1e9):
                best[n], parent[n] = nc, c
                heapq.heappush(openq, (nc + h(n), nc, n))
    if end is None:
        return None
    cells = []
    while end is not None:
        cells.append(g.centre(end))
        end = parent[end]
    pts = [tuple(start)] + cells[::-1][1:]
    out, i = [pts[0]], 0          # string pulling: jump to the farthest waypoint still in line of sight
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not g.line_free(pts[i], pts[j]):
            j -= 1
        out.append(pts[j])
        i = j
    return out
