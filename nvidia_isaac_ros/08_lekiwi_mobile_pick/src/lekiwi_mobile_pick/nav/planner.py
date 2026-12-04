"""Global planner: A* on the room grid (8-connected), then line-of-sight shortcutting. Pure numpy + heapq.

Cells are usable if their clearance >= robot_radius (hard: the footprint fits). Cells closer than
robot_radius + nav_clearance are allowed but cost extra, so paths keep away from walls when there is room and still
squeeze through a doorway or reach a dock when there is not. The omni base can translate in any direction, so the
path is a polyline of (x, y) waypoints; the follower turns to the goal yaw while driving.
"""
import heapq

import numpy as np

NEIGH = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


class NoPath(RuntimeError):
    pass


def plan(room, start_xy, goal_xy, proximity_weight=4.0):
    """-> list of (x, y) waypoints from start to goal (both included). Raises NoPath."""
    hard = room.robot_radius
    soft = room.robot_radius + room.nav_clearance
    C = room.clear_grid
    s, g = room.to_cell(start_xy), room.to_cell(goal_xy)
    if room.clearance(goal_xy) < hard:
        raise NoPath(f"goal {np.round(goal_xy, 3).tolist()} is not free (clearance {room.clearance(goal_xy):.3f})")
    if room.clearance(start_xy) < hard - 0.02:
        raise NoPath(f"start {np.round(start_xy, 3).tolist()} is in collision")

    def ok(ij):
        return ij == s or ij == g or C[ij] >= hard

    def penalty(ij):
        c = C[ij]
        return proximity_weight * max(0.0, soft - c) / max(soft - hard, 1e-6)

    res = room.res
    h = lambda ij: res * np.hypot(ij[0] - g[0], ij[1] - g[1])  # noqa: E731
    openq = [(h(s), 0.0, s)]
    came, cost = {s: None}, {s: 0.0}
    while openq:
        _, gc, cur = heapq.heappop(openq)
        if cur == g:
            break
        if gc > cost[cur] + 1e-12:
            continue
        for dx, dy in NEIGH:
            nb = (cur[0] + dx, cur[1] + dy)
            if not (0 <= nb[0] < room.shape[0] and 0 <= nb[1] < room.shape[1]) or not ok(nb):
                continue
            step = res * (1.4142135 if dx and dy else 1.0)
            nc = gc + step * (1.0 + penalty(nb))
            if nc < cost.get(nb, np.inf):
                cost[nb], came[nb] = nc, cur
                heapq.heappush(openq, (nc + h(nb), nc, nb))
    if g not in came:
        raise NoPath(f"no path from {np.round(start_xy, 2).tolist()} to {np.round(goal_xy, 2).tolist()}")
    cells = []
    c = g
    while c is not None:
        cells.append(c)
        c = came[c]
    cells.reverse()
    pts = [np.asarray(start_xy, float)[:2]] + [room.cell_center(c) for c in cells[1:-1]] + [np.asarray(goal_xy, float)[:2]]
    return shortcut(room, pts)


def shortcut(room, pts):
    """Greedy line-of-sight smoothing: from each kept point jump to the farthest later point whose straight segment
    keeps at least min(soft clearance, the clearance the A* path itself had over that stretch)."""
    soft = room.robot_radius + room.nav_clearance
    clear = [room.clearance(p) for p in pts]
    out, i = [pts[0]], 0
    while i < len(pts) - 1:
        j_best = i + 1
        for j in range(len(pts) - 1, i + 1, -1):
            need = min(soft, min(clear[i:j + 1]))
            need = max(need, room.robot_radius)
            if room.segment_clearance(pts[i], pts[j]) >= need - 1e-9:
                j_best = j
                break
        out.append(pts[j_best])
        i = j_best
    return out


def path_length(pts):
    return float(sum(np.linalg.norm(np.asarray(b) - np.asarray(a)) for a, b in zip(pts[:-1], pts[1:])))
