"""Scripted expert: climb/descend to TARGET_Z, fly to the named marker around no-fly zones, face the direction of travel,
hover. Uses privileged marker positions + the fence (the VLA only sees image + state + text). Baseline in evaluate_vla.py.
Output is a RAW command; the governor still runs."""
import numpy as np

from . import contract as C


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def route(fence, a, b, clearance):
    """Next waypoint on the shortest path from a to b that keeps `clearance` from every no-fly box: Dijkstra over a visibility
    graph of a, b and the (grown) box corners. Falls back to b if no clear path exists (the governor then holds position)."""
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    if fence.segment_clear(a, b, clearance):
        return b
    g = clearance + 0.3                      # corner waypoints well outside the zone the governor protects
    nodes = [a, b] + [np.array(c) for x0, x1, y0, y1 in fence.no_fly
                      for c in ((x0 - g, y0 - g), (x0 - g, y1 + g), (x1 + g, y0 - g), (x1 + g, y1 + g))
                      if fence.inside(np.array(c), fence.margin)]
    n = len(nodes)
    dist, prev, done = [np.inf] * n, [-1] * n, [False] * n
    dist[0] = 0.0
    for _ in range(n):
        i = min((k for k in range(n) if not done[k]), key=lambda k: dist[k], default=None)
        if i is None or dist[i] == np.inf:
            break
        done[i] = True
        for j in range(n):
            if not done[j] and fence.segment_clear(nodes[i], nodes[j], clearance):
                d = dist[i] + float(np.linalg.norm(nodes[i] - nodes[j]))
                if d < dist[j]:
                    dist[j], prev[j] = d, i
    if prev[1] < 0:
        return b
    k = 1
    while prev[k] != 0:
        k = prev[k]
    return nodes[k]


class ExpertActor:
    def __init__(self, noise=0.03, seed=0, v_xy=0.4):
        self.noise, self.rng, self.v_xy = noise, np.random.default_rng(seed), v_xy

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed + 12345)

    def act(self, obs, task, env):
        pr = env.privileged()
        p, f = pr["pos"], pr["fence"]
        wp = route(f, p, pr["target_xy"], f.clearance + 0.02)
        d = wp - p[:2]
        dist = float(np.hypot(*d))
        vxy = d / max(dist, 1e-9) * min(self.v_xy, 1.2 * dist) if dist > 0.05 else np.zeros(2)
        vz = float(np.clip(1.0 * (C.TARGET_Z - p[2]), -0.25, 0.25))
        yr = float(np.clip(1.5 * wrap(np.arctan2(d[1], d[0]) - pr["yaw"]), -0.6, 0.6)) if dist > 0.3 else 0.0
        a = np.array([vxy[0], vxy[1], vz, yr])
        return a + self.rng.normal(0, self.noise, 4) * (np.abs(a) > 1e-6)
