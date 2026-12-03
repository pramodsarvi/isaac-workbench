"""Formation shapes, slot assignment, repulsive collision avoidance and a waypoint sequencer (numpy only).

Avoidance: each drone's velocity setpoint = saturated P toward its slot + sum of repulsive terms from neighbours
closer than `influence` (= 2 x min_sep by default), magnitude k_rep * (1/d - 1/influence) / d^2 along the
separating direction, plus a small sideways component (rotate by 90 deg about z) so head-on pairs do not deadlock.
This is an artificial-potential-field scheme, chosen over velocity obstacles (ORCA) for stage 1 because it is a
few lines, easy to tune and good enough for 3-5 drones with optimal slot assignment; ORCA is the upgrade path.
"""
import numpy as np

try:
    from scipy.optimize import linear_sum_assignment as _lsa
except Exception:  # pragma: no cover
    _lsa = None


def formation(shape, n, spacing=0.5, center=(0, 0, 1.0), yaw=0.0):
    """Slot positions (n,3) for 'line', 'triangle', 'circle', 'v'. Spacing = nearest-neighbour distance."""
    shape = shape.lower()
    if shape == "line":
        xy = np.c_[np.zeros(n), (np.arange(n) - (n - 1) / 2) * spacing]
    elif shape == "circle":
        r = spacing / (2 * np.sin(np.pi / n)) if n > 1 else 0.0
        a = 2 * np.pi * np.arange(n) / n
        xy = np.c_[r * np.cos(a), r * np.sin(a)]
    elif shape == "v":
        half = np.radians(35)                      # half-angle of the V; arms trail behind the leader
        pts, k = [(0.0, 0.0)], 1
        while len(pts) < n:
            for side in (1, -1):
                if len(pts) < n:
                    pts.append((-k * spacing * np.cos(half), side * k * spacing * np.sin(half)))
            k += 1
        xy = np.array(pts)
        xy[:, 0] -= xy[:, 0].mean()
    elif shape == "triangle":                      # filled triangle, rows 1,2,3.. from the front
        pts, row = [], 0
        while len(pts) < n:
            m = row + 1
            for j in range(m):
                if len(pts) < n:
                    pts.append((-row * spacing * np.sqrt(3) / 2, (j - (m - 1) / 2) * spacing))
            row += 1
        xy = np.array(pts)
        xy -= xy.mean(axis=0)
    else:
        raise ValueError(f"unknown formation {shape!r}")
    c, s = np.cos(yaw), np.sin(yaw)
    xy = xy @ np.array([[c, s], [-s, c]])
    return np.c_[xy, np.zeros(len(xy))] + np.asarray(center, float)


def assign(positions, slots):
    """Return perm with slots[perm[i]] the slot for drone i, minimising the sum of squared distances
    (Hungarian via scipy; greedy closest-pair fallback). Min-sum-of-squares makes straight paths of an assignment
    non-crossing in the plane, which removes most conflicts before avoidance has to act."""
    P, S = np.asarray(positions, float), np.asarray(slots, float)
    C = ((P[:, None, :] - S[None, :, :]) ** 2).sum(-1)
    if _lsa is not None:
        r, c = _lsa(C)
        perm = np.empty(len(P), int); perm[r] = c
        return perm
    return assign_greedy(C)


def assign_greedy(C):
    C = np.array(C, float); n = C.shape[0]
    perm = -np.ones(n, int)
    for _ in range(n):
        i, j = np.unravel_index(np.argmin(C), C.shape)
        perm[i] = j; C[i, :] = np.inf; C[:, j] = np.inf
    return perm


class Avoidance:
    def __init__(self, min_sep=0.25, influence=None, k_goal=1.2, v_max=0.6, k_rep=0.02, k_side=0.3):
        self.min_sep, self.influence = min_sep, influence or 2.0 * min_sep
        self.k_goal, self.v_max, self.k_rep, self.k_side = k_goal, v_max, k_rep, k_side

    def velocities(self, positions, goals):
        """Velocity setpoints (n,3) toward goals with pairwise repulsion."""
        P, G = np.asarray(positions, float), np.asarray(goals, float)
        v = self.k_goal * (G - P)
        n = np.linalg.norm(v, axis=1, keepdims=True)
        v = np.where(n > self.v_max, v * self.v_max / np.maximum(n, 1e-9), v)
        for i in range(len(P)):
            for j in range(len(P)):
                if i == j: continue
                d_vec = P[i] - P[j]; d = np.linalg.norm(d_vec)
                if d >= self.influence or d < 1e-6: continue
                u = d_vec / d
                mag = self.k_rep * (1.0 / max(d, 0.5 * self.min_sep) - 1.0 / self.influence) / max(d, 0.5 * self.min_sep) ** 2
                side = np.array([-u[1], u[0], 0.0])
                v[i] += mag * (u + self.k_side * side)
        n = np.linalg.norm(v, axis=1, keepdims=True)
        return np.where(n > 1.5 * self.v_max, v * 1.5 * self.v_max / np.maximum(n, 1e-9), v)


class WaypointSequencer:
    """Advance through waypoints when within `radius` for `hold` seconds. target() returns (pos, yaw)."""
    def __init__(self, waypoints, radius=0.1, hold=0.5, loop=False, yaws=None):
        self.wp = [np.asarray(w, float) for w in waypoints]
        self.yaws = yaws or [0.0] * len(self.wp)
        self.radius, self.hold, self.loop = radius, hold, loop
        self.i, self.t_in = 0, 0.0

    @property
    def done(self):
        return not self.loop and self.i >= len(self.wp) - 1 and self.t_in >= self.hold

    def update(self, p, dt):
        if np.linalg.norm(np.asarray(p) - self.wp[self.i]) < self.radius:
            self.t_in += dt
            if self.t_in >= self.hold and (self.loop or self.i < len(self.wp) - 1):
                self.i = (self.i + 1) % len(self.wp); self.t_in = 0.0
        else:
            self.t_in = 0.0
        return self.wp[self.i], self.yaws[self.i]


def square(side=1.0, z=1.0, center=(0, 0)):
    cx, cy = center; h = side / 2
    return [(cx + h, cy + h, z), (cx - h, cy + h, z), (cx - h, cy - h, z), (cx + h, cy - h, z)]


def min_pairwise_distance(positions):
    P = np.asarray(positions, float)
    d = np.linalg.norm(P[:, None] - P[None], axis=-1) + np.eye(len(P)) * 1e9
    return float(d.min())
