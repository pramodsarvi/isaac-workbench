"""Scripted experts for "go to the {colour} box" (privileged: they read the true layout and robot pose).
Pure Python/numpy (CPU-tested).

Expert       default. A* plan on the true layout (task.plan) followed with a pure-pursuit-style heading controller;
             replans every 2 s so it recovers from drift. This is the classical planner the VLA imitates.
PPOExpert    the project's existing PPO policy (policies/policy.pt, trained for point goals) driven by the planner's next
             waypoint instead of the final goal: the "planner hands the policy waypoints" idea from HANDOFF.
             Needs torch only to load the checkpoint (`load_ppo_actor`); the class itself takes any obs -> action callable.
"""
import math

import numpy as np

from jetbot_nav import contract as C
from jetbot_nav import task as T

SEARCH_W = 0.6 * C.W_MAX    # rad/s while searching
REPLAN_EVERY = 20          # control steps
LOOKAHEAD = 0.35           # m along the path (PPOExpert uses a longer one: it was trained for goals metres away)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Expert:
    def __init__(self, layout, lookahead=LOOKAHEAD):
        self.layout, self.lookahead = layout, lookahead
        self.t = 0
        x, y, _ = layout["start"]
        self.path = T.plan(layout, (x, y))
        if self.path is None:
            raise RuntimeError("no path to the target (sample_layout should have rejected this layout)")
        self.seg = 0           # index of the path segment the robot is on
        self.searched = 0.0    # rad turned so far while looking for the target
        self.found = False
        self.cte = 0.0         # cross-track error of the last call (m)

    def lookahead_point(self, pose):
        """Replan every REPLAN_EVERY steps, project the robot onto the path, return the point `lookahead` m ahead of it.
        Tracking the polyline (not the next corner) keeps the robot on the planned line through doorways."""
        if self.t and self.t % REPLAN_EVERY == 0:
            new = T.plan(self.layout, pose[:2])
            if new is not None:
                self.path, self.seg = new, 0
        p, path = np.asarray(pose[:2]), self.path
        if len(path) == 1:
            return path[0]
        best = None
        for i in range(self.seg, min(self.seg + 3, len(path) - 1)):
            a, b = np.asarray(path[i]), np.asarray(path[i + 1])
            ab = b - a
            f = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-9), 0.0, 1.0))
            d = float(np.linalg.norm(p - (a + f * ab)))
            if best is None or d < best[0] - 1e-9:
                best = (d, i, f)
        self.cte, self.seg, f = best
        cur, remaining = np.asarray(path[self.seg]) + f * (np.asarray(path[self.seg + 1]) - np.asarray(path[self.seg])), self.lookahead
        for j in range(self.seg, len(path) - 1):
            end = np.asarray(path[j + 1])
            d = float(np.linalg.norm(end - cur))
            if d >= remaining:
                return tuple(cur + (end - cur) * (remaining / max(d, 1e-9)))
            remaining -= d
            cur = end
        return tuple(path[-1])

    def act(self, obs):
        """obs["pose"] = (x, y, yaw) -> (v, w) in the contract's limits."""
        pose = obs["pose"]
        if not self.found:
            # Search first: the camera is the policy's only view of the target, so demos must not drive towards a pillar the
            # camera cannot see. Spin left (a fixed direction, so it is inferable from the image) until it is in view; give
            # up after one full turn (target behind a wall: the planner takes over, those actions are not inferable).
            self.found = T.visible(self.layout, pose) or self.searched >= 2 * math.pi
            if not self.found:
                self.t += 1
                self.searched += SEARCH_W / C.FPS
                return C.clip_action((0.0, SEARCH_W))
        wx, wy = self.lookahead_point(pose)
        self.t += 1
        e = _wrap(math.atan2(wy - pose[1], wx - pose[0]) - pose[2])
        w = float(np.clip(2.5 * e, -C.W_MAX, C.W_MAX))
        v = C.V_MAX * max(0.0, math.cos(e)) ** 2 if abs(e) < 1.0 else 0.0
        final = math.dist(pose[:2], self.layout["boxes"][self.layout["colour"]])
        v *= float(np.clip((final - 0.3) / 0.8, 0.35, 1.0))     # ease off near the box
        v *= float(np.clip(1.2 - 3.0 * self.cte, 0.3, 1.0))       # and when off the line
        return C.clip_action((v, w))


class PPOExpert(Expert):
    """PPO tracking the planner's waypoints. net: obs[41] float32 -> action[2] in [-1, 1] (torch policy wrapper).
    Observation as nav_env.NavEnv.obs(): 36 lidar bins / 2.5, dist/5, cos/sin bearing, prev v/V_MAX, prev w/W_MAX
    (the 36 raw bins come from obs["lidar_m"])."""

    def __init__(self, layout, net):
        super().__init__(layout, lookahead=1.0)
        self.net, self.prev = net, (0.0, 0.0)

    def act(self, obs):
        pose = obs["pose"]
        wx, wy = self.lookahead_point(pose)
        self.t += 1
        d = math.hypot(wx - pose[0], wy - pose[1])
        bear = math.atan2(wy - pose[1], wx - pose[0]) - pose[2]
        o = np.concatenate([np.asarray(obs["lidar_m"]) / C.LIDAR_MAX_R,
                            [min(d / 5, 1.5), math.cos(bear), math.sin(bear), self.prev[0] / C.V_MAX, self.prev[1] / C.W_MAX]])
        a = np.clip(np.asarray(self.net(o.astype(np.float32))).reshape(-1), -1, 1)
        v = C.V_MIN + (a[0] + 1) * 0.5 * (C.V_MAX - C.V_MIN)
        self.prev = (float(v), float(a[1] * C.W_MAX))
        return C.clip_action(self.prev)


def load_ppo_actor(path):
    """policies/policy.pt -> callable obs -> action (needs torch; as scripts/evaluate.py builds the actor)."""
    import torch
    import torch.nn as nn

    ck = torch.load(path, map_location="cpu")
    net = nn.Sequential(nn.Linear(ck["obs_dim"], 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 2))
    net.load_state_dict(ck["actor"])
    net.eval()

    def call(o):
        with torch.no_grad():
            return net(torch.as_tensor(o, dtype=torch.float32)).numpy()
    return call
