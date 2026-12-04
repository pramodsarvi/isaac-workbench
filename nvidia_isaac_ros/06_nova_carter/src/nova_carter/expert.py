"""Scripted expert for "go to the {colour} box" (privileged: it reads the true layout and robot pose). Pure Python/numpy
(CPU-tested). A* plan on the true layout (task.plan) followed by a lookahead heading controller that tracks the planned line;
replans every 2 s so it recovers from drift. Plays the role Nav2 plays on the ROS side (06's classical navigation stack),
but in-process and with ground truth, so demos need no ROS. This is the classical planner the VLA imitates.
"""
import math

import numpy as np

from nova_carter import contract as C
from nova_carter import task as T

SUCCESS_STOP = 0.8         # m: slow-down floor distance to the target pillar
SEARCH_W = 0.6 * C.W_MAX    # rad/s while searching
REPLAN_EVERY = 20          # control steps
LOOKAHEAD = 0.7            # m along the path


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
        w = float(np.clip(1.8 * e, -C.W_MAX, C.W_MAX))
        v = C.V_MAX * max(0.0, math.cos(e)) ** 2 if abs(e) < 1.0 else 0.0
        final = math.dist(pose[:2], self.layout["boxes"][self.layout["colour"]])
        v *= float(np.clip((final - SUCCESS_STOP) / 1.2, 0.3, 1.0))     # ease off near the pillar
        v *= float(np.clip(1.2 - 1.5 * self.cte, 0.3, 1.0))       # and when off the line
        return C.clip_action((v, w))
