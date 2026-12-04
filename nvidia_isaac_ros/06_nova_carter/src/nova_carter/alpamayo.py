"""NVIDIA Alpamayo 2 Edge for Robotics as a zero-shot navigation backend: its waypoints -> this project's (v, w) contract.
Pure numpy (CPU-tested with a fake model); the real model is loaded only in alpamayo_server.py.

Alpamayo (https://huggingface.co/nvidia/Alpamayo2-Edge-Robotics, code github.com/NVlabs/alpamayo2-edge-robotics):
  WaypointPolicy.predict(goal, frames, frame_indices, embodiment="indoor") -> float32[8, 3] of
  [forward_m, left_m, yaw_rad] in the current body frame (x forward, y left), steps 0.25 m or 15 deg apart.
Weights: NVIDIA non-commercial licence (academic research only). Validated by NVIDIA on H100 / x86_64 Linux only.

The adapter
- keeps the episode's camera frames and hands the model the history it asks for (history_frame_indices from the
  package; a stand-in is used in tests),
- converts the waypoints to one (v, w) per 10 Hz step with pure pursuit, rotating in place when the target is behind
  or the plan is yaw-only, and stopping when the plan has (almost) no motion left,
- clips to the contract limits (contract.clip_action), so a bad output can never exceed the drive limits.
Replans every call: at ~100+ ms per inference on a GPU the effective rate may be below 10 Hz (unmeasured).
"""
import math

import numpy as np

from nova_carter import contract as C

N_WAYPOINTS = 8


def default_history(cur):
    """Stand-in for alpamayo2_edge_robotics.prompt.history_frame_indices: up to 8 frames, 1 s apart, oldest first."""
    return sorted({max(0, cur - k * C.FPS) for k in range(8)})


def waypoints_to_cmd(wp, lookahead=0.5, v_cruise=0.4, stop_dist=0.12, spin_yaw=0.2, max_heading=math.radians(60)):
    """float[8,3] body-frame waypoints -> (v, w) inside the contract limits."""
    wp = np.nan_to_num(np.asarray(wp, dtype=np.float64).reshape(-1, 3), nan=0.0, posinf=0.0, neginf=0.0)
    d = np.hypot(wp[:, 0], wp[:, 1])
    if d.max() < stop_dist:                                     # no translation planned
        yaw = float(wp[-1, 2])
        if abs(yaw) > spin_yaw:                                 # yaw-only plan: turn in place
            return C.clip_action((0.0, math.copysign(0.6 * C.W_MAX, yaw)))
        return 0.0, 0.0                                         # arrived / stop
    i = int(np.argmax(d >= lookahead)) if (d >= lookahead).any() else int(np.argmax(d))
    x, y = wp[i, 0], wp[i, 1]
    heading = math.atan2(y, x)
    if abs(heading) > max_heading:                              # target to the side or behind: turn first
        return C.clip_action((0.0, math.copysign(0.6 * C.W_MAX, heading)))
    v = v_cruise * min(1.0, d.max() / lookahead)                # slow down as the plan runs out
    k = 2.0 * y / max(x * x + y * y, 1e-6)                      # pure-pursuit curvature
    return C.clip_action((v, v * k))


class AlpamayoAdapter:
    """act(image, state, task) for policy_http.make_server. `predict` has WaypointPolicy.predict's keyword signature."""

    def __init__(self, predict, history=default_history, embodiment="indoor", seed=0, **ctrl):
        self.predict, self.history, self.embodiment, self.seed, self.ctrl = predict, history, embodiment, seed, ctrl
        self.reset()

    def reset(self):
        self.frames, self.t, self.last_wp = {}, -1, None

    def act(self, image, state, task):
        self.t += 1
        self.frames[self.t] = np.asarray(image, np.uint8)
        idx = [i for i in self.history(self.t) if i <= self.t] or [self.t]
        idx = [i if i in self.frames else min(self.frames, key=lambda k: abs(k - i)) for i in idx]
        wp = self.predict(goal=task, frames=[self.frames[i] for i in idx], frame_indices=idx,
                          embodiment=self.embodiment, seed=self.seed)
        wp = np.asarray(wp, np.float32)
        assert wp.shape == (N_WAYPOINTS, 3), f"Alpamayo returned waypoints of shape {wp.shape}, want ({N_WAYPOINTS}, 3)"
        lo = min(idx)
        for k in [k for k in self.frames if k < lo]:            # history only moves forward: drop frames never needed again
            del self.frames[k]
        self.last_wp = wp
        return list(waypoints_to_cmd(wp, **self.ctrl))
