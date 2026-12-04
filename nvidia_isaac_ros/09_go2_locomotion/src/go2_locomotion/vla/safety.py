"""Safety governor: EVERY VLA command passes through `Governor.apply` before it reaches the locomotion policy.
There is no code path from the policy server to `env.step` that skips it (runner.run_episode, run_vla.py and the Isaac
env all call it); `--no-safety` does not exist on purpose.

Order inside `apply` (the last stage that changes a value wins, so the output is always inside every limit):
  1. latches: e-stop, fallen / tilt > max_tilt_deg  -> zero command, stays latched until `reset()` (new episode)
  2. validity: no command (timeout / server down) -> hold-then-zero after `stale_s`; wrong shape / NaN / inf -> zero
  3. clip each component to VLA_LIMITS (inside the range the RL policy was trained on)
  4. deadband: |v_xy| < small_cmd_zero -> 0 (the RL policy was trained with the same rule: no shuffling commands)
  5. rate limit: accelerate slowly (accel), brake fast (decel) so a wild command sequence cannot jerk the robot
  6. arena: predict the position `lookahead_s` ahead; a velocity component that would leave the arena shrunk by
     `margin` is scaled down to what still fits (zero at the edge); already beyond it -> only inward motion is allowed
Result.flags names every intervention so evaluation can report how often the governor had to act.
"""
from dataclasses import dataclass, field

import numpy as np

from . import contract as C

LO = np.array([C.VLA_LIMITS[k][0] for k in C.ACTION_KEYS])
HI = np.array([C.VLA_LIMITS[k][1] for k in C.ACTION_KEYS])


@dataclass
class GovernorCfg:
    small_cmd_zero: float = 0.1       # m/s, same as task.TaskCfg.small_cmd_zero
    accel: tuple = (1.5, 1.5, 3.0)    # max increase of |cmd| per second (vx, vy, wz)
    decel: tuple = (4.0, 4.0, 6.0)    # max decrease of |cmd| per second
    lookahead_s: float = 1.0
    margin: float = 0.4               # m kept free inside the arena wall (the env fails the episode at the wall itself)
    max_tilt_deg: float = 35.0        # RL env terminates at 60; stop commanding long before
    stale_s: float = 0.5              # no fresh command for this long -> zero command


@dataclass
class Result:
    cmd: np.ndarray
    flags: tuple = ()
    abort: bool = False               # latched stop: the episode is over from the safety point of view
    reason: str = ""


class Governor:
    def __init__(self, cfg=None):
        self.c = cfg or GovernorCfg()
        self.reset()

    def reset(self):
        self.prev = np.zeros(3)
        self.stale = 0.0
        self.latched = ""

    def estop(self, reason="e-stop"):
        self.latched = self.latched or reason

    def apply(self, raw, info, dt):
        c, flags = self.c, []
        if info.get("estop"):
            self.estop()
        if info.get("fallen") or float(info.get("tilt_deg", 0.0)) > c.max_tilt_deg:
            self.latched = self.latched or "fallen"
        if self.latched:
            self.prev = np.zeros(3)
            return Result(np.zeros(3), ("latched:" + self.latched,), True, self.latched)
        # --- validity
        if raw is None:
            self.stale += dt
            flags.append("no_command")
            if self.stale > c.stale_s:
                flags.append("stale")
                v = np.zeros(3)
            else:
                v = self.prev.copy()                              # hold the last executed command briefly
        else:
            try:
                v = np.asarray(raw, float)
                ok = v.shape == (3,) and bool(np.all(np.isfinite(v)))
            except (TypeError, ValueError):
                ok = False
            if ok:
                self.stale = 0.0
            else:
                flags.append("invalid")
                v = np.zeros(3)
        # --- clip, deadband
        cl = np.clip(v, LO, HI)
        if np.any(cl != v):
            flags.append("clip")
        v = cl
        if np.hypot(v[0], v[1]) < c.small_cmd_zero:
            v[:2] = 0.0
        # --- rate limit (per component, asymmetric)
        up, dn = np.array(c.accel) * dt, np.array(c.decel) * dt
        d = v - self.prev
        grow = np.abs(v) > np.abs(self.prev) + 1e-12
        lim = np.where(grow, up, dn)
        lim = np.where(np.sign(v) * np.sign(self.prev) < 0, dn, lim)          # reversing: brake limit first
        rl = self.prev + np.clip(d, -lim, lim)
        if np.any(np.abs(rl - v) > 1e-9):
            flags.append("rate")
        v = rl
        # --- arena
        p = np.asarray(info.get("pos", (0.0, 0.0)), float)[:2]
        yaw = float(info.get("yaw", 0.0))
        cy, sy = np.cos(yaw), np.sin(yaw)
        vw = np.array([cy * v[0] - sy * v[1], sy * v[0] + cy * v[1]])       # world-frame velocity
        lim_w = C.ARENA_HALF - c.margin
        changed = False
        for a in (0, 1):
            outward = vw[a] * p[a] > 0
            if outward and abs(p[a] + vw[a] * c.lookahead_s) > lim_w:
                room = max(0.0, lim_w - abs(p[a])) / c.lookahead_s
                vw[a] = np.sign(vw[a]) * min(abs(vw[a]), room)
                changed = True
        if changed:
            flags.append("arena")
            v = np.array([cy * vw[0] + sy * vw[1], -sy * vw[0] + cy * vw[1], v[2]])
            # shrinking world components can grow a body component past its limit: scale v_xy down uniformly (a uniform
            # scale keeps the direction, so it can only reduce the outward world velocity again)
            k = 1.0
            for i in (0, 1):
                bound = HI[i] if v[i] > 0 else -LO[i]
                if abs(v[i]) > bound:
                    k = min(k, bound / abs(v[i]))
            v[:2] *= k
            if np.hypot(v[0], v[1]) < 1e-6:
                v[:2] = 0.0
        self.prev = v.copy()
        return Result(v, tuple(flags))
