"""Cascaded PID: position -> velocity -> attitude -> body rate -> (thrust, torque) -> mixer.

Structure follows the Crazyflie firmware (src/modules/src/controller): position_controller_pid.c runs
position P -> velocity PI(D) to get an acceleration / thrust command, then an attitude P and a rate PID
(attitude_pid_controller.c) produce body torques. Two deliberate differences, both from the firmware's
Mellinger controller (controller_mellinger.c): the desired attitude is built from the desired thrust vector
(no small-angle Euler mapping), and the attitude error is the SO(3) error e_R = 1/2 vee(Rd^T R - R^T Rd)
instead of per-axis Euler errors. Torque = J * alpha_cmd + w x Jw so the rate gains are in 1/s units and do not
depend on the inertia (unlike the firmware's PWM-scaled gains, which cannot be copied 1:1).

Default gains (DEFAULT_GAINS), tuned on dynamics.Quadrotor at 200 and 500 Hz:
  position P 2.0 1/s           -> velocity setpoint, |v| <= 1.0 m/s (horizontal), 0.8 m/s (vertical)
  velocity PI 4.0 1/s, 2.0 1/s^2 (integral clamp 2 m/s^2)  -> acceleration, tilt <= 25 deg
  attitude P 10 / 10 / 5 1/s (roll/pitch/yaw)              -> rate setpoint, |rate| <= 6 rad/s
  rate PI 80 / 80 / 30 1/s, I 20 / 20 / 5 1/s^2            -> angular acceleration
Bandwidth separation ~ 2 : 4 : 10 : 80 rad/s, i.e. each loop is >= 2x slower than the one inside it.
"""
from dataclasses import dataclass, field
import numpy as np
from . import params as P
from .dynamics import quat_to_rot
from .mixer import motors_from_wrench


@dataclass
class Gains:
    kp_pos: np.ndarray = field(default_factory=lambda: np.array([2.0, 2.0, 2.0]))
    kp_vel: np.ndarray = field(default_factory=lambda: np.array([4.0, 4.0, 4.0]))
    ki_vel: np.ndarray = field(default_factory=lambda: np.array([2.0, 2.0, 2.0]))
    vel_int_max: float = 2.0
    v_max_xy: float = 1.0
    v_max_z: float = 0.8
    tilt_max: float = np.radians(25)
    kp_att: np.ndarray = field(default_factory=lambda: np.array([10.0, 10.0, 5.0]))
    rate_max: float = 6.0
    kp_rate: np.ndarray = field(default_factory=lambda: np.array([80.0, 80.0, 30.0]))
    ki_rate: np.ndarray = field(default_factory=lambda: np.array([20.0, 20.0, 5.0]))
    rate_int_max: float = 5.0


DEFAULT_GAINS = Gains()


def vee(M):
    return np.array([M[2, 1], M[0, 2], M[1, 0]])


class CascadedPID:
    def __init__(self, gains: Gains = None, mass=P.MASS, inertia=P.INERTIA):
        self.g = gains or Gains()
        self.m, self.J = mass, inertia
        self.reset()

    def reset(self):
        self.vel_int = np.zeros(3)
        self.rate_int = np.zeros(3)

    # --- outer loops -------------------------------------------------------------------------------------------
    def velocity_setpoint(self, p, target):
        g = self.g
        v = g.kp_pos * (np.asarray(target) - p)
        n = np.linalg.norm(v[:2])
        if n > g.v_max_xy: v[:2] *= g.v_max_xy / n
        v[2] = np.clip(v[2], -g.v_max_z, g.v_max_z)
        return v

    def acceleration(self, v, v_sp, dt, a_ff=np.zeros(3)):
        g = self.g
        e = v_sp - v
        self.vel_int = np.clip(self.vel_int + g.ki_vel * e * dt, -g.vel_int_max, g.vel_int_max)
        return g.kp_vel * e + self.vel_int + a_ff

    def thrust_and_attitude(self, a_cmd, R, yaw_sp):
        g = self.g
        a = a_cmd + np.array([0, 0, P.G])
        a[2] = max(a[2], 0.2 * P.G)                       # never command free fall / inverted
        h = np.linalg.norm(a[:2]); hmax = a[2] * np.tan(g.tilt_max)
        if h > hmax: a[:2] *= hmax / h
        zb = a / np.linalg.norm(a)
        xc = np.array([np.cos(yaw_sp), np.sin(yaw_sp), 0.0])
        yb = np.cross(zb, xc); yb /= np.linalg.norm(yb)
        Rd = np.column_stack([np.cross(yb, zb), yb, zb])
        thrust = self.m * float(a @ R[:, 2])
        return max(thrust, 0.0), Rd

    # --- inner loops -------------------------------------------------------------------------------------------
    def rate_setpoint(self, R, Rd):
        e_R = 0.5 * vee(Rd.T @ R - R.T @ Rd)
        return np.clip(-self.g.kp_att * e_R, -self.g.rate_max, self.g.rate_max)

    def torque(self, w, w_sp, dt):
        g = self.g
        e = w_sp - w
        self.rate_int = np.clip(self.rate_int + g.ki_rate * e * dt, -g.rate_int_max, g.rate_int_max)
        alpha = g.kp_rate * e + self.rate_int
        return self.J @ alpha + np.cross(w, self.J @ w)

    # --- full cascade ------------------------------------------------------------------------------------------
    def update(self, p, v, q, w, dt, target=None, yaw_sp=0.0, vel_sp=None, a_ff=np.zeros(3)):
        """Return (motor_thrusts[4], thrust, torque[3]). Give `target` (position mode) or `vel_sp` (velocity mode,
        used by the swarm layer). q is body->world wxyz, w is body-frame rates."""
        R = quat_to_rot(np.asarray(q, float))
        if vel_sp is None:
            vel_sp = self.velocity_setpoint(np.asarray(p, float), target)
        a_cmd = self.acceleration(np.asarray(v, float), np.asarray(vel_sp, float), dt, a_ff)
        thrust, Rd = self.thrust_and_attitude(a_cmd, R, yaw_sp)
        w_sp = self.rate_setpoint(R, Rd)
        tau = self.torque(np.asarray(w, float), w_sp, dt)
        f, _ = motors_from_wrench(thrust, tau)
        return f, thrust, tau
