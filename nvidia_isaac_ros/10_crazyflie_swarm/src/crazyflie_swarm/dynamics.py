"""6-DOF rigid-body quadrotor integrator (RK4), numpy only. Used for tests and offline gain tuning, not in Isaac.
State: p (world, m), v (world, m/s), q (body->world, wxyz), w (body rates, rad/s)."""
from dataclasses import dataclass, field
import numpy as np
from . import params as P
from .mixer import wrench_from_motors


def quat_mul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def quat_to_rot(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
                     [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
                     [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]])


def rot_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = 2 * np.sqrt(t + 1); q = [0.25*s, (R[2,1]-R[1,2])/s, (R[0,2]-R[2,0])/s, (R[1,0]-R[0,1])/s]
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = 2*np.sqrt(1 + R[0,0] - R[1,1] - R[2,2]); q = [(R[2,1]-R[1,2])/s, 0.25*s, (R[0,1]+R[1,0])/s, (R[0,2]+R[2,0])/s]
        elif i == 1:
            s = 2*np.sqrt(1 + R[1,1] - R[0,0] - R[2,2]); q = [(R[0,2]-R[2,0])/s, (R[0,1]+R[1,0])/s, 0.25*s, (R[1,2]+R[2,1])/s]
        else:
            s = 2*np.sqrt(1 + R[2,2] - R[0,0] - R[1,1]); q = [(R[1,0]-R[0,1])/s, (R[0,2]+R[2,0])/s, (R[1,2]+R[2,1])/s, 0.25*s]
    q = np.array(q); return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def quat_from_euler(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = np.cos(roll/2), np.sin(roll/2), np.cos(pitch/2), np.sin(pitch/2), np.cos(yaw/2), np.sin(yaw/2)
    return np.array([cr*cp*cy + sr*sp*sy, sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy])


@dataclass
class State:
    p: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))
    q: np.ndarray = field(default_factory=lambda: np.array([1.0, 0, 0, 0]))
    w: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def copy(self):
        return State(self.p.copy(), self.v.copy(), self.q.copy(), self.w.copy())


class Quadrotor:
    def __init__(self, mass=P.MASS, inertia=P.INERTIA, drag=0.0, ground=True):
        self.m, self.J, self.Jinv, self.drag, self.ground = mass, inertia, np.linalg.inv(inertia), drag, ground

    def deriv(self, x, thrust, torque, f_ext):
        p, v, q, w = x[:3], x[3:6], x[6:10], x[10:]
        R = quat_to_rot(q)
        acc = R[:, 2] * thrust / self.m - np.array([0, 0, P.G]) - self.drag * v / self.m + f_ext / self.m
        qd = 0.5 * quat_mul(q, np.r_[0.0, w])
        wd = self.Jinv @ (torque - np.cross(w, self.J @ w))
        return np.r_[v, acc, qd, wd]

    def step(self, s: State, motor_thrusts, dt, f_ext=np.zeros(3)):
        wrench = wrench_from_motors(motor_thrusts)
        return self.step_wrench(s, wrench[0], wrench[1:], dt, f_ext)

    def step_wrench(self, s, thrust, torque, dt, f_ext=np.zeros(3)):
        x = np.r_[s.p, s.v, s.q, s.w]
        k1 = self.deriv(x, thrust, torque, f_ext); k2 = self.deriv(x + dt/2*k1, thrust, torque, f_ext)
        k3 = self.deriv(x + dt/2*k2, thrust, torque, f_ext); k4 = self.deriv(x + dt*k3, thrust, torque, f_ext)
        x = x + dt / 6 * (k1 + 2*k2 + 2*k3 + k4)
        q = x[6:10] / np.linalg.norm(x[6:10])
        n = State(x[:3], x[3:6], q, x[10:])
        if self.ground and n.p[2] < 0:            # crude floor: stop at z=0
            n.p[2] = 0.0; n.v[:] = np.where(np.arange(3) == 2, max(n.v[2], 0.0), 0.0); n.w[:] = 0
        return n
