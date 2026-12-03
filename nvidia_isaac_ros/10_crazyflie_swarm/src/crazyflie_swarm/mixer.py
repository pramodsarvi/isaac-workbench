"""X-configuration mixer: [collective thrust, tau_x, tau_y, tau_z] <-> 4 motor thrusts."""
import numpy as np
from . import params as P


def allocation_matrix(motor_pos=P.MOTOR_POS, yaw_sign=P.YAW_SIGN, kappa=P.KAPPA):
    """A such that [T, tx, ty, tz] = A @ f (f = motor thrusts along +z body)."""
    x, y = motor_pos[:, 0], motor_pos[:, 1]
    return np.vstack([np.ones(4), y, -x, kappa * yaw_sign])


A = allocation_matrix()
A_INV = np.linalg.inv(A)


def wrench_from_motors(f):
    return A @ np.asarray(f, float)


def motors_from_wrench(thrust, torque, fmin=P.MOTOR_MIN, fmax=P.MOTOR_MAX):
    """Invert the mixer with saturation. Priority: roll/pitch torque > collective thrust > yaw torque.
    1) drop yaw as much as needed to fit, 2) shift collective thrust (keep differential), 3) clip.
    Returns (f[4], saturated: bool)."""
    torque = np.asarray(torque, float)
    f_rp = A_INV @ np.array([0.0, torque[0], torque[1], 0.0])
    f_t = A_INV @ np.array([thrust, 0, 0, 0])
    f_y = A_INV @ np.array([0.0, 0, 0, torque[2]])
    f = f_t + f_rp + f_y
    if np.all(f >= fmin - 1e-12) and np.all(f <= fmax + 1e-12):
        return f, False
    # 1) largest yaw scale s in [0,1] that keeps base + s*f_y in range
    base = f_t + f_rp
    s = 1.0
    for b, d in zip(base, f_y):
        if d > 0: s = min(s, max(0.0, (fmax - b) / d))
        elif d < 0: s = min(s, max(0.0, (fmin - b) / d))
    f = base + s * f_y
    # 2) shift all motors equally to fit range when possible
    hi, lo = f.max(), f.min()
    if hi > fmax: f = f - (hi - fmax)
    elif lo < fmin: f = f + (fmin - lo)
    return np.clip(f, fmin, fmax), True
