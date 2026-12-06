"""Franka Panda kinematics (modified DH, datasheet parameters) + damped-least-squares IK. Pure numpy."""
import numpy as np

from cosmos3_droid_franka import contract as C

DH = [(0, .333, 0), (0, 0, -np.pi / 2), (0, .316, np.pi / 2), (.0825, 0, np.pi / 2), (-.0825, .384, -np.pi / 2),
      (0, 0, np.pi / 2), (.088, 0, np.pi / 2)]                       # (a, d, alpha) per joint
FLANGE_D, TCP_D = 0.107, 0.1034                                      # flange, then Franka Hand fingertip centre


def _t(a, d, alpha, theta):
    ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(theta), np.sin(theta)
    return np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca], [0, 0, 0, 1]])


def fk(q):
    """float[7] -> 4x4 pose of the gripper TCP in the robot base frame (z up, x forward)."""
    T = np.eye(4)
    for (a, d, al), th in zip(DH, q):
        T = T @ _t(a, d, al, th)
    T = T @ _t(0, FLANGE_D + TCP_D, 0, -np.pi / 4)                   # hand is rotated -45 deg about the flange z
    return T


def ik(target_pos, q0, down=True, iters=200, tol=1e-3):
    """Position (+ tool-pointing-down) IK by damped least squares from q0; joint-limit clipped. Returns (q, converged)."""
    q = np.array(q0, np.float64)
    for _ in range(iters):
        T = fk(q)
        err = np.concatenate([target_pos - T[:3, 3], 0.5 * np.cross(T[:3, 2], [0, 0, -1.0]) if down else np.zeros(3)])
        if np.linalg.norm(err[:3]) < tol and np.linalg.norm(err[3:]) < 2e-2:
            return q, True
        J = np.empty((6, 7))
        for j in range(7):
            dq = np.zeros(7)
            dq[j] = 1e-6
            Tj = fk(q + dq)
            J[:3, j] = (Tj[:3, 3] - T[:3, 3]) / 1e-6
            J[3:, j] = 0.5 * np.cross(Tj[:3, 2] - T[:3, 2], [0, 0, -1.0]) / 1e-6 * -1 if down else 0
        lam = 0.05
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), err), C.Q_LO, C.Q_HI)
    return q, False
