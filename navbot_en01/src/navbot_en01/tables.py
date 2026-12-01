"""Torch lookup tables from kinematics.py so envs can map leg-length commands -> hip/knee/rod joint angles in batch."""
import numpy as np
import torch
from navbot_en01 import kinematics as kin

HIP_Z = kin.S[1]          # hip axis height above base origin [m]


class LegTables:
    def __init__(self, device, n=512):
        lo, hi = kin.feasible_range(); lo, hi = lo + np.radians(2), hi - np.radians(2)
        th = np.linspace(lo, hi, n); f = [kin.fk(t) for t in th]
        length = np.array([np.linalg.norm(x["W"] - kin.S) for x in f])
        phi = np.array([x["phi"] for x in f])
        rho = np.array([np.arctan2(*(x["P"] - kin.B)[::-1]) - np.arctan2(*(kin.P0 - kin.B)[::-1]) for x in f])
        wz = np.array([(x["W"] - kin.S)[1] for x in f])
        o = np.argsort(length)                          # ascending lengths for interpolation
        t = lambda a: torch.tensor(a[o], dtype=torch.float32, device=device)
        self.length, self.theta, self.phi, self.rho, self.wz = t(length), t(th), t(phi), t(rho), t(wz)
        self.lmin, self.lmax = float(self.length[0]), float(self.length[-1])
        self.hip_limits = (float(lo), float(hi))

    def _interp(self, x, ys):
        x = x.clamp(self.lmin, self.lmax)
        i = torch.searchsorted(self.length, x).clamp(1, len(self.length) - 1)
        x0, x1 = self.length[i - 1], self.length[i]; w = (x - x0) / (x1 - x0 + 1e-12)
        return ys[i - 1] * (1 - w) + ys[i] * w

    def joints_for_length(self, length):
        """leg length [m] (hip->wheel axle) -> (hip, knee, rod, wheel_z_rel_hip); knee = phi - theta (relative joint)."""
        th, phi, rho, wz = (self._interp(length, y) for y in (self.theta, self.phi, self.rho, self.wz))
        return th, phi - th, rho, wz

    def base_height(self, length, wheel_radius):
        """base-origin height that puts the wheel bottom on the ground."""
        return wheel_radius - (HIP_Z + self.joints_for_length(length)[3])
