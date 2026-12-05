"""Leg-length <-> joint-angle tables for the scaled leg. A uniformly scaled four-bar has the same angles at SCALE x the
length, so this wraps 04's LegTables (built from the CAD-measured pivots) and scales lengths in and out."""
import os, sys
from navbot_jumper import spec

sys.path.insert(0, os.path.join(spec.SRC_PROJECT, "src"))
from navbot_en01.tables import LegTables as _Base  # noqa: E402


class LegTables:
    def __init__(self, device="cpu", k=spec.SCALE):
        self.k, self._t = k, _Base(device)
        self.lmin, self.lmax = self._t.lmin * k, self._t.lmax * k
        self.hip_limits = self._t.hip_limits

    def joints_for_length(self, length):
        th, kn, rd, wz = self._t.joints_for_length(length / self.k)
        return th, kn, rd, wz * self.k

    def base_height(self, length, wheel_radius):
        return self._t.base_height(length / self.k, wheel_radius / self.k) * self.k
