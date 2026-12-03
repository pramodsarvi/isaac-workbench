"""Sim <-> real joint convention mapping:  real = sign * sim + offset  (per joint, radians).

Sim convention = 02 roarm.kinematics (URDF): q=0 is arm straight up, forearm up; gripper 0 closed.
Real convention = Waveshare firmware T:102/T:105 (see roarm_protocol.py).
The defaults in config/calibration.yaml are derived from reading the firmware source against 02's FK, NOT measured.
tools/calibrate.py measures them: two hand-posed reference poses per joint -> sign and offset (fit_joint).
"""
import os

import numpy as np
import yaml

from desk_sorter import paths

JOINTS = ("base", "shoulder", "elbow", "hand")
DEFAULT_PATH = os.path.join(paths.CONFIG, "calibration.yaml")


class Calibration:
    def __init__(self, sign, offset, real_lower, real_upper, verified=False, notes=""):
        self.sign = np.asarray(sign, float)
        self.offset = np.asarray(offset, float)
        self.real_lower = np.asarray(real_lower, float)
        self.real_upper = np.asarray(real_upper, float)
        self.verified = bool(verified)
        self.notes = notes
        if not np.all(np.isin(self.sign, (-1.0, 1.0))):
            raise ValueError(f"signs must be +-1, got {self.sign}")

    def sim_to_real(self, q_sim):
        return self.sign * np.asarray(q_sim, float) + self.offset

    def real_to_sim(self, q_real):
        return (np.asarray(q_real, float) - self.offset) * self.sign

    def check_real(self, q_real):
        """Raise if a firmware-convention target is outside the firmware's own clamps (it would silently clamp)."""
        q = np.asarray(q_real, float)
        bad = (q < self.real_lower - 1e-6) | (q > self.real_upper + 1e-6)
        if bad.any():
            j = [JOINTS[i] for i in np.flatnonzero(bad)]
            raise ValueError(f"real target {np.round(q, 3)} outside firmware range on {j}")

    def to_dict(self):
        return {"verified": self.verified, "notes": self.notes,
                "joints": {n: {"sign": int(self.sign[i]), "offset": float(round(self.offset[i], 5)),
                               "real_min": float(self.real_lower[i]), "real_max": float(self.real_upper[i])}
                           for i, n in enumerate(JOINTS)}}

    @classmethod
    def from_dict(cls, d):
        j = d["joints"]
        return cls([j[n]["sign"] for n in JOINTS], [j[n]["offset"] for n in JOINTS],
                   [j[n]["real_min"] for n in JOINTS], [j[n]["real_max"] for n in JOINTS],
                   d.get("verified", False), d.get("notes", ""))

    @classmethod
    def load(cls, path=DEFAULT_PATH):
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f))

    def save(self, path=DEFAULT_PATH, header=""):
        with open(path, "w") as f:
            if header:
                f.write("".join(f"# {line}\n" for line in header.splitlines()))
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)


def fit_joint(sim_a, real_a, sim_b, real_b, min_sep=0.3):
    """Two reference poses of one joint -> (sign, offset). The sim angles are where the pose *should* be (known
    reference: e.g. arm vertical = 0, forearm horizontal = pi/2); real ones are read from T:105 feedback."""
    ds, dr = sim_b - sim_a, real_b - real_a
    if abs(ds) < min_sep:
        raise ValueError("reference poses too close together")
    ratio = dr / ds
    if not 0.8 < abs(ratio) < 1.25:
        raise ValueError(f"real moved {dr:.3f} rad for {ds:.3f} sim rad (ratio {ratio:.2f}); wrong pose or units?")
    sign = 1.0 if ratio > 0 else -1.0
    offset = 0.5 * ((real_a - sign * sim_a) + (real_b - sign * sim_b))
    return sign, offset
