"""CPU tests (no Isaac Sim):  python -m pytest tests"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from so101_vla import contract as C  # noqa: E402
from so101_vla import kinematics as K  # noqa: E402


def test_contract_matches_smolvla_base_dims():
    assert len(C.JOINTS) == len(C.STATE_KEYS) == 6 and C.IMG == 256


def test_unit_map_endpoints_and_round_trip():
    lo = np.radians([C.SIM_LIMITS_DEG[j][0] for j in C.JOINTS])
    hi = np.radians([C.SIM_LIMITS_DEG[j][1] for j in C.JOINTS])
    assert np.allclose(C.sim_to_lerobot(lo), [-100] * 5 + [0])
    assert np.allclose(C.sim_to_lerobot(hi), [100] * 6)
    q = np.random.default_rng(0).uniform(lo, hi, size=(100, 6))
    assert np.allclose(C.lerobot_to_sim(C.sim_to_lerobot(q)), q)


def test_chain_read_from_urdf():
    c = K.arm()
    assert tuple(c.names) == K.ARM and c.base == "base_link"
    assert set(c.limits) == set(K.ARM)


def test_fk_zero_pose_is_plausible():
    p = K.fk(np.zeros(5))[:3, 3]
    assert 0.1 < np.linalg.norm(p) < 0.6  # SO-101 reach is ~0.4 m


def test_ik_round_trip_on_reachable_points():
    rng = np.random.default_rng(1)
    c = K.arm()
    lo = np.array([c.limits[n][0] for n in K.ARM]) * 0.7
    hi = np.array([c.limits[n][1] for n in K.ARM]) * 0.7
    worst = 0.0
    for _ in range(30):
        qt = rng.uniform(lo, hi)
        target = K.fk(qt)[:3, 3]
        q, e = K.ik(target, q0=np.zeros(5))
        if e > 1e-3:  # retry from the rest-ish pose, as the expert does
            q, e = K.ik(target, q0=qt * 0.5)
        worst = max(worst, e)
    assert worst < 2e-3, worst
