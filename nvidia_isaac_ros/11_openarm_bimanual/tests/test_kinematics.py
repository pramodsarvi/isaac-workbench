"""URDF parsing, FK sanity, mirror symmetry, TCP derivation and IK round-trip (CPU only)."""
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from openarm_bimanual import contract as C  # noqa: E402
from openarm_bimanual import kinematics as K  # noqa: E402

M = np.diag([1.0, -1.0, 1.0])


def test_joint_count_and_names():
    r = K.robot()
    act = r.actuated()
    assert len(act) == 2 * 7 + 2                       # 7 arm joints per side + one driven finger joint per side
    for s in K.SIDES:
        for n in K.ARM_JOINTS[s] + (K.FINGER_JOINT[s],):
            assert n in act
        assert r.joint[K.FINGER_MIMIC[s]]["mimic"] == K.FINGER_JOINT[s]
        assert K.WRIST_CAM_LINK[s] in r.links
    assert K.HEAD_CAM_LINK in r.links
    assert C.DIM == 16 and len(C.ACTION_NAMES) == 16


def test_zero_pose_tcps_finite_and_mirrored():
    pl, pr = K.fk("left", np.zeros(7)), K.fk("right", np.zeros(7))
    assert np.isfinite(pl).all() and np.isfinite(pr).all()
    assert np.allclose(pl[:3, 3], M @ pr[:3, 3], atol=1e-6)
    assert pl[1, 3] > 0.1 and pr[1, 3] < -0.1          # left arm on +y
    # arm hangs straight down: shoulder height 0.697 minus the chain (0.066+0.154+0.0955+0.1205) minus TCP 0.138
    assert abs(pl[2, 3] - (0.697 - 0.43575 - 0.138)) < 1e-3


def test_mirror_signs_map_left_to_right_everywhere():
    s = K.mirror_signs()
    assert list(s) == [-1, -1, -1, 1, -1, -1, -1]
    rng = np.random.default_rng(0)
    a = K.arm("left")
    for _ in range(50):
        q = rng.uniform(a.lo, a.hi)
        Tl, Tr = K.fk("left", q), K.fk("right", s * q)
        assert np.allclose(Tr[:3, 3], M @ Tl[:3, 3], atol=1e-9)
        assert np.allclose(Tr[:3, 2], M @ Tl[:3, 2], atol=1e-9)       # approach axis mirrors too
        assert np.allclose(K.arm("right").lo, -K.arm("left").hi * (s == -1) + K.arm("left").lo * (s == 1), atol=1e-4)


def test_tcp_offset_matches_gripper_grasp_frame():
    """Re-derive the TCP from the pinch gripper's own YAML (grasp_frame vs finger joint1 origin, gripper frame)."""
    base = os.path.join(K.ROOT, "assets/robots/openarm/assets/end_effector/pinch_gripper/config/struct")
    txt = open(os.path.join(base, "reference_points.yaml")).read()
    gx = float(re.search(r"grasp_frame:\s*\n\s*parent:.*\n\s*origin:\s*\n\s*x:\s*([-\d.e]+)", txt).group(1))
    assert abs(gx - 0.138) < 1e-9
    assert abs(K.GRASP_BEYOND_PIVOT - (gx - 0.068)) < 1e-9
    for s in K.SIDES:
        tcp = K.arm(s).tcp[:3, 3]
        assert np.allclose(tcp, [-0.00143, 0.0, -0.138], atol=1e-4)


def test_rot_log_roundtrip():
    rng = np.random.default_rng(3)
    for _ in range(50):
        v = rng.normal(size=3)
        v *= rng.uniform(0, np.pi - 1e-3) / np.linalg.norm(v)
        R = K._axis_angle(v, np.linalg.norm(v))
        assert np.allclose(K.rot_log(R), v, atol=1e-6)


def test_ik_roundtrip_random_reachable_poses():
    """Targets = FK of random joint vectors (10 % margin inside the limits), solved from the rest pose with restarts.
    Requirement: < 2 mm and < 1 deg. Measured on the Mac: 80/80."""
    rng = np.random.default_rng(7)
    fails = []
    for s in K.SIDES:
        a = K.arm(s)
        m = 0.1 * (a.hi - a.lo)
        for i in range(40):
            q = rng.uniform(a.lo + m, a.hi - m)
            Tg = a.fk(q)
            qs, pe, re = K.ik(s, Tg, rng=rng)
            assert np.all(qs >= a.lo - 1e-9) and np.all(qs <= a.hi + 1e-9)
            if pe >= 2e-3 or re >= np.radians(1.0):
                fails.append((s, i, round(pe * 1000, 2), round(np.degrees(re), 2)))
    assert not fails, fails


def test_gripper_mapping_both_sides():
    for s in K.SIDES:
        assert C.gripper_to_joint(s, 0.0) == 0.0
        full = C.gripper_to_joint(s, 1.0)
        assert abs(abs(full) - 0.7854) < 1e-6
        lo, hi = K.arm(s).finger_lim
        assert lo - 1e-9 <= full <= hi + 1e-9
        for g in (0.0, 0.3, 1.0):
            assert abs(C.joint_to_gripper(s, C.gripper_to_joint(s, g)) - g) < 1e-9
