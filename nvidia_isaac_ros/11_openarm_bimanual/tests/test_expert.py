"""Run the scripted bimanual expert over random tasks without Isaac Sim and check every target with the numpy FK."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from openarm_bimanual import contract as C  # noqa: E402
from openarm_bimanual import expert as E  # noqa: E402
from openarm_bimanual import kinematics as K  # noqa: E402
from openarm_bimanual import tasks as T  # noqa: E402

N = 10                       # random tasks per kind
MIN_OK = 9                   # required plan rate (measured on the Mac: 10/10 for both tasks, see HISTORY)
_CACHE = {}


def plans(kind):
    if kind not in _CACHE:
        rng = np.random.default_rng({"handover": 11, "lift": 12}[kind])
        out = []
        for _ in range(N):
            task = T.sample(kind, rng)
            pl = E.plan(task, rng=rng)
            out.append((task, pl))
        _CACHE[kind] = out
    return _CACHE[kind]


def ok_plans(kind):
    return [(t, p) for t, p in plans(kind) if p.ok]


def tcps(A):
    return (np.array([K.fk("left", a[C.SL["left"]]) for a in A]),
            np.array([K.fk("right", a[C.SL["right"]]) for a in A]))


def arm_points(side, q7):
    """Joint origins + wrist (ee_base_link) + TCP of one arm, world frame."""
    js, Ttcp = K.arm(side).frames(q7)
    return np.array([o for o, _ in js] + [Ttcp[:3, 3]])


@pytest.mark.parametrize("kind", T.TASKS)
def test_plan_rate(kind):
    bad = [(p.why, t) for t, p in plans(kind) if not p.ok]
    assert N - len(bad) >= MIN_OK, bad


@pytest.mark.parametrize("kind", T.TASKS)
def test_targets_within_limits_and_smooth(kind):
    lo, hi = C.limits()
    for task, pl in ok_plans(kind):
        A, ph = pl.arrays()
        assert A.shape[1] == 16 and np.isfinite(A).all() and len(ph) == len(A)
        assert (A >= lo - 1e-6).all() and (A <= hi + 1e-6).all()
        steps = np.abs(np.diff(np.vstack([C.rest(), A]), axis=0))
        arm = np.r_[np.arange(0, 7), np.arange(8, 15)]
        assert steps[:, arm].max() <= E.MAX_STEP + 1e-9, np.degrees(steps[:, arm].max())
        assert steps[:, [7, 15]].max() <= 0.35            # gripper moves over >= 3 steps


@pytest.mark.parametrize("kind", T.TASKS)
def test_tcp_clearance_outside_contact(kind):
    """TCPs never closer than CLEARANCE except in the handover contact phases (then >= CONTACT_CLEARANCE);
    any two points of the two arms (joint origins, wrist, TCP) never closer than 6 cm."""
    for task, pl in ok_plans(kind):
        A, ph = pl.arrays()
        L, R = tcps(A)
        d = np.linalg.norm(L[:, :3, 3] - R[:, :3, 3], axis=1)
        contact = np.isin(ph, E.CONTACT_PHASES)
        assert d[~contact].min() >= E.CLEARANCE, (d[~contact].min(), ph[~contact][d[~contact].argmin()])
        if contact.any():
            assert d[contact].min() >= E.CONTACT_CLEARANCE, d[contact].min()
        for a in A[::3]:
            pl_, pr_ = arm_points("left", a[C.SL["left"]]), arm_points("right", a[C.SL["right"]])
            assert np.linalg.norm(pl_[:, None] - pr_[None], axis=2).min() >= 0.06


@pytest.mark.parametrize("kind", T.TASKS)
def test_arms_stay_above_table(kind):
    (x0, y0), (sx, sy) = T.TABLE_CENTER, T.TABLE_SIZE
    for task, pl in ok_plans(kind):
        A, _ = pl.arrays()
        for a in A[::2]:
            for s in K.SIDES:
                P = arm_points(s, a[C.SL[s]])
                over = (np.abs(P[:, 0] - x0) < sx / 2) & (np.abs(P[:, 1] - y0) < sy / 2)
                assert (P[over, 2] > T.TABLE_Z + 0.01).all(), P[over].round(3)


def test_handover_grasps_hit_the_baton():
    for task, pl in ok_plans("handover"):
        A, ph = pl.arrays()
        L, R = tcps(A)
        names = [k for k, _ in pl.keyframes]
        assert names.index("grasp") < names.index("lift") < names.index("meet") < names.index("handover_reach") \
            < names.index("handover_grasp") < names.index("handover_release") < names.index("carry") \
            < names.index("place") < names.index("release")
        i = np.where(ph == "grasp")[0][0]                 # left closes here
        assert np.linalg.norm(L[i, :3, 3] - np.r_[task.xy, T.TABLE_Z + task.grip_left]) < 2e-3
        # left holds it closed from the grasp until the release; right closed from its grasp until the release
        held_l = np.isin(ph, ["lift", "meet", "handover_approach", "handover_reach", "handover_grasp"])
        assert (A[held_l, 7] == E.G_CLOSED).all()
        held_r = np.isin(ph, ["handover_release", "handover_retreat", "left_home", "carry", "place"])
        assert (A[held_r, 15] == E.G_CLOSED).all()
        # at the handover both hands pinch the same vertical axis, left above right by grip_left - grip_right
        j = np.where(ph == "handover_grasp")[0][0]
        dl = L[j, :3, 3] - R[j, :3, 3]
        assert np.linalg.norm(dl[:2]) < 2e-3 and abs(dl[2] - (task.grip_left - task.grip_right)) < 2e-3
        # carrying keeps the baton upright: the held hand's approach pitch does not change (yaw-only rotations)
        for side, Ts, held in (("left", L, held_l), ("right", R, held_r)):
            zz = Ts[held, 2, 2]
            assert np.ptp(zz) < np.sin(np.radians(1.0)), (side, np.ptp(zz))
        # placed: right TCP at the mark, baton bottom 5 mm above the table
        k = np.where(ph == "release")[0][0]
        assert np.linalg.norm(R[k, :3, 3] - np.r_[task.place_xy, T.TABLE_Z + task.grip_right + 0.005]) < 2e-3


def test_lift_grasps_walls_and_moves_rigidly():
    for task, pl in ok_plans("lift"):
        A, ph = pl.arrays()
        L, R = tcps(A)
        i = np.where(ph == "grasp")[0][0]
        for side, Ts in (("left", L), ("right", R)):
            assert np.linalg.norm(Ts[i, :3, 3] - task.grip_point(side)) < 2e-3
        moving = np.isin(ph, ["grasp", "lift", "hold", "lower"])
        sep = np.linalg.norm(L[moving, :3, 3] - R[moving, :3, 3], axis=1)
        assert np.ptp(sep) < 3e-3                       # the two grips keep their distance: no squeezing/pulling
        assert (A[moving & (ph != "grasp"), 7] == E.G_CLOSED).all() and (A[moving & (ph != "grasp"), 15] == 0).all()
        h = np.where(ph == "hold")[0]
        assert abs(L[h[0], 2, 3] - L[i, 2, 3] - T.LIFT_H) < 2e-3
        assert len(h) >= T.HOLD_S * C.FPS


def test_success_checks():
    task = T.sample_lift(np.random.default_rng(0))
    z0 = T.TABLE_Z + task.size[2] / 2
    fps = C.FPS
    up = [z0] * 10 + [z0 + T.LIFT_H] * int(T.HOLD_S * fps) + [z0] * 10
    assert T.lift_success(task, up, [0.0] * len(up), fps)
    assert not T.lift_success(task, up, [0.3] * len(up), fps)
    h = T.sample_handover(np.random.default_rng(0))
    p = np.r_[h.place_xy, T.TABLE_Z + h.height / 2]
    assert T.handover_success(h, p, [0, 0, 1.0], False, False)
    assert not T.handover_success(h, p + [0.05, 0, 0], [0, 0, 1.0], False, False)
    assert not T.handover_success(h, p, [0, 1.0, 0], False, False)


# ---------------------------------------------------------------- gripper meshes vs table and tote
def _stl(path):
    b = open(path, "rb").read()
    n = int(np.frombuffer(b[80:84], np.uint32)[0])
    d = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]))
    return np.unique(d["v"].reshape(-1, 3).astype(float), axis=0)


_MESH = {}


def gripper_points(side, a16):
    """World-frame collision-mesh vertices of the hand housing and both fingers (fingers at the commanded opening)."""
    import xml.etree.ElementTree as ET
    if not _MESH:
        for link in ET.parse(K.URDF).getroot().findall("link"):
            m = link.find("collision/geometry/mesh")
            if m is not None and "_ee_" in link.get("name"):
                sc = np.array([float(v) for v in m.get("scale", "1 1 1").split()])
                _MESH[link.get("name")] = _stl(os.path.join(os.path.dirname(K.URDF), m.get("filename"))) * sc
    r = K.robot()
    Teb = K.arm(side).fk(a16[C.SL[side]], tcp=False)
    f = C.gripper_to_joint(side, a16[C.GI[side]])
    out = []
    for name in (f"openarm_{side}_ee_base_link", f"openarm_{side}_ee_link1", f"openarm_{side}_ee_link2"):
        Tl = Teb
        if not name.endswith("ee_base_link"):
            j = r.by_child[name]
            Tl = Teb @ K.pose(j["R"], j["xyz"]) @ K.pose(K._axis_angle(j["axis"], f), np.zeros(3))
        out.append((Tl[:3, :3] @ _MESH[name].T).T + Tl[:3, 3])
    return np.vstack(out)


def test_gripper_meshes_clear_table():
    for kind in T.TASKS:
        for task, pl in ok_plans(kind)[:4]:
            A, _ = pl.arrays()
            for a in A[::3]:
                for s in K.SIDES:
                    P = gripper_points(s, a)
                    over = P[:, 0] > T.TABLE_CENTER[0] - T.TABLE_SIZE[0] / 2
                    assert (P[over, 2] > T.TABLE_Z + 0.01).all(), (kind, (P[over, 2] - T.TABLE_Z).min())


def test_gripper_meshes_clear_tote():
    """Hands never enter the tote's floor, front or back wall; they enter the side-wall plane (the tab they pinch and
    the wall under it) only while pinching (grasp .. release)."""
    pinch = {"grasp", "lift", "hold", "lower", "release"}
    for task, pl in ok_plans("lift")[:4]:
        A, ph = pl.arrays()
        D, W, H = task.size
        t = task.wall
        c, s_ = np.cos(task.yaw), np.sin(task.yaw)
        for a, p in zip(A[::2], ph[::2]):
            for side in K.SIDES:
                P = gripper_points(side, a)
                d = P[:, :2] - task.xy
                lx, ly, z = c * d[:, 0] + s_ * d[:, 1], -s_ * d[:, 0] + c * d[:, 1], P[:, 2] - T.TABLE_Z
                low = z < H
                ends = low & (np.abs(np.abs(lx) - (D / 2 - t / 2)) < t / 2) & (np.abs(ly) < W / 2)
                floor = (np.abs(lx) < D / 2) & (np.abs(ly) < W / 2) & (z < t)
                assert not (ends | floor).any(), (p, side)
                if p not in pinch:
                    sides = (np.abs(lx) < D / 2) & (np.abs(np.abs(ly) - (W / 2 - t / 2)) < t / 2)
                    tab = (np.abs(lx - T.TAB_FWD) < task.tab[0] / 2) & (z < H + task.tab[1])
                    assert not (sides & (low | tab)).any(), (p, side)
