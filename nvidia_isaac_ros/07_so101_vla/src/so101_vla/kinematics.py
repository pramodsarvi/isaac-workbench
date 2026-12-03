"""SO-101 forward/inverse kinematics read from the bundled URDF (no hand-copied numbers).

fk(q) -> 4x4 pose of a link (default gripper_frame_link, the tool point between the jaws) in base_link.
ik(target, ...) -> 5 arm joints via damped least squares on position (+ optional tool pitch), within URDF limits.
Pure numpy; CPU-tested in tests/test_kinematics.py and checked against the sim in tools/check_fk.py (GPU box).
"""
import os
import xml.etree.ElementTree as ET

import numpy as np

URDF = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "robots", "so101", "urdf", "so101.urdf")
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
TOOL = "gripper_frame_link"


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(a, t):
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


class Chain:
    def __init__(self, urdf=URDF, tip=TOOL):
        root = ET.parse(urdf).getroot()
        by_child = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            ax = j.find("axis")
            lim = j.find("limit")
            by_child[j.find("child").get("link")] = dict(
                name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"), xyz=xyz, R=_rpy(*rpy),
                axis=np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else None,
                lim=(float(lim.get("lower")), float(lim.get("upper"))) if lim is not None and j.get("type") != "fixed"
                else None)
        self.joints, link = [], tip
        while link in by_child:
            self.joints.insert(0, by_child[link])
            link = by_child[link]["parent"]
        self.base = link
        self.names = [j["name"] for j in self.joints if j["type"] == "revolute"]
        self.limits = {j["name"]: j["lim"] for j in self.joints if j["lim"]}

    def fk(self, q):
        """q: dict name->rad or sequence in self.names order. Returns 4x4 tip pose in the base frame."""
        if not isinstance(q, dict):
            q = dict(zip(self.names, q))
        T = np.eye(4)
        for j in self.joints:
            A = np.eye(4)
            A[:3, :3], A[:3, 3] = j["R"], j["xyz"]
            if j["type"] == "revolute":
                B = np.eye(4)
                B[:3, :3] = _axis_angle(j["axis"], q.get(j["name"], 0.0))
                A = A @ B
            T = T @ A
        return T


_ARM = None


def arm():
    global _ARM
    if _ARM is None:
        _ARM = Chain()
        assert tuple(_ARM.names) == ARM, _ARM.names
    return _ARM


def fk(q5):
    return arm().fk(q5)


def ik(pos, q0=None, pitch=None, iters=200, tol=1e-4, lo=None, hi=None):
    """Joint angles (5, rad) putting the tool point at pos (m, base frame). pitch: desired angle (rad) of the tool
    z-axis below horizontal (pi/2 = pointing straight down), None = position only. Returns (q, position error m)."""
    c = arm()
    lo = np.array([c.limits[n][0] for n in ARM]) if lo is None else np.asarray(lo, float)
    hi = np.array([c.limits[n][1] for n in ARM]) if hi is None else np.asarray(hi, float)
    q = np.clip(np.zeros(5) if q0 is None else np.asarray(q0, float).copy(), lo, hi)
    pos = np.asarray(pos, float)

    def err(qq):
        T = c.fk(qq)
        e = pos - T[:3, 3]
        if pitch is None:
            return e
        z = T[:3, 2]
        return np.append(e, 0.05 * (np.arcsin(np.clip(-z[2], -1, 1)) - pitch))  # 0.05 m per rad weighting

    for _ in range(iters):
        e = err(q)
        if np.linalg.norm(e[:3]) < tol and (pitch is None or abs(e[3]) < 0.05 * 0.02):
            break
        J = np.zeros((len(e), 5))
        for i in range(5):
            dq = np.zeros(5)
            dq[i] = 1e-6
            J[:, i] = (err(q) - err(q + dq)) / 1e-6  # = d(tool pose)/dq, since err = target - pose
        lam = 1e-3
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + lam * np.eye(len(e)), e), lo, hi)
    return q, float(np.linalg.norm(pos - c.fk(q)[:3, 3]))


# ---------------------------------------------------------------- gravity
_GRAV = None


def _gravity_model():
    """Per link with mass: (mass, COM in link frame, Chain to that link). Built once from the URDF inertials."""
    global _GRAV
    if _GRAV is None:
        root = ET.parse(URDF).getroot()
        _GRAV = []
        for link in root.findall("link"):
            i = link.find("inertial")
            if i is None or link.get("name") == arm().base:
                continue
            o = i.find("origin")
            com = np.array([float(v) for v in (o.get("xyz") if o is not None else "0 0 0").split()])
            ch = Chain(tip=link.get("name"))
            if ch.base == arm().base:
                _GRAV.append((float(i.find("mass").get("value")), com, ch))
    return _GRAV


def gravity_torques(q5, payload=0.0, g=9.81):
    """Static gravity torque (N*m) on each of the 5 arm joints at q5, plus an optional payload at the tool point.
    A position drive of stiffness k sags by tau/k rad; sim_env adds that to its targets (feed-forward)."""
    q = dict(zip(ARM, q5))
    c = arm()
    T, axes = np.eye(4), []
    for j in c.joints:                       # world origin and axis of every revolute joint
        A = np.eye(4)
        A[:3, :3], A[:3, 3] = j["R"], j["xyz"]
        T = T @ A
        if j["type"] == "revolute":
            axes.append((j["name"], T[:3, 3].copy(), T[:3, :3] @ (j["axis"] / np.linalg.norm(j["axis"]))))
            B = np.eye(4)
            B[:3, :3] = _axis_angle(j["axis"], q[j["name"]])
            T = T @ B
    loads = [(m, (ch.fk(q) @ np.r_[com, 1.0])[:3], set(ch.names)) for m, com, ch in _gravity_model()]
    if payload:
        loads.append((payload, c.fk(q)[:3, 3], set(ARM)))
    fg = np.array([0.0, 0.0, -g])
    return np.array([sum(np.dot(np.cross(p - o, m * fg), ax) for m, p, names in loads if name in names)
                     for name, o, ax in axes])
