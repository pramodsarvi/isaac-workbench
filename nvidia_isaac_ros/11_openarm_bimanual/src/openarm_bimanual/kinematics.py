"""OpenArm 2.0 bimanual forward/inverse kinematics read from the bundled URDF (no hand-copied joint numbers).

Frames: everything is in the URDF root `world` (= robot body base, `openarm_body_link0`): +x forward, +y left, +z up.
Each arm hangs straight down at q = 0 and its `openarm_<side>_ee_base_link` then has the world orientation.

TCP: the URDF (default_bimanual preset, emit_grasp_frame=false) does not emit the pinch gripper's grasp frame, so it is
added here from the gripper's own reference point (assets/.../pinch_gripper/config/struct/reference_points.yaml,
`grasp_frame`): 70 mm beyond the finger pivots along the fingers, i.e. (-0.00143, 0, -0.138) in ee_base_link, same
orientation as ee_base_link. So the tool approaches along -z of the TCP frame and the fingers close along its y axis.
tests/test_kinematics.py re-derives the offset from the YAML so a new asset pin cannot silently change it.

Pure numpy (xml.etree): fk(side, q7) -> 4x4, ik(side, T, q0) -> (q7, pos err m, rot err rad) by damped least squares
with joint limits and a null-space pull toward a comfortable posture (7 joints, 6-D target).
"""
import os
import xml.etree.ElementTree as ET

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
URDF = os.path.join(ROOT, "assets", "robots", "openarm", "urdf", "openarm_v2.urdf")
SIDES = ("left", "right")
ARM_JOINTS = {s: tuple(f"openarm_{s}_joint{i}" for i in range(1, 8)) for s in SIDES}
FINGER_JOINT = {s: f"openarm_{s}_finger_joint1" for s in SIDES}          # finger_joint2 mimics it (multiplier 1)
FINGER_MIMIC = {s: f"openarm_{s}_finger_joint2" for s in SIDES}
EE_LINK = {s: f"openarm_{s}_ee_base_link" for s in SIDES}
WRIST_CAM_LINK = {s: f"openarm_{s}_camera_optical_frame" for s in SIDES}  # Arducam B0495 on each gripper (ROS optical)
HEAD_CAM_LINK = "openarm_body_zed_left_camera_frame_optical"             # ZED Mini left eye on the body mount
GRASP_BEYOND_PIVOT = 0.138 - 0.068   # grasp_frame.x - finger joint1 origin.x in the gripper's own frame (YAML), m


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(a, t):
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def rot_log(R):
    """Rotation matrix -> rotation vector (axis * angle), robust near 0 and pi."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-7:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th > np.pi - 1e-4:
        B = (R + np.eye(3)) / 2
        k = int(np.argmax(np.diag(B)))
        a = B[:, k] / np.sqrt(B[k, k])
        return a * th
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def pose(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


class Robot:
    """All joints of the URDF, indexed by child link."""

    def __init__(self, urdf=URDF):
        root = ET.parse(urdf).getroot()
        self.by_child, self.joint = {}, {}
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            ax, lim, mim = j.find("axis"), j.find("limit"), j.find("mimic")
            d = dict(name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"),
                     child=j.find("child").get("link"), xyz=xyz, R=_rpy(*rpy),
                     axis=np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else None,
                     lim=(float(lim.get("lower")), float(lim.get("upper")))
                     if lim is not None and j.get("type") in ("revolute", "prismatic") else None,
                     mimic=mim.get("joint") if mim is not None else None)
            self.by_child[d["child"]] = d
            self.joint[d["name"]] = d
        self.links = [link.get("name") for link in root.findall("link")]
        roots = set(self.by_child[c]["parent"] for c in self.by_child) - set(self.by_child)
        assert len(roots) == 1, roots
        self.root = roots.pop()

    def path(self, tip):
        js, link = [], tip
        while link in self.by_child:
            js.insert(0, self.by_child[link])
            link = self.by_child[link]["parent"]
        return js

    def actuated(self):
        return [n for n, j in self.joint.items() if j["type"] == "revolute" and j["mimic"] is None]

    def link_pose(self, link, q):
        """q: dict joint name -> rad (missing = 0). 4x4 pose of `link` in world."""
        T = np.eye(4)
        for j in self.path(link):
            T = T @ pose(j["R"], j["xyz"])
            if j["type"] == "revolute":
                T = T @ pose(_axis_angle(j["axis"], q.get(j["name"], 0.0)), np.zeros(3))
        return T


class Arm:
    """One 7-joint arm: world -> ee_base_link -> TCP."""

    def __init__(self, robot, side):
        self.side = side
        self.chain = robot.path(EE_LINK[side])
        self.names = ARM_JOINTS[side]
        got = tuple(j["name"] for j in self.chain if j["type"] == "revolute")
        assert got == self.names, got
        self.lo = np.array([robot.joint[n]["lim"][0] for n in self.names])
        self.hi = np.array([robot.joint[n]["lim"][1] for n in self.names])
        f1 = robot.joint[FINGER_JOINT[side]]
        f2 = robot.joint[FINGER_MIMIC[side]]
        pivot = (f1["xyz"] + f2["xyz"]) / 2                  # midway between the two finger pivots, in ee_base_link
        self.tcp = pose(np.eye(3), pivot + np.array([0, 0, -GRASP_BEYOND_PIVOT]))
        self.finger_lim = f1["lim"]
        # constant world transforms folded around each revolute joint, for fast FK + analytic Jacobian
        self._pre, self._axes = [], []
        A = np.eye(4)
        for j in self.chain:
            A = A @ pose(j["R"], j["xyz"])
            if j["type"] == "revolute":
                self._pre.append(A)
                self._axes.append(j["axis"] / np.linalg.norm(j["axis"]))
                A = np.eye(4)
        self._post = A

    def frames(self, q):
        """-> (list of (joint origin, joint axis) in world, TCP 4x4)."""
        T, out = np.eye(4), []
        for A, a, qi in zip(self._pre, self._axes, q):
            T = T @ A
            out.append((T[:3, 3].copy(), T[:3, :3] @ a))
            T = T @ pose(_axis_angle(a, qi), np.zeros(3))
        return out, T @ self._post @ self.tcp

    def fk(self, q, tcp=True):
        _, T = self.frames(q)
        return T if tcp else T @ np.linalg.inv(self.tcp)

    def jacobian(self, q):
        js, T = self.frames(q)
        p = T[:3, 3]
        J = np.zeros((6, 7))
        for i, (o, a) in enumerate(js):
            J[:3, i] = np.cross(a, p - o)
            J[3:, i] = a
        return J, T

    def ik(self, T_goal, q0=None, iters=300, pos_tol=2e-4, rot_tol=np.radians(0.2), w_rot=0.3, lam=1e-2,
           q_rest=None, k_null=0.05, lo=None, hi=None):
        """Damped least squares on [position; w_rot * orientation] (orientation optional: T_goal 3-vector = position
        only). Joint limits by clipping each step; null-space pull toward q_rest. -> (q7, pos err m, rot err rad)."""
        lo = self.lo if lo is None else np.asarray(lo, float)
        hi = self.hi if hi is None else np.asarray(hi, float)
        q = np.clip(np.asarray(q0 if q0 is not None else rest(self.side), float).copy(), lo, hi)
        q_rest = rest(self.side) if q_rest is None else np.asarray(q_rest, float)
        T_goal = np.asarray(T_goal, float)
        pos_only = T_goal.shape == (3,)
        p_goal = T_goal if pos_only else T_goal[:3, 3]
        for _ in range(iters):
            J, T = self.jacobian(q)
            ep = p_goal - T[:3, 3]
            er = np.zeros(3) if pos_only else rot_log(T_goal[:3, :3] @ T[:3, :3].T)
            if np.linalg.norm(ep) < pos_tol and np.linalg.norm(er) < rot_tol:
                break
            if pos_only:
                Jw, e = J[:3], ep
            else:
                Jw, e = np.vstack([J[:3], w_rot * J[3:]]), np.r_[ep, w_rot * er]
            n = np.linalg.norm(e)
            if n > 0.05:                         # clamp the task-space step: keeps DLS in its linear region
                e = e * 0.05 / n
            JJt = Jw @ Jw.T + lam ** 2 * np.eye(len(e))
            Jp = Jw.T @ np.linalg.inv(JJt)
            dq = Jp @ e + k_null * (np.eye(7) - Jp @ Jw) @ (q_rest - q)
            q = np.clip(q + dq, lo, hi)
        T = self.fk(q)
        perr = float(np.linalg.norm(p_goal - T[:3, 3]))
        rerr = 0.0 if pos_only else float(np.linalg.norm(rot_log(T_goal[:3, :3] @ T[:3, :3].T)))
        return q, perr, rerr


# Rest posture, also the IK seed and null-space target: hand beside the body, outboard of the table centre (TCP
# ~(0.25, +-0.30, 0.42), tool pitched 30 deg down, fingers level), so a hand leaving rest never sweeps through the
# middle where the other hand works. Found by IK, rounded. Given for the left arm; the right one is its mirror image
# (right_q = mirror_signs() * left_q).
REST_LEFT = np.array([0.35, -0.3, -0.45, 1.7, -0.2, -0.45, -0.45])
# second IK seed (left; mirrored for right): upper arm forward-down, elbow bent, wrist neutral. Solves the outboard
# headings (e.g. the left hand heading slightly left) that the rest posture's branch misses.
SEED2_LEFT = np.array([-0.5, 0.15, 0.0, 1.4, 0.0, 0.0, 0.0])

_ROBOT = None
_ARMS = {}


def robot():
    global _ROBOT
    if _ROBOT is None:
        _ROBOT = Robot()
    return _ROBOT


def arm(side):
    if side not in _ARMS:
        _ARMS[side] = Arm(robot(), side)
    return _ARMS[side]


def mirror_signs():
    """s with right_q = s * left_q giving the y-mirror image (rotation axes are pseudovectors: a -> -M a)."""
    M = np.diag([1.0, -1.0, 1.0])
    s = []
    for jl, jr in zip(ARM_JOINTS["left"], ARM_JOINTS["right"]):
        al, ar = robot().joint[jl]["axis"], robot().joint[jr]["axis"]
        d = float(np.dot(ar, -M @ al))
        assert abs(abs(d) - 1) < 1e-9, (jl, jr)
        s.append(np.sign(d))
    return np.array(s)


def rest(side):
    return REST_LEFT.copy() if side == "left" else mirror_signs() * REST_LEFT


def fk(side, q7):
    return arm(side).fk(np.asarray(q7, float))


def ik(side, T_goal, q0=None, restarts=10, pos_tol=2e-3, rot_tol=np.radians(1.0), rng=None, **kw):
    """IK from q0 (if given), the rest pose and the second seed, then random restarts uniform inside the joint limits
    (each attempt pulls toward its own seed in the null space). -> (q7, pos err, rot err) of the best attempt."""
    a = arm(side)
    rng = rng or np.random.default_rng(0)
    seeds = [rest(side) if q0 is None else np.asarray(q0, float)]
    if q0 is not None:
        seeds.append(rest(side))
    seeds.append(SEED2_LEFT if side == "left" else mirror_signs() * SEED2_LEFT)
    best = None
    for k in range(restarts + len(seeds)):
        s = seeds[k] if k < len(seeds) else rng.uniform(a.lo, a.hi)   # restarts: anywhere inside the limits
        q, pe, re = a.ik(T_goal, q0=s, **({"q_rest": s} | kw))
        if best is None or pe + 0.05 * re < best[1] + 0.05 * best[2]:
            best = (q, pe, re)
        if pe < pos_tol and re < rot_tol:
            break
    return best
