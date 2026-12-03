"""LeKiwi 3-wheel omni base: body twist <-> wheel speeds, pose integration, and a go-to-pose P controller.

Pure numpy (no Isaac imports); tests/test_omni_base.py. Geometry comes from the upstream URDF
(SIGRobotics-UIUC/LeKiwi @ efa608d, URDF/LeKiwi.urdf). `geometry_from_urdf()` recomputes it; the constants below are
its output, checked against the URDF by the tests whenever the URDF has been fetched.

Frames
- URDF base frame = link `base_plate_layer1-v5` (the URDF root). z up. The arm (shoulder_pan at y=+0.067) and the
  front camera mount sit on +y, the back wheel on -y: the robot's FORWARD is URDF +y.
- Body frame (used everywhere in this module): x forward, y left, z up = URDF frame rotated by -90 deg about z:
  body = (urdf_y, -urdf_x). A body yaw theta in the world means the URDF root prim has yaw theta + URDF_YAW_OFFSET.
- Pose = (x, y, theta) of the body frame in the world (z up).

Wheel geometry (from the URDF, numbers in the body frame)
- Joints: base_left_wheel, base_back_wheel, base_right_wheel (continuous). Their axes, expressed in the base frame,
  point radially outward: left (-0.866, 0.5), back (0, -1), right (0.866, 0.5) in URDF xy, i.e. wheels at 150, 270
  and 30 deg around URDF z (120 deg apart).
- Wheel centres: bounding-box centre of each wheel mesh (4-Omni-Directional-Wheel_Single_Body-v1*.stl) placed by
  the URDF chain. Distances from the base origin: left 0.1223 m, back 0.1422 m, right 0.1222 m. The back wheel sits
  2 cm further out than the side wheels in this URDF (the origin is not the wheel triangle's centroid); the matrix
  below uses each wheel's own lever arm, so that is handled exactly. LeRobot's lekiwi.py uses one base_radius
  0.125 m instead.
- Wheel radius: mesh bounding box is 0.1016 m across (a 4-inch omni wheel) -> 0.0508 m (LeRobot uses 0.05).
- Axle height: 0.0179 m above the base origin, so the wheel bottoms are 0.0329 m below it (BASE_Z_ON_GROUND).

Sign convention: positive joint velocity = right-handed rotation about the URDF joint axis. A wheel spinning at w
about outward axis a moves its centre at w * r * (a x z) when rolling without slip.
"""
import os
import xml.etree.ElementTree as ET

import numpy as np

WHEEL_JOINTS = ("base_left_wheel", "base_back_wheel", "base_right_wheel")
ARM_JOINTS = ("arm_shoulder_pan", "arm_shoulder_lift", "arm_elbow_flex", "arm_wrist_flex", "arm_wrist_roll",
              "arm_gripper")
BASE_LINK = "base_plate_layer1-v5"
URDF_YAW_OFFSET = -np.pi / 2          # root prim yaw = body yaw + this (body x = URDF +y)

# Derived by geometry_from_urdf() (URDF frame, metres). Kept as constants so nothing needs the 58 MB meshes at runtime.
WHEEL_RADIUS = 0.0508
WHEEL_POS_URDF = np.array([[-0.1062, 0.0606], [0.0006, -0.1422], [0.1057, 0.0613]])
WHEEL_AXIS_URDF = np.array([[-0.866025, 0.5], [0.0, -1.0], [0.866025, 0.5]])
WHEEL_AXLE_Z = 0.0179
BASE_Z_ON_GROUND = WHEEL_RADIUS - WHEEL_AXLE_Z   # base origin height when the wheels touch z=0 (0.0329 m)

# STS3215 at 12 V: ~0.222 s / 60 deg no-load -> ~4.7 rad/s. Keep margin.
MAX_WHEEL_SPEED = 4.0                 # rad/s


def urdf_to_body_xy(v):
    """URDF-frame xy -> body-frame xy (x forward = URDF +y, y left = URDF -x)."""
    v = np.asarray(v, float)
    return np.stack([v[..., 1], -v[..., 0]], axis=-1)


class OmniKinematics:
    """3x3 map between body twist (vx, vy, wz) and wheel joint speeds (rad/s) in WHEEL_JOINTS order."""

    def __init__(self, wheel_pos=None, wheel_axis=None, radius=WHEEL_RADIUS):
        p = urdf_to_body_xy(WHEEL_POS_URDF if wheel_pos is None else wheel_pos)
        a = urdf_to_body_xy(WHEEL_AXIS_URDF if wheel_axis is None else wheel_axis)
        a = a / np.linalg.norm(a, axis=1, keepdims=True)
        d = np.stack([a[:, 1], -a[:, 0]], axis=1)          # rolling direction a x z
        lever = p[:, 0] * d[:, 1] - p[:, 1] * d[:, 0]      # (p x d)_z
        self.radius = float(radius)
        self.pos, self.axis, self.roll_dir = p, a, d
        self.J = np.c_[d, lever] / self.radius               # wheel = J @ twist
        self.J_inv = np.linalg.inv(self.J)

    def inverse(self, twist):
        """Body twist (vx, vy, wz) -> wheel speeds (rad/s). Accepts (..., 3)."""
        return np.asarray(twist, float) @ self.J.T

    def forward(self, wheel_speeds):
        """Wheel speeds (rad/s) -> body twist (vx, vy, wz). Exact: J is square and invertible."""
        return np.asarray(wheel_speeds, float) @ self.J_inv.T

    def limit(self, twist, max_wheel=MAX_WHEEL_SPEED):
        """Scale a twist down uniformly (direction kept) so no wheel exceeds max_wheel."""
        w = np.abs(self.inverse(twist)).max()
        return np.asarray(twist, float) * (min(1.0, max_wheel / w) if w > 0 else 1.0)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def integrate(pose, twist, dt):
    """Advance world pose (x, y, theta) by a body twist held for dt (exact for constant twist)."""
    x, y, th = pose
    vx, vy, wz = twist
    if abs(wz) < 1e-9:
        dx, dy = vx * dt, vy * dt
    else:
        s, c = np.sin(wz * dt), np.cos(wz * dt)
        dx = (vx * s - vy * (1 - c)) / wz
        dy = (vx * (1 - c) + vy * s) / wz
    ct, st = np.cos(th), np.sin(th)
    return np.array([x + ct * dx - st * dy, y + st * dx + ct * dy, wrap(th + wz * dt)])


class GoToPose:
    """P control in the body frame with speed limits and a stop tolerance. step(pose, goal) -> (twist, done).

    The world position error is rotated into the body frame, so the omni base drives straight at the goal while
    turning at the same time. Linear speed is clipped to v_max (direction kept), yaw rate to w_max, then the whole
    twist is scaled so no wheel exceeds max_wheel. Once inside both tolerances it outputs zero and done=True.
    """

    def __init__(self, kin=None, kp_lin=1.5, kp_ang=2.0, v_max=0.25, w_max=1.2, max_wheel=MAX_WHEEL_SPEED,
                 pos_tol=0.01, yaw_tol=np.radians(2.0)):
        self.kin = kin or OmniKinematics()
        self.kp_lin, self.kp_ang, self.v_max, self.w_max = kp_lin, kp_ang, v_max, w_max
        self.max_wheel, self.pos_tol, self.yaw_tol = max_wheel, pos_tol, yaw_tol

    def error(self, pose, goal):
        """-> (body-frame xy error, yaw error)."""
        dx, dy = goal[0] - pose[0], goal[1] - pose[1]
        c, s = np.cos(pose[2]), np.sin(pose[2])
        return np.array([c * dx + s * dy, -s * dx + c * dy]), wrap(goal[2] - pose[2])

    def step(self, pose, goal):
        e, eth = self.error(pose, goal)
        if np.linalg.norm(e) < self.pos_tol and abs(eth) < self.yaw_tol:
            return np.zeros(3), True
        v = self.kp_lin * e
        n = np.linalg.norm(v)
        if n > self.v_max:
            v *= self.v_max / n
        wz = float(np.clip(self.kp_ang * eth, -self.w_max, self.w_max))
        return self.kin.limit(np.r_[v, wz], self.max_wheel), False


# ---------------------------------------------------------------- geometry from the URDF (numpy, no Isaac)
def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _origin(el):
    T = np.eye(4)
    if el is not None:
        T[:3, :3] = _rpy(*map(float, el.get("rpy", "0 0 0").split()))
        T[:3, 3] = list(map(float, el.get("xyz", "0 0 0").split()))
    return T


def _stl_vertices(path):
    """Binary STL -> (N, 3) vertices."""
    with open(path, "rb") as f:
        data = f.read()
    n = int(np.frombuffer(data[80:84], np.uint32)[0])
    tri = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return tri["v"].reshape(-1, 3).astype(float)


def geometry_from_urdf(urdf_path):
    """-> dict(radius, pos[3,2], axis[3,2], axle_z) in the URDF base frame, wheels in WHEEL_JOINTS order.

    Axis = joint axis rotated into the base frame. Centre/radius = bounding box of the wheel mesh hanging below each
    wheel joint (needs URDF/meshes, i.e. tools/fetch_assets.sh)."""
    root = ET.parse(urdf_path).getroot()
    parent = {}
    joint_by_name = {}
    for j in root.findall("joint"):
        child = j.find("child").get("link")
        parent[child] = (j.find("parent").get("link"), _origin(j.find("origin")))
        joint_by_name[j.get("name")] = j

    def world(link):
        T = np.eye(4)
        while link in parent:
            p, Tj = parent[link]
            T = Tj @ T
            link = p
        return T

    links = {l.get("name"): l for l in root.findall("link")}
    children = {}
    for j in root.findall("joint"):
        children.setdefault(j.find("parent").get("link"), []).append(j.find("child").get("link"))
    radius, pos, axis, axle_z = [], [], [], []
    for name in WHEEL_JOINTS:
        j = joint_by_name[name]
        child = j.find("child").get("link")
        Tj = world(child)
        ax = Tj[:3, :3] @ np.array(list(map(float, j.find("axis").get("xyz").split())))
        # the wheel mesh is on a fixed child of the joint's child link: search the subtree for a link with a mesh
        pts, stack = [], [child]
        while stack:
            ln = stack.pop()
            stack.extend(children.get(ln, []))
            for v in links[ln].findall("visual"):
                m = v.find("geometry/mesh")
                if m is None or "Wheel" not in m.get("filename"):
                    continue
                scale = np.array(list(map(float, m.get("scale", "1 1 1").split())))
                P = _stl_vertices(os.path.join(os.path.dirname(urdf_path), m.get("filename"))) * scale
                T = world(ln) @ _origin(v.find("origin"))
                with np.errstate(all="ignore"):   # spurious macOS Accelerate matmul warnings
                    pts.append(P @ T[:3, :3].T + T[:3, 3])
        P = np.concatenate(pts)
        c, size = (P.max(0) + P.min(0)) / 2, P.max(0) - P.min(0)
        radius.append(size[2] / 2)
        pos.append(c[:2])
        axis.append(ax[:2] / np.linalg.norm(ax[:2]))
        axle_z.append(c[2])
    return {"radius": float(np.mean(radius)), "pos": np.array(pos), "axis": np.array(axis),
            "axle_z": float(np.mean(axle_z))}
