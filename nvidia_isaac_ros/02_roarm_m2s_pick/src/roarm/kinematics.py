"""RoArm-M2-S kinematics straight from the Waveshare URDF (no simulator needed).

Joint order (same as the URDF / real arm): q = [base, shoulder, elbow, gripper].
fk(q) gives 4x4 transforms of link frames in the robot base frame; ik_position() solves base/shoulder/elbow
for a TCP position (the 4-DOF arm cannot set the tool orientation independently).
"""
import numpy as np
from scipy.optimize import least_squares

DOF_NAMES = ["base_link_to_link1", "link1_to_link2", "link2_to_link3", "link3_to_gripper_link"]
LOWER = np.array([-3.1416, -1.5708, -1.0, 0.0])
UPPER = np.array([3.1416, 1.5708, 3.1416, 1.5])


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _tf(xyz, rpy):
    T = np.eye(4)
    T[:3, :3] = _rpy(*rpy)
    T[:3, 3] = xyz
    return T


def _rotz(a):
    T = np.eye(4)
    T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return T


H = np.pi / 2
J1 = _tf([0.0100000008759151, 0, 0.123059270461044], [0, 0, 0])
J2 = _tf([0, 0, 0], [-H, -H, 0])
J3 = _tf([0.236815132922094, 0.0300023995170449, 0], [0, 0, H])
J4 = _tf([0.002906, -0.21599, -0.00066683], [-H, 0, -H])
TCP = _tf([0.002, -0.2802, 0], [-H, 0, -H])


def fk(q):
    """Return dict of link-frame transforms in the base frame."""
    l1 = J1 @ _rotz(-q[0])
    l2 = l1 @ J2 @ _rotz(-q[1])
    l3 = l2 @ J3 @ _rotz(q[2])
    out = {"link1": l1, "link2": l2, "link3": l3, "hand_tcp": l3 @ TCP}
    if len(q) > 3:
        out["gripper_link"] = l3 @ J4 @ _rotz(q[3])
    return out


def tcp(q):
    return fk(q)["hand_tcp"][:3, 3]


def ik_position(target, q0=None, gripper=0.0):
    """Base/shoulder/elbow for a TCP position (base frame). Returns (q[4], error_m)."""
    target = np.asarray(target, float)
    yaw = np.arctan2(target[1], target[0])
    seeds = [q0[:3]] if q0 is not None else []
    seeds += [np.array([-yaw, s, e]) for s in (0.0, 0.6, -0.4) for e in (1.2, 2.0, 0.6)]
    best = None
    for s in seeds:
        r = least_squares(lambda x: tcp(np.r_[x, 0]) - target, s, bounds=(LOWER[:3], UPPER[:3]))
        if best is None or r.cost < best.cost:
            best = r
    q = np.r_[best.x, gripper]
    return q, float(np.linalg.norm(tcp(q) - target))


# ---------------- grasping ----------------
# Claw geometry (from the STL meshes, TCP frame: x = tool direction, y = jaw opening direction, z = jaw thickness):
# fixed jaw inner face at y ~ -0.010, moving jaw closed at q4 = 0 and opens towards +y (q4 = 0.6 -> 4.4 cm, 1.0 -> 6.5 cm).
GRIPPER_OPEN = 0.95
GRIPPER_CLOSED = 0.0
# The claw is asymmetric: the fixed jaw (part of link3) is the backstop at y = -0.010 and only the moving jaw swings,
# so the cube centre must sit beside the fixed jaw: y = -0.010 + half cube (0.0175) + 2 mm clearance.
GRASP_Y = 0.0095


def grasp_point(q, depth, y_off=GRASP_Y):
    """Point `depth` metres back from the jaw tips along the tool axis, `y_off` towards the moving jaw (base frame)."""
    T = fk(q)["hand_tcp"]
    return T[:3, 3] - depth * T[:3, 0] + y_off * T[:3, 1]


def grasp_offset(cube_yaw, arm_azimuth, size=0.035, clearance=0.003):
    """Sideways offset so a cube rotated relative to the claw clears the fixed jaw (inner face at y = -0.010)."""
    rel = (cube_yaw - arm_azimuth + np.pi / 4) % (np.pi / 2) - np.pi / 4
    half = size / 2 * (abs(np.cos(rel)) + abs(np.sin(rel)))
    return -0.010 + half + clearance


def ik_grasp(target, depth=0.012, gripper=GRIPPER_OPEN, q0=None, y_off=GRASP_Y):
    """Elbow-up IK placing the point `depth` behind the jaw tips at `target`. Returns (q[4], error_m)."""
    target = np.asarray(target, float)
    yaw = -np.arctan2(target[1], target[0])
    seeds = [q0[:3]] if q0 is not None else []
    seeds += [np.array([yaw, s, e]) for s, e in ((0.0, 1.5), (0.6, 1.0), (-0.3, 2.2), (0.3, 2.0))]
    best = None
    for s in seeds:
        r = least_squares(lambda x: grasp_point(np.r_[x, gripper], depth, y_off) - target, s,
                          bounds=(LOWER[:3], UPPER[:3]))
        if best is None or r.cost < best.cost:
            best = r
    return np.r_[best.x, gripper], float(np.sqrt(2 * best.cost))


# ---------------- wrist camera ----------------
CAM_W, CAM_H = 640, 480
CAM_FOCAL_MM, CAM_HAPERTURE_MM = 10.5, 20.955  # ~90 deg horizontal FOV
CAM_VAPERTURE_MM = CAM_HAPERTURE_MM * CAM_H / CAM_W
FX = CAM_W * CAM_FOCAL_MM / CAM_HAPERTURE_MM
FY = CAM_H * CAM_FOCAL_MM / CAM_VAPERTURE_MM
CX, CY = CAM_W / 2, CAM_H / 2


def _camera_in_tcp():
    """Camera on the back of the forearm, 10 cm behind the jaw tips, looking along the jaws (USD camera: -Z fwd, +Y up)."""
    look = np.array([1.0, 0.0, 0.18])
    look /= np.linalg.norm(look)
    up = np.array([0.0, 0.0, -1.0])
    up -= up.dot(look) * look
    up /= np.linalg.norm(up)
    zc = -look
    xc = np.cross(up, zc)
    T = np.eye(4)
    T[:3, :3] = np.c_[xc, up, zc]
    T[:3, 3] = [-0.10, 0.0, -0.035]
    return T


CAM_IN_LINK3 = TCP @ _camera_in_tcp()


def camera_pose(q):
    """Camera pose (4x4, USD camera convention) in the robot base frame."""
    return fk(q)["link3"] @ CAM_IN_LINK3


def unproject(us, vs, depth, q):
    """Pixels + distance_to_image_plane -> points in the robot base frame."""
    X = (us - CX) / FX * depth
    Y = -(vs - CY) / FY * depth
    P = np.stack([X, Y, -depth, np.ones_like(depth)], -1)
    return (P @ camera_pose(q).T)[:, :3]


def survey_pose(look_at=(0.21, 0.0, 0.0), yaw=0.0):
    """Arm raised, camera aimed at `look_at` from as high as possible."""
    from scipy.optimize import minimize

    tgt = np.asarray(look_at, float)

    def cost(x):
        T = camera_pose(np.r_[yaw, x, 0.0])
        d = tgt - T[:3, 3]
        d /= np.linalg.norm(d)
        return 5 * (1 - (-T[:3, 2]).dot(d)) - T[2, 3]

    best = min((minimize(cost, s, bounds=list(zip(LOWER[1:3], UPPER[1:3]))) for s in
                ([-0.3, 1.2], [0.0, 1.0], [-0.6, 1.6])), key=lambda r: r.fun)
    return np.r_[yaw, best.x, GRIPPER_OPEN]
