"""MockLeKiwi: numpy stand-in for the robot + room, CPU only. Used by tests and `scripts/run_app.py --backend mock`.

- Base: true pose integrated with omni_base.integrate (exact for a constant twist over one control period), twist
  limited by the wheel speed cap via OmniKinematics. A deadman zeroes the twist if no command arrives for
  cmd_timeout_s of (mock) time, as the LeRobot host does after 0.5 s.
- Odometry: the true motion with an optional error model (scale error, yaw-rate bias, noise) so drift can be
  studied; get_pose() returns ODOMETRY, true_pose is for tests and the UI's "ground truth" marker.
- Arm: targets are applied immediately (one control step). Grasp: when the jaws close with the tool point within
  GRASP_RADIUS of an object, that object is attached; it is released (delivered) when the jaws open.
- Cameras: "front" renders what the robot faces: shelf boxes with QR labels "SKU:<name>#<serial>" (decodable by
  cv2.QRCodeDetector) or table objects as coloured discs with their names. Rendering only; detection of table
  objects in the mock uses ground truth through MockDetector (app/perception.py), QR decoding uses the pixels.
"""
import numpy as np

from lekiwi_mobile_pick import omni_base as B
from lekiwi_mobile_pick.robot.arm import Mount
from lekiwi_mobile_pick.robot.base import LeKiwiBackend, stow_pose

GRASP_RADIUS = 0.035
FRAME_W, FRAME_H = 640, 480


class MockClock:
    """Simulated time, advanced by step(); lets tests run watchdog/deadman logic without sleeping."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class MockLeKiwi(LeKiwiBackend):
    name = "mock"

    def __init__(self, room, start_pose=None, control_hz=15.0, mount=None, odom_drift=None, cmd_timeout_s=0.5,
                 seed=0, catalog=None):
        super().__init__(control_hz)
        self.room = room
        self.kin = B.OmniKinematics()
        self.mount = mount or Mount()
        self.clock = MockClock()
        self.true_pose = np.array(room.home.pose if start_pose is None else start_pose, float)
        self.odom = self.true_pose.copy()
        d = odom_drift or {}
        self.drift_scale, self.drift_yaw, self.drift_noise = (float(d.get("scale", 0.0)), float(d.get("yaw_rate", 0.0)),
                                                              float(d.get("noise", 0.0)))
        self.rng = np.random.default_rng(seed)
        self.cmd_timeout = cmd_timeout_s
        self.twist = np.zeros(3)
        self._last_cmd_t = -1e9
        self.q = stow_pose()
        self.held = None
        self.delivered = []          # (object, true pose of the robot when released)
        self.catalog = catalog or {}
        # world content: objects on furniture (world xyz + yaw) and shelf labels
        self.objects = {}
        for p in room.places.values():
            surf = room.obstacles[p.furniture].height if p.furniture else 0.0
            for name, xyyaw in p.objects.items():
                self.objects[name] = {"xy": np.asarray(xyyaw[:2], float), "yaw": float(xyyaw[2]), "z": surf,
                                      "place": p.name}
        self.stock = {p.name: list(p.actual_stock) for p in room.places.values() if p.kind == "shelf"}
        self.trajectory = []         # true poses, one per step (tests check it never hits a wall)
        self.steps = 0

    # ---- state ----
    def get_pose(self):
        return self.odom.copy()

    def get_arm(self):
        return self.q.copy()

    def get_twist(self):
        return self.twist.copy()

    def gripper_has_object(self):
        return self.held is not None

    def set_pose(self, pose):
        self.odom = np.asarray(pose, float).copy()

    # ---- commands ----
    def _send_base(self, twist):
        with self._lock:
            self.twist = self.kin.limit(np.asarray(twist, float))
            self._last_cmd_t = self.clock()

    def _send_arm(self, q6):
        from so101_vla import expert as E

        q6 = np.asarray(q6, float)
        was_closed = self.q[5] < (E.GRIPPER_OPEN + E.GRIPPER_CLOSED) / 2
        now_closed = q6[5] < (E.GRIPPER_OPEN + E.GRIPPER_CLOSED) / 2
        self.q = q6.copy()
        tcp = self.mount.tcp_world(self.q, self.true_pose)
        if now_closed and not was_closed and self.held is None:
            for name, o in self.objects.items():
                if o["place"] is None:
                    continue
                top = np.r_[o["xy"], o["z"] + self._rest_h(name)]
                if np.linalg.norm(tcp - top) < GRASP_RADIUS:
                    self.held = name
                    o["place"] = None
                    break
        if self.held and not now_closed and was_closed:
            self.delivered.append((self.held, self.true_pose.copy()))
            self.objects[self.held]["xy"] = tcp[:2].copy()
            self.objects[self.held]["place"] = "handed over"
            self.held = None
        if self.held:
            self.objects[self.held]["xy"] = tcp[:2].copy()

    def _rest_h(self, name):
        """Grasp point height above the support surface: the executor and the mock agree on this."""
        return grasp_height(self.catalog.get(name))

    def step(self):
        with self._lock:
            self.clock.t += self.dt
            if self.clock() - self._last_cmd_t > self.cmd_timeout + 1e-9:
                self.twist = np.zeros(3)
            tw = self.twist.copy()
        self.true_pose = B.integrate(self.true_pose, tw, self.dt)
        tw_odom = tw * (1.0 + self.drift_scale) + np.array([0.0, 0.0, self.drift_yaw])
        if self.drift_noise:
            tw_odom = tw_odom + self.rng.normal(0, self.drift_noise, 3) * (np.abs(tw) > 1e-6)
        self.odom = B.integrate(self.odom, tw_odom, self.dt)
        self.trajectory.append(self.true_pose.copy())
        self.steps += 1
        if self.held:
            self.objects[self.held]["xy"] = self.mount.tcp_world(self.q, self.true_pose)[:2]

    # ---- camera ----
    def facing_place(self, max_dist=1.3, fov=np.radians(35)):
        """Place whose furniture centre is in front of the camera (within max_dist and the half-FOV), or None."""
        best = None
        for p in self.room.places.values():
            if not p.furniture:
                continue
            c = self.room.obstacles[p.furniture].center
            d = c - self.true_pose[:2]
            ang = abs(B.wrap(np.arctan2(d[1], d[0]) - self.true_pose[2]))
            if np.linalg.norm(d) < max_dist and ang < fov and (best is None or np.linalg.norm(d) < best[0]):
                best = (np.linalg.norm(d), p)
        return best[1] if best else None

    def get_frame(self, camera="front"):
        p = self.facing_place()
        if p is None:
            return render_blank()
        if p.kind == "shelf":
            return render_shelf(self.stock[p.name])
        return render_table({n: o for n, o in self.objects.items() if o["place"] == p.name}, self.catalog)


def grasp_height(entry):
    """Tool point height above the support surface when closing: object rest height (02/scene.rest_z) capped to a
    graspable height, or 07's GRASP_Z for unknown objects."""
    if not entry:
        return 0.012
    from lekiwi_mobile_pick import scene as S

    return float(min(S.rest_z(entry), 0.03))


# ---------------------------------------------------------------- rendering (numpy + cv2)
def render_blank():
    img = np.full((FRAME_H, FRAME_W, 3), 200, np.uint8)
    return img


def qr_image(text, module_px=5):
    import cv2

    q = cv2.QRCodeEncoder.create().encode(text)
    q = cv2.resize(q, None, fx=module_px, fy=module_px, interpolation=cv2.INTER_NEAREST)
    return np.pad(q, 2 * module_px, constant_values=255)   # quiet zone


def render_shelf(labels):
    """Shelf seen from the front: one box per label in a 3-column grid, each with a QR label."""
    import cv2

    img = np.full((FRAME_H, FRAME_W, 3), (60, 90, 120), np.uint8)
    cols, cell_w, cell_h = 3, FRAME_W // 3, FRAME_H // 2
    for i, lab in enumerate(labels[:6]):
        r, c = divmod(i, cols)
        x0, y0 = c * cell_w + 10, r * cell_h + 10
        cv2.rectangle(img, (x0, y0), (x0 + cell_w - 20, y0 + cell_h - 20), (190, 200, 210), -1)
        q = qr_image("SKU:" + lab, module_px=4)
        h, w = q.shape
        qx, qy = x0 + (cell_w - 20 - w) // 2, y0 + 8
        img[qy:qy + h, qx:qx + w] = q[:, :, None]
        cv2.putText(img, lab[:18], (x0 + 6, y0 + cell_h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1)
    return img


def render_table(objs, catalog):
    import cv2

    img = np.full((FRAME_H, FRAME_W, 3), (110, 140, 165), np.uint8)
    for n, o in objs.items():
        e = catalog.get(n, {})
        rgb = e.get("rgb") or {"banana": (0.95, 0.85, 0.2), "lemon": (1.0, 0.9, 0.1), "marker": (0.1, 0.1, 0.1)}.get(
            n, (0.6, 0.3, 0.6))
        u = int(FRAME_W / 2 - o["xy"][1] * 900)
        v = int(FRAME_H - (o["xy"][0] - 0.95) * 1500)
        cv2.circle(img, (u, max(30, min(FRAME_H - 30, v))), 26, tuple(int(255 * c) for c in rgb[::-1]), -1)
        cv2.putText(img, n, (u - 30, max(30, min(FRAME_H - 30, v)) + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return img
