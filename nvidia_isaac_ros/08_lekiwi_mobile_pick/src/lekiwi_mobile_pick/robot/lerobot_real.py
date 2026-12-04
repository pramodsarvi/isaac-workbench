"""LeKiwiLeRobot: the real LeKiwi through LeRobot's LeKiwiClient (ZMQ to `lekiwi_host` on the Raspberry Pi).

UNVERIFIED: written against lerobot main @ 56d1c5b (2026-12-03; pyproject says 0.7.1, not a release: the latest tag is
v0.7.0, whose lekiwi keys/units/host watchdog are the same - only the keyboard-teleop helpers moved out) (
src/lerobot/robots/lekiwi/{lekiwi_client.py,lekiwi.py,lekiwi_host.py,config_lekiwi.py}) without hardware.
API assumed (read from that source, not from memory):
  from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig
  robot = LeKiwiClient(LeKiwiClientConfig(remote_ip=..., id=...)); robot.connect()
  obs = robot.get_observation()   # {"arm_<joint>.pos": float, "x.vel", "y.vel", "theta.vel", "front": HxWx3, "wrist": ...}
  robot.send_action({"arm_<joint>.pos": ..., "x.vel": m/s, "y.vel": m/s, "theta.vel": DEG/s})
  - arm .pos units: host LeKiwiConfig.use_degrees=True (default) -> degrees relative to the calibration; gripper 0..100.
  - base: x.vel / y.vel in m/s, theta.vel in deg/s (both directions). The host converts with wheel_radius 0.05,
    base_radius 0.125 and wheel angles (240, 0, 120) - 90 deg; our omni_base uses the URDF's per-wheel geometry, so
    the commanded and the realised twist differ by a few % (one more odometry error source).
  - observation x/y/theta.vel are measured wheel speeds converted to a body twist: NO pose. We integrate it (odometry).
  - the host stops the base if no command arrives for 500 ms (LeKiwiHostConfig.watchdog_timeout_ms) and exits after
    connection_time_s (default 30 s!): start it with a long --host.connection_time_s (HANDOFF).
  - camera frames arrive JPEG-decoded as BGR (cv2.imdecode); front 640x480 rotated 180, wrist 480x640 rotated 90.
  - the client returns the last cached observation when nothing new arrived within polling_timeout_ms (15 ms).
Axis convention: LeRobot's wheel matrix rows (cos a, sin a, 0.125) with a = (240, 0, 120) - 90 deg for (left, back,
right) equal our omni_base J rows (times r) with every row negated, i.e. the same body frame (x, y, theta) and only
the wheel-speed sign convention differs (handled on the host). v0.7.0's keyboard teleop maps "forward" to +x.vel,
"left" to +y.vel and "rotate_left" to +theta.vel. Whether LeRobot's "forward" is the ARM side on the real robot is
not checked: HANDOFF first-day step 4; config lerobot.invert_* flips axes.
"""
import time

import numpy as np

from lekiwi_mobile_pick import omni_base as B
from lekiwi_mobile_pick.robot.base import LeKiwiBackend, RobotError

ARM_KEYS = ("arm_shoulder_pan.pos", "arm_shoulder_lift.pos", "arm_elbow_flex.pos", "arm_wrist_flex.pos",
            "arm_wrist_roll.pos", "arm_gripper.pos")
LEROBOT_VERSION = "main @ 56d1c5b (0.7.1.dev; v0.7.0 compatible), unverified on hardware"


class Units:
    """sim rad (07 contract) <-> LeRobot LeKiwi units (deg with use_degrees=True; gripper 0..100)."""

    def __init__(self, arm_offset_deg=(0, 0, 0, 0, 0), gripper_range=(0.0, 100.0)):
        self.off = np.asarray(arm_offset_deg, float)
        self.g0, self.g1 = map(float, gripper_range)

    def to_lerobot(self, q6):
        from so101_vla import expert as E

        q6 = np.asarray(q6, float)
        deg = np.degrees(q6[:5]) - self.off
        s = (q6[5] - E.GRIPPER_CLOSED) / (E.GRIPPER_OPEN - E.GRIPPER_CLOSED)
        return np.r_[deg, self.g0 + np.clip(s, 0, 1) * (self.g1 - self.g0)]

    def from_lerobot(self, u6):
        from so101_vla import expert as E

        u6 = np.asarray(u6, float)
        s = (u6[5] - self.g0) / max(self.g1 - self.g0, 1e-9)
        return np.r_[np.radians(u6[:5] + self.off), E.GRIPPER_CLOSED + s * (E.GRIPPER_OPEN - E.GRIPPER_CLOSED)]


def twist_to_action(twist, inv=(False, False, False)):
    vx, vy, wz = (-v if f else v for v, f in zip(twist, inv))
    return {"x.vel": float(vx), "y.vel": float(vy), "theta.vel": float(np.degrees(wz))}


def obs_to_twist(obs, inv=(False, False, False)):
    t = np.array([obs.get("x.vel", 0.0), obs.get("y.vel", 0.0), np.radians(obs.get("theta.vel", 0.0))], float)
    return np.array([-v if f else v for v, f in zip(t, inv)])


class LeKiwiLeRobot(LeKiwiBackend):
    name = "lekiwi-real"

    def __init__(self, cfg, control_hz=15.0, start_pose=(0.0, 0.0, 0.0), client=None):
        """cfg = config/app.yaml `lerobot` section. client: injectable (tests); default builds a LeKiwiClient."""
        super().__init__(control_hz)
        self.cfg = cfg
        self.units = Units(cfg.get("arm_offset_deg", (0,) * 5), cfg.get("gripper_range", (0, 100)))
        self.inv = (bool(cfg.get("invert_x")), bool(cfg.get("invert_y")), bool(cfg.get("invert_theta")))
        if client is None:
            from lerobot.robots.lekiwi import LeKiwiClient, LeKiwiClientConfig   # lazy: only on the robot laptop

            client = LeKiwiClient(LeKiwiClientConfig(remote_ip=cfg["remote_ip"], id=cfg.get("id", "lekiwi"),
                                                     port_zmq_cmd=int(cfg.get("port_zmq_cmd", 5555)),
                                                     port_zmq_observations=int(cfg.get("port_zmq_observations", 5556))))
            client.connect()
        self.client = client
        self.pose = np.asarray(start_pose, float).copy()
        self.twist_cmd = np.zeros(3)
        self.twist_meas = np.zeros(3)
        self.obs = {}
        self._t_last = time.time()
        self._read()
        self.arm_cmd = self.get_arm()

    def _read(self):
        with self._lock:                      # one ZMQ client, used by the worker, the web UI and e-stop threads
            obs = self.client.get_observation()
        if obs:
            self.obs = obs
            self.twist_meas = obs_to_twist(obs, self.inv)

    # ---- state ----
    def get_pose(self):
        return self.pose.copy()

    def set_pose(self, pose):
        self.pose = np.asarray(pose, float).copy()

    def get_arm(self):
        if not all(k in self.obs for k in ARM_KEYS):
            raise RobotError("no arm state from the LeKiwi host yet")
        return self.units.from_lerobot([self.obs[k] for k in ARM_KEYS])

    def get_twist(self):
        return self.twist_meas.copy()

    def get_frame(self, camera="front"):
        f = self.obs.get(camera)
        return f if isinstance(f, np.ndarray) else None

    def gripper_has_object(self):
        g = self.obs.get("arm_gripper.pos")
        if g is None:
            return None
        closed_cmd = self.units.to_lerobot(self.arm_cmd)[5] <= self.units.g0 + 1e-6
        return bool(closed_cmd and g > float(self.cfg.get("gripper_empty_max", 3.0)))

    # ---- commands ----
    def send_base(self, twist):
        with self._lock:                      # check-then-send must not interleave with estop() from another thread
            super().send_base(twist)

    def send_arm(self, q6):
        with self._lock:
            super().send_arm(q6)

    def _send_base(self, twist):
        self.twist_cmd = np.asarray(twist, float).copy()
        self._push()

    def _send_arm(self, q6):
        self.arm_cmd = np.asarray(q6, float).copy()
        self._push()

    def _push(self):
        u = self.units.to_lerobot(self.arm_cmd)
        action = {k: float(v) for k, v in zip(ARM_KEYS, u)}
        action.update(twist_to_action(self.twist_cmd, self.inv))
        with self._lock:
            self.client.send_action(action)

    def step(self):
        """Wait out the control period, resend the command (feeds the host's 500 ms watchdog), read, integrate."""
        dt = max(0.0, self.dt - (time.time() - self._t_last))
        time.sleep(dt)
        self._push()
        self._read()
        now = time.time()
        self.pose = B.integrate(self.pose, self.twist_meas, now - self._t_last)
        self._t_last = now

    def _estop_hw(self):
        with self._lock:
            self._estop_locked()

    def _estop_locked(self):
        self.twist_cmd = np.zeros(3)
        try:
            self.arm_cmd = self.get_arm()      # hold the arm where it is
        except RobotError:
            pass
        self._push()

    def close(self):
        try:
            self.stop_base()
            self.client.disconnect()
        except Exception:
            pass
