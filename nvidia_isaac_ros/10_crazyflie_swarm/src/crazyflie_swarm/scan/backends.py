"""Drone backends with one interface (what the mission runner needs from a fleet):

  n, name, takeoff(i, z, duration), go_to(i, pos, yaw, duration), land(i, duration), stop_all(),
  advance(dt) (mock / sim: integrate; real: no-op), pose(i) -> (est pos (3,), est yaw), true_pose(i) (mock only),
  speed(i), battery(i) -> fraction 0..1, airborne(i), landed(i), recharge(i), capture(i) -> image or None.

go_to semantics follow the Crazyflie high-level commander: a smooth move to an absolute position + yaw over
`duration` seconds. Mock = existing numpy dynamics (dynamics.Quadrotor RK4) + controller (CascadedPID) per drone, a
linear "carrot" trajectory per go_to (yaw interpolated along the shortest way, which also avoids the 180 deg
attitude-error singularity), and swarm.Avoidance repulsion between airborne drones on top of the carrot tracking.
CflibSwarm = real Crazyflies over a Crazyradio (cflib imported lazily).
"""
import threading

import numpy as np

from .. import params as P
from ..controller import CascadedPID
from ..dynamics import Quadrotor, State, quat_to_rot
from ..mixer import motors_from_wrench
from ..swarm import Avoidance
from .camera import Camera


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def yaw_of(q):
    R = quat_to_rot(q)
    return float(np.arctan2(R[1, 0], R[0, 0]))


class _Traj:
    def __init__(self, a, b, yaw_a, yaw_b, duration, t0):
        self.a, self.b, self.t0, self.T = np.asarray(a, float), np.asarray(b, float), t0, max(duration, 1e-3)
        self.ya, self.dy = yaw_a, wrap(yaw_b - yaw_a)

    def at(self, t):
        x = np.clip((t - self.t0) / self.T, 0, 1)
        v = (self.b - self.a) / self.T if x < 1 else np.zeros(3)
        return self.a + (self.b - self.a) * x, wrap(self.ya + self.dy * x), v


class MockSwarm:
    """N simulated Crazyflies. Photos are rendered from the TRUE pose; pose() returns a noisy estimate (like the
    Lighthouse / Flow estimator), so perception is tested against pose error."""
    name = "mock"

    def __init__(self, wh, n, spots=None, dt=0.005, pos_noise=0.02, yaw_noise=0.01, drain=1.0, seed=0,
                 camera=None, render_noise=3.0):
        self.wh, self.n, self.dt = wh, n, dt
        self.spots = np.asarray(spots if spots is not None else wh.pad[:n], float)
        self.rng = np.random.default_rng(seed)
        self.quad = Quadrotor(drag=1e-3)
        self.ctrl = [CascadedPID() for _ in range(n)]
        self.S = [State(p=np.r_[s, 0.0]) for s in self.spots]
        self.armed = [False] * n
        self.traj = [None] * n
        self.mode = ["idle"] * n                        # idle | flying | landing
        self.flight_s = np.zeros(n)
        self.pos_noise, self.yaw_noise, self.drain = pos_noise, yaw_noise, drain
        self.t = 0.0
        self.avoid = Avoidance(min_sep=0.30, k_goal=2.0, v_max=0.8)
        self.cam = camera or Camera(**wh.camera)
        self.render_noise = render_noise
        self.lock = threading.RLock()
        self.crashed = [False] * n

    # --- commands ------------------------------------------------------------------------------------------------
    def _cmd(self, i, p, yaw, duration):
        with self.lock:
            cp, cy, _ = self.traj[i].at(self.t) if self.traj[i] else (self.S[i].p.copy(), yaw_of(self.S[i].q), None)
            self.traj[i] = _Traj(cp, p, cy, yaw, duration, self.t)

    def takeoff(self, i, z, duration):
        with self.lock:
            if self.crashed[i]:
                return
            self.armed[i], self.mode[i] = True, "flying"
            self.ctrl[i].reset(); self.traj[i] = None
            self._cmd(i, np.r_[self.S[i].p[:2], z], yaw_of(self.S[i].q), duration)

    def go_to(self, i, pos, yaw, duration):
        if self.armed[i]:
            self._cmd(i, np.asarray(pos, float), yaw, duration)

    def land(self, i, duration=3.0):
        with self.lock:
            if not self.armed[i]:
                return
            p = self.S[i].p
            cy = self.traj[i].at(self.t)[1] if self.traj[i] else yaw_of(self.S[i].q)
            self.mode[i] = "landing"
            self._cmd(i, np.r_[p[:2], -0.05], cy, duration)

    def stop_all(self):
        """Emergency stop: motors off immediately (drones fall)."""
        with self.lock:
            for i in range(self.n):
                self.armed[i], self.mode[i], self.traj[i] = False, "idle", None

    def recharge(self, i):
        self.flight_s[i] = 0.0

    # --- state ---------------------------------------------------------------------------------------------------
    def pose(self, i):
        s = self.S[i]
        return s.p + self.rng.normal(0, self.pos_noise, 3), wrap(yaw_of(s.q) + self.rng.normal(0, self.yaw_noise))

    def true_pose(self, i):
        return self.S[i].p.copy(), yaw_of(self.S[i].q)

    def speed(self, i):
        return float(np.linalg.norm(self.S[i].v))

    def battery(self, i):
        return float(np.clip(1 - self.drain * self.flight_s[i] / self.wh.battery["flight_time_s"], 0, 1))

    def airborne(self, i):
        return self.armed[i]

    def landed(self, i):
        return not self.armed[i] and self.S[i].p[2] <= 0.03

    def capture(self, i):
        from .render import render
        p, y = self.true_pose(i)
        return render(self.wh, self.cam, p, y, noise=self.render_noise, rng=self.rng)

    # --- physics -------------------------------------------------------------------------------------------------
    def advance(self, T):
        with self.lock:
            for _ in range(max(1, int(round(T / self.dt)))):
                self._step(self.dt)

    def _step(self, dt):
        fly = [i for i in range(self.n) if self.armed[i]]
        if fly:
            pos = np.array([self.S[i].p for i in fly])
            car = [self.traj[i].at(self.t) for i in fly]
            vsp = self.avoid.velocities(pos, np.array([c[0] for c in car]))
            for k, i in enumerate(fly):
                s = self.S[i]
                f, _, _ = self.ctrl[i].update(s.p, s.v, s.q, s.w, dt, yaw_sp=car[k][1], vel_sp=vsp[k] + car[k][2])
                self.S[i] = self.quad.step(s, f, dt)
                self.flight_s[i] += dt
                if self.mode[i] == "landing" and self.S[i].p[2] < 0.02 and self.t >= self.traj[i].t0 + self.traj[i].T * 0.8:
                    self.armed[i], self.mode[i], self.traj[i] = False, "idle", None
        for i in range(self.n):
            s = self.S[i]
            if not self.armed[i] and s.p[2] > 0.01:             # motors off in the air: free fall
                s.v = s.v + np.array([0, 0, -P.G]) * dt; s.p = s.p + s.v * dt; s.w = np.zeros(3)
            if s.p[2] < 0.01:                                    # ground contact
                if s.v[2] < -1.5:
                    self.crashed[i] = True
                s.p = np.r_[s.p[:2], 0.01 if not self.armed[i] else max(s.p[2], 0.0)]
                if not self.armed[i]:
                    s.v = np.zeros(3); s.w = np.zeros(3); s.q = np.array([np.cos(yaw_of(s.q) / 2), 0, 0, np.sin(yaw_of(s.q) / 2)])
                else:
                    s.v = np.r_[s.v[:2], max(s.v[2], 0.0)]
                self.S[i] = s
        self.t += dt


class CflibSwarm:
    """Real Crazyflies via cflib (Crazyradio 2.0 / PA). UNVERIFIED: written against cflib 0.1.27's API as installed
    (crazyflie.high_level_commander: takeoff(absolute_height_m, duration_s, group_mask, yaw), go_to(x, y, z, yaw,
    duration_s, relative, linear, group_mask), land(absolute_height_m, duration_s), stop(); yaw in radians), never
    run against hardware. Positioning: Lighthouse deck (recommended, absolute, ~cm) or Flow deck v2 (relative to the
    takeoff point - we add each drone's pad spot; drifts ~ cm per m, so re-land on the pad between sorties).

    Firmware params touched (names from the Crazyflie firmware docs, CHECK on your firmware version):
      stabilizer.estimator=2 (Kalman), commander.enHighLevel=1, kalman.resetEstimation 1->0.
    Logging at 10 Hz: stateEstimate.x/y/z, stateEstimate.yaw (deg), pm.vbat (V).
    Battery fraction from voltage under load: (vbat - 3.3) / (4.1 - 3.3), clipped - crude; calibrate on day 1.
    """
    name = "cflib"

    def __init__(self, wh, uris, positioning="lighthouse", spots=None, camera_sources=None):
        import cflib.crtp                                                # lazy: only on the real backend
        from cflib.crazyflie import Crazyflie
        from cflib.crazyflie.log import LogConfig
        from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
        import time
        cflib.crtp.init_drivers()
        self.wh, self.uris, self.n, self.positioning = wh, list(uris), len(uris), positioning
        self.spots = np.asarray(spots if spots is not None else wh.pad[:self.n], float)
        self.state = [{"pos": np.zeros(3), "yaw": 0.0, "vbat": 4.2, "t": 0.0} for _ in uris]
        self.flying = [False] * self.n
        self.cams = camera_sources or [None] * self.n
        self.scf = []
        for i, uri in enumerate(self.uris):
            scf = SyncCrazyflie(uri, cf=Crazyflie(rw_cache="./cache"))
            scf.open_link()
            cf = scf.cf
            cf.param.set_value("stabilizer.estimator", "2")
            cf.param.set_value("commander.enHighLevel", "1")
            cf.param.set_value("kalman.resetEstimation", "1"); time.sleep(0.1)
            cf.param.set_value("kalman.resetEstimation", "0"); time.sleep(2.0)
            lc = LogConfig(name=f"pose{i}", period_in_ms=100)
            for v in ("stateEstimate.x", "stateEstimate.y", "stateEstimate.z", "stateEstimate.yaw", "pm.vbat"):
                lc.add_variable(v, "float")
            lc.data_received_cb.add_callback(self._make_cb(i))
            cf.log.add_config(lc); lc.start()
            self.scf.append(scf)

    def _make_cb(self, i):
        def cb(ts, data, _):
            off = np.r_[self.spots[i], 0.0] if self.positioning == "flow" else np.zeros(3)
            self.state[i] = {"pos": np.array([data["stateEstimate.x"], data["stateEstimate.y"], data["stateEstimate.z"]]) + off,
                             "yaw": np.radians(data["stateEstimate.yaw"]), "vbat": data["pm.vbat"], "t": ts}
        return cb

    def _local(self, i, p):
        return np.asarray(p, float) - (np.r_[self.spots[i], 0.0] if self.positioning == "flow" else 0.0)

    def takeoff(self, i, z, duration):
        self.scf[i].cf.high_level_commander.takeoff(float(z), float(duration)); self.flying[i] = True

    def go_to(self, i, pos, yaw, duration):
        x, y, z = self._local(i, pos)
        self.scf[i].cf.high_level_commander.go_to(float(x), float(y), float(z), float(yaw), float(duration))

    def land(self, i, duration=3.0):
        self.scf[i].cf.high_level_commander.land(0.0, float(duration))

    def stop_all(self):
        for s in self.scf:
            try:
                s.cf.high_level_commander.stop()
                s.cf.commander.send_stop_setpoint()                   # motors off
            except Exception:
                pass
        self.flying = [False] * self.n

    def advance(self, dt):
        import time
        time.sleep(dt)

    def recharge(self, i):
        pass                                                          # operator swaps the pack; voltage tells the rest

    def pose(self, i):
        return self.state[i]["pos"].copy(), float(self.state[i]["yaw"])

    true_pose = pose

    def speed(self, i):
        return 0.0                                                    # TODO log stateEstimate.vx/vy/vz

    def battery(self, i):
        return float(np.clip((self.state[i]["vbat"] - 3.3) / (4.1 - 3.3), 0, 1))

    def airborne(self, i):
        return self.flying[i] and self.state[i]["pos"][2] > 0.05

    def landed(self, i):
        ok = self.state[i]["pos"][2] < 0.06
        if ok:
            self.flying[i] = False
        return ok

    def capture(self, i):
        src = self.cams[i]
        return src.read() if src is not None else None

    def close(self):
        for s in self.scf:
            s.close_link()


class AIDeckStream:
    """AI-deck 1.1 WiFi image stream client. UNVERIFIED: follows Bitcraze's aideck-gap8-examples
    `opencv-viewer.py` (TCP to the deck's AP, default 192.168.4.1:5000, CPX packets; image header magic 0xBC with
    width/height/depth/format/size, then raw 8-bit grayscale 324x244 or JPEG). Check the example in the firmware
    version you flash and adapt the header parsing if it changed."""

    def __init__(self, host="192.168.4.1", port=5000, timeout=5.0):
        import socket
        self.sock = socket.create_connection((host, port), timeout=timeout)

    def _rx(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("AI-deck stream closed")
            buf.extend(chunk)
        return bytes(buf)

    def _packet(self):
        import struct
        length, route_src, route_dst = struct.unpack("<HBB", self._rx(4))
        return self._rx(length - 2)

    def read(self):
        import struct
        import cv2
        pkt = self._packet()
        magic, w, h, depth, fmt, size = struct.unpack("<BHHBBI", pkt[:11])
        if magic != 0xBC:
            return None
        data = bytearray()
        while len(data) < size:
            data.extend(self._packet())
        if fmt == 0:
            return np.frombuffer(bytes(data[:w * h]), np.uint8).reshape(h, w)
        return cv2.imdecode(np.frombuffer(bytes(data), np.uint8), cv2.IMREAD_GRAYSCALE)
