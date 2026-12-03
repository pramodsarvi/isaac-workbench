"""Real Waveshare RoArm-M2-S (or M2-Pro: same firmware/geometry) over USB serial or Wi-Fi HTTP. UNVERIFIED ON HARDWARE.

Both transports speak the JSON commands in roarm_protocol.py. Everything above this layer uses the sim joint
convention; Calibration converts. Always wrap in safety.SafeRobot (scripts/run_app.py does).

  RoArmSerial("/dev/ttyUSB0")      (Mac: /dev/cu.usbserial-* or /dev/cu.wchusbserial-*), 115200 baud, one JSON per line
  RoArmHTTP("192.168.4.1")         GET http://<ip>/js?json=<cmd>; the reply body is the firmware's JSON answer

E-stop: estop() writes T:0 immediately on its own short lock; reads never hold that lock (serial: a reader thread
parses lines into `latest`; HTTP: each request is its own connection), so an e-stop from the web UI thread is never
stuck behind a blocking read.
"""
import json
import threading
import time
import urllib.parse
import urllib.request

import numpy as np

from desk_sorter.robot import roarm_protocol as P
from desk_sorter.robot.base import EStopError, RobotBackend, RobotError
from desk_sorter.robot.calibration import Calibration


class _RoArmJSON(RobotBackend):
    """Transport-independent part. Subclasses implement _write(cmd) and _query_feedback() -> dict|None."""
    goal_tol = 0.03    # rad: "arrived" when every joint is within this of the goal
    skip_holds = True  # executor: do not resend an unchanged target

    def __init__(self, calibration=None, feedback_timeout=1.0):
        super().__init__()
        self.cal = calibration or Calibration.load()
        self.feedback_timeout = feedback_timeout
        self.goal = None
        self.sent = []          # every command written (for probe / debugging)
        self._mlock = threading.Lock()   # (e-stop check + motion write) vs (e-stop write): T:0 always lands last

    # ---- transport ----
    def _write(self, cmd):
        raise NotImplementedError

    def _query_feedback(self):
        raise NotImplementedError

    def command(self, cmd):
        self.sent.append(cmd)
        return self._write(cmd)

    # ---- RobotBackend ----
    def feedback(self):
        fb = self._query_feedback()
        if fb is None:
            raise RobotError(f"{self.name}: no T:{P.FEEDBACK_REPLY_T} feedback within {self.feedback_timeout}s")
        return fb

    def get_joints(self):
        return self.cal.real_to_sim(self.feedback()["q_real"])

    def is_moving(self):
        if self.goal is None:
            return False
        return bool(np.max(np.abs(self.get_joints() - self.goal)) > self.goal_tol)

    def _send(self, q, speed):
        real = self.cal.sim_to_real(q)
        self.cal.check_real(real)
        cmd = P.joints_rad(*real, speed_rad_s=speed)
        with self._mlock:
            if self._estopped:
                raise EStopError(f"{self.name}: e-stop latched")
            self.goal = np.asarray(q, float).copy()
            self.command(cmd)

    def _estop_hw(self):
        # the flag is already set (base.estop); taking the lock waits for an in-flight T:102 so T:0 comes after it
        with self._mlock:
            self.command(P.emergency_stop())

    def _reset_estop_hw(self):
        self.command(P.reset_emergency())

    def torque(self, on):
        self.command(P.torque(on))


class RoArmSerial(_RoArmJSON):
    name = "serial"

    def __init__(self, port, baud=P.SERIAL_BAUD, calibration=None, serial_factory=None, **kw):
        super().__init__(calibration, **kw)
        if serial_factory is None:
            import serial  # pyserial

            serial_factory = serial.Serial
        self.ser = serial_factory(port, baud, timeout=0.1)
        self._wlock = threading.Lock()
        self._latest = None
        self._latest_t = 0.0
        self._lines = []
        self._stop = threading.Event()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self):
        buf = b""
        while not self._stop.is_set():
            try:
                chunk = self.ser.readline()
            except Exception:   # port vanished: stop reading, feedback() will time out
                break
            if not chunk:
                continue
            buf += chunk
            if not buf.endswith(b"\n"):
                continue
            line, buf = buf.decode(errors="replace").strip(), b""
            self._lines = (self._lines + [line])[-50:]
            fb = P.parse_feedback(line)
            if fb is not None:
                self._latest, self._latest_t = fb, time.time()

    def _write(self, cmd):
        data = (P.encode(cmd) + "\n").encode()
        with self._wlock:
            self.ser.write(data)
            self.ser.flush()

    def _query_feedback(self):
        t0 = time.time()
        self._write(P.feedback())
        while time.time() - t0 < self.feedback_timeout:
            if self._latest is not None and self._latest_t >= t0:
                return self._latest
            time.sleep(0.005)
        return None

    def recent_lines(self):
        return list(self._lines)

    def close(self):
        self._stop.set()
        try:
            self.ser.close()
        except Exception:
            pass


class RoArmHTTP(_RoArmJSON):
    name = "http"

    def __init__(self, host, calibration=None, timeout=1.0, opener=None, **kw):
        super().__init__(calibration, **kw)
        self.base = host if host.startswith("http") else f"http://{host}"
        self.timeout = timeout
        self._open = opener or urllib.request.urlopen

    def _get(self, cmd):
        url = self.base + P.HTTP_PATH + urllib.parse.quote(P.encode(cmd))
        with self._open(url, timeout=self.timeout) as r:
            return r.read().decode(errors="replace")

    def _write(self, cmd):
        return self._get(cmd)

    def _query_feedback(self):
        try:
            body = self._get(P.feedback())
        except OSError:
            return None
        return P.parse_feedback(body.strip() or "{}")

    def raw(self, cmd):
        """Send any command, return the decoded JSON reply (or the text)."""
        body = self._get(cmd)
        try:
            return json.loads(body)
        except ValueError:
            return body
