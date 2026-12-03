"""Calibration round trip + fitting, Waveshare JSON command building/parsing, serial/HTTP drivers with fakes."""
import json
import time
import urllib.parse

import numpy as np
import pytest

from desk_sorter.robot import roarm_protocol as P
from desk_sorter.robot import SafeRobot, home_pose
from desk_sorter.robot.calibration import Calibration, fit_joint
from desk_sorter.robot.roarm_real import RoArmHTTP, RoArmSerial

CAL = Calibration.load()


def test_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.uniform([-3, -1.5, -1, 0], [3, 1.5, 3, 1.5])
        assert np.allclose(CAL.real_to_sim(CAL.sim_to_real(q)), q)


def test_save_load(tmp_path):
    p = tmp_path / "c.yaml"
    CAL.save(str(p), header="test")
    c2 = Calibration.load(str(p))
    assert np.allclose(c2.sign, CAL.sign) and np.allclose(c2.offset, CAL.offset) and c2.verified == CAL.verified


def test_fit_joint_recovers_mapping():
    for sign, off in ((1, 0.0), (-1, 0.0), (-1, np.pi), (1, -0.3)):
        a, b = 0.0, -np.pi / 2
        noise = 0.01
        s, o = fit_joint(a, sign * a + off + noise, b, sign * b + off - noise)
        assert s == sign and abs(o - off) < 0.02
    with pytest.raises(ValueError):
        fit_joint(0.0, 0.0, 1.0, 57.0)        # degrees instead of radians
    with pytest.raises(ValueError):
        fit_joint(0.0, 0.0, 0.1, 0.1)         # poses too close


def test_default_mapping_matches_firmware_reading():
    """Home and the grasp range must land inside the firmware clamps; claw: sim closed -> real ~pi (grab)."""
    CAL.check_real(CAL.sim_to_real(home_pose()))
    assert abs(CAL.sim_to_real([0, 0, 0, 0])[3] - 3.14159) < 1e-3
    assert CAL.sim_to_real([0, 0, 0, 0.95])[3] < 3.14   # opening = smaller hand angle
    with pytest.raises(ValueError):
        CAL.check_real([0, 0, -1.0, 3.14])             # elbow beyond servo clamp


def test_protocol_commands():
    c = P.joints_rad(0.1, -0.2, 1.5, 3.0, speed_rad_s=0.0)
    assert c["T"] == 102 and set(c) == {"T", "base", "shoulder", "elbow", "hand", "spd", "acc"}
    assert c["spd"] >= P.MIN_SPD_STEPS > 0                      # never 0 (= max speed on ST servos)
    assert P.joints_rad(0, 0, 0, 0, speed_rad_s=100)["spd"] == P.MAX_SPD_STEPS
    assert P.joints_rad(0, 0, 0, 0, speed_rad_s=1.0)["spd"] == round(4096 / (2 * np.pi))
    assert P.emergency_stop() == {"T": 0} and P.reset_emergency() == {"T": 999} and P.feedback() == {"T": 105}
    assert P.torque(False) == {"T": 210, "cmd": 0}
    assert json.loads(P.encode(c)) == c
    with pytest.raises(ValueError):
        P.joints_rad(float("nan"), 0, 0, 0, 1)
    fb = P.parse_feedback('{"T":1051,"x":235,"y":0,"z":234,"b":0.1,"s":0,"e":1.57,"t":3.14,"torB":0}')
    assert fb["q_real"] == [0.1, 0.0, 1.57, 3.14] and fb["xyz_mm"][0] == 235
    assert P.parse_feedback('{"T":105}') is None and P.parse_feedback("garbage") is None
    assert all(c["T"] == P.T(n) for n, c in P.COMMANDS.items())
    assert len({c["T"] for c in P.COMMANDS.values()}) == len(P.COMMANDS)


class FakeSerial:
    """Answers T:105 with the current state; T:102 sets it (firmware convention)."""

    def __init__(self, port, baud, timeout):
        self.q = list(CAL.sim_to_real(home_pose()))
        self.out = []
        self.written = []

    def write(self, data):
        cmd = json.loads(data.decode())
        self.written.append(cmd)
        if cmd["T"] == 102:
            self.q = [cmd["base"], cmd["shoulder"], cmd["elbow"], cmd["hand"]]
        if cmd["T"] == 105:
            b, s, e, t = self.q
            self.out.append((json.dumps({"T": 1051, "x": 0, "y": 0, "z": 0, "b": b, "s": s, "e": e, "t": t,
                                         "torB": 0, "torS": 0, "torE": 0, "torH": 0}) + "\n").encode())

    def flush(self):
        pass

    def readline(self):
        if self.out:
            return self.out.pop(0)
        time.sleep(0.005)
        return b""

    def close(self):
        pass


def test_serial_driver_with_fake_port():
    arm = RoArmSerial("/dev/fake", serial_factory=FakeSerial, calibration=CAL)
    assert np.allclose(arm.get_joints(), home_pose(), atol=1e-4)
    robot = SafeRobot(arm)
    q = home_pose() + [0.2, 0.0, 0.0, 0.5]
    robot.send_joints(q, speed=1.0)
    sent = arm.ser.written[-1]
    assert sent["T"] == 102 and np.allclose([sent["base"], sent["shoulder"], sent["elbow"], sent["hand"]],
                                            CAL.sim_to_real(q), atol=1e-3)
    assert np.allclose(arm.get_joints(), q, atol=1e-3) and not arm.is_moving()
    robot.estop("test")
    assert arm.ser.written[-1] == {"T": 0}
    robot.reset_estop()
    assert arm.ser.written[-1] == {"T": 999}
    robot.close()


def test_http_driver_url_and_feedback():
    urls = []

    class Resp:
        def __init__(self, body):
            self.body = body

        def read(self):
            return self.body.encode()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    def opener(url, timeout):
        urls.append(url)
        cmd = json.loads(urllib.parse.unquote(url.split("/js?json=")[1]))
        if cmd["T"] == 105:
            return Resp('{"T":1051,"x":1,"y":2,"z":3,"b":0,"s":0,"e":1.5708,"t":3.14159}')
        return Resp("{}")

    arm = RoArmHTTP("192.168.4.1", opener=opener, calibration=CAL)
    assert np.allclose(arm.get_joints(), [0, 0, 1.5708, 0], atol=1e-4)
    assert urls[-1].startswith("http://192.168.4.1/js?json=")
    arm.estop()
    assert json.loads(urllib.parse.unquote(urls[-1].split("json=")[1])) == {"T": 0}
