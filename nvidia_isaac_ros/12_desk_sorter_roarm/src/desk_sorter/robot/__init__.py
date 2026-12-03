"""Robot backends behind one interface (base.RobotBackend), always wrapped by safety.SafeRobot in the app.

  mock    MockRobot      pure numpy (tests, UI dev on a Mac)
  sim     SimRobot       02's RoArmSim in Isaac Sim (GPU box)
  serial  RoArmSerial    real RoArm-M2-S over USB, 115200 baud JSON lines   (UNVERIFIED on hardware)
  http    RoArmHTTP      real RoArm-M2-S over Wi-Fi, GET /js?json=...        (UNVERIFIED on hardware)
"""
from desk_sorter.robot.base import EStopError, RobotBackend, RobotError, home_pose  # noqa: F401
from desk_sorter.robot.mock import MockRobot  # noqa: F401
from desk_sorter.robot.safety import SafeRobot, SafetyViolation  # noqa: F401


def make_backend(kind, port=None, host=None, realtime=True, sim=None):
    if kind == "mock":
        return MockRobot(realtime=realtime)
    if kind == "sim":
        from desk_sorter.robot.sim import SimRobot

        return SimRobot(sim=sim)
    if kind == "serial":
        from desk_sorter.robot.roarm_real import RoArmSerial

        if not port:
            raise ValueError("--port needed (Linux /dev/ttyUSB0, Mac /dev/cu.usbserial-*)")
        return RoArmSerial(port)
    if kind == "http":
        from desk_sorter.robot.roarm_real import RoArmHTTP

        return RoArmHTTP(host or "192.168.4.1")
    raise ValueError(f"unknown backend {kind!r}")
