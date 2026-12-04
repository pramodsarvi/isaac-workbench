"""Backends + safety. make_robot() returns a SafeLeKiwi around the chosen backend (mock | sim | real)."""
from lekiwi_mobile_pick.robot.arm import Mount
from lekiwi_mobile_pick.robot.safety import SafeLeKiwi


def make_robot(backend, room, app_cfg, catalog=None, headless=True, clock=None):
    rc = app_cfg.get("robot", {})
    hz = float(rc.get("control_hz", 15))
    sc = app_cfg.get("safety", {})
    if backend == "mock":
        from lekiwi_mobile_pick.robot.mock import MockLeKiwi

        inner = MockLeKiwi(room, control_hz=hz, mount=Mount.from_cfg(rc.get("arm_mount")),
                           odom_drift=rc.get("odom_drift"), cmd_timeout_s=float(sc.get("cmd_timeout_s", 0.5)),
                           catalog=catalog)
    elif backend == "sim":
        from lekiwi_mobile_pick.robot.sim import SimLeKiwi

        inner = SimLeKiwi(room, control_hz=hz, headless=headless, catalog=catalog,
                          mount=Mount.from_cfg(rc.get("arm_mount")))
    elif backend == "real":
        from lekiwi_mobile_pick.robot.lerobot_real import LeKiwiLeRobot

        inner = LeKiwiLeRobot(app_cfg["lerobot"], control_hz=hz, start_pose=room.home.pose)
    else:
        raise ValueError(f"unknown backend {backend!r}")
    kw = {"clock": clock} if clock else {}
    return SafeLeKiwi(inner, room, sc, **kw)
