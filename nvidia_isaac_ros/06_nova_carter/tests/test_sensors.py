"""CPU test of the sensor profiles (no Isaac Sim needed):  python -m pytest tests"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nova_carter import sensors  # noqa: E402


def on(profile):
    return {n for n, v in sensors.plan(profile).items() if v}


def test_every_profile_gates_the_same_nodes():
    keys = {p: set(sensors.plan(p)) for p in sensors.PROFILES}
    assert len({frozenset(k) for k in keys.values()}) == 1
    assert len(keys["all"]) == 4 * 4 + 2 + 1 + 4


def test_vslam_is_front_stereo_with_camera_info_only():
    s = on("vslam")
    assert len(s) == 4 and all("/front_hawk/" in n for n in s)
    assert any("ROS_Camera_Info" in n for n in s)


def test_nvblox_uses_three_cameras_like_the_isaac_ros_example():
    s = on("nvblox")
    assert {n.split("/sensors/")[1].split("_hawk")[0] for n in s} == {"front", "left", "right"}


def test_lidar_profile_has_no_cameras_and_owls_always_off():
    assert not any("hawk" in n for n in on("lidar"))
    for p in sensors.PROFILES:
        assert not any("owl" in n for n in on(p))
