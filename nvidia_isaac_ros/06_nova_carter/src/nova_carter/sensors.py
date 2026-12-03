"""Nova Carter sensor profiles: which of the asset's built-in ROS 2 graphs to switch on, and topic discovery.

The Isaac Sim asset `Isaac/Samples/ROS2/Robots/Nova_Carter_ROS.usd` already contains one ROS 2 OmniGraph per sensor; each
has a render-product node whose `inputs:enabled` gates publishing. Node paths are taken from Isaac Sim 6.1
`standalone_examples/benchmarks/benchmark_robots_nova_carter_ros2.py` and `api/isaacsim.ros2.bridge/carter_stereo.py`.

Profiles follow what each Isaac ROS package consumes:
  vslam   cuVSLAM: front stereo pair + camera_info
  nvblox  nvblox Isaac Sim example: front/left/right stereo (left image, camera_info, ground-truth depth)
  lidar   front + rear 2D RPLidar and the XT-32 3D lidar (Nav2 / nvblox lidar mode)
  all     everything above
"""
SENSORS = "/chassis_link/sensors"
HAWKS = ("front", "left", "right", "back")


def hawk_nodes(hawk):
    """Render-product nodes of one Hawk stereo pair: left image, right image, and the camera_info graph's two."""
    h = f"{SENSORS}/{hawk}_hawk"
    return [f"{h}/left/ROS_Camera_Left/left_camera_render_product",
            f"{h}/right/ROS_Camera_Right/right_camera_render_product",
            f"{h}/ROS_Camera_Info/left_camera_render_product",
            f"{h}/ROS_Camera_Info/right_camera_render_product"]


LIDAR_2D = [f"{SENSORS}/front_RPLidar/ROS_Lidar/RenderProduct", f"{SENSORS}/rear_RPLidar/ROS_Lidar/RenderProduct"]
LIDAR_3D = [f"{SENSORS}/XT_32/ROS_LidarRTX/RenderProduct"]
OWLS = [f"{SENSORS}/{o}_owl/ROS_Camera/isaac_create_render_product" for o in HAWKS]  # fisheye cams, unused here

PROFILES = {
    "vslam": {"hawks": ["front"], "lidar2d": False, "lidar3d": False},
    "nvblox": {"hawks": ["front", "left", "right"], "lidar2d": False, "lidar3d": False},
    "lidar": {"hawks": [], "lidar2d": True, "lidar3d": True},
    "all": {"hawks": ["front", "left", "right"], "lidar2d": True, "lidar3d": True},
}


def plan(profile):
    """-> {relative node path: enabled} for every sensor gate of the robot. Pure Python (unit-tested on CPU)."""
    p = PROFILES[profile]
    out = {}
    for h in HAWKS:
        for n in hawk_nodes(h):
            out[n] = h in p["hawks"]
    for n in LIDAR_2D:
        out[n] = p["lidar2d"]
    for n in LIDAR_3D:
        out[n] = p["lidar3d"]
    for n in OWLS:
        out[n] = False
    return out


def apply(robot_path, profile):
    """Set every gate. Returns {node: "on" | "off" | error}; a missing node is reported, not fatal."""
    import omni.graph.core as og

    status = {}
    for node, on in plan(profile).items():
        try:
            og.Controller.attribute(f"{robot_path}{node}.inputs:enabled").set(on)
            status[node] = "on" if on else "off"
        except Exception as ex:  # asset layout changed between Isaac Sim versions
            status[node] = f"{type(ex).__name__}: {ex}"
    return status


def discover_topics(stage, robot_path):
    """Read topic names straight from the ROS 2 nodes in the robot's graphs (what Isaac ROS must remap to).
    -> list of {node, type, topic, frame} sorted by topic."""
    from pxr import Usd

    rows = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_path)):
        t = prim.GetAttribute("node:type")
        if not t.IsValid() or "ros2" not in str(t.Get()).lower():
            continue
        topic = prim.GetAttribute("inputs:topicName")
        frame = prim.GetAttribute("inputs:frameId")
        if not topic.IsValid():
            continue
        ns = prim.GetAttribute("inputs:nodeNamespace")
        rows.append({"node": str(prim.GetPath()), "type": str(t.Get()).split(".")[-1],
                     "namespace": ns.Get() if ns.IsValid() else "",
                     "topic": topic.Get(), "frame": frame.Get() if frame.IsValid() else ""})
    return sorted(rows, key=lambda r: (r["namespace"] or "", r["topic"] or ""))
