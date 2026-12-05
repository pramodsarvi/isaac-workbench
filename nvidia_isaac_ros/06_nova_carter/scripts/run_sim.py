"""Nova Carter in the warehouse, publishing the sensor topics Isaac ROS perception needs (stage 1).

    ./run.sh --headless --profile vslam               # front stereo + camera_info, robot idle (drive it with teleop)
    ./run.sh --headless --profile nvblox --drive circle --seconds 120
    ./run.sh --headless --list-topics                 # load, print/save the topic table, exit
    ./run.sh --headless --profile lidar --drive explore --gt-pose   # lidar SLAM run: scripted loop + true pose log

Pattern follows Isaac Sim 6.1 standalone_examples/api/isaacsim.ros2.bridge/carter_stereo.py: open the ROS 2 sample scene,
switch on the asset's own ROS 2 sensor graphs, play, and drive with geometry_msgs/Twist on /cmd_vel.
Writes logs/topics.json (+ .md): the topic names read from the robot's graphs, which the Isaac ROS launch files remap to.
"""
import argparse
import json
import os
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--scene", choices=["navigation", "perceptor", "warehouse"], default="navigation",
                    help="navigation: Isaac/Samples/ROS2/Scenario/carter_warehouse_navigation.usd (robot included); "
                         "perceptor: Isaac/Samples/ROS2/Scenario/perceptor_navigation.usd (Isaac Perceptor sample); "
                         "warehouse: Simple_Warehouse/full_warehouse.usd + Nova_Carter_ROS.usd added")
parser.add_argument("--profile", choices=["vslam", "nvblox", "lidar", "all"], default="vslam")
parser.add_argument("--drive", choices=["none", "circle", "spin", "explore"], default="none",
                    help="none: listen to /cmd_vel from outside (teleop, Nav2); circle/spin/explore: publish /cmd_vel "
                         "here. explore = open-loop out-and-back loop (no obstacle avoidance: watch the first run)")
parser.add_argument("--gt-pose", action="store_true",
                    help="write logs/gt_pose.csv (sim time, x, y, yaw of chassis_link) for tools/slam_error.py")
parser.add_argument("--seconds", type=float, default=0.0, help="stop after this much sim time (0 = run until closed)")
parser.add_argument("--list-topics", action="store_true", help="print the topic table and exit")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp  # must come before any omni/pxr import

app = SimulationApp({"headless": args.headless})

import carb  # noqa: E402
import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.experimental.utils.app import enable_extension  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.storage.native import get_assets_root_path  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from nova_carter import drive, sensors  # noqa: E402

DT = 1.0 / 60.0
ROBOT = "/World/Nova_Carter_ROS"
SCENES = {"navigation": "/Isaac/Samples/ROS2/Scenario/carter_warehouse_navigation.usd",
          "perceptor": "/Isaac/Samples/ROS2/Scenario/perceptor_navigation.usd",  # isaacsim.ros2.examples ros_samples.py
          "warehouse": "/Isaac/Environments/Simple_Warehouse/full_warehouse.usd"}
ROBOT_USD = "/Isaac/Samples/ROS2/Robots/Nova_Carter_ROS.usd"

enable_extension("isaacsim.ros2.bridge")
app.update()

assets = get_assets_root_path()
if assets is None:
    carb.log_error("Isaac Sim assets root not found (set /persistent/isaac/asset_root/default or ISAAC asset env)")
    app.close()
    sys.exit(1)
print(f"[carter] assets: {assets}", flush=True)



def wait_loaded(what, limit_s=120.0):
    """Update until the stage reports nothing left to load. Bounded and logged: on 2026-12-05 the unbounded loop spun
    for 10+ min after the scene had loaded (no network/disk I/O), so stop waiting after limit_s and carry on."""
    t0 = last = time.time()
    while stage_utils.is_stage_loading():
        app.update()
        if time.time() - last > 15:
            last = time.time()
            print(f"[carter] {what}: still loading after {last - t0:.0f} s, status "
                  f"{omni.usd.get_context().get_stage_loading_status()}", flush=True)
        if time.time() - t0 > limit_s:
            print(f"[carter] {what}: gave up waiting after {limit_s:.0f} s; continuing", flush=True)
            break
    print(f"[carter] {what}: loaded in {time.time() - t0:.0f} s", flush=True)


omni.usd.get_context().open_stage(assets + SCENES[args.scene], None)
app.update(); app.update()
wait_loaded(f"scene {args.scene}")
stage = stage_utils.get_current_stage()
if args.scene == "warehouse":
    stage_utils.add_reference_to_stage(assets + ROBOT_USD, ROBOT)
    for _ in range(3):
        app.update()
    wait_loaded("robot")
if not stage.GetPrimAtPath(ROBOT).IsValid():
    carb.log_error(f"robot prim {ROBOT} not in the scene; prims under /World: "
                   f"{[str(p.GetPath()) for p in stage.GetPrimAtPath('/World').GetChildren()]}")
    app.close()
    sys.exit(1)

print(f"[carter] robot found; setting sensor gates for profile {args.profile}", flush=True)
status = sensors.apply(ROBOT, args.profile)
on = [n.split("/sensors/")[1] for n, s in status.items() if s == "on"]
bad = {n: s for n, s in status.items() if s not in ("on", "off")}
print(f"[carter] profile {args.profile}: {len(on)} render products on: {on}", flush=True)
for n, s in bad.items():
    print(f"[carter]   MISSING {n}: {s}", flush=True)
# publish even before a subscriber appears (as the Isaac Sim Nova Carter benchmark does), so `ros2 topic hz` works at once
carb.settings.get_settings().set_bool("/exts/isaacsim.ros2.bridge/publish_without_verification", True)

topics = sensors.discover_topics(stage, ROBOT)
os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
with open(os.path.join(ROOT, "logs", "topics.json"), "w") as f:
    json.dump({"scene": args.scene, "profile": args.profile, "enabled": on, "missing": bad, "publishers": topics}, f,
              indent=1)
with open(os.path.join(ROOT, "logs", "topics.md"), "w") as f:
    f.write("| topic | publishes | data | frame | tf | node |\n|---|---|---|---|---|---|\n")
    for r in topics:
        f.write(f"| {(r['namespace'] + '/' if r['namespace'] else '')}{r['topic']} | {r['enabled']} | {r['data']} | "
                f"{r['frame']} | {r['tf']} | {r['node'].replace(ROBOT, '')} |\n")
print(f"[carter] {len(topics)} ROS 2 nodes with topics -> logs/topics.md", flush=True)
for r in topics:
    print(f"   {str(r['enabled']):<5} {r['topic']:<42} {r['type']:<30} {r['data'] or r['tf'] or r['frame']}", flush=True)
if args.list_topics:
    app.close()
    sys.exit(1 if bad else 0)

SimulationManager.setup_simulation(dt=DT, device="cpu")
app_utils.play()
for _ in range(60):  # settle
    app.update()

pub = node = None
if args.drive != "none":
    import rclpy  # system rclpy if sourced, else the copy bundled with Isaac Sim
    from geometry_msgs.msg import Twist

    rclpy.init()
    node = rclpy.create_node("carter_driver")
    pub = node.create_publisher(Twist, "cmd_vel", 10)
    msg = Twist()
    if args.drive == "circle":   # slow arc: translation + rotation gives cuVSLAM parallax (pure spin does not)
        msg.linear.x, msg.angular.z = 0.3, 0.15
    elif args.drive == "spin":
        msg.angular.z = 0.4

gt = None
if args.gt_pose:
    from pxr import UsdGeom
    chassis = stage.GetPrimAtPath(f"{ROBOT}/chassis_link")
    if not chassis.IsValid():
        carb.log_error(f"{ROBOT}/chassis_link not found: no ground-truth pose log")
    else:
        gt = open(os.path.join(ROOT, "logs", "gt_pose.csv"), "w")
        gt.write("t,x,y,yaw\n")

print(f"[carter] running (drive={args.drive}); check with: ros2 topic hz /front_stereo_camera/left/image_raw",
      flush=True)
frame, t0 = 0, time.time()
while app.is_running():
    app.update()
    frame += 1
    if pub is not None and frame % 2 == 0:
        if args.drive == "explore":
            v, w = drive.explore_cmd(frame * DT)
            if v is None:
                print("[carter] explore route finished", flush=True)
                break
            msg.linear.x, msg.angular.z = v, w
        pub.publish(msg)
    if gt is not None and frame % 6 == 0:   # 10 Hz; sim time = frame * DT (the /clock the SLAM stack uses)
        m = UsdGeom.Xformable(chassis).ComputeLocalToWorldTransform(0)
        x, y, yaw = drive.pose2d(m)
        gt.write(f"{frame * DT:.4f},{x:.4f},{y:.4f},{yaw:.5f}\n")
    if args.seconds and frame * DT >= args.seconds:
        break
    if frame % 600 == 0:
        print(f"[carter] sim {frame * DT:.0f} s, wall {time.time() - t0:.0f} s", flush=True)

if gt is not None:
    gt.close()
    print("[carter] ground truth -> logs/gt_pose.csv", flush=True)
if node is not None:
    node.destroy_node()
    rclpy.shutdown()
app_utils.stop()
app.close()
