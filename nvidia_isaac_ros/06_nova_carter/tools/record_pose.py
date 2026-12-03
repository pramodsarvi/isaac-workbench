"""Record the SLAM pose (map -> base_link) at 10 Hz in sim time, for tools/slam_error.py.

    python3 tools/record_pose.py --out logs/slam_pose.csv        # in the ROS 2 / Isaac ROS shell, during the run; Ctrl-C to stop
"""
import argparse
import math

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from tf2_ros import Buffer, TransformListener

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="logs/slam_pose.csv")
ap.add_argument("--map", default="map")
ap.add_argument("--base", default="base_link")
args = ap.parse_args()

rclpy.init()
node = Node("slam_pose_recorder", parameter_overrides=[Parameter("use_sim_time", value=True)])
buf = Buffer()
TransformListener(buf, node)
f = open(args.out, "w")
f.write("t,x,y,yaw\n")
n = [0]


def tick():
    try:
        tr = buf.lookup_transform(args.map, args.base, rclpy.time.Time())
    except Exception:
        return
    q, p = tr.transform.rotation, tr.transform.translation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    t = tr.header.stamp.sec + tr.header.stamp.nanosec * 1e-9
    f.write(f"{t:.4f},{p.x:.4f},{p.y:.4f},{yaw:.5f}\n")
    n[0] += 1
    if n[0] % 100 == 0:
        f.flush()
        node.get_logger().info(f"{n[0]} poses, t={t:.1f}")


node.create_timer(0.1, tick)
try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
f.close()
print(f"{n[0]} poses -> {args.out}")
