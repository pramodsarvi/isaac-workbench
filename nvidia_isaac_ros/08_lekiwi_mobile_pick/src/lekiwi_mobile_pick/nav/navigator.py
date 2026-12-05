"""Drive the base to a pose: A* global plan (planner.py) + the stage-1 GoToPose follower (omni_base.py).

Navigator.go_to(goal) plans on the room grid from the current ODOMETRY pose, then follows the waypoints with
GoToPose: loose tolerance on intermediate waypoints (keep moving), the stage-1 1 cm / 2 deg tolerance on the last.
Yaw: the omni base turns toward the goal yaw while it translates (no stop-and-turn).
dock(pose) = short straight approach (no planning) used for the last few decimetres to the furniture, where the
planner's soft clearance does not hold; the safety layer's geofence still applies.

Odometry drift: the real LeKiwi only has integrated wheel odometry (LeRobot reports body velocities from wheel
speeds; no IMU fusion, no localisation). Expect a few % of distance and several degrees after turns on carpet. This
app re-anchors at home (operator) and docks with a short approach; real localisation is future work: QR/AprilTag
markers at places (the camera already decodes QR) or Nav2 + AMCL with a lidar (Nav2Navigator hook below, 06).
"""
import time

import numpy as np

from lekiwi_mobile_pick import omni_base as B
from lekiwi_mobile_pick.nav import planner as P
from lekiwi_mobile_pick.robot.safety import with_heartbeat


class NavResult(dict):
    @property
    def ok(self):
        return self.get("status") == "reached"


class Navigator:
    def __init__(self, robot, room, v_max=0.25, w_max=1.2, wp_tol=0.08, timeout_s=120.0, pace=False, should_stop=None,
                 on_step=None):
        self.robot, self.room = robot, room
        kin = B.OmniKinematics()
        self.final = B.GoToPose(kin, v_max=v_max, w_max=w_max)
        self.mid = B.GoToPose(kin, v_max=v_max, w_max=w_max, pos_tol=wp_tol, yaw_tol=np.radians(180))
        self.dock_ctl = B.GoToPose(kin, v_max=min(v_max, 0.10), w_max=w_max)
        self.timeout_s = timeout_s
        self.pace = pace
        self.should_stop = should_stop or (lambda: False)
        self.on_step = on_step or (lambda: None)
        self.last_path = []

    def plan(self, goal):
        start = self.robot.get_pose()[:2]          # robot calls stay on this (main) thread
        return with_heartbeat(self.robot, P.plan, self.room, start, np.asarray(goal, float)[:2])

    def _drive(self, waypoints, goal_yaw, final_ctl, mid_ctl, max_steps):
        """Follow waypoints; returns status string."""
        steps = 0
        for i, wp in enumerate(waypoints):
            last = i == len(waypoints) - 1
            ctl = final_ctl if last else mid_ctl
            target = np.array([wp[0], wp[1], goal_yaw])
            while True:
                if self.robot.estopped:
                    return "estopped"
                if self.should_stop():
                    self.robot.stop_base()
                    return "cancelled"
                if steps >= max_steps:
                    self.robot.stop_base()
                    return "timeout"
                twist, done = ctl.step(self.robot.get_pose(), target)
                if done:
                    break
                t0 = time.time()
                self.robot.send_base(twist)
                self.robot.step()
                if hasattr(self.robot, "kick"):
                    self.robot.kick()
                self.on_step()
                steps += 1
                if self.pace:
                    time.sleep(max(0.0, self.robot.dt - (time.time() - t0)))
        self.robot.stop_base()
        return "reached"

    def go_to(self, goal):
        goal = np.asarray(goal, float)
        try:
            path = self.plan(goal)
        except P.NoPath as e:
            return NavResult(status="no_path", detail=str(e))
        if hasattr(self.robot, "kick"):
            self.robot.kick()                       # planning took a moment: heartbeat before driving
        self.last_path = [list(map(float, p)) for p in path]
        st = self._drive(path[1:], goal[2], self.final, self.mid, int(self.timeout_s / self.robot.dt))
        return NavResult(status=st, path=self.last_path, pose=self.robot.get_pose().tolist())

    def dock(self, pose, timeout_s=20.0):
        """Straight, slow approach (or retreat) to a nearby pose, e.g. standoff <-> furniture."""
        st = self._drive([np.asarray(pose, float)[:2]], float(pose[2]), self.dock_ctl, self.dock_ctl,
                         int(timeout_s / self.robot.dt))
        return NavResult(status=st, pose=self.robot.get_pose().tolist())


class Nav2Navigator:
    """Hook: same go_to()/dock() interface, backed by ROS 2 Nav2 (see 06_nova_carter for the Nav2 bring-up).

    UNTESTED placeholder for later: needs a LeKiwi ROS 2 driver publishing /odom + TF and accepting /cmd_vel, a lidar
    or depth camera for AMCL, and the room map exported as a Nav2 map (map.pgm/yaml from RoomMap.clear_grid).
    Uses nav2_simple_commander (lazy import, so this module imports without ROS)."""

    def __init__(self, robot=None, room=None, frame="map"):
        from nav2_simple_commander.robot_navigator import BasicNavigator  # noqa: lazy, ROS 2 only

        self.nav = BasicNavigator()
        self.frame = frame
        self.nav.waitUntilNav2Active()

    def _pose_msg(self, pose):
        from geometry_msgs.msg import PoseStamped

        m = PoseStamped()
        m.header.frame_id = self.frame
        m.header.stamp = self.nav.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y = float(pose[0]), float(pose[1])
        m.pose.orientation.z, m.pose.orientation.w = float(np.sin(pose[2] / 2)), float(np.cos(pose[2] / 2))
        return m

    def go_to(self, goal):
        from nav2_simple_commander.robot_navigator import TaskResult

        self.nav.goToPose(self._pose_msg(goal))
        while not self.nav.isTaskComplete():
            time.sleep(0.1)
        ok = self.nav.getResult() == TaskResult.SUCCEEDED
        return NavResult(status="reached" if ok else "failed")

    dock = go_to


def export_nav2_map(room, out_prefix):
    """Write <out_prefix>.pgm + .yaml (Nav2 map_server format) from the room map: 0 = occupied, 254 = free."""
    import yaml

    occ = room.clear_grid < 0.0
    img = np.where(occ, 0, 254).astype(np.uint8).T[::-1]      # rows = y descending
    with open(out_prefix + ".pgm", "wb") as f:
        f.write(f"P5\n{img.shape[1]} {img.shape[0]}\n255\n".encode())
        f.write(img.tobytes())
    meta = {"image": out_prefix.split("/")[-1] + ".pgm", "resolution": room.res,
            "origin": [float(room.origin[0]), float(room.origin[1]), 0.0], "negate": 0, "occupied_thresh": 0.65,
            "free_thresh": 0.196, "mode": "trinary"}
    with open(out_prefix + ".yaml", "w") as f:
        yaml.safe_dump(meta, f)
    return out_prefix + ".yaml"
