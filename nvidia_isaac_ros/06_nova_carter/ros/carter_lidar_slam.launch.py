"""2D lidar SLAM (slam_toolbox) on the simulated Nova Carter.

    ros2 launch ros/carter_lidar_slam.launch.py                          # front 2D lidar
    ros2 launch ros/carter_lidar_slam.launch.py source:=3d               # 360 deg scan cut from the XT-32 point cloud
    ros2 launch ros/carter_lidar_slam.launch.py scan:=/front_2d_lidar/scan rviz:=True

Sim side: ./run.sh --headless --profile lidar --drive explore --gt-pose
Topic names are DEFAULTS, not verified: read the real ones from logs/topics.md (./run.sh --list-topics --profile lidar)
and pass scan:= / cloud:=. slam_toolbox publishes /map and map->odom; the sim's wheel odometry graph must publish
odom->base_link (check the tf column of logs/topics.md). Save the map with:
    ros2 run nav2_map_server map_saver_cli -f maps/warehouse
"""
import os

import launch
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, LaunchConfigurationEquals
from launch.substitutions import LaunchConfiguration as C
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))


def generate_launch_description():
    slam = Node(package="slam_toolbox", executable="async_slam_toolbox_node", name="slam_toolbox", output="screen",
                parameters=[C("params"), {"use_sim_time": True}],
                remappings=[("/scan", C("scan_in"))])
    # source:=3d -> flatten the 3D lidar to a 360 deg LaserScan (body-height slice) and feed that to slam_toolbox
    flatten = Node(package="pointcloud_to_laserscan", executable="pointcloud_to_laserscan_node", name="cloud_to_scan",
                   condition=LaunchConfigurationEquals("source", "3d"),
                   remappings=[("cloud_in", C("cloud")), ("scan", "/scan_3d")],
                   parameters=[{"use_sim_time": True, "target_frame": "base_link", "transform_tolerance": 0.05,
                                "min_height": 0.1, "max_height": 1.5, "angle_min": -3.14159, "angle_max": 3.14159,
                                "angle_increment": 0.0087, "scan_time": 0.1, "range_min": 0.4, "range_max": 30.0,
                                "use_inf": True}])
    rviz = Node(package="rviz2", executable="rviz2", condition=IfCondition(C("rviz")),
                arguments=["-d", os.path.join(HERE, "carter_slam.rviz")], parameters=[{"use_sim_time": True}])
    return launch.LaunchDescription([
        DeclareLaunchArgument("source", default_value="2d", description="2d (front RPLIDAR) or 3d (XT-32 flattened)"),
        DeclareLaunchArgument("scan", default_value="/front_2d_lidar/scan", description="2D LaserScan topic"),
        DeclareLaunchArgument("cloud", default_value="/front_3d_lidar/lidar_points", description="3D PointCloud2 topic"),
        DeclareLaunchArgument("params", default_value=os.path.join(HERE, "slam_toolbox_carter.yaml")),
        DeclareLaunchArgument("rviz", default_value="False"),
        launch.actions.SetLaunchConfiguration(
            "scan_in", launch.substitutions.PythonExpression(["'/scan_3d' if '", C("source"), "' == '3d' else '",
                                                              C("scan"), "'"])),
        flatten, slam, rviz])
