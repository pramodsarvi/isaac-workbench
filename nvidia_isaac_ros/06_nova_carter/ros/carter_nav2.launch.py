"""Nav2 on a map saved from the lidar SLAM run: click a goal in RViz ("Nav2 Goal") and the Carter drives there.

    ros2 launch ros/carter_nav2.launch.py map:=$PWD/maps/warehouse.yaml
    ros2 launch ros/carter_nav2.launch.py map:=... params:=<carter_navigation_params.yaml>

Sim side: ./run.sh --headless --profile lidar   (--drive none: Nav2 publishes /cmd_vel).
Wraps nav2_bringup's bringup_launch.py (map_server + AMCL localisation + planner/controller). The default params are
nav2_bringup's own; better: NVIDIA's carter_navigation params from IsaacSim-ros_workspaces (tuned footprint, the
Carter's scan topic). AMCL needs the scan topic its params name; if it differs from the sim's, remap with scan:=.
"""
import os

import launch
from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration as C
from launch_ros.actions import Node, SetRemap


def generate_launch_description():
    bringup = get_package_share_directory("nav2_bringup")
    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(bringup, "launch", "bringup_launch.py")),
        launch_arguments={"map": C("map"), "use_sim_time": "True", "params_file": C("params"),
                          "autostart": "True"}.items())
    rviz = Node(package="rviz2", executable="rviz2", condition=IfCondition(C("rviz")),
                arguments=["-d", os.path.join(bringup, "rviz", "nav2_default_view.rviz")],
                parameters=[{"use_sim_time": True}])
    return launch.LaunchDescription([
        DeclareLaunchArgument("map", description="map yaml written by map_saver_cli"),
        DeclareLaunchArgument("params", default_value=os.path.join(bringup, "params", "nav2_params.yaml")),
        DeclareLaunchArgument("scan", default_value="/front_2d_lidar/scan"),
        DeclareLaunchArgument("rviz", default_value="True"),
        SetRemap(src="/scan", dst=C("scan")),
        nav2, rviz])
