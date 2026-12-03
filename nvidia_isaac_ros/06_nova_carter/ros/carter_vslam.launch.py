"""cuVSLAM on the simulated Nova Carter front stereo pair.   ros2 launch ros/carter_vslam.launch.py [image:=image_raw]

Based on isaac_ros_visual_slam (release-5.1) isaac_ros_cuvslam/launch/isaac_ros_visual_slam_isaac_sim.launch.py, which
expects front_stereo_camera/*/image_rect_color. Isaac Sim 6.1's Nova_Carter_ROS.usd publishes .../image_raw
(isaacsim.ros2.nodes tests/test_camera.py); sim cameras are distortion-free, so raw images are already rectified.
Check the real names in logs/topics.md (written by ./run.sh --list-topics) and override with the launch arguments.
Frames follow the isaac_ros_nvblox Isaac Sim example: map / odom / base_link.
"""
import launch
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration as C
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode


def generate_launch_description():
    cam, img = C("camera"), C("image")
    t = lambda side, leaf: [cam, f"/{side}/", leaf] if leaf != "image" else [cam, f"/{side}/", img]
    vslam = ComposableNode(
        name="visual_slam_node",
        package="isaac_ros_cuvslam",
        plugin="nvidia::isaac_ros::visual_slam::VisualSlamNode",
        remappings=[("visual_slam/image_0", t("left", "image")), ("visual_slam/camera_info_0", t("left", "camera_info")),
                    ("visual_slam/image_1", t("right", "image")), ("visual_slam/camera_info_1", t("right", "camera_info"))],
        parameters=[{
            "use_sim_time": True,
            "rectified_images": True,
            "enable_image_denoising": False,
            "map_frame": "map", "odom_frame": "odom", "base_frame": "base_link",
            # the sim already publishes odom->base_link from wheel odometry; let cuVSLAM own map->odom only
            "publish_odom_to_base_tf": C("publish_odom_tf"),
            "publish_map_to_odom_tf": True,
            "enable_slam_visualization": True, "enable_landmarks_view": True, "enable_observations_view": True,
        }])
    container = ComposableNodeContainer(name="visual_slam_launch_container", namespace="", package="rclcpp_components",
                                        executable="component_container", composable_node_descriptions=[vslam],
                                        output="screen")
    rviz = Node(package="rviz2", executable="rviz2", condition=IfCondition(C("rviz")),
                arguments=["-d", C("rviz_config")], parameters=[{"use_sim_time": True}])
    return launch.LaunchDescription([
        DeclareLaunchArgument("camera", default_value="/front_stereo_camera"),
        DeclareLaunchArgument("image", default_value="image_raw", description="image_raw (Isaac Sim 6.1) or image_rect_color"),
        DeclareLaunchArgument("publish_odom_tf", default_value="False",
                              description="True if nothing else publishes odom->base_link"),
        DeclareLaunchArgument("rviz", default_value="False"),
        DeclareLaunchArgument("rviz_config", default_value=""),
        container, rviz])
