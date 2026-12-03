# nova_carter

NVIDIA **Nova Carter** in the Isaac Sim warehouse, publishing stereo cameras and lidars over ROS 2 for **Isaac ROS
perception**: cuVSLAM visual SLAM, nvblox 3D mapping, and (later) ESS stereo depth. Isaac Sim 6.1.

> Written on the Mac against the Isaac Sim 6.1 source and the Isaac ROS repos; **not yet run on the GPU box.**

## How it fits together
```
Isaac Sim (this repo, ./run.sh)                         Isaac ROS (docker dev container, same ROS_DOMAIN_ID)
  Nova_Carter_ROS.usd: built-in ROS 2 sensor graphs  -->  cuVSLAM   (ros/carter_vslam.launch.py)   -> /visual_slam/*, map->odom
  scripts/run_sim.py --profile switches them on           nvblox    (nvblox_examples_bringup isaac_sim_example) -> mesh, ESDF
  /cmd_vel <-- teleop / --drive circle                    ESS depth (stage 4)
```

## Run
```bash
tools/preflight_host.sh                          # stage 0: GPU, docker + nvidia runtime, ROS 2, Isaac ROS
./run.sh --headless --list-topics                # load scene, write logs/topics.md (the real topic names), exit
./run.sh --headless --profile vslam --drive circle --seconds 300
# in the Isaac ROS container:
ros2 topic hz /front_stereo_camera/left/image_raw
ros2 launch ros/carter_vslam.launch.py           # image:=image_rect_color if topics.md says so
ros2 launch nvblox_examples_bringup isaac_sim_example.launch.py navigation:=False   # with --profile nvblox
```
`logs/topics.md` also shows whether each publisher is enabled, its data type and TF frames.
Scenes also include `perceptor` (`perceptor_navigation.usd`, the Isaac Perceptor sample).
Profiles (`src/nova_carter/sensors.py`): `vslam` front stereo + camera_info, `nvblox` front/left/right stereo,
`lidar` 2D RPLidars + XT-32, `all`. Scenes: `navigation` (ROS 2 sample warehouse, default) or `warehouse`.
Teleop instead of `--drive`: `ros2 run teleop_twist_keyboard teleop_twist_keyboard`.

## Layout
```
src/nova_carter/sensors.py   sensor profiles (which built-in graphs to enable) + topic discovery
scripts/run_sim.py           scene, sensors, drive; writes logs/topics.{json,md}
ros/carter_vslam.launch.py   cuVSLAM remapped to the sim's topics
tools/preflight_host.sh      host check for the Isaac ROS side
tests/test_sensors.py        CPU tests of the profiles
```
Assets come from the Isaac asset root (Nova Carter + warehouse are too big to bundle under the 50 MB push limit).

## Lidar SLAM + Nav2 (stage 5)
Needs `ros-<distro>-slam-toolbox`, `-pointcloud-to-laserscan`, `-navigation2`, `-nav2-bringup` on the ROS side.
```bash
./run.sh --headless --list-topics --profile lidar        # real lidar topic names + whether odom->base_link is published
./run.sh --headless --profile lidar --drive explore --gt-pose   # sim: scripted out-and-back loop, true pose -> logs/gt_pose.csv
ros2 launch ros/carter_lidar_slam.launch.py rviz:=True    # ROS: slam_toolbox on the front 2D lidar (source:=3d for XT-32)
python3 tools/record_pose.py --out logs/slam_pose.csv     # ROS: SLAM pose, Ctrl-C when the route ends
ros2 run nav2_map_server map_saver_cli -f maps/warehouse  # keep the map
python3 tools/slam_error.py logs/gt_pose.csv logs/slam_pose.csv logs/slam_error.json   # ATE, drift %
./run.sh --headless --profile lidar                       # then: Nav2 on the saved map, click "Nav2 Goal" in RViz
ros2 launch ros/carter_nav2.launch.py map:=$PWD/maps/warehouse.yaml
```
Topic defaults (`/front_2d_lidar/scan`, `/front_3d_lidar/lidar_points`) are guesses until `logs/topics.md` confirms them:
pass `scan:=` / `cloud:=`. The explore route is open loop (no obstacle avoidance); the same pose recorder and
`slam_error.py` work for cuVSLAM too, which makes a lidar-vs-camera drift comparison.

## Stages
- [ ] 0. Host preflight passes (docker + nvidia runtime, Isaac ROS container, matching ROS_DOMAIN_ID)
- [ ] 1. Scene loads, sensors publish: `logs/topics.md` written, `ros2 topic hz` on stereo images + camera_info
- [ ] 2. cuVSLAM tracks the robot (`/visual_slam/tracking/odometry` vs ground truth)
- [ ] 3. nvblox builds a mesh/ESDF of the warehouse from 3 cameras (then + 3D lidar)
- [ ] 4. ESS stereo depth replaces ground-truth depth for nvblox
- [ ] 5. Lidar SLAM (slam_toolbox) maps the warehouse, ATE vs ground truth reported; Nav2 drives to goals on the saved map
