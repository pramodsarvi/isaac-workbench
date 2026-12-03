# HISTORY: nova_carter

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands: `HANDOFF.md`.
Workbench-wide decisions: [../../HISTORY.md](../../HISTORY.md).

## Current process
Stage 1 code is written but has not run. Next: host preflight, `--list-topics`, `ros2 topic hz`, then cuVSLAM (HANDOFF).

## Decisions
- **2026-12-03 Focus: Isaac ROS perception** (user's choice over Nav2/SLAM or RL navigation).
- **2026-12-03 Use the asset's built-in ROS 2 graphs** (`Isaac/Samples/ROS2/Robots/Nova_Carter_ROS.usd`), switched on per
  profile, instead of building camera/lidar graphs in `common/isaac_ros2.py`. This is what NVIDIA's carter_stereo example
  and Nova Carter ROS 2 benchmark do, and the topic names then match what Isaac ROS expects.
- **2026-12-03 Assets from the Isaac asset root, not bundled.** Exception to the workbench rule: the robot and warehouse
  exceed the 50 MB push limit.
- **2026-12-03 Topic names are read from the stage** (`logs/topics.md`) rather than hard-coded, because the asset's
  names (image_raw) already differ from the upstream Isaac ROS launch (image_rect_color).
- **2026-12-03 Only the cuVSLAM launch is written now**; nvblox uses its upstream `isaac_sim_example.launch.py`, and the
  rest waits until stage 1 has run.

## Timeline
- **2026-12-03** Project created. Sources read: Isaac Sim 6.1 `carter_stereo.py`, `benchmark_robots_nova_carter_ros2.py`,
  `isaacsim.ros2.nodes` tests; isaac_ros_visual_slam release-5.1 Isaac Sim launch; isaac_ros_nvblox `isaac_sim_example`
  and `perception/nvblox.launch.py` (Isaac Sim remaps: `<cam>/left/image_raw`, `<cam>/left/camera_info`,
  `<cam>/depth/ground_truth`, 3 cameras front/left/right).

## Known limits and open questions
- IMU: whether Nova_Carter_ROS.usd publishes one is unknown; `logs/topics.md` will show it (cuVSLAM IMU fusion is off).
- Ground-truth depth topic for nvblox is assumed to come from the asset's camera graphs; check topics.md.
- Isaac ROS 5.x ROS 2 distro vs the Isaac Sim bridge distro: check in preflight.

- **2026-12-03** Stage 5 added: 2D lidar SLAM with slam_toolbox (front RPLIDAR, or XT-32 flattened by
  pointcloud_to_laserscan), Nav2 on the saved map, scripted explore route, ground-truth pose log and an ATE/drift tool.
  Why slam_toolbox: Isaac ROS has no lidar SLAM (cuVSLAM is visual); slam_toolbox is the ROS 2 default that Nav2 expects.
  Not run.

