# HANDOFF: nova_carter

State on 2026-12-03. Read `HISTORY.md` and `README.md` too. Update this before you stop.

## Where it stands
| Stage | Status | Evidence |
|---|---|---|
| 0. Host preflight | script written, not run | `tools/preflight_host.sh` |
| 1. Sensors publish | code written on the Mac, **not run** | `scripts/run_sim.py`; CPU tests pass (`tests/test_sensors.py`) |
| 2. cuVSLAM | launch file written, not run | `ros/carter_vslam.launch.py` |
| 3-4. nvblox, ESS | not started (upstream launch commands in README) | |
| 5. Lidar SLAM + Nav2 | written on the Mac, **not run**; route + error metric CPU-tested | `ros/carter_lidar_slam.launch.py`, `ros/carter_nav2.launch.py`, `tools/{record_pose,slam_error}.py`, `--drive explore --gt-pose` |

## Next steps, in order (on the GPU box)
1. `tools/preflight_host.sh`; set up the Isaac ROS dev container if missing (Isaac ROS 5.x docs).
2. `./run.sh --headless --list-topics`. Look for `MISSING` lines (asset layout changed) and read `logs/topics.md`.
3. `./run.sh --headless --profile vslam --drive circle`, then `ros2 topic hz` on the stereo/camera_info topics from the
   container. Tick stage 1, push.
4. `ros2 launch ros/carter_vslam.launch.py`; fix remaps from `logs/topics.md`; compare tracking odometry with `/odom`.

## Gotchas (do not re-learn)
- Lidar SLAM topic defaults are unverified guesses; take them from `logs/topics.md`. slam_toolbox needs the sim to publish odom->base_link.
- `--drive explore` is open loop: if the Carter hits shelves in the chosen scene, shorten `drive.LEG_S`.
- `slam_error.py` aligns the SLAM track to ground truth (2D rigid fit) before measuring; both logs must be in sim time.
- The 6.1 asset publishes `front_stereo_camera/*/image_raw`; the upstream cuVSLAM Isaac Sim launch expects
  `image_rect_color`. Our launch remaps (`image:=` argument).
- The sensor render products ship disabled (or partly enabled); `sensors.apply()` sets every gate explicitly.
- `publish_without_verification` is on so topics publish before a subscriber exists.
- **Assumed, check `tf` column of logs/topics.md:** the asset publishes odom->base_link from wheel odometry. If so keep
  cuVSLAM `publish_odom_tf:=False` (param `publish_odom_to_base_tf`, verified in visual_slam_node.cpp); if not, set True.
- Bridge ROS distro follows the host Ubuntu (22->humble, 24->jazzy); Isaac ROS 5.x containers are jazzy. RMW default fastrtps.
- Isaac Sim and the Isaac ROS container must share `ROS_DOMAIN_ID` and RMW (run the container with `--net host`).
