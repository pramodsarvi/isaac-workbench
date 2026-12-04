# HANDOFF: nova_carter

## UPDATE 2026-12-05: Alpamayo 2 Edge zero-shot backend (CPU-tested only)
`src/nova_carter/alpamayo_server.py` serves NVIDIA's waypoint VLA on the SmolVLA protocol/port. On the GPU box:
1. `tools/setup_alpamayo.sh` (x86_64 Linux, CUDA BF16; NVIDIA validates H100 only) and add the printed exports.
2. `$ALPAMAYO_VENV/bin/python src/nova_carter/alpamayo_server.py` (`--attn sdpa` if flash-attn fails on a non-Hopper GPU).
3. `./run.sh scripts/vla_run.py --policy vla`, then `./eval.sh` style evaluation with `--policy vla`, and compare to SmolVLA and the expert.
Gotchas: weights are NON-COMMERCIAL; replans every 10 Hz step (inference latency unmeasured, may be slower than 10 Hz);
the pure-pursuit gains (`waypoints_to_cmd`) are untuned for the real Carter; `history_frame_indices` semantics are assumed monotone.

## UPDATE 2026-12-04: VLA pipeline ("go to the red box"), written on a Mac, **nothing run in Isaac Sim, nothing trained**
Independent of the Isaac ROS stages below (no ROS needed). Read README "Language-conditioned VLA". CPU tests: 34/34
(`python -m pytest tests`, numpy + pillow + pytest; 27 are VLA, 7 pre-existing). A real `LeRobotDataset` export of fake-sim demos
was also run on the Mac with LeRobot 0.7.0 (CPU), see HISTORY, together with 2 CPU training steps using `train.sh`'s policy arguments and
a `policy_server.py` load + `/act` call. Not run in Isaac Sim: `sim_env.py`, `vla_collect/evaluate/run.py`, `tools/check_vla_env.py`, `eval.sh`;
nothing on the GPU box. The README results table is all "not run".

### Next steps (GPU box), in order
1. `../07_so101_vla/tools/setup_vla_venv.sh` if `../../.venv-vla` is missing. `./run.sh tools/check_vla_env.py --headless`.
   Expected first failures, in the order they would appear:
   - "wheel joints ... not in the robot's DOFs [...]": copy the real names into `sim_env.WHEEL_JOINTS` (the list is in the message);
     then check `WHEEL_RADIUS`/`WHEEL_BASE` by driving 0.3 m/s for 10 s and comparing the pose change;
   - **the asset's own /cmd_vel drive graph may fight us**: `Nova_Carter_ROS.usd` carries a ROS 2 differential-drive graph (that is how
     `run_sim.py` drives it) that can overwrite wheel targets every tick. If the robot does not move or twitches, disable that graph's
     drive/articulation-controller node or switch to a non-ROS Carter asset;
   - the asset's wheel drives may be position drives, not velocity: if the robot does not move, set damping high / stiffness 0 on the
     wheel DOFs (`Articulation.set_dof_gains`) as `07_so101_vla/sim_env.py` does for its arm;
   - "robot did not reach its start pose": `set_world_poses` on the articulation root may need different arg types or the robot may
     spawn on the warehouse-sized floor of the asset (we build our own floor);
   - view `logs/check_vla_start.png`: camera facing forward with pillars visible? `task.CAM_POS` is in the chassis_link frame (x forward assumed).
2. `./run.sh scripts/vla_evaluate.py --headless --policy expert --name expert --episodes 50`; need > 90%. `outcomes` in
   `logs/eval_expert.json` tell why: `collision` -> raise `task.INFLATE`/`ROBOT_R`; `timeout` -> the Carter is slower than 0.6 m/s or turns slowly.
3. Collect worlds 0 and 1 (resumable: rerun the same command after a stop), `tools/to_lerobot.py`, `./train.sh start`, `eval.sh`
   (README commands; add a `--policy random` floor run). Record every number in the README table.
   About 27% of layouts hide the pillar from the start spot at every heading (README): expect failures there.
4. Later: lidar in the state, the warehouse instead of the arena, Nav2 as the expert.

### Training fallback
`train.sh` uses `--policy.type=smolvla --policy.pretrained_path=lerobot/smolvla_base` so features come from our dataset (state 2, action 2);
LeRobot 0.7.0 accepted exactly these arguments in a 2-step CPU check on the Mac. If `lerobot-train` rejects them on the GPU box, read the error first; untried alternative: `--policy.path=lerobot/smolvla_base` with explicit feature overrides.

### Gotchas (VLA)
- The arena is created from scratch (`sim_env.NavSim`), not loaded from the warehouse sample; the robot asset is the ROS sample
  (`Nova_Carter_ROS.usd`) with sensor graphs left disabled. The ros2 bridge extension is enabled in a try/except.
- `--world` = arena seed (crate positions): one world per Isaac process.
- Training layouts use RNG `[0, run_seed, attempt]`, evaluation `[1, seed]`; run seeds < 1000, eval seeds >= 1000.
- Keep `data/raw/<run>/progress.json` with its episodes: it holds the attempt counter that makes collection resumable.
- State is measured (v, w) from pose differences; there is no lidar/odometry topic in this path.
- Episodes are 40-600 frames (10 Hz, up to 60 s). `data/` and `outputs/` are git-ignored.

---
(Earlier handoff for the Isaac ROS stages, 2026-12-03:)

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
