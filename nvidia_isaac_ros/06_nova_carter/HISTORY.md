# HISTORY: nova_carter

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands: `HANDOFF.md`.
Workbench-wide decisions: [../../HISTORY.md](../../HISTORY.md).

## Current process
**2026-12-05: Alpamayo 2 Edge (NVIDIA, zero-shot waypoint VLA) added as a second VLA backend (`alpamayo.py`, `alpamayo_server.py`); CPU tests 40/40 incl. 4 integration smoke tests with a fake waypoint model. Real model never loaded (needs H100-class GPU).**
**2026-12-04: a language-conditioned VLA pipeline ("go to the red box" -> SmolVLA -> v, w) is written and CPU-tested (27 new
tests, 34 total) but has not run in Isaac Sim, and no model has been trained or evaluated.** Next: HANDOFF "VLA pipeline".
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

- **2026-12-04 VLA task in a purpose-built arena, not the warehouse.** The asset warehouse's geometry is unknown on the Mac and
  the analytic success/collision judge must know every obstacle. The arena (floor, walls, 3 crates, 3 coloured pillars) is built
  by `sim_env.py`; the warehouse is a later step. The existing ROS sensor graphs stay disabled.
- **2026-12-04 Expert = in-process A* planner + lookahead controller on the true layout**, not Nav2: Nav2 (stage 5) is the
  project's classical stack but needs ROS, a saved map and wall-clock timing, so demos from it would not be reproducible or
  resumable. Same planner code as 01's.
- **2026-12-04 Drive the wheel joints directly** (diff-drive maths, wheel radius 0.14 / base 0.4132 m, joint names
  `joint_wheel_left/right`: all UNVERIFIED) instead of publishing /cmd_vel, so collection and evaluation need no ROS. `check_vla_env.py` prints the real DOF names.
- **2026-12-04 State = measured (v, w) only; camera is the sole perception.** Keeps the contract tiny (SmolVLA pads to 32); a lidar
  vector is an easy later addition. Action limits v in [-0.2, 0.6], w +-1 are task limits, below the robot's own.
- **2026-12-04 Seeds, success rule, training recipe and "copy not share" follow 01's entries** (`01_jetbot_lidar_nav/HISTORY.md`):
  disjoint RNG streams for training and evaluation; analytic shared judge; `--policy.type=smolvla --policy.pretrained_path=...`
  with 10 of 50 actions executed; generic modules duplicated from 01 (07 decided not to refactor `common/`).

- **2026-12-04 The expert searches before it drives.** Only 6% (01) / 14% (06) of layouts have the target in the camera's view at the
  start, but a camera-only policy cannot infer a path to something it cannot see. The expert spins left in place until `task.visible`
  holds (max one full turn), then plans. Left-only spin so the behaviour is inferable. Cost: longer episodes; the fake-sim success is unchanged.
- **2026-12-04 No zero-shot baseline; a random-driving floor instead.** `lerobot/smolvla_base` has a 6-d state and 6-d action (an
  arm), so on this robot (state 2, action 2) it cannot run at all. `--policy random` (`evalkit.random_act`) gives the chance floor
  without a model; the scripted expert is the ceiling.

## Timeline
- **2026-12-05** Alpamayo 2 Edge for Robotics (`nvidia/Alpamayo2-Edge-Robotics`, code NVlabs/alpamayo2-edge-robotics) added as a
  zero-shot backend behind the same `/act` protocol: `src/nova_carter/alpamayo.py` (frame history + pure-pursuit waypoints -> (v, w), clipped
  to the contract), `alpamayo_server.py` (port 8772, so `vla_run.py`/`vla_evaluate.py --policy vla` work unchanged), `tools/setup_alpamayo.sh`
  (own venv, revision pinned 6331662). Why a separate venv: its torch 2.8 / transformers 5.17 pins. Why nova_carter first: indoor embodiment
  = text instruction -> body-frame waypoints, the closest fit; other wheeled/legged projects can reuse `waypoints_to_cmd`. Licence: weights
  NON-COMMERCIAL (research only), code Apache 2.0, so it must not ship in the real-world apps. CPU tests 40/40 (6 new; integration smoke
  = FakeNavSim -> HTTP -> adapter -> sim on clear-corridor layouts, plus the seeded eval protocol vs the fake_policy baseline). Finding: on the
  seeded eval layouts every camera-only fake policy (fake_policy 0/12, fake Alpamayo 2/12) hits the static crates, which the fake renderer does
  not draw. Real model, GPU, Isaac Sim: not run.
- **2026-12-04** VLA pipeline added (contract, task, planner, expert, rollout, dataset, evalkit, policy_http, policy_server,
  fake_sim, sim_env; scripts vla_collect/vla_evaluate/vla_run; tools to_lerobot/check_vla_env; train.sh, eval.sh; `run.sh` takes a
  script name). CPU tests 34/34 (27 new + 7 existing) on the Mac. In the fake sim the expert (incl. the search spin) reaches the named pillar on 80/80
  layouts (about the fake sim and planner, not Isaac Sim). Isaac Sim, training, evaluation: not run.
- **2026-12-04** One-off plumbing check on the Mac with LeRobot 0.7.0 (CPU, venv under the session scratchpad, not in the repo): fake-sim
  demos -> `tools/to_lerobot.py` -> real `LeRobotDataset` (111 frames, state 2, action 2); `lerobot-train` with `train.sh`'s policy arguments,
  batch 2, 2 steps, checkpoint saved; `policy_server.py` loaded it and `/act` returned (v, w). Weights: the saved checkpoint has all 500 tensors of the base with identical shapes and 378 frozen tensors bit-identical to `lerobot/smolvla_base` (so the pretrained weights were loaded, not re-initialised), the other 122 (action expert) changed. Plumbing only: no
  learning, no GPU, no Isaac Sim.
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
- VLA (2026-12-04): camera mount (`task.CAM_POS`, chassis_link frame, +x forward), wheel joint names/radius/track, whether the asset's
  wheel drives accept velocity targets, `Articulation.set_world_poses/set_dof_velocity_targets`, moving static-collider pillars between
  episodes, and the 0.4 m robot disc are all unchecked in Isaac Sim. The fake sim's wheel lag is an assumption.
- VLA: the arena is not the warehouse; success is judged from the ground-truth pose against the true layout (no physics contact query).
- VLA: the target is hidden from the start position at every heading in ~27% of sampled layouts (crates counted as full-height blockers, so an overestimate); SmolVLA has no memory beyond its action chunk.
