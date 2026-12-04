# How 06_nova_carter works

**Nova Carter** is NVIDIA's reference indoor robot: a two-wheel base with the Nova Orin sensor set (stereo cameras,
fisheye cameras, 2D and 3D lidars). This project puts it in Isaac Sim's warehouse and streams its sensors over ROS 2
to the **Isaac ROS** perception stack: visual SLAM (cuVSLAM), 3D mapping (nvblox) and, later, learned stereo depth.

```
Isaac Sim (./run.sh)                                         Isaac ROS (Docker container, same ROS_DOMAIN_ID)
 Nova_Carter_ROS.usd: built-in ROS 2 sensor graphs (off)
   │ --profile switches the needed ones on
   ├─ front stereo pair + camera_info ──────────────────────► cuVSLAM ──► robot pose, map → odom
   ├─ front/left/right stereo + ground-truth depth ─────────► nvblox  ──► 3D mesh + distance map
   └─ 2D/3D lidars ─────────────────────────────────────────► slam_toolbox ──► /map ──► Nav2 ──► /cmd_vel
 /cmd_vel ◄── teleop, Nav2, or --drive circle
```

## 1. Check the host (stage 0)
- `tools/preflight_host.sh` checks the GPU, Docker with NVIDIA support, the ROS 2 setup and Isaac ROS packages.
- It also flags a version trap: Isaac Sim's bridge picks ROS 2 Humble on Ubuntu 22.04 and Jazzy on 24.04, while
  Isaac ROS 5.x containers most likely run Jazzy. Both sides must also share `ROS_DOMAIN_ID` and the DDS
  implementation.

## 2. Load the robot and switch on sensors (stage 1)
- `./run.sh --headless --profile vslam` opens NVIDIA's ROS 2 warehouse sample (or `--scene perceptor` /
  `warehouse`) with Nova Carter already in it.
- The robot asset ships one ROS 2 graph per sensor, each gated by an "enabled" switch.
  `src/nova_carter/sensors.py` turns on exactly what each package needs:
  - `vslam`: front stereo pair + camera info.
  - `nvblox`: front, left and right stereo pairs (as in NVIDIA's nvblox example).
  - `lidar`: front/rear 2D lidars and the 3D lidar.
  - `all`: everything above.
- Node paths come from NVIDIA's own Nova Carter examples in the Isaac Sim 6.1 source.
- **Topic discovery:** instead of hard-coding topic names, the script reads them from the robot's graphs and
  writes `logs/topics.md`: topic, whether it will publish, data type, frame and TF frames. `--list-topics` writes
  it and exits.
- **Driving:** listen to `/cmd_vel` from outside (teleop, Nav2), or `--drive circle` publishes a slow arc itself.
  An arc gives visual SLAM the sideways motion it needs; spinning in place doesn't.

## 3. Visual SLAM (stage 2)
- In the Isaac ROS container: `ros2 launch ros/carter_vslam.launch.py`.
- It remaps cuVSLAM's inputs to the simulator's topics. Isaac Sim 6.1 publishes `.../image_raw`, while NVIDIA's own
  example expects `.../image_rect_color`; sim cameras have no lens distortion, so raw is already rectified.
- cuVSLAM publishes `map → odom`; by default it doesn't publish `odom → base_link`, assuming the sim already does.
  `logs/topics.md` confirms or refutes that; if not, launch with `publish_odom_tf:=True`.

## 4. 3D mapping and depth (stages 3–4)
- nvblox: NVIDIA's `nvblox_examples_bringup isaac_sim_example.launch.py` with `--profile nvblox` on the sim side.
- Stage 4 replaces the sim's perfect depth with ESS stereo depth computed from the camera pair.

## 5. Lidar SLAM and navigation (stage 5)
- `--profile lidar --drive explore --gt-pose`: the sim drives an out-and-back loop (open loop, slow) and logs the
  true pose at 10 Hz.
- `ros/carter_lidar_slam.launch.py`: **slam_toolbox** matches each 2D scan to the map so far, publishes `/map` and
  `map → odom`, and closes the loop when the robot comes back to the start. `source:=3d` instead slices the 3D lidar's
  point cloud into a 360° scan.
- `tools/record_pose.py` + `tools/slam_error.py`: the SLAM track is rigidly aligned to the truth, then the error
  (ATE), worst error and drift per metre travelled are reported. The same tools work for cuVSLAM.
- Save the map, then `ros/carter_nav2.launch.py` runs Nav2 (localisation + planner + controller) on it: click a goal
  in RViz and the Carter drives there.

## Status
| Step | State |
|---|---|
| Host preflight | written, not run |
| Sensors publish (stage 1) | written, **not run**; CPU tests of the profiles pass |
| cuVSLAM launch | written, not run |
| nvblox, ESS | not started (upstream commands in README) |
| Lidar SLAM + Nav2 | written, **not run**; route and error metric CPU-tested |

Assets load from NVIDIA's asset server rather than `assets/`: the robot and warehouse are too big for the repo's
50 MB push limit.

Files: `src/nova_carter/sensors.py`, `scripts/run_sim.py`, `ros/carter_vslam.launch.py`, `tools/preflight_host.sh`,
`README.md`, `HANDOFF.md`.

## 6. Teaching a language model to drive it ("go to the red box"), written 2026-12-04, not yet run
Separate from the ROS perception stack above and needing no ROS. A vision-language-action model (SmolVLA, 0.45B parameters, via
LeRobot) is given a front-camera image and a sentence and outputs the wheel command directly. Same recipe as the SO-101 arm project:
```
arena + 3 coloured pillars ─► scripted expert (knows the true map: A* path + steering) ─► demos: camera, speed, command, sentence
        ─► LeRobot dataset ─► fine-tune SmolVLA ─► policy server ◄─► Isaac Sim evaluation (seeds 1000+, success rate + 95% CI)
```
- **Scene** (`sim_env.py`): a 10 x 8 m floor with walls, three crates and three coloured pillars, built by us (not the warehouse, whose
  layout we cannot check from a laptop), and the Nova Carter with a forward camera. The base is driven through its wheel joints.
- **Task and scoring** (`task.py`): one pillar is named; success = the robot ends within 1 m of it. Failures: another pillar reached
  first, touching anything, or 60 s. The same scoring code runs in the Isaac env and the CPU stand-in.
- **Expert** (`planner.py`, `expert.py`): first it turns on the spot until the named pillar is in the camera's view, then grid A* on the
  true layout plus a controller that follows the planned line. It plays the part Nav2 plays in the ROS stack but runs in-process, so
  collection is reproducible and resumable. In about a quarter of layouts the pillar stays hidden behind crates from the start spot.
- **Demos** (`vla_collect.py`): only successful episodes, each ending with 0.5 s of "stop"; rerunning the command resumes. Training
  and evaluation layouts come from separate random streams, so they can never coincide.
- **Model I/O** (`contract.py`): camera image + speed + turn rate + the sentence in; speed and turn rate out, 10 times a second.
  The model predicts 50 steps ahead; we run the first 10, then look again. No lidar in this version.
- **Evaluation** (`vla_evaluate.py`, `evalkit.py`): 100 fixed layouts, success rate with a Wilson 95% interval and a breakdown of how
  failures happened; splits for rephrased instructions and an unseen crate arrangement; the scripted expert is the upper bound.
- **Checked on a laptop** (27 CPU tests): rules, planner, expert in a simplified simulator, resumable collection, dataset export,
  the HTTP protocol with a fake policy that reads the image and the sentence.

## Status of the VLA part
| Step | State |
|---|---|
| Contract, task rules, planner, expert, collection loop, export, protocol, evaluation | written, CPU-tested |
| Isaac Sim environment (arena, camera, wheel drive), `eval.sh` | written, **not run** |
| LeRobot conversion, `train.sh` arguments, policy server | written; plumbing checked once on a Mac with fake data (2 CPU training steps), **not run on the GPU** |
| Any trained model or success rate | none |
