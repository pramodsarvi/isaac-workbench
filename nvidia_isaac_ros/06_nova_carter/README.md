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
VLA task ("Language-conditioned VLA" below): `src/nova_carter/{contract,task,planner,expert,rollout,dataset,evalkit,policy_http,
policy_server,fake_sim,sim_env}.py`, `scripts/vla_{collect,evaluate,run}.py`, `tools/{to_lerobot,check_vla_env}.py`, `train.sh`, `eval.sh`.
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

## Language-conditioned VLA: "go to the red box" (SmolVLA via LeRobot)
> **Status: written and CPU-tested on a Mac (34 tests in this project, 27 of them for this feature). Nothing here has run in
> Isaac Sim, and no model has been trained or evaluated.** Every number in the results table is "not run".

A vision-language-action policy takes **the front camera image and an instruction** ("go to the red box") and outputs a **base
velocity command** (v, w). Pattern copied from `../07_so101_vla` (arm) and `../02_roarm_m2s_pick`. It is separate from the ROS /
Isaac ROS perception work above and needs **no ROS**: the sim env drives the wheel joints directly.

```
arena (10 x 8 m floor, walls, 3 crates; --world = crate arrangement) + 3 coloured pillars + Nova Carter with a front camera
   │  scripted expert: spin until the pillar is in view, then A* on the true layout + lookahead heading controller (privileged)
   ▼
scripts/vla_collect.py  -> data/raw/<run>/ep_*.npz   (resumable; only successful episodes; ends with 0.5 s of stop)
tools/to_lerobot.py     -> LeRobot dataset (camera1 + state[2] + action[2] + instruction)
train.sh                -> SmolVLA fine-tune (lerobot/smolvla_base weights)
eval.sh                 -> policy_server.py (HTTP) <-> scripts/vla_evaluate.py in Isaac Sim: success rate + Wilson 95% CI
```

**Which "existing planner"?** This project's classical navigation is Nav2 on a slam_toolbox map (ROS, stage 5, itself unrun). Nav2 cannot
be stepped deterministically from an in-process collection loop without ROS, so the expert is an in-process A* planner + heading
controller on the *true* layout (`planner.py`, `expert.py`). Using Nav2 as the expert is a possible later swap.

**Contract** (`src/nova_carter/contract.py`): 10 Hz; image 256x256 -> `observation.images.camera1`; state (2) = measured v, w; action (2)
= v in [-0.2, 0.6] m/s, w in [-1, 1] rad/s. **There is no lidar in the state**: the camera is the only perception (the policy must see
the crates), which is a deliberate simplification; a lidar vector can be added to `contract.STATE_KEYS` (SmolVLA pads state to 32).

**Task and success** (`task.py`): three 0.5 x 1.0 m pillars (red/green/blue) at random free spots, random start pose, the instruction
names one. Success = robot centre within 1.0 m of that pillar. Failure = reaching another pillar first (`wrong_box`), touching a
wall/crate/pillar (`collision`; the Carter is modelled as a 0.4 m disc), or 60 s (`timeout`). Layouts are rejection-sampled so the expert
has a path to every colour. Four training phrasings; two held-out phrasings for the generalisation split.
**The arena is built by us, not the warehouse asset**: warehouse geometry is unknown on the Mac and an unseen shelf would make the
analytic judge wrong. Running the task inside the warehouse is a next step.

**Expert behaviour and what the policy can and cannot learn.** The camera is the policy's only view of the target, but the expert knows
where it is. So the expert first *spins left in place until the pillar is in view* (`task.visible`: inside the 90 deg view and nothing
on the line to it), up to one full turn, then plans and drives. Measured on 150 CPU layouts: the target is visible at the start pose in
14%, and hidden from the start position at every heading in 27% (this counts the 0.6 m crates as full-height blockers, so it overstates:
the 0.45 m camera can see the 1.0 m pillars over them). In the hidden cases the demo actions after the spin cannot be inferred from the
image. SmolVLA has no memory beyond its 50-step chunk, so a policy that loses sight of the pillar mid-turn may wander.

**Seeds:** collection attempt k of run seed S (< 1000) uses RNG stream `[0, S, k]`; evaluation seed s (>= 1000) uses `[1, s]`. The
streams are disjoint, `to_lerobot` refuses non-training episodes, and `vla_collect.py` refuses seeds >= 1000.

**Run (GPU box; none of this has been run)**
```bash
source ../../env.sh
python -m pytest tests                                     # CPU tests; also fine on a Mac (pip install -r requirements-test.txt)
../07_so101_vla/tools/setup_vla_venv.sh                    # once: ../../.venv-vla (LeRobot 0.7.0 + SmolVLA), shared with 07
./run.sh tools/check_vla_env.py --headless                 # 1. logs/check_vla_*.png: camera facing forward? wheel joint names ok? expert episode ok?
./run.sh scripts/vla_run.py --policy expert                #    GUI: watch the expert
./run.sh scripts/vla_evaluate.py --headless --policy expert --name expert      # 2. upper bound; need > 90% before collecting
./run.sh scripts/vla_collect.py --headless --episodes 300 --seed 0 --world 0 --out data/raw/run0   # 3. resumable
./run.sh scripts/vla_collect.py --headless --episodes 300 --seed 1 --world 1 --out data/raw/run1
LD_LIBRARY_PATH=$CONDA_PREFIX/lib ../../.venv-vla/bin/python tools/to_lerobot.py --raw data/raw
./train.sh start; ./train.sh status                        # 4. SmolVLA fine-tune (background; ./train.sh resume)
CKPT=outputs/smolvla_goto/checkpoints/last/pretrained_model NAME=smolvla_ft ./eval.sh --episodes 100          # 5.
CKPT=... NAME=smolvla_ft_heldout ./eval.sh --phrasing heldout     # unseen phrasing
CKPT=... NAME=smolvla_ft_newarena ./eval.sh --world 100           # unseen crate arrangement
./run.sh scripts/vla_evaluate.py --headless --policy random --name random        # floor: random driving (no model)
./run.sh scripts/vla_run.py --policy vla --task "go to the green box"    # watch a policy (the optional --policy vla backend)
```
Results land in `logs/eval_<name>.json` (per-episode rows, outcome counts, success rate, Wilson 95% interval).

| Policy | Data | Eval split | Success (95% CI) |
|---|---|---|---|
| scripted expert (A* planner, privileged) | true layout | seeds 1000-1099, world 0 | not run (CPU fake sim only: 80/80, **not** evidence about Isaac) |
| random driving (floor) | none | seeds 1000-1099, world 0 | not run |
| SmolVLA fine-tuned | expert demos, worlds 0-1 | seeds 1000-1099, world 0 | not run |
| SmolVLA fine-tuned | same | held-out phrasing | not run |
| SmolVLA fine-tuned | same | unseen arena (world 100) | not run |

What the CPU tests cover (`tests/`, 27 for this feature): contract, layout sampler, judge, A* planner, expert success in a kinematic
fake sim (lag model is an assumption, not identified from the Carter), resumable collection, LeRobot-export round trip (a recording
sink in the test suite), HTTP protocol with a fake image-servoing policy, instruction conditioning, the evaluation loop and Wilson
interval. Not covered: `sim_env.py`, `eval.sh`, the GPU.

**One-off checks beyond pytest** (Mac, LeRobot 0.7.0 on CPU, fake-sim demos, not repeatable from the test suite): `tools/to_lerobot.py` built a real
`LeRobotDataset` (2 episodes, state (2,), action (2,), camera1, instruction); `lerobot-train` with the exact `train.sh` policy arguments ran 2
steps (batch 2) and saved a checkpoint whose frozen tensors are bit-identical to `lerobot/smolvla_base` (weights really loaded); `policy_server.py`
loaded it and answered `/act`. Plumbing only: nothing about learning, GPU behaviour or Isaac Sim.

## Zero-shot backend: NVIDIA Alpamayo 2 Edge
> **Status: CPU-tested with a fake waypoint model (`tests/test_alpamayo.py`, 6 tests incl. integration smoke). The real model has not been loaded.**

`nvidia/Alpamayo2-Edge-Robotics` (reasoning VLA of about 3B parameters, `indoor` embodiment) maps the camera history plus the instruction to 8 body-frame
waypoints; `src/nova_carter/alpamayo.py` turns them into (v, w) with pure pursuit (spin in place for targets behind / yaw-only plans,
stop when no motion is planned, always clipped to the contract). `alpamayo_server.py` speaks the same `/reset` `/act` protocol on port
8772, so `--policy vla` scripts need no changes. Setup: `tools/setup_alpamayo.sh` (own venv, pinned revision). **Weights licence:
NVIDIA non-commercial, research only.** Hardware: CUDA BF16, validated on H100 / x86_64 Linux.

## Stages
- [ ] 0. Host preflight passes (docker + nvidia runtime, Isaac ROS container, matching ROS_DOMAIN_ID)
- [ ] 1. Scene loads, sensors publish: `logs/topics.md` written, `ros2 topic hz` on stereo images + camera_info
- [ ] 2. cuVSLAM tracks the robot (`/visual_slam/tracking/odometry` vs ground truth)
- [ ] 3. nvblox builds a mesh/ESDF of the warehouse from 3 cameras (then + 3D lidar)
- [ ] 4. ESS stereo depth replaces ground-truth depth for nvblox
- [ ] 5. Lidar SLAM (slam_toolbox) maps the warehouse, ATE vs ground truth reported; Nav2 drives to goals on the saved map
- [ ] 6. VLA: Isaac env runs and the expert reaches > 90% (`tools/check_vla_env.py`, `vla_evaluate.py --policy expert`)
- [ ] 7. VLA: demos collected, converted, SmolVLA fine-tuned, evaluated (README table above)
