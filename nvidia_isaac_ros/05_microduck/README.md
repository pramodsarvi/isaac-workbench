# microduck: Hugging Face / Pollen Robotics Microduck in Isaac Sim 6.1

[Microduck](https://github.com/pollen-robotics/microduck) is Pollen Robotics' (Hugging Face) ~0.74 kg, ~25 cm biped with
14 XL330 servos (10 leg, 4 neck/head), launched 2026-08. Not the same robot as `03_open_duck_mini_v2` (community Open Duck Mini).
The model comes from [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) (MJCF, Apache-2.0)
at a pinned commit. **Its meshes are CC BY-NC-SA 4.0** (non-commercial, attribution, share-alike), so they are fetched at
build time into `assets/mjcf/` and never committed; the converted USD is git-ignored for the same reason.

## Run (GPU box)
```bash
./prepare.sh                     # fetch -> MuJoCo check -> MJCF import -> 10 s stand check (exit 1 on mismatch)
DISPLAY=:1 ./run.sh              # GUI on the VNC desktop, standing with demo gains
./run.sh --ros2 --steps 0        # ROS 2: /clock /joint_states /tf /odom /imu, in: /joint_command /cmd_vel
ros2 topic pub --once /joint_command sensor_msgs/msg/JointState "{name: [neck_pitch], position: [0.8]}"
../common/run_training.sh microduck   # walking RL, detached; tail -f logs/pipeline_*.log
```

Reward design: Pollen's microduck_rl velocity task (Apache-2.0, @e3b30dd), ported; differences listed in `velocity_task.py`.

## Stages
| Stage | Status | Check |
|---|---|---|
| 1. Fetch pinned MJCF + meshes, license notice | **done** (Mac) | `scripts/fetch_model.py` |
| 2. MuJoCo reference (CPU) | **done** (Mac) | `scripts/check_model.py`: 14 actuators match, STAND keyframe = HOME, demo-gain stand holds and survives a 0.15 m/s push; trunk z 0.116 m, mass 0.737 kg |
| 3. MJCF -> USD (Isaac Sim 6.1) | written, **unrun** | `scripts/import_mjcf.py` + `logs/import_report.json` |
| 4. Stand in PhysX vs MuJoCo | written, **unrun** | `scripts/run_sim.py --headless` (within 1 cm of MuJoCo) |
| 5. ROS 2 bridge | written, **unrun** | `common/isaac_ros2.py`, `run_sim.py --ros2` |
| 6a. Pollen walking reward/commands/curricula/obs (port) | **done** (CPU tests) | `src/microduck/velocity_task.py`, `tests/test_velocity_task.py` |
| 6b. PPO with asymmetric critic + adaptive KL | **done** (CPU tests) | `common/locorl`, `tests/test_train_asym.py` |
| 6c. Isaac Lab env + training run | written, **unrun** | `../common/run_training.sh microduck` (preflight, quick run, 3000 iters, eval, export) |

## Servo gains (important)
Upstream trains with a BAM XL330 actuator model. As a linear PD it is kp ~0.55 N*m/rad, kd ~0.054 (back-EMF), torque cap
0.96 N*m (plastic gear) or ~0.35 N*m (metal-gear joints: hip pitch, knee, neck pitch; 1 A current limit). With these REAL
gains the robot **cannot hold a stand without a policy** (MuJoCo: falls in 0.8 s); upstream's policy balances it.
`--gains demo` (kp 2.0) stands on its own and is for the import check and ROS 2 demos only. Derivation: `src/microduck/model.py`.

## Layout
- `src/microduck/model.py`: upstream pin, joint names, HOME pose, gain sets (no simulator imports).
- `scripts/`: `fetch_model.py`, `check_model.py` (MuJoCo), `import_mjcf.py`, `run_sim.py`.
- `prepare.sh`: all of the above in order. `../common/isaac_ros2.py`: shared ROS 2 graphs.

## Language-commanded VLA (unrun in Isaac)
SmolVLA reads camera + state + a typed instruction and outputs a velocity command for the existing walking policy. See [VLA.md](VLA.md);
code in `../common/vla_cmd` and `scripts/vla_*.py`. CPU-tested on a mock only. Try the mock: `python scripts/vla_evaluate.py --backend kin --policy scripted --episodes 20`.
