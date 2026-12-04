# How 03_open_duck_mini_v2 works

The community **Open Duck Mini v2** (apirrone/Open_Duck_Mini, Apache-2.0): a 16-joint bipedal "duck" with head and
antennas. The project brings it into Isaac Sim, makes it perform scripted tricks, and sets up reinforcement learning
so it can learn to walk on velocity commands.

```
URDF + meshes ──► import_urdf.py ──► USD robot ──► scripted tricks (numpy joint targets) ──► PhysX  [done]
                                          │
                                          └──► Isaac Lab env (2048 robots in parallel) ──► PPO ──► walking policy  [unrun]
                                                                                              │
                                                    plain Isaac Sim + ROS 2 /cmd_vel ◄────────┘
```

## 1. Import
- `assets/urdf/` holds the upstream URDF (mesh paths rewritten) and STL meshes.
- `python scripts/import_urdf.py` converts it to `assets/usd/open_duck_mini/robot/robot.usda`. It selects the PhysX
  variant and clears old output first: Isaac Sim 6.1's importer otherwise produces a robot with no physics and never
  overwrites a previous import.

## 2. Tricks (no learning)
- `src/open_duck_mini/tricks.py` computes joint targets in plain numpy: head nod, head shake, head tilt, antenna
  wave, curious look, squat, happy wiggle, chained as a 35 s `show`.
- The standing pose and servo gains (kp 6, kd 0.2, torque cap 3.5 N·m) were first checked in MuJoCo, then confirmed
  in PhysX: the whole show ran without a fall (`python scripts/run_tricks.py --headless --trick show`).
- `scripts/record_demo.py` renders a video (`docs/demos/demo_show.mp4` at the repo root).

## 3. Learning to walk (reinforcement learning)
- **Environment:** `src/open_duck_mini/lab_env.py`, an Isaac Lab `DirectRLEnv` running thousands of ducks at once.
  The policy controls the 10 leg joints; head and antennas are held.
- **Observation (42 numbers):** body velocity and orientation, joint positions/velocities, the velocity command and
  the last action. **Command:** forward/sideways speed and turn rate.
- **Reward:** track the commanded velocity, stay upright at the right height; penalties for bouncing, jerky actions,
  torque and hip drift. Terrain, domain randomisation and pushes are available for robustness.
- **Training:** one command from `nvidia_isaac_ros/`: `common/run_training.sh duck --quick` (checks + a 50-iteration
  trial), then `common/run_training.sh duck` for the full run. It runs in the background, resumes after crashes and
  exports the policy (see `../TRAINING_PLAN.md`).
- **Check:** `python scripts/play.py --headless --cmd 0.15 0 0 --export` reports speed and falls and writes
  TorchScript/ONNX.

## 4. Run the trained policy with ROS 2
- `python scripts/run_policy.py --ros2` runs the policy in plain Isaac Sim (no Isaac Lab), takes `/cmd_vel` and
  publishes `/joint_states` and `/tf`.

## Status
| Step | State |
|---|---|
| URDF → USD | done |
| Trick show in PhysX | done, 35 s without a fall |
| Walking RL (Isaac Lab) | written, **not run**; Isaac Lab API calls may need fixes at the preflight step |
| ROS 2 runner | written, not run |

Files: `src/open_duck_mini/{tricks,lab_env,ppo}.py`, `scripts/`, `README.md`, `HANDOFF.md`, `../TRAINING_PLAN.md`.

## Language control with a VLA (added 2026-12-04, unrun in Isaac)
A typed instruction ("walk forward", "turn left", "go to the red ball") plus the front camera and a 12-number state go to SmolVLA,
which outputs a body velocity command every 0.1 s. The walking policy trained above follows that command exactly as it did in
training; the VLA never touches joints. Demonstrations come from a scripted command generator that knows the true ball positions;
evaluation scores 100 fresh scenes (success rate with 95% interval) against a scripted upper bound and a stand-still floor.
Details and status: `VLA.md`. Only the plumbing is tested (on a CPU mock); no model has been trained or evaluated.
