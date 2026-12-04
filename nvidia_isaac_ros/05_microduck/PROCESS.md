# How 05_microduck works

**Microduck** is Pollen Robotics' (Hugging Face) ~0.74 kg, ~25 cm biped with 14 small servos (10 in the legs, 4 in
the neck and head). It's a different robot from the community Open Duck Mini in project 03. The project imports it
from Pollen's own simulation model, checks it against MuJoCo, connects it to ROS 2, and ports Pollen's walking
reward to Isaac Lab for reinforcement learning.

```
pollen-robotics/microduck_rl (pinned commit) ──► fetch MJCF + meshes ──► MuJoCo reference check   [done, CPU]
        │
        ├──► import_mjcf.py ──► USD ──► stand check: PhysX within 1 cm of MuJoCo                  [written, unrun]
        ├──► shared ROS 2 bridge: /joint_states /tf /odom /imu, in: /joint_command /cmd_vel       [written, unrun]
        └──► Pollen's walking reward (ported) ──► Isaac Lab env ──► PPO (asymmetric critic) ──► walking policy
                    [reward + PPO CPU-tested]                [env + training written, unrun]
```

## 1. Get the model
- `scripts/fetch_model.py` downloads the MJCF (MuJoCo's format) and meshes from `pollen-robotics/microduck_rl` at a
  pinned commit. The meshes are CC BY-NC-SA (non-commercial), so they're fetched at build time and never committed;
  the converted USD is also git-ignored.
- `src/microduck/model.py` holds the pin, joint names, the standing (HOME) pose and the servo gain sets.

## 2. Check it in MuJoCo first
- `scripts/check_model.py` loads the model in MuJoCo: all 14 actuators match, the stand pose equals HOME, the robot
  stands with demo gains and survives a 0.15 m/s push (mass 0.737 kg, trunk at 0.116 m).
- This gives a reference: Isaac Sim's version must behave the same.

## 3. Servo gains matter
- Pollen trains with a detailed model of the XL330 servo. As a simple spring-damper it's kp ≈ 0.55 N·m/rad,
  kd ≈ 0.054, torque cap 0.96 N·m (≈0.35 N·m on the metal-gear joints).
- With these **real** gains the robot can't stand without a policy (it falls in 0.8 s in MuJoCo); Pollen's policy
  does the balancing. `--gains demo` (kp 2.0) stands on its own and is only for import checks and ROS 2 demos.

## 4. Import and stand in Isaac Sim
- `./prepare.sh` runs everything in order: fetch → MuJoCo check → `scripts/import_mjcf.py` (Isaac Sim 6.1's MJCF
  importer, API checked against the Isaac Sim source) → a 10 s stand check that must match MuJoCo within 1 cm.
- `logs/import_report.json` records which importer API worked, the joints found and the mass.

## 5. ROS 2
- `./run.sh --ros2` builds the shared bridge (`../common/isaac_ros2.py`): `/clock`, `/joint_states`, `/tf`,
  `/odom`, `/imu` out; `/joint_command` and `/cmd_vel` in. Each interface is built separately, so one failure doesn't
  take the rest down.

## 6. Learning to walk
- `src/microduck/velocity_task.py` ports Pollen's velocity task (reward terms, commands, curricula, observations)
  from their mjlab code to PyTorch, with CPU tests (`tests/test_velocity_task.py`).
- PPO with an **asymmetric critic** (the critic sees privileged information the policy doesn't) and adaptive
  learning rate, in `../common/locorl` (CPU-tested).
- `src/microduck/lab_env.py`: the Isaac Lab environment with action delay, domain randomisation and curricula.
  `src/microduck/rough_hard.py` adds a harder terrain set (stairs up/down, slopes, bumps, waves).
- One command: `../common/run_training.sh microduck` → prepare, preflight (with fallbacks if contacts, terrain or
  randomisation fail to build), a quick run, the full 3000 iterations, evaluation at 5 commands, export.
- Watch `track_lin` / `track_ang` in the log: they should rise toward 1.

## Status
| Step | State |
|---|---|
| Fetch + MuJoCo reference | done (CPU) |
| MJCF → USD, stand check | written, **not run** |
| ROS 2 bridge | written, not run |
| Walking reward + PPO | done, CPU-tested |
| Isaac Lab env + training | written, **not run** |

Files: `src/microduck/`, `scripts/`, `prepare.sh`, `README.md`, `HANDOFF.md`, `../common/`.

## Language control with a VLA (added 2026-12-04, unrun in Isaac)
A typed instruction ("walk forward", "turn left", "go to the red ball") plus the front camera and a 12-number state go to SmolVLA,
which outputs a body velocity command every 0.1 s. The walking policy trained above follows that command exactly as it did in
training; the VLA never touches joints. Demonstrations come from a scripted command generator that knows the true ball positions;
evaluation scores 100 fresh scenes (success rate with 95% interval) against a scripted upper bound and a stand-still floor.
Details and status: `VLA.md`. Only the plumbing is tested (on a CPU mock); no model has been trained or evaluated.
