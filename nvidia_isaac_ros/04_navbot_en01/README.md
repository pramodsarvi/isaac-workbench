# navbot_en01

NavBot-EN01 (github.com/fuwei007/Navbot-EN01): a 0.35 kg wheel-legged biped. Each leg is a **real four-bar linkage**
driven by one servo; the wheel rides on the calf. This project rebuilds the robot from the upstream CAD, imports it
into Isaac Sim with the loop closed, and trains a balance + velocity policy (Isaac Sim 6.1).
Built on a Mac with no GPU: CAD, kinematics and URDF are verified on CPU; every Isaac Sim step is **not yet run**.

## Quick start (GPU box)
```bash
source ../../env.sh && ../../setup.sh              # workbench env
pip install cadquery-ocp                      # for build_model.py only
python scripts/build_model.py                 # clones upstream, writes assets/model/{urdf,meshes,model_info.json}
python scripts/check_model.py                 # CPU: loop closes to < 1 um over the whole hip range
python scripts/import_urdf.py                 # URDF -> USD, adds loop-closure joints + drives (watch "OK" lines)
./run.sh                                      # sweep the legs: verifies the linkage moves in the sim (GUI or --headless)
./setup_lab.sh && ./train.sh                  # Isaac Lab + headless PPO (--envs/--iters/--resume)
python scripts/play.py --headless --cmd 0.2 0 0.065 --export
python scripts/run_policy.py --ros2           # plain Isaac Sim, /cmd_vel in, /joint_states + /tf out
```

## Roaming demo: balance, drive, avoid obstacles (works now, no Isaac Lab)
```bash
source ../../env.sh
DISPLAY=:1 vglrun -d egl0 python scripts/roam.py               # GUI on the VNC desktop (web port 6901)
python scripts/roam.py --headless --seconds 120 --test          # scripted leg-height changes + pushes; prints RESULT
```
Self-balancing (classical PD on wheel torque), waypoint roaming through an arena with box obstacles, obstacle avoidance from
31 PhysX raycasts (drawn in the GUI: green free, red hit), leg height 45-85 mm, push recovery.
Keys: TAB auto/manual, WASD/arrows drive (the sensor still stops forward motion into obstacles), R/F legs up/down, P push, SPACE stop.

## How the four-bar is modelled
`src/navbot_en01/kinematics.py` holds the pivot positions measured from the STEP file (servo S, knee K, rod pivots P and B,
wheel axle W; lengths: thigh 52.0, coupler 12.1, rod 52.1 mm). Hip angle -> loop closure -> calf angle -> wheel position.
Feasible hip range -43..+12 deg (transmission angle >= 25 deg), leg length 22..95 mm; `ik_leg_length()` inverts it.
URDF cannot hold loops, so it has the tree hip -> thigh -> knee -> calf -> wheel and base -> rod; `import_urdf.py` adds
the loop joint rod<->calf at P (`excludeFromArticulation`) and verifies both attachment points coincide in the USD.
`check_model.py` re-derives the loop closure from the URDF's own joint origins (error ~0.002 um).

## RL task (`lab_env.py`, `ppo.py`)
Policy outputs the two wheel torques (50 Hz). Leg length is a *command*: the env converts it to a hip target through the
real kinematics tables, so the policy balances at any height 45-85 mm. Commands: forward speed, yaw rate, leg length.
Obs (18): body lin/ang vel, gravity, command, wheel vel, hip error, last action. Terminates at 35 deg tilt (the firmware's
`uncontrollable_angle`). Reward: velocity/yaw tracking, upright, small action/torque/sideslip penalties.

## Licensing
The upstream repo has no license, so its CAD and meshes are NOT committed here; `build_model.py` downloads them and
derives `assets/model/` locally (git-ignored). Only our own code and measured dimensions are in the repo.

## Assumptions to replace with measurements
Masses come from CAD volumes x guessed densities (total 0.35 kg: weigh the real robot, edit `DENSITY` in build_model.py);
hip servo 0.45 N*m / kp 3 / kd 0.05 and wheel motor 0.1 N*m are guesses; passive joints have tiny damping and no friction;
only the wheels and a body box collide. +X is taken as forward (knees forward): flip if the real robot differs.

## Stages
- [x] 1. CAD -> URDF/meshes, four-bar kinematics, CPU checks (done on Mac)
- [ ] 2. USD import with closed loop opens and the sweep (`./run.sh`) matches `kinematics.py` (GPU)
- [x] 3a. Balances, drives, roams and avoids obstacles with a classical PD + raycast planner (`scripts/roam.py`, 2026-12-05)
- [ ] 3b. PPO training converges (GPU)
- [ ] 4. Policy in plain Isaac Sim + ROS 2 `/cmd_vel`

## Language-commanded VLA (unrun in Isaac)
SmolVLA reads camera + state + a typed instruction and outputs a velocity command for the existing walking policy. See [VLA.md](VLA.md);
code in `../common/vla_cmd` and `scripts/vla_*.py`. CPU-tested on a mock only. Try the mock: `python scripts/vla_evaluate.py --backend kin --policy scripted --episodes 20`.
