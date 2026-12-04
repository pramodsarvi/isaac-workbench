# How 04_navbot_en01 works

**NavBot-EN01** (fuwei007/Navbot-EN01) is a 0.35 kg wheel-legged robot: two legs with a wheel at the end of each, so
it balances like a Segway while its legs set its height. Each leg is a real **four-bar linkage** driven by one servo.
The project rebuilds the robot from its CAD, imports it with the linkage closed, and trains a balance-and-drive policy.

```
upstream CAD (STEP) ──► build_model.py ──► URDF + meshes + measured pivots ──► check_model.py (loop closes < 1 µm)
        │
        └──► import_urdf.py: USD + the extra loop joint ──► leg sweep in PhysX matches the kinematics (~1°)   [done]
                                                                 │
                         Isaac Lab v3 env: wheel torques ◄── policy ◄── PPO + terrain curriculum                [done]
                                                                 │
                                       plain Isaac Sim + ROS 2 /cmd_vel                                        [unrun]
```

## 1. From CAD to a simulated robot
- `scripts/build_model.py` downloads the upstream CAD, measures the linkage pivots, and writes `assets/model/`
  (URDF, meshes, `model_info.json`). The upstream repo has no license, so these files are generated locally and
  never committed. Masses come from CAD volumes × assumed densities (total 0.35 kg).
- `src/navbot_en01/kinematics.py` models one leg: hip angle → linkage closure → calf angle → wheel position.
  Usable hip range −43…+12°, leg length 22–95 mm; `ik_leg_length()` inverts it.
- A URDF can't hold a closed loop, so it stores the leg as a tree, and `scripts/import_urdf.py` adds the missing
  rod–calf joint in USD and checks both attachment points coincide (0.0000 mm).
- `./run.sh --headless` sweeps the legs in PhysX: the simulated knee follows `kinematics.py` within about 1°.

## 2. Balancing: two approaches
- **Classical** (`scripts/drive_pd.py`, experimental): wheel torque from pitch, pitch rate and speed error. A grid
  search found gains that keep it from falling (~6° lean, drifting 0.2–2.5 m in 6 s), but not a clean stand.
- **Reinforcement learning** (the working path), Isaac Lab v3:
  - **Policy output:** the two wheel torques, 50 times a second.
  - **Commands:** forward speed, turn rate and leg length. Leg length isn't learned: the environment converts it
    to a hip angle through the real linkage tables, so the policy balances at any height from 45 to 85 mm.
  - **Observation (18 numbers):** body velocities, gravity direction, command, wheel speeds, hip error, last action.
  - **Reward:** track speed and turn rate, stay upright; small penalties for action, torque and sideways slip.
    Episodes end at 35° tilt (the real firmware's limit).
  - **Terrain curriculum** (`common/locorl/terrain.py`): flat, rough, slopes and stairs at millimetre scale.
    A robot that travels far enough while surviving moves to harder rows.
  - **Commands:** `scripts/train_v3.py`, `smoke_v3.py`, `play_v3.py` (env `src/navbot_en01/lab_env_v3.py`).

## 3. Results
- 2500 iterations × 4096 robots, two settings run in parallel (~110 min each). Evaluated over 7 commands
  (256 robots × 1000 steps each):
  - **terrain2_a (chosen):** 29 falls on terrain, 0 on flat ground.
  - terrain2_b: 42 / 1, and it collapsed late in training.
  - Earlier runs: terrain_v3 107 / 82; balance_v3 (flat only) 297 / 105.
- Most falls are at 0.4 m/s with 85 mm legs on the hardest terrain.
- terrain2_a is in `policies/policy.pt`, exported to `policies/export/policy_v3.*`.

## Status
| Step | State |
|---|---|
| CAD → URDF, linkage checks | done |
| USD import with closed loop, leg sweep | done, verified in PhysX |
| RL balance + drive on terrain (Isaac Lab v3) | done: terrain2_a selected |
| Domain randomisation and pushes in the v3 env | not ported yet |
| ROS 2 runner | written, not run |

## Open questions
The knee sits ~6.5° off the linkage table and the robot leans ~7°, both unexplained. Masses and motor limits are
estimates: weigh a real robot and measure the servos before trusting the policy on hardware.

Files: `src/navbot_en01/{kinematics,lab_env_v3,tables}.py`, `scripts/`, `README.md`, `HANDOFF.md`, `HISTORY.md`.

## Language control with a VLA (added 2026-12-04, unrun in Isaac)
A typed instruction ("walk forward", "turn left", "go to the red ball") plus the front camera and a 12-number state go to SmolVLA,
which outputs a body velocity command every 0.1 s. The walking policy trained above follows that command exactly as it did in
training; the VLA never touches joints. Demonstrations come from a scripted command generator that knows the true ball positions;
evaluation scores 100 fresh scenes (success rate with 95% interval) against a scripted upper bound and a stand-still floor.
Details and status: `VLA.md`. Only the plumbing is tested (on a CPU mock); no model has been trained or evaluated.
