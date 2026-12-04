# How 01_jetbot_lidar_nav works

A small two-wheeled Jetbot with a 2D LiDAR drives to goals inside a randomly furnished three-room house. A neural
network (trained with reinforcement learning) turns each LiDAR scan plus the goal direction into wheel speeds.

```
house layout (random furniture, start, goal)
        │
        ├──► fast 2D copy of the house ──► PPO training (no Isaac Sim, ~25 min) ──► policies/policy.pt
        │                                                                              │
        └──► USD house in Isaac Sim ──► RTX LiDAR scan ──► 36 range bins ─┐            │
                                                     goal dist/bearing ───┼──► policy ─┘──► wheel v, w ──► Jetbot
                                                     previous v, w ───────┘
```

## 1. Build the world
- `src/jetbot_nav/house_layout.py` describes the house once (rooms, doors, furniture rules) as plain geometry.
- Two things are built from that one description, so they always match:
  - `house_builder.py` writes the USD scene Isaac Sim opens (`assets/scenes/`).
  - `nav_env.py` is a fast 2D copy of the same house, used only for training.
- The Jetbot and an RTX 2D LiDAR are bundled under `assets/` (no Nucleus server needed).

## 2. Train the policy (in the fast 2D copy)
- Command: `python scripts/train_ppo.py --iters 800 --seed 0` (about 25 min on one GPU; Isaac Sim not needed).
- **Observation (41 numbers):** 36 LiDAR ranges (one per 10°, capped at 2.5 m), distance and bearing to the goal,
  and the previous wheel command.
- **Action:** forward speed `v` and turn rate `w`.
- **Reward:** progress toward the goal, +10 on arrival, −10 on collision, small penalties for time, spinning and
  getting close to walls. Furniture, start and goal change every episode, so the policy can't memorise a map.
- **Algorithm:** PPO (`src/jetbot_nav/ppo.py`). The best checkpoint by smoothed success is saved to
  `policies/policy.pt`; full training state goes to `train_state.pt`, so `--resume` continues a run.

## 3. Evaluate
- `python scripts/evaluate.py --policy policies/policy.pt --episodes 4096` runs fresh random houses in the 2D copy.
- Result: **86.2% success, 1.8% collision, 11.9% timeout**. Most timeouts are goals in another room: the policy only
  reacts to what it sees now and has no memory or map.

## 4. Run it in Isaac Sim
- `./run.sh --policy policies/policy.pt` loads the house, spawns the Jetbot and reads the real RTX LiDAR every step.
- The raw scan (~430k points, spherical: azimuth, elevation, range) is reduced to the same 36 bins the policy was
  trained on. The LiDAR's near range is lowered to 5 cm, and ranges beyond 2.5 m are dropped because the tilted beam
  hits the floor there. `--selfcheck` compares the bins with ground truth (they agree to about 1–2 cm).
- The viewport shows the LiDAR hits and a live occupancy map built from the scans and the simulator's true pose
  (this is mapping, not SLAM).

## 5. Export
- `python scripts/export_policy.py` writes `policies/export/policy.ts.pt` (TorchScript) and `policy_spec.json`
  (input/output layout and scaling), so the policy can run outside this repo.

## Status
| Step | State |
|---|---|
| House, scene, LiDAR, demo | done |
| Trained policy | done (86.2% success in the 2D copy) |
| Success measured inside Isaac Sim physics | not measured; only the visual demo |
| Re-run on the current GPU machine | not yet |

## Next
1. Measure success end-to-end in Isaac Sim, not just in the 2D copy.
2. Fix the cross-room timeouts: add memory (a recurrent policy) or a planner that hands the policy waypoints.

Files: `src/jetbot_nav/`, `scripts/{train_ppo,evaluate,run_sim,export_policy}.py`, `README.md`, `HANDOFF.md`.

## 6. Teaching a language model to drive it ("go to the red box"), written 2026-12-04, not yet run
The PPO policy needs a goal *point*. A vision-language-action model (SmolVLA, 0.45B parameters, via LeRobot) is instead given a
camera image and a sentence and outputs the wheel command directly. Same recipe as the SO-101 arm project:
```
house + 3 coloured pillars ─► scripted expert (knows the true map: A* path + steering) ─► demos: camera, lidar bins, command, sentence
        ─► LeRobot dataset ─► fine-tune SmolVLA ─► policy server ◄─► Isaac Sim evaluation (seeds 1000+, success rate + 95% CI)
```
- **Task and scoring** (`task.py`): three pillars (red/green/blue), one is named. Success: the robot centre ends within 0.55 m of it.
  Failures: another pillar reached first, touching anything, or 90 s. The same scoring code runs in the Isaac env and in the
  CPU stand-in, so the tests check the real rules.
- **Expert** (`planner.py`, `expert.py`): first it turns on the spot until the named pillar is in the camera's view (so the demos do
  not point at things the camera cannot see), then grid A* on the true layout and a controller that follows the planned line (slower
  near corners and the target). Layouts the expert cannot solve are never generated. It replans every 2 s. Weak spot: in 63% of
  layouts the pillar is in another room, so even after turning it is hidden and the following actions cannot be read off the image.
- **Demos** (`vla_collect.py`): only successful episodes, each ending with 0.5 s of "stop"; rerunning the command resumes.
  Training layouts and evaluation layouts come from separate random streams, so they can never coincide.
- **Model I/O** (`contract.py`): 256x256 camera image + 20 numbers (18 lidar bins, speed, turn rate) + the sentence in; speed and
  turn rate out, 10 times a second. The model predicts 50 steps ahead; we run the first 10, then look again.
- **Evaluation** (`vla_evaluate.py`, `evalkit.py`): 100 fixed layouts, success rate with a Wilson 95% interval and a breakdown of how
  the failures happened; splits for rephrased instructions and an unseen furniture layout; the scripted expert is the upper bound.
- **What is checked on a laptop** (29 CPU tests): rules, planner, expert in a simplified simulator, resumable collection, dataset
  export (with a stand-in for LeRobot), the HTTP protocol with a fake policy that reads the image and the sentence.

## Status of the VLA part
| Step | State |
|---|---|
| Contract, task rules, planner, expert, collection loop, export, protocol, evaluation | written, CPU-tested (29/29) |
| Isaac Sim environment (pillars, camera, wheel drive), `eval.sh` | written, **not run** |
| LeRobot conversion, `train.sh` arguments, policy server | written; plumbing checked once on a Mac with fake data (2 CPU training steps), **not run on the GPU** |
| Any trained model or success rate | none |
