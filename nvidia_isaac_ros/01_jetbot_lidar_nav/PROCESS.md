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
