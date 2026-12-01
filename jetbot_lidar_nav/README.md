# Jetbot + RTX LiDAR house navigation (Isaac Sim 6.1, RL)

A Jetbot with a 2D RTX LiDAR drives to goals in a procedural 3-room house using a PPO policy trained in a fast
2D copy of the house. The viewport shows LiDAR hits and a live occupancy map.

## Layout
```
assets/
  robots/jetbot/            Jetbot USD + payloads (bundled copy, no Nucleus needed)
  sensors/Example_Rotary_2D.usda   RTX 2D LiDAR
  scenes/jetbot_house_nav.usda     <- open this in Isaac Sim: house + Jetbot + LiDAR, whole-house camera
  scenes/house_seed0.usda          house only (regenerated per --seed)
src/jetbot_nav/             house_layout.py (shared geometry), house_builder.py (USD), nav_env.py, ppo.py
scripts/                    train_ppo.py, evaluate.py, run_sim.py
policies/                   policy.pt (best, used by default), policy_last.pt, train_state.pt (resume)
policies/export/            policy.ts.pt (TorchScript) + policy_spec.json (input/output layout and scaling)
logs/train.log              training log
run.sh                      launcher for the Isaac Sim demo
```

## View the scene only
Isaac Sim: File > Open > `assets/scenes/jetbot_house_nav.usda`. It opens with the whole house in view.
(Press Play to drop the robot; it has no controller in this mode.)

## Run the demo (trained policy, LiDAR points + map window)
```bash
./run.sh --policy policies/policy.pt            # GUI (VirtualGL on the VNC desktop :1)
./run.sh --policy policies/policy.pt --headless --steps 3000
./run.sh                                        # rule-based avoider, no policy
```
Flags: `--seed N` (furniture layout), `--steps N`, `--max-goals N`, `--selfcheck` (compare LiDAR vs ground truth).
`run.sh` assumes conda env `env_isaacsim`; override with `ISAAC_CONDA_ENV`.

## Reproduce training (about 25 min on an RTX 5090)
```bash
python scripts/train_ppo.py --iters 800 --seed 0      # writes policies/policy.pt (best smoothed success)
python scripts/evaluate.py --policy policies/policy.pt --episodes 4096
```
Resume later (full state: weights, critic, optimizer, iteration, best score; saved every 25 iterations and at the end
to `policies/train_state.pt`). `--iters` is then the number of MORE iterations:
```bash
python scripts/train_ppo.py --resume --iters 400
```
Run with the Isaac Sim env's python (needs torch + CUDA). No Isaac Sim is needed for training.

## Export the model for use elsewhere
```bash
python scripts/export_policy.py     # -> policies/export/policy.ts.pt, policy_spec.json (+ policy.onnx if `pip install onnx onnxscript`)
```

## Results (4096 fresh random layouts/starts/goals, 2D sim)
success 86.2%, collision 1.8%, timeout 11.9% (timeouts are mostly goals in another room: the policy is purely reactive).
Not yet measured end-to-end in Isaac Sim physics beyond the visual demo.

## How it works
- Obs (41): 36 LiDAR range bins (10 deg, capped 2.5 m), goal distance and bearing, previous v and w. Action: wheel v, w.
- Reward: progress to goal, +10 goal, -10 collision, small penalties for time, spinning, and getting close to walls.
  Furniture, start and goal are re-randomised every episode.
- The LiDAR near range is lowered from 1.0 m to 0.05 m (`omni:sensor:Core:nearRangeM`); beyond ~2.5 m the tilted
  beam hits the floor, so ranges are capped at 2.5 m. `--selfcheck` shows bins match ground truth to ~1-2 cm.
- The map is built from LiDAR scans using the simulator's ground-truth pose (mapping, not full SLAM).

## Gotchas
- GMO LiDAR data is spherical: x = azimuth (deg), y = elevation, z = range. A scan returns ~430k points; the script subsamples.
- `LidarSensor(writers=["draw-point-cloud"])` is unsupported in 6.1; hits are drawn as a USD Points prim instead.
- `pkill -f jetbot` can kill your own shell; use `pkill -f "[p]ython scripts/run_sim"`.
