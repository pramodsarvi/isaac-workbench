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
                            VLA task (see "Language-conditioned VLA"): contract, task, planner, expert, rollout, dataset, evalkit,
                            policy_http, policy_server, fake_sim (CPU) and sim_env (Isaac Sim)
scripts/                    train_ppo.py, evaluate.py, run_sim.py; VLA: vla_collect.py, vla_evaluate.py, vla_run.py
tools/ tests/               to_lerobot.py, check_vla_env.py; CPU tests (29)
train.sh eval.sh            SmolVLA fine-tune / evaluate (VLA)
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

## Language-conditioned VLA: "go to the red box" (SmolVLA via LeRobot)
> **Status: written and CPU-tested on a Mac (29 tests). Nothing here has run in Isaac Sim, and no model has been trained or
> evaluated.** Every number in the results table below is "not run".

The PPO policy above takes a goal point. This adds a vision-language-action policy that takes **a camera image and an
instruction** ("go to the red box", "drive to the green box", ...) and outputs a **velocity command**, pattern copied from
`../07_so101_vla` (arm) and `../02_roarm_m2s_pick`.

```
house (3 rooms, fixed per process: --world) + 3 coloured pillars + Jetbot with a front camera
   │  scripted expert: spin until the pillar is in view, then A* on the true layout + heading controller (privileged; optional: PPO
   │  tracking the planner's waypoints)
   ▼
scripts/vla_collect.py  -> data/raw/<run>/ep_*.npz   (resumable; only successful episodes; ends with 0.5 s of stop)
tools/to_lerobot.py     -> LeRobot dataset (camera1 + state[20] + action[2] + instruction)
train.sh                -> SmolVLA fine-tune (lerobot/smolvla_base weights)
eval.sh                 -> policy_server.py (HTTP) <-> scripts/vla_evaluate.py in Isaac Sim: success rate + Wilson 95% CI
```

**Contract** (`src/jetbot_nav/contract.py`): 10 Hz; image 256x256 -> LeRobot key `observation.images.camera1`; state (20) = 18 lidar
bins (the PPO's 36 bins min-pooled in pairs, range/2.5 m) + measured v, w; action (2) = v (m/s), w (rad/s) in physical units
(limits copied from `nav_env.py`, checked by a test). State/action are padded to 32 inside SmolVLA, so 20 and 2 fit.
**Lidar caveat:** the state's lidar bins come from an analytic raycast of the true geometry (the raycaster the PPO was trained
with), not from the RTX sensor; wiring in the sensor writer from `run_sim.py` is future work.

**Task and success** (`src/jetbot_nav/task.py`): three 0.4 m pillars (red/green/blue) at random free spots, random start pose, the
instruction names one. Success = robot centre within 0.55 m of that pillar. Failure = reaching another pillar first
(`wrong_box`), touching a wall/furniture/pillar (`collision`), or 90 s (`timeout`). Layouts are rejection-sampled so the expert
has a path to every colour. Four training phrasings; two held-out phrasings for the generalisation split.
Furniture is fixed per Isaac process (`--world` = house seed); collect with several worlds, evaluate on an unseen one (100).

**Expert behaviour and what the policy can and cannot learn.** The camera is the policy's only view of the target, but the expert knows
where it is. So the expert first *spins left in place until the pillar is in view* (`task.visible`: inside the 90 deg view and no
wall/furniture/other pillar on the line to it), up to one full turn, and only then plans and drives; demos therefore do not steer towards
pillars the camera cannot see, as long as one can be found by turning. Measured on 150 CPU layouts: the target is visible at the start
pose in 6% and **hidden from the start position at every heading in 63%** (it is in another room). In those cases the expert follows the
planner blind after one turn, and those actions cannot be inferred from the image: expect the VLA to fail many cross-room episodes (the
PPO's timeouts were the same problem). SmolVLA also has no memory beyond its 50-step chunk. Possible fixes (not done): collect/evaluate
only same-room layouts, or add a map/waypoint input.

**Seeds:** collection attempt k of run seed S (< 1000) uses RNG stream `[0, S, k]`; evaluation seed s (>= 1000) uses `[1, s]`. The
streams are disjoint, `to_lerobot` refuses non-training episodes, and `vla_collect.py` refuses seeds >= 1000.

**Run (GPU box; none of this has been run)**
```bash
source ../../env.sh
python -m pytest tests                                     # CPU tests; also fine on a Mac (pip install -r requirements-test.txt)
../07_so101_vla/tools/setup_vla_venv.sh                    # once: ../../.venv-vla (LeRobot 0.7.0 + SmolVLA), shared with 07
./run.sh tools/check_vla_env.py --headless                 # 1. logs/check_vla_*.png: camera facing forward? expert episode ok?
./run.sh scripts/vla_run.py --policy expert                #    GUI: watch the expert
./run.sh scripts/vla_evaluate.py --headless --policy expert --name expert      # 2. upper bound; need > 90% before collecting
./run.sh scripts/vla_collect.py --headless --episodes 300 --seed 0 --world 0 --out data/raw/run0   # 3. resumable
./run.sh scripts/vla_collect.py --headless --episodes 300 --seed 1 --world 1 --out data/raw/run1
LD_LIBRARY_PATH=$CONDA_PREFIX/lib ../../.venv-vla/bin/python tools/to_lerobot.py --raw data/raw
./train.sh start; ./train.sh status                        # 4. SmolVLA fine-tune (background; ./train.sh resume)
CKPT=outputs/smolvla_goto/checkpoints/last/pretrained_model NAME=smolvla_ft ./eval.sh --episodes 100          # 5.
CKPT=... NAME=smolvla_ft_heldout ./eval.sh --phrasing heldout     # unseen phrasing
CKPT=... NAME=smolvla_ft_newhouse ./eval.sh --world 100           # unseen furniture layout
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
| SmolVLA fine-tuned | same | unseen house (world 100) | not run |
| PPO (existing, point goals) | RL in 2D copy | 2D sim, random goals | 86.2% (README above; a different task) |

**One-off checks beyond pytest** (Mac, LeRobot 0.7.0 on CPU, fake-sim demos, not repeatable from the test suite): `tools/to_lerobot.py`
built a real `LeRobotDataset` (2 episodes) that reloads with `observation.state` (20,), `action` (2,), camera1 (3,256,256) and the
instruction; `lerobot-train` with the exact `train.sh` policy arguments ran 2 steps (batch 2, loss 2.65) and saved a checkpoint; and
`policy_server.py` loaded that checkpoint and answered `/act` through `PolicyClient`. This shows the plumbing accepts our shapes. It says
nothing about learning, GPU behaviour, or Isaac Sim.

What the CPU tests cover (`tests/`, 29): contract and limits, layout sampler, judge, analytic lidar, A* planner, expert success in a
kinematic fake sim, PPO-waypoint adapter (stub network), resumable collection, LeRobot-export round trip (with a recording
sink; the real `LeRobotDataset` was exercised once by hand, see above), HTTP protocol with a fake image-servoing policy, instruction conditioning, the evaluation
loop and Wilson interval. What they do not cover: anything in `sim_env.py`, `policy_server.py`, `to_lerobot.py`'s LeRobot calls, `train.sh`.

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
