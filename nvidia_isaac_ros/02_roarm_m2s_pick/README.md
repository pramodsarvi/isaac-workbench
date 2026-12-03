# roarm_m2s_pick

Waveshare **RoArm-M2-S** (4-DOF desktop arm) with a **wrist camera** doing vision-guided pick-and-place of cubes in
Isaac Sim 6.1. Simulation only.

**Resuming work? Read [HANDOFF.md](HANDOFF.md) first** (status, next steps, environments, gotchas).

![demo](logs/demo.gif)

## Run
```bash
source ../../env.sh
./run.sh                          # GUI (VirtualGL on VNC :1)
./run.sh --headless --record      # writes logs/demo.gif, logs/wrist_view*.png (detections)
./run.sh --headless --seed 3      # other random cube layout
```
`ROARM_DEBUG=1` prints the simulated vs. kinematic camera pose at every capture.

## Language-driven pick-and-place with a local VLM (Qwen2.5-VL-3B, no training)
![vlm demo](logs/vlm_demo.gif)

```bash
./run_vlm.sh                                          # GUI, demo instructions (starts the VLM server)
./run_vlm.sh --headless --record                      # logs/vlm_demo.gif + logs/vlm_ground_*.png
./run_vlm.sh -i "stack the red cube on the blue cube" -i "put the green cube in the tray"
```
1. The arm surveys the table with the wrist camera.
2. **Qwen2.5-VL-3B-Instruct** (local, `src/roarm/vlm_server.py`) reads the instruction + image and returns boxes for
   the object to pick and the place target (tray or another object).
3. The box is only a hint: depth + camera model give the 3D top face (grown over the whole face), then a **second look**
   aims the camera straight at the object and re-measures it (fixes occlusion by the claw: 12 mm -> 4 mm).
4. The scripted controller grasps at the measured height and releases in the tray or on top of the target.

Verified (seed 7): "put the red cube in the tray", "stack the blue cube on top of the green cube",
"put the cube that is on top of another cube into the tray" all succeed. Qwen takes ~1 s per query on this GPU.

## VLA control (SmolVLA)
The arm can be driven by a fine-tuned **SmolVLA** vision-language-action model (`lerobot/smolvla_base`, 450M):
every 1/15 s it gets the scene camera, the wrist camera, the 4 joint angles and an instruction such as
"pick up the red cube and put it in the tray", and outputs the next joint targets.

```bash
# 1. record demonstrations with the scripted expert (Isaac env; ~9 s/episode, only successes kept)
source ../../env.sh && python scripts/collect_demos.py --episodes 200 --seed 101 --out data/raw/run1
# 2. convert to a LeRobot dataset (models venv)
../../.venv-models/bin/python tools/to_lerobot.py --raw data/raw --out data/lerobot/roarm_pick
# 3. fine-tune SmolVLA
./train_vla.sh                                # outputs/smolvla_roarm/checkpoints/...
# 4. closed loop in Isaac Sim (starts the policy server automatically)
./run_vla.sh --headless --episodes 20         # success rate on unseen layouts
./run_vla.sh --task "pick up the blue cube and put it in the tray"   # GUI
```
Pieces: `src/roarm/sim_env.py` (shared sim env, 15 Hz control), `src/roarm/expert.py` (scripted teacher using
ground-truth cube poses), `src/roarm/vla_server.py` (SmolVLA over localhost HTTP, runs in `../../.venv-models`),
`scripts/run_vla.py` (sim client + evaluation). Camera keys follow smolvla_base: `camera1` = scene, `camera2` = wrist.

**Environments.** Isaac Sim runs in conda `env_isaacsim`; LeRobot runs in `../../.venv-models` (a venv layered on that
env so it reuses its CUDA torch; it has its own cu128 torchvision/torchaudio because the env's are mismatched builds,
and needs `LD_LIBRARY_PATH=/opt/conda/envs/env_isaacsim/lib`, which the scripts set). Datasets and checkpoints live
in `data/` and `outputs/` (not in git).

## Pick objects by name (household objects, bigger dataset)
The cube task only teaches three colour words. The **objects task** teaches the policy to tell objects apart by
name: 8 real household objects (YCB scans: banana, strawberry, lemon, plum, marker, golf ball, foam brick, dice) and
7 procedural ones (red/green/blue/yellow cube, orange ball, green and purple can). Each scene puts 3-5 of them on
the table, and usually includes a look-alike distractor (lemon next to the golf ball and banana; strawberry next to the
plum and red cube; and so on). The instruction uses one of 8 phrasings ("put the marker in the tray", "grab the
strawberry and drop it in the tray", ...). Details: `src/roarm/objects.py`, assets: `assets/objects/SOURCE.md`.

```bash
source ../../env.sh
python -m pytest tests                                            # CPU: catalog, layouts, splits, grasps
python scripts/run_vla.py --objects --expert --headless --episodes 50 --name expert   # scripted upper bound
scripts/collect_many.sh 2 1000                                    # 2 parallel collectors -> 2000 demos, ~2.5 h (resumable)
LD_LIBRARY_PATH=$CONDA_PREFIX/lib ../../.venv-models/bin/python tools/to_lerobot.py --raw data/raw --glob 'obj_*' \
    --out data/lerobot/roarm_objects --repo-id local/roarm_objects
DATASET=roarm_objects NAME=smolvla_objects STEPS=12000 SAVE_FREQ=1000 ./train_headless.sh start
RUN=smolvla_objects tools/export_policy.sh last
for s in seen unseen_phrasing unseen_object; do ./run_vla.sh --headless --objects --split $s --episodes 100 --name smolvla_obj; done
```
Time: conversion ~25 min per 300 episodes (~3 h for 2000); training 12k steps at 2-2.8 s/step on a free A100
(batch 96) is ~7-9 h, up to ~30 h on a shared GPU (5-9 s/step). First checkpoint at step 1000: evaluate it early.

**Evaluation splits** (seeds 1000+, never used for training; `to_lerobot.py` refuses leaks):
`seen` = training objects and phrasings, new scenes; `unseen_phrasing` = 3 wordings never trained on;
`unseen_object` = plum and dice as targets (in training they only appear as distractors). Each run writes
`logs/eval_<name>_<split>.json` with the success rate (95% CI), the **wrong-object rate** (something other than the
named object ended up in the tray, which measures whether the policy reads the name) and per-object results.

Limits of the 4-DOF claw: no wrist, so long objects are laid out pointing away from the base. Objects must be at most
5.5 cm across the jaws, so apples, mugs and cans were left out (see SOURCE.md).

## How the scripted pipeline works (classical, the VLA's teacher)
1. **Survey**: the arm raises the forearm so the wrist camera looks down at the table, from up to three base angles.
2. **Detect**: colour masks in RGB -> pixels + `distance_to_image_plane` depth -> 3D points via the camera intrinsics
   and forward kinematics (`roarm/kinematics.py`). The cube's top face gives its centre (2-4 mm error) and its yaw
   (smallest bounding box over 0-90 deg).
3. **Grasp**: elbow-up IK places the claw nearly vertical over the cube. The claw is asymmetric (fixed jaw on the
   forearm + one moving jaw), so the cube is placed against the fixed jaw with a sideways offset that depends on the
   cube's yaw relative to the arm (the 4-DOF arm cannot rotate its wrist).
4. **Place**: carry to a free slot in the tray, open, re-survey until no cube is left outside the tray.

## Layout
```
assets/robots/roarm_m2s/
  urdf/roarm_m2s.urdf      Waveshare URDF (effort/velocity limits fixed, see SOURCE.md)
  meshes/*.STL             Waveshare meshes
  usd/roarm_m2s/           Isaac Sim USD (tools/import_urdf.py), Physics variant = physx
src/roarm/
  kinematics.py            FK/IK from the URDF, grasp model, wrist-camera model (matches sim exactly)
  scene.py                 table, lights, cubes, tray, wrist camera on link3
  perception.py            colour-cube detection -> 3D position + yaw
  sim_env.py               shared sim environment (15 Hz control, observations, resets)
  expert.py                scripted teacher for demonstrations
  vla_server.py            SmolVLA policy server (models venv)
  vlm_server.py            Qwen2.5-VL grounding server (models venv)
scripts/run_sim.py         the scripted vision demo (state machine)
scripts/collect_demos.py   record demonstrations
scripts/run_vla.py         VLA closed loop + evaluation
scripts/run_vlm.py         VLM-grounded, language-driven pick-and-place
tools/to_lerobot.py        raw demos -> LeRobot dataset
train_vla.sh / run_vla.sh  fine-tune / run SmolVLA
run_vlm.sh                 run the VLM demo
tools/import_urdf.py       URDF -> USD (convex-decomposition colliders, physx variant)
tools/check_fk.py          FK vs simulated articulation
tools/check_camera.py      camera model vs simulated camera pose
```

## Joint conventions (same as the URDF / real arm)
| DOF | name | range (rad) | notes |
|---|---|---|---|
| 0 | base_link_to_link1 | -3.14 .. 3.14 | axis -Z: positive turns the arm towards -y |
| 1 | link1_to_link2 | -1.57 .. 1.57 | shoulder, positive leans forward |
| 2 | link2_to_link3 | -1.0 .. 3.14 | elbow, positive bends forward |
| 3 | link3_to_gripper_link | 0 .. 1.5 | claw, 0 = closed |

## Stages
- [x] 1. Import URDF -> USD, FK/IK validated against the simulator
- [x] 2. Scene + wrist camera + scripted vision pick-and-place (colour detection): 12/15 cubes over seeds 0-4
- [x] 3. Language-driven pick-and-place with a local VLM (Qwen2.5-VL-3B) + scripted controller
- [x] 3b. Demonstration recording: 350 expert episodes (97-99% expert success) -> LeRobot dataset
- [ ] 4. Fine-tune a VLA (SmolVLA) on the demos (pipeline verified; full run stopped at step ~200, see HANDOFF.md)
- [ ] 5. Closed-loop VLA control in Isaac Sim + evaluation vs. the scripted expert
- [ ] 6. Objects task: pick 15 household/procedural objects by name (13 trained targets), ~2000 demos, 3 eval splits (code + CPU tests done;
      not run in Isaac Sim yet)

## Gotchas
- The URDF converter leaves the `Physics` variant unselected (no physics at all) and writes convex-hull colliders
  (a hull over the forearm fills the claw gap). `tools/import_urdf.py` fixes both.
- Waveshare's URDF has `effort="0" velocity="0"` limits: the drives would have no force.
- Mask edge pixels take their depth from whatever is beside the cube (often the arm): erode masks and reject
  impossible heights before taking the top face.

## Headless training and plugging in a trained model
```bash
./train_headless.sh start      # preflight (GPU free memory -> batch size, dataset, decoder patch), trains in the background
./train_headless.sh status     # progress, speed, loss, checkpoints
./train_headless.sh resume     # continue from the newest checkpoint (keeps the original run's settings)
./train_headless.sh stop       # stops only this run's process group
tools/export_policy.sh last    # copy a checkpoint to policies/<run>-<step>/ and point policies/active at it
./run_vla.sh --headless --episodes 20 --record     # uses policies/active (or CKPT=<dir> to override)
```
Knobs: `STEPS SAVE_FREQ WORKERS BATCH NAME EXTRA`. Weights (`outputs/`, `policies/*/`) are git-ignored; a checkpoint is
about 0.9 GB, so share it through the Hugging Face Hub, not git. Verified: start, resume after a stop, export, and loading
the exported policy in `vla_server.py`. Not yet verified: a closed-loop success rate (no real checkpoint existed at the time).
