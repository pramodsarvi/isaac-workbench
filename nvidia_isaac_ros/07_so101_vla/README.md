# so101_vla

The **SO-101** (open-source 6-DOF arm by TheRobotStudio / Hugging Face, LeRobot) in **Isaac Sim 6.1**: generate
demonstrations in simulation, fine-tune **open-weights VLAs** (SmolVLA, then pi0.5 and GR00T N1.6), and make them
perform better (more varied data, corrections, RL fine-tuning), measured on a fixed evaluation.

> Stage 1 written on the Mac (kinematics + data contract CPU-tested); Isaac Sim steps not run yet.

## Why the SO-101
Open hardware (Apache-2.0 CAD/URDF), ~$130-250 per arm, a leader arm for teleoperation, and the arm most open VLAs
and LeRobot community datasets use, so pretrained checkpoints fit it. LeIsaac (LightwheelAI) has SO-101 tasks in Isaac Lab
but pins **Isaac Sim 5.1 / Python 3.11**; this workbench runs 6.1 / 3.12, so LeIsaac is used as a reference (actuator
gains, limits, unit conversion), not as a dependency.

## Data contract (`src/so101_vla/contract.py`)
Joints `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`; LeRobot units (arm -100..100,
gripper 0..100); 30 fps; cameras `front` + `wrist` at 256x256 (SmolVLA base: state 6, action 6, 3 cameras, chunk 50).

## The three models (all open weights, all through LeRobot 0.7.0)
| Model | Base checkpoint | Size | Fine-tune settings (`train.sh`) |
|---|---|---|---|
| SmolVLA (Hugging Face) | `lerobot/smolvla_base` | 0.45B | chunk 50, 3rd camera masked |
| pi0.5 (Physical Intelligence, via openpi port) | `lerobot/pi05_base` | ~3B | bf16, grad checkpointing, MEAN_STD norm, 10 actions/chunk executed |
| GR00T N1.7 (NVIDIA) | `nvidia/GR00T-N1.7-3B` | ~3B | `new_embodiment` tag (LeRobot's SO-101 setting), chunk 16, relative arm actions, bf16 |

GR00T is **N1.7**, not N1.6: LeRobot 0.7.0 supports only N1.7 (N1.5 was removed; N1.6 is not in it), and staying on one
LeRobot keeps one dataset format, one server and one evaluation for all three. Batch sizes for pi0.5/GR00T are
estimates until measured on the GPU box.

## Evaluation protocol (fixed now, so "better" means something)
- **Task A** (stage 3): "pick up the {colour} cube and place it in the bowl". 3 cubes of different colours, random poses
  in a 20x30 cm area in front of the arm, bowl at a random free spot.
- **Success:** the named cube rests inside the bowl (centre within the bowl radius, height < 4 cm) when the episode ends,
  with no other cube moved into the bowl. Time limit 30 s.
- **Eval set:** seeds 1000-1099 (100 episodes); training data never uses seeds >= 1000. Report success rate and 95% CI.
- **Baselines:** scripted expert (upper bound); every base checkpoint zero-shot; then each fine-tune.
- **Generalisation splits** (stage 6): unseen colours/objects, lighting and camera-pose shifts.

## Run (GPU box)
```bash
source ../../env.sh
tools/setup_vla_venv.sh                           # once: ../../.venv-vla with SmolVLA + pi0.5 + GR00T N1.7
python tools/import_urdf.py                       # 1. URDF -> USD
python tools/check_fk.py                          #    numpy FK vs PhysX, expect < 2 mm
./run.sh tools/check_camera.py                    # 2. logs/check_camera_*.png: is the wrist camera the right way round?
./run.sh --episodes 5                             #    GUI: watch the scripted expert
./run.sh scripts/evaluate.py --headless --policy expert --episodes 100      # 3. expert upper bound, target > 90%
./run.sh scripts/collect_demos.py --episodes 300 --seed 0 --out data/raw/run0   # 4. demos (seeds < 1000 only)
./run.sh scripts/collect_demos.py --episodes 300 --seed 1 --out data/raw/run1 --dr 1
LD_LIBRARY_PATH=$CONDA_PREFIX/lib ../../.venv-vla/bin/python tools/to_lerobot.py --raw data/raw
./train.sh start; ./train.sh status               #    SmolVLA fine-tune (background; ./train.sh resume)
CKPT=outputs/smolvla_taskA/checkpoints/last/pretrained_model NAME=smolvla_ft ./eval.sh --episodes 100
POLICY=pi05  ./train.sh start                     # 5. same data, pi0.5 (needs: hf auth login + PaliGemma license)
POLICY=groot ./train.sh start                     #    same data, GR00T N1.7
POLICY=pi05  CKPT=outputs/pi05_taskA/checkpoints/last/pretrained_model  NAME=pi05_ft  ./eval.sh
python -m pytest tests                            # CPU tests (also run on the Mac)
```
Results land in `logs/eval_<name>.json` (per-episode rows, success rate, Wilson 95% interval); add each to the table below.

### Zero-shot baselines
`CKPT=lerobot/smolvla_base NAME=smolvla_zeroshot ./eval.sh`. If the Hub checkpoint has no saved pre/post-processor, the
server says so; then build one from our dataset's stats (LeRobot `make_pre_post_processors(..., dataset_stats=...)`).
Expect near 0%: the base model never saw this scene. The number matters as the floor.

### Results
| Policy | Data | Eval split | Success (95% CI) |
|---|---|---|---|
| scripted expert | privileged state | seeds 1000-1099 | not run |
| SmolVLA zero-shot | none | seeds 1000-1099 | not run |
| SmolVLA fine-tuned | Task A demos | seeds 1000-1099 | not run |
| pi0.5 fine-tuned | Task A demos | seeds 1000-1099 | not run |
| GR00T N1.7 fine-tuned | Task A demos | seeds 1000-1099 | not run |

## Files
```
src/so101_vla/contract.py      joints, LeRobot units, cameras, fps (the data contract)
src/so101_vla/kinematics.py    FK/IK parsed from the URDF
src/so101_vla/scene.py         layout sampler, bowl, cameras (pure layout logic is CPU-tested)
src/so101_vla/expert.py        scripted pick-and-place (CPU-tested on 60 layouts)
src/so101_vla/sim_env.py       Isaac Sim env: reset(seed), 30 Hz control, observe, success
src/so101_vla/policy_server.py SmolVLA / pi0.5 / GR00T over HTTP (/reset, /act), LeRobot units in and out
scripts/  run_sim.py (viewer)  collect_demos.py  evaluate.py
tools/    import_urdf.py  check_fk.py  check_camera.py  to_lerobot.py
train.sh (POLICY=smolvla|pi05|groot)  eval.sh  run.sh  tools/setup_vla_venv.sh  requirements-vla.txt
```

## Stages
- [ ] 1. SO-101 imported, FK matches the sim (`tools/check_fk.py`)
- [ ] 2. Scene: table, cubes, bowl, front + wrist cameras; drives with LeIsaac gains
- [ ] 3. Scripted expert (IK + top-down grasp) reaches > 90% on the eval seeds
- [ ] 4. Demos -> LeRobot dataset v3 (`contract.py` units); SmolVLA zero-shot, then fine-tune; eval
- [ ] 5. pi0.5 and GR00T N1.7 fine-tunes on the same data (code written: `POLICY=pi05|groot`); eval
- [ ] 6. Make it better: domain randomisation, DAgger corrections, RL fine-tuning in Isaac Lab; eval + generalisation splits
- [ ] 7. (optional, hardware) real SO-101: sim-to-real check, co-train with real demos
