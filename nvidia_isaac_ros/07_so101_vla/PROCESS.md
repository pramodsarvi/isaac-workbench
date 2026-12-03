# How 07_so101_vla works

The **SO-101** is an open-source 6-joint arm (TheRobotStudio / Hugging Face, Apache-2.0). This project simulates it
in Isaac Sim, generates demonstrations automatically, and fine-tunes three open-weights vision-language-action
models (SmolVLA, π0.5, GR00T N1.7) to follow instructions like "pick up the red cube and place it in the bowl".
Every model is scored on the same 100 held-out tasks, so "better" is a measured number.

```
URDF (official) ─► kinematics (FK/IK from the URDF) ─► scripted expert (knows true cube poses)
                                                              │ 30 Hz joint targets
Isaac Sim scene: table, 3 cubes, bowl, front + wrist cameras ◄┘
        │ successful episodes only (seeds < 1000)
        ▼
raw demos (images, joint angles, actions, instruction) ─► LeRobot dataset (LeRobot SO-101 units)
        │
        ├─► fine-tune SmolVLA ─┐
        ├─► fine-tune π0.5 ────┼─► policy server ◄─► Isaac Sim evaluation: seeds 1000–1099, success + 95% CI
        └─► fine-tune GR00T ───┘
```

## 1. The robot
- `assets/robots/so101/`: the official URDF with the wrist camera mount, plus meshes and license (`SOURCE.md`).
- `tools/import_urdf.py` converts it to USD; `tools/check_fk.py` checks the numpy kinematics against the simulator
  (target < 2 mm).
- `src/so101_vla/kinematics.py` reads joint positions and axes straight from the URDF (no hand-copied numbers),
  computes forward kinematics, solves inverse kinematics, and estimates gravity torques.

## 2. The data contract (`src/so101_vla/contract.py`)
Everything agrees on one format, matching LeRobot's real SO-101 so pretrained models and community data still apply:
- **Joints:** shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.
- **Units:** LeRobot's normalised units (arm −100…100, gripper 0…100). Inside the sim everything is radians, and
  conversion happens only at the dataset and policy boundary (the mapping is LeIsaac's).
- **Rate and images:** 30 frames a second; two 256×256 cameras (front + wrist).

## 3. The task and scene (`scene.py`, `sim_env.py`)
- Table, red/green/blue 3 cm cubes and a bowl, placed randomly in reach of the arm.
- **Success:** the named cube rests inside the bowl and no other cube does, within 30 s.
- `sim_env.SO101Sim` runs the arm at 30 Hz with the servo settings from LeIsaac. It compensates for gravity sag
  (the soft servos would otherwise droop up to 11 mm), checks the bowl actually moved each episode, and can re-seed
  every episode so evaluation episode k is always the same layout.

## 4. The scripted expert (`expert.py`)
- Uses the simulator's true cube pose: move over the cube with jaws open, straight down, close, lift, carry over
  the bowl, release, return to rest.
- Before moving, it plans the whole descent and lift for the most vertical approach that works, rejecting any plan
  where a joint would jump. Wrist roll is set from the cube's rotation and held fixed inside the IK.
- CPU tests: on 60 random layouts, grasp and bowl error under 0.1 mm, cube carried at least 10 cm up, largest joint
  step 4.3°.

## 5. Demonstrations and dataset
- `./run.sh scripts/collect_demos.py --episodes 300 --seed 0 --out data/raw/run0` (add `--dr 1` for varied
  lighting and camera position). Only successes are saved. Seeds ≥ 1000 are refused, since they're the test set.
- `tools/to_lerobot.py` converts to a LeRobot dataset in LeRobot units, and fails if any test seed slipped in.

## 6. The three models
| Model | Base | Size | Fine-tuning (`train.sh POLICY=...`) |
|---|---|---|---|
| SmolVLA | `lerobot/smolvla_base` | 0.45B | whole model |
| π0.5 | `lerobot/pi05_base` | ~3B | bf16, memory-saving; needs the PaliGemma license + `hf auth login` |
| GR00T N1.7 | `nvidia/GR00T-N1.7-3B` | ~3B | SO-101 embodiment setting, relative arm actions |

- All three run through LeRobot 0.7.0 in their own environment (`tools/setup_vla_venv.sh` → `../../.venv-vla`).
- Each is tested unchanged first (expected near 0%; that's the baseline), then fine-tuned on the same demos.
  Training runs in the background with checkpoints every 500 steps and `./train.sh resume`.

## 7. Evaluation (`scripts/evaluate.py`, `eval.sh`)
- `eval.sh` starts the policy server for the chosen model and checkpoint. Every 1/30 s the sim sends both images,
  the joint state and the instruction; the server returns the next joint targets.
- 100 episodes on seeds 1000–1099; results go to `logs/eval_<name>.json` with the success rate and a 95% confidence
  interval. `--policy expert` gives the upper bound, and `--dr 1` gives a harder lighting/camera split.

## 8. Making them better (stage 6, planned)
More varied scenes (domain randomisation), correction data where the policy fails (DAgger), RL fine-tuning in Isaac
Lab, then an optional real SO-101 to measure the sim-to-real gap.

## Status
| Step | State |
|---|---|
| Model, contract, kinematics, expert | done, CPU-tested (9/9 tests) |
| Import, scene, demos, dataset, training, evaluation code | written, **not run** in Isaac Sim |
| π0.5 and GR00T N1.7 | written, not run; their batch sizes are estimates |
| Results table (README) | empty until the GPU runs |

Files: `src/so101_vla/`, `scripts/`, `tools/`, `train.sh`, `eval.sh`, `README.md`, `HANDOFF.md`.
