# openarm_bimanual

**Enactic OpenArm 2.0** (open-source bimanual robot: two 7-DOF arms with pinch grippers on a body column, Apache-2.0)
in **Isaac Sim 6.1**: two-arm tasks, (a) **hand a baton from the left hand to the right hand** and (b) **lift a tote with
both hands**. A scripted expert generates demonstrations, which are used to fine-tune a VLA (LeRobot SmolVLA as in 07,
then pi0.5) with a 16-D bimanual action.

> Stage 1 code written on the Mac: kinematics and expert are CPU-tested (20/20). **Nothing has run in Isaac Sim yet**
> (`tools/import_urdf.py`, `scene.py`, `scripts/run_sim.py` are unrun).

## Robot
- Asset: upstream prebuilt `v2.urdf` = default_bimanual preset, pinned commit `8e9e367` (`assets/robots/openarm/SOURCE.md`).
  `tools/fetch_assets.sh` re-fetches it. The meshes are 11 MB, so they are committed.
- Joints (URDF names): `openarm_{left,right}_joint1..7` + `openarm_{left,right}_finger_joint1` (finger_joint2 mimics it).
  Both arms hang straight down at q = 0 from shoulders at z = 0.697 m, y = +-0.1525 m.
- TCP: the pinch gripper's `grasp_frame`, 70 mm past the finger pivots, (-0.00143, 0, -0.138) in `ee_base_link`.
  The TCP keeps the ee_base_link orientation, so the tool approaches along -z and the fingers close along y.
- Cameras from the URDF: head = ZED Mini left eye (`openarm_body_zed_left_camera_frame_optical`), wrist =
  Arducam B0495 on each gripper (`openarm_<side>_camera_optical_frame`).

## Data contract (`src/openarm_bimanual/contract.py`)
State and action are 16-D: `left joint1..7 (rad), left gripper (0 closed..1 open), right joint1..7, right gripper`.
30 fps; cameras head + wrist_left + wrist_right at 256x256 (SmolVLA's camera1..3).

## Tasks (`src/openarm_bimanual/tasks.py`, `expert.py`)
The table top is 0.28 m above the robot's base, so the robot stands lower than the table, like a person at a desk.
- **handover:** an upright baton (r 18-24 mm, h 18-20 cm) stands at x 0.28-0.36, y 0.12-0.20. The left hand pinches
  it 3 cm below the top, lifts it 6 cm and carries it upright to the meeting point (0.33, 0). The right hand pinches
  it 5 cm above the bottom, the left lets go and backs off, and the right stands it on a mark at y -0.12..-0.20.
  Phases: open, approach, pregrasp, grasp, lift, meet, handover_approach, handover_reach, handover_grasp,
  handover_release, handover_retreat, left_home, carry, place, release, retreat, home.
- **lift:** an open tote (13-16 x 22-28 x 5-8 cm, walls 12 mm, 0.2-0.6 kg, yaw +-7 deg) with a grip tab
  (6 x 4.5 cm, wall thickness) on top of each side wall, 1.5 cm forward of the middle. Each hand pinches its own tab
  3 cm above the rim. Both lift the tote 10 cm in lockstep, hold it 1.5 s, lower it and let go. The tabs exist
  because at a 30 deg pitch, pinching the bare wall below the rim puts the inner finger through the back wall
  (checked against the collision meshes).
  Phases: open, approach (joint move to 5 cm above the pregrasp, then straight down), pregrasp, grasp, lift, hold,
  lower, release, retreat, home.
- Phase names vs the brief: "approach / grasp / lift" are the same; "meet in the middle" = `meet`; "transfer" =
  `handover_approach`, `handover_reach`, `handover_grasp`, `handover_release`, `handover_retreat`; "release" =
  `handover_release` (left) and `release` (right, after `carry` + `place`).
- Grasp style: a "pitched pinch", with the tool 10-50 deg below horizontal (30 deg first) and the fingers closing
  level. Top-down pinches are almost never reachable on this arm (HISTORY 2026-12-03).
- Success: handover = baton upright (< 15 deg) within 3 cm of the mark, both hands open. Lift = tote raised
  >= 8 cm with < 10 deg tilt for 1.5 s in a row.

## Evaluation protocol (fixed before any training)
- Training seeds < 1000; eval seeds 1000-1099 per task (100 episodes each); report the success rate with a 95% CI.
- Splits: **seen** (training colours and phrasings); **unseen colours** (orange and purple are never in training);
  **unseen instruction phrasings**; and object size at the edge of or outside the training range.
- Baselines: scripted expert (upper bound), base checkpoints zero-shot, then each fine-tune.

## Run (GPU box)
```bash
source ../../env.sh
tools/fetch_assets.sh                       # only to change the pinned commit (output is committed)
python tools/import_urdf.py                 # 1. URDF -> USD (assets/robots/openarm/usd/)
./run.sh --task handover --episodes 3       #    GUI: watch the scripted expert
./run.sh --task lift --episodes 3 --headless
./run.sh scripts/collect_demos.py --task handover --episodes 150 --out data/raw/run0   # 4. demos (resumable; also --task lift)
LD_LIBRARY_PATH=$CONDA_PREFIX/lib ../../.venv-vla/bin/python tools/to_lerobot.py --out data/lerobot/openarm_bimanual
./train.sh start                            # 5. SmolVLA fine-tune (.venv-vla from ../07_so101_vla/tools/setup_vla_venv.sh)
./run.sh --policy expert --task handover --headless      # scripted baseline, seeds 1000-1099
CKPT=outputs/smolvla_openarm/checkpoints/last/pretrained_model TASK=handover ./eval.sh   # VLA via the policy server
python -m pytest tests                      # CPU tests (also run on the Mac with numpy + pytest)
```

## Layout
```
assets/robots/openarm/   URDF + meshes (Apache-2.0, SOURCE.md); usd/ after import
src/openarm_bimanual/    kinematics (URDF FK, DLS IK), contract, tasks, expert, scene
                         + sim_env (Isaac env), vla_io + rollout (CPU-testable VLA plumbing), policy_server (SmolVLA, HTTP)
scripts/                 run_sim.py (watch the expert), collect_demos.py, evaluate.py
tools/                   fetch_assets.sh, import_urdf.py, to_lerobot.py
train.sh, eval.sh        SmolVLA fine-tune (resumable) and server + evaluate
tests/                   CPU tests (kinematics, expert, VLA pipeline with a fake sim and fake policy)
```

## Stages
- [ ] 1. Import + FK/IK: URDF bundled; numpy FK/IK and expert CPU-tested; **USD import and an FK check against PhysX not run**
- [ ] 2. Scripted handover works in Isaac Sim (expert success > 90% on seeds 1000-1099)
- [ ] 3. Scripted bimanual lift works in Isaac Sim (expert success > 90%)
- [ ] 4. Demos (successful episodes only, seeds < 1000) + LeRobot dataset (16-D state/action, 3 cameras): **code + CPU tests written; unrun** (sim_env, collect_demos, to_lerobot)
- [ ] 5. SmolVLA fine-tune + eval on the seen and unseen splits: **train.sh, policy_server, evaluate written; unrun**. pi0.5 not wired up here (07 has it)

## Results
| Policy | Task | Split | Success (95% CI) |
|---|---|---|---|
| (none yet) | | | |
