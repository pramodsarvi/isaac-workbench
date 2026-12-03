# HISTORY: so101_vla

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands: `HANDOFF.md`.
Workbench-wide decisions: [../../HISTORY.md](../../HISTORY.md).

## Current process
Stages 1-4 code written; CPU tests 8/8 on the Mac. Nothing has run in Isaac Sim. Next: HANDOFF steps 1-5.

## Decisions
- **2026-12-03 Robot: SO-101** for the open-weights VLA project (user agreed): open hardware, LeRobot-native, the
  arm SmolVLA/pi0/GR00T community fine-tunes target. RoArm (02) lacks a leader arm and community data.
- **2026-12-03 Own Isaac Sim 6.1 pipeline, LeIsaac as reference only.** LeIsaac 0.4 pins Isaac Sim 5.1 + Python 3.11
  (its pyproject/installation docs); our env is 6.1 + 3.12, and we never pip-install into env_isaacsim.
- **2026-12-03 Data contract follows LeRobot so101_follower + smolvla_base config**, with LeIsaac's linear sim<->motor
  unit map, so community data and base checkpoints stay compatible.
- **2026-12-03 Kinematics are parsed from the URDF**, not hand-copied, and checked against PhysX in `tools/check_fk.py`.
- **2026-12-03 Evaluation protocol fixed before any training** (README): Task A, seeds 1000-1099, zero-shot baselines.
- **2026-12-03 Project 02's scene/expert/LeRobot conversion code will be copied, not refactored** into a shared module:
  02 can't be re-tested from the Mac, and its VLA path only ran with a 20-step checkpoint.

## Timeline
- **2026-12-03** Project created. URDF `so101_new_calib_camera.urdf` + 15 meshes bundled (16 MB, Apache-2.0, SO-ARM100
  141aea7). contract.py, kinematics.py (URDF FK, DLS IK), CPU tests 5/5. Top-down IK reaches 39/60 grid points over
  x 0.15-0.32, y +-0.15, z 0.02/0.08 m; misses are the far/high edge (vertical approach at reach limit).

- **2026-12-03** `scene.py` (layout sampler, bowl, front + wrist cameras) and `expert.py` (6-joint scripted
  pick-and-place, tilts the approach when vertical is out of reach) written; CPU tests 8/8: grasp within 4 mm and bowl
  within 2 cm on >= 57/60 random layouts. Then sim_env, collect_demos, to_lerobot,
  policy_server, evaluate (seeded protocol, Wilson CI), train.sh, eval.sh, check_camera written; none run yet.

- **2026-12-03** Review fixes, all checked on CPU (tests 9/9):
  - Expert pre-solves descent + lift per approach pitch and rejects any with >8 deg/step jumps (an IK drift at the
    wrist's 95 deg limit had caused an 84 deg shoulder jump); wrist roll is pinned inside the IK (the tool point is
    ~8 mm off the roll axis). Now 60/60 layouts: grasp and bowl error < 0.1 mm, carry >= 10 cm, max step 4.3 deg.
  - Targets use the tighter of the URDF and LeIsaac limits (`contract.joint_limits`); reset pose clipped.
  - Bowl: static colliders authored at the layout position, moved with standard xform ops, pose checked each reset.
  - Policy server sends only the two real cameras: LeRobot 0.7.0 SmolVLA masks absent cameras itself ("never synthesize
    unmasked cameras"). SO-101 follower names/units re-checked against LeRobot 0.7.0 `so_follower.py`: match.
  - train.sh = 02's train_headless.sh (4000 steps, ckpt every 500, resume, decoder-patch preflight).
  - Gravity: at stiffness 17.8 the URDF masses sag shoulder/elbow ~1 deg, up to 11 mm at the tool; sim_env drives
    target - tau_g/k (sign verified by test). Recorded actions remain the intended joint angles.

## Decisions (later)
- **2026-12-03 GR00T N1.7 instead of N1.6.** LeRobot 0.7.0 (our pinned version) supports only N1.7 (configuration_groot.py:
  N1.5 removed, no N1.6). Rejected: NVIDIA's Isaac-GR00T repo for N1.6 (a second training/serving stack and data format).
- **2026-12-03 Separate `.venv-vla`** with LeRobot extras smolvla+pi+groot, so the pi/groot dependencies can't change
  02's `.venv-models` (Qwen2.5-VL demo), which can't be re-tested from the Mac.
- **2026-12-03 Gravity feed-forward in the sim controller, not in the actions**, so datasets match what a stiff real
  servo is commanded with. Rejected: raising stiffness (diverges from LeIsaac's tuned gains).

- **2026-12-03** pi0.5 and GR00T added next to SmolVLA: one policy server (LeRobot policy factory), `train.sh
  POLICY=smolvla|pi05|groot` with the settings from LeRobot 0.7.0's pi05/groot docs, `.venv-vla` setup. Not run.

## Known limits and open questions
- Wrist camera orientation assumes the URDF link is a ROS optical frame (+z forward); jaw closing axis vs wrist_roll
  (`expert.JAW_ROLL_OFFSET`) unverified.
- Which tool axis points along the jaws: kinematics assumes gripper_frame_link z; confirm in check_fk / a render.
- URDF-importer drive units vs LeIsaac's Isaac Lab gains (17.8 / 0.6): set gains at runtime via Articulation.
- Real-arm units depend on each arm's calibration; expect small per-joint offsets (stage 7).
