# How 11_openarm_bimanual works

The **OpenArm 2.0** (Enactic, Apache-2.0) is a bimanual robot: a body column with two 7-joint arms, each with a pinch
gripper and a wrist camera, plus a ZED Mini head camera. This project simulates it in Isaac Sim and has it do
two-arm tasks: hand a baton from the left hand to the right, and lift a tote with both hands. A scripted expert
produces the demonstrations used to fine-tune a vision-language-action model with a 16-D bimanual action.

```
openarm_description (pinned commit) ─► tools/fetch_assets.sh ─► URDF + meshes (committed)
        │                                                    │
        ▼                                                    ▼
kinematics.py (FK/IK from the URDF, both arms)        tools/import_urdf.py ─► USD
        │
tasks.py (sample baton / tote) ─► expert.py (16-D joint targets + phase labels, 30 Hz)
                                          │
scene.py: table, robot, object, head + 2 wrist cameras ◄┘  scripts/run_sim.py plays it in Isaac Sim
        │ (collect_demos) successful episodes, seeds < 1000
        ▼
LeRobot dataset (16-D state/action, 3 cameras) ─► SmolVLA / pi0.5 fine-tune ─► eval on seeds 1000-1099 (+ unseen splits)
```

## 1. The robot (`assets/robots/openarm/`, `kinematics.py`)
- The upstream prebuilt URDF for the default bimanual setup, with mesh paths made relative (`SOURCE.md`).
- Joints: `openarm_left_joint1..7`, `openarm_right_joint1..7`, plus one driven finger joint per gripper (the second
  finger mirrors it).
- `kinematics.py` reads every joint's origin, axis and limit from the URDF. It computes the pose of each hand's tool
  point (between the finger pads, from the gripper's own grasp-frame data) and solves inverse kinematics for a full
  position + orientation target, within the joint limits.
- The two arms are mirror images; the code derives the sign mapping from the URDF, and the tests check it.

## 2. The data contract (`contract.py`)
16 numbers per step: the left arm's 7 joint angles, the left gripper opening (0 closed, 1 open), then the same for
the right. 30 frames a second, three 256x256 cameras (head, left wrist, right wrist).

## 3. Tasks (`tasks.py`)
- **Handover:** a baton stands on the left; at the end it must stand upright on a mark on the right.
- **Lift:** a tote in the middle, with a grip tab on each side wall, must be raised 10 cm, held level for 1.5 s and
  put back.
- Object sizes, positions and colours are randomised. Orange and purple are kept out of training for the
  unseen-colour test.

## 4. The scripted expert (`expert.py`)
- The hands grasp with a "pitched pinch": tool angled ~30 degrees down, fingers closing level. That is what this arm
  can reach in front of it; straight-down grasps mostly can't be reached.
- Handover: left approaches, grasps, lifts and carries the baton upright to the middle. The right reaches in
  below the left hand and grasps. The left opens and backs away, and the right carries the baton to the mark and
  lets go.
- Lift: both hands come down from just above the tote, grasp their tabs, then lift, hold, lower and release in
  lockstep.
- Movements near objects or the other hand follow straight lines and are checked step by step; any plan with a
  joint jump is rejected and the next grasp angle is tried.
- Checked on CPU: every target is within the joint limits. The hands stay 11+ cm apart except during the handover
  itself (~10 cm there), the two arms never come within 6 cm, nothing goes below the table top, and the grasps land
  within 2 mm of the object. The fingers and hand housing (real collision meshes) stay above the table and
  touch the tote only where they pinch it.

## 5. From demos to a trained policy (`sim_env.py`, `rollout.py`, `vla_io.py`, scripts, `train.sh`)
- **Demos:** `collect_demos.py` picks a seed (< 1000), samples the task from it, runs the expert in Isaac Sim, and keeps the
  episode only if the task succeeded. Each kept episode is one file of JPEG frames from the three cameras plus the 16-D state,
  the 16-D target the expert commanded, and the instruction. Failed seeds are listed so a re-run skips them and continues.
- **Dataset:** `tools/to_lerobot.py` turns those files into a LeRobot dataset (cameras become camera1..3, as SmolVLA expects).
- **Training:** `train.sh` fine-tunes SmolVLA on it in the background; it can be stopped and resumed.
- **Serving:** `policy_server.py` loads the checkpoint and answers HTTP requests (three images, 16-D state, instruction) with
  a 16-D action. Isaac Sim runs in another process and asks it every control step.
- **Evaluation:** `evaluate.py` runs seeds 1000-1099 (never used in training), for the scripted expert and for the policy, on
  seen and unseen colours, and reports the success rate with a 95% Wilson interval.
- The loops and file formats are checked on the Mac with a fake simulator and a fake policy (tests/test_vla.py); the Isaac,
  LeRobot and GPU parts have not run.

## 6. Status
Stage 1 code and CPU tests are done. The Isaac Sim parts (import, scene, run_sim, sim_env) and the whole VLA pipeline are
written but not run. Next on the GPU box: README stages 1-3, then 4-5.
