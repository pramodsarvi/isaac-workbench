# HISTORY: openarm_bimanual

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands: `HANDOFF.md`.
Workbench-wide decisions: [../../HISTORY.md](../../HISTORY.md).

## Current process
Stage 1 code is written on the Mac. CPU tests pass 20/20 (`python -m pytest tests`, Homebrew python3.14 with numpy
and pytest; the system python3 has no numpy). Measured on CPU: IK round-trip 80/80, and the expert plans 30/30 random
tasks of each kind (seed 100; 10/10 on the test seeds), with gripper meshes clear of the table and tote. Nothing has run in Isaac Sim. The full VLA pipeline is now written (2026-12-04) and CPU-tested 40/40 (20 old + 20 new), all
of it unrun on Isaac/GPU. Next: HANDOFF steps 1-4 on the GPU box (import, FK check against PhysX, cameras, watch the
expert), then run the VLA pipeline (HANDOFF 'VLA pipeline').

## Decisions
- **2026-12-04 VLA pipeline: copy 07's pattern, but keep the logic outside the Isaac files.** Reasons: (a) the loops
  (collect, evaluate, export, server handler) are testable on the Mac against a fake sim and fake policy, while
  `sim_env.py` is the only new Isaac-dependent module; (b) 16-D state/action stay in radians + gripper 0..1 (no LeRobot motor
  units exist for OpenArm), so there is no unit conversion at the policy boundary; (c) the three cameras map to SmolVLA's
  camera1..3 directly (head, wrist_left, wrist_right), so no `empty_cameras`; (d) collection is resumable by seed (episode
  files `ep_<task>_<seed>.npz` plus `failed_<task>.txt`, atomic writes), so a killed run continues without redoing seeds;
  (e) the server port is 8771 (07 uses 8770) and `.venv-vla` is shared with 07. One task kind per collection/eval call;
  handover and lift demos go into the same dataset. Evaluation seeds start at 1000 and `collect`/`to_lerobot` refuse seeds >= 1000.
- **2026-12-03 Robot: Enactic OpenArm 2.0 bimanual, default_bimanual preset.** It is an open-source (Apache-2.0)
  7-DOF two-arm robot with grippers and a head camera in one URDF. The prebuilt
  `assets/robot/openarm_v2.0/urdf/example/v2.urdf` is that preset: its header says it was generated from
  `openarm_v20.urdf.xacro`, whose defaults are `robot_preset:=default_bimanual` and `emit_grasp_frame:=false`, and
  its components match the preset list (body v2.0, two arms with left mirrored in y, two pinch grippers, two B0495
  wrist cameras, ZED mount + ZED Mini). We did not regenerate it with xacro to diff (no ROS on the Mac).
- **2026-12-03 Bundle the URDF + only the referenced meshes (11 MB, committed)**, pinned to commit 8e9e367, using
  `tools/fetch_assets.sh` (sparse clone). The ZED Mini mesh lives in the external `zed_description` package, so it
  is a box of the same size. Rejected: a Nucleus or ROS package dependency.
- **2026-12-03 TCP = the pinch gripper's own `grasp_frame`** (gripper YAML: x 0.138 vs finger pivots at 0.068), i.e.
  (-0.00143, 0, -0.138) in ee_base_link. It keeps the ee_base_link orientation (approach -z, fingers close along y),
  not upstream's grasp_frame axes (x along the fingers), so that q = 0 gives an identity rotation. A test re-derives
  it from the YAML.
- **2026-12-03 Kinematics are parsed from the URDF**, with no hand-copied numbers (07's pattern), plus an analytic
  Jacobian. IK is damped least squares on 6-D (position + 0.3 m/rad-weighted orientation), with clipping to the
  joint limits and a null-space pull to a posture. It restarts from the rest pose, a second seed, and 10 uniform
  random seeds. Left/right are exact mirror images: `right_q = [-1,-1,-1,1,-1,-1,-1] * left_q`, derived from the
  axes (pseudovectors) and tested on FK.
- **2026-12-03 Grasp style "pitched pinch", not top-down.** A sweep over 60k random joint vectors shows the tool
  points within 5 deg of straight down only rarely, and only at x < 0.3 (joint6 is limited to +-45 deg). An 80k-sample census of the reachable
  orientations in front of the robot shows them clustering at a 0-60 deg downward pitch and a +-45 deg heading. Probing 30 deg
  down covers x 0.25-0.40, z 0.33-0.47 m. The expert tries pitches 30/40/20/50/10 deg and a few headings in order.
- **2026-12-03 Table top 0.28 m above the robot base** (the robot stands lower than the table) so the object grasp
  heights fall in that band. Changing it to 0.25 did not change the lift success (it is limited by heading, not
  height).
- **2026-12-03 Task objects chosen to fit a level pinch:** an upright cylinder "baton" for the handover (both hands
  pinch its diameter, one above the other, on the same vertical axis) and an open tote with 12 mm walls for the lift,
  with a grip tab (6 x 4.5 cm) standing on each side wall that each hand pinches 3 cm above the rim. Pinching the
  bare wall 2 cm below the rim was the first version: a check against the gripper collision meshes showed the rear
  of the inner finger going through the back wall (at a 30 deg pitch the finger runs diagonally across the rim), and
  the housing 1 cm into the back wall. Rejected: a closed box squeezed between two hands, which needs force
  control the position-driven pinch grippers don't have and would lose a two-point grasp to slip.
- **2026-12-03 Rest pose outboard** (TCP ~(0.25, +-0.30, 0.42)), so a hand leaving rest does not sweep through the
  middle. With the earlier forward rest, the right hand passed 5 cm from the left during the handover approach.
- **2026-12-03 Lines keep their branch:** each Cartesian line's IK pulls toward its own start configuration in the
  null space. Pulling toward the global rest pose made the lift fail whenever a hand had to head outboard (tote yaw
  > ~4 deg); with the fix, 20/20.
- **2026-12-03 16-D action in radians + normalised gripper (0 closed..1 open)**, with no LeRobot motor units
  (LeRobot 0.7.0 has no OpenArm robot). The gripper is normalised because the left/right finger joints have
  opposite signs.

## Timeline
- **2026-12-04** Full SmolVLA pipeline written, **not run** (no Isaac, GPU or LeRobot on the Mac). `sim_env.OpenArmSim`
  (rebuilds the stage per episode; 3 camera annotators), `rollout.py` (resumable collection by seed, evaluation loop with the
  scripted-expert baseline), `vla_io.py` (episode npz with JPEG frames, LeRobot frame conversion, Wilson CI, HTTP handler
  and `PolicyClient`), `policy_server.py` (SmolVLA, 16-D, port 8771), `scripts/collect_demos.py`, `scripts/evaluate.py`,
  `tools/to_lerobot.py`, `train.sh`, `eval.sh`, and `run.sh --policy expert|vla`. CPU tests 40/40 (20 new in
  tests/test_vla.py: contract, episode and LeRobot-frame round trip, resumable collection, HTTP server/client with a fake
  policy, Wilson, evaluation with a fake sim). The CPU modules are checked not to import isaacsim/omni/pxr/lerobot/torch.
- **2026-12-03** Project scaffolded. Assets fetched (52 files, 11 MB); a remote sparse clone reproduces them byte for
  byte.
- **2026-12-03** kinematics, contract, tasks, expert written. Probes: top-down reach is rare; pitched pinch at 30 deg
  works. First expert runs: lift 8/8 but handover failing (left retreat out of reach at z 0.52; right approach 5 cm
  from the left hand). Fixed with the outboard rest, a horizontal pregrasp for the right hand at the handover,
  RETREAT 6.5 cm with fallbacks (back, flat back, up), grip heights 3 cm from the top and 4 cm from the bottom
  (handover TCP gap ~10-12 cm), and the per-line null-space target.
- **2026-12-03** CPU tests 18/18 (45 s). IK round-trip 80/80 (< 2 mm and < 1 deg, random joint vectors with a 10% margin
  inside the limits). Expert: 30/30 handover and 30/30 lift plans (seed 100). Every target is within the limits,
  with <= 6 deg per step on lines and 30 Hz smoothing elsewhere. The TCPs stay >= 11 cm apart outside the handover
  contact phases and >= 7 cm inside them (measured ~10 cm). Points on the two arms stay >= 6 cm apart, and every
  arm point is above the table. Handover plans take 14.5-15.6 s, lift plans 10.0-11.2 s; planning takes 3.4 s and
  0.9 s.
- **2026-12-03** Gripper collision-mesh check (STL vertices, fingers at the commanded opening): the first lift design
  put the inner finger through the back wall and the housing 1 cm into it, and the handover place left the finger
  corner 5 mm off the table. Fixes: grip tabs pinched 3 cm above the rim (tab 1.5 cm forward), totes 5-8 cm tall,
  a lift approach via a hover point 5 cm above the pregrasp (joint moves swept open fingers through the walls), and
  the right handover grip 5 cm above the bottom (baton 18-20 cm). Re-measured: 30/30 handover and 30/30 lift plans,
  fingers >= 1.5 cm above the table, no tote contact outside the pinched tab plane. Plans take 14.5-15.6 s and
  11.3-12.3 s; planning takes ~7 s and ~5 s on CPU. The solver chose flip=False every time (pitches 30/40 deg left,
  30/20 deg right). Tests: 20/20 (~2 min).
- **2026-12-03** import_urdf.py, scene.py, run_sim.py written (07's patterns: physx variant + convexDecomposition fix,
  experimental Articulation API). **Not run.**

## Known limits and open questions
- Arm-to-arm clearance tests use points (joint origins, wrist, TCP), not meshes; the gripper meshes are checked only
  against the table and the tote. The gripper housings at the handover (~10 cm
  apart, approaching from opposite sides) need a look in the GUI.
- Wrist/head camera orientation assumes ROS optical frames; the B0495 FOV is a guess.
- The ZED Mini is a box; its visual only matters for appearance, since the head camera is a USD camera at the frame.
- Drive gains (400/40 at import) are placeholders. Gravity sag and grip force are unmeasured, and the tote may
  need a higher squeeze effort.
- The URDF's mimic finger_joint2: check that the importer keeps it as a mimic. run_sim also sets it directly if it
  is a DOF.
- Only one instruction phrasing per task so far; stage 4 adds phrasings (seen/unseen split).
- The hand can be turned 180 deg about its approach axis (`flip`). The housing is asymmetric (it spans x -5.2 to
  +2.5 cm, and the camera is on +x), and `find_grip` takes the first flip that solves, without preferring one.
