# HISTORY: lekiwi_mobile_pick

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands: `HANDOFF.md`.
Workbench-wide decisions: [../../HISTORY.md](../../HISTORY.md).

## Current process
- Stage 1 code is written and CPU-tested (`python -m pytest tests`: 30 passed); **nothing has run in Isaac Sim**.
- Next, on the GPU box: `tools/fetch_assets.sh` -> `tools/import_urdf.py` -> `./run.sh --drive-to-table` in both
  base modes; then fix ROBOT_FRONT / wheel signs / spawn height from what is seen (HANDOFF.md steps).
- Then stage 2: reuse 07's IK on the LeKiwi arm chain and add a scripted pick.

## Decisions
- **2026-12-03 Robot model = upstream SIGRobotics-UIUC/LeKiwi URDF pinned at efa608d, fetched not committed.** It uses
  the LeRobot motor names (JOINT_NAMES.md), so sim and real joint dictionaries match. The URDF dir is ~58 MB (three
  15.7 MB wheel STLs), over what belongs in git; `tools/fetch_assets.sh` sparse-clones it at the SHA, and only
  `SOURCE.md` is committed. Rejected: decimating and committing meshes (diverges from upstream, licence notice anyway).
- **2026-12-03 Omni geometry derived from the URDF, per wheel, not LeRobot's constants.** FK on the URDF + wheel mesh
  bounding boxes give r = 0.0508 m (4-inch wheel) and lever arms 0.1223 / 0.1422 / 0.1222 m (left/back/right); LeRobot
  uses r = 0.05, base radius 0.125 for all three. The URDF back wheel sits 2 cm further out, so a single radius would
  make pure rotation drift. Constants live in `omni_base.py`; a test re-derives them from the URDF when fetched.
- **2026-12-03 Body frame x = URDF +y.** The arm and front camera are on URDF +y, the back wheel on -y. The controller
  works in a conventional x-forward body frame and the scene applies a -90 deg yaw offset to the root prim.
- **2026-12-03 Default base mode is kinematic (integrate the twist, set the root pose), wheels spin for show.** The
  upstream wheel is one rigid mesh with no free rollers, so friction-driven sideways motion will scrub. A physics
  `--base-mode wheels` exists to measure that. Rejected for stage 1: modelling rollers (stage-2+ work if needed).
- **2026-12-03 Objects reused from 02 by relative path, not copied.** Same catalog (YCB, CC BY 4.0) means the same
  names and phrasings later for eval splits; no duplicate binaries.
- **2026-12-03 Low table (top 0.15 m).** shoulder_pan sits ~0.15 m above the floor; SO-101 reach is ~0.28 m, so
  objects 6-14 cm behind the table edge with the robot 3 cm from it are within reach. Revisit in stage 2 with IK.

## Timeline
- **2026-12-03** Project scaffolded. Stage 1 written: fetch/import tools, omni kinematics + go-to-pose controller,
  scene and `--drive-to-table` demo, CPU tests (30 passed), docs. Not run in Isaac Sim (no GPU on this machine).

## Known limits and open questions
- Arm joints are `continuous` in the URDF (no limits). Stage 2 must add SO-101 limits (07's contract) after matching
  zero offsets.
- Wheel rollers not modelled (see decisions). ROBOT_FRONT (0.16 m) is an estimate.
- Importer joint/prim names and drive units are unverified until import runs.
