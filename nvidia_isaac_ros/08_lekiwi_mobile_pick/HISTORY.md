# HISTORY: lekiwi_mobile_pick

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands: `HANDOFF.md`.
Workbench-wide decisions: [../../HISTORY.md](../../HISTORY.md).

## Current process
- **Phase C app (fetch & inventory) is written and CPU-tested** (`python -m pytest tests`: 100 passed = 30 stage-1 +
  70 new); the mock app was run through the web UI (fetch lemon + QR inventory of shelf A, both `success`).
  **Nothing has run in Isaac Sim or on a real LeKiwi.**
- Next, on the GPU box: `gpu/run_all.sh` (fetch -> import -> drive-to-table in both base modes -> app end to end in
  sim); fix spawn height / wheel signs / ROBOT_FRONT / arm mount from what is seen (HANDOFF, gpu/RUNBOOK.md).
- Next with hardware: HANDOFF "First day with hardware" (axis signs, units, gripper thresholds, odometry drift).
- Then stage 3 (mobile pick demos) and 4 (SmolVLA with a 9-D base+arm action): plan in gpu/RUNBOOK.md.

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

- **2026-12-04 Phase C app lives in 08, not in a new project.** The plan's repo-structure note suggests a separate
  app dir, but the app is tightly bound to 08's base kinematics, scene and URDF frames; a second project would only
  re-export them. Layout follows 12 (robot/, app/, gpu/), plus nav/.
- **2026-12-04 12's code is mirrored, not imported.** 12's `robot/base.py`, `safety.py`, `service.py`, `web.py` are
  RoArm-specific (4 joints, roarm.kinematics) and were being edited by another agent; importing them would tie 08 to a
  moving target. Patterns (latched e-stop, reject-not-clip, heartbeat watchdog thread, threaded=False for Isaac,
  queue + status + stdlib web UI, JSONL run log) are re-written with attribution comments.
- **2026-12-04 One analytic clearance function for planner, geofence and tests.** `RoomMap.clearance(xy)` = signed
  distance to the bounds polygon, thick walls and furniture boxes. The A* grid is sampled from it and the safety
  layer checks the footprint circle (r = 0.17 m) with it, so the planner and the fence cannot disagree. Rejected:
  a rasterised occupancy image as the source of truth (discretisation lets paths clip corners the fence rejects).
- **2026-12-04 A* with a soft clearance cost + straight docking.** Cells need clearance >= robot radius (hard); cells
  closer than radius + 0.12 m cost extra. Places have a free-space standoff pose; the last approach to the furniture
  (where the soft margin cannot hold) is a slow straight `dock` move, still under the geofence. The dock pose is
  `scene.pregrasp_pose` generalised to any yaw (a test checks they agree).
- **2026-12-04 Base safety = speed caps + predictive geofence + watchdog + deadman.** Twist clamped to 0.25 m/s,
  1.2 rad/s, then the 4 rad/s wheel cap; the footprint now and 0.4 s ahead must stay legal (moving away from an
  obstacle you are already too close to is allowed, for odometry drift); no executor heartbeat for 1 s -> latched
  e-stop; any twist expires after 0.5 s (matches the LeRobot host's watchdog). It is a software fence on odometry,
  not a bumper: documented.
- **2026-12-04 Odometry only, drift acknowledged.** LeRobot's LeKiwi reports a body twist from wheel speeds and no
  pose; we integrate it. The mock has a drift model (scale, yaw bias, noise); a test shows 3 % scale + yaw bias leaves
  centimetres to decimetres of error after one room crossing. Mitigation now: operator "Robot is at home" re-anchor,
  short docks. Later: QR/AprilTag place markers (the camera already decodes QR) or Nav2 + AMCL with a lidar
  (`Nav2Navigator` hook, `export_nav2_map`).
- **2026-12-04 Real backend written against lerobot main @ 56d1c5b source (pyproject 0.7.1, unreleased; latest tag v0.7.0 has the same LeKiwi keys/units), not memory.** Keys `arm_*.pos`,
  `x.vel`/`y.vel` m/s, `theta.vel` deg/s; arm in degrees with the host's default `use_degrees=True`, gripper 0..100;
  host watchdog 500 ms, `connection_time_s` default 30 s (must be raised). Axis directions vs our body frame and
  the per-joint zero offsets are unverified: config knobs (`invert_*`, `arm_offset_deg`) + HANDOFF checks. LeRobot's
  wheel matrix equals our URDF-derived J with every row negated (same body frame, opposite wheel sign convention).
- **2026-12-04 Pick = 07's IK expert on an estimated arm mount.** `so101_vla.expert.solve/chain` (07's URDF) in the
  SO-101 base frame; LeKiwi body -> base_link mount (x 0.067 from the URDF, z 0.10 estimated) in config/app.yaml.
  VLA hook = 07's policy server `/act` (arm only, 6-D); base+arm 9-D VLA is stage 4.
- **2026-12-04 Inventory = QR labels `SKU:<name>#<serial>`, decoded from pixels on every backend.** One serial per
  box makes counts exact; the mock renders real QR codes so the tests exercise cv2 decoding. Whole-frame
  `detectAndDecodeMulti` missed one of five codes in the mock frame; overlapping tiles fixed it. Table-object
  detection stays a hook (mock ground truth, room.yaml layout for sim/real, VLM label hook) - real visual object
  localisation is future work, and the docs say so.
- **2026-12-04 Kitchen table = a low table (0.15 m), same as the stage-1 scene.** The SO-101 on LeKiwi reaches about
  0.25-0.35 m above the floor; a real 0.75 m kitchen table is out of reach. Use a coffee table / low shelf for the
  demo, or raise the arm mount later.
- **2026-12-04 run.sh sourced `../env.sh` (wrong: env.sh is two levels up); fixed to `../../env.sh`** and given
  `--app` / `--e2e` modes.
- **2026-12-06 Added `scripts/chat_sim.py` (interactive text instructions with the Isaac GUI open), copied from the
  07 pattern** (stdin thread + `logs/chat.fifo`, loop keeps stepping the sim while idle). Reuses the existing sim backend,
  rule-based parser, Executor and FetchApp(threaded=False); `--policy vla` just sets the executor policy (07 server for
  the arm pick). There is no free-text understanding: a small command grammar (parser.py) decides the task. Logic is in
  `app/chat.py` (CPU-tested, `tests/test_chat.py`); `FetchApp.cancel()` added so 'stop' aborts without latching the
  e-stop and works from the reader thread while the main thread is inside run_task. 'reset' puts the robot home but
  does not respawn objects (no sim object reset exists). CPU tests 120 passed, 1 skipped. The Isaac script is unrun.

## Timeline
- **2026-12-03** Project scaffolded. Stage 1 written: fetch/import tools, omni kinematics + go-to-pose controller,
  scene and `--drive-to-table` demo, CPU tests (30 passed), docs. Not run in Isaac Sim (no GPU on this machine).
- **2026-12-04** Phase C (REAL_WORLD_PLAN) fetch & inventory app built in this project: robot backends (mock / Isaac /
  LeRobot LeKiwiClient) behind a safety layer, room map + A* + GoToPose navigation with docking, rule-based parser on
  02's catalog, executor (navigate -> look -> pick -> return -> hand over; QR inventory with report diff), web UI,
  gpu/RUNBOOK.md + resumable gpu/run_all.sh, docs. CPU tests 100 passed (70 new). Mock web app run: fetch lemon
  37.6 s, shelf A inventory 32.3 s (1 missing, 1 low, 1 unexpected), e-stop latched from the UI. Sim + real unverified.
  Review fixes the same day: heartbeat around slow steps (IK planning took 0.49 s with no kick - a real-clock test
  with a 0.35 s watchdog now passes), arm stowed before any base motion, sim grasp check cached on the main thread,
  ZMQ client access serialised for e-stop from other threads, run_all.sh step 3 matched "NOT REACHED" as success.

## Known limits and open questions
- Arm joints are `continuous` in the URDF (no limits). Stage 2 must add SO-101 limits (07's contract) after matching
  zero offsets.
- Wheel rollers not modelled (see decisions). ROBOT_FRONT (0.16 m) is an estimate.
- Importer joint/prim names and drive units are unverified until import runs.
- App: arm mount z, sim camera pose, sim QR texture rendering, physics grasp in the room scene, LeRobot axis signs,
  arm zero offsets and gripper "empty" threshold are all unverified (HANDOFF). Table objects are not detected
  visually yet (hooks only). No localisation beyond odometry.
