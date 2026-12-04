# HISTORY: crazyflie_swarm

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands: `HANDOFF.md`.
Workbench-wide decisions: [../../HISTORY.md](../../HISTORY.md).

## Current process
- Stage 1-3 code is written; the numpy part is CPU-tested (32 pytest tests pass: mixer, hover, perturbation recovery
  at 200 and 500 Hz, wind rejection, waypoint square, yaw, formations, assignment, multi-drone avoidance, mission).
- Nothing has run in Isaac Sim yet (written on a Mac with no GPU).
- **Phase D (indoor drone inventory scan) app is written and CPU-tested** (27 more tests, 59 total): warehouse map,
  scan planner, synthetic photos + QR decode + dedupe, 08-compatible inventory report, mock backend on the numpy
  dynamics, mission runner with safety, CLI + web UI. Next for Phase D: `gpu/run_all.sh` on the GPU box (Isaac
  shelf scene + cameras), then real Crazyflies per HANDOFF's first-day checklist.
- **VLA layer (2026-12-04) written + CPU-tested** (kinematic stand-in and the real numpy CascadedPID in the loop): language task -> SmolVLA velocity
  setpoint -> always-on governor (Phase D fence / no-fly / battery rules) -> existing controller. Isaac, real drones, LeRobot, training: unrun. See `docs/VLA.md`.
- Next, on the GPU box, in order:
  1. `python tools/import_mjcf.py` -> check `logs/import_report.json` (one rigid body, mass 0.027).
  2. `./run.sh --hover --n 1 --headless --steps 5000` -> z_mean must settle at 1.03 m (spawn 0.03 + 1.0).
     If it flips or drifts: check angular-velocity frame/units (sim_env `w_body`) and the torque sign first.
  3. `--waypoints --n 3`, then `--formation --n 5`; min_dist printed must stay > 0.12 m.
  4. Tick stages 1-3 in README, push with `tools/push_stage.sh`.

## Decisions
- **2026-12-03 Asset: MuJoCo Menagerie `bitcraze_crazyflie_2` (MIT, whoenig, commit 79a68d4), bundled (1.2 MB).**
  Small, permissively licensed, values from Foerster 2015 system identification. Rejected: gym-pybullet-drones
  cf2x.urdf (no detailed mesh), Bitcraze CAD directly (no physics values).
- **2026-12-03 Actuation = body wrench via `RigidPrim.apply_forces_and_torques_at_pos(..., is_global=True)`.**
  Menagerie's cf2 has body-level thrust/moment actuators, not rotors, so we do the same: controller -> mixer
  (4 motor thrusts with saturation) -> back to the wrench the saturated motors produce -> rotate to world and apply
  at the CoM each physics step, batched over all N drones in one RigidPrim view. World frame chosen so we do not rely
  on the local-frame convention. Rejected: 4 per-rotor forces (yaw still needs a torque), PhysxForceAPI prims
  (per-prim USD writes), articulation (no joints). Going through the mixer keeps motor saturation realistic.
- **2026-12-03 Motor limit 0.149 N/motor (thrust/weight 2.25, gym-pybullet-drones / Foerster), not Menagerie's 0.35 N
  total cap.** Menagerie's cap (T/W 1.32) is conservative for the model's stability; the real CF2.1 with stock motors
  lifts ~2x its weight. Hover uses 44 % of max either way.
- **2026-12-03 Controller: firmware-style cascade (position P -> velocity PI -> attitude P -> rate PI), with
  Mellinger's thrust-vector attitude and SO(3) error.** Same loop structure as the Crazyflie firmware's PID, but
  no small-angle Euler mapping, and torque = J*alpha + w x Jw so gains are in 1/s, independent of inertia and PWM
  scaling (firmware gains cannot be copied 1:1). Gains: pos 2, vel 4 / I 2, att 10/10/5, rate 80/80/30 / I 20/20/5,
  tilt 25 deg, v_xy 1.0 m/s, v_z 0.8 m/s. Stable at 200 Hz and 500 Hz (tested). Single-rate loop (the firmware runs
  position at 100 Hz); simpler and fine at these bandwidths.
- **2026-12-03 Mixer saturation priority: roll/pitch > thrust > yaw.** Same idea as the firmware's power distribution
  (yaw authority is the weakest and least important for stability).
- **2026-12-03 Swarm: Hungarian slot assignment (min sum of squared distances, scipy; greedy fallback) + repulsive
  potential field with a small sideways term.** Assignment removes most crossings up front; the field handles the
  rest. Rejected for now: ORCA / velocity obstacles (more code, upgrade path if the field oscillates in Isaac),
  centralised trajectory planning (overkill for 3-5 drones). min_sep 0.25 m is a soft target: a forced 4-way head-on
  swap gets down to ~0.17 m, never below the 0.12 m contact distance.
- **2026-12-03 numpy RK4 dynamics for tests and tuning only.** Lets the controller and swarm be tested on a laptop;
  Isaac/PhysX is the real simulator.

- **2026-12-04 Phase D scope: QR labels on shelf faces, photographed by the drone, counted per bay.** Labels are
  QR with 08's payload format `SKU:<name>#<serial>` so the LeKiwi shelf check and the drone scan give comparable
  reports. Plus one `LOC:<bay>` code per bay to verify the bay mapping. Rejected: OCR of printed text (fragile at
  QVGA), RFID (extra hardware).
- **2026-12-04 Route = lawnmower per face and level, camera horizontal facing the face, fixed standoff.** One row of
  stations per shelf level at label height, stations spaced so every whole code is in >= 2 photos
  (spacing = 2u / views, u = half-footprint - code/2 - edge margin; checked with the real projection). Rows of a
  face are boustrophedon; faces in nearest-neighbour order. Rejected: gimbal / pitch (Crazyflie has none),
  continuous video while moving (motion blur, AI-deck bandwidth) - we stop and settle 1 s per photo.
- **2026-12-04 Standoff 0.55 m, 12 cm codes for a 640x480 60 deg camera.** Measured with cv2 5.1: the Aruco QR
  detector decodes from ~3 px/module with blur, so we plan for 4 px/module (4.2 here). The planner warns when the
  map's standoff exceeds what the camera + code size allow. AI-deck (324x244 gray) needs 20-30 cm codes at
  0.3-0.45 m - recommended one big code per bay, or a better camera.
- **2026-12-04 Transit: 2D A* on a 0.1 m grid at the current altitude; shelves treated as full height.** Altitude
  changes happen only at photo stations (free by construction). Never fly over shelves (downwash on stock, lost
  Lighthouse view). Grid inflation = drone radius 0.10 + clearance 0.20 m. Every leg validated before flight.
- **2026-12-04 Multi-drone: contiguous tour chunks per drone (balanced by time) + Avoidance at runtime.** Contiguous
  chunks keep drones in different aisles most of the time; swarm.Avoidance (min_sep 0.3 m) handles crossings;
  takeoffs staggered 3 s; pad spots 0.7 m apart. Mock 2- and 3-drone missions keep > 0.6 m. Rejected for now:
  time-slotted aisle reservations (more code; revisit if real drones meet in aisles).
- **2026-12-04 Battery: plan into sorties within flight_time x (1 - 25 % reserve), swap on the pad.** Each sortie's
  estimate includes the flight home and landing. At runtime a drone below 20 % or with < 1.5x the time needed to get
  home returns early; its unfinished photos are re-planned as a new sortie after the swap (not lost). The time model
  (legs at v_transit / v_scan, yaw rate, 1 s settle per photo) is within 10 % of the mock flights.
- **2026-12-04 Safety: LAND ALL on geofence / no-fly breach or separation < 0.15 m; E-STOP = motors off.** Geofence =
  bounds shrunk by 0.4 m (abort at half that), min/max altitude; labels below min_alt are reported unscannable, not
  flown. Unvisited bays are `not_scanned` and excluded from totals - never `missing`.
- **2026-12-04 Dedupe by payload + projected position (10 cm).** The code centre is back-projected with the
  estimated pose onto the shelf-face plane; same payload within 10 cm = same code. Keeps identical stickers on two
  boxes apart (0.22 m) while merging the 2-3 views of one code under 2 cm / 0.01 rad pose noise.
- **2026-12-04 Report = 08's schema + extra keys.** `diff`, `make_report`, `to_markdown`, `change_since`,
  `parse_label` copied (not imported) from 08 so both projects stay standalone; a test runs 08's own module on our
  report. Extra keys: robot, drones, bays (per bay rows), coverage, partial, mission, location_mismatch, events.
- **2026-12-04 Backends: mock = numpy dynamics + CascadedPID with high-level-commander semantics; real = cflib.**
  go_to(pos, yaw, duration) everywhere (the Crazyflie high-level commander's model), so the runner is
  backend-agnostic. Mock yaw is interpolated over the move, which also avoids the 180 deg SO(3)-error stall.
  cflib API taken from the installed cflib 0.1.27 source (high_level_commander takeoff/go_to/land/stop), never run on
  hardware. Positioning: Lighthouse recommended (absolute, cm), Flow deck v2 supported (pad offset, drift).
- **2026-12-04 Isaac: same shelves rendered to face textures by the synthetic renderer.** The Isaac scene uses the
  exact label layout the mock decodes, so mock and Isaac reports should match row for row. Unrun.

- **2026-12-04 Language-commanded flight: VLA outputs a velocity setpoint, the governor always clamps it, the existing controller flies.**
  SmolVLA predicts `(vx, vy, vz, yaw_rate)` at 10 Hz into `CascadedPID(vel_sp, yaw_sp)`. Reason: keeps the 500 Hz loop and the
  limits out of the model's reach. The governor reuses Phase D's fence, no-fly zones, altitude band and battery threshold
  (`WarehouseFence`) and lands (latched) on breach / low battery / tilt / 3 s of silence. Rejected: VLA at the rate-loop level;
  a `--no-safety` flag (none exists); letting the VLA take off / land (scripted instead).
- **2026-12-04 VLA observation = synthetic top-down render**, not the AI-deck stream (grayscale QVGA, no use for colour words);
  a real camera is future work. Single drone only; no cflib code written for the VLA path.
- **2026-12-04 Generic VLA modules copied from 09** (`protocol/runner/dataset/render.py`): no `common/vla_cmd` existed when started; a sibling WIP `common/vla_cmd` appeared mid-task and was not reused (3-D normalised locomotion command, camera-based, no governor/geofence; still changing).
- **2026-12-04 Honest framing:** the scripted expert already solves the task; the VLA's best case is to match it. We measure the gap.

## Timeline
- **2026-12-04** VLA layer written (`src/crazyflie_swarm/vla/`, `scripts/{collect_vla_demos,evaluate_vla,run_vla}.py`,
  `tools/to_lerobot.py`, `train_vla.sh`, `docs/VLA.md`, 2 test files). CPU only (kinematic stand-in and the real numpy
  CascadedPID); Isaac, real drones, LeRobot, training unrun.
- **2026-12-03** Scaffolded. Bundled Menagerie cf2 + SOURCE.md, wrote tools/import_mjcf.py (05_microduck pattern),
  params / mixer / dynamics / controller / swarm / sim_env, run_sim.py modes, 32 CPU tests passing. Not run in Isaac.

- **2026-12-04** Phase D: config/warehouse.yaml, src/crazyflie_swarm/scan/ (warehouse, camera, planner, render,
  perception, inventory, backends, runner, service, web, isaac_backend), scripts/scan_app.py, gpu/RUNBOOK.md +
  run_all.sh + scan_isaac.py, 27 new CPU tests (59 total pass). Mock web app ran a 2-drone mission to a report.
  Isaac and hardware unrun.

## Known limits and open questions
- Unverified Isaac API details: RigidPrim angular velocity units (assumed rad/s, world frame), whether the physics
  callback runs before each step, whether the MJCF importer adds an ArticulationRootAPI (we strip it).
- No rotor dynamics (motor time constant ~ 0.05 s in reality), no drag/downwash between drones, no ground effect.
- Phase D: no occlusion between drones in photos, no motion blur model, codes assumed flat on the face; QR
  decode on real AI-deck frames unknown; battery model is linear in flight time (real packs sag nonlinearly);
  cflib backend's speed() is a stub (photo settle relies on time + position).
- Yaw reaction sign per motor taken from Bitcraze's M1/M3 CCW convention; a sign flip would only invert yaw torque.
