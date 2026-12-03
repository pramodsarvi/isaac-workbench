# HISTORY: crazyflie_swarm

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands: `HANDOFF.md`.
Workbench-wide decisions: [../../HISTORY.md](../../HISTORY.md).

## Current process
- Stage 1-3 code is written; the numpy part is CPU-tested (32 pytest tests pass: mixer, hover, perturbation recovery
  at 200 and 500 Hz, wind rejection, waypoint square, yaw, formations, assignment, multi-drone avoidance, mission).
- Nothing has run in Isaac Sim yet (written on a Mac with no GPU).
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

## Timeline
- **2026-12-03** Scaffolded. Bundled Menagerie cf2 + SOURCE.md, wrote tools/import_mjcf.py (05_microduck pattern),
  params / mixer / dynamics / controller / swarm / sim_env, run_sim.py modes, 32 CPU tests passing. Not run in Isaac.

## Known limits and open questions
- Unverified Isaac API details: RigidPrim angular velocity units (assumed rad/s, world frame), whether the physics
  callback runs before each step, whether the MJCF importer adds an ArticulationRootAPI (we strip it).
- No rotor dynamics (motor time constant ~ 0.05 s in reality), no drag/downwash between drones, no ground effect.
- Yaw reaction sign per motor taken from Bitcraze's M1/M3 CCW convention; a sign flip would only invert yaw torque.
