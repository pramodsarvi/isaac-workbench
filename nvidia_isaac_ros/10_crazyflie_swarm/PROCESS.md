# How 10_crazyflie_swarm works

The **Crazyflie 2.1** is Bitcraze's open-hardware 27 g quadrotor (92 mm motor-to-motor). This project flies one or
more of them in Isaac Sim 6.1 with a controller structured like the real firmware, then flies 3-5 in formation.

```
Menagerie cf2.xml (MIT) ──► tools/import_mjcf.py ──► USD                         [written, unrun]
params (Foerster 2015) ──► mixer ◄──► controller (cascaded PID) ──► numpy RK4 tests   [done, CPU]
swarm: formations + Hungarian assignment + repulsion + waypoints                  [done, CPU]
sim_env / run_sim.py: N drones, wrench applied every physics step at 500 Hz       [written, unrun]
later: RL hover policy (Isaac Lab, ../common/locorl/ppo.py) ; ROS 2 / Crazyswarm2 interface
```

## 1. Model
`assets/robots/crazyflie/` is Menagerie's cf2 (one rigid body + free joint, 0.027 kg, identified inertia). It has
no rotors: thrust and moments act on the body. `params.py` adds motor geometry (X layout, firmware numbering
M1 front-right .. M4 front-left), thrust/torque coefficients and the 0.149 N per-motor limit.

## 2. Control (each physics step, per drone)
position error -> P -> velocity setpoint -> PI -> desired acceleration -> thrust vector gives collective thrust and
desired attitude (yaw from setpoint) -> SO(3) attitude error -> P -> body-rate setpoint -> PI -> angular
acceleration -> torque = J*alpha + w x Jw -> mixer (4 motor thrusts, saturation keeps roll/pitch first, drops yaw
first) -> wrench actually produced -> rotated to world -> `RigidPrim.apply_forces_and_torques_at_pos`.

## 3. Modes
- `--hover`: each drone holds 1 m above its spawn point.
- `--waypoints`: each drone loops a 0.8 m square around its spawn point (advance when within 8 cm for 0.3 s).
- `--formation`: take off, then line -> triangle -> circle -> V around the group centre. Slots are assigned by the
  Hungarian method; each drone gets a velocity setpoint toward its slot plus repulsion from neighbours closer than
  0.5 m; next shape after all slots are held for 4 s.

## 4. Tests (CPU)
`python3 -m pytest tests`: mixer round-trip and saturation; hover thrust = m g; recovery from a 0.4 rad / 3 rad/s
perturbation at 200 and 500 Hz to < 2 cm; wind rejection; waypoint square; yaw; formation spacing; assignment
optimality; 3-5 drone formation changes and a forced 4-way head-on swap without contact (< 0.12 m).

## Status
Stages 1-3 CPU-tested only; Isaac Sim import and flight not run yet.

## Phase D: indoor inventory scan
Goal (docs/REAL_WORLD_PLAN.md Phase D): 1-3 Crazyflies fly a route along warehouse shelves, photograph QR labels
and produce a stock report that diffs against the expected stock - the same report format as 08's LeKiwi shelf check.

```
config/warehouse.yaml ─► warehouse (shelves, faces, bays, labels, no-fly, pad, battery)
        │
        ▼
planner: per face & level a row of photo stations at `standoff`, yaw facing the face, spaced so every whole
         code is in >= 2 photos ─► tour (nearest face, boustrophedon rows) ─► N contiguous chunks (one per drone,
         balanced by time) ─► battery-sized sorties (takeoff..rows..return..land, budget = flight time x (1-reserve))
         ─► validate (every leg in the fence, clear of inflated shelves / no-fly, altitude limits)
        │
        ▼
runner (any backend): per drone takeoff / go_to / photo (settle, capture) / land; swap between sorties; staggered
         takeoffs; safety every tick: geofence + no-fly -> LAND ALL, low battery -> return home + re-queue photos,
         stuck -> return home, separation < 0.15 m -> LAND ALL; E-STOP = motors off
        │ photo + estimated pose
        ▼
perception: QRCodeDetectorAruco (+tiles, +crop/upscale/rectify retry) ─► centre pixel back-projected onto the
         shelf face plane ─► world xyz, face, bay ─► dedupe (same payload within 10 cm = same code)
        │
        ▼
inventory: per-bay diff vs expected (scanned bays only; unscanned = not_scanned), totals with 08's schema,
         JSON + markdown in reports/
```

### Backends
- **mock** (CPU): `MockSwarm` - the stage-1 numpy RK4 quadrotor + CascadedPID per drone. Commands are
  high-level-commander style (`go_to(pos, yaw, duration)`) turned into a moving carrot; the carrot position is
  tracked through `swarm.Avoidance` (repulsion between drones) plus velocity feed-forward. Yaw is interpolated along
  the shortest way over the move, so a 180 deg turn between opposite faces never hits the SO(3)-error singularity.
  Photos are rendered (`render.py`) from the true pose; the runner sees a noisy pose (2 cm, 0.01 rad), like a real
  estimator. Battery = flight seconds / flight_time_s (x `--drain`).
- **isaac** (GPU, unrun): `IsaacScanBackend` - same control code, wrench applied to RigidPrim bodies (like
  `sim_env`), shelf boxes + face quads textured with exactly the synthetic labels, one USD camera per drone.
- **cflib** (hardware, unverified): `CflibSwarm` - `high_level_commander.takeoff/go_to/land/stop`, Kalman estimator,
  logging x/y/z/yaw/vbat at 10 Hz; Lighthouse (absolute) or Flow deck (pad offset added). Photos from an
  `AIDeckStream` per drone (`AIDECK_HOSTS=ip1,ip2`).

### Numbers in the default map
640x480 60 deg camera, 12 cm codes at 0.55 m standoff -> 4.2 px/module; photo step 0.22 m; 216 photos over 4 faces
x 3 levels x 3.6 m. Estimated 662 s for 1 drone (3 sorties of ~180 s within the 202 s budget + 2 swaps), 341 s for
2, 180 s for 3 drones (one sortie each). The mock flies the 3-drone mission in 166 s sim time (~45 s wall) and its
report matches the map's ground truth (1 low, 1 missing, 1 unexpected; identical stickers counted per position).

## Language commands (VLA, written + CPU-tested, unrun)
A fine-tuned SmolVLA replaces the waypoint sequencer as the source of setpoints, at 10 Hz and for one drone. Per step: the env
renders a 256x256 top-down room image (markers, no-fly boxes, drone, altitude bar) -> `policy_server.py` returns
`(vx, vy, vz, yaw_rate)` -> `vla/safety.Governor` (validity, clip to half the controller limits, rate limit, fence/no-fly
look-ahead, altitude band; latched landing on breach, low battery, tilt, e-stop, 3 s link loss) -> `CascadedPID.update(vel_sp=..,
yaw_sp=..)` -> mixer. The governor reuses Phase D's map and thresholds (`WarehouseFence`). Takeoff/landing stay scripted. Demos come
from a scripted expert that routes around no-fly zones (`collect_vla_demos.py`, resumable); `evaluate_vla.py` compares expert and
VLA on seeds >= 1000 with Wilson intervals and governor statistics. See `docs/VLA.md`.
