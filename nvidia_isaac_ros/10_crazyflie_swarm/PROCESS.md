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
