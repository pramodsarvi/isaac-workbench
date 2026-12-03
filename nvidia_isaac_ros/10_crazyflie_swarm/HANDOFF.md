# HANDOFF: crazyflie_swarm

## Status (2026-12-03)
Stages 1-3 written; CPU tests pass (`python3 -m pytest tests`, 32 tests, ~45 s, needs numpy/scipy/pytest).
Nothing run in Isaac Sim yet.

## Next steps
1. GPU box: `source ../../env.sh && python tools/import_mjcf.py` (check `logs/import_report.json`).
2. `./run.sh --hover --n 1 --headless --steps 5000`; then `--waypoints --n 3`; then `--formation --n 5`.
3. If good: tick README stages, add HISTORY entry, `tools/push_stage.sh nvidia_isaac_ros/10_crazyflie_swarm "..."`.
4. Stage 4: Isaac Lab direct env with the same wrench action path (actions = normalised thrust + body rates).

## Gotchas
- If the import fails or the USD body path is odd, `--primitive` gives a box stand-in with identical mass/inertia.
- If the drone flips at takeoff: angular velocity units/frame (`sim_env.on_physics_step`, `w_body`) or torque sign.
  Quick check: command a small roll torque only and see which side drops.
- Mesh origin: cf2.xml puts the body at z=0.1 with geoms around the origin; spawn z=0.03 assumes the origin is the
  CoM near the frame centre - raise the spawn if the legs intersect the ground.
- Physics 500 Hz with rendering 50 Hz; at 200 Hz the controller is still stable (tested in numpy).
