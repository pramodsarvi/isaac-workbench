# HANDOFF: lekiwi_mobile_pick

State on 2026-12-03. Read `HISTORY.md` (decisions, timeline) and `README.md` too. Update this before you stop.

## Where it stands
| Stage | Status | Evidence |
|---|---|---|
| 1. Import + drive | code written, **not run in Isaac Sim** | `tools/fetch_assets.sh` (run OK on the Mac), `tools/import_urdf.py`, `scripts/run_sim.py --drive-to-table` |
| omni kinematics + controller | done, CPU-tested | `python -m pytest tests`: 30 passed (incl. constants re-derived from the URDF) |
| 2-5 | not started | README stages |

## Run it
```bash
source ../../env.sh
./tools/fetch_assets.sh && python tools/import_urdf.py
./run.sh --headless --drive-to-table --target banana --steps 1200
python -m pytest tests
```

## Next steps, in order (GPU box)
1. `python tools/import_urdf.py`: check it prints all 9 joints and no WARNING; note the USD path it writes.
2. `./run.sh --drive-to-table` (GUI). Check: robot on the floor (not sunk/floating: `omni_base.BASE_Z_ON_GROUND`),
   arm facing the table at yaw 0 (else fix `URDF_YAW_OFFSET`), print shows `REACHED`.
3. Check wheel spin signs: in `--base-mode wheels`, a pure `+wz` twist must turn the robot counter-clockwise and
   `+vx` drive it toward the arm side. If reversed, the importer flipped an axis: negate that wheel in `OmniKinematics`.
4. Measure scrub in `--base-mode wheels` (final error vs kinematic). If large, either keep kinematic driving for data
   collection or replace each wheel collider with roller spheres / anisotropic friction.
5. Measure the real robot front extent and set `scene.ROBOT_FRONT`; the arm's URDF zero pose may hit the table: pick
   a stowed `ARM_HOLD` in run_sim.py.
6. Push: `../../tools/push_stage.sh . "08_lekiwi_mobile_pick: stage 1 runs in Isaac Sim"`. Then stage 2 (IK + pick).

## Gotchas (do not re-learn)
- The URDF root is `base_plate_layer1-v5`; forward is its **+y** (arm side), not +x. `omni_base` handles it.
- Upstream back wheel is 2 cm further from the centre than the side wheels; use per-wheel lever arms, not 0.125.
- Arm joints are `continuous` (unlimited) in the URDF.
- Wheel meshes are 15.7 MB STLs each and a single rigid body: no rollers.
- `fetch_assets.sh`: a `--no-checkout` clone already has HEAD == SHA with an empty tree; the script always checks out.
- Objects are referenced from `../02_roarm_m2s_pick/assets/objects`: that dir must exist (it is in git).
- From 07: the URDF importer leaves the Physics variant unselected and writes convexHull colliders; import_urdf.py
  fixes both.
