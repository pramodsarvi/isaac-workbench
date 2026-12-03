# HANDOFF: so101_vla

State on 2026-12-03. Read `HISTORY.md` and `README.md` too. Update this before you stop.

## Where it stands
| Stage | Status | Evidence |
|---|---|---|
| 1. Import + FK | scripts written, **not run** | `tools/import_urdf.py`, `tools/check_fk.py` |
| Contract + kinematics | done, CPU-tested | `python -m pytest tests` 5/5 |
| 2-7 | not started | README stages |

## Next steps, in order (GPU box)
1. `source ../../env.sh && python tools/import_urdf.py` (prints the USD path; fix it in `tools/check_fk.py` if it differs).
2. `python tools/check_fk.py` -> expect < 2 mm. Check which tool axis points along the jaws; adjust `ik(pitch=...)`.
3. Stage 2: copy `02_roarm_m2s_pick/src/roarm/{scene,sim_env}.py` patterns: table, 3 cubes, bowl, front + wrist cameras
   (`wrist_camera_link` from the URDF), gains 17.8/0.6 via `Articulation.set_dof_gains`.
4. Push after each stage: `../../tools/push_stage.sh . "07_so101_vla: ..."`.

## Gotchas (do not re-learn)
- LeIsaac needs Isaac Sim 5.1; do not install it into env_isaacsim (6.1). Read it for numbers only.
- Two limit tables exist (URDF vs LeIsaac): IK uses the URDF's, LeRobot units use LeIsaac's (see SOURCE.md).
- IK: top-down grasps fail at the far/high edge; let the expert tilt the approach there.
