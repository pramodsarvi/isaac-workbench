# HANDOFF: so101_vla

State on 2026-12-03. Read `HISTORY.md` and `README.md` too. Update this before you stop.

## Where it stands
| Stage | Status | Evidence |
|---|---|---|
| 1. Import + FK | scripts written, **not run** | `tools/import_urdf.py`, `tools/check_fk.py` |
| Contract + kinematics | done, CPU-tested | `python -m pytest tests` 5/5 |
| 2-4 code | written, reviewed, **not run**: sim_env, collect_demos, to_lerobot, policy_server, evaluate, train.sh, eval.sh | expert CPU-tested 57+/60 layouts |
| 5. pi0.5, GR00T N1.7 | code written (`POLICY=pi05|groot`), **not run**; batch sizes are estimates | `train.sh`, `policy_server.py` |
| 6-7 | not started | README stages |

## Next steps, in order (GPU box)
0. `tools/setup_vla_venv.sh` (prints the three policy classes); `../../.venv-vla/bin/hf auth login` and accept the
   google/paligemma-3b-pt-224 license (pi0.5) before training pi0.5.
1. `source ../../env.sh && python tools/import_urdf.py` (prints the USD path; fix it in `tools/check_fk.py` if it differs).
2. `python tools/check_fk.py` -> expect < 2 mm. Check which tool axis points along the jaws; adjust `ik(pitch=...)`.
3. `./run.sh tools/check_camera.py`: look at logs/check_camera_*.png. Fix `scene.add_wrist_camera` rotation if needed.
4. `./run.sh --episodes 5` (GUI) then `evaluate.py --policy expert`: if grasps miss, tune in this order:
   a. sag: compare `sim.q()` with `sim.target` while holding a pose; if they differ by > 0.3 deg the drive units differ
      from Isaac Lab's (N*m/rad) and `sim_env.GRAVITY_FF`/`STIFFNESS` need adjusting;
   b. `expert.JAW_ROLL_OFFSET` (jaws closing on edges: try pi/2); c. `GRASP_Z`; d. `GRIPPER_CLOSED`/`GRIPPER_EFFORT`.
5. Demos -> to_lerobot -> `./train.sh start` -> `./eval.sh` (README "Run"). Record each result in the README table.
6. Push after each stage: `../../tools/push_stage.sh . "07_so101_vla: ..."`.

## Gotchas (do not re-learn)
- GR00T in LeRobot 0.7.0 is N1.7 only; `--policy.base_model_path=nvidia/GR00T-N1.7-3B`, embodiment `new_embodiment`.
- pi0.5's `--policy.pretrained_path` loads weights only: n_action_steps / empty_cameras must stay explicit (train.sh does).
- `reset(seed=k)` re-seeds the env RNG: eval episode k is always the same layout and colour. collect_demos refuses
  seeds >= 1000 and to_lerobot asserts none slipped in.
- The policy server speaks LeRobot units; the sim side converts with contract.sim_to_lerobot / lerobot_to_sim.
- LeRobot moved `predict_action` between releases; the server tries both import paths.
- LeIsaac needs Isaac Sim 5.1; do not install it into env_isaacsim (6.1). Read it for numbers only.
- Two limit tables exist (URDF vs LeIsaac): IK uses the URDF's, LeRobot units use LeIsaac's (see SOURCE.md).
- IK: top-down grasps fail at the far/high edge; let the expert tilt the approach there.
