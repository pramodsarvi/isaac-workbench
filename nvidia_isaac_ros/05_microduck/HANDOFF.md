# HANDOFF: microduck

State on 2026-12-05. Read `HISTORY.md` and `README.md` too.

## UPDATE 2026-12-05: import and stand verified in Isaac Sim
`./prepare.sh` ran end to end on the RTX 6000 Ada box: import OK (15 bodies, mass 0.7372 kg = MuJoCo), stand 10 s matches MuJoCo (trunk z 0.116 m). Next steps 1-2 below are done; continue at step 3 (ROS 2) or 4 (walking RL, needs Isaac Lab). `run.sh` still sources `../env.sh` (broken path); use `source ../../env.sh && python scripts/run_sim.py` until fixed.

## Where it stands
- Done on the Mac (no GPU): model fetched (pinned `e3b30dd`), MuJoCo check passes, gains derived from upstream's BAM model.
- Written, **never run**: `scripts/import_mjcf.py` (6.1 `MJCFImporter` API, checked against IsaacSim source), `scripts/run_sim.py`,
  `scripts/find_isaac_asset.py`, `../common/isaac_ros2.py` (node names and IMU API checked against 6.1 source).
- Written, unrun: `src/microduck/lab_env.py`, `scripts/train.py`, `scripts/play.py`, microduck target in `../common/run_training.sh`.
- Done + CPU-tested: `src/microduck/velocity_task.py` = Pollen's walking reward/commands/curricula/obs (`tests/test_velocity_task.py`).

## Next steps, in order
1. On the GPU box: `./prepare.sh`. Read `logs/import_report.json` if it fails: which importer API worked, missing joints, mass.
2. If the stand check mismatches MuJoCo: compare mass, joint list, foot collision (only the soles collide in `robot_walk.xml`),
   drive units (USD angular drives are per degree; the scripts convert).
3. `./run.sh --ros2 --steps 0` and check topics with `ros2 topic list` / `ros2 topic echo /joint_states`. Fix failing
   interfaces one by one (each is built separately; the log names the failing one).
4. Walking RL (written, unrun): `../common/run_training.sh microduck` does prepare -> preflight (fallbacks `--no-contacts`,
   `--no-terrain`, `--no-dr`) -> 50-iter quick run -> 3000 iters -> eval at 5 commands + export. Watch the log line extras:
   `track_lin`/`track_ang` should rise toward 1, `iter_curr` drives curricula (standing %, head ranges, action-rate, CoM).
5. Most likely preflight failures and fixes: contact sensor prim regex (`/Robot/.*ankle_.*` vs where the importer nested the
   bodies; falls back to height-based contact), `randomize_rigid_body_mass(recompute_inertia=...)` /
   `randomize_joint_parameters` param names in this Isaac Lab version (falls back to `--no-dr`), root body not `trunk_base`
   (printed; obs then use the root frame).

## Gotchas
- Meshes are CC BY-NC-SA: never commit `assets/mjcf/` or `assets/usd/` (git-ignored). Regenerate with `scripts/fetch_model.py`.
- Do not train or judge balance with `--gains demo`.
- Do not pip-install into the Isaac Sim conda env; MuJoCo lives in `../../.venv-mujoco` (prepare.sh creates it).
- Bumping upstream: change `COMMIT` in `model.py`, re-run `prepare.sh`; `check_model.py` fails loudly if joints or HOME changed.

## UPDATE 2026-12-04: language-commanded VLA (read VLA.md)
Written, **never run in Isaac**: instruction -> SmolVLA -> (vx, vy, yaw) -> existing RL walking policy. RL walking policy not trained yet; commands go through `env.cmds.twist`.
CPU-tested only on a mock (`python scripts/vla_evaluate.py --backend kin --policy scripted`; `python -m pytest tests/test_vla.py` and `../common/vla_cmd/tests`).
Next on the GPU box: (1) make sure the RL policy exists; (2) `python scripts/vla_evaluate.py --headless --policy scripted --episodes 20` to shake out `vla_cmd/lab_env.py` (camera/ball/reset API fixes expected); (3) collect, convert, `./train_vla.sh start`, serve, evaluate (`--policy scripted`/`zero`/`server`, and `--split heldout`). Gotcha: run pytest per project dir (two `test_vla.py` files share a basename).
