# HANDOFF: microduck

State on 2026-12-02. Read `HISTORY.md` and `README.md` too.

## Where it stands
- Done on the Mac (no GPU): model fetched (pinned `e3b30dd`), MuJoCo check passes, gains derived from upstream's BAM model.
- Written, **never run**: `scripts/import_mjcf.py`, `scripts/run_sim.py`, `../common/isaac_ros2.py`.

## Next steps, in order
1. On the GPU box: `./prepare.sh`. Read `logs/import_report.json` if it fails: which importer API worked, missing joints, mass.
2. If the stand check mismatches MuJoCo: compare mass, joint list, foot collision (only the soles collide in `robot_walk.xml`),
   drive units (USD angular drives are per degree; the scripts convert).
3. `./run.sh --ros2 --steps 0` and check topics with `ros2 topic list` / `ros2 topic echo /joint_states`. Fix failing
   interfaces one by one (each is built separately; the log names the failing one).
4. Walking RL: add `src/microduck/lab_env.py` modelled on `../03_open_duck_mini_v2/src/open_duck_mini/lab_env.py`, with REAL gains,
   metal-gear torque caps, action delay 3-6 physics steps, and add `microduck` to `common/run_training.sh` + `common/preflight.py`.

## Gotchas
- Meshes are CC BY-NC-SA: never commit `assets/mjcf/` or `assets/usd/` (git-ignored). Regenerate with `scripts/fetch_model.py`.
- Do not train or judge balance with `--gains demo`.
- Do not pip-install into the Isaac Sim conda env; MuJoCo lives in `../../.venv-mujoco` (prepare.sh creates it).
- Bumping upstream: change `COMMIT` in `model.py`, re-run `prepare.sh`; `check_model.py` fails loudly if joints or HOME changed.
