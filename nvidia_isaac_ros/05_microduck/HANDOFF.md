# HANDOFF: microduck

State on 2026-12-02. Read `HISTORY.md` and `README.md` too.

## Where it stands
- Done on the Mac (no GPU): model fetched (pinned `e3b30dd`), MuJoCo check passes, gains derived from upstream's BAM model.
- Written, **never run**: `scripts/import_mjcf.py` (6.1 `MJCFImporter` API, checked against IsaacSim source), `scripts/run_sim.py`,
  `scripts/find_isaac_asset.py`, `../common/isaac_ros2.py` (node names and IMU API checked against 6.1 source).
- Done + CPU-tested: `src/microduck/velocity_task.py` = Pollen's walking reward/commands/curricula/obs (`tests/test_velocity_task.py`).

## Next steps, in order
1. On the GPU box: `./prepare.sh`. Read `logs/import_report.json` if it fails: which importer API worked, missing joints, mass.
2. If the stand check mismatches MuJoCo: compare mass, joint list, foot collision (only the soles collide in `robot_walk.xml`),
   drive units (USD angular drives are per degree; the scripts convert).
3. `./run.sh --ros2 --steps 0` and check topics with `ros2 topic list` / `ros2 topic echo /joint_states`. Fix failing
   interfaces one by one (each is built separately; the log names the failing one).
4. Walking RL: add `src/microduck/lab_env.py` that feeds Isaac Lab data into `velocity_task.py` (actor 61 / critic 76 obs,
   `train(..., critic_dim=76, ppo=PPOCfg(hidden=(512,256,128), init_std=1.0, lr=1e-3, entropy_coef=0.01, desired_kl=0.01,
   clipped_value_loss=True))`), with REAL gains,
   metal-gear torque caps, action delay 3-6 physics steps, and add `microduck` to `common/run_training.sh` + `common/preflight.py`.

## Gotchas
- Meshes are CC BY-NC-SA: never commit `assets/mjcf/` or `assets/usd/` (git-ignored). Regenerate with `scripts/fetch_model.py`.
- Do not train or judge balance with `--gains demo`.
- Do not pip-install into the Isaac Sim conda env; MuJoCo lives in `../../.venv-mujoco` (prepare.sh creates it).
- Bumping upstream: change `COMMIT` in `model.py`, re-run `prepare.sh`; `check_model.py` fails loudly if joints or HOME changed.
