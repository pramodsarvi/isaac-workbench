# HISTORY: micro_duck

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date.
Workbench-wide decisions: [../HISTORY.md](../HISTORY.md).

## Current process (as of 2026-12-02)
Imported and simulated on the A100 box in the workbench's `env_isaacsim` (not via `setup_gpu.sh`, which builds its own venv):
`python scripts/import_urdf.py` then `python scripts/run_tricks.py --headless --trick show`. The full 35 s show ran in PhysX
without a fall (base height 0.124-0.164 m). Not yet run: Isaac Lab walking training (`setup_lab.sh`, `train.sh`) and the ROS 2 runner.

## Decisions
- **2026-12-02 Select the `Physics` variant = physx after import and clear previous output.** The Isaac Sim 6.1 importer leaves it unselected (no articulation root) and never overwrites (`robot_1/`...). USD path is now `assets/usd/micro_duck/robot/robot.usda` (scripts, lab_env, README updated).
- **2026-12-02 Open Duck Mini v2 (Apache-2.0, apirrone/Open_Duck_Mini) as the robot**, assets bundled under `assets/`.
- **2026-12-02 Trick poses and gains validated in a throwaway MuJoCo run** (stand: hip pitch -0.63/+0.63, knee 1.37, ankle -0.79; kp 6, kd 0.2, torque cap 3.5 N·m; show stays upright, min uprightness 0.986). Squat ankle compensation 0.5 found by sweep. PhysX may differ: retune if it wobbles.
- **2026-12-02 Walking trained with Isaac Lab, self-contained PPO** (velocity-command DirectRLEnv, 10 leg joints learned, 42-dim observation) with headless train/play scripts.
- **2026-12-02 Plain Isaac Sim policy runner with ROS 2 `/cmd_vel`** for deployment without Isaac Lab.

## Timeline
- **2026-12-02** First Isaac Sim run: import OK after the variant fix; `show` trick sequence completed upright in PhysX (min base_z 0.124 m during the curious-look/squat part).
- **2026-12-02** `cf5cedb` project added (tricks, importer, ROS 2 hooks). `c6f9545` Isaac Lab walking env, PPO, headless scripts. `7774476` plain policy runner with `/cmd_vel`.

## Known limits and open questions
- Walking training, ROS 2 runner and PhysX gain retuning (the MuJoCo-derived gains held up in the show) are unrun/unchecked.

- **2026-12-02 Training pipeline finalised (unrun, authored on a Mac without GPU).** Project moved to `nvidia_isaac_ros/`; PPO + loop shared in `nvidia_isaac_ros/common/locorl`; one launcher `common/run_training.sh` (checks, assets, preflight, quick run, resumable full run, eval/export) with failure handling listed in `nvidia_isaac_ros/TRAINING_PLAN.md`. Order chosen by the user: duck first, then navbot.
- **2026-12-02 Sim-to-real features added (unrun).** Domain randomisation (friction, mass, actuator gains, pushes, motor strength, 20 ms action delay, sensor noise) and procedural terrain with a curriculum, shared in `common/locorl/{randomization,terrain}.py`, on by default. Each can be switched off (`--no-dr`, `--no-terrain`) and the launcher drops them automatically if they fail preflight. Reason: user asked for sim-to-real robustness and terrain before any real-robot attempt.
- **2026-12-02 Renamed micro_duck -> open_duck_mini_v2** (folder `03_open_duck_mini_v2`, package `open_duck_mini`, USD `assets/usd/open_duck_mini/`). The user pointed out the robot here is the community Open Duck Mini v2 (apirrone), not Hugging Face/Pollen's Microduck, which gets its own project (05). Older entries above keep the old name. Re-run `scripts/import_urdf.py` on the GPU box: the USD output path changed.

## Language-commanded VLA (added 2026-12-04)
- **2026-12-04 Decision: the VLA commands velocity, not joints.** SmolVLA (camera + 12-d state + instruction) outputs a normalised (vx, vy, yaw) command at 10 Hz; the existing RL walking policy tracks it unchanged. Reason: the RL policy is already the robust low-level controller, and a velocity-command interface keeps the VLA's action space tiny (3-d) and transferable. Rejected: VLA emitting joint targets (a 10-16 DoF high-rate regression problem the RL policy already solves).
- **2026-12-04 Shared code in `../common/vla_cmd`** (spec, language, expert, kinsim mock, episode scoring, rollout, http, lerobot_convert, serve, lab_env, cli); this project adds only `src/*/vla.py` (limits + env glue), `scripts/vla_*.py`, `tools/to_lerobot.py`, `train_vla.sh`, `tests/test_vla.py`, `VLA.md`. Scripts are named `vla_*` because `train.py`/`play.py` already mean the RL stack here.
- **2026-12-04 Evidence level: CPU only.** Shared tests: 29 pass; project tests: 4 pass. These use a kinematic mock (`--backend kin`). Isaac env, demo collection, LeRobot conversion, SmolVLA training, serving and evaluation are all **unrun**; no success rate for any VLA exists. RL walking policy not trained yet, so even the data collection stage is blocked.
- Open: camera/ball attachment in Isaac Lab (`vla_cmd/lab_env.py`), `--policy.empty_cameras=2` for one camera, the 10 Hz / chunk 5 settings. See `VLA.md` "Unverified".
