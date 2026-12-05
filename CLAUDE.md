# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

All Isaac Sim project work happens in this repo (`/root/isaac-workbench`, remote `origin` = GitHub, branch `main`).
The Isaac Sim source checkout at `/root/IsaacSim` is reference only (skills, docs); do not put project work there.

## Resuming work
Read [HISTORY.md](HISTORY.md) (index + cross-project decisions) and the project's own `HISTORY.md` first: decisions with reasons,
the timeline and the current process. Add a dated entry to the project's `HISTORY.md` for every decision, finished stage or
change of direction, and keep its "Current process" up to date. New projects get one from the template.
Each project may have a `HANDOFF.md` with current status, next steps and gotchas; read it too
(e.g. [nvidia_isaac_ros/02_roarm_m2s_pick/HANDOFF.md](nvidia_isaac_ros/02_roarm_m2s_pick/HANDOFF.md)). Update it before you stop.
Each project's `PROCESS.md` explains its pipeline end to end. Most code is CPU-tested only; HISTORY/HANDOFF say what has
actually run in Isaac Sim, on the GPU or on hardware. Do not claim something works beyond that.

## Environment
- `source env.sh` → conda env `env_isaacsim` (Python 3.12, `isaacsim==6.1.0` pip, torch CUDA) + EULA/root flags.
- `./setup.sh` checks GPU, env, packages, git; recreates the env if missing. `./setup.sh --models` also builds
  `.venv-models` (LeRobot/SmolVLA/Qwen2.5-VL, see `requirements-models.txt`).
- Never pip-install into `env_isaacsim`; extra tools get their own venv (`.venv-models`, `.venv-cad`, a test venv).
- GUI runs on the VNC desktop `:1` via `vglrun -d egl0`; use `--headless` for batch work.
- Optional standalone build at `/root/isaacsim` (`ISAACSIM_ROOT`).

## Running and testing
- Launch a project sim: `cd nvidia_isaac_ros/NN_<name> && ./run.sh [--headless] [args]` (sources `env.sh`, runs
  `scripts/run_sim.py`, wraps in `vglrun` when not headless). Projects add their own `train*.sh`, `run_vla.sh`, `eval.sh`.
- CPU tests (no Isaac Sim, no GPU), from the project dir: `python -m pytest tests`; one test:
  `python -m pytest tests/test_contract.py::test_name`. Use a plain venv with the project's `requirements-test.txt`
  (typically numpy, pillow, pytest), not `env_isaacsim` after `SimulationApp`, or Isaac-dependent tests skip.
  `tests/conftest.py` puts the project's `src/` on `sys.path`.
- Shared tests from `nvidia_isaac_ros/`: `python tests/smoke_train.py` (PPO loop learns/resumes/exports),
  `python -m pytest common/vla_cmd/tests`.
- Locomotion RL pipeline (checks → assets → preflight → run → eval/export, resumable):
  `nvidia_isaac_ros/common/run_training.sh {duck|navbot|microduck|go2|all} [--quick]`; env overrides `ENVS ITERS LR SEED RUN`.
  See `nvidia_isaac_ros/TRAINING_PLAN.md`.

## Architecture
- One numbered dir per project under `nvidia_isaac_ros/` (order = increasing complexity), scaffolded with
  `tools/new_project.sh <snake_name> "description"` (creates `nvidia_isaac_ros/NN_<name>`, copies `templates/project`,
  adds a row to README.md). Layout: `src/<pkg>/` (library code), `scripts/` (Isaac entry points: `import_urdf.py`,
  `run_sim.py`, `train.py`, `play.py`, `run_vla.py`, ...), `tools/` (offline utilities), `tests/`, `assets/`, `logs/`, `policies/`.
  Project-relative workbench paths are `../../`.
- `nvidia_isaac_ros/common/` is shared across projects:
  - `locorl/`: env-agnostic PPO + trainer used by the legged projects (03, 04, 05, 09); each project supplies an
    Isaac Lab `src/<pkg>/lab_env.py`.
  - `vla_cmd/`: VLA pipeline for legged robots, where the VLA outputs velocity commands to the existing RL policy.
  - `isaac_ros2.py`: shared ROS 2 bridge; `preflight.py`: GPU/env checks used by `run_training.sh`.
- VLA pipelines across projects follow one pattern: contract/spec → scripted-expert demo collection → LeRobot export →
  train (SmolVLA) → policy server → eval with Wilson CIs and an expert baseline. 09/10 always pass VLA output through a
  safety governor. Real-world apps (12, and phases in 08/10) use pluggable mock/sim/real backends; roadmap in
  `docs/REAL_WORLD_PLAN.md`.
- Keep assets bundled under the project's `assets/` (no Nucleus dependency). Large upstream meshes are fetched by
  pinned-SHA scripts instead of committed. Track stages in the project README.

## Git rule: push at every completed stage
When a stage is done (scene builds, training run finished, feature works, docs updated), commit and push:
`tools/push_stage.sh <project_dir> "<project>: <what the stage achieved>"`.
It refuses files >50 MB; put big artifacts in .gitignore (Git LFS is not installed). Model weights never go in git.
Never leave a completed stage only local. Git identity is repo-local.

## Gotchas
- `from isaacsim import SimulationApp` and create the app before importing any `omni.*` / `pxr` module.
- Isaac Sim 6.1 URDF importer: import scripts must select the `Physics` variant (`physx`) and clear previous output
  (it defaults to no physics and never overwrites).
- The GPU (A100 80 GB, 252 cores) is shared with other people's jobs: never kill processes we did not start; kill by
  pid or process group. `pkill -f <name>` can match your own shell; use a `[p]attern` bracket trick.
- Host-wide defaults sized per core break things here (e.g. one video-decoder thread per core stalled LeRobot loading).
- Models the user wants "controlled by a model" must be open-weight and run locally.
