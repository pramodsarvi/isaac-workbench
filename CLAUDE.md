# isaac-workbench — agent guide

All Isaac Sim project work happens in this repo (`/root/isaac-workbench`, remote `origin` = GitHub, branch `main`).
The Isaac Sim source checkout at `/root/IsaacSim` is reference only (skills, docs); do not put project work there.

## Resuming work
Read [HISTORY.md](HISTORY.md) (index + cross-project decisions) and the project's own `HISTORY.md` first: decisions with reasons,
the timeline and the current process. Add a dated entry to the project's `HISTORY.md` for every decision, finished stage or
change of direction, and keep its "Current process" up to date. New projects get one from the template.
Each project may have a `HANDOFF.md` with current status, next steps and gotchas; read it too
(e.g. [nvidia_isaac_ros/02_roarm_m2s_pick/HANDOFF.md](nvidia_isaac_ros/02_roarm_m2s_pick/HANDOFF.md)). Update it before you stop.

## Environment
- `source env.sh` → conda env `env_isaacsim` (Python 3.12, `isaacsim==6.1.0` pip, torch CUDA) + EULA/root flags.
- `./setup.sh` checks GPU, env, packages, git; recreates the env if missing. `./setup.sh --models` also builds
  `.venv-models` (LeRobot/SmolVLA/Qwen2.5-VL, see `requirements-models.txt`).
- GUI runs on the VNC desktop `:1` via `vglrun -d egl0`; use `--headless` for batch work.
- Optional standalone build at `/root/isaacsim` (`ISAACSIM_ROOT`).

## Projects
- One numbered dir per project under `nvidia_isaac_ros/` (order = increasing complexity), scaffolded with `tools/new_project.sh <snake_name> "description"` (creates `nvidia_isaac_ros/NN_<name>`, copies
  `templates/project`, adds a row to README.md).
- Keep assets bundled under the project's `assets/` (no Nucleus dependency). Track stages in the project README.

## Git rule: push at every completed stage
When a stage is done (scene builds, training run finished, feature works, docs updated), commit and push:
`tools/push_stage.sh <project_dir> "<project>: <what the stage achieved>"`.
It refuses files >50 MB; put big artifacts in .gitignore or Git LFS. Never leave a completed stage only local.

## Gotchas
- `pkill -f <name>` can match your own shell; use a `[p]attern` bracket trick.
- `from isaacsim import SimulationApp` and create the app before importing any `omni.*` / `pxr` module.
