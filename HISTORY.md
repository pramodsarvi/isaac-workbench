# HISTORY: workbench

Cross-project decisions and an index. Each project keeps its own `HISTORY.md` (decisions with reasons, timeline,
current process); add a dated entry there for every decision, finished stage or change of direction. Resume details and
gotchas live in each project's `HANDOFF.md`.

## Projects
| Project | History | State on 2026-12-02 |
|---|---|---|
| [roarm_m2s_pick](roarm_m2s_pick/HISTORY.md) | active | language control working; SmolVLA fine-tune running, not evaluated |
| [navbot_en01](navbot_en01/HISTORY.md) | parked | model builds; Isaac Sim URDF import fails |
| [micro_duck](micro_duck/HISTORY.md) | not re-run here | written on a Mac, Isaac steps unrun |
| [jetbot_lidar_nav](jetbot_lidar_nav/HISTORY.md) | not re-run here | trained policy and demo exist |

## Decisions that apply to every project
- **2026-12-02 Never pip-install into the `env_isaacsim` conda env.** Extra tools go in their own venv (`.venv-models`, `.venv-cad`).
- **2026-12-02 Model weights stay out of git.** Checkpoints are about 0.9 GB each, `push_stage.sh` refuses files over 50 MB and Git LFS is not installed. Share weights via the Hugging Face Hub (needs a token the user enters themselves); nothing is uploaded yet.
- **2026-12-02 The GPU is shared with other people's jobs.** Never kill processes we did not start; kill by pid or process group, not broad `pkill -f` patterns (they match our own shell and other workers). Throttle idle rendering.
- **2026-12-02 Git identity is repo-local**, not global, from the account email and the GitHub user in the remote.
- **2026-12-02 Open-weight, local models only** for anything the user asks to be "controlled by a model".
- **2026-12-02 This machine:** A100 80 GB, 252 cores, fresh disk. Host-wide defaults sized for few cores break things (e.g. one video-decoder thread per core stalled training; see `roarm_m2s_pick/HISTORY.md`).

## Timeline
- **2026-12-02** Fresh machine; environments rebuilt from the repo. Worked on `navbot_en01` first, then switched to `roarm_m2s_pick` at the user's request.
- **2026-12-02** Per-project `HISTORY.md` files introduced (this file became the index); `templates/project/HISTORY.md` added so new projects get one.
