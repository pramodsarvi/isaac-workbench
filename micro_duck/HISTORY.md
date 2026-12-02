# HISTORY: micro_duck

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date.
Workbench-wide decisions: [../HISTORY.md](../HISTORY.md).

## Current process
Status as recorded in the README on 2026-12-02: built on a Mac with no GPU; the Isaac Sim and Isaac Lab steps are written but
**not yet run**, and have not been re-run on the A100 machine either. Start with `./setup_gpu.sh`, then `python scripts/run_tricks.py`.

## Decisions
- **2026-12-02 Open Duck Mini v2 (Apache-2.0, apirrone/Open_Duck_Mini) as the robot**, assets bundled under `assets/`.
- **2026-12-02 Trick poses and gains validated in a throwaway MuJoCo run** (stand: hip pitch -0.63/+0.63, knee 1.37, ankle -0.79; kp 6, kd 0.2, torque cap 3.5 N·m; show stays upright, min uprightness 0.986). Squat ankle compensation 0.5 found by sweep. PhysX may differ: retune if it wobbles.
- **2026-12-02 Walking trained with Isaac Lab, self-contained PPO** (velocity-command DirectRLEnv, 10 leg joints learned, 42-dim observation) with headless train/play scripts.
- **2026-12-02 Plain Isaac Sim policy runner with ROS 2 `/cmd_vel`** for deployment without Isaac Lab.

## Timeline
- **2026-12-02** `cf5cedb` project added (tricks, importer, ROS 2 hooks). `c6f9545` Isaac Lab walking env, PPO, headless scripts. `7774476` plain policy runner with `/cmd_vel`.

## Known limits and open questions
- Nothing here has been run in Isaac Sim yet (see Current process).
