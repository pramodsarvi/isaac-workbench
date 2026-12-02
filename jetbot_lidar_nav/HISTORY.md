# HISTORY: jetbot_lidar_nav

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date.
Workbench-wide decisions: [../HISTORY.md](../HISTORY.md).

## Current process
A Jetbot with an RTX 2D LiDAR navigates a procedural 3-room house using a PPO policy trained in a fast 2D copy of the
house (policies in `policies/`, TorchScript export in `policies/export/`). Demo: `./run.sh --policy policies/policy.pt`.
Not re-run on the A100 machine on 2026-12-02.

## Decisions
- **PPO trained in a fast 2D copy of the house, run in Isaac Sim afterwards** (per README), instead of training inside the full simulator.
- **Assets bundled** (Jetbot USD, LiDAR sensor, scenes), no Nucleus dependency.
- **2026-12-01 Renamed `jetbot_house_nav` to `jetbot_lidar_nav`** (`08671c3`).

## Timeline
- **2026-12-01** project renamed to `jetbot_lidar_nav`.

## Known limits and open questions
- Older history (before the rename) is in git; this file starts from the rename.
