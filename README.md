# isaac-workbench

A collection of NVIDIA Isaac Sim projects. Each project lives in its own top-level directory with its own README and requirements.

## Quick start
```bash
./setup.sh                                   # check GPU, conda env (Isaac Sim 6.1.0 + torch), git
./setup.sh --models                          # + .venv-models (LeRobot/SmolVLA, Qwen2.5-VL) for model work
source env.sh                                # activate env_isaacsim + Isaac Sim env vars
tools/new_project.sh my_robot "What it does" # scaffold a project from templates/project
tools/push_stage.sh my_robot "my_robot: stage 1 scene builds"   # commit + push a finished stage
```
See [CLAUDE.md](CLAUDE.md) for conventions.

## Projects

| Project | Description |
|---|---|
| [jetbot_lidar_nav](jetbot_lidar_nav/) | Jetbot with RTX 2D LiDAR navigating a procedural house using a PPO policy (Isaac Sim 6.1) |
| [roarm_m2s_pick](roarm_m2s_pick/) | Waveshare RoArm-M2-S (4-DOF) with wrist camera: vision-guided cube pick-and-place (Isaac Sim 6.1) |
| [micro_duck](micro_duck/) | Open Duck Mini v2 biped with scripted tricks, ROS 2 hooks; GPU setup script (Isaac Sim 6.1) |
| [navbot_en01](navbot_en01/) | NavBot-EN01 wheel-legged biped with the real four-bar leg linkage built from its CAD: balance and drive via RL (Isaac Sim 6.1) |
