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

All projects live under [nvidia_isaac_ros/](nvidia_isaac_ros/), numbered in order of increasing complexity (wheeled robot, arm, legged biped, wheel-legged biped).

Each project has a `PROCESS.md` explaining how it works end to end (pipeline, steps, status).

| # | Project | Description |
|---|---|---|
| 1 | [jetbot_lidar_nav](nvidia_isaac_ros/01_jetbot_lidar_nav/) | Jetbot with RTX 2D LiDAR navigating a procedural house using a PPO policy (Isaac Sim 6.1) |
| 2 | [roarm_m2s_pick](nvidia_isaac_ros/02_roarm_m2s_pick/) | Waveshare RoArm-M2-S (4-DOF) with wrist camera: vision-guided cube pick-and-place (Isaac Sim 6.1) |
| 3 | [open_duck_mini_v2](nvidia_isaac_ros/03_open_duck_mini_v2/) | Open Duck Mini v2 (community, apirrone) biped with scripted tricks, ROS 2 hooks; GPU setup script (Isaac Sim 6.1) |
| 4 | [navbot_en01](nvidia_isaac_ros/04_navbot_en01/) | NavBot-EN01 wheel-legged biped with the real four-bar leg linkage built from its CAD: balance and drive via RL (Isaac Sim 6.1) |
| 5 | [microduck](nvidia_isaac_ros/05_microduck/) | Hugging Face / Pollen Robotics Microduck (15-servo biped) imported from its MJCF into Isaac Sim 6.1, ROS 2 hooks |
| 6 | [nova_carter](nvidia_isaac_ros/06_nova_carter/) | NVIDIA Nova Carter in the warehouse: stereo cameras and lidars over ROS 2 for Isaac ROS perception (visual SLAM, nvblox, stereo depth) |
| 7 | [so101_vla](nvidia_isaac_ros/07_so101_vla/) | SO-101 (open-source 6-DOF arm, LeRobot) in Isaac Sim 6.1: sim demos, fine-tune and improve open-weights VLAs (SmolVLA, pi0.5, GR00T) |
| 8 | [lekiwi_mobile_pick](nvidia_isaac_ros/08_lekiwi_mobile_pick/) | LeKiwi (LeRobot open mobile manipulator: 3-wheel omni base + SO-101 arm): drive to a table and pick an object by name (Isaac Sim 6.1) |
| 9 | [go2_locomotion](nvidia_isaac_ros/09_go2_locomotion/) | Unitree Go2 quadruped (open URDF): velocity-tracking walking policy with PPO on rough terrain, then waypoint following in a house (Isaac Sim 6.1 / Isaac Lab) |
| 10 | [crazyflie_swarm](nvidia_isaac_ros/10_crazyflie_swarm/) | Bitcraze Crazyflie 2.1 (open hardware) quadrotors: cascaded PID hover and waypoints, then a 3-5 drone formation swarm with collision avoidance (Isaac Sim 6.1) |
| 11 | [openarm_bimanual](nvidia_isaac_ros/11_openarm_bimanual/) | Enactic OpenArm 2.0 (open-source bimanual arms): two-arm tasks (hand-over, lift a box with both hands) with a scripted expert and VLA fine-tuning (Isaac Sim 6.1) |

Real-world application roadmap: [docs/REAL_WORLD_PLAN.md](docs/REAL_WORLD_PLAN.md)
| 12 | [desk_sorter_roarm](nvidia_isaac_ros/12_desk_sorter_roarm/) | Phase A real-world app: Waveshare RoArm-M2-S desk/lab sorter - 'put the X in bin N' by text or voice, real-robot driver (serial/Wi-Fi JSON), task queue + web UI, real-trial eval; sim + training from 02 (runs later on the GPU box) |
| 13 | [alpamayo_nav](nvidia_isaac_ros/13_alpamayo_nav/) | NVIDIA Alpamayo 2 Edge zero-shot language->waypoint navigation VLA (standalone; non-commercial weights) |
| 14 | [navbot_jumper](nvidia_isaac_ros/14_navbot_jumper/) | Scaled-up NavBot-style wheel-legged biped (2x four-bar legs, QDD-class hip actuators) that balances, roams, avoids obstacles and jumps over or onto 4-5 cm obstacles (Isaac Sim 6.1) |
| 15 | [cosmos3_droid_franka](nvidia_isaac_ros/15_cosmos3_droid_franka/) | NVIDIA Cosmos3-Nano-Policy-DROID zero-shot VLA driving a Franka Panda (DROID setup) |
