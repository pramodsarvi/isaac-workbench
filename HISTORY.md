# HISTORY: workbench

Cross-project decisions and an index. Each project keeps its own `HISTORY.md` (decisions with reasons, timeline,
current process); add a dated entry there for every decision, finished stage or change of direction. Resume details and
gotchas live in each project's `HANDOFF.md`.

## Projects
| Project | History | State on 2026-12-02 |
|---|---|---|
| [02_roarm_m2s_pick](nvidia_isaac_ros/02_roarm_m2s_pick/HISTORY.md) | active | language control working; SmolVLA fine-tune running, not evaluated |
| [04_navbot_en01](nvidia_isaac_ros/04_navbot_en01/HISTORY.md) | parked after stage 2 | imports; four-bar loop verified in PhysX; Isaac Lab/training unrun |
| [03_open_duck_mini_v2](nvidia_isaac_ros/03_open_duck_mini_v2/HISTORY.md) | stage 2 done | imports; 35 s trick show ran upright in PhysX; training unrun |
| [07_so101_vla](nvidia_isaac_ros/07_so101_vla/HISTORY.md) | new 2026-12-03 | SO-101 + open-weights VLAs; stages 1-4 code written, CPU tests 9/9, nothing run in Isaac Sim |
| [06_nova_carter](nvidia_isaac_ros/06_nova_carter/HISTORY.md) | new 2026-12-03 | Isaac ROS perception (cuVSLAM, nvblox); stage 1 written, unrun |
| [08_lekiwi_mobile_pick](nvidia_isaac_ros/08_lekiwi_mobile_pick/HISTORY.md) | new 2026-12-03 | LeKiwi omni base + arm; stage 1 (import, omni kinematics, drive-to-table) written, CPU tests 30/30, unrun in Isaac |
| [09_go2_locomotion](nvidia_isaac_ros/09_go2_locomotion/HISTORY.md) | new 2026-12-03 | Unitree Go2 PPO walking on common/locorl; stage 1 written, CPU tests 19/19, unrun |
| [10_crazyflie_swarm](nvidia_isaac_ros/10_crazyflie_swarm/HISTORY.md) | new 2026-12-03 | Crazyflie cascaded PID + formation swarm; CPU tests 32/32, unrun in Isaac |
| [11_openarm_bimanual](nvidia_isaac_ros/11_openarm_bimanual/HISTORY.md) | new 2026-12-03 | OpenArm 2.0 bimanual FK/IK + handover/lift expert; CPU tests 20/20, unrun |
| [15_cosmos3_droid_franka](nvidia_isaac_ros/15_cosmos3_droid_franka/HISTORY.md) | new 2026-12-06 | Cosmos3-Nano-Policy-DROID on a Franka Panda (DROID); bridge + fake sim + Qwen2.5-VL planner/checker (fake-tested) + CPU tests 23/23; real model, GPU, Isaac unrun |
| [01_jetbot_lidar_nav](nvidia_isaac_ros/01_jetbot_lidar_nav/HISTORY.md) | not re-run here | trained policy and demo exist |

## Decisions that apply to every project
- **2026-12-02 Every URDF import script must select the `Physics` variant (physx) and clear its previous output.** Isaac Sim 6.1's importer defaults to no physics and never overwrites.
- **2026-12-02 Never pip-install into the `env_isaacsim` conda env.** Extra tools go in their own venv (`.venv-models`, `.venv-cad`).
- **2026-12-02 Model weights stay out of git.** Checkpoints are about 0.9 GB each, `push_stage.sh` refuses files over 50 MB and Git LFS is not installed. Share weights via the Hugging Face Hub (needs a token the user enters themselves); nothing is uploaded yet.
- **2026-12-02 The GPU is shared with other people's jobs.** Never kill processes we did not start; kill by pid or process group, not broad `pkill -f` patterns (they match our own shell and other workers). Throttle idle rendering.
- **2026-12-02 Git identity is repo-local**, not global, from the account email and the GitHub user in the remote.
- **2026-12-02 Open-weight, local models only** for anything the user asks to be "controlled by a model".
- **2026-12-02 This machine:** A100 80 GB, 252 cores, fresh disk. Host-wide defaults sized for few cores break things (e.g. one video-decoder thread per core stalled training; see `roarm_m2s_pick/HISTORY.md`).

## Timeline
- **2026-12-04** Phase B kitting & QC in 12 (CPU tests 125 pass) and Phase D drone inventory scan in 10 (CPU tests 59/59). All phases A-D now ready for hardware; nothing run in Isaac or on hardware.
- **2026-12-04** 08 LeKiwi: Phase C fetch & inventory app (room map + A*, mock/sim/LeRobot backends, QR inventory reports, web UI, GPU run-book), CPU tests 100/100, mock app run. 12: USB camera perception (ArUco calibration, colour/OWLv2 detectors, pick verification), CPU tests 82 pass. Hardware and Isaac unrun.
- **2026-12-04** 12_desk_sorter_roarm: Phase A app for the Waveshare RoArm-M2-S (user has no hardware or GPU yet). Mock/sim/serial/HTTP backends, safety layer, text parser, executor, web UI, real-trial protocol, gpu/run_all.sh. CPU tests 52/52; mock app run end to end; real arm and Isaac unrun.
- **2026-12-04** Real-world application roadmap written (`docs/REAL_WORLD_PLAN.md`): SO-101 desk/lab sorter first, then kitting/QC, LeKiwi fetch & inventory, Crazyflie inventory scan. Hardware not chosen yet.
- **2026-12-03** Four new open-source robot projects at the user's request (08 LeKiwi, 09 Go2, 10 Crazyflie, 11 OpenArm). Large upstream meshes (LeKiwi, Go2) are fetched by pinned-SHA scripts, not committed. Go2 added a `go2` target to `common/run_training.sh` and `common/preflight.py`. Next: real-hardware path, starting with SO-101 (07) then LeKiwi.
- **2026-12-02** Session wrap-up at the user's request: all session GPU processes stopped, training deferred, `HANDOFF.md` written/refreshed in every project (and the template), everything pushed.
- **2026-12-02** micro_duck and navbot_en01 imported into Isaac Sim at the user's request. Same root cause in both (and roarm): the 6.1 URDF importer leaves the `Physics` variant unselected, so no physics until it is set to `physx`; it also never overwrites, so output paths drift. Fixed in both importer scripts.
- **2026-12-02** Fresh machine; environments rebuilt from the repo. Worked on `navbot_en01` first, then switched to `roarm_m2s_pick` at the user's request.
- **2026-12-02** Per-project `HISTORY.md` files introduced (this file became the index); `templates/project/HISTORY.md` added so new projects get one.

- **2026-12-02** Projects moved to `nvidia_isaac_ros/NN_<name>` (numbered by complexity). Project-relative workbench paths are now `../../`. Locomotion RL (duck, then navbot) shares `nvidia_isaac_ros/common/locorl` and `common/run_training.sh`; see `nvidia_isaac_ros/TRAINING_PLAN.md`.
- **2026-12-02** `03_micro_duck` renamed `03_open_duck_mini_v2` (it is the community Open Duck Mini v2). New `05_microduck` for Hugging Face/Pollen's Microduck: MJCF from `microduck_rl`, meshes fetched at build time (CC BY-NC-SA). Shared ROS 2 bridge `nvidia_isaac_ros/common/isaac_ros2.py`. Project template paths fixed for the deeper layout.
- **2026-12-03** `02_roarm_m2s_pick` targets the RoArm-M2-Pro (same geometry, `ROARM_VARIANT`). Branch `navbot-isaaclab-v3` merged into main. New `06_nova_carter` for Isaac ROS perception on NVIDIA's Nova Carter; uses the asset root instead of bundled assets (too big for the push limit).
- **2026-12-03** New `07_so101_vla`: SO-101 (open hardware, LeRobot) for fine-tuning and improving open-weights VLAs. LeIsaac (Isaac Sim 5.1) used as reference only.
- **2026-12-03** `02_roarm_m2s_pick`: objects task added (15 named objects incl. YCB household scans, parallel demo collection, seen/unseen-phrasing/unseen-object eval splits). Code + CPU tests only.
- **2026-12-04** VLA pipelines (SmolVLA/LeRobot: contract, scripted-expert demo collection, LeRobot export, train, policy server, eval with Wilson CIs + expert baseline) added to 01, 03, 04, 05, 06, 09, 10, 11; legged 03/04/05 share `common/vla_cmd` (VLA outputs velocity commands to the existing RL policy); 09/10 always run VLA output through a safety governor. CPU tests only (Isaac, GPU, training, hardware unrun). 03/05 collection is blocked until their RL policies are trained.
- **2026-12-05** New `13_alpamayo_nav`: NVIDIA Alpamayo 2 Edge zero-shot language->waypoint navigation VLA as a standalone project (first wired into 06_nova_carter, reverted on request). Non-commercial weights. CPU tests 6/6 incl. integration smoke with a fake model; real model, GPU, Isaac Sim unrun.
- **2026-12-06** New `15_cosmos3_droid_franka`: NVIDIA Cosmos3-Nano-Policy-DROID (16B, OpenMDW-1.1) driving a Franka Panda, standalone. 8D joint-position chunks (32 @ 15 FPS), safety clamp on every chunk, HTTP bridge to the model's OpenPI-WebSocket server. Real backend deliberately unwritten until RoboLab `client.py` is read. CPU tests 12/12; model, GPU, Isaac Sim unrun.
