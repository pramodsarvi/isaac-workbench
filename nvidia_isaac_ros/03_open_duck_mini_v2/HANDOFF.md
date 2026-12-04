# HANDOFF: open_duck_mini_v2

State on 2026-12-02. Read `HISTORY.md` (decisions, timeline) and `README.md` too.

## UPDATE 2026-12-02: training is one command (read ../TRAINING_PLAN.md)
`cd nvidia_isaac_ros && common/run_training.sh duck --quick`, then without `--quick`. Not yet run on a GPU: expect to fix Isaac Lab
API calls in `src/*/lab_env.py` at the preflight step. Paths moved: the workbench root is now `../../` from this project.

## Where it stands
| Stage | Status | Evidence |
|---|---|---|
| URDF -> USD in Isaac Sim | **done** | `python scripts/import_urdf.py` -> `assets/usd/open_duck_mini/robot/robot.usda` |
| Trick show in PhysX | **done, verified** | 35 s `show` ran without a fall, base height 0.124-0.164 m |
| Demo video | done | `scripts/record_demo.py`; `docs/demos/demo_show.mp4` at the repo root |
| Walking via RL (Isaac Lab) | **not started**: Isaac Lab not installed here | `./setup_lab.sh`, then `./train.sh`; `lab_env.py` API calls unverified |
| ROS 2 (`ros2_graph.py`, `/cmd_vel`) | unrun | `run_tricks.py --ros2`, plain policy runner |

## Run it (A100 box, env `env_isaacsim`)
```bash
source ../../env.sh
python scripts/import_urdf.py                              # always regenerates the USD at the same path
python scripts/run_tricks.py --headless --trick show       # prints base_z every second; omit --headless for the VNC GUI (DISPLAY=:1)
python scripts/record_demo.py --out /tmp/frames && ../../.venv-models/bin/python ../../tools/encode_mp4.py /tmp/frames out.mp4
```
Do NOT use `setup_gpu.sh` on this machine: it builds its own venv and re-installs Isaac Sim. The workbench env already has it.

## Next steps
1. Install Isaac Lab (`./setup_lab.sh`; check the branch matching Isaac Sim 6.1), run `./train.sh` (headless PPO, 2048 envs), fix Isaac Lab API calls in `src/open_duck_mini/lab_env.py`, then `python scripts/play.py --headless --cmd 0.15 0 0 --export`.
2. Try `run_tricks.py --ros2` and the plain policy runner with `/cmd_vel`.
3. Retune only if needed: the MuJoCo-derived gains (kp 6, kd 0.2, torque cap 3.5 N*m) held the whole show in PhysX.

## Gotchas
- The Isaac Sim 6.1 URDF importer leaves the USD `Physics` variant unselected (no articulation root) and never overwrites its output (`robot_1/`...). `import_urdf.py` now selects `physx` and clears `assets/usd/open_duck_mini/robot*` first. The USD path is `assets/usd/open_duck_mini/robot/robot.usda` (scripts, `lab_env.py`, README updated).
- Map joints by name (`T.JOINTS`), never by position.
- Do not `pkill -f` with broad patterns; kill by pid.

## UPDATE 2026-12-04: language-commanded VLA (read VLA.md)
Written, **never run in Isaac**: instruction -> SmolVLA -> (vx, vy, yaw) -> existing RL walking policy. RL walking policy not trained yet, so even the data collection stage is blocked.
CPU-tested only on a mock (`python scripts/vla_evaluate.py --backend kin --policy scripted`; `python -m pytest tests/test_vla.py` and `../common/vla_cmd/tests`).
Next on the GPU box: (1) make sure the RL policy exists; (2) `python scripts/vla_evaluate.py --headless --policy scripted --episodes 20` to shake out `vla_cmd/lab_env.py` (camera/ball/reset API fixes expected); (3) collect, convert, `./train_vla.sh start`, serve, evaluate (`--policy scripted`/`zero`/`server`, and `--split heldout`). Gotcha: run pytest per project dir (two `test_vla.py` files share a basename).
