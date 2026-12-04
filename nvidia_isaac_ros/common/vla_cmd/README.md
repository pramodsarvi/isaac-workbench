# vla_cmd: language-commanded VLA over an RL locomotion policy

Shared by 03_open_duck_mini_v2, 04_navbot_en01, 05_microduck (each adds a `RobotSpec` + env glue in `src/<pkg>/vla.py`).
The VLA outputs a normalised (vx, vy, yaw) command; the project's RL policy is unchanged. CPU tests: `python -m pytest common/vla_cmd/tests`
(needs numpy, pillow, pytest). Isaac/torch/lerobot are imported only in `lab_env.py`, `serve.py`, `lerobot_convert.convert` (lazily).
Everything Isaac/GPU-side is unrun. See each project's `VLA.md`.
