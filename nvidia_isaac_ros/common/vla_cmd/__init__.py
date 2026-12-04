"""vla_cmd: language-commanded VLA over an existing RL locomotion policy (CPU-testable core, no Isaac/torch imports).

The VLA sees camera + proprio state + instruction and emits a body velocity command (vx, vy, yaw), normalised to
[-1, 1]. The project's RL walking policy (unchanged) turns that command into joint targets.
Modules: spec (per-robot contract), language (instructions), expert (scripted command generator), kinsim (CPU mock env),
episode (record/score/npz), rollout (collect + evaluate), http (policy server/client), lerobot_convert, serve, lab_env.
Only serve.py, lerobot_convert.py (lerobot) and lab_env.py (Isaac/torch) import heavy deps, and only lazily.
"""
