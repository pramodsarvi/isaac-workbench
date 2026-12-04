# Language-commanded VLA for navbot_en01

All of this is **written and CPU-tested only (mock backend). Nothing here has run in Isaac Sim, on a GPU, or with a trained model.**
Every row marked unrun below is a claim to verify, not a result.

## Prerequisite
The RL walking policy exists (`policies/balance_v3.pt`, Isaac Lab v3). This env is `NavbotV3Env`, whose data fields need `.torch`; `lab_env._t` handles both styles (unverified).

## Idea
A vision-language-action model (SmolVLA, LeRobot) sees the front camera, a 12-number proprio state and a typed instruction
("walk forward", "turn left", "go to the red ball") and outputs a **body velocity command (vx, yaw)**,
normalised to [-1, 1]. The existing RL walking policy (`policies/balance_v3.pt`) is untouched: it tracks that command exactly as it
did in training (vx +-0.4 m/s, yaw +-1.5 rad/s, leg length 0.045..0.085 m (`NavbotCfg.cmd_range`); no vy (wheel-legged, non-holonomic)). The VLA never emits joint targets.
The navbot is non-holonomic: there is no vy, strafe instructions are never generated, and the RL env command is `[vx, yaw, leg_length=0.065]` (leg length fixed).

```
instruction + front camera + state(12) --> SmolVLA --(vx,vy,yaw in [-1,1], 10 Hz)--> clip/smooth --> RL walking policy (50 Hz) --> joints
```

## Contract (`../common/vla_cmd/spec.py`, `src/navbot_en01/vla.py`)
- State (12): body lin vel (3), ang vel (3), projected gravity (3), last normalised command (3). Action (3): vx, vy, yaw / per-axis scale.
- Camera: one 256x256 RGB front camera (`observation.images.camera1`), mounted on `base` (UNVERIFIED link name). Command rate 10 Hz.
- Instructions: stop, walk forward/backward, turn left/right (each with optional slowly/quickly), go to the red/green/blue ball.
  Training phrasings and **held-out phrasings** are disjoint (`language.py`); `--split heldout` evaluates language generalisation.

## Pipeline (commands from this project dir)
| Step | Command | Status |
|---|---|---|
| Mock check (no Isaac) | `python scripts/vla_evaluate.py --backend kin --policy scripted --episodes 20` | runs on CPU |
| Collect demos | `source ../../env.sh; python scripts/vla_collect.py --headless --episodes 300 --out data/vla_raw/run0` | **unrun** (needs trained `policies/balance_v3.pt`) |
| Convert | `../../.venv-vla/bin/python tools/to_lerobot.py --raw data/vla_raw` | **unrun** (lerobot absent on the dev Mac) |
| Train | `./train_vla.sh start` (4000 steps SmolVLA base, `--policy.empty_cameras=2`) | **unrun** |
| Serve | `../../.venv-vla/bin/python scripts/vla_policy_server.py --checkpoint outputs/smolvla_navbot04_cmd/checkpoints/last/pretrained_model` | **unrun** |
| Evaluate | `python scripts/vla_evaluate.py --headless --policy server [--split heldout]` | **unrun** |
| Baselines | `--policy scripted` (upper bound), `--policy zero` (floor) | mock-only so far |
| Try one instruction | `python scripts/vla_drive.py --policy vla --instruction "go to the red ball"` | **unrun** |

Run lab-backend scripts with `--enable_cameras` implied (the CLI sets it). `--backend kin` swaps the Isaac env for the CPU mock.

## Demos
`ExpertCtrl` (scripted command generator) knows true pose and ball positions and outputs the clean command; executed commands get
temporally-correlated noise (`--noise 0.3`, DART style) so the data contains recovery states while **labels stay clean**.
Only successful episodes are kept; kinds are balanced; seeds < 1000 (training) never overlap seeds >= 1000 (evaluation).

## Evaluation protocol
Seeds 1000..1000+N-1, kind-balanced (cycling through the instruction kinds), success scored from the base pose trajectory only
(`episode.score`, identical for every policy): forward/backward/strafe = at least 50% of the commanded displacement, small drift, no fall;
turn = at least 50% of the commanded rotation; stop = <0.15 m drift; go-to = base within 0.35 m of the ball at the end (no early stop,
so walking past fails). Reports success + Wilson 95% CI overall and per kind in `logs/vla_eval_<name>.json`.
The scripted baseline uses privileged pose and a rule parser: it is the upper bound for a perfect VLA, not a competitor.

## What the mock does and does not say
`KinSim` is a first-order-lag point body with a toy egocentric camera. It proves the plumbing (collect -> npz -> LeRobot frames -> HTTP -> scoring)
and the scoring rules. It says nothing about real walking, camera difficulty or whether SmolVLA can learn to read the ball colour.

## Unverified / likely first fixes (Isaac)
- `vla_cmd/lab_env.add_scene_extras`: attaching `TiledCameraCfg` and the three ball `RigidObjectCfg`s by setting attributes on `cfg.scene`; camera offset quaternion/convention; camera link prim path (`base`).
- `LabVlaEnv.reset`: `write_root_pose_to_sim` quaternion order (w,x,y,z), settle time, auto-reset on termination in `DirectRLEnv`.
- `make_lab_env` assumes `NavbotV3Env` accepts `num_envs=1` and the `.pt` policy matches the current obs layout.
- LeRobot 0.7.0 specifics reused from `07_so101_vla` (`predict_action` import path, empty-camera masking, state/action padding to 32): not re-checked here. `--policy.empty_cameras=2` for one real camera is an assumption.
- Command rate 10 Hz vs the 50 Hz RL policy holding the command; SmolVLA chunk 50 (= 5 s) with `n_action_steps=5` re-planning every 0.5 s: untested choices.
