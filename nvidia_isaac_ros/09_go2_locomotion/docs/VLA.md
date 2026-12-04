# Language-commanded Go2 (VLA) - design, safety, run-book

**Status (2026-12-04): everything below is written and CPU-tested on a Mac with a kinematic stand-in. Nothing has run in
Isaac Sim, nothing has been trained, SmolVLA has never been loaded.** Every "unrun" below means exactly that.

## What it is, and why it is a stretch
Task: *"walk to the red marker"* (also green/blue, three training phrasings, two held-out phrasings). A fine-tuned SmolVLA
(LeRobot) looks at one image, a 7-number state and the sentence and outputs a body velocity command `(vx, vy, wz)` at 10 Hz.
The **frozen RL walking policy** (`policies/policy.pt`, stages 2-4) turns the command into joint targets at 50 Hz.

This is a less natural fit for a VLA than manipulation: the output is 3 numbers a PD-like controller could produce from
the marker position, the scripted expert does it in 10 lines, and a VLA can at best match that expert (it is trained by
imitating it). The honest value is (a) a worked language -> command -> locomotion pipeline with a hard safety layer and
(b) a place to measure whether a small VLA grounds colour words to image positions. It is not a claim that a VLA is the
right tool for waypoint following (stage 5's pure-pursuit follower is).

```
text + top-down image + state --HTTP--> SmolVLA (policy_server.py, .venv-vla) --> raw (vx,vy,wz)
        raw --> safety.Governor (clip, deadband, rate limit, arena, tilt/fall latch, stale) --> env.cmds.cmd --> RL policy (50 Hz)
```

## Decisions that matter
- **Observation image is a synthetic top-down render of the arena** built from sim state (coloured disc markers, robot dot
  with heading dots), 256x256, camera slot `observation.images.camera1`. Not an onboard camera: Go2 has no camera in the
  scene and a colour-grounding test does not need one. A real egocentric camera is a next step and changes the dataset.
- **State** `x, y, sin(yaw), cos(yaw), vx, vy, wz` (arena frame; the arena is a virtual 6 x 6 m square around the env
  origin, flat ground). The real Go2 would need a localisation source for x, y, yaw.
- **Action = velocity command in physical units**, limits `vx [-0.4, 0.8]`, `vy +-0.3`, `wz +-0.8`: strictly inside what the
  RL policy was trained on (`task.TaskCfg`: 1.0 / 0.5 / 1.0). `tests/test_vla_safety.py` compares them with `TaskCfg` when
  torch is installed (skipped on the Mac).
- **No bypass.** `runner.run_episode` is the only path to `env.step`, and it always calls `Governor.apply`. There is no
  `--no-safety` flag. Tests: adversarial policies (always max speed, NaN, noise, no answer) never leave the arena, and a spy
  env checks every command it receives is finite and inside the limits.
- **Demos record the governed command** (what the robot actually did), only from episodes that succeeded with no abort.
- Seeds: training < 1000 (`collect_vla_demos.py` refuses to go past), evaluation >= 1000 (`to_lerobot.py` re-checks).

## Safety governor (`src/go2_locomotion/vla/safety.py`)
| stage | rule |
|---|---|
| latch | e-stop, `fallen`, tilt > 35 deg -> zero command until `reset()`; the episode is aborted |
| validity | no answer (server down / timeout) -> hold last command 0.5 s, then zero; wrong size / NaN / inf -> zero |
| clip | each component to `VLA_LIMITS` |
| deadband | `|v_xy| < 0.1` -> 0 (same rule the RL policy was trained with) |
| rate | accelerate <= 1.5 m/s^2 (3 rad/s^2 yaw), brake <= 4 m/s^2 (6) |
| arena | position 1 s ahead must stay inside the arena shrunk by 0.4 m; outward world-frame velocity is scaled to what fits, zero at the edge; inward motion always allowed |
Every intervention is named in `Result.flags`; `evaluate_vla.py` reports how often it acted and how many episodes it aborted.
On the real robot this would also need the Unitree safety stack, a physical stop, and the RL policy's own limits.

## Files
```
src/go2_locomotion/vla/  contract.py (shapes, keys, limits)  safety.py  env.py (scenario + MockGo2Env)  expert.py
                         isaac_env.py (RL policy in Isaac Lab, UNRUN)  protocol.py (HTTP + client)  runner.py (episode, collect, stats)
                         dataset.py (raw -> LeRobot frames)  render.py  factory.py  policy_server.py (SmolVLA, UNRUN)
scripts/                 collect_vla_demos.py  evaluate_vla.py  run_vla.py        (--backend mock|isaac, --policy expert|vla)
tools/to_lerobot.py      train_vla.sh     tests/test_vla_safety.py  tests/test_vla_pipeline.py
```
`protocol.py`, `runner.py`, `dataset.py`, `render.py` are identical copies of the ones in `10_crazyflie_swarm/.../vla/`
(No `common/vla_cmd` existed when this was written; one appeared in `../common/vla_cmd` while it was in progress. It was NOT reused: its action contract is a 3-D normalised command with a camera, no safety governor, and it was still changing. Consolidating is possible later; the governor and the top-down observation would stay project-specific.) Keep the two copies in sync.

## Run-book
CPU (no GPU, works today): `python3 -m pytest tests/test_vla_safety.py tests/test_vla_pipeline.py`;
`python scripts/evaluate_vla.py --policy expert --episodes 20` (mock backend); `python scripts/run_vla.py --policy expert --task "walk to the blue marker"`.

GPU box (all UNRUN, in order; stop at the first failure):
1. Stages 1-4 of the walking policy must exist: `policies/policy.pt` (`../common/run_training.sh go2`).
2. `.venv-vla`: `../07_so101_vla/tools/setup_vla_venv.sh` (shared).
3. Expert baseline on the real RL policy: `python scripts/evaluate_vla.py --backend isaac --headless --policy expert --episodes 50 --name expert_isaac`.
   If it is far below the mock's, fix `isaac_env.py` / the success radius first (quaternion order, start pose, tracking error).
4. Collect: `scripts/collect_vla_demos.py --backend isaac --headless --episodes 300 --seed 0 --out data/raw/run0` and a second run with `--seed 500 --out data/raw/run1`.
   Re-run the same command to resume after an interruption.
5. `LD_LIBRARY_PATH=$CONDA_PREFIX/lib ../../.venv-vla/bin/python tools/to_lerobot.py --raw data/raw --out data/lerobot/go2_cmd` (`--check-only` validates without lerobot).
6. `./train_vla.sh start` (4000 steps, resumable: `status | stop | resume`).
7. `../../.venv-vla/bin/python src/go2_locomotion/vla/policy_server.py --checkpoint outputs/smolvla_go2_cmd/checkpoints/last/pretrained_model`
8. `python scripts/evaluate_vla.py --backend isaac --headless --policy vla --name smolvla_go2_4k --episodes 100`, then again with `--heldout-phrasing`.
   Report: success + Wilson 95% CI next to the scripted baseline, governor abort rate, `policy_server_errors`, per-colour rates.
   Judge the VLA against the expert on the same seeds; a VLA that matches the expert is the expected best case.

## Not verified / known limits
- Isaac: `isaac_env.py` (quaternion convention per `env.v3`, start pose from Isaac Lab's reset, 5 sub-steps per VLA step,
  `term` -> fallen), the whole walking stack it sits on.
- LeRobot: the `LeRobotDataset.create` / `lerobot-train` / `predict_action` calls and flags mirror 07/02 (LeRobot 0.7.0) but were
  not run; one camera + `--policy.empty_cameras=2` and a 3-D action head on `smolvla_base` are untested.
- Whether the pretrained VLM helps for this task, how many demos are enough, the real success rate: unknown.
- The mock body is first-order velocity tracking, not the RL policy: the mock's 100 % expert success says nothing about walking.
- Held-out phrasing is two new templates, not open-vocabulary language. Distractor markers are present, but only three colours.
- Real Go2: no localisation, no obstacle sensing, flat floor assumed; the arena clamp is geometric, not perceived.
