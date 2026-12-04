# Language-commanded Crazyflie (VLA) - design, safety, run-book

**Status (2026-12-04): written and CPU-tested (numpy stand-in and the real numpy `CascadedPID`). Nothing has run in Isaac
Sim, on a real drone, or with SmolVLA; nothing has been trained. "Unrun" below means exactly that.**

## What it is, and why it is a stretch
Task: *"fly to the red marker"* (green/blue; three training phrasings, two held-out). A fine-tuned SmolVLA (LeRobot) reads a
top-down map image, a 9-number state and the sentence and outputs a **world-frame velocity setpoint + yaw rate**
`(vx, vy, vz, yaw_rate)` at 10 Hz. That goes through the safety governor into the **existing** controller:
`CascadedPID.update(..., vel_sp=v, yaw_sp=yaw)` (the same velocity-mode entry the formation swarm uses), mixer, wrench.

As for the Go2: a scripted expert does this in 30 lines, the VLA is trained to imitate it, so matching it is the best case.
A VLA does not belong in the inner flight loop and is not put there: it only picks setpoints at 10 Hz, and everything
timing- or safety-critical stays in the controller and the governor.

```
text + top-down image + state --HTTP--> SmolVLA (policy_server.py) --> raw (vx,vy,vz,yaw_rate)
   raw --> safety.Governor (validity, clip, rate, geofence + no-fly look-ahead, altitude band; latched LAND on breach/low battery/link loss)
       --> CascadedPID(vel_sp, yaw_sp) --> mixer --> motors            [sim; real drone: cflib commander, NOT written for the VLA]
```

## Decisions that matter
- **Scripted takeoff/landing, VLA flies only the cruise.** Episodes start hovering at 0.6 m; the governor lands the drone on any
  abort. The VLA never takes off, lands or switches modes.
- **Observation image = synthetic top-down render** (coloured floor markers, grey no-fly boxes, drone dot + heading, altitude
  bar), 256x256 in the `camera1` slot. Not the AI-deck camera (grayscale QVGA, no scene to ground colours in at this stage).
- **State** `x, y, z, sin yaw, cos yaw, vx, vy, vz, battery` (world frame, battery 0..1). Real flight needs Lighthouse/Flow
  positioning as in Phase D.
- **Limits**: `vx, vy +-0.5 m/s`, `vz +-0.3`, yaw rate `+-0.8 rad/s`: half of the controller's `Gains` (1.0 / 0.8). Test compares.
- **Same safety rules as Phase D** (`scan/runner.py _safety`): `WarehouseFence(wh)` adapts `config/warehouse.yaml` (geofence,
  margin, min/max altitude, no-fly boxes, battery `low_frac`); `RectFence` is the demo room used by the mock.
  `scripts/*_vla.py --warehouse config/warehouse.yaml` uses the real map (the env's markers then land in that room).
- **No bypass**: `runner.run_episode` is the only path to `env.step` and always calls the governor; no `--no-safety` flag.
- Single drone only. Multi-drone separation (the runner's 0.15 m abort) is not part of the VLA path.

## Safety governor (`src/crazyflie_swarm/vla/safety.py`)
Latched **LAND** (descend in place at 0.2 m/s, horizontal braked; stays until `reset()`), triggered by: e-stop request,
battery < `low_frac`, tilt > 45 deg, hard geofence breach (outside the fence shrunk by margin/2, as the runner), inside a no-fly
zone, above max_alt + 0.2, no command for 3 s. Otherwise per step: no answer -> hold 0.5 s then hover; NaN/wrong size -> hover;
clip to limits; rate limit (1.0 m/s^2 up, 3 brake); horizontal look-ahead: points 0.25...1 s ahead must stay inside the fence
(margin 0.4 m) and outside every no-fly zone grown by 0.2 m, else the horizontal velocity is scaled 0.75/0.5/0.25/0; already
in a margin band -> only motion along the escape direction; vertical: stay in `[min_alt, max_alt - 0.1]` over the look-ahead.
Every stage only reduces velocities (fuzz test: 3000 random commands/positions, predicted position always inside).
The governor's "E-STOP" is a controlled landing; the motor-cut E-STOP stays the separate hand-held / web button (HANDOFF checklist).
It is a software net for the simulation and a first indoor test, not a certified safety system.

## Files
```
src/crazyflie_swarm/vla/ contract.py  safety.py (RectFence, WarehouseFence, Governor)  env.py (scenario + MockCfEnv: kinematic | real CascadedPID)
                         expert.py (visibility-graph routing around no-fly)  isaac_env.py (IsaacSwarm + ExternalMission, UNRUN)
                         protocol.py runner.py dataset.py render.py (identical copies of 09's)  factory.py  policy_server.py (UNRUN)
scripts/                 collect_vla_demos.py  evaluate_vla.py  run_vla.py        (--backend mock|isaac, --body kinematic|controller)
tools/to_lerobot.py      train_vla.sh     tests/test_vla_safety.py  tests/test_vla_pipeline.py
```
(No `common/vla_cmd` existed when this was written; one appeared in `../common/vla_cmd` while it was in progress. It was NOT reused: its action contract is a 3-D normalised command with a camera, no safety governor, and it was still changing. Consolidating is possible later; the governor and the top-down observation would stay project-specific.) The four generic modules are copies of `09_go2_locomotion`'s: keep in sync.

## Run-book
CPU today: `python3 -m pytest tests/test_vla_safety.py tests/test_vla_pipeline.py`;
`python scripts/evaluate_vla.py --policy expert --body controller --episodes 20`; `python scripts/run_vla.py --policy expert --task "fly to the blue marker"`.

GPU box (all UNRUN, in order):
1. Phase D steps 1-2 first (`gpu/RUNBOOK.md`: import cf2, hover check) so the body and `IsaacSwarm` are known to work.
2. `.venv-vla`: `../07_so101_vla/tools/setup_vla_venv.sh`.
3. `python scripts/evaluate_vla.py --backend isaac --headless --policy expert --episodes 30 --name expert_isaac` (governor on).
   Inspect it before collecting: `IsaacCfEnv` teleports the drone to hover, holds each command 50 physics steps, and reads pose via `RigidPrim`.
4. `scripts/collect_vla_demos.py --backend isaac --headless --episodes 300 --seed 0 --out data/raw/run0` (+ `--seed 500 ... run1`); same command resumes.
5. `tools/to_lerobot.py --raw data/raw --out data/lerobot/cf_cmd` (`--check-only` needs no lerobot), `./train_vla.sh start`.
6. `policy_server.py --checkpoint outputs/smolvla_cf_cmd/checkpoints/last/pretrained_model`, then
   `scripts/evaluate_vla.py --backend isaac --headless --policy vla --name smolvla_cf_4k --episodes 100` (+ `--heldout-phrasing`).
   Report success + Wilson CI next to the expert, governor aborts per episode, flag counts.
7. Real drone: **not written.** It needs a cflib adapter that feeds governed setpoints to the commander (velocity or short `go_to`
   hops) and the Phase D first-day checklist. Do it only after step 6 and a long clean mock/Isaac run with the governor.

## Not verified / known limits
- Isaac: `isaac_env.py` (teleport via `set_world_poses`, ground-truth pose, world-frame velocity units, 50 sub-steps), PhysX body.
- Real hardware: nothing. cflib is not imported anywhere in the VLA code.
- LeRobot calls/flags and a 4-D action head on `smolvla_base` with one camera: mirrored from 07/02, never run.
- The mock body is a first-order lag or a numpy rigid body, not PhysX; no wind, ground effect, downwash, rotor lag, battery sag.
- Battery is a linear drain model. No sensing of obstacles: the no-fly zones and fence are map knowledge; an unmapped object is not avoided.
- Held-out phrasing is two new templates, not open vocabulary; three colours only.
