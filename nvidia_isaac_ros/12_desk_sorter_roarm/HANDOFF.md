# HANDOFF: desk_sorter_roarm

State on 2026-12-04. Read `HISTORY.md` (decisions, timeline) and `README.md` too. Update this before you stop.

The user has **no hardware yet** (they will buy a RoArm-M2-S) and **no GPU right now**. Everything that runs on a Mac
CPU has been run. Everything else is written but has never run.

## Where it stands
| Part | Status | Evidence |
|---|---|---|
| Planner (text -> picks, clarifications, VLM hook) | **verified on CPU** | `tests/test_parser.py` |
| Executor: expert retargeted to bins, VLA client, retry-once, not_found, wrong_object, e-stop | **verified on CPU** (MockRobot + MockWorld + a fake VLA HTTP server) | `tests/test_executor_app.py` |
| Safety layer: limits, workspace, table collision, jump, speed clamp, e-stop latch, watchdog | **verified on CPU**; 02 expert trajectories to all 3 bins pass with 0 rejections | `tests/test_robot_safety.py` |
| Web UI + queue + run logs | **verified on CPU**: the mock app was started, sent requests with curl, two picks succeeded, clarification for "stapler", e-stop latched mid-pick and cleared the queue, then stopped | `tests/test_executor_app.py::test_app_queue_and_web_ui`, manual run 2026-12-04 |
| Eval protocol + `record_trial.py` + Wilson CI (identical to 02's formula) | **verified on CPU** | `tests/test_stats_protocol.py` |
| Real driver (`RoArmSerial`, `RoArmHTTP`), command table | **written, tested only against fakes** | `tests/test_calibration_protocol.py` (fake serial port, fake HTTP opener) |
| Calibration defaults (`config/calibration.yaml`) | **UNVERIFIED**: derived by reading the firmware source against 02's FK | `verified: false` in the file |
| `SimRobot`, `SimWorld`, `scripts/sim_e2e.py`, `run_app.py --backend sim` | **never run** (no Isaac on the Mac) | `gpu/run_all.sh` step 7 |
| `gpu/run_all.sh` | `bash -n` and `DRY_RUN=1` checked on the Mac; **never run for real** | |
| Voice (faster-whisper) | written, **not tested** (optional) | |
| Camera-based real world (perception) | **not built** | stage 5 |

CPU tests: `python -m pytest -q tests`. **52 passed** in ~15 s (Python 3.12 venv with requirements.txt). They need
numpy, scipy, pyyaml and usd-core.

## Assumptions about the Waveshare JSON protocol (verify first!)
Source: Waveshare firmware `github.com/waveshareteam/roarm_m2`, `RoArm-M2_example/json_cmd.h` + `RoArm-M2_module.h`
+ `uart_ctrl.h` + `http_server.h`, fetched 2026-12-04 (main branch). All of it is in
`src/desk_sorter/robot/roarm_protocol.py`:

| Item | What it says | Risk |
|---|---|---|
| T:102 `{"T":102,"base","shoulder","elbow","hand","spd","acc"}` | joints in **radians**, firmware convention | IDs/field names may differ on older firmware |
| `spd` of T:102 | servo **steps/s** (4096 per turn). Feetech ST servos treat **0 as max speed**. The driver never sends < 50 or > 2000 | if the unit is different, moves will be too fast or too slow: probe checks this |
| `acc` | servo acceleration register (we send 10, as the example does) | |
| T:105 -> `{"T":1051, x,y,z (mm), b,s,e,t (rad), torB,torS,torE,torH}` | feedback; `t` = gripper angle in gripper mode | |
| T:0 / T:999 | emergency stop / clear emergency flag | whether T:0 also drops torque is **unknown** |
| T:210 `cmd` 0/1 | torque off/on (calibrate.py uses it to pose the arm by hand) | |
| T:114 `led` | LED (probe uses it as a harmless "right device" check) | |
| Serial | 115200 baud, one JSON object per line, replies as JSON lines | |
| HTTP | `GET http://<ip>/js?json=<url-encoded JSON>`, body = the reply JSON; AP-mode IP 192.168.4.1 | |
| Joint conventions | base + = left; shoulder + = forward/down; elbow + = down, pi/2 = forearm horizontal; hand ~3.14 = closed, 1.57 = open; clamps: base +-pi, shoulder +-pi/2, elbow servo 512..3071 steps (-0.785..3.14 rad), hand 700..3396 steps (1.07..5.21 rad) | the sim->real mapping in `calibration.yaml` follows from this: base sign -1, shoulder sign -1, elbow +1/0, hand -1/+pi |

The geometry also needs checking: firmware L1 (base height) is 126.06 mm, while the URDF has 123.06 mm (3 mm, noted
in 02 `assets/robots/roarm_m2s/SOURCE.md`).

Note: 02's HANDOFF says that project's hardware would be a **RoArm-M2-Pro**, while this project assumes the
**M2-S**. They share geometry and firmware, so nothing here depends on the variant, and the driver is
variant-agnostic. 02's sim masses follow `ROARM_VARIANT` (default `m2pro`). Set `ROARM_VARIANT=m2s` on the GPU box if
the M2-S is bought.

## First day with hardware (checklist)
1. Assemble the arm per Waveshare's guide. **Clamp the base to the table.** Power it with 12 V. Check the stock web
   app works: join its Wi-Fi AP and open 192.168.4.1. Note the **firmware version** shown.
2. Mac: `.venv/bin/pip install -r requirements.txt`. Find the port with `ls /dev/cu.*` (CP210x/CH340 driver if
   none shows up).
3. Run `python tools/probe_roarm.py --serial /dev/cu.usbserial-XXXX`. This is read-only: feedback x3 and an LED
   blink. Everything should be OK. If the feedback does not parse, read the raw lines it prints and fix
   `roarm_protocol.parse_feedback` / `COMMANDS`.
4. Run `python tools/probe_roarm.py --serial ... --move --joint base --delta 0.05`. One ~3° move, slow, then back.
   - Check that it moved by about delta and that the **direction is "left"** for + (firmware convention).
   - Repeat for `--joint shoulder` (+ should lean forward), `--joint elbow` (+ should go down) and
     `--joint hand --delta -0.1` (should open).
   - Write the answers below.
5. Run `python tools/calibrate.py --serial ...`. Torque goes off: **support the arm**. Hold pose A (L-shape forward,
   claw closed) and pose B (reach left, flat, jaws 44 mm apart). Compare the fitted signs and offsets with the
   defaults; any "differs" flag means the firmware reading was wrong somewhere. Save.
6. Run `python tools/calibrate.py --serial ... --verify`. It moves slowly to home, the L-shape and claw open. Check by
   eye that the pose matches the description.
7. Set `executor.time_scale: 2.0` in `config/cell.yaml`. Measure the bins from the base centre and fix
   `bins[].center`. Put 1-3 objects on the `fixed_layout` spots.
8. Run `./run.sh --backend serial --port ...`, open the UI, type "put the lemon in bin 2", **hand near the e-stop**.
   The outcome will be `unverified` (no camera): score it by eye.
9. If grasps are off by a constant offset, look at base height (3 mm), calibration offsets and the claw `GRASP_Y`
   before changing anything else.
10. Set `VERIFIED_ON_HARDWARE = True` in `roarm_protocol.py`, record the firmware version and the probe report
    (`logs/probe_*.json`) here, then commit.

Observed on hardware: *(fill in: firmware version, spd unit OK?, directions per joint, T:0 behaviour, latency of
T:105 over serial and over HTTP)*

## GPU box (whenever available)
`gpu/run_all.sh`, see `gpu/RUNBOOK.md`. Step 7 is the first time any Isaac code in this project runs. Expect small
fixes in `SimRobot._send`, which steps several control periods for big jumps, and in `SimWorld.where`, which uses
z > 0.12 as "held".

## Next steps, in order
1. Buy the hardware (README shopping list: **two** cameras).
2. Run the GPU pipeline when a box is free. It does not need the hardware.
3. Hardware day (checklist above).
4. Camera world: scene + wrist USB cameras, an object detector (or 02's Qwen grounding) and table-plane unprojection
   with a measured camera pose. Then the VLA can run on the real arm (`--policy vla`, bin 1 only).
5. Real teleop demos (no leader arm: kinesthetic teaching with torque off + T:105 recording still needs writing, or recorded expert runs), then mixed sim+real training, then
   3x20 trials (`eval/PROTOCOL.md`).

## Known gaps (cheap to hit, not fixed yet)
- Sim e2e: bins 2 and 3 are only marked areas on the sim table, with no walls, so round objects (balls, lemon) can
  roll out and count as failures. `sim_e2e.py` reports `per_bin`. Compare only bin 1 (the tray) with step 1's expert
  number.
- Real driver: `is_moving()` polls T:105 each time, so serial/HTTP latency (unmeasured) sets the speed of `move_to`.
  The executor's 15 Hz stream does not wait for arrival. If the real arm lags, raise `executor.time_scale`.
- Real arm e-stop: T:0 waits for an in-flight T:102. Over HTTP that is up to the 1 s timeout. The software latch is
  immediate.
- Web "Home" with the sim backend is deferred to the main loop. E-stop from the web thread latches in software only:
  the sim arm finishes its last <= 1-step target.

## Gotchas (do not re-learn)
- 02's `roarm.expert` imports `roarm.scene`, which imports `pxr`. On a Mac this needs `pip install usd-core`.
- Do not import 02's `vla_server.py` / `vlm_server.py` / `run_vla.py`: they parse args, load torch or start Isaac at
  import. Only their HTTP protocol and formulas are reused.
- The 02 VLA only knows "put it in the tray". Bins with `vla: false` silently use the expert, which the result's
  `detail` says.
- The jaw tips come within **5 mm** of the table during 02 expert grasps. `safety.table_margin` is 2 mm. Do not raise
  it without rerunning `test_expert_trajectories_pass_safety`.
- Isaac Sim must be stepped on the main thread. `SimRobot`/`SimWorld` return cached values to other threads, and the
  watchdog does not poll the sim.
- Kill the app by pid: `pgrep -f "[r]un_app.py"`. Never use a bare `pkill -f run_app` (it matches your own shell).
- `logs/runs/*_mock.jsonl` is git-ignored. Real-arm run logs are not: commit them with the trials.
