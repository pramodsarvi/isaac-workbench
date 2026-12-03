# desk_sorter_roarm: desk / lab sorter on a Waveshare RoArm-M2-S

You type or say **"put the marker in bin 2"**, **"put all the fruit in the tray"** or **"clear the desk"**. The arm
picks up each named object and drops it into the right bin. If it can't find the object, it says so. If it doesn't
know a word, it asks. Every run is logged, and the e-stop latches.

This is Phase A of [docs/REAL_WORLD_PLAN.md](../../docs/REAL_WORLD_PLAN.md). The robot side is reused from
[02_roarm_m2s_pick](../02_roarm_m2s_pick/): kinematics, the 15-object catalog, the scripted expert, the Isaac Sim env
and the SmolVLA/Qwen servers. It is **imported, not copied** (`src/desk_sorter/paths.py` puts `../02_roarm_m2s_pick/src`
on `sys.path`).

**Status (2026-12-04): no hardware, no GPU yet.** The app, the safety layer, the mock robot and world, the planner,
the executor, the web UI and the eval tooling run on a Mac, with 52 CPU tests passing. The real-arm driver follows
Waveshare's firmware source but has **never been sent to an arm**. The Isaac Sim path has **never run**. See
[HANDOFF.md](HANDOFF.md).

```
"put the lemon in bin 2, then the dice in bin 3"
   │  app/parser.py      rules: 02 catalog names/aliases/plurals/groups, bin names, "then", "clear the desk"
   │                     (unknown word -> "I don't know 'stapler'. Did you mean ...?"; optional Qwen VLM fallback)
   ▼
 queue ─► app/executor.py   per pick: world.locate(obj) ─► not found? "I can't find the X"
   │                        ─► 02 scripted expert retargeted to the bin  |  SmolVLA server (bin 1 = "the tray" only)
   │                        ─► where did it go? success / retry once / wrong_object / failed
   ▼
 robot/safety.py SafeRobot  joint limits, workspace box, table-collision (02 FK), jump + speed limits, watchdog, e-stop
   ▼
 MockRobot (numpy) | SimRobot (02 RoArmSim) | RoArmSerial / RoArmHTTP (Waveshare JSON: T:102 / T:105 / T:0 ...)
```

## Run it

### On a Mac, with no hardware (mock robot + mock world)
```bash
cd nvidia_isaac_ros/12_desk_sorter_roarm
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # numpy scipy pyyaml usd-core pyserial pytest
.venv/bin/python -m pytest -q tests                                  # 52 tests, ~15 s
./run.sh                                     # = ./run.sh --backend mock; open http://127.0.0.1:8790
./run.sh --fast --objects 5 --seed 3         # no real-time pacing, 5 random objects
```
`usd-core` is needed because 02's expert imports `roarm.scene` (pxr). It is a pip wheel and does not need Isaac.
The mock world is a small simulation: an object follows the claw when the claw closes on it, and drops where the claw
opens. Results are therefore checked, not assumed. The camera panel shows a top-down map.

### Backends
```bash
./run.sh --backend mock                                   # default
./run.sh --backend serial --port /dev/cu.usbserial-XXXX   # real arm over USB (Linux: /dev/ttyUSB0); world = fixed spots
./run.sh --backend http --host 192.168.4.1                # real arm over Wi-Fi (join the arm's AP, or use its LAN IP)
./run.sh --backend sim --headless [--policy vla]          # Isaac Sim on the GPU box (sources ../../env.sh)
```
Other options: `--policy expert|vla`, `--world mock|fixed|sim`, `--vlm` (ask 02's Qwen server when the rules find
nothing), `--voice` (Whisper: `pip install faster-whisper`), `--ui-host 0.0.0.0` (open the UI from a phone).

**Real arm before the camera exists:** use `--world fixed`, the default for serial and http. Put objects on the spots
listed in `config/cell.yaml` `fixed_layout`. The expert picks them blind, and you score each result with
`eval/record_trial.py`. This tests the driver, calibration and grasps without any perception.

### Web UI (`http://127.0.0.1:8790`)
The UI has a text box, a big **E-STOP** button (latches; "Reset e-stop" to continue), a "now" line, the queue,
results, messages and the camera snapshot. The JSON API is `GET /status`, `GET /snapshot.png`,
`POST /request {"text": ...}`, `POST /estop`, `POST /reset_estop`, `POST /home`, `POST /clear` and `POST /voice`.
```bash
curl -s -X POST -d '{"text":"put the banana in bin 2"}' localhost:8790/request
curl -s localhost:8790/status
```
Every run writes `logs/runs/<time>_<backend>.jsonl`. Each line is one event: request, plan, pick_start, pick_retry,
pick_result, safety_violation, estop, queue_cleared.

## Shopping list (prices approximate, late 2026; check before buying)
| Item | Why | Approx. |
|---|---|---|
| Waveshare **RoArm-M2-S** (or M2-Pro: same geometry and firmware, metal servos) | the arm; ESP32 board, USB + Wi-Fi JSON control | $170-200 (Pro ~$260-300) |
| 12 V power supply (check whether the kit includes one; 12 V / 5 A) | servos | $0-15 |
| USB cable for the ESP32 board (check the port type on arrival) | serial control, firmware updates | $5 |
| Scene camera: 1080p USB webcam + small tripod or clamp arm | VLA `camera1`, the "where is it" view | $25-45 |
| Wrist camera: mini USB camera module (2 MP, ~90° FOV) + 3D-printed or zip-tied mount on the forearm | VLA `camera2`; 02's sim puts it 10 cm behind the jaw tips | $20-40 |
| 3 small bins/trays (~12-15 cm, low walls under 5 cm) | bins 1-3 | $10-15 |
| C-clamp or heavy base plate | the arm must not tip or slide | $10 |
| Objects matching 02's catalog: fake lemon/banana/strawberry/plum, marker, golf ball, foam brick, dice, 3.5 cm coloured cubes, small cans | seen/unseen objects | $15-30 |
| Tape measure + painter's tape | measure the cell, mark object spots | $5 |
| **Total** | | **~$260-400** |

The VLA takes two images (scene + wrist), so buy **two cameras**. Camera code is not written yet (see HANDOFF).

## Configuration
- `config/cell.yaml`: bins (id, names, centre and size in the robot base frame, drop height, whether a VLA may serve
  the bin), the default bin, the object area, fixed spots for the camera-less real world, safety limits and executor
  settings (fps, `time_scale`, retries, server URLs). A test checks that every bin is reachable (IK) and stays clear
  of the object area.
- `config/calibration.yaml`: `real = sign * sim + offset` per joint. The defaults come from reading the firmware
  source and are **UNVERIFIED**. `tools/calibrate.py` measures them.

## Real arm, first day
`tools/probe_roarm.py` (read-only, then one 3° guarded move), then `tools/calibrate.py`, then `tools/calibrate.py
--verify`, then `./run.sh --backend serial ...` with `time_scale: 2.0`. The full checklist is in
[HANDOFF.md](HANDOFF.md).

## GPU box
`gpu/run_all.sh` runs one resumable pipeline: env check, 02 expert upper bound, demo collection, LeRobot
conversion, SmolVLA training, export, three eval splits, then this app end to end in Isaac Sim. Times and disk needs
are in [gpu/RUNBOOK.md](gpu/RUNBOOK.md).

## Evaluation on the real arm
[eval/PROTOCOL.md](eval/PROTOCOL.md) defines 20 trials per split (seen, unseen phrasing, unseen object), how to reset
the scene, and what counts as success or a wrong object. `eval/record_trial.py` handles the schedule, next, add and
summary steps, and reports success with a Wilson 95% CI and the wrong-object rate.

## Layout
```
src/desk_sorter/robot/   base.py (RobotBackend), mock.py, sim.py, roarm_protocol.py (THE command table),
                         roarm_real.py (serial/HTTP), calibration.py, safety.py (SafeRobot, watchdog)
src/desk_sorter/app/     tasks.py (Cell, Bin, PickTask, outcomes), parser.py, world.py (Mock/Sim/Fixed), policy.py
                         (expert->bin, VLA client), executor.py, service.py (queue), web.py (UI), voice.py, runlog.py
src/desk_sorter/stats.py Wilson CI, split summary, exit criteria
scripts/                 run_app.py (the app), sim_e2e.py (app end to end in Isaac Sim)
tools/                   probe_roarm.py, calibrate.py
eval/                    PROTOCOL.md, record_trial.py, trials/ (results: commit them)
gpu/                     RUNBOOK.md, run_all.sh
config/                  cell.yaml, calibration.yaml
tests/                   CPU tests (52)
```

## Stages
- [x] 1. App on the Mac with the mock backend: planner, executor (expert + fake VLA server), safety, UI, logs, eval tooling (CPU-tested)
- [x] 2. Real-arm driver + command table + probe/calibration tools (written from firmware source; **not run on hardware**)
- [ ] 3. GPU box: `gpu/run_all.sh` (expert bound, collect, train, 3-split eval, app e2e in Isaac Sim)
- [ ] 4. Hardware day: probe, calibrate, fixed-spot picks with the expert
- [ ] 5. Cameras + real perception world (detector or Qwen grounding + table-plane unprojection)
- [ ] 6. Real teleop demos, mixed sim+real training, 3x20 real trials (exit: >= 80% seen, < 5% wrong object)
