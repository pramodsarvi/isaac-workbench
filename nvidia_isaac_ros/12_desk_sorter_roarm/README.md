# desk_sorter_roarm: desk / lab sorter on a Waveshare RoArm-M2-S

You type or say **"put the marker in bin 2"**, **"put all the fruit in the tray"** or **"clear the desk"**. The arm
picks up each named object and drops it into the right bin. If it can't find the object, it says so. If it doesn't
know a word, it asks. Every run is logged, and the e-stop latches.

This is Phase A of [docs/REAL_WORLD_PLAN.md](../../docs/REAL_WORLD_PLAN.md). The robot side is reused from
[02_roarm_m2s_pick](../02_roarm_m2s_pick/): kinematics, the 15-object catalog, the scripted expert, the Isaac Sim env
and the SmolVLA/Qwen servers. It is **imported, not copied** (`src/desk_sorter/paths.py` puts `../02_roarm_m2s_pick/src`
on `sys.path`).

**Status (2026-12-04): no hardware, no GPU yet.** The app, the safety layer, the mock robot and world, the planner,
the executor, the web UI, the eval tooling and the camera perception pipeline (ArUco table calibration,
colour/OWLv2/VLM detectors, `CameraWorld` with verify-after-pick) and the Phase B kitting & QC station (kits,
kit planner, slot QC with reports, UI) run on a Mac, with 125 CPU tests passing (+1 optional OWLv2 test). No real camera image has been processed yet. The real-arm driver follows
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
.venv/bin/python -m pytest -q tests                                  # 125 tests with cv2 (+1 optional OWLv2), ~40 s
./run.sh                                     # = ./run.sh --backend mock; open http://127.0.0.1:8790
./run.sh --fast --objects 5 --seed 3         # no real-time pacing, 5 random objects
python scripts/chat_sim.py --fast              # type instructions in the terminal (or `echo "..." > logs/chat.fifo`): instruction | status | reset | stop | estop | unlatch | help | quit; any backend/world option works (= run_app.py --chat)
./run.sh --world camera --fast                # camera pipeline: rendered table camera + colour detector, verified picks
./run.sh --layout kit --fast                  # kitting demo: type "build repair kit A", then "check kit"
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
Other options: `--policy expert|vla`, `--world mock|fixed|sim|camera`, `--camera <index|path|sim|synthetic>`,
`--detector color|owlv2|vlm`, `--vlm` (ask 02's Qwen server when the rules find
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

## Kitting & QC station (Phase B)
Type **"build repair kit A"**: the app looks at the kit tray and the table, plans, packs the tray slot by slot and
then checks it with the camera. **"check kit"** (or "check repair kit B") runs only the check, e.g. on a tray a person
packed. "list kits" lists them.

- **Kits** live in `config/kits.yaml`: `{object, qty, slot | slots}` per kit, plus the tray (`tray: 4`), the reject
  bin (`reject_bin: 3`) and a demo layout. The **kit tray** is a `slots:` bin in `config/cell.yaml` (bin 4, 2 x 2
  slots of 8 cm at x 0.17, y 0.25). Each slot is its own bin (id 41-44) for the executor and the camera; slot 1 is
  near-left, 2 near-right, 3 far-left, 4 far-right as seen from the robot. Every slot is IK-checked by the tests.
- **Planner** (`app/kitting.py`): it keeps slots that are already right, moves a kit part that sits in the wrong slot
  straight to its own slot, sends wrong or extra items to the reject bin, then picks from the table in slot order.
  If stock is missing, or a slot holds something it cannot identify, it asks: *"I cannot complete repair kit B:
  missing red cube for slot 3 ... Say 'continue' to build a partial kit or 'cancel'."* If a reject fails, the slot is
  blocked: nothing is dropped onto the leftover item.
- **QC** (`app/qc.py`): one camera frame, the detector over all catalog objects, one detection per blob, mapped to a
  slot by its table position (the slot ROI). Each slot gets ok / missing / wrong / extra / unexpected / empty /
  uncheckable (white objects for the colour detector) / uncertain (the expected name is only the runner-up). The
  verdict is pass, fail or check_by_hand. Reports go to `logs/kits/<kit>/<time>_<backend>_qc.{json,md,png}` (the PNG
  is the annotated image), with one line per check in `history_<backend>.jsonl`.
- **Where QC gets its image:** `--world camera` uses the real table camera. The mock world (`./run.sh --layout kit`)
  renders the mock scene through `camera.yaml` `synthetic_camera` with the colour detector; without cv2 it falls back
  to ground truth. `--world fixed` has no camera, so there is no QC and the operator checks the tray.
- **UI:** a "Kitting & QC" card with the kit picker, Build / Check buttons, a Build partial kit / Cancel prompt on a
  shortage, per-slot progress, the last QC (per-slot table, annotated image, json/md/png download) and the QC history.
  API: `GET /kits`, `GET /kit/status`, `GET /kit/history?kit=...`, `GET /kit/report?id=...&fmt=json|md|png`,
  `POST /kit/build|check {"kit": ...}`, `POST /kit/continue`, `POST /kit/cancel`.
- **Real trials:** [eval/PROTOCOL.md](eval/PROTOCOL.md) "Kitting & QC trials" and `record_trial.py kit-schedule |
  kit-next | kit-add | kit-summary`. These report kit completion rate, slot error rate, time per kit and QC
  agreement with the operator.

## Shopping list (prices approximate, late 2026; check before buying)
| Item | Why | Approx. |
|---|---|---|
| Waveshare **RoArm-M2-S** (or M2-Pro: same geometry and firmware, metal servos) | the arm; ESP32 board, USB + Wi-Fi JSON control | $170-200 (Pro ~$260-300) |
| 12 V power supply (check whether the kit includes one; 12 V / 5 A) | servos | $0-15 |
| USB cable for the ESP32 board (check the port type on arrival) | serial control, firmware updates | $5 |
| **Table camera: 1080p USB webcam** (UVC, manual/fixed focus, MJPG 1080p30; e.g. Logitech C920/C922-class ~$50-70, generic 1080p ~$20-35) | `--world camera`: finds objects, verifies picks; also VLA `camera1` | $20-70 |
| Camera mount: desk clamp arm / overhead boom with 1/4" screw (camera 45-65 cm above the table, looking down) | fixed pose: calibration is only valid while the camera does not move | $15-30 |
| Print + card: the ArUco sheet (`config/aruco_sheet.pdf`, A4) glued to stiff card; optional 9x6 checkerboard (25 mm) on card | table calibration; intrinsics | $0-5 |
| Wrist camera: mini USB camera module (2 MP, ~90° FOV) + 3D-printed or zip-tied mount on the forearm | VLA `camera2`; 02's sim puts it 10 cm behind the jaw tips | $20-40 |
| 3 small bins/trays (~12-15 cm, low walls under 5 cm) | bins 1-3 | $10-15 |
| C-clamp or heavy base plate | the arm must not tip or slide | $10 |
| Objects matching 02's catalog: fake lemon/banana/strawberry/plum, marker, golf ball, foam brick, dice, 3.5 cm coloured cubes, small cans | seen/unseen objects | $15-30 |
| Tape measure + painter's tape | measure the cell, mark object spots | $5 |
| **Total** | | **~$280-470** |

The VLA takes two images (scene + wrist), so buy **two cameras** eventually. The table camera alone is enough for
the expert + `--world camera` (perception, verification). The wrist camera is only needed for the VLA.

## Configuration
- `config/cell.yaml`: bins (id, names, centre and size in the robot base frame, drop height, whether a VLA may serve
  the bin), the default bin, the object area, fixed spots for the camera-less real world, safety limits and executor
  settings (fps, `time_scale`, retries, server URLs). A test checks that every bin is reachable (IK) and stays clear
  of the object area.
- `config/calibration.yaml`: `real = sign * sim + offset` per joint. The defaults come from reading the firmware
  source and are **UNVERIFIED**. `tools/calibrate.py` measures them.

## Camera (`--world camera`)
A fixed USB webcam looks at the table. A printed ArUco sheet maps the table plane to the robot base frame, so a
pixel becomes (x, y) in metres. A detector finds the named object; the expert grasps it along its long axis (yaw from
the footprint's minimum-area rectangle). After the pick the camera checks where it went: in the bin = **success**
(verified, not "unverified"), still on the table = retry, vanished = failed (or unverified if the bins are outside the
image), another object moved = wrong_object. Two similar candidates -> it asks which one.
```bash
pip install -r requirements.txt                       # opencv-contrib-python-headless (cv2.aruco)
python tools/make_aruco_sheet.py --origin 0.20 -0.03  # config/aruco_sheet.pdf + aruco_board.yaml; print at 100 %
# optional (angled camera): checkerboard intrinsics
python tools/calibrate_camera.py capture --out logs/checker --count 20
python tools/calibrate_camera.py intrinsics --images logs/checker --pattern 9 6 --square 0.025
python tools/calibrate_camera.py extrinsics          # sheet on the table at its origin -> camera.yaml calibrated
python tools/calibrate_camera.py check               # any time later: error in mm at the markers
./run.sh --backend serial --port /dev/cu.usbserial-XXXX --world camera
```
| Detector | What it finds | Speed (Mac CPU) | Licence |
|---|---|---|---|
| `color` (default) | 02 catalog objects with a distinct colour: 4 cubes, 2 cans, orange ball, strawberry/plum/foam brick (red, told apart by size/shape), banana/lemon (yellow), marker (black). Not the white golf ball or dice | ~20 ms (960x960) | own code, OpenCV Apache-2.0 |
| `owlv2` | anything nameable (open vocabulary): `pip install -r requirements-vision.txt` | ~2.3 s per image (960x960, measured, any number of names) | model `google/owlv2-base-patch16-ensemble` Apache-2.0 |
| `vlm` | 02's Qwen2.5-VL-3B server (GPU box), one request per name | GPU: ~1 s/name (est.) | Qwen2.5-VL-3B: Qwen research licence (check before commercial use) |

Settings in `config/camera.yaml`: source (webcam index, 1920x1080 MJPG, fixed focus), detector thresholds
(`min_score`, `ambiguity_margin`), `table_roi`, `colors` (marker = black), `verify.bins_visible`.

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
src/desk_sorter/app/     tasks.py (Cell, Bin, Tray, PickTask, outcomes), parser.py, world.py (Mock/Sim/Fixed/Camera), policy.py
                         (expert->bin, VLA client), executor.py, service.py (queue, kit jobs), web.py (UI), voice.py,
                         runlog.py, kitting.py (kits.yaml, kit commands, kit planner), qc.py (slot QC, reports)
src/desk_sorter/vision/  camera.py (webcam/replay/synthetic/sim), geometry.py (CameraModel), aruco_board.py,
                         detect.py (color/owlv2/vlm, choose), synthetic.py (test renders)
src/desk_sorter/stats.py Wilson CI, split summary, exit criteria; kit summary + proposed Phase B criteria
scripts/                 run_app.py (the app), sim_e2e.py (app end to end in Isaac Sim)
tools/                   probe_roarm.py, calibrate.py, make_aruco_sheet.py, calibrate_camera.py
eval/                    PROTOCOL.md, record_trial.py, trials/ (results: commit them)
gpu/                     RUNBOOK.md, run_all.sh
config/                  cell.yaml (bins + kit tray), kits.yaml, calibration.yaml, camera.yaml, aruco_board.yaml, aruco_sheet.{pdf,png}
tests/                   CPU tests (125 + 1 optional OWLv2; test_kitting.py = Phase B)
logs/                    runs/*.jsonl (every app run), kits/<kit>/ (QC reports + history; mock ones git-ignored)
```

## Stages
- [x] 1. App on the Mac with the mock backend: planner, executor (expert + fake VLA server), safety, UI, logs, eval tooling (CPU-tested)
- [x] 2. Real-arm driver + command table + probe/calibration tools (written from firmware source; **not run on hardware**)
- [ ] 3. GPU box: `gpu/run_all.sh` (expert bound, collect, train, 3-split eval, app e2e in Isaac Sim)
- [ ] 4. Hardware day: probe, calibrate, fixed-spot picks with the expert
- [~] 5. Cameras + real perception world: written and CPU-tested on rendered images (ArUco calibration, colour/OWLv2/VLM detectors, CameraWorld verify-after-pick); **not run with a real camera**
- [ ] 6. Real teleop demos, mixed sim+real training, 3x20 real trials (exit: >= 80% seen, < 5% wrong object)
- [~] 7. Phase B kitting & QC station: kits.yaml, kit tray slots, kit planner (shortage / already placed / relocate / reject), slot QC with JSON/MD/PNG reports + history, UI, kit trial protocol; CPU-tested on mock + rendered images (43 tests); **no real kit built or checked yet**
