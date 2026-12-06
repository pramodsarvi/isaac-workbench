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
| Camera perception: sources, ArUco table calibration, colour/OWLv2/VLM detectors, `CameraWorld` + verify-after-pick, web snapshot | **verified on CPU with rendered images only**; never seen a real webcam frame | `tests/test_vision.py`; mock app `./run.sh --world camera --fast` run 2026-12-04 (lemon -> bin 2 verified success; golf ball -> "can't find") |
| Phase B kitting: `kits.yaml`, kit tray slots (bins 41-44), kit planner (shortage question, already placed, relocate, reject, blocked slot), kit picks out of slots | **verified on CPU** (MockRobot + MockWorld; slots IK-checked; expert trajectories into every slot pass the safety layer) | `tests/test_kitting.py`; mock app `./run.sh --layout kit --fast` run 2026-12-04: "build repair kit A" 4/4 placed, QC PASS; "check kit" PASS; "build repair kit B" asked about the missing 2nd red cube, "continue" relocated two parts and rejected two, QC FAIL on the empty slot 3 as expected |
| Kit QC: slot ROI, per-slot judging, JSON/MD/PNG report, history, UI card + downloads | **verified on CPU with rendered images only** (correct kit passes; swapped / missing / wrong / extra / unused-slot / same-colour wrong parts fail on the right slot; white objects = uncheckable) | `tests/test_kitting.py`; UI script run in node with a stub DOM against captured `/kit/status` (shortage prompt + done) |
| OWLv2 detector | one real inference on the Mac CPU: **2.3-2.8 s** per 960x960 image (1-15 names, `owlv2-base-patch16-ensemble`, transformers 5.26, torch CPU); blue/red cube found within 3 mm; a flat yellow banana render was **not** found; grey bins scored 0.43-0.48 as "blue cube" | `DESK_SORTER_OWLV2=1 pytest -k owlv2` |

| Chat entry point `scripts/chat_sim.py` (stdin + `logs/chat.fifo`; instruction/status/reset/stop/estop/unlatch/help/quit) | **verified on CPU, mock backend only**; `--backend sim --headless` RAN 2026-12-06 (see HISTORY; no code changes needed); real arm and `--world camera` with chat never run | `tests/test_chat.py`; piped stdin run 2026-12-06 |

CPU tests: `python -m pytest -q tests`. 2026-12-06: **144 passed, 1 skipped** (was 125 + 1; +19 chat tests, rest unchanged). Earlier note: **125 passed, 1 skipped** in ~40 s (Python 3.12 venv with cv2, torch and
transformers). In a plain requirements.txt venv without cv2: **86 passed, 10 skipped** (the vision module and
cv2-dependent kitting tests skip, and kit QC falls back to ground truth). They need numpy, scipy, pyyaml, usd-core
and opencv-contrib-python-headless (vision tests skip without cv2.aruco). The
skipped one is the OWLv2 inference test: `pip install -r requirements-vision.txt` and `DESK_SORTER_OWLV2=1`.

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

### Camera, first day (after step 8 works with `--world fixed`)
11. Mount the webcam 45-65 cm above the table, looking down at the object area **and the bins** (then
    `verify.bins_visible: true`). Tighten everything: the calibration is only valid while the camera stays put.
    Disable autofocus (`autofocus: false`; on macOS some webcams ignore it: use the vendor tool to lock focus).
12. `python -c "import cv2; c=cv2.VideoCapture(0); print(c.read()[0], c.get(3), c.get(4))"`: True and 1920x1080
    (fix `source.index`/size in `config/camera.yaml`; macOS asks for camera permission for the terminal).
13. `python tools/make_aruco_sheet.py --origin 0.20 -0.03`, print `config/aruco_sheet.pdf` at **100 %**, **measure
    the 100 mm bar** (if it is e.g. 98 mm, rerun with `--scale 0.98`), glue to stiff card.
14. Lay the sheet with the crosshair at (0.20, -0.03) from the base centre, page top pointing away from the robot
    (a ruler square from the base; 1 mm here = 1 mm everywhere). Optional for an angled camera: checkerboard
    intrinsics first (`calibrate_camera.py capture` + `intrinsics`, rms < 0.5 px).
15. `python tools/calibrate_camera.py extrinsics`: all 6 markers seen, error < 2 mm. Open
    `logs/camera_calibration.png`: the 5 cm grid dots must sit where a ruler says they are; check a bin corner.
16. Remove the sheet. Put the red cube at a measured spot, run `./run.sh --backend serial --port ... --world camera`,
    the UI snapshot shows the box + yaw arrow; compare `x, y` of the detection (status/run log) with the ruler
    (< 1 cm). Then "put the red cube in bin 2": outcome must be **success** (camera-verified), not unverified.
17. Check lighting: no strong shadows or glare (the colour detector needs saturated colours; warm lamps shift red/
    orange). Tune `detector.min_score` / HSV ranges in `vision/detect.py COLORS` if needed and note it here.
18. Run `python tools/calibrate_camera.py check` (sheet back) at the start of every session; > 5 mm = recalibrate.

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
4. Camera world on the real camera (checklist 11-18). The table-camera world is built; a **wrist camera** source and
   an observe() that gives the VLA scene + wrist images are still missing, so `--policy vla` on the real arm is not
   possible yet.
5. Phase B on the real cell, once 3-4 work: make a real kit tray with 2 x 2 slots of 8 cm (tape on cardboard is
   enough) and put it at `cell.yaml` bin 4. Measure its centre, keep it **inside the camera image**, and check that
   `./run.sh --world camera` sees the four slot outlines in the right place on the snapshot. Then run
   "check kit" on hand-packed trays (the `human_check` condition) **before** letting the robot build. Then
   `record_trial.py kit-schedule` and `eval/PROTOCOL.md` "Kitting & QC trials".
6. Real teleop demos (no leader arm: kinesthetic teaching with torque off + T:105 recording still needs writing, or recorded expert runs), then mixed sim+real training, then
   3x20 trials (`eval/PROTOCOL.md`).

## Known gaps (cheap to hit, not fixed yet)
- Sim e2e: bins 2 and 3 are only marked areas on the sim table, with no walls, so round objects (balls, lemon) can
  roll out and count as failures. `sim_e2e.py` reports `per_bin`. Compare only bin 1 (the tray) with step 1's expert
  number.
- Real driver: `is_moving()` polls T:105 each time, so serial/HTTP latency (unmeasured) sets the speed of `move_to`.
  The executor's 15 Hz stream does not wait for arrival. If the real arm lags, raise `executor.time_scale`.
- Real arm e-stop: T:0 waits for an in-flight T:102. Over HTTP that is up to the 1 s timeout. The software latch is
  immediate.
- Camera world: the arm is not masked out of the image. Verification runs after the expert has gone home; if the
  arm at home hides an object or a bin, raise the camera or move home. A claw that still holds the object (failed
  release) looks like "gone" = failed (bins visible) or unverified.
- Colour detector: two touching same-colour objects merge into one blob (wrong size -> low score -> not found, not a
  wrong grasp). The banana's curved shape gives a yaw from its bounding rectangle, fine for 02's grasp slice.
- OWLv2 false positives: grey bins scored ~0.45 as "blue cube" on a render. For verification that can fake a success,
  so use `color` for `--world camera` where possible, set `table_roi`, or raise `owlv2_min_score`.
- Position at height: with only a homography (no intrinsics), an angled camera sees an object's top shifted by
  up to h * tan(angle) (2-3 cm for a 6.5 cm can at 45°). Do the checkerboard intrinsics for angled mounts.
- `SimCamera.model()` assumes USD's default 20.955 mm aperture for 02's scene camera: unverified in Isaac.
- Web "Home" with the sim backend is deferred to the main loop. E-stop from the web thread latches in software only:
  the sim arm finishes its last <= 1-step target.

- Kitting, identical parts (qty > 1): the planner, `any_instance` locate and `in_bin` verification support them, but
  `MockWorld` keys objects by name, so two copies of one part were **never executed end to end**. Kit B's second
  red cube is a shortage in the demo.
- Kitting, swap: if two parts sit in each other's slots, the planner rejects one to break the cycle. That slot is then
  short unless the table has another copy. Put it back on the table and build again.
- Kitting: the tray must be in the camera image. If it is not, every slot reads "missing" (no blobs), so QC fails
  loudly rather than passing. "Unknown" blobs (score < min_score) in a slot block it: the robot does not try to pick
  what it cannot name.
- Kit QC sees only what the detector knows: white objects (golf ball, dice) are "uncheckable" with `color`. A
  same-colour stand-in that also matches the footprint (e.g. a red object the size of the red cube) would pass. Use
  colour-distinct parts per tray, or OWLv2, and measure QC agreement (`human_check`) before trusting it.
- A reject counts as success once the item has left its slot (the reject bin is a pile the camera may not
  re-identify); if it fell on the table instead, the detail says so only in the run log.
- Kit requests are refused while the arm is busy or anything is queued (one look at tray + table plans the kit).
- QC was only exercised with the colour detector; OWLv2 / VLM QC is untested.
- "Damaged" parts (from the plan) are not detected; only presence and identity per slot.
- Kitting on the sim backend (`KitPlanTask` on the main thread, ground-truth QC) is **unrun**.
- Phase B exit thresholds (`stats.kit_exit_criteria`: >= 90 % clean completion, < 2 % slot errors, >= 95 % QC
  agreement, zero QC false passes) are my proposal; docs/REAL_WORLD_PLAN.md gives none.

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
- Kit tray slots are bins 41-44. Code that loops over `cell.bins` to mean "the 3 sort bins" must filter
  `cell.tray_slot(b)[0] is None` (`sim_e2e.py` does). `tests/test_robot_safety.py` now drives the expert into every
  slot too.
- Mock QC reports go to `logs/kits/` and are git-ignored (`*_mock_qc.*`, `history_mock.jsonl`). Real ones are not.
- Kill the app by pid: `pgrep -f "[r]un_app.py"`. Never use a bare `pkill -f run_app` (it matches your own shell).
- OpenCV: install `opencv-contrib-python-headless` only. Having `opencv-python` too (e.g. in env_isaacsim) shadows
  `cv2.aruco`; uninstall the other one. Images are RGB everywhere in `desk_sorter.vision` (convert at the edges).
- transformers >= 4.47 renamed OWLv2 post-processing to `post_process_grounded_object_detection`; detect.py tries both.
- `logs/runs/*_mock.jsonl` is git-ignored. Real-arm run logs are not: commit them with the trials.


## 2026-12-06 chat with --backend sim (actually run)
`flock ... python scripts/chat_sim.py --backend sim --headless` (env.sh sourced, stdin /dev/null, FIFO input): sim started, `status`, 'put the lemon in bin 2' -> planned (rules) and executed, `[chat] lemon: success` (73 s wall, 1 attempt); 2-pick instruction + `stop` dropped the 2nd pick (the running one finished: success); `reset` gave a new scene; `quit` shut Isaac down cleanly. `curl :8790/` returned the HTML, `/status` JSON. Not run: `estop`/`unlatch` in sim, GUI (non-headless), `--policy vla`, camera world. Caveat: in sim a pick blocks the main loop, so lines sent during a pick (incl. `status`) were answered only after it finished; `stop` sent 5 s into a pick was still honoured for the queued 2nd pick (the 'stop' reply appeared, 1 dropped).
