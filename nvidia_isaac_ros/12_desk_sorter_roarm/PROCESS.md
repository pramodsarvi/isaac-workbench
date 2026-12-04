# How 12_desk_sorter_roarm works

A small product built on top of 02's simulated RoArm-M2-S: a desk/lab sorter. The user writes or says what goes
where, and the arm does it, one pick at a time. Each pick is checked, retried once if it slipped, and logged.

```
 browser / curl / voice ──► app/web.py ──► app/service.py SorterApp ── queue ──► worker thread
                                              │ plan                                │
                                              ▼                                     ▼
                                   app/parser.py (rules, 02 catalog)        app/executor.py
                                   [optional: 02 Qwen VLM /ground]            │  per PickTask
                                                                              ├─ world.locate(obj)      (app/world.py)
                                                                              ├─ expert_to_bin(...)      (02 expert)
                                                                              │    or VLA /act loop      (02 vla_server)
                                                                              ├─ robot.send_joints(q)  15 Hz stream
                                                                              │     └─ SafeRobot checks ─► backend
                                                                              └─ world.where(obj) -> outcome, retry
```

## 1. Robot layer (`src/desk_sorter/robot/`)
- `base.RobotBackend` defines `get_joints`, `send_joints(q, speed)`, `gripper(open)`, `home`, `estop`, `reset_estop`,
  `is_moving` and `wait`. Joint angles are always **02 sim convention**: `[base, shoulder, elbow, gripper]` rad, with
  gripper 0 = closed.
- `MockRobot` reaches targets instantly (tests) or ramps at the commanded speed on a thread (UI).
- `SimRobot` maps each command to one control step of 02's `RoArmSim`.
- `RoArmSerial` / `RoArmHTTP` convert with `Calibration` and speak Waveshare JSON from `roarm_protocol.py`.
  - T:102 moves all joints in radians (speed in servo steps/s).
  - T:105 returns feedback, answered as T:1051.
  - T:0 / T:999 are the e-stop and its reset.
  - T:210 switches torque.
  - Serial runs a reader thread. E-stop takes only a short write lock, so it is never stuck behind a read.
- `SafeRobot` wraps any backend and checks every target before it is sent:
  - joint limits;
  - jump limit;
  - table collision (02 FK of the jaw tips and forearm);
  - workspace box;
  - speed clamp.
  A violation raises and is logged. While a motion runs it is "armed": if the executor stops kicking for
  `watchdog_s`, or the feedback read fails, it e-stops. E-stop latches until `reset_estop()`.

## 2. Task model and planning (`app/tasks.py`, `app/parser.py`)
- `config/cell.yaml` defines the bins: centre and size in the robot base frame, drop height, names ("bin 2", "right
  bin") and `vla: true|false`. `Cell.validate()` checks that each drop point is reachable by IK and that no bin
  overlaps 02's object area.
- The parser normalizes the text ("bin two" becomes "bin 2") and splits it into clauses on "then", ";", ", and" and
  ".". Within each clause it:
  1. finds bin mentions and object mentions (02 catalog names and aliases, longest first, plurals);
  2. adds quantified groups ("all the fruit", "the red things": catalog `groups` x objects visible now);
  3. expands "clear the desk" / "everything" to the visible objects;
  4. sends each object to the next bin named after it, else the last one before it, else `default_bin`.
- An unknown object phrase after a pick verb returns a clarification with difflib suggestions. So does a nonexistent
  bin number.
- If the rules produce nothing and `--vlm` is on, the camera image and the sentence go to 02's Qwen server, and its
  pick label is mapped back onto the catalog.

## 3. Execution (`app/executor.py`, `app/policy.py`, `app/world.py`)
1. `world.locate(obj)`. If there is no pose, the outcome is **not_found** ("I can't find the X").
2. Run a controller.
   - **Expert:** 02 `expert.object_grasp` + `expert.plan` with `place_xyz` = a random spot inside the bin, at least the
     bin's `drop_z`. This is `plan_object` retargeted from 02's tray to any bin.
   - **VLA**, only for bins with `vla: true`: the client follows 02's `vla_server` protocol. It POSTs `/reset` once,
     then `/act` with scene + wrist PNGs, the state and 02's training sentence ("pick up the X and put it in the
     tray"). It stops early once the object is in the bin and the claw is open, then homes.
3. Joint targets are streamed at 15 Hz (`time_scale` slows them down). The speed sent is the per-step joint change x
   fps. Every command goes through `SafeRobot` and kicks the watchdog.
4. Check the result.
   - If another object went into a bin, the outcome is **wrong_object** (no retry, and the queue is cleared).
   - If the target is in the bin, the outcome is **success**.
   - If the world cannot tell (`FixedWorld`), the outcome is **unverified**.
   - Otherwise retry once, locating the object again. If it still fails, the outcome is **failed**.
   - E-stop gives **estopped**, and a safety rejection gives **error**.
- The worlds:
  - **`MockWorld`** objects follow the jaw point when the claw closes within 3.5 cm and rest where it opens. It can
    inject one slip (retry) or hide objects (not_found). Its snapshot is a top-down map PNG, written by a stdlib PNG
    encoder.
  - **`SimWorld`** reads 02's ground-truth poses.
  - **`FixedWorld`** holds measured spots for the camera-less real arm.
  - **`CameraWorld`** (section 3b) finds objects with a table camera and verifies results.

## 3b. Camera perception (`src/desk_sorter/vision/`, `CameraWorld` in `app/world.py`)
1. **Calibrate once** (camera fixed): `tools/make_aruco_sheet.py` prints 6 ArUco markers (DICT_4X4_50, 50 mm) whose
   corners are known in the robot frame once the sheet lies at its origin. `tools/calibrate_camera.py extrinsics`
   detects them and fits a homography table(z=0) -> pixels; with checkerboard intrinsics (`intrinsics`) it also
   solves the camera pose (solvePnP), so pixels can be unprojected onto a plane at any height. Saved in
   `config/camera.yaml`.
2. **Each pick:** `locate(name)` reads a fresh frame -> `Detector.detect` -> for every blob/box a footprint on the
   plane at half the object's height -> centre (object origin, with the catalog footprint offset) and yaw from the
   minimum-area rectangle (mod pi, mod pi/2 for cubes, 0 for round) -> `choose()`: best score < `min_score` =
   "I can't find the X"; two different places within `ambiguity_margin` = "two things could be the X: which one?"
   (both as not_found with the sentence from `world.explain`). Already in a bin = not_found with that reason.
3. Detectors: `color` scores each same-colour catalog entry by footprint length, width and fill (square vs round),
   so a red cube, a foam brick and a strawberry are told apart; `owlv2` queries the catalog aliases; `vlm` asks 02's
   Qwen server. Alias matching (`resolve_name`) reuses the planner's alias table.
4. **Verify after the pick:** detections are cached until the arm moves; `where(name)` re-detects: in a bin -> that
   bin (success if it is the asked one), on the table -> retry, gone -> failed (or **unverified** when
   `verify.bins_visible: false`). Another object that moved into a bin or vanished -> wrong_object.
5. The web snapshot is the last frame annotated with bins, boxes, names, scores and yaw arrows.
6. Sources: USB webcam (OpenCV, MJPG 1080p, fixed focus), replay (folder/video), synthetic (renders MockWorld's
   state: the Mac demo `./run.sh --world camera` and the tests), Isaac scene camera (`--backend sim --world camera`).

## 4. App, UI, logs (`app/service.py`, `app/web.py`, `app/runlog.py`)
- `SorterApp.submit(text)` plans and either queues the picks or returns the clarification.
- A worker thread runs the picks one at a time. With the sim backend the main loop calls `process_next()` instead,
  because Isaac must be stepped on the main thread.
- The web page polls `/status` every 0.7 s. E-STOP is the first thing handled in `do_POST`.
- Every request, plan, pick start, retry, result, violation and e-stop is written to `logs/runs/<time>_<backend>.jsonl`.

## 4b. Kitting & QC station (Phase B: `app/kitting.py`, `app/qc.py`, `config/kits.yaml`)
```
"build repair kit A" ─► kitting.parse_command ─► SorterApp.kit_command
     look:  inspector.contents()  {slot: [names]}  (QC inspector on the tray)    world.count_on_table()  {name: n}
     plan:  kitting.plan_kit(kit, contents, stock) ─► KitPlan: rejects, relocations, picks in slot order,
            already-placed slots, shortages, blocked slots (unidentified item)
            partial? ─► question "continue / cancel" (continue looks and plans again)
     run:   steps_to_tasks ─► PickTasks (bin = slot bin 4k; source = slot for rejects/relocations;
            any_instance for identical parts) + QCTask ─► the same queue and executor as normal picks
     check: QCTask on the worker / main thread ─► Inspector.inspect ─► report json/md/png + history line
"check kit" ─► QCTask only
```
- **Tray model:** a `slots: {rows, cols}` bin in `cell.yaml` becomes a `Tray` plus one `Bin` per slot (id
  `tray*10 + k`). Because the slots are ordinary bins, `bin_of`, `where`, the expert's drop point, the safety and
  reachability checks and the synthetic renderer all work unchanged. The tray itself is not a bin, so "put X in the
  kit tray" asks "which slot?".
- **Executor hooks:** kit tasks call `world.locate(name, any_instance=True, source=slot_bin)`. Any copy will do, and
  the pick comes from a slot instead of the table. Success is checked with `world.in_bin(name, bin)` ("a copy is in
  the slot") instead of `where(name)` ("the best copy is in the slot"). `MockWorld` may also grasp objects that lie in
  tray slots.
- **Failure handling:** if a reject or relocation fails, the source slot is blocked and queued drops into it are
  skipped. An e-stop or a wrong-object outcome clears the queue and the job becomes `aborted`, with no QC. A new build
  or an e-stop drops an unanswered shortage question.
- **QC judging:** `findings_from_detections` turns each blob's best detection into a slot finding (`accepted` = names
  within the ambiguity margin). `judge` then decides per slot: ok only if the expected name is the blob's **best**
  name; uncertain if it is only the runner-up. `checkable()` marks objects the colour detector cannot see. Inspector
  methods: camera (CameraWorld frame + its detector), synthetic (mock scene rendered + colour detector), and
  ground_truth (mock without cv2, sim).
- **Threads:** with `threaded=False` (Isaac) the look-and-plan step is deferred to `process_next()` as a
  `KitPlanTask`, so the web thread never touches Isaac.

## 5. Evaluation (`eval/`) and the GPU pipeline (`gpu/`)
- `eval/PROTOCOL.md` defines the real-trial rules. `record_trial.py` builds a seeded schedule (02's templates and
  held-out objects), steps through it with `next`/`add`, and summarizes per split: success, Wilson 95% CI,
  wrong-object rate, not-found rate, s/pick, and the exit criteria.
- Kitting: `record_trial.py kit-schedule` (5 conditions: clean, shortage, preplaced, wrong_item, human_check), then
  `kit-next` and `kit-add` (it can read the app's QC json), and `kit-summary`. The summary gives kit completion rate,
  slot error rate and s/kit over robot-built trials, plus QC agreement and false passes over all trials.
  `stats.kit_exit_criteria` is a proposed bar, not one taken from the plan.
- `gpu/run_all.sh` runs the resumable sim/training/eval pipeline on top of 02, and finally `scripts/sim_e2e.py`, which
  drives this app's code path against Isaac Sim.
