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

## 4. App, UI, logs (`app/service.py`, `app/web.py`, `app/runlog.py`)
- `SorterApp.submit(text)` plans and either queues the picks or returns the clarification.
- A worker thread runs the picks one at a time. With the sim backend the main loop calls `process_next()` instead,
  because Isaac must be stepped on the main thread.
- The web page polls `/status` every 0.7 s. E-STOP is the first thing handled in `do_POST`.
- Every request, plan, pick start, retry, result, violation and e-stop is written to `logs/runs/<time>_<backend>.jsonl`.

## 5. Evaluation (`eval/`) and the GPU pipeline (`gpu/`)
- `eval/PROTOCOL.md` defines the real-trial rules. `record_trial.py` builds a seeded schedule (02's templates and
  held-out objects), steps through it with `next`/`add`, and summarizes per split: success, Wilson 95% CI,
  wrong-object rate, not-found rate, s/pick, and the exit criteria.
- `gpu/run_all.sh` runs the resumable sim/training/eval pipeline on top of 02, and finally `scripts/sim_e2e.py`, which
  drives this app's code path against Isaac Sim.
