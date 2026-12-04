# HISTORY: desk_sorter_roarm

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision,
finished stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands are in
`HANDOFF.md`. Workbench-wide decisions are in [../../HISTORY.md](../../HISTORY.md).

## Current process
- **Working (Mac, CPU):** the mock app (`./run.sh`): planner, queue, executor (02 expert to 3 bins, VLA client),
  safety layer, web UI, run logs, and the eval tooling; the camera world on rendered images
  (`./run.sh --world camera`). 82 CPU tests pass (+1 optional OWLv2 test, run once: 2.3 s/image on the Mac CPU).
- **Written, never run:** the real webcam path and `tools/calibrate_camera.py` on a real photo, the real-arm driver (serial/HTTP), `tools/probe_roarm.py`, `tools/calibrate.py`, the Isaac
  backend (`SimRobot`, `SimWorld`, `scripts/sim_e2e.py`), `gpu/run_all.sh` and voice.
- **Nothing is running.**
- **Next, in order:**
  1. The user buys the hardware.
  2. `gpu/run_all.sh` on a GPU box.
  3. Hardware-day checklist in HANDOFF.
  4. Camera calibration + perception on the real camera (HANDOFF checklist 11-18); wrist camera for the VLA.
  5. Real demos and 3x20 real trials.

## Decisions
- **2026-12-04 Reuse 02 by import, not copy.** `desk_sorter/paths.py` puts `../02_roarm_m2s_pick/src` on `sys.path`.
  One copy of the kinematics, catalog, expert and sim env means sim fixes reach the app automatically. Rejected:
  vendoring 02 (the copies would drift).
- **2026-12-04 Everything above the robot layer uses 02's sim joint convention.** Real backends convert with
  `real = sign * sim + offset` per joint (`config/calibration.yaml`). The policy, expert and safety code are then
  identical in sim and real, and calibration is one small measurable file. Rejected: the firmware's own convention
  everywhere (the policy and expert were trained and written in the sim convention).
- **2026-12-04 Protocol from the firmware source, not from memory.** The command IDs and units come from Waveshare's
  `roarm_m2` firmware headers (json_cmd.h, RoArm-M2_module.h), fetched today. That is how we learned that `spd` is
  steps/s and 0 means max speed, so the driver never sends 0. It also gave the elbow and hand zero conventions. All
  IDs sit in one table module with a "verify on first connection" banner, and `VERIFIED_ON_HARDWARE = False` stays
  until the probe passes. Rejected: trusting the wiki examples blindly (`"spd":0` in the examples means full speed).
- **2026-12-04 Calibration defaults are derived, not identity.** The firmware and the URDF disagree in sign on base and
  shoulder, and the hand runs ~3.14 closed to 1.57 open while the sim runs 0 closed to 0.95 open. An identity default
  would drive the arm the wrong way on the first move. `tools/calibrate.py` measures two hand-posed reference poses
  with torque off.
- **2026-12-04 One safety wrapper around every backend.** `SafeRobot` applies joint limits, a workspace box, a
  table-collision check with 02's FK (jaw tips and points along the forearm), a jump limit, a speed clamp, a watchdog
  and a latched e-stop. Violations are rejected, never clipped and sent. The limits are tested against real 02 expert
  trajectories (0 rejections) so they are not too tight. The table margin is 2 mm because the expert's jaw tips reach
  5 mm.
- **2026-12-04 A "world" interface owns object poses and results.** The expert needs object poses (privileged in sim),
  and both "can't find X" and the retry decision need to know where things went.
  - `MockWorld` is a numpy world where objects follow the closed claw.
  - `SimWorld` uses Isaac ground truth.
  - `FixedWorld` covers the real arm before any camera: measured spots, results scored by the operator, outcome
    `unverified`.
  The camera-based world is deliberately left for later.
- **2026-12-04 The VLA only serves bin 1 ("the tray").** 02's SmolVLA training data only says "... put it in the tray".
  Other bins fall back to the expert and say so. Rejected: sending "put it in bin 2" to the VLA (untrained).
- **2026-12-04 Rule-based planner, VLM only as a fallback.** Rules cover the catalog names, aliases, plurals, groups
  ("all the fruit"), bin names, "then" chains and "clear the desk". They are instant, testable and never hallucinate
  an object. An unknown word asks back ("I don't know 'stapler'. Did you mean ...?") instead of guessing. The 02
  Qwen VLM is consulted only when the rules find nothing, and only if its server is up.
- **2026-12-04 Stdlib web UI.** It uses `http.server` + one HTML page and adds no FastAPI or other dependency. It runs
  anywhere the mock runs.
- **2026-12-04 Retry once, never after a wrong object.** A slip gets one more attempt with a fresh `locate()`. A wrong
  object stops the queue, because a second guess could grab another wrong thing.
- **2026-12-04 Eval = 02's splits and math on the real arm.** The splits are seen, unseen phrasing and unseen object,
  20 each, all into the tray, with a Wilson 95% CI (the same formula as 02 `run_vla.py`; a test pulls 02's nested
  function out of the source and compares) and the wrong-object rate as its own metric. This keeps sim and real
  numbers comparable.
- **2026-12-04 One resumable GPU script.** `gpu/run_all.sh` skips completed steps by checking real completion (episode
  counts, the final checkpoint, eval JSONs), not just "the directory exists". It waits on the background collectors
  and trainer. The box will be borrowed in chunks and must survive restarts.

- **2026-12-04 Table camera calibrated with a printed ArUco sheet, in the robot frame.** A homography from >= 8 marker
  corners needs no intrinsics and is exact on the table plane; checkerboard intrinsics are optional and add the pose
  (unproject at object height, needed for angled mounts). Marker positions come from where the sheet is laid
  (crosshair origin + yaw), so one ruler measurement anchors everything. Rejected: hand-clicking table points (slow,
  imprecise), a ChArUco board (more printing for little gain on a flat table), depth cameras (cost, not needed for
  flat-lying objects).
- **2026-12-04 Classical colour detector is the default; OWLv2 and Qwen are optional backends.** 02's catalog is mostly
  colour-coded objects; HSV + footprint size/fill scoring runs in ~20 ms on a CPU and tells same-colour objects apart.
  OWLv2 (base, Apache-2.0) runs on the Mac CPU at ~2.3 s/image and handles anything nameable but scored grey bins as
  a "blue cube" (0.45) on a render, which could fake a verification. Grounding-DINO was not chosen: OWLv2 is in
  transformers with the same API on CPU and has a permissive licence too; one open-vocabulary model is enough.
- **2026-12-04 Yaw from the footprint's minimum-area rectangle.** The RoArm claw closes along a fixed axis
  (02 `grasp_geometry`), so the expert needs the long-axis direction; mod pi (mod pi/2 for cubes, 0 for round).
- **2026-12-04 Ask, don't guess.** Below `min_score` -> "I can't find the X"; two different places within
  `ambiguity_margin` -> "which one?". Both stop the pick before the arm moves (not_found + explanation).
- **2026-12-04 Verify after every pick with the camera.** Re-detect after the arm has gone home: in the asked bin =
  success, still on the table = retry, vanished = failed (unverified if the bins are out of view), another object
  moved = wrong_object. Real picks are no longer "unverified" when the camera sees the bins. `locate` always takes a
  fresh frame; other queries reuse detections until the arm moves.
- **2026-12-04 Tests on rendered images.** Synthetic renders (sheet warped through an ideal pinhole, coloured
  footprints at half height) check the geometry and the whole loop exactly (< 1 cm, < 10° yaw, top-down and angled
  cameras); they say nothing about real lighting, shadows or webcam noise.

## Timeline
- **2026-12-04** Project scaffolded (`tools/new_project.sh`); the scaffold's `src/desk_sorter_roarm` and
  `scripts/run_sim.py` were replaced.
- **2026-12-04** Fetched and read Waveshare firmware headers. Wrote the robot layer (interface, mock, sim, serial/HTTP
  driver, command table, calibration, safety), the app (cell config, planner, worlds, expert-to-bin, VLA client,
  executor, queue service, web UI, voice hook, run logs), the probe/calibration tools, the eval protocol and
  recorder, and the GPU runbook and script.
- **2026-12-04** 52 CPU tests pass. Ran the mock app via `./run.sh` with a venv built from `requirements.txt`:
  - "put the banana in bin 2, then the plum in bin 3" gave 2/2 successes, ~8 s each in real time;
  - "put the stapler in bin 2" asked for clarification;
  - "clear the desk" was e-stopped from the UI mid-pick, which latched and cleared the queue;
  - the run log was written, and the server was stopped by pid.

- **2026-12-04** Review fixes, each with a test where it can be tested on the CPU:
  - any exception in a pick becomes an `error` outcome and the worker survives (VLA server down);
  - VLA actions are clipped to the joint limits, because 02's sim clipped too, so a tiny overshoot is not a safety
    abort;
  - `home()` and calibration moves are interpolated (`move_to`), because a bin-to-home swing is 1.65 rad, above
    `max_jump`;
  - the real driver orders T:0 after any in-flight T:102 and does not resend hold steps;
  - `run_all.sh` detects training with `pgrep` (not a `status | grep` under pipefail) and runs the CPU tests in a
    plain venv;
  - Isaac is touched only from the main thread.

  52 tests now pass. Re-ran the mock app: one pick succeeded, home worked, `run_end` was logged on SIGTERM.

- **2026-12-04** Camera perception (stage 5, CPU part): `vision/` (camera sources, CameraModel, ArUco sheet + board,
  color/OWLv2/VLM detectors, synthetic renderer), `CameraWorld` + executor verify/explain hooks, `--world camera`,
  `tools/make_aruco_sheet.py`, `tools/calibrate_camera.py`, `config/camera.yaml`. 82 tests pass (30 new). Ran the mock
  app with `--world camera`: lemon -> bin 2 camera-verified success, golf ball -> "can't find" (white, not a colour
  object), annotated snapshot in the UI. One OWLv2 CPU inference: 2.3-2.8 s per 960x960 image.

## Known limits and open questions
- Command IDs, units and the T:0 behaviour are unverified on hardware. Firmware versions may differ.
- The table-camera perception is untested on a real camera. There is no wrist camera source yet, so the VLA cannot
  run on the real arm.
- The mock world's grasp model is geometric (the claw closes within 3.5 cm of the object). It says nothing about real
  grasp physics.
- The voice path is untested. Browser audio (webm) needs ffmpeg for faster-whisper.
- `SimRobot` maps one command to one 15 Hz control step. It has not been checked against the PD drive's lag in Isaac.
