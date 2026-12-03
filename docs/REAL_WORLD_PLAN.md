# Real-world application plan

Goal: turn the sim projects into robots that do a useful job on real hardware, one at a time, each ending in a
demo video, a write-up and measured success numbers. Written 2026-12-04. Hardware is not chosen yet; this plan
assumes the cheapest path first (SO-101) and adds hardware only when the previous product works.

## Principles
1. **One robot, one job, measured.** "Works" = >= 80% success over 20 real trials with a fixed protocol, logged.
2. **Sim is the test bench, not the product.** Every policy change runs the sim eval first, then the real one.
3. **Digital twin of the real cell.** Measure your table, camera poses and lighting; scan your real objects
   (phone photogrammetry -> mesh) into the project's `assets/objects/` so sim data looks like your workspace.
4. **Mix sim + real data.** Sim demos (thousands, free) + 50-200 teleoperated real demos. Sim-only rarely transfers.
5. **One policy interface.** The same policy server drives the sim and the real robot (LeRobot / ROS 2 driver).
6. **Safety and recovery are features.** E-stop, workspace limits, torque limits, retry when a grasp fails,
   "I can't find X" instead of grabbing the wrong thing.

## Roadmap

| Phase | Weeks | Hardware (approx.) | Product | Builds on |
|---|---|---|---|---|
| A | 1-4 | SO-101 leader+follower kit, USB camera(s) (~$250-350) | **Desk / lab sorter**: "put the M3 screws in bin 2", "put the pipette tips in the tray" by voice or text | 07 so101_vla, 02 objects task |
| B | 5-8 | same arm + a cheap turntable or second camera | **Kitting & QC station**: build a kit from a pick list, photograph each part, flag missing / wrong / damaged | A + a vision checker |
| C | 9-14 | LeKiwi base (reuses the A arm, ~$250-400 more) | **Fetch & inventory robot**: drive to shelves/tables, scan labels/QR codes, report stock, bring a named item | 08 lekiwi_mobile_pick, 06 Nav2 |
| D | 10-16 (parallel) | 1-3 Crazyflie 2.1+ with Flow or Lighthouse deck (~$250-600 each) | **Indoor drone inventory scan**: fly a shelf route, photograph labels, stitch a stock report | 10 crazyflie_swarm |
| E | later | Go2 / OpenArm only if A-D work and budget allows | Patrol inspection walker; two-handed chores | 09, 11 |

Home-assistant use (tidy a desk, fetch items, voice commands) falls out of A + C with different objects and words.

## Phase A in detail (the template for every phase)
1. **Hardware bring-up (week 1):** assemble SO-101, calibrate with LeRobot, check joint zeros match the sim URDF
   (07 `tools/check_fk.py`), mount wrist + scene cameras where the sim puts them (07 `tools/check_camera.py`).
2. **Twin the cell:** measure table/bins, scan 10 real objects, add them to an object catalog like 02's
   (name, aliases, look-alike groups, grasp width).
3. **Sim data:** 2,000+ expert demos of "put the {object} in the {bin}" with randomized lighting/textures/poses.
4. **Real data:** 100 teleop demos with the leader arm (LeRobot record), same task strings.
5. **Train:** SmolVLA (07 pipeline) on sim + real; compare sim-only vs mixed (ablation = good portfolio material).
6. **Evaluate:** 20 real trials per split - seen objects, unseen phrasing, unseen object; record success,
   wrong-object rate, time per pick. Same metrics as 02's `run_vla.py`.
7. **Productize:** text/voice front end (Whisper + the 02 Qwen planner for multi-step requests like
   "clear the desk"), a small web UI showing camera + queue + results, logging of every run, e-stop.
8. **Ship it:** 2-minute video, README with numbers and failure analysis, open-source the twin + dataset on
   Hugging Face.

Exit criteria: >= 80% on seen objects, < 5% wrong-object picks, runs 30 min unattended without a crash.

## Repo structure
Each product becomes its own project dir (`tools/new_project.sh app_desk_sorter "..."`) that depends on the robot
project (07/08/10) for sim, expert and training, and adds: `real/` (drivers, calibration, teleop record),
`app/` (UI, voice, task queue), `eval/` (real-trial protocol + results), `docs/` (demo video, write-up).

## Decisions needed
- Which hardware to buy first (recommended: SO-101 kit; RoArm-M2-S also works for A if already owned).
- GPU box availability for training (each SmolVLA run ~7-9 h on an A100).
- Which object set for Phase A: lab consumables, hardware parts, or household items.
