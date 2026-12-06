# HANDOFF: lekiwi_mobile_pick

State on 2026-12-04. Read `HISTORY.md` (decisions, timeline) and `README.md` too. Update this before you stop.

## Where it stands
| Part | Status | Evidence |
|---|---|---|
| 1. Import + drive | code written, **not run in Isaac Sim** | `tools/fetch_assets.sh` (ran OK on the Mac), `tools/import_urdf.py`, `scripts/run_sim.py --drive-to-table` |
| omni kinematics + controller | done, CPU-tested | `tests/test_omni_base.py` (30) |
| Phase C app: backends, safety, nav, parser, inventory, executor, web UI | written, CPU-tested, **mock only** | `python -m pytest tests`: 100 passed; mock web app run (fetch + inventory, curl) |
| Sim backend + `scripts/sim_e2e.py` | written, **not run** | `gpu/run_all.sh` steps 3-4 |
| Real backend (LeRobot main @ 56d1c5b LeKiwiClient) | written against the source, **no hardware** | `tests/test_app_e2e.py::test_lerobot_backend_units_and_keys` (fake client) |
| `scripts/chat_sim.py` (typed instructions in the sim GUI, `app/chat.py`) | written, logic CPU-tested (`tests/test_chat.py`), **script not run** | `./run.sh --chat`; `echo "check shelf A" > logs/chat.fifo` |
| 3-5 (demos, SmolVLA 9-D, eval) | not started | plan in `gpu/RUNBOOK.md` |

## Run it
```bash
python -m pytest tests                                   # any machine with numpy pyyaml opencv pytest
python scripts/run_app.py --backend mock                 # http://127.0.0.1:8090
gpu/run_all.sh                                           # GPU box: fetch -> import -> drive -> app e2e (resumable)
python scripts/run_app.py --backend real --host 0.0.0.0  # with the LeKiwi (below)
```

## Next steps, in order (GPU box)
1. `gpu/run_all.sh` steps 1-2: import prints all 9 joints and no WARNING.
2. Step 3 (`--drive-to-table`, GUI once): robot on the floor (`omni_base.BASE_Z_ON_GROUND`), arm facing the table at
   yaw 0 (else `URDF_YAW_OFFSET`), `REACHED`. In `--base-mode wheels`, `+wz` turns CCW and `+vx` drives toward the
   arm; if not, negate that wheel in `OmniKinematics`. Measure scrub.
3. Measure the real robot front extent -> `scene.ROBOT_FRONT`, footprint -> `room.yaml robot_radius`; read the SO-101
   base_link height in the imported USD -> `app.yaml robot.arm_mount.z` (estimate 0.10 m).
4. Step 4 (`scripts/sim_e2e.py`): see RUNBOOK "What to look at" / "If step 4 fails" (camera aim, QR textures, pick).
4b. `./run.sh --chat` (GUI): try 'go to shelf B', 'stop' mid-drive, 'estop' then 'reset', 'help'. Check stop interrupts a running task (reader thread calls FetchApp.cancel) and that Executor/nav honour should_stop.
5. Push: `../../tools/push_stage.sh . "08_lekiwi_mobile_pick: stage 1 + app run in Isaac Sim"`.

## First day with hardware (checklist)
Setup: LeKiwi assembled per upstream Assembly.md, motors IDs set, the SAME LeRobot on the Pi and on the laptop
(`pip install "lerobot[lekiwi] @ git+https://github.com/huggingface/lerobot@56d1c5b"`, or v0.7.0 + re-check the keys), arm calibrated with LeRobot (`lerobot-calibrate`), both cameras showing in `lerobot-find-cameras`.
1. **Host:** on the Pi `python -m lerobot.robots.lekiwi.lekiwi_host --robot.id=my_lekiwi --host.connection_time_s=3600`
   (default 30 s ends the session!). Put the Pi's IP in `config/app.yaml lerobot.remote_ip`.
2. **Robot on blocks** (wheels off the floor), e-stop = unplug the 12 V battery within reach.
3. **Read-only:** `python -c` a LeKiwiClient `get_observation()`; check keys `arm_*.pos`, `x.vel`, `y.vel`,
   `theta.vel`, `front`, `wrist`; arm values in degrees (use_degrees=True), gripper 0..100.
4. **Axis signs (on blocks, then on the floor at 0.05 m/s):** `x.vel=+0.05` must move toward the arm side; `y.vel=+0.05`
   to the robot's left; `theta.vel=+20` counter-clockwise seen from above. Set `invert_x/y/theta` if not.
5. **Arm zero:** move to 07's URDF zero pose with an interpolated trajectory through the safety layer (e.g.
   `for q in arm.joint_move(robot.get_arm(), np.zeros(6), 60): robot.send_arm(q); robot.step()` - `send_arm` alone
   is a full-speed jump, there is no speed control) with the arm clear; compare with 07's `tools/check_fk.py`
   picture; put per-joint differences (deg) in `arm_offset_deg`. (`lerobot-calibrate` / `lerobot-find-cameras` are
   console scripts in that LeRobot's pyproject.)
6. **Gripper:** close on nothing -> note `arm_gripper.pos` (set `gripper_empty_max` a little above it); close on the
   lemon -> must read clearly higher. Check `gripper_range` maps open/closed.
7. **Watchdog/deadman:** start `run_app.py --backend real`, send "go to shelf B", kill the app with Ctrl-C mid-drive:
   the host must stop the base within 0.5 s. Press E-STOP in the UI mid-drive: base stops, UI shows LATCHED.
8. **Measure the room:** tape-measure walls, furniture, shelves into `config/room.yaml` (the robot's start = home).
   Print QR labels (`python -c "from lekiwi_mobile_pick.robot.mock import qr_image; ..."`, or any generator with
   payload `SKU:<name>#<serial>`), ~5 cm, one per box.
9. **Drift:** drive home -> shelf A -> home 5 times, mark the floor, measure the error each lap; record it in HISTORY.
   If > 10 cm per lap, plan QR place markers or the lidar + Nav2 hook before trusting docking.
10. **First task:** "check shelf A" (no arm motion), then "go to the kitchen table", then a fetch with a soft object.

## Gotchas (do not re-learn)
- The URDF root is `base_plate_layer1-v5`; forward is its **+y** (arm side), not +x. `omni_base` handles it.
- Upstream back wheel is 2 cm further from the centre than the side wheels; use per-wheel lever arms, not 0.125.
  LeRobot's host uses 0.125 m and r = 0.05 m: commanded vs realised twist differ by a few %.
- Arm joints are `continuous` (unlimited) in the URDF; the app uses 07's limits (`contract.joint_limits`).
- Wheel meshes are 15.7 MB STLs each and a single rigid body: no rollers.
- `fetch_assets.sh`: a `--no-checkout` clone already has HEAD == SHA with an empty tree; the script always checks out.
- Objects come from `../02_roarm_m2s_pick/assets/objects`; IK from `../07_so101_vla` (sys.path via `paths.py`).
- From 07: the URDF importer leaves the Physics variant unselected and writes convexHull colliders; import_urdf.py
  fixes both.
- `room.yaml` kitchen table must equal `scene.py`'s table (a test enforces it). Real kitchen tables (0.75 m) are
  out of the arm's reach: use a low table.
- The QR detector misses codes when several share a frame: `decode_qr` also scans overlapping tiles. Keep that.
- `RunLog.event(_event, **kw)`: the first parameter is not called `kind` because log records carry a `kind` field.
- macOS numpy matmul on small arrays can emit spurious Accelerate warnings; `nav/room.py` uses elementwise sums.
- Isaac must only be called from the main thread: the sim app runs `threaded=False`; `SimLeKiwi.step()` is a no-op
  off the main thread.
