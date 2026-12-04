# GPU run-book: 08 LeKiwi fetch & inventory

Everything below is written but **not run** (no GPU on the machine it was written on). `gpu/run_all.sh` runs the
steps in order and is resumable: every step skips when its output exists and passed; `FORCE=1` re-runs,
`ONLY=n` / `FROM=n` select steps, `DRY_RUN=1` prints the commands. Log: `logs/gpu_run_all.log`.

| Step | What | Output / pass criterion | Time |
|---|---|---|---|
| 0 | GPU, env, CPU tests (plain venv `.venv`), 02 catalog + 07 URDF present | `pytest`: 100 passed; `env ok` | 2 min |
| 1 | `tools/fetch_assets.sh` (LeKiwi URDF @ efa608d, ~58 MB) | `assets/robots/lekiwi/upstream/URDF/LeKiwi.urdf` | 1 min |
| 2 | `tools/import_urdf.py` | `assets/robots/lekiwi/usd/*/*.usda`; log shows 9 joints, no WARNING | 2 min |
| 3 | `scripts/run_sim.py --drive-to-table` in `kinematic` and `wheels` base modes | `logs/drive_kinematic.log` contains `REACHED` (wheels: a measurement, may fail) | 2x2 min |
| 4 | `scripts/sim_e2e.py`: "go to the kitchen table", "check shelf A", "bring me the lemon from the kitchen table" in the room scene | `logs/sim_e2e.log` ends `SIM E2E PASS`; `logs/sim_e2e.json`; frames in `logs/sim_e2e/` | 5-10 min |
| 5 | future: demos + SmolVLA base+arm (prints the plan below) | - | - |

```bash
cd nvidia_isaac_ros/08_lekiwi_mobile_pick
gpu/run_all.sh                      # all
ONLY=4 FORCE=1 gpu/run_all.sh       # re-run the app check after a fix
python scripts/sim_e2e.py --headless --only inventory     # one check, inside `source ../../env.sh`
./run.sh --app                      # interactive: GUI + web UI on :8090 (forward the port from the VNC box)
```

## What to look at
- Step 3: HANDOFF "Next steps" 1-5 (spawn height, yaw offset, wheel spin signs, scrub, ROBOT_FRONT).
- Step 4, drive: `pose_error_m` < 0.02. The base is kinematic in the app (pose integrated, root prim set), so a
  failure here is the planner/room/scene, not physics.
- Step 4, inventory: `logs/sim_e2e/inventory_front.png` must show the QR quads sharp and upright. Expected report:
  AA batteries low (2/3), pipette tips missing, zip ties unexpected, M3 screws ok (same as the mock test).
- Step 4, fetch: `lemon_pose` z should be near the robot's hand-over height when the jaws open, then on the floor.
  `logs/runs/*_sim.jsonl` has `pick_plan` (grasp point in the arm frame, IK pitch).

## If step 4 fails
| Symptom | Likely cause | Fix |
|---|---|---|
| inventory reads 0 labels | camera aim/height (`robot/sim.py` CAM_OFFSET, CAM_LOOK) or the texture did not load (UsdUVTexture path) | open the PNG; adjust; make the quads bigger (`s = 0.07` in `_build_room`) |
| QR read but some missing | render resolution / motion blur | raise the render product to 1280x960, or add more pan angles in `Executor._inventory` |
| pick: arm sweeps above the lemon | arm mount z (config/app.yaml `robot.arm_mount`, ESTIMATE 0.10 m) or URDF zero offsets | read the SO-101 base_link height from the imported USD; set `arm_mount.z`; rerun |
| pick: `out of reach` error | dock too far (`executor.reach`) or mount x wrong | lower `reach` to 0.17, check `scene.ROBOT_FRONT` |
| lemon slips | gripper effort/friction | 07 notes: `GRIPPER_EFFORT`, object friction 1.2/1.0 in scene.py |
| robot sinks/floats | `omni_base.BASE_Z_ON_GROUND` | HANDOFF step 2 |
| `gripper_has_object` false although held | heuristic = any object 6 cm above the table top | inspect `object_pose`; it is a sim-only check |

## Stage plan for sim demos + SmolVLA with a base+arm action (future, not implemented)
1. **Mobile pick demos (stage 3).** Reuse `Executor` with the scripted expert as the demonstrator in `SimLeKiwi`:
   random start pose in the room, random table layout from 02's catalog (`scene.sample_layout`), 8 phrasings per
   object as 02. Record at 15-30 Hz: front + wrist RGB, state = 6 arm joints (07 contract units) + body twist
   measured, action = LeRobot LeKiwi keys `arm_*.pos` (6) + `x.vel, y.vel, theta.vel` (3, m/s and deg/s as on the
   wire). Only the last ~1 m of driving + the pick belongs in an episode (A* does the long drive). Parallel,
   resumable collection like 02's `collect_many.sh`; ~2,000 episodes.
2. **Convert** to a LeRobot dataset with `robot_type="lekiwi_client"`-style features so a real LeKiwi recording
   (`lerobot-record --robot.type=lekiwi_client`) has the same keys; 50-200 real teleop demos with the leader arm +
   keyboard base control get mixed in later (REAL_WORLD_PLAN principle 4).
3. **Train SmolVLA** with a 9-D action (base 3 + arm 6): `lerobot/smolvla_base` expects 6-D state/action, so the
   action/state projection layers are re-initialised (as 07 did for SO-101 cameras); ~7-9 h on an A100 for 20k
   steps. Serve it with 07's `policy_server.py` (extend `/act` to return 9 values) and add a `policy: vla9` branch
   to the executor that streams base twists through `SafeLeKiwi.send_base` (the geofence still applies).
4. **Eval** in sim: seen / unseen phrasing / unseen object splits, success + wrong-object rate, time to pick;
   compare with the scripted expert upper bound. Then 20 real trials per split (HANDOFF).
