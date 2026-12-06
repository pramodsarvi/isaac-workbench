# lekiwi_mobile_pick

**LeKiwi** (LeRobot's open-source mobile manipulator, SIGRobotics-UIUC/LeKiwi, Apache-2.0: three omni wheels at
120 deg + an SO-101-style 5-DOF arm with gripper) drives to a table and picks an object by name, in Isaac Sim 6.1.
On top of that sits the **Phase C product** of [../../docs/REAL_WORLD_PLAN.md](../../docs/REAL_WORLD_PLAN.md):
a **fetch & inventory robot** ("bring me the lemon from the kitchen table", "check shelf A", "go to shelf B").
How it works end to end: [PROCESS.md](PROCESS.md). Status and next steps: [HANDOFF.md](HANDOFF.md).

> **Status (2026-12-04): CPU-tested only (100 tests). The app runs end to end on the mock backend (web UI, fetch,
> QR inventory). Nothing here has run in Isaac Sim or on a real LeKiwi yet.**

## Run
```bash
# CPU only (any machine): numpy robot + room, web UI on http://127.0.0.1:8090
pip install numpy pyyaml opencv-python-headless pytest
python scripts/run_app.py --backend mock
python scripts/run_app.py --backend mock --no-web --exit-when-idle \
    --request "check shelf A" --request "bring me the lemon from the kitchen table"
python -m pytest tests                   # 100 tests, ~15 s

# GPU box (Isaac Sim): everything in order, resumable -> gpu/RUNBOOK.md
gpu/run_all.sh
source ../../env.sh
./tools/fetch_assets.sh && python tools/import_urdf.py      # LeKiwi URDF @ efa608d -> USD (gitignored)
./run.sh --headless --drive-to-table --target lemon         # stage 1 demo
./run.sh --e2e --headless                                   # app end to end in sim (drive, QR inventory, fetch)
./run.sh --app                                              # app + web UI on the sim (GUI)
./run.sh --chat [--policy vla]                 # type instructions in the terminal / logs/chat.fifo while the GUI is open
                                                            #   commands: instruction | reset | stop | estop | status | help | quit (unrun)

# Real LeKiwi (Raspberry Pi runs the LeRobot host; this laptop runs the app) -> HANDOFF "First day with hardware"
python scripts/run_app.py --backend real --host 0.0.0.0
```
Web UI: request box, room map with planned path and robot pose, queue, results, last inventory report, camera,
**E-STOP**, "Take it" (hand-over done), "Robot is at home" (re-anchor odometry). No authentication: LAN only.

## What the app does
| Request | What happens |
|---|---|
| "bring me the lemon from the kitchen table" | A* to the table, dock, look, re-dock on the lemon, 07's IK pick, drive back home, hold it out, open on "Take it" (or after 20 s) |
| "take the banana to shelf B" | same, delivered at shelf B |
| "check shelf A" / "check all shelves" | drive there, 3 camera frames (pan +-12 deg), decode QR labels `SKU:<name>#<serial>`, report vs `expected_stock` (json + markdown in `logs/reports/`, diff vs the previous visit) |
| "go to shelf B" / "come back" | navigate |
| "bring me the stapler" | "I don't know 'stapler'. I know: ..." (no motion) |
Objects and their aliases come from 02's catalog (`../02_roarm_m2s_pick/assets/objects/catalog.json`); places,
walls and stock from [config/room.yaml](config/room.yaml); speeds, safety and the real-robot link from
[config/app.yaml](config/app.yaml).

## Layout
```
config/room.yaml, config/app.yaml     room map + places + stock; robot/safety/executor/LeRobot settings
src/lekiwi_mobile_pick/
  omni_base.py, scene.py              stage 1: omni kinematics + GoToPose; Isaac scene (table, objects, robot)
  robot/base.py                       backend interface (twist, arm joints, gripper, e-stop, odometry, cameras)
  robot/mock.py                       MockLeKiwi: numpy base (omni_base.integrate), odometry drift model, grasp, rendered cameras with QR
  robot/sim.py                        SimLeKiwi: room in Isaac Sim (walls, shelves with QR textures), lazy imports
  robot/lerobot_real.py               LeKiwiLeRobot: LeRobot (main @ 56d1c5b) LeKiwiClient (ZMQ to the Pi), unit/axis mapping
  robot/safety.py                     SafeLeKiwi: speed caps, geofence (room polygon + furniture), watchdog, arm limits
  robot/arm.py                        SO-101 mount on the base, 07 IK -> pick / hand-over trajectories
  nav/room.py, nav/planner.py         room map (analytic clearance), A* + shortcutting
  nav/navigator.py                    A* + GoToPose follower, docking, Nav2 hook (06), Nav2 map export
  app/parser.py                       text -> fetch / inventory / goto tasks
  app/perception.py, app/inventory.py QR decoding, object detector hooks (mock truth / layout / VLM), stock report
  app/executor.py, service.py, web.py navigate -> look -> pick -> return -> hand over; queue; web UI
scripts/run_sim.py                    stage-1 drive-to-table demo
scripts/run_app.py, scripts/sim_e2e.py  the app (mock | sim | real); unattended sim end-to-end check
gpu/RUNBOOK.md, gpu/run_all.sh        GPU-box run-book + resumable pipeline
tests/                                CPU tests (omni base, nav, safety, parser, inventory, app end to end, LeRobot fake)
```

## Shopping list (Phase C hardware)
Prices approximate (USD, from the upstream LeKiwi BOM.md @ efa608d and typical 2026 listings); shipping and tax extra.
If you already own the SO-101 leader+follower from Phase A, reuse the follower on the base and skip that row.

| Item | Qty | ~Price | Notes |
|---|---:|---:|---|
| LeKiwi base, 12V electronics (3x STS3215 12V servo, 12V 5A battery, 12V->5V USB-C converter, connectors) | 1 | $110 | upstream BOM "Mobile Base Electronics (12V)"; 5V power-bank version ~$105 |
| 4-inch omni wheels | 3 | $30 | VEX / RobotShop |
| Raspberry Pi 5 (4 GB; 8 GB if you also run the camera encoders at 30 fps) + microSD 64 GB + active cooler | 1 | $60-90 | runs `lekiwi_host`; the app/planner run on a laptop |
| USB cameras (wide angle; front + wrist) | 2 | $26 | LeRobot default config: front 640x480, wrist 480x640 |
| SO-101 follower + leader set (12x STS3215 12V, 2 driver boards, PSU) | 1 | $200 | leader = teleop for real demos (stage 3+) |
| 3D-printed parts (base plates, arm) | 1 | $25-60 | ~1.5 kg PLA, or a print service |
| Screws, clamps, USB-C cables, screwdriver | 1 | $45 | upstream BOM "Other" + screw set |
| Printed QR labels + label pouches, a few shelf bins | 1 | $15 | for the inventory demo |
| **Total** | | **~$510-575** | ~$250-400 more if the SO-101 kit is already on hand |
Optional later: 2D lidar (~$100, e.g. RPLIDAR C1) for Nav2 + AMCL localisation; a USB IMU (~$15).

## Stages
- [ ] 1. Import + drive: URDF -> USD (floating base, velocity wheels, position arm), omni kinematics, drive to the
      pre-grasp pose in front of the table. *Code + CPU tests done; not run in Isaac Sim.*
- [ ] 2. Arm IK reused from 07 (`so101_vla/kinematics.py` on LeKiwi's arm chain) + scripted pick of the named object
      after the base stops. *Pick trajectories (robot/arm.py, 07 IK) written and CPU-tested in the mock; not run in Isaac Sim; arm mount estimated.*
- [ ] **C. Fetch & inventory app** (Phase C): backends mock/sim/real, safety, A* navigation on a room map, parser,
      QR inventory reports, executor, web UI, run-book. *CPU-tested + mock app run; sim and real unverified.*
- [ ] 3. Named-object demos at scale: random layouts/starts, instruction templates as 02, parallel resumable collection
      (mobile: drive + pick episodes in the room scene).
- [ ] 4. SmolVLA fine-tune with a base+arm action space (3 base velocities + 6 arm joints, LeRobot LeKiwi keys
      `x.vel, y.vel, theta.vel, arm_*.pos`). *Future; see gpu/RUNBOOK.md "Stage plan".*
- [ ] 5. Eval splits like 02: seen / unseen phrasing / unseen object, success rate and wrong-object rate; plus 20 real
      trials per task (REAL_WORLD_PLAN principle 1).
