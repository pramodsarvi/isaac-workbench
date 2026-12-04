# crazyflie_swarm

Bitcraze Crazyflie 2.1 (fully open hardware, 27 g) quadrotors in Isaac Sim 6.1: cascaded PID hover and waypoints,
then a 3-5 drone formation swarm with collision avoidance, later an RL hover policy and a ROS 2 interface.
**Phase D app (docs/REAL_WORLD_PLAN.md): indoor drone inventory scan** - fly a shelf route, photograph QR labels,
produce a stock report in the same format as 08's LeKiwi shelf check (section below).
How it works end to end: [PROCESS.md](PROCESS.md). Decisions: [HISTORY.md](HISTORY.md). Resume: [HANDOFF.md](HANDOFF.md).

## Run
```bash
source ../../env.sh
python tools/import_mjcf.py                 # cf2.xml -> assets/usd/crazyflie/cf2.usda (once)
./run.sh --hover --n 1                      # GUI (VirtualGL on VNC :1)
./run.sh --waypoints --n 3 --headless --steps 10000
./run.sh --formation --n 5                  # line -> triangle -> circle -> V, with avoidance
python3 -m pytest tests                     # CPU tests (numpy + scipy), no Isaac needed
```
`--primitive` uses a box stand-in with the same mass/inertia instead of the imported mesh; `--hz` sets the physics
(and control) rate, default 500 Hz.

## Layout
```
assets/robots/crazyflie/  Menagerie cf2.xml + meshes (MIT, see SOURCE.md); assets/usd/ is generated
tools/import_mjcf.py      MJCF -> USD with Isaac Sim 6.1's importer
src/crazyflie_swarm/      params, mixer, dynamics (numpy RK4), controller (cascaded PID), swarm, sim_env (Isaac)
scripts/run_sim.py        Isaac entry point (--hover / --waypoints / --formation, --n)
src/crazyflie_swarm/scan/ Phase D inventory scan (map, planner, perception, report, backends, runner, web app)
config/warehouse.yaml     Phase D warehouse map + stock;  scripts/scan_app.py  Phase D CLI / web app
gpu/                      Phase D Isaac run-book + resumable run_all.sh + scan_isaac.py (unrun)
reports/                  scan reports (generated, git-ignored)
src/crazyflie_swarm/vla/  language-commanded layer (contract, governor, env, expert, protocol, runner, server): docs/VLA.md
scripts/*_vla.py, tools/to_lerobot.py, train_vla.sh   VLA collect / evaluate / run / dataset / fine-tune
tests/                    pytest, CPU only
```

## Stages
- [ ] 1. Import + hover PID - code and CPU tests done (numpy dynamics); Isaac import and hover not run yet
- [ ] 2. Waypoints - sequencer + square tracking CPU-tested; not run in Isaac yet
- [ ] 3. Formation swarm (3-5) + collision avoidance - Hungarian assignment + repulsive field CPU-tested; not run in Isaac
- [ ] 4. RL hover / tracking policy (Isaac Lab; can reuse `../common/locorl/ppo.py`)
- [ ] 5. ROS 2 topics / Crazyswarm2-compatible interface (`/cfN/cmd_position`, `/cfN/pose`, takeoff/land services)
- [ ] D. Indoor drone inventory scan app - planner, perception, report, mock backend, web UI CPU-tested (mock
  missions with 1-3 drones produce correct reports); Isaac scene/camera (`gpu/`) and real Crazyflies (cflib) not run

## Language-commanded flight (VLA)
*"fly to the red marker"* -> fine-tuned SmolVLA -> world-frame velocity setpoint + yaw rate -> **safety governor (always on:
geofence, no-fly zones, altitude band, speed limits, low battery -> land)** -> the existing `CascadedPID` (`vel_sp`). Written and
CPU-tested only (numpy stand-in and the real numpy controller); **no Isaac run, no real drone, no training, no SmolVLA load.**
Design, safety rules, run-book, limits: [docs/VLA.md](docs/VLA.md). No cflib code exists for this path.
```bash
python3 -m pytest tests/test_vla_safety.py tests/test_vla_pipeline.py                      # CPU
python scripts/evaluate_vla.py --policy expert --body controller --episodes 20            # mock + real CascadedPID; Wilson CI, governor stats
python scripts/collect_vla_demos.py --episodes 300 --out data/raw/run0                    # resumable; --backend isaac --headless on the GPU box
python tools/to_lerobot.py --raw data/raw --out data/lerobot/cf_cmd                       # ../../.venv-vla; then ./train_vla.sh start
python scripts/evaluate_vla.py --backend isaac --headless --policy vla [--warehouse config/warehouse.yaml]
```
- [ ] V. VLA pipeline: CPU parts done; Isaac expert baseline, demos, fine-tune, VLA eval, any real flight not run.

## Phase D: indoor drone inventory scan
```bash
python scripts/scan_app.py --plan --n 2          # route: photos, sorties, time / battery estimate, validation
python scripts/scan_app.py --run --n 3           # mock mission headless (~45 s wall) -> reports/<time>_demo_warehouse.json/.md
python scripts/scan_app.py --web --port 8095     # web UI: start (n drones), live top-down map, LAND ALL, E-STOP, report
python scripts/scan_app.py --run --drain 3       # mock battery drains 3x: low-battery return + re-queued photos
python scripts/scan_app.py --run --land-at 40    # operator LAND ALL at t=40 s -> partial report (unscanned != missing)
gpu/run_all.sh                                   # GPU box: import, hover check, 1-drone and 3-drone scans in Isaac
python scripts/scan_app.py --run --backend cflib --uris radio://0/80/2M/E7E7E7E701   # real drone (UNVERIFIED)
```
Map: [config/warehouse.yaml](config/warehouse.yaml) (shelves, bays, levels, label size, no-fly zones, pad spots,
camera, battery budget, expected + actual stock). Code: `src/crazyflie_swarm/scan/` - `warehouse` (map),
`camera` (one pinhole model for planner/renderer/perception), `planner` (lawnmower per face and level, A* transit,
N-drone split, battery sorties, validator), `render` (synthetic shelf photos), `perception` (QR decode, projection,
dedupe), `inventory` (08-compatible report), `backends` (MockSwarm on the numpy dynamics + PID; CflibSwarm;
AIDeckStream), `runner` (mission + safety), `service`/`web` (app), `isaac_backend` (Isaac scene + cameras).
How it works: [PROCESS.md](PROCESS.md#phase-d-indoor-inventory-scan).

### Code size vs standoff (measured decode limit ~3 px/module; plan with 4)
| camera | standoff 0.30 m | 0.45 m | 0.55 m | 0.80 m |
|---|---|---|---|---|
| sim / USB-class 640x480, 60 deg | 6 cm | 9 cm | **12 cm (default)** | 17 cm |
| AI-deck HM01B0 324x244 gray, ~87 deg (FOV approximate) | 20 cm | 31 cm | 37 cm | 54 cm |
Minimum printed QR side incl. quiet zone for payloads like `SKU:nitrile gloves#2` (version 2, 29 modules; payloads
up to ~17 chars fit version 1, 25 modules, ~15 % smaller). The planner warns when the map's standoff is too far.
**AI-deck recommendation:** standoff 0.30-0.45 m with 20-30 cm codes (one big location/bay code per bay rather
than one per box), or keep per-box codes and use a better camera. The AI-deck is grayscale, low resolution and
its lens FOV / focus vary per unit - measure the decode distance on day 1 (HANDOFF) and edit `scan.standoff`.

### Shopping list (Phase D hardware; prices approximate, late 2026, check bitcraze.io / resellers)
| item | qty | approx. | notes |
|---|---|---|---|
| Crazyflie 2.1 Brushless (preferred: more payload / flight time with decks) or Crazyflie 2.1+ | 1-3 | $250-300 / ~$225 each | 2.1+ with AI deck + positioning deck is near its payload limit: expect ~4-5 min flights |
| Lighthouse positioning deck + 2 SteamVR Base Station 2.0 | 1 per drone + 2 | ~$80 + ~$150-200 each | recommended: absolute position (~cm), no drift, covers ~4x4 m per pair; add pairs for bigger rooms |
| or Flow deck v2 | 1 per drone | ~$45 | cheaper, no infrastructure, but drifts (relative to takeoff); fine for one aisle / first tests |
| AI deck 1.1 (GAP8 + HM01B0 camera + ESP32 WiFi) | 1 per drone | ~$150 | grayscale 324x244, see code-size table; optional (sim/mock first) |
| Crazyradio 2.0 | 1 (up to ~3-5 drones per radio) | ~$40 | USB dongle for cflib |
| spare batteries (250 mAh 1S) + charger / Qi charging deck | 3-4 per drone | ~$10 each | flight time is the bottleneck - swap, do not wait |
| spare propellers / motor kit | 1 set | ~$10-30 | crashes happen indoors |
| safety net / cage + soft floor mats | 1 | $50-300 | see HANDOFF first-day checklist |

