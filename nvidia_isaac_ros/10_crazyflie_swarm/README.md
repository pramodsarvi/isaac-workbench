# crazyflie_swarm

Bitcraze Crazyflie 2.1 (fully open hardware, 27 g) quadrotors in Isaac Sim 6.1: cascaded PID hover and waypoints,
then a 3-5 drone formation swarm with collision avoidance, later an RL hover policy and a ROS 2 interface.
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
tests/                    pytest, CPU only
```

## Stages
- [ ] 1. Import + hover PID - code and CPU tests done (numpy dynamics); Isaac import and hover not run yet
- [ ] 2. Waypoints - sequencer + square tracking CPU-tested; not run in Isaac yet
- [ ] 3. Formation swarm (3-5) + collision avoidance - Hungarian assignment + repulsive field CPU-tested; not run in Isaac
- [ ] 4. RL hover / tracking policy (Isaac Lab; can reuse `../common/locorl/ppo.py`)
- [ ] 5. ROS 2 topics / Crazyswarm2-compatible interface (`/cfN/cmd_position`, `/cfN/pose`, takeoff/land services)
