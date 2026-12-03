# lekiwi_mobile_pick

**LeKiwi** (LeRobot's open-source mobile manipulator, SIGRobotics-UIUC/LeKiwi, Apache-2.0: three omni wheels at
120 deg + an SO-101-style 5-DOF arm with gripper) drives to a table and picks an object by name, in Isaac Sim 6.1.
How it works end to end: [PROCESS.md](PROCESS.md). Status and next steps: [HANDOFF.md](HANDOFF.md).

> **Status (2026-12-03): stage 1 code written and CPU-tested only. Nothing here has run in Isaac Sim yet.**

## Run
```bash
source ../../env.sh
./tools/fetch_assets.sh                  # LeKiwi URDF + meshes @ efa608d -> assets/robots/lekiwi/upstream (gitignored, ~58 MB)
python tools/import_urdf.py              # -> assets/robots/lekiwi/usd (gitignored)
./run.sh --drive-to-table --target banana                      # GUI (VirtualGL on VNC :1)
./run.sh --headless --drive-to-table --target lemon --steps 1200
./run.sh --headless --drive-to-table --base-mode wheels --steps 1200   # physics-driven wheels (see HANDOFF caveat)
python -m pytest tests                   # CPU, no Isaac Sim
```
Objects come from `../02_roarm_m2s_pick/assets/objects` (catalog.json + YCB meshes, CC BY 4.0), referenced in place,
not copied. Default scene objects: banana, lemon, red cube, marker (`--objects a,b,c`).

## Layout
```
assets/robots/lekiwi/SOURCE.md   licence, attribution, pinned SHA (upstream/ and usd/ are fetched/generated, gitignored)
src/lekiwi_mobile_pick/omni_base.py   3-wheel omni kinematics + go-to-pose controller (numpy)
src/lekiwi_mobile_pick/scene.py       ground, table, objects from 02's catalog, robot; pre-grasp pose
scripts/run_sim.py               entry point (--drive-to-table)
tools/fetch_assets.sh, tools/import_urdf.py
tests/test_omni_base.py          CPU tests
```

## Stages
- [ ] 1. Import + drive: URDF -> USD (floating base, velocity wheels, position arm), omni kinematics, drive to the
      pre-grasp pose in front of the table. *Code + CPU tests done (30/30); not run in Isaac Sim.*
- [ ] 2. Arm IK reused from 07 (`so101_vla/kinematics.py` on LeKiwi's arm chain) + scripted pick of the named object
      after the base stops.
- [ ] 3. Named-object demos at scale: random layouts/starts, instruction templates as 02, parallel resumable collection.
- [ ] 4. SmolVLA fine-tune with a base+arm action space (3 base velocities + 6 arm joints, LeRobot LeKiwi keys).
- [ ] 5. Eval splits like 02: seen / unseen phrasing / unseen object, success rate and wrong-object rate.
