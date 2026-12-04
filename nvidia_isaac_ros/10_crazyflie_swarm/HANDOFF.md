# HANDOFF: crazyflie_swarm

## Status (2026-12-03, stages 1-3)
Stages 1-3 written; CPU tests pass (`python3 -m pytest tests`, 32 tests, ~45 s, needs numpy/scipy/pytest).
Nothing run in Isaac Sim yet.

## Next steps
1. GPU box: `source ../../env.sh && python tools/import_mjcf.py` (check `logs/import_report.json`).
2. `./run.sh --hover --n 1 --headless --steps 5000`; then `--waypoints --n 3`; then `--formation --n 5`.
3. If good: tick README stages, add HISTORY entry, `tools/push_stage.sh nvidia_isaac_ros/10_crazyflie_swarm "..."`.
4. Stage 4: Isaac Lab direct env with the same wrench action path (actions = normalised thrust + body rates).

## VLA layer (2026-12-04) - read `docs/VLA.md`
Written and CPU-tested, NOT run: `src/crazyflie_swarm/vla/`, `scripts/{collect_vla_demos,evaluate_vla,run_vla}.py`, `tools/to_lerobot.py`,
`train_vla.sh`. CPU: `python -m pytest tests/test_vla_*.py`. GPU box after Phase D steps 1-2: expert baseline `--backend isaac`
(checks `isaac_env.py`), collect (resumable), convert, train, serve, evaluate. Real drone: NOT written; do not fly the VLA before a
long clean Isaac run, and only with the first-day checklist below (net, mats, kill switch). The governor has no off switch; its E-STOP is a controlled
landing, the motor-cut E-STOP is separate. `protocol/runner/dataset/render.py` are copies of 09's.

## Phase D: indoor drone inventory scan (2026-12-04)
Status: planner, perception, report, mock backend, runner + safety, CLI + web app written and CPU-tested
(59 tests incl. the 32 above, ~2.5 min: `python -m pytest tests`, needs numpy scipy pyyaml opencv-python-headless).
Mock missions with 1-3 drones produce the correct report. NOT run: Isaac (`gpu/run_all.sh`, see gpu/RUNBOOK.md),
real Crazyflies (cflib backend written against cflib 0.1.27, never connected), AI-deck stream client.

Resume:
- `python scripts/scan_app.py --plan --n 2` / `--run --n 3` / `--web --port 8095` (mock).
- GPU box: `gpu/run_all.sh` (resumable), then tick README Phase D, HISTORY entry, push.

### First day with real Crazyflies (checklist)
1. **Space**: fly inside a net / cage or a closed room with nobody in the flight area; soft mats under the route;
   eye protection for anyone within 2 m. Mark the pad spots on the floor. Clear loose paper / plastic (prop wash).
2. **Hardware**: update firmware with cfclient (same release on every drone), attach decks (positioning under,
   AI deck on top), check `deck.bcLighthouse4` / `deck.bcFlow2` and `deck.bcAI` read 1. Assign unique radio
   addresses (E7E7E7E701...). Charge 3+ packs per drone.
3. **Positioning**: Lighthouse - mount 2 base stations high in opposite corners, run the cfclient geometry
   estimation, check the position is stable (< 1 cm jitter) everywhere along the shelf route, including the low
   level (0.35 m) and close to shelves (occlusion). Flow deck - needs a textured floor and good light; drift grows
   with distance, land between sorties.
4. **Map**: measure the room, shelves, beam heights and pad spots into `config/warehouse.yaml` IN THE SAME FRAME as
   the Lighthouse origin. Put no-fly zones over doors, desks and people's paths. Lower `max_alt` below lamps.
5. **Bring-up order** (one drone, in the cage): cfclient hover 0.5 m -> `scan_app.py --plan` -> real backend with
   `battery.flight_time_s` shortened to 60 so only one short row is flown -> check every photo (AI deck) or use
   the mock's planned poses with a phone camera to sanity-check code sizes -> full single-drone run -> 2 drones.
6. **Measure and edit**: flight time with your deck set (hover until the low-battery warning) -> `battery.flight_time_s`;
   the voltage -> fraction mapping in `CflibSwarm.battery`; the real QR decode distance with your camera and
   printed codes -> `scan.standoff`, `labels.qr_size`.
7. **E-stop**: the web E-STOP cuts motors (drone falls - only over mats / net); LAND ALL descends in place. Keep
   cfclient's or a hand-held kill switch ready; test both buttons at 0.3 m before any real mission.

### Phase D gotchas
- Yaw: the high-level commander interpolates yaw; we pass radians (cflib 0.1.27 docstring). If drones turn the
  wrong way, check the firmware's yaw unit for go_to.
- Flow deck positions are relative to the takeoff point: CflibSwarm adds the pad spot. Lighthouse is absolute.
- The runner stops the whole fleet (LAND ALL) on any geofence / no-fly breach or separation < 0.15 m, by design.
- `cv2.QRCodeDetectorAruco` sometimes detects but does not decode; the crop/upscale/rectify retry fixes it on
  synthetic frames - check on real AI-deck frames.

## Gotchas
- If the import fails or the USD body path is odd, `--primitive` gives a box stand-in with identical mass/inertia.
- If the drone flips at takeoff: angular velocity units/frame (`sim_env.on_physics_step`, `w_body`) or torque sign.
  Quick check: command a small roll torque only and see which side drops.
- Mesh origin: cf2.xml puts the body at z=0.1 with geoms around the origin; spawn z=0.03 assumes the origin is the
  CoM near the frame centre - raise the spawn if the legs intersect the ground.
- Physics 500 Hz with rendering 50 Hz; at 200 Hz the controller is still stable (tested in numpy).
