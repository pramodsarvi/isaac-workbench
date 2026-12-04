# GPU run-book: 10 Phase D (indoor drone inventory scan) in Isaac Sim

Everything here is **written but not run** (authored on a Mac without a GPU). The CPU part (planner, perception,
report, mock missions) is tested: `python -m pytest tests` (59 tests).

## One command
```bash
cd nvidia_isaac_ros/10_crazyflie_swarm
gpu/run_all.sh                 # resumable: steps with a PASS log are skipped; FORCE=1 re-runs; ONLY=3 one step
DRY_RUN=1 gpu/run_all.sh       # print the plan
PRIMITIVE=1 gpu/run_all.sh     # box stand-in body (same mass/inertia) if the cf2 import misbehaves
```

| step | what | pass criterion | log |
|---|---|---|---|
| 0 | env + CPU tests | pytest all pass | logs/gpu_step0.log |
| 1 | `tools/import_mjcf.py` cf2.xml -> USD | logs/import_report.json: one rigid body, mass 0.027 | logs/gpu_step1.log |
| 2 | `gpu/scan_isaac.py --hover-check` | z settles at 0.60 +- 0.05 m, lands, camera returns a frame (logs/isaac_hover_frame.png) | logs/gpu_step2.log |
| 3 | `--scan --n 1 --save-frames` | not partial, every SKU count = map's `actual`; frames in logs/isaac_frames/ | logs/gpu_step3.log |
| 4 | `--scan --n 3` | as 3 + min separation > 0.2 m | logs/gpu_step4.log |
| 5 | mock run of the same map | compare rows with the Isaac report; Isaac flight_s within ~20 % of est_s | logs/gpu_step5.log |

## What to look at first
1. **logs/isaac_hover_frame.png** - the drone sits on pad spot 0 facing +x, so it sees the room, not a shelf; the
   image must be non-empty and right side up. Then open the first frames of step 3: shelf face with QR codes,
   horizontal beams, labels readable. If QR codes are mirrored, the face texture u direction is flipped: in
   `isaac_backend.build_scene` swap the `st` u coordinates (0 <-> 1). If upside down, swap v.
2. **Scale**: the codes in an Isaac frame at a station should be ~120 px wide (12 cm at 0.55 m, 640 px, 60 deg).
   If much smaller/larger, the camera aperture/focal math (APERTURE_MM, focal) is off - compare with `camera.py`.
3. **Pose vs picture**: perception projects with the backend pose. In Isaac the pose is ground truth
   (`pos_noise=0`), so `location_mismatch` in the report must be empty; non-empty = camera frame convention bug
   (camera looks along -z in USD; we build x = up x z, y = z x x).

## Failure guide
- **hover fails / flips**: same checks as the swarm HANDOFF (angular velocity frame/units in `IsaacScanBackend._step`,
  torque sign). Run `./run.sh --hover --n 1 --headless --steps 5000` (stage 1) first - if that fails too, it is not
  a Phase D problem.
- **camera frame is None / black**: the RGB annotator needs rendered frames; `capture()` calls `world.render()` 3x.
  Raise to 5-10, or run without `--headless` once to check the scene lights (add a DomeLight if the stage is dark).
- **scan decodes nothing**: save frames (`--save-frames`), run `perception.decode` on one offline. Texture
  resolution is 600 px/m (render.face_texture): raise to 1000 if the codes are blurry in Isaac.
- **scan stuck / return_home "stuck on goto"**: PhysX contact with the shelf (clearance too small for the real
  mesh) or yaw tracking slower than planned. Increase `clearance` in the map or `scan.yaw_rate` lower.
- **too slow**: the physics runs at 500 Hz with one PID per drone in Python; `--hz 250` is fine (controller stable
  at 200 Hz in the numpy tests).

## Not covered here
Real Crazyflies (cflib) - see HANDOFF first-day checklist; AI-deck streaming; ROS 2.
