# roarm_m2s_pick

Waveshare **RoArm-M2-S** (4-DOF desktop arm) with a **wrist camera** doing vision-guided pick-and-place of cubes in
Isaac Sim 6.1. Simulation only.

![demo](logs/demo.gif)

## Run
```bash
source ../env.sh
./run.sh                          # GUI (VirtualGL on VNC :1)
./run.sh --headless --record      # writes logs/demo.gif, logs/wrist_view*.png (detections)
./run.sh --headless --seed 3      # other random cube layout
```
`ROARM_DEBUG=1` prints the simulated vs. kinematic camera pose at every capture.

## How it works (classical pipeline, no learned model yet)
1. **Survey**: the arm raises the forearm so the wrist camera looks down at the table, from up to three base angles.
2. **Detect**: colour masks in RGB -> pixels + `distance_to_image_plane` depth -> 3D points via the camera intrinsics
   and forward kinematics (`roarm/kinematics.py`). The cube's top face gives its centre (2-4 mm error) and its yaw
   (smallest bounding box over 0-90 deg).
3. **Grasp**: elbow-up IK places the claw nearly vertical over the cube. The claw is asymmetric (fixed jaw on the
   forearm + one moving jaw), so the cube is placed against the fixed jaw with a sideways offset that depends on the
   cube's yaw relative to the arm (the 4-DOF arm cannot rotate its wrist).
4. **Place**: carry to a free slot in the tray, open, re-survey until no cube is left outside the tray.

## Layout
```
assets/robots/roarm_m2s/
  urdf/roarm_m2s.urdf      Waveshare URDF (effort/velocity limits fixed, see SOURCE.md)
  meshes/*.STL             Waveshare meshes
  usd/roarm_m2s/           Isaac Sim USD (tools/import_urdf.py), Physics variant = physx
src/roarm/
  kinematics.py            FK/IK from the URDF, grasp model, wrist-camera model (matches sim exactly)
  scene.py                 table, lights, cubes, tray, wrist camera on link3
  perception.py            colour-cube detection -> 3D position + yaw
scripts/run_sim.py         the demo (state machine)
tools/import_urdf.py       URDF -> USD (convex-decomposition colliders, physx variant)
tools/check_fk.py          FK vs simulated articulation
tools/check_camera.py      camera model vs simulated camera pose
```

## Joint conventions (same as the URDF / real arm)
| DOF | name | range (rad) | notes |
|---|---|---|---|
| 0 | base_link_to_link1 | -3.14 .. 3.14 | axis -Z: positive turns the arm towards -y |
| 1 | link1_to_link2 | -1.57 .. 1.57 | shoulder, positive leans forward |
| 2 | link2_to_link3 | -1.0 .. 3.14 | elbow, positive bends forward |
| 3 | link3_to_gripper_link | 0 .. 1.5 | claw, 0 = closed |

## Stages
- [x] 1. Import URDF -> USD, FK/IK validated against the simulator
- [x] 2. Scene + wrist camera + scripted vision pick-and-place (colour detection): 12/15 cubes over seeds 0-4
- [ ] 3. Demonstration recording (scripted expert -> LeRobot dataset)
- [ ] 4. Fine-tune a VLA (SmolVLA) on the demos
- [ ] 5. Closed-loop VLA control in Isaac Sim + evaluation vs. the scripted expert

## Gotchas
- The URDF converter leaves the `Physics` variant unselected (no physics at all) and writes convex-hull colliders
  (a hull over the forearm fills the claw gap). `tools/import_urdf.py` fixes both.
- Waveshare's URDF has `effort="0" velocity="0"` limits: the drives would have no force.
- Mask edge pixels take their depth from whatever is beside the cube (often the arm): erode masks and reject
  impossible heights before taking the top face.
