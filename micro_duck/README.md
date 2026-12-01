# micro_duck: Open Duck Mini v2 in Isaac Sim 6.1

Bipedal 16-DoF duck (Apache-2.0, from apirrone/Open_Duck_Mini; license in assets/). Built on a Mac with no GPU; every
Isaac Sim step is written but **not yet run**. Start on the GPU box:

```bash
./setup_gpu.sh                              # venv + isaacsim 6.1 + URDF -> USD
python scripts/run_tricks.py                # GUI
python scripts/run_tricks.py --headless --ros2
```

## Layout
- `assets/urdf/` robot.urdf (mesh paths rewritten to `meshes/*.stl`) + STL meshes. `assets/usd/` is generated.
- `src/micro_duck/tricks.py` pure-numpy joint targets, no simulator needed.
- `scripts/` import_urdf.py, run_tricks.py, ros2_graph.py. `ros2/` notes.

## Tricks
head_nod, head_no, head_tilt, antenna_wave, curious_look, squat, happy_wiggle, strung together as `show` (35 s).
Pose and gains (stand: hip pitch -0.63/+0.63, knee 1.37, ankle -0.79; kp 6, kd 0.2, torque cap 3.5 N·m) were checked
in a throwaway MuJoCo run on the Mac: the whole show stays upright (min uprightness 0.986). The squat originally
tipped over with full ankle compensation; 0.5 was found by a sweep. PhysX may differ, so retune if it wobbles.

## Not done yet (do on the GPU)
1. Confirm the first import and run (API names follow the skills docs; `Articulation`/`World` imports may need
   adjusting for 6.1). Check that left/right joint signs look right visually.
2. Walking is NOT scripted: it needs RL (Isaac Lab velocity task). The upstream repo ships a reference walking policy
   (`BEST_WALK_ONNX.onnx`) trained in MuJoCo for comparison.
3. Add `/joint_command` + robot_state_publisher on the ROS 2 side.
