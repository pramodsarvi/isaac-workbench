# open_duck_mini_v2: Open Duck Mini v2 in Isaac Sim 6.1

Bipedal 16-DoF duck (Apache-2.0, from apirrone/Open_Duck_Mini; license in assets/). Built on a Mac with no GPU; the URDF import and trick show have since been run on a GPU box (2026-12-02, see HISTORY.md); Isaac Lab training is still unrun. Start on the GPU box:

```bash
./setup_gpu.sh                              # venv + isaacsim 6.1 + URDF -> USD
python scripts/run_tricks.py                # GUI
python scripts/run_tricks.py --headless --ros2
```

## Layout
- `assets/urdf/` robot.urdf (mesh paths rewritten to `meshes/*.stl`) + STL meshes. `assets/usd/` is generated.
- `src/open_duck_mini/tricks.py` pure-numpy joint targets, no simulator needed.
- `scripts/` import_urdf.py, run_tricks.py, ros2_graph.py. `ros2/` notes.

## Tricks
head_nod, head_no, head_tilt, antenna_wave, curious_look, squat, happy_wiggle, strung together as `show` (35 s).
Pose and gains (stand: hip pitch -0.63/+0.63, knee 1.37, ankle -0.79; kp 6, kd 0.2, torque cap 3.5 N·m) were checked
in a throwaway MuJoCo run on the Mac: the whole show stays upright (min uprightness 0.986). The squat originally
tipped over with full ankle compensation; 0.5 was found by a sweep. PhysX may differ, so retune if it wobbles.

## Train walking (headless, Isaac Lab)
```bash
./setup_gpu.sh && ./setup_lab.sh     # once: Isaac Sim + Isaac Lab (match versions, see setup_lab.sh)
./train.sh                           # headless PPO, 2048 envs; --envs 4096 --iters 1500 --resume
python scripts/play.py --headless --cmd 0.15 0 0 --export    # mean vx, falls, TorchScript/ONNX export
```
`src/open_duck_mini/lab_env.py` is a velocity-command DirectRLEnv (10 leg joints learned, head/antennas held; 42-dim obs;
rewards: velocity tracking, upright, height, penalties for vertical speed, action rate, torque, hip yaw/roll drift).
`ppo.py` is a self-contained PPO (CPU smoke-tested on a toy task; JIT export works). Outputs: `logs/<run>/`,
`policies/policy.pt`, `policies/export/`. Expect to tune reward weights and gains over a few runs.

## Run the trained policy in plain Isaac Sim (no Isaac Lab)
```bash
python scripts/run_policy.py --cmd 0.15 0 0            # fixed vx vy wz
python scripts/run_policy.py --ros2                    # drive with: ros2 topic pub /cmd_vel geometry_msgs/Twist ...
```
Same obs/action layout and gains as `lab_env.py`; also publishes `/joint_states` and `/tf` with `--ros2`.
Needs `policies/policy.pt` from training. If the duck behaves differently than in training, compare body-frame
velocity/gravity conventions and joint order first.

## Not done yet (do on the GPU)
1. Confirm the first import and run (API names follow the skills docs; `Articulation`/`World` imports may need
   adjusting for 6.1). Check that left/right joint signs look right visually.
2. The Isaac Lab env/train/play code is untested against a real Isaac Lab install (API names may need small fixes). The upstream repo ships a reference walking policy
   (`BEST_WALK_ONNX.onnx`) trained in MuJoCo for comparison.
3. Add `/joint_command` + robot_state_publisher on the ROS 2 side.

## Language-commanded VLA (unrun in Isaac)
SmolVLA reads camera + state + a typed instruction and outputs a velocity command for the existing walking policy. See [VLA.md](VLA.md);
code in `../common/vla_cmd` and `scripts/vla_*.py`. CPU-tested on a mock only. Try the mock: `python scripts/vla_evaluate.py --backend kin --policy scripted --episodes 20`.
