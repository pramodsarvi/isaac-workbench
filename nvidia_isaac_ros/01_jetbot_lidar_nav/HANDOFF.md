# HANDOFF: jetbot_lidar_nav

## UPDATE 2026-12-04: VLA pipeline ("go to the red box"), written on a Mac, **nothing run in Isaac Sim, nothing trained**
Read README "Language-conditioned VLA". Status: CPU tests 29/29 (`python -m pytest tests`; needs numpy, pillow, pytest only).
Not run in Isaac Sim: `sim_env.py`, `vla_collect/evaluate/run.py`, `tools/check_vla_env.py`, `eval.sh`. Plumbing-checked once on the Mac
(LeRobot 0.7.0, CPU, fake-sim data, 2 training steps): `tools/to_lerobot.py`, `train.sh`'s policy arguments, `policy_server.py`. Never run on the
GPU box; no model trained. The results table in the README is all "not run".

### Next steps (GPU box), in order
1. `../07_so101_vla/tools/setup_vla_venv.sh` if `../../.venv-vla` is missing. `python -m pytest tests` (sanity, any env with numpy/pillow/pytest).
2. `./run.sh tools/check_vla_env.py --headless`. Read `logs/check_vla_start.png`: camera facing forward with pillars visible? Likely fixes:
   - `sim_env.CAM_POS` / the chassis prim path `/World/Jetbot/chassis` (the camera is created under it; if the prim is missing the camera
     renders from the origin) and the robot's forward axis (assumed +x, as `run_sim.py`'s yaw use implies);
   - "robot did not reach its start pose": `WheeledRobot.set_world_poses` may need `positions`/`orientations` as torch/warp arrays;
   - "box prim did not move": the cubes' translate op is set in USD; if PhysX keeps the old collider pose use
     `XformPrim(path, reset_xform_op_properties=True).set_world_poses` as `07_so101_vla/sim_env.py` does for its bowl.
3. `./run.sh scripts/vla_evaluate.py --headless --policy expert --name expert --episodes 50`. Need > 90% before collecting. If it
   is low look at `outcomes` in `logs/eval_expert.json`: `collision` means the real Jetbot is wider/laggier than the 0.12 m disc
   and 0.25 m planning margin (`task.ROBOT_R`, `INFLATE`); `timeout` means it cannot reach 0.3 m/s (`V_MAX`) or turns slowly.
4. Collect worlds 0 and 1 (README commands; resumable: rerun the same command after a stop), `tools/to_lerobot.py` (worked on fake-sim
   demos on the Mac with LeRobot 0.7.0; the 2-step CPU run also confirmed the base weights load), `./train.sh start` (the policy args worked for 2 CPU steps; batch size/GPU memory untested).
5. `eval.sh` for the fine-tune, then held-out phrasing and `--world 100`; a `--policy random` floor run (needs no model). Record every number in the README table.
6. Optional: `--expert ppo` data (policies/policy.pt tracking the planner's waypoints; check it actually goes through doorways).

### Known limit
In 63% of layouts the pillar is in another room (hidden at every heading from the start spot): the policy cannot read those actions off the
image and has no memory. Consider same-room layouts or a waypoint input before judging the VLA (README "Expert behaviour").

### Training fallback
`train.sh` uses `--policy.type=smolvla --policy.pretrained_path=lerobot/smolvla_base` so features come from our dataset (state 20,
action 2). `lerobot-train` 0.7.0 accepted exactly these arguments in a 2-step CPU check on the Mac (fake data), and `policy_server.py`
loaded the checkpoint. If it rejects them on the GPU box, read the error first. Untried alternatives: `--policy.path=lerobot/smolvla_base` plus
explicit input/output feature overrides, or zero-padding our state to the base's 6 dims is NOT possible (20 > 6); shrink the lidar
pooling (`contract.LIDAR_POOL`) only if the policy cannot take 20 dims.

### Gotchas (VLA)
- `scripts/evaluate.py` is the old 2D PPO evaluation; the VLA one is `scripts/vla_evaluate.py`. `run.sh` takes a script as first arg.
- Furniture is fixed per Isaac process (`--world` = house seed); one process cannot switch worlds.
- Training layouts use RNG `[0, run_seed, attempt]`, evaluation `[1, seed]`; run seeds must be < 1000, eval seeds >= 1000.
- Do not delete `data/raw/<run>/progress.json` while keeping the episodes unless you accept repeated layouts: it holds the attempt counter.
- The state's lidar bins are analytic, not the RTX sensor (README).
- Episodes are 100-900 frames (10 Hz, up to 90 s); frames are stored as JPEG in `data/raw/`. `data/` and `outputs/` are git-ignored.

State as recorded on 2026-12-02. **This project was not re-run on the current A100 machine**; everything below comes from the
README, the training log and git history. Read `HISTORY.md` and `README.md` too.

## Where it stands
- Done: procedural 3-room house, Jetbot + RTX 2D LiDAR scene, PPO policy trained in a fast 2D copy of the house, Isaac Sim demo
  with LiDAR hits and a live occupancy map.
- Trained policy (`policies/policy.pt`, plus `policy_last.pt`, TorchScript export in `policies/export/`): best smoothed success
  0.89 in training (`logs/train.log`); README reports 86.2% success / 1.8% collision / 11.9% timeout on 4096 fresh 2D layouts.
  Timeouts are mostly goals in another room (the policy is purely reactive).
- Not measured: end-to-end success inside Isaac Sim physics (only the visual demo).

## Run it
```bash
source ../../env.sh
./run.sh --policy policies/policy.pt --headless --steps 3000     # GUI on the VNC desktop: DISPLAY=:1 ./run.sh --policy policies/policy.pt
python scripts/train_ppo.py --resume --iters 400                 # continue training (no Isaac Sim needed, just torch + CUDA)
python scripts/evaluate.py --policy policies/policy.pt --episodes 4096
python scripts/export_policy.py
```
Note: on this machine `/dev/dri/renderD128` is missing, so `run.sh` skips VirtualGL; check that the GUI still renders.

## Next steps
1. Re-run the demo on the A100 box and confirm it still works (Isaac Sim 6.1, same env).
2. Measure success in Isaac Sim physics, not just the 2D sim.
3. Fix the timeout cases: add memory or a planner so goals in another room are reachable.

## Gotchas (from the README)
- GMO LiDAR data is spherical: x = azimuth (deg), y = elevation, z = range; a scan has ~430k points, the script subsamples.
- `LidarSensor(writers=["draw-point-cloud"])` is unsupported in 6.1; hits are drawn as a USD Points prim.
- The LiDAR near range is lowered from 1.0 m to 0.05 m; ranges are capped at 2.5 m (beyond that the tilted beam hits the floor).
- Do not `pkill -f jetbot` (kills your own shell); kill by pid.
- Old history before the rename from `jetbot_house_nav` is only in git.
