# HANDOFF: jetbot_lidar_nav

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
