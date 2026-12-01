# roarm_m2s_pick

Waveshare RoArm-M2-S (4-DOF) with wrist camera: vision-guided cube pick-and-place (Isaac Sim 6.1)

## Run
```bash
source ../env.sh
./run.sh                # GUI (VirtualGL on VNC :1)
./run.sh --headless
```

## Layout
```
assets/     USD scenes, robots, sensors (bundled, no Nucleus needed)
src/roarm_m2s_pick/   library code
scripts/    entry points (run_sim.py, ...)
policies/   trained models
logs/       run/training logs
```

## Stages
- [ ] 1. Scene builds and opens
- [ ] 2. ...
