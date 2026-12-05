# navbot_jumper

Scaled-up NavBot-style wheel-legged biped (2x four-bar legs, QDD-class hip actuators) that balances, roams, avoids obstacles and jumps over or onto 4-5 cm obstacles (Isaac Sim 6.1)

## Run
```bash
source ../../env.sh
./run.sh                # GUI (VirtualGL on VNC :1)
./run.sh --headless
```

## Layout
```
assets/     USD scenes, robots, sensors (bundled, no Nucleus needed)
src/navbot_jumper/   library code
scripts/    entry points (run_sim.py, ...)
policies/   trained models
logs/       run/training logs
```

## Stages
- [ ] 1. Scene builds and opens
- [ ] 2. ...
