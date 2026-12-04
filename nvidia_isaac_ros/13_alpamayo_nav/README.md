# alpamayo_nav

NVIDIA **Alpamayo 2 Edge for Robotics** as a standalone, zero-shot (no fine-tuning) language-to-navigation policy:
camera frames + "go to the red box" -> 8 body-frame waypoints -> (v, w) base command for a differential-drive robot.
Independent of the other projects (own contract, HTTP protocol, fake sim, tests).

> **Status: CPU-tested with a fake waypoint model standing in for Alpamayo (6 tests incl. integration smoke).
> The real model has never been loaded; nothing has run in Isaac Sim or on a GPU.**

- Model: https://huggingface.co/nvidia/Alpamayo2-Edge-Robotics (revision pinned in `tools/setup_alpamayo.sh`)
- Code: https://github.com/NVlabs/alpamayo2-edge-robotics (Apache 2.0)
- **Weights licence: NVIDIA non-commercial, academic research only.** Do not ship in a product.
- Hardware: CUDA GPU with BF16, x86_64 Linux; NVIDIA validates H100 only (`--attn sdpa` for other GPUs, untested).

## How it fits together
```
sim / robot camera ──PNG over HTTP /act──> src/alpamayo_nav/server.py  (own venv, port 8773)
                                             AlpamayoAdapter: keeps episode frames, asks WaypointPolicy.predict(indoor)
                                             waypoints_to_cmd: pure pursuit; spin in place if target behind / yaw-only plan;
                                             stop if no motion planned; NaN-safe; clipped to contract limits
                   <──────── (v, w) ───────
```

## Run
```bash
# CPU tests (any machine):  python -m pytest tests   (needs numpy, pillow, pytest: requirements-test.txt)
# GPU box:
tools/setup_alpamayo.sh                 # venv + pinned checkpoint under ../../.work; prints the exports
$ALPAMAYO_VENV/bin/python src/alpamayo_nav/server.py --model $EDGE_ROBOTICS_MODEL
```

## Layout
```
src/alpamayo_nav/contract.py   task, limits, instructions
src/alpamayo_nav/http.py       /reset /act server + client
src/alpamayo_nav/adapter.py    frame history + waypoints -> (v, w)
src/alpamayo_nav/server.py     loads the real model (GPU)
src/alpamayo_nav/fake_sim.py   CPU arena (3 pillars, unicycle) for tests
tests/                         unit + integration smoke (fake model through the real HTTP server)
scripts/run_sim.py             Isaac Sim entry point (template, not yet a scene)
```

## Stages
- [x] 1. Adapter, server, fake sim, CPU integration smoke tests (fake model: 19/20 seeded layouts reach the named box)
- [ ] 2. Real model loads on the GPU box and answers /act; measure latency
- [ ] 3. Isaac Sim scene (arena + pillars + diff-drive robot + camera) driven through the server
- [ ] 4. Seeded evaluation in Isaac Sim with Wilson CIs
