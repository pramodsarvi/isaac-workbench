# cosmos3_droid_franka

NVIDIA Cosmos3-Nano-Policy-DROID zero-shot VLA driving a Franka Panda (DROID setup): 7-DOF arm + Robotiq 2F-85 parallel gripper,
wrist + two exterior RGB cameras, 8D joint-position actions in 32-step chunks at 15 FPS. Model:
[nvidia/Cosmos3-Nano-Policy-DROID](https://huggingface.co/nvidia/Cosmos3-Nano-Policy-DROID) (16B, BF16, OpenMDW-1.1, tested on H100).

## Run (CPU, no model)
```bash
python -m pytest tests                                   # 27 tests
python src/cosmos3_droid_franka/server.py &              # scripted stand-in on :8774
python scripts/eval_fake.py                              # seeded episodes in the fake sim
python scripts/chat_sim.py                               # type a task (also: echo "..." > logs/chat.fifo); FakeVLM, fake sim
```
Commands: instruction | reset | stop | help | quit. `--vlm qwen` and `--url` (real policy server) are unrun; `--backend isaac` is not built.
Real model: see [HANDOFF.md](HANDOFF.md) (needs a GPU box and `cosmos_backend.py`, which is unwritten).

## Layout
```
src/cosmos3_droid_franka/  contract (limits, safety clamp), panda (FK/IK), fake_sim, adapter, http bridge, server, rollout, cosmos_backend (stub), vlm (Qwen2.5-VL + fake), planner, checker
scripts/                   eval_fake.py (CPU), run_sim.py (Isaac, not built)
```

## Stages
- [x] 1. Contract, Panda kinematics, adapter + bridge, fake sim, CPU smoke (12/12; scripted stand-in model, not Cosmos)
- [x] 1b. VLM layer: planner (request -> validated colour steps) + success checker, fake VLM, multi-step task loop (CPU 23/23; `QwenVLM` never loaded)
- [ ] 2. Real model on a GPU box: Cosmos policy server up, `cosmos_backend.py` written from RoboLab `client.py`
- [ ] 3. Isaac Sim scene (Panda + Robotiq, 3 cameras) driven through the bridge
