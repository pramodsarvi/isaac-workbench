# HISTORY: cosmos3_droid_franka

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands: `HANDOFF.md`.
Workbench-wide decisions: [../../HISTORY.md](../../HISTORY.md).

## Current process
**2026-12-06:** stage 1 done on a Mac (CPU tests 12/12). Next: stage 2 on a GPU box (HANDOFF).

## Decisions
- **2026-12-06 Standalone project, same layout as 13_alpamayo_nav** (own contract/HTTP/fake sim, no cross-project imports).
- **2026-12-06 Bridge protocol is ours (HTTP, `/act` -> chunk), the Cosmos server speaks OpenPI WebSocket.** The model needs its own
  CUDA 13 / uv environment (docker), so it stays a separate process; `cosmos_backend.py` maps between the two.
- **2026-12-06 `cosmos_backend.py` is a stub, not a guess.** The request/response schema is not on the pages read; it is in RoboLab
  `policies/cosmos3/client.py`.
- **2026-12-06 Every chunk goes through `contract.clip_chunk`** (joint limits, 0.5 x datasheet velocity between targets, gripper
  [0,1], NaN -> 0). The model outputs absolute joint positions, so an unclamped bad output is a jump.
- **2026-12-06 Task is "pick up the {colour} cube"**, the simplest DROID-style language task a fake sim can score.

## Timeline
- **2026-12-06** Scaffolded; contract, Panda FK/IK (modified DH), fake sim, adapter, bridge, scripted stand-in, tests. 12/12 pass;
  stand-in model solves 20/20 seeded eval layouts, idle policy times out (sanity). Real model, GPU, Isaac Sim: not run.

## Known limits and open questions
- Taken from docs, unverified on the real server: 8D joint-position layout, 32 x 15 FPS, 3 cameras at 360x640, camera composition.
- Assumed by us: gripper 0=open/1=closed, executing 8 of 32 actions per query, 0.5 safety speed fraction.
- Model card lists no DROID action dim; its Franka entry is 10D with a Robotiq gripper (different embodiment). Resolve in stage 2.
- Server VRAM unknown (card: H100 tested, BF16 only). Weights are gated behind HF token.
- Fake sim is a kinematic grasp with a colour-servo stand-in: it proves plumbing and clamping, not manipulation quality.
- The LeRobot docs name different checkpoints (lerobot/Cosmos3-Nano) for DROID post-training than the serving one used here.
