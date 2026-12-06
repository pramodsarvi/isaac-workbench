# HISTORY: cosmos3_droid_franka

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands: `HANDOFF.md`.
Workbench-wide decisions: [../../HISTORY.md](../../HISTORY.md).

## Current process
**2026-12-06:** stage 1 + VLM layer done on a Mac (CPU tests 23/23). Next: stage 2 on a GPU box (HANDOFF).

## Decisions
- **2026-12-06 Standalone project, same layout as 13_alpamayo_nav** (own contract/HTTP/fake sim, no cross-project imports).
- **2026-12-06 Bridge protocol is ours (HTTP, `/act` -> chunk), the Cosmos server speaks OpenPI WebSocket.** The model needs its own
  CUDA 13 / uv environment (docker), so it stays a separate process; `cosmos_backend.py` maps between the two.
- **2026-12-06 `cosmos_backend.py` is a stub, not a guess.** The request/response schema is not on the pages read; it is in RoboLab
  `policies/cosmos3/client.py`.
- **2026-12-06 Every chunk goes through `contract.clip_chunk`** (joint limits, 0.5 x datasheet velocity between targets, gripper
  [0,1], NaN -> 0). The model outputs absolute joint positions, so an unclamped bad output is a jump.
- **2026-12-06 Task is "pick up the {colour} cube"**, the simplest DROID-style language task a fake sim can score.
- **2026-12-06 VLM = Qwen2.5-VL-7B-Instruct, local, in `.venv-models`, used for two jobs only: planner and success checker.** Open weights
  (workbench rule). Cosmos stays the only thing that moves the arm; the VLM never emits actions.
- **2026-12-06 VLM text never reaches the policy raw.** Planner output is parsed as JSON, filtered to known colours, deduped, capped at 3,
  and each step rebuilt from `contract.instruction`. Checker accepts only a leading "yes"; anything else is a failed check.
- **2026-12-06 Checker records the sim's truth next to its verdict** so its accuracy can be measured once a real VLM and sim run.

## Timeline
- **2026-12-06** Scaffolded; contract, Panda FK/IK (modified DH), fake sim, adapter, bridge, scripted stand-in, tests. 12/12 pass;
  stand-in model solves 20/20 seeded eval layouts, idle policy times out (sanity). Real model, GPU, Isaac Sim: not run.

- **2026-12-06** VLM layer: `vlm.py` (QwenVLM unrun, FakeVLM), `planner.py`, `checker.py`, `rollout.run_task`; sim gained `set_target`,
  `deliver` (harness shortcut: removes a verified cube) and `release` (failed attempt drops the cube back). Two bugs found by the tests and
  fixed: nested-list JSON cut by a non-greedy regex; retry path deleting the cube. CPU tests 23/23.

## Known limits and open questions
- Taken from docs, unverified on the real server: 8D joint-position layout, 32 x 15 FPS, 3 cameras at 360x640, camera composition.
- Assumed by us: gripper 0=open/1=closed, executing 8 of 32 actions per query, 0.5 safety speed fraction.
- Model card lists no DROID action dim; its Franka entry is 10D with a Robotiq gripper (different embodiment). Resolve in stage 2.
- Server VRAM unknown (card: H100 tested, BF16 only). Weights are gated behind HF token.
- Fake sim is a kinematic grasp with a colour-servo stand-in: it proves plumbing and clamping, not manipulation quality.
- FakeVLM reads sim state: the VLM tests prove parsing, validation, retries and logging, not perception. QwenVLM has never been loaded;
  its prompts, the exterior_1 view as planner/checker input, and whether it can tell "held" from "hovering" are untested.
- The LeRobot docs name different checkpoints (lerobot/Cosmos3-Nano) for DROID post-training than the serving one used here.

- **2026-12-06** Interactive entry point `scripts/chat_sim.py` (fake sim only): stdin thread + `logs/chat.fifo` -> queue (pattern copied from
  07_so101_vla), commands instruction | reset | stop | help | quit. Dispatch lives in `src/cosmos3_droid_franka/chat.py` (`Session`, `Inbox`).
  Decision: `rollout.run_task` was refactored into a generator `iter_task` (yields per policy chunk) so the chat loop stays responsive and
  reuses the exact planner -> policy -> checker -> retry logic; `run_task` is now a thin wrapper (its 3 tests unchanged). Typed text still goes
  only through the planner's validation. `--backend isaac` exits with "not built". CPU tests 27/27 (4 new). QwenVLM, Cosmos, Isaac, GPU: unrun.
  Note: run pytest with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` if the shell has ROS sourced (its pytest plugins need yaml).
