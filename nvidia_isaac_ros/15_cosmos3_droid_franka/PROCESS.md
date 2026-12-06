# PROCESS: cosmos3_droid_franka

End-to-end pipeline. Status of each step is in `HANDOFF.md`; today only the CPU path has run.

0. **Task** (optional): free-text request -> `planner.plan` (Qwen2.5-VL, exterior_1 image) -> up to 3 `(colour, instruction)` steps, validated and
   rebuilt from the template. Steps 1-5 below run once per step; after each, `checker.verify` (same VLM) must say "yes", else one retry
   (cube dropped back on the table), then stop. `rollout.run_task`.
1. **Observation** (sim or real DROID rig): 3 RGB cameras (wrist_left, exterior_1_left, exterior_2_left, 360x640), state
   `[joint_0..joint_6, gripper_0]`, instruction text.
2. **Bridge** (`server.py`, HTTP `/act`, port 8774) hands these to a backend via `CosmosAdapter`.
   - `scripted`: CPU stand-in (colour servo + IK). Tests only.
   - `cosmos`: `cosmos_backend.py` (unwritten) -> Cosmos3-Nano-Policy-DROID server (OpenPI WebSocket, port 8000, GPU box).
3. **Model output**: action chunk of 32 absolute joint-position targets + gripper at 15 FPS.
4. **Safety clamp** (`contract.clip_chunk`): finite, inside Panda joint limits, at most 0.5 x datasheet velocity between targets, gripper in [0, 1].
5. **Rollout** (`rollout.run_episode`): execute the first `N_EXECUTE` (8) actions, re-query with fresh observations.
6. **Eval**: seeded layouts (seed >= 1000), status success / wrong_cube / timeout; `scripts/eval_fake.py`. Isaac Sim scene (stage 3) is not built.
