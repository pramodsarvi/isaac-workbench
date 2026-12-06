# HANDOFF: cosmos3_droid_franka

State on 2026-12-06 (VLM layer + chat entry point added). Read `HISTORY.md` (decisions, timeline) and `README.md` too. Update this before you stop.

## Where it stands
| Stage | Status | Evidence |
|---|---|---|
| 1. Contract + adapter + bridge + fake sim | done | `python -m pytest tests` 12/12 (Mac); stand-in 20/20 eval seeds |
| 1b. VLM planner + checker | done (CPU only) | tests 23/23; QwenVLM never loaded |
| 1c. Interactive `scripts/chat_sim.py` | done (fake sim, CPU only) | tests 27/27; piped-stdin demo ran; no Isaac/GPU/Qwen |
| 2. Real model on GPU | not run | |
| 3. Isaac Sim scene | not started | |

## Run it
```bash
python -m pytest tests                                   # CPU (needs numpy, pillow, pytest)
python src/cosmos3_droid_franka/server.py --backend scripted
python scripts/eval_fake.py
python scripts/chat_sim.py          # type tasks; FakeVLM + scripted policy; --url / --vlm qwen are unrun
```

## Next steps, in order
1. GPU box (H100-class, BF16): `git clone https://github.com/NVIDIA/cosmos-framework`, `docker build -t cosmos-framework:latest .`,
   `export HF_TOKEN=...` (user enters it), in the container `uv sync --all-extras --group=cu130-train --group=policy-server`, then
   `python -m cosmos_framework.scripts.action_policy_server_robolab --port 8000`. Record VRAM and latency per query.
2. Read RoboLab `policies/cosmos3/client.py` (+ `run.py`); write `cosmos_backend.make_predict` from it (schema, camera
   composition, state/prompt format, action dim for DROID). Note the 10D-Franka vs 8D-DROID question in HISTORY.
3. `server.py --backend cosmos`, then `scripts/eval_fake.py`: only plumbing is checked there (the fake sim image is not DROID-like).
4. Build the Isaac Sim scene in `scripts/run_sim.py` (Franka + Robotiq 2F-85 from the asset root, 3 cameras 360x640, 15 Hz).

5. In `.venv-models`: `QwenVLM()` on one real exterior image; check the planner JSON and whether the checker separates held from hovering
   (log `sim` vs `vlm_says_ok`). Download `Qwen/Qwen2.5-VL-7B-Instruct` with the user's own HF login if needed.

6. Isaac scene (step 4) should plug into `chat.Session` (it owns a `FakeFranka`; swap for the Isaac env with the same observe/step/status/
   set_target/deliver/release interface) and step the sim in the idle branch of `scripts/chat_sim.py`; `--backend isaac` currently exits.

## Gotchas (do not re-learn)
- The cookbook URL under NVIDIA/cosmos `cookbooks/cosmos3/generator/action/` returned 404; use the cosmos-framework docs
  (`docs/action_policy_droid_server.md`) instead.
- Edge variant: add `--checkpoint-path nvidia/Cosmos3-Edge-Policy-DROID --format-prompt-as-json True --guidance-interval 960 1001`.
- LeRobot DROID recipe inference: UniPC, 4 steps, CFG scale 3.
- Never pip-install into `env_isaacsim`; the Cosmos stack has its own docker/uv env.
