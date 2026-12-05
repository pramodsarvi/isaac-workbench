# GPU runbook: desk sorter

Use this when a GPU box with Isaac Sim 6.1 (`env_isaacsim`) is available. One script runs everything in order and
can be re-run safely:

```bash
cd nvidia_isaac_ros/12_desk_sorter_roarm
DRY_RUN=1 gpu/run_all.sh          # print the plan first
tmux new -s sorter 'gpu/run_all.sh; bash'     # the whole thing takes 1-2 days: run it in tmux/screen
tail -f logs/gpu_run_all.log
```
- Every step skips when its output is complete.
- Collection and training run in the background, and the script waits for them.
- If the box reboots or a step dies, run `gpu/run_all.sh` again. Collection resumes per directory and training resumes
  from the last checkpoint.
- `FROM=N` starts at step N. `ONLY=N` runs one step.

## Steps, times, outputs
Times come from 02's measurements (HANDOFF/HISTORY: ~8 s per episode per collector, render-bound; to_lerobot ~25 min
per 300 episodes; SmolVLA 12k steps ~7-9 h on a free A100). They are rough. A shared GPU is slower.

| # | Step | Command (inside) | Skips when | Time |
|---|---|---|---|---|
| 0 | env check | `nvidia-smi`, disk, `.venv-models` (`setup.sh --models`), checks that env_isaacsim has pyyaml (never pip-installs into it; pyserial is only needed for the real arm), this project's CPU tests | never (fast) | 2 min (+30 min if `setup.sh --models` runs) |
| 1 | expert upper bound | 02 `run_vla.py --objects --expert --headless --episodes 50 --record --name expert` | `02/logs/eval_expert_seen.json` exists | ~15 min |
| 2 | demo collection | 02 `scripts/collect_many.sh $WORKERS $EPS` (default 2 x 1000) | `ep_*.npz` count in `02/data/raw/obj_w*` >= WORKERS x EPS | ~2.5-3 h |
| 3 | LeRobot conversion | 02 `tools/to_lerobot.py --glob 'obj_*' --out data/lerobot/roarm_objects` | `meta/info.json` exists and the stamp file's episode count = raw count | ~3 h for 2000 |
| 4 | SmolVLA training | 02 `DATASET=roarm_objects NAME=smolvla_objects STEPS=12000 SAVE_FREQ=1000 ./train_headless.sh start` or `resume` | `02/outputs/smolvla_objects/checkpoints/012000` exists | ~7-9 h (A100, free) |
| 5 | export | 02 `RUN=smolvla_objects tools/export_policy.sh last` -> `policies/active` | `policies/active` -> `smolvla_objects-012000` | 1 min |
| 6 | eval x 3 | 02 `run_vla.sh --headless --objects --split {seen,unseen_phrasing,unseen_object} --episodes 100 --name smolvla_objects` | `02/logs/eval_smolvla_objects_<split>.json` exists | ~20-40 min each |
| 7 | app e2e in Isaac | 12 `scripts/sim_e2e.py --headless --policy expert`, then `--policy vla` (starts the VLA server if needed) | `12/logs/sim_e2e_<policy>.json` exists | ~10 min each |

**Total: ~15-18 h unattended** on a free A100, plus whatever step 1 asks you to fix.

## Disk
`collect_demos.py` saves uncompressed `np.savez`: two 256x256 RGB images per frame, ~112 frames per episode, so
**~44 MB per episode**. That is ~88 GB for 2000 episodes; 02's 278 episodes / 31k frames were ~12 GB.

| What | Size |
|---|---|
| raw demos (2 x 1000) | ~90 GB (delete after step 3 if tight; to_lerobot cannot be resumed without them) |
| LeRobot dataset (video-encoded) | ~3-8 GB (estimate) |
| checkpoints (every 1000 of 12k steps, ~0.9 GB each) | ~11 GB (`outputs/`, git-ignored) |
| HF cache (smolvla_base, SmolVLM2, Qwen2.5-VL-3B) | ~8 GB |
| **Need** | **~120-150 GB free** (`MIN_FREE_GB`, default 150; step 0 refuses with less unless raw demos already exist) |

## Check between steps
- **After 1:** open `02/logs/vla_demo.gif` and read the per-object success in `eval_expert_seen.json`. Any object far
  below the rest needs tuning before collection: catalog `grasp_z`, collision type, mass or friction (02 HANDOFF).
  The expert is the ceiling: the VLA will not beat it.
- **During 2:** watch `nvidia-smi`. Two collectors used ~60 GB of VRAM. Kill workers by pid only, never with a broad
  `pkill -f`, because the GPU is shared.
- **During 4:** `cd ../02_roarm_m2s_pick && NAME=smolvla_objects ./train_headless.sh status`. The first checkpoint
  arrives at step 1000. You can evaluate early with `FROM=5 STEPS=1000 ...`, but a full run is better.
- **After 6:** compare seen vs unseen_phrasing vs unseen_object. Wrong-object rate is the "did it read the name"
  number. With `n=100` the 95% CI is about +-9 points.
- **After 7:** `logs/sim_e2e_expert.json` should be close to step 1's number, with zero safety violations.
  - A much lower number with violations means the safety limits are too tight for the sim (see
    `safety_violations`).
  - A much lower number without violations means `SimRobot` or `SimWorld` is wrong.
  - The VLA e2e uses bin 1 only.
- Then `./run.sh --backend sim --headless --ui-host 0.0.0.0` gives the full app with the UI on :8790 against Isaac
  Sim, so you can type requests by hand.

## Gotchas
- `run_vla.sh` reuses whatever VLA server is already on :8766. If you change checkpoints, stop the old server first
  (by pid).
- `scripts/sim_e2e.py` and `run_app.py --backend sim` create the SimulationApp **before** any omni/pxr import, and
  step Isaac on the main thread only. The web UI thread reads cached joints, images and object lists.
- Raw demo seeds stay below 1000 (training). Eval seeds are >= 1000, and sim_e2e uses 2000+. Never reuse them.
- After it finishes: update `HISTORY.md` and `HANDOFF.md`, then `tools/push_stage.sh` (weights stay out of git).
