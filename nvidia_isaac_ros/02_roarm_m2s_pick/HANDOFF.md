## UPDATE 2026-12-19: resume point
Expert baseline 98% (49/50) done; 303 demos in data/raw/obj_w* (git-ignored). Conversion was interrupted: delete data/lerobot/roarm_pick and rerun
`LD_LIBRARY_PATH=$CONDA_PREFIX/lib ../../.venv-models/bin/python tools/to_lerobot.py --raw data/raw --glob 'obj_*' --out data/lerobot/roarm_pick` (~25 min), then `DATASET=roarm_objects` training.
No weights exist. More collectors do not speed collection up (render-bound). GPU is 32 GB.

## UPDATE 2026-12-03 (later): objects task, i.e. pick household objects by name
Code, assets and 7 CPU tests (`python -m pytest tests`) are done; **nothing has run in Isaac Sim yet.** Commands are in
README "Pick objects by name". First run on the GPU box:
1. `python scripts/run_vla.py --objects --expert --headless --episodes 50 --record --name expert`. Look at
   `logs/vla_demo.gif`: are the YCB textures visible, do objects rest where expected, and does any keep rolling?
   Then check the per-object expert success in `logs/eval_expert_seen.json`.
2. If an object fails often, tune it in this order:
   - catalog `grasp_z` (a fraction of the height; add it in `tools/fetch_objects.py`);
   - the collision type (`convexDecomposition` for concave shapes);
   - the mass or friction.
   Last resort: drop it from `OBJECTS`. The foam brick and lemon are the tightest fits (5.1 and 5.3 cm).
3. Collect with `scripts/collect_many.sh N EPS`. Two collectors used ~60 GB of VRAM before, so check `nvidia-smi`.
   Kill workers by pid. Re-running resumes.
4. Convert with `--glob 'obj_*'`; it takes about 25 min per 300 episodes, so expect hours for 2000. Then train with
   `DATASET=roarm_objects`.
Time budget: collection ~2.5 h (2 x 1000), conversion ~3 h, training 12k steps ~7-9 h on a free A100 (checkpoint
every 1000 steps; the last cube run was lost for lack of one).
First-run checks: `from pxr import PhysxSchema` must import in 6.1 (scene.build_objects uses it for angular damping).
CPU tests need numpy + scipy (+ usd-core for the two expert tests); on the GPU box run them in a plain venv, not after
SimulationApp, or the expert tests skip.
Gotchas: parked objects sit invisible on a hidden slab at z = -1 m. `sim.cubes` holds every catalog object in this
mode, and `sim.active` lists the ones on the table. Plum and dice must never become training targets
(`objects.check_train_episode`).

## UPDATE 2026-12-03: hardware will be the RoArm-M2-Pro
Same geometry as the M2-S (checked against Waveshare firmware; see assets/robots/roarm_m2s/SOURCE.md). `ROARM_VARIANT`
(default `m2pro`) sets masses/servo settings in `src/roarm/variants.py`. Untested in Isaac Sim: first thing on the GPU box,
run `./run.sh --headless --seed 0` and check the `[roarm] variant RoArm-M2-Pro` line and that picks still succeed.
Still missing for the real arm: a serial/WiFi JSON driver, real cameras, real demos.

# HANDOFF — roarm_m2s_pick

## UPDATE 2026-12-02 (new machine: A100 80 GB, shared with other users' jobs): read this first
**State at the end of the session:** no GPU processes of ours are running. The SmolVLA fine-tune was **stopped at step ~300/4000
(loss 0.18) with no checkpoint saved, so that run is lost.** Nothing learned has been evaluated yet. Details: `HISTORY.md`.

| Track | State |
|---|---|
| Language control: Qwen2.5-VL-3B (open weights, not trained by us) + scripted grasping, interactive web UI | **working** |
| Learned policy: SmolVLA fine-tune on 278 demos (31,145 frames) | **not trained** (run stopped); headless script ready |
| Headless training + pluggable export | **ready and tested** on short runs |

**Resume the language demo:** `./run_vlm.sh --headless --interactive` (UI on :8780: live cameras + text box). Supports compound
instructions ("stack the three cubes", "then" chains), "outside the tray"/"on the table", picks from the tray; pick boxes are
verified by pixel colour. Not supported: relative placement ("left of"), objects other than the three cubes ("pick up the sock").

**Resume training (fresh run):**
```bash
../../setup.sh --models          # also applies the LeRobot decoder-thread patch (without it the loader stalls on a 252-core host)
# data (git-ignored; regenerate if missing): 278 episodes
python scripts/collect_demos.py --episodes 150 --seed 100 --out data/raw/run0     # stagger starts; ~8 s/episode
python scripts/collect_demos.py --episodes 128 --seed 101 --out data/raw/run1
LD_LIBRARY_PATH=$CONDA_PREFIX/lib ../../.venv-models/bin/python tools/to_lerobot.py --raw data/raw --out data/lerobot/roarm_pick   # ~25 min
./train_headless.sh start     # preflight + background run; status / resume / stop; ~5-9 s/step on the shared GPU (~6-8 h for 4000 steps)
tools/export_policy.sh last   # copy a checkpoint to policies/<run>-<step>/ and point policies/active at it
./run_vla.sh --headless --episodes 20 --record     # closed-loop eval; uses policies/active (CKPT=<dir> overrides)
```
First checkpoint is at step 500, so evaluate early. If the success rate is low: more steps, `--n-action-steps` on the server,
more varied demos, or try pi0.5.

**Gotchas learned here:** 32 loader workers or default decoder threads kill training (`dav1d: Cannot allocate memory` / stall);
`pkill -f` patterns match your own shell and other workers (kill by pid / process group; `train_headless.sh stop` does it right);
idle sim rendering starves other GPU jobs (throttled to ~5 fps); never touch other users' `orbitvla.train` jobs.
Weights stay out of git (`outputs/`, `policies/*/`, ~0.9 GB per checkpoint); share via the Hugging Face Hub if needed.

---

State on 2026-12-01, for the next agent or person resuming this project. Read this file, then `README.md`.

## 1. Goal and user preferences
- Project: **Waveshare RoArm-M2-S** (4-DOF desktop arm: base, shoulder, elbow, claw) with a **camera on the arm**,
  in **Isaac Sim 6.1**. **Simulation only**: the user has no hardware.
- The user wants the arm **controlled by a model**. Two paths exist:
  1. **VLA** (vision-language-action): SmolVLA fine-tuned on demonstrations from our scripted expert. *Chosen
     direction; training not finished.*
  2. **Local VLM quick demo** (done, works): Qwen2.5-VL-3B grounds instructions in the image, our controller acts.
- User preferences, all stated explicitly:
  - All work lives in `/root/isaac-workbench` (git, GitHub `origin/main`).
  - **Commit and push after every completed stage** (`tools/push_stage.sh`).
  - Use a **local** model, not the Claude API.
  - When the GPU is free, **use max VRAM**.
- The GPU (1× RTX PRO 4500 Blackwell, 32 GB) is **shared with other users' jobs**: a `uvicorn` app in
  `/root/venvs/reno` (~17.5 GB), `orbitvla.train` runs, `cn_smoke2.py`. They come and go. Never kill processes you did
  not start; check `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` first.

## 2. Status by stage
| Stage | Status | Evidence |
|---|---|---|
| 1. URDF -> USD import, FK/IK | done, pushed (`a0cdbba`) | FK matches the sim exactly (`tools/check_fk.py`) |
| 2. Scripted vision pick-and-place (colour masks) | done, pushed (`aaabcf1`) | 12/15 cubes over seeds 0-4 (`./run.sh --headless --seed N`) |
| 3. Local VLM demo (Qwen2.5-VL-3B) | done, pushed (`d1a9d31`) | 3/3 instructions on seed 7: tray, stack, "cube on top -> tray" (`logs/run_vlm.log`, `logs/vlm_demo.gif`) |
| 3b. Demonstrations for VLA | done (data local only) | 350 episodes, 39,243 frames, expert success 97-99% |
| 4. SmolVLA fine-tune | **NOT DONE**: run stopped by the user at step ~200 (loss 1.1 -> 0.24), **no checkpoint saved** | `logs/train_smolvla.log` |
| 5. VLA closed-loop eval in Isaac Sim | not started (pipeline tested end-to-end with a 20-step checkpoint) | `logs/run_vla_test.log` |

## 3. Resume: the next actions
```bash
cd /root/isaac-workbench/roarm_m2s_pick
nvidia-smi                                   # make sure ~29 GB are free (other users share this GPU)
# 1. train (bs 96 = 28.2 GB fp32; ~2-2.8 s/step -> 6000 steps ~4 h). Checkpoints every 1000 steps.
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup ./train_vla.sh --batch_size=96 --steps=6000 \
  --save_freq=1000 --log_freq=50 --num_workers=12 --policy.scheduler_decay_steps=6000 \
  --policy.scheduler_warmup_steps=300 > logs/train_smolvla.log 2>&1 &
#    lower --batch_size (64 ~ 19 GB, 32 ~ 10 GB) if the GPU is shared. 128 OOMs.
# 2. evaluate on unseen layouts (seed 1000+; training used seeds 100-102)
./run_vla.sh --headless --episodes 20 --record        # starts the SmolVLA server on :8766 automatically
#    CKPT=outputs/smolvla_roarm/checkpoints/003000/pretrained_model ./run_vla.sh ...   for intermediate checkpoints
# 3. update README stages with the success rate and push: ../../tools/push_stage.sh . "roarm_m2s_pick: stage 4 ..."
```
If the success rate is low, try in this order:
1. More training steps, then evaluate several checkpoints.
2. `--n-action-steps` on the server (execute fewer actions per 50-step chunk, more closed-loop).
3. More or more varied demos (`scripts/collect_demos.py`), e.g. random home pose and camera jitter.
4. Check that train and deploy observations match: same 256x256 crops, `camera1` = scene, `camera2` = wrist.

## 4. Environments
| What | Where | Notes |
|---|---|---|
| Isaac Sim 6.1.0 (pip) + torch 2.11 cu128 | conda `env_isaacsim` (`source ../../env.sh`) | runs every `scripts/*.py`. Do not pip-install into it. |
| Model env: LeRobot 0.7.0, transformers 5.22.2, SmolVLA, Qwen2.5-VL | `../../.venv-models` (`../../setup.sh --models`, `../../requirements-models.txt`) | venv with `--system-site-packages` on the conda env (reuses CUDA torch). Has its own **cu128 torchvision 0.26.0 / torchaudio 2.11.0**: the conda env's are broken builds (`operator torchvision::nms does not exist`). Needs `LD_LIBRARY_PATH=/opt/conda/envs/env_isaacsim/lib` (sqlite/ICU need conda libstdc++); `train_vla.sh` / `run_v*.sh` set it. |
| Isaac Sim 6.2.0 standalone | `/root/isaacsim` (archive in `/root/Downloads`) | installed and warmed up; **unused** by this project |
| HF models | `~/.cache/huggingface` | `lerobot/smolvla_base`, `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, `Qwen/Qwen2.5-VL-3B-Instruct` (~7.5 GB). Cache also holds other users' models (~50 GB). |
| Disk | `/` had ~23 GB free | watch it before big downloads |

## 5. Not in git (regenerate if lost)
| Path | Size | How to regenerate |
|---|---|---|
| `data/raw/run{0,1}/ep_*.npz` | 493 MB | `python scripts/collect_demos.py --episodes 200 --seed 101 --out data/raw/run1` (and seed 100 -> run0, 150 eps), ~8 s/episode |
| `data/lerobot/roarm_pick` | 217 MB | `../../.venv-models/bin/python tools/to_lerobot.py --raw data/raw --out data/lerobot/roarm_pick` (~15 min, set `LD_LIBRARY_PATH` as above) |
| `outputs/` | — | training output (empty: the run was stopped before its first checkpoint) |

## 6. Code map (all under `src/roarm/` unless noted)
- `kinematics.py`: FK from the URDF constants (verified to match the sim); `ik_grasp()` (scipy least-squares,
  elbow-up); claw model (`GRASP_Y`, `grasp_offset()` for cube yaw); wrist-camera intrinsics and pose
  (`CAM_IN_LINK3`, `camera_pose()`, `unproject()`); `survey_pose()`.
- `scene.py`: table, lights, 3 cubes (3.5 cm, red/green/blue), tray at (-0.02, 0.24), robot reference, wrist
  camera prim under link3, `sample_cubes()`, `add_look_at_camera()`.
- `perception.py`: colour masks -> 3D top face -> centre + yaw (`square_yaw`).
- `sim_env.py`: `RoArmSim`, the shared env: 15 Hz control (8 physics substeps, only the last renders),
  `observe()` (256x256 scene + wrist crops + joint state), `reset()` (random layout and lighting), `capture_rgbd()`
  (full-res synchronous wrist RGB-D, `hires_wrist=True`).
- `expert.py`: scripted teacher (generator of joint targets; privileged ground-truth cube pose).
- `vla_server.py`: SmolVLA HTTP server (:8766, `/reset`, `/act`). `vlm_server.py`: Qwen2.5-VL HTTP server
  (:8767, `/ground`).
- `scripts/`: `run_sim.py` (stage-2 demo), `collect_demos.py`, `run_vla.py`, `run_vlm.py`.
- `tools/`: `import_urdf.py` (re-import; also fixes the physics variant and colliders), `check_fk.py`,
  `check_camera.py`, `to_lerobot.py`.
- Launchers: `run.sh`, `run_vla.sh`, `run_vlm.sh`, `train_vla.sh`.

## 7. Hard-won gotchas (do not re-learn these)
- **URDF converter**: leaves the USD `Physics` variant unselected (no physics, Articulation init fails with
  `IsValidPathString(NoneType)`) and writes convex-hull colliders (the hull fills the claw gap). `import_urdf.py` fixes
  both. Waveshare's URDF has `effort="0" velocity="0"`; the local copy uses 3.0.
- **Claw is asymmetric**: fixed jaw on link3 (inner face at TCP y = -0.010), the moving jaw opens towards +y.
  Grasp with the cube centred beside the fixed jaw (`grasp_offset`), not on the tool axis.
- **The 4-DOF arm cannot rotate its wrist**: the jaws always close across the arm's vertical plane. Cube yaw relative
  to the arm changes the needed sideways offset.
- **Depth edge pixels** of a mask can belong to the arm next to the object: erode the mask and reject impossible
  heights before taking the top face.
- **Occlusion by the claw** biases the 3D centre: the VLM demo does a "second look" (`refine()`) aimed at the object.
- **Qwen2.5-VL-3B hallucinates boxes** when the object is not visible (it boxed the claw on an empty table). The
  depth check (points above the table) filters most of these; consider adding a "not visible" answer to the prompt.
- **Physics-only stepping**: `SimulationManager.step(steps=N)` (no `update_fabric=True`: fabric is not enabled) plus one
  `app_utils.update_app(1)` gives an 8x speed-up for data collection.
- **Starting several Isaac processes at once** sometimes hangs one at "Simulation App Starting" (seen with
  3 concurrent starts on a busy GPU). Stagger the starts or run at most 2.
- `rep.create.camera(position, look_at)` put the overview camera in the wrong place; use
  `scene.add_look_at_camera()`.
- Articulation API: `set_solver_iteration_counts` fails (no PhysxArticulationAPI on the asset); skip it.
- LeRobot 0.7 CLI: `--trackio.enable=false` (not `--wandb.enable`); `--accelerator.mixed_precision=bf16` was
  *slower* (2.5 vs 2.0 s/step) here; torchcodec cannot decode, so LeRobot falls back to pyav (fine).
- Training is partly CPU-bound (GPU utilisation bursts 0-100%), and other users' CPU-heavy jobs slow it. A possible
  speed-up to try: `--accelerator.compile.enabled=true`.
- `push_stage.sh` refuses files > 50 MB; keep GIFs small (the scripts downsample them).
- A GitHub push failed once with a transient SSH error; a plain `git push origin HEAD` retry worked.

## 8. Known weaknesses / ideas
- Stage-2 colour pipeline: 12/15. Misses are grasp failures when cubes are close together (the open jaw hits a
  neighbour) and a dropped cube outside the tray. Not fixed, because the VLA expert uses ground truth instead.
- The VLA is trained on one task family (pick colour X -> tray). Stacking and other instructions only exist in the VLM
  demo.
- The wrist view is half-occupied by the claw; the scene camera (`camera1`) gives the VLA the global view.
- Joint conventions match the real arm's URDF, so policies could transfer later if hardware appears (sim-to-real not
  addressed).
