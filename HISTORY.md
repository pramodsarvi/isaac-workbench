# HISTORY

Running log of decisions and the current process for the workbench. Newest entries first within each section.
Rule: when you make a decision, finish a stage, or change direction, add a dated entry here (what, why) and update
"Current process". Per-project status and gotchas stay in each project's `HANDOFF.md`; this file is the *why* and the timeline.

## Current process (as of 2026-12-02)

**Active project: `roarm_m2s_pick`** (RoArm-M2-S arm, camera on the arm, Isaac Sim 6.1, simulation only).

| Track | State | How to continue |
|---|---|---|
| Language control with an open model (Qwen2.5-VL-3B, not trained by us) + scripted grasping | Working. Interactive web UI on :8780 | `cd roarm_m2s_pick && ./run_vlm.sh --headless --interactive` |
| Learned policy: SmolVLA fine-tune on 278 demos (31,145 frames) | Training in the background; **no checkpoint evaluated yet** | `./train_headless.sh status`; first checkpoint at step 500; then `tools/export_policy.sh last` and `./run_vla.sh --headless --episodes 20 --record` |
| `navbot_en01` | Parked. Model builds from CAD and the linkage check passes; Isaac Sim URDF import returns no bodies | Fix `scripts/import_urdf.py` link-name assumptions, see its HANDOFF.md |

Next steps, in order:
1. Evaluate the step-500 checkpoint closed-loop on unseen layouts and record a real success rate here.
2. If low: more steps, fewer actions per chunk (`--n-action-steps`), more varied demos, or try pi0.5 (decision pending).
3. Add rigid props the VLM can name (a ball, a bottle-like block) and relative placement ("next to", "left of").
4. Decide where trained weights live (Hugging Face Hub vs Git LFS); nothing is uploaded yet.

## Decisions (with reasons)

- **2026-12-02 Work on `roarm_m2s_pick` before `navbot_en01`.** The user asked for the arm to work end to end with a trained VLA. navbot was started first (newest handoff) and parked after its URDF import failed.
- **2026-12-02 Keep the Isaac conda env clean.** The roarm handoff says never pip-install into `env_isaacsim`; the CAD tool (`cadquery-ocp`) went into a separate `.venv-cad`, model work stays in `.venv-models`.
- **2026-12-02 Use open-weight models only, locally.** Qwen2.5-VL-3B for language grounding, SmolVLA (450M) for the learned policy. Alternatives considered and not chosen yet: pi0/pi0.5, GR00T N1.5, ACT/Diffusion Policy, OpenVLA (see the write-up). Reason for SmolVLA first: already integrated and cheapest to fine-tune.
- **2026-12-02 Two control paths, kept separate.** The learned VLA only knows "pick colour X -> tray" (its training data). Free-form language ("stack", "outside the tray") goes through the VLM + scripted controller path. A "pick up the sock" request needs rigid props in the scene first; the claw cannot grasp deformable objects in PhysX.
- **2026-12-02 One instruction = one pick-and-place; compound instructions are decomposed first.** Root cause of "can't stack three cubes" was missing decomposition, not model or arm limits (IK reaches four cubes high at 0 mm error). `decompose()` in `run_vlm.py` splits "stack the three cubes" and "then"-chains.
- **2026-12-02 Verify VLM boxes by pixels, not only by label.** Qwen2.5-VL-3B labels the wrong cube as the requested colour when the target is hidden. Each pick box must contain the colour named in the instruction, otherwise the next survey view is tried.
- **2026-12-02 Survey view of the tray added.** The three table views never looked at the tray (about 1.6 rad around the base), so cubes sitting in it were invisible.
- **2026-12-02 "Outside the tray" = free reachable table spot.** Previously any place label containing "tray" meant "in the tray".
- **2026-12-02 Stop demo collection at 278 episodes** (150 + 128 of the 350 planned). Collection was GPU-render-bound (about 60 GB VRAM for two collectors); more parallel collectors would not help.
- **2026-12-02 Training settings:** batch 64, 4000 steps, checkpoints every 500, 12 loader workers, decoder threads capped at 2. 32 workers crashed (`dav1d: Cannot allocate memory`); default decoder threads (one per host core, 252) stalled the loader. The cap is a patch applied by `setup.sh --models` to the venv's LeRobot copy.
- **2026-12-02 Idle sim throttled to about 5 fps.** The interactive loop rendered flat out and starved other GPU jobs; the GPU is shared with other people's `orbitvla.train` runs, which we never touch.
- **2026-12-02 Model weights stay out of git.** Checkpoints are about 0.9 GB each, `push_stage.sh` refuses files over 50 MB, Git LFS is not installed. `outputs/` and `roarm_m2s_pick/policies/*/` are git-ignored.
- **2026-12-02 Trained models are plugged in through `policies/active`.** `tools/export_policy.sh` copies a checkpoint to `policies/<run>-<step>/` and links `policies/active`; `run_vla.sh` uses it by default, `CKPT=` overrides.
- **2026-12-02 Git identity is repo-local** (not global), set from the account's email and the GitHub user in the remote, so commits and pushes work on this machine.
- **Earlier (2026-12-01, other machine):** SmolVLA chosen over the VLM-only path as the main direction; 350 demos collected, a training run was stopped at step ~200 with no checkpoint saved (see `roarm_m2s_pick/HANDOFF.md`).

## Timeline

- **2026-12-02** Fresh A100 80 GB machine; rebuilt environments from the repo (`setup.sh --models`), downloaded Qwen2.5-VL-3B, `smolvla_base`, SmolVLM2.
- **2026-12-02** navbot: built URDF/meshes from CAD, fixed numpy >= 2.5 `np.cross` on 2-D vectors in `kinematics.py`, loop-closure check passed (0.002 um); URDF import in Isaac Sim failed, parked.
- **2026-12-02** roarm: stage-2 scripted pipeline re-verified (3/3 cubes). Collected and converted demos (278 eps, 31,145 frames).
- **2026-12-02** roarm: interactive web control added (`run_vlm.py --interactive`, port 8780). First instruction ("put the red cube in the tray") succeeded.
- **2026-12-02** roarm: user-reported failures fixed in sequence: "outside the tray" placement, colour check, tray view, pixel colour check, compound-instruction decomposition. Re-tests: red cube taken out of the tray onto the table; blue taken from the tray and stacked on green (z 0.053 m); green on red then blue on green gave a 3-stack (z 0.052 and 0.087 m).
- **2026-12-02** roarm: SmolVLA training started (loss 1.46 -> about 0.2 by step 260; 5-9 s/step on the shared GPU).
- **2026-12-02** roarm: headless training script (`train_headless.sh`: start/status/resume/stop) and policy export added and tested on short runs; fixed two bugs in the script found by testing (stop killing other workers, resumed runs invisible).
- **2026-12-02** Write-up page published as an artifact (`roarm_m2s_pick/docs/writeup.html`, includes an explain-like-I'm-five section).

## Known limits and open questions

- No closed-loop success rate exists for the learned policy yet.
- Language demo tested on a handful of instructions only; grounding is about 9-14 s per view, so a request takes 10-40 s.
- Not supported: relative placement ("left of the green cube"), instructions like "A and the blue cube on the green cube" (no second verb), objects other than the three cubes.
- `setup.sh` was not re-run on a clean machine; only its syntax and the patch step were checked.
- Open: upload weights to the Hugging Face Hub or use Git LFS (needs the user's decision and a token the user enters themselves).
