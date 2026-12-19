# HISTORY: roarm_m2s_pick

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands: `HANDOFF.md`.
Workbench-wide decisions: [../HISTORY.md](../HISTORY.md).

## Current process (as of 2026-12-19: expert baseline done; resume at conversion, see Timeline)

**New: the objects task** (pick things by name). Code, assets and CPU tests are done, but nothing has run in Isaac Sim
yet. Order on the GPU box:
1. Run the expert upper bound (`python scripts/run_vla.py --objects --expert --headless --episodes 50`) and drop or
   tune any object it fails on.
2. `scripts/collect_many.sh 2 1000`, then `to_lerobot.py --glob 'obj_*'`.
3. `DATASET=roarm_objects ./train_headless.sh start`.
4. Evaluate all three splits.

The cube-task notes below still apply.

### Earlier (2026-12-02)

**All GPU processes from this session were stopped at the user's request** (training at step ~300/4000, loss 0.18, **no checkpoint saved, so that run is lost**; interactive sim and Qwen server also stopped). To continue: `./train_headless.sh start` (fresh run; needs a fresh `outputs/smolvla_roarm`, which does not exist now), `./run_vlm.sh --headless --interactive` for the language demo.

RoArm-M2-S arm with a camera on it, Isaac Sim 6.1, simulation only.

| Track | State | How to continue |
|---|---|---|
| Language control with an open model (Qwen2.5-VL-3B, not trained by us) + scripted grasping | Working. Interactive web UI on :8780 | `cd roarm_m2s_pick && ./run_vlm.sh --headless --interactive` |
| Learned policy: SmolVLA fine-tune on 278 demos (31,145 frames) | Training in the background; **no checkpoint evaluated yet** | `./train_headless.sh status`; first checkpoint at step 500; then `tools/export_policy.sh last` and `./run_vla.sh --headless --episodes 20 --record` |

Next steps, in order:
1. Evaluate the step-500 checkpoint closed-loop on unseen layouts and record a real success rate here.
2. If low: more steps, fewer actions per chunk (`--n-action-steps`), more varied demos, or try pi0.5 (decision pending).
3. Add rigid props the VLM can name (a ball, a bottle-like block) and relative placement ("next to", "left of").
4. Decide where trained weights live (Hugging Face Hub vs Git LFS); nothing is uploaded yet.

## Decisions (with reasons)

- **2026-12-03 Objects task: pick by name, bigger dataset (user request: "train on a bigger dataset, identify objects,
  pick them up by name").** The user chose the RoArm (not the SO-101) and real household meshes.
  - **Objects.** YCB scans (CC BY 4.0), converted to plain USD by `tools/fetch_objects.py` and committed (12 MB). Only
    objects at most 5.5 cm across the claw were kept: banana, strawberry, lemon, plum, marker, golf ball, foam brick and
    dice. Racquetball, cup and padlock were measured and dropped. Seven procedural shapes were added (four cubes, an
    orange ball, two cans), giving 15 objects.
  - **Grasping.** The claw has no wrist, so long objects are spawned pointing away from the base. Width is measured
    on the ±2 cm slice between the fingers, so a curved banana counts as its 4 cm cross-section, not its 7.3 cm hull.
    The target's pose is rejected if it does not fit the real claw axis; the arm plane is 3 cm off the base axis.
  - **Name grounding.** 3-5 objects per scene, with a distractor from the target's confusion group 70% of the time, and
    8 instruction phrasings with aliases.
  - **Evaluation.** Three splits: seen, unseen phrasing (3 eval-only wordings) and unseen object (plum and dice are
    only distractors in training). The wrong-object rate is reported as the "did it read the name" metric.
    `to_lerobot.py` refuses held-out targets, eval phrasings and seeds of 1000 or more.
  - **Scale.** `scripts/collect_many.sh` runs parallel collectors with resume. The planned dataset is about 2000
    episodes, roughly 7x the cube set.
  - **Not done.** Nothing has run in Isaac Sim (written on the Mac). The VLM route (Qwen) still only handles cubes.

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
- **2026-12-01 (earlier machine): stages 1-3b done** (URDF import `a0cdbba`, scripted pick-and-place 12/15 cubes `aaabcf1`, Qwen2.5-VL demo 3/3 `d1a9d31`, 350 demos). **Decision:** SmolVLA chosen over the VLM-only path as the main direction; 350 demos collected, a training run was stopped at step ~200 with no checkpoint saved (see `roarm_m2s_pick/HANDOFF.md`).

## Timeline

- **2026-12-19** Objects task run in Isaac Sim headless on the new machine (RTX PRO 4500 Blackwell, 32 GB; not the A100 80 GB of earlier notes).
  Expert upper bound on the seen split: 49/50 = 98% (95% CI 90-100%), wrong-object 0%, only miss a foam brick (3/4); `logs/eval_expert_seen.json`.
  Collected 303 expert demos (`data/raw/obj_w0..2`, git-ignored, ~97-98% success). Three collectors gave no speedup over one: collection is
  render-bound and the processes time-slice the GPU (GPU 21%, 6 GB, ~4 CPU cores per worker), so extra workers do not help.
  `.venv-models` built (lerobot 0.7.0, transformers 5.22.2). LeRobot conversion was started and **stopped by the user part-way**; `data/lerobot/roarm_pick`
  is incomplete and must be redone. **No SmolVLA training has run and no weights exist on this machine.** Unseen-phrasing and unseen-object splits not run.

### 2026-12-03: target hardware is the RoArm-M2-Pro; same model, variant switch added
The user plans to buy the **RoArm-M2-Pro**. Waveshare has no Pro-specific URDF; its one firmware for M2-S and M2-Pro uses
link lengths that match our URDF (table in `assets/robots/roarm_m2s/SOURCE.md`), so **no re-import and no new demos**.
Added `src/roarm/variants.py` (`ROARM_VARIANT`, default `m2pro`): masses x1.057 (873/826 g), same gains/efforts (ST3235
torque unpublished). Used by `sim_env.py` and `run_sim.py`. Not yet run in Isaac Sim (written on the Mac).

- **2026-12-02** Fresh A100 80 GB machine; rebuilt environments from the repo (`setup.sh --models`), downloaded Qwen2.5-VL-3B, `smolvla_base`, SmolVLM2.
- **2026-12-02** roarm: stage-2 scripted pipeline re-verified (3/3 cubes). Collected and converted demos (278 eps, 31,145 frames).
- **2026-12-02** roarm: interactive web control added (`run_vlm.py --interactive`, port 8780). First instruction ("put the red cube in the tray") succeeded.
- **2026-12-02** roarm: user-reported failures fixed in sequence: "outside the tray" placement, colour check, tray view, pixel colour check, compound-instruction decomposition. Re-tests: red cube taken out of the tray onto the table; blue taken from the tray and stacked on green (z 0.053 m); green on red then blue on green gave a 3-stack (z 0.052 and 0.087 m).
- **2026-12-02** roarm: SmolVLA training started (loss 1.46 -> about 0.2 by step 260; 5-9 s/step on the shared GPU).
- **2026-12-02** roarm: headless training script (`train_headless.sh`: start/status/resume/stop) and policy export added and tested on short runs; fixed two bugs in the script found by testing (stop killing other workers, resumed runs invisible).
- **2026-12-02** Write-up page published as an artifact (`roarm_m2s_pick/docs/writeup.html`, includes an explain-like-I'm-five section).

- **2026-12-02** All session GPU processes stopped on request; training run lost (no checkpoint yet at step ~300).

## Known limits and open questions

- No closed-loop success rate exists for the learned policy yet.
- Language demo tested on a handful of instructions only; grounding is about 9-14 s per view, so a request takes 10-40 s.
- Not supported: relative placement ("left of the green cube"), instructions like "A and the blue cube on the green cube" (no second verb), objects other than the three cubes.
- `setup.sh` was not re-run on a clean machine; only its syntax and the patch step were checked.
- Open: upload weights to the Hugging Face Hub or use Git LFS (needs the user's decision and a token the user enters themselves).
