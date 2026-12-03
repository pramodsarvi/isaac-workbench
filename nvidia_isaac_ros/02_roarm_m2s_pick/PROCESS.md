# How 02_roarm_m2s_pick works

A Waveshare RoArm-M2-S (4 joints: base, shoulder, elbow, claw) with a camera on its forearm picks up coloured cubes
and places them where a typed instruction says. There are two ways from the sentence to the motors.

```
"put the red cube in the tray"
   │
   ├─ Route A (working): rules split the sentence → arm looks around → Qwen2.5-VL draws boxes → depth gives 3D position
   │                     → inverse kinematics + scripted grasp → joint targets
   │
   └─ Route B (not trained yet): images + joint angles + sentence → SmolVLA → joint targets
                                                                         ▲
                       scripted expert in sim → 278 demos → fine-tune ───┘
```
Both end the same way: 4 joint targets sent to the simulated motors 15 times a second.

## 1. Robot and scene
- The arm comes from Waveshare's own URDF (`assets/robots/roarm_m2s/`, see `SOURCE.md`), converted to USD with
  `tools/import_urdf.py`. `tools/check_fk.py` confirms the numpy forward kinematics match the simulator exactly.
- `src/roarm/scene.py` builds a table, three cubes (red, green, blue), a tray and the wrist camera.
- `src/roarm/variants.py` switches between RoArm-M2-S and **RoArm-M2-Pro** (`ROARM_VARIANT`, default `m2pro`). Both
  have the same geometry (checked against Waveshare's firmware); the Pro is heavier and has metal servos.

## 2. Route A: vision-language model + classic robotics (`./run_vlm.sh`)
1. **Split the instruction** (`scripts/run_vlm.py`): rules turn "A then B" into two steps, "stack the three cubes" into
   green-on-red then blue-on-green, and words like "on the table" switch the target from the tray to a free spot.
2. **Look:** the arm moves through up to four survey poses and grabs RGB + depth from the wrist camera.
3. **Ground:** the image and a fixed prompt go to **Qwen2.5-VL-3B** (open weights, not trained by us) in
   `src/roarm/vlm_server.py`. It answers in JSON: the object to pick and where to put it, each with a pixel box.
4. **Check:** the label must name the requested colour and the pixels in the box must be that colour; otherwise try
   the next view.
5. **Locate in 3D:** depth pixels inside the box are back-projected with the camera's known pose; the cube's top face
   gives its centre and rotation. A second, closer look refines it.
6. **Move:** inverse kinematics + a scripted grasp (open, descend, close, lift, carry, release, home).

Works: colours, "then" chains, stacking, picking from the tray, "on the table". Doesn't: relative places ("left of"),
objects other than the cubes. An interactive web page (port 8780) lets you type instructions live.

## 3. Route B: a vision-language-action model
1. **Demonstrations** (`scripts/collect_demos.py`): a scripted expert that knows the true cube poses does the task
   with randomised layouts and lighting; only successes are kept. Each frame stores the scene image, wrist image,
   joint angles, the expert's joint target and the instruction.
2. **Dataset:** `tools/to_lerobot.py` converts them to LeRobot format (278 episodes, 31,145 frames).
3. **Fine-tune:** `./train_headless.sh start` fine-tunes **SmolVLA** (`lerobot/smolvla_base`, 450M) in the
   background, with resume and status commands.
4. **Run:** `./run_vla.sh --episodes 20` starts the policy server and lets the model drive the arm closed-loop,
   scoring whether the named cube ends up in the tray.

## 4. Objects task: pick it up by name (code ready, not run)
The same Route B, with a harder dataset. 15 objects are used: 8 real household scans from the YCB set and 7 simple
shapes. A scene holds 3-5 of them, usually including a look-alike of the target, and the instruction comes in many
wordings ("put the marker in the tray"). A scripted expert records about 2000 demonstrations using parallel
collectors (`scripts/collect_many.sh`), and SmolVLA is fine-tuned on them. Evaluation runs on three splits: new
scenes, new wordings, and targets never trained on. It reports how often the wrong object ends up in the tray.

## Status
| Step | State |
|---|---|
| Import, kinematics, scripted pick-and-place | done (12/15 cubes over 5 seeds) |
| Route A language demo | done (3/3 instructions on seed 7) |
| Demos for Route B | done (data local, not in git) |
| SmolVLA fine-tune | **not done**: stopped at step ~300, no checkpoint saved |
| Closed-loop VLA success rate | not measured |
| Objects task (by name) | code + assets + CPU tests; not run in Isaac Sim |

## Next
Re-run the fine-tune to completion, evaluate on unseen seeds, then decide whether to continue here or in
`07_so101_vla`, which repeats Route B on the SO-101 with three models.

Files: `src/roarm/`, `scripts/{run_sim,run_vlm,collect_demos,run_vla}.py`, `tools/`, `README.md`, `HANDOFF.md`.
Explainer page: "From sentence to arm motion" (claude.ai artifact).
