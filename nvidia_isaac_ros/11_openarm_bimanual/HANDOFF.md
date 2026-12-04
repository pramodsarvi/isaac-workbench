# HANDOFF: openarm_bimanual

State on 2026-12-03. Read `HISTORY.md` (decisions, timeline) and `README.md` too. Update this before you stop.

## Where it stands
| Stage | Status | Evidence |
|---|---|---|
| Assets | done: URDF + meshes (11 MB) bundled, to be committed (nothing committed yet), pinned 8e9e367 | `assets/robots/openarm/SOURCE.md` |
| Kinematics, contract, tasks, expert | done, CPU-tested | `python -m pytest tests` 40/40 (~3 min; 20 of them the VLA pipeline); IK 80/80; plan rates in HISTORY |
| 1. USD import | written, **not run** | `tools/import_urdf.py` |
| Scene + run_sim | written, **not run** | `src/openarm_bimanual/scene.py`, `scripts/run_sim.py` |
| 2-3 | scripted tasks in Isaac: not started | README stages |
| 4-5 VLA pipeline | written 2026-12-04, **all unrun** (sim_env, collect_demos, to_lerobot, train.sh, policy_server, evaluate, eval.sh) | CPU tests 40/40 with fake sim and fake policy only |

## Run it
```bash
source ../../env.sh
python tools/import_urdf.py                      # prints IMPORTED: .../usd/<name>/<name>.usda
./run.sh --task handover --episodes 3            # GUI
./run.sh --task lift --episodes 3 --headless
python -m pytest tests                           # on the Mac: /opt/homebrew/bin/python3.14 -m pytest tests
```

## Next steps, in order (GPU box)
1. `python tools/import_urdf.py`. Check that the left-arm meshes with `scale="1 -1 1"` (mirrored) look right and
   not inside-out, that the `.dae` visuals loaded with their materials, that `finger_joint2` is a mimic (or a plain
   DOF; run_sim drives it either way), and that the `ros2_control` blocks were ignored without errors. Find the
   articulation root under `/World/openarm`; if `Articulation(S.ROBOT)` fails, point it at the root prim.
2. FK check (to write, as in 07 `tools/check_fk.py`): set random joint vectors, compare the PhysX
   `openarm_<side>_ee_base_link` pose with `K.arm(side).fk(q, tcp=False)`. Expect < 2 mm.
   Unverified API names in run_sim.py (07 used most of them, but not these): `Articulation.dof_names`,
   `app_utils.stop` (guarded with hasattr), and `RigidPrim` on the tote (an Xform with the rigid body API and
   child colliders). `scene.find_link` raises KeyError if the importer drops the empty camera-frame links (they have
   no geometry): then attach the cameras to the parent links with the URDF offset.
3. Cameras: render head + both wrist cameras to PNG. Fix the `scene.add_frame_camera` flip or `CAMERA_OPTICS` if
   they are wrong.
4. `./run.sh --task handover` and `--task lift`. If grasps miss, tune in this order: drive gains/effort (sag and
   squeeze), `expert.G_OPEN` (approach opening), the tab grip height (`Lift.grip_point`, 3 cm above the rim),
   friction in `scene._grip_material`.
5. Expert in the loop: `./run.sh --policy expert --task handover --headless --episodes 20` (uses `sim_env.OpenArmSim`,
   unrun: rebuild-per-episode is slow, and its Isaac API names are unverified). Handover success there uses "a hand counts
   as holding if its opening < 0.3" (`sim_env.OPEN_HOLD`), an approximation.
6. VLA pipeline (see 'VLA pipeline' below), then push after each stage: `../../tools/push_stage.sh . "11_openarm_bimanual: ..."`.

## VLA pipeline (written, unrun; run on the GPU box once steps 1-5 above work)
```bash
../07_so101_vla/tools/setup_vla_venv.sh                       # shared ../../.venv-vla (LeRobot 0.7.0)
./run.sh scripts/collect_demos.py --task handover --episodes 150 --seed 0 --out data/raw/run0   # resumable; same for --task lift
LD_LIBRARY_PATH=$CONDA_PREFIX/lib ../../.venv-vla/bin/python tools/to_lerobot.py --raw data/raw --out data/lerobot/openarm_bimanual
./train.sh start          # status | stop | resume; STEPS=8000 default
./run.sh --policy expert --task handover --headless          # baseline -> logs/eval_expert_handover_seen.json
CKPT=outputs/smolvla_openarm/checkpoints/last/pretrained_model TASK=handover ./eval.sh [--split unseen_colors]
```
Unverified, check in this order: (1) `OpenArmSim` Isaac API names and render-product/annotator use; (2) that cameras render
non-black frames after `reset` (the settle loop warms the renderer); (3) whether `lerobot-train --policy.path=lerobot/smolvla_base`
accepts a 16-D state/action dataset or needs the config's input/output feature shapes overridden (SmolVLA pads to its max dims,
but this was not tried; 02 and 07 trained with 4-6 D); (4) GPU batch size (`train.sh` estimate is 02's single-/two-camera number);
(5) `predict_action` import path and `robot_type`; (6) one instruction phrasing per task, so there is no unseen-phrasing split yet;
(7) the SmolVLA action chunk (50) at 30 Hz versus the 4-6 s grasp phases: tune `--n-action-steps` on the server.

## Gotchas (do not re-learn)
- Top-down pinches are almost never reachable (joint6 is +-45 deg). Use `expert.pinch_pose` with a ~30 deg pitch.
- Left and right joint signs are mirrored: `right_q = K.mirror_signs() * left_q`. The finger joints have opposite
  ranges (left 0..+0.785, right -0.785..0), and 0 = closed on both, so always go through
  `contract.gripper_to_joint`.
- `kinematics.ik` seeds matter: a Cartesian line must pull toward its own start configuration in the null space
  (`line()` does this), or it hops branches and fails outboard headings.
- The ZED Mini mesh is not in the openarm repo (external `zed_description`), so `fetch_assets.sh` puts a box there.
- System `python3` on the Mac has no numpy; use Homebrew `python3.14`.
- Gripper geometry is tight at a 30 deg pitch: the finger reaches ~4 cm below the TCP and the housing hangs 2.7 cm
  behind it. tests/test_expert.py checks the real collision-mesh vertices against the table and tote, so re-run it
  after changing any grip height, tab or object size.
- The expert plan is slow-ish (handover ~7 s, lift ~5 s on CPU), so precompute plans before stepping the sim if that matters.
