# HANDOFF: openarm_bimanual

State on 2026-12-03. Read `HISTORY.md` (decisions, timeline) and `README.md` too. Update this before you stop.

## Where it stands
| Stage | Status | Evidence |
|---|---|---|
| Assets | done: URDF + meshes (11 MB) bundled, to be committed (nothing committed yet), pinned 8e9e367 | `assets/robots/openarm/SOURCE.md` |
| Kinematics, contract, tasks, expert | done, CPU-tested | `python -m pytest tests` 20/20 (~2 min); IK 80/80; plan rates in HISTORY |
| 1. USD import | written, **not run** | `tools/import_urdf.py` |
| Scene + run_sim | written, **not run** | `src/openarm_bimanual/scene.py`, `scripts/run_sim.py` |
| 2-5 | not started (no sim_env / collect_demos / to_lerobot yet) | README stages |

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
5. Then stage 4: sim_env (build once, reset object poses), collect_demos (seeds < 1000, successes only),
   to_lerobot (16-D), more instruction phrasings. Copy 07's files and adapt them to the 16-D contract.
6. Push after each stage: `../../tools/push_stage.sh . "11_openarm_bimanual: ..."`.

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
