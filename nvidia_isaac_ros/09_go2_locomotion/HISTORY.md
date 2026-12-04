# HISTORY: go2_locomotion

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands: `HANDOFF.md`.
Workbench-wide decisions: [../../HISTORY.md](../../HISTORY.md).

## Current process
- VLA layer (2026-12-04): written + CPU-tested on a mock body; next on the GPU box after the walking policy exists: `docs/VLA.md` run-book (expert baseline in Isaac -> demos -> train -> eval).
- Stage 1 (import + stand) is written and CPU-tested on the Mac (no GPU, no Isaac Sim). Nothing has been run in Isaac Sim.
- Training stack (stages 2-4) is written on top of `common/locorl` and wired into `common/run_training.sh go2`; unrun.
- Next, on the GPU box, in order: `tools/fetch_assets.sh` -> `python scripts/import_urdf.py` -> `./run.sh --headless`
  (expect STAND OK) -> `./setup_lab.sh` -> `../common/run_training.sh go2 --quick` -> full run. See `HANDOFF.md`.

## Decisions
- **2026-12-04 Language-commanded layer: VLA outputs velocity commands only, behind an always-on governor.** SmolVLA (LeRobot)
  predicts `(vx, vy, wz)` at 10 Hz; the frozen RL policy walks. Reason: keeps balance/contacts in the trained policy and
  makes the VLA's authority a 3-number command that can be clamped exactly. Rejected: VLA outputting joint targets (needs
  50 Hz inference, no safety handle); a `--no-safety` flag (none exists, on purpose).
- **2026-12-04 VLA observation = synthetic top-down render, not a camera.** Go2 has no camera in the scene; colour grounding of
  the sentence is testable without one. Costs: dataset is tied to the virtual arena; a real egocentric camera is future work.
- **2026-12-04 VLA command limits strictly inside the RL training range** (vx -0.4..0.8, vy +-0.3, wz +-0.8 vs 1.0/0.5/1.0) and the
  same 0.1 m/s deadband as training; asserted against `TaskCfg` in a (torch-gated) test.
- **2026-12-04 Generic VLA modules copied, not shared.** `protocol/runner/dataset/render.py` are identical in 09 and 10. No
  `common/vla_cmd` existed when started; a sibling WIP `common/vla_cmd` appeared mid-task and was not reused (normalised 3-D command,
  camera-based, no governor; still changing). Consolidate later if wanted; the governor stays per-project.
- **2026-12-04 Honest framing:** a scripted expert already solves the task, so the VLA's best case is to match it; the project
  measures that gap (expert vs VLA, same seeds), it does not claim the VLA is better.
- **2026-12-03 Robot model from unitree_ros `robots/go2_description` @ de7f712 (BSD-3).** Open license, real joint names and
  inertias, already-expanded URDF. Rejected: Isaac Lab's Nucleus Go2 USD (Nucleus dependency, workbench rule: bundle assets).
- **2026-12-03 Commit the URDF, fetch the meshes.** The `dae/` meshes are 25.3 MB (7 files), right at the ~25 MB bundle limit;
  repo size wins, so `tools/fetch_assets.sh` pins the SHA and checks sha256. The 27 KB URDF is committed so the CPU tests
  (joint table vs URDF) run without network. `meshes/` (identical duplicate of `dae/`), `xacro/`, ROS 1 launch/config dropped.
- **2026-12-03 URDF edits: relative mesh paths, one material per visual.** The importer cannot resolve `package://`; the base
  visual had five Chinese-named materials (invalid URDF, risky USD prim names). Kinematics/inertia/collisions untouched.
- **2026-12-03 Standing pose and gains from Unitree legged_gym / Isaac Lab.** hip +-0.1, thigh 0.8/1.0, calf -1.5 rad
  (both sources agree); kp 25 / kd 0.5 (Isaac Lab's Go2 actuator; legged_gym uses 20) as a PhysX implicit PD, effort caps from
  the URDF (23.7 / 45.43 N*m), action scale 0.25. Known-good values for this robot in PhysX; no reason to re-tune first.
- **2026-12-03 DirectRLEnv on common/locorl, not Isaac Lab's manager-based Go2 task + rsl_rl.** Same trainer, flags,
  checkpoint/resume, preflight fallback chain and export as 03/04/05, so one pipeline script runs every robot and fixes in
  locorl help all of them. Rewards/commands copied from Isaac Lab's Go2 rough config so results stay comparable.
- **2026-12-03 lab_env.py follows 04's `lab_env_v3.py` (the env that actually trained), with a pre-v3 fallback.** 04's
  `lab_env.py`/`train.py` (pre-v3 API) never ran; `lab_env_v3.py` trained on Isaac Lab v3 / Isaac Sim 6.2. So: scene-cfg
  style (terrain/robot/contact/light in `Go2SceneCfg`), `.torch` data, `*_to_sim_index` writes, xyzw quaternions,
  `joint_effort_limit`, `PhysxCfg` - each guarded so the pre-v3 API (workbench pin: Isaac Sim 6.1) also works.
  train/play/preflight add `--headless` only if AppLauncher did not (v3 dropped the flag; run_training.sh passes it).
- **2026-12-03 Stand gate via `logs/stand_check.json`, not the exit code** (Kit shutdown can swallow `sys.exit`; microduck precedent).
- **2026-12-03 `--no-contacts` falls are tilt-only on terrain.** A base-height test against the tile origin (platform top)
  would kill robots walking down slopes/stairs; it is applied on the flat plane only.
- **2026-12-03 Pure modules for CPU tests.** `robot.py` (stdlib only) and `task.py` (torch only); `lab_env.py` is a thin adapter.
- **2026-12-03 Blind policy (no height scan), moderate terrain.** Keeps obs at 48 (deployable without a depth sensor) and
  reuses locorl's generator; terrain capped at 5 cm noise, 0.3 slope, 12 cm stairs (Isaac Lab's rough set goes to 23 cm
  stairs, which needs a height scan). Revisit with a height scan if stage 3 plateaus.
- **2026-12-03 Path-length curriculum.** Commands include yaw and are resampled mid-episode, so locorl's
  `curriculum_moves_path` is fed the walked path vs the integral of |commanded speed|.
- **2026-12-03 Orientation weight -0.5 (Isaac Lab: 0 rough, -2.5 flat).** Some level-body pressure without punishing slopes.
- **2026-12-03 Thigh undesired-contact term kept (-1.0)** although Isaac Lab's Go2 config disables it: cheap, discourages
  kneeling on stairs. Drop it if it slows early learning.

## Timeline
- **2026-12-04** VLA layer written (`src/go2_locomotion/vla/`, `scripts/{collect_vla_demos,evaluate_vla,run_vla}.py`,
  `tools/to_lerobot.py`, `train_vla.sh`, `docs/VLA.md`, 2 test files). CPU tests only, mock body; Isaac, LeRobot, training unrun.
- **2026-12-03** Stage 1 written: assets (URDF committed, meshes fetched + verified), `import_urdf.py`, `run_sim.py` stand check,
  `robot.py`/`task.py`/`lab_env.py`, `train.py`/`play.py`/`train.sh`/`setup_lab.sh`, go2 target in `common/run_training.sh`
  and `common/preflight.py`, CPU tests (19 pass with torch; 8 pass + 2 files skipped without). Same day: env ported to the v3 pattern after reading
  04's `lab_env_v3.py`; stand gate via JSON; `--no-contacts` height test flat-only. Not run in Isaac Sim.

## Known limits and open questions
- Never run in Isaac Sim / Isaac Lab: importer link nesting (contact-sensor regex), `robot_type="Quadruped"` value,
  `ContactSensorData.last_air_time` / `net_forces_w_history` names in this Isaac Lab version are unverified.
- Observation uses base linear velocity (privileged on the real robot).
- Armature 0.01 kg*m^2 is an estimate (URDF has none).
- Training times in README are estimates from published Isaac Lab throughput, not measured; likely optimistic: fixed joints
  are not merged (~39 bodies incl. rotors/head/calflower vs ~17 in Isaac Lab's Go2 USD).
- Terrain is 8 m tiles x 200 on locorl's fixed 0.05 m height-field grid (~8x navbot's mesh), regenerated at every launch
  (preflight, quick run, full run, each play call): expect slow starts.
- 4096 envs on rough terrain may need a larger PhysX GPU buffer (e.g. `gpu_max_rigid_patch_count`) - not set.
- Isaac Lab reward weights, Go2 gains and legged_gym defaults were written from memory of those configs (no local Isaac Lab
  clone on the Mac); the standing pose is cross-checked against the URDF limits/FK, the rest is unverified.
- `run_sim.py` tilt uses the quaternion as wxyz (isaacsim.core 6.1); if 6.2 returns xyzw the printed tilt is wrong.
