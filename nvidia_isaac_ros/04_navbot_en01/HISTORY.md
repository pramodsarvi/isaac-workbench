# HISTORY: navbot_en01

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands: `HANDOFF.md`.
Workbench-wide decisions: [../HISTORY.md](../HISTORY.md).

## Current process (as of 2026-12-05)
**Roaming demo works in plain Isaac Sim (RTX 6000 Ada box):** `scripts/roam.py` balances with the classical PD law, drives to
waypoints around an arena and avoids box obstacles using 31 PhysX raycasts, changes leg height (45-85 mm), recovers from pushes,
and has GUI keyboard control. Headless 120 s `--test` run: 7/7 goals, 0 falls, min clearance 3.5 cm, 16.1 m, mean |pitch| 6.8 deg.
Isaac Lab is still not installed on this box, so the learned policies in `policies/` are not played here.

Earlier state (2026-12-02):
Stage 2 done on the A100 box: **URDF imports into Isaac Sim, the four-bar loop closes (0.0000 mm attachment mismatch) and the
leg sweep matches the kinematics in PhysX (knee within ~1 deg over the whole hip range).** Not yet done: Isaac Lab is not
installed here (`./setup_lab.sh`), so `lab_env.py` and training are unrun; `run_policy.py` (ROS 2) is unrun.
Next: `./setup_lab.sh`, then `./train.sh`, fixing Isaac Lab API calls in `lab_env.py` (written from memory), see HANDOFF.md.

## Decisions
- **2026-12-05 Obstacle avoidance on top of the classical balance controller, not the learned policy**, because Isaac Lab is not installed on this box and the user asked to see the robot balance, roam and avoid obstacles now. Sensor = horizontal PhysX raycasts (yaw only, so the ground is never seen); planner = pick the free corridor heading closest to the goal (VFH-like), slow near obstacles, turn in place when boxed in. Obstacle geometry is used only for the clearance metric, never by the planner.
- **2026-12-05 Step physics once per controller update in the GUI too** (`world.step(render=False)` + `world.render()` every 4th step). `drive_pd.py`'s GUI path calls `world.step(render=True)`, which runs 4 physics steps per controller update (render dt 1/50, physics 1/200): the robot oscillated +-20 deg and wandered in the GUI while the same command was smooth headless. `drive_pd.py` itself is not fixed yet.
- **2026-12-02 Try a classical PD balance controller before RL** because Isaac Lab is not installed. Training postponed by the user, so this stays experimental.
- **2026-12-02 Select the `Physics` variant = physx in every importer script, and clear the previous generated USD before importing.** The Isaac Sim 6.1 URDF importer leaves it unselected (no physics) and never overwrites (writes `_1`, `_2` dirs), which moved the output path.
- **2026-12-02 `run_sim.py --headless` defaults to 1200 steps** (it looped forever and hung a shell).
- **2026-12-02 Parked in favour of `roarm_m2s_pick`.** The user wanted the arm project working end to end with a trained VLA; navbot had been started first because its handoff said "first things to do on the GPU".
- **2026-12-02 `cadquery-ocp` goes in a separate `.venv-cad`, not the Isaac conda env** (that env must not be pip-modified). The venv got base Python 3.14 + numpy 2.5.5.
- **2026-12-02 Fixed `np.cross` on 2-D vectors** in `kinematics.py` with an explicit `_cross2()`: numpy >= 2.5 rejects 2-D cross products. Verified on the CPU earlier on a Mac with older numpy.
- **Earlier (Mac, no GPU):** model rebuilt from upstream CAD (unlicensed, so `assets/model` and `assets/usd` are git-ignored); four-bar linkage modelled from CAD pivots; PPO core smoke-tested in micro_duck.

## Timeline
- **2026-12-05** New box (RTX 6000 Ada 48 GB, shared). Rebuilt `.venv-cad`, model, USD; sweep matches kinematics again. Turning verified (`drive_pd.py --cmd 0.1 0.8`: circles, upright). New `scripts/roam.py` (balance + waypoints + raycast obstacle avoidance + leg height + pushes + keyboard): headless `--test` 120 s: 7/7 goals, 0 falls, min clearance 3.5 cm; also runs in the GUI. `run.sh` fixed (sourced `../env.sh`, which does not exist; render-device check hard-coded `renderD128`, this box has `renderD135`).
- **2026-12-02** Classical balance controller `scripts/drive_pd.py` written and its 45-set gain search run: positive speed feedback (Kv +0.05..+0.15) holds ~6 deg lean with 0.2-2.5 m drift in 6 s; Kv <= 0 lies tilted and slides. Not yet standing still or driving; Isaac Lab training postponed by the user.
- **2026-12-02** Import fixed and verified: `import_urdf.py` now selects the `Physics` variant (PhysX) and clears its previous output; 9 bodies, 8 joints, loops OK. Output path is `assets/usd/navbot_en01/navbot_en01/navbot_en01.usda` (scripts updated). `./run.sh --headless` sweep: knee within ~1 deg of `kinematics.fk` (e.g. hip -39.2 -> knee 84.1, expected 83.5).
- **2026-12-02** `build_model.py` ran on the A100 box: 74 parts, 0.350 kg, hip limits -41.2..10 deg. `check_model.py`: loop-closure error 0.002 um over the hip range.
- **2026-12-02** First `import_urdf.py` run failed: the importer leaves the USD `Physics` variant unselected, so no rigid bodies were visible (same cause as in roarm and micro_duck).
- **2026-12-02** numpy fix pushed (`b44a83c` range).

## Known limits and open questions
- `lab_env.py` (pre-v3 API, with DR + terrain) still unported; `lab_env_v3.py` is the minimal working version.
- Policy weak backward / tall legs; knee offset ~6.5 deg and 7 deg lean unexplained; nothing tested with noise, pushes or terrain.

- **2026-12-02 Training pipeline finalised (unrun, authored on a Mac without GPU).** Project moved to `nvidia_isaac_ros/`; PPO + loop shared in `nvidia_isaac_ros/common/locorl`; one launcher `common/run_training.sh` (checks, assets, preflight, quick run, resumable full run, eval/export) with failure handling listed in `nvidia_isaac_ros/TRAINING_PLAN.md`. Order chosen by the user: duck first, then navbot.
- **2026-12-02 Sim-to-real features added (unrun).** Domain randomisation (friction, mass, actuator gains, pushes, motor strength, 20 ms action delay, sensor noise) and procedural terrain with a curriculum, shared in `common/locorl/{randomization,terrain}.py`, on by default. Each can be switched off (`--no-dr`, `--no-terrain`) and the launcher drops them automatically if they fail preflight. Reason: user asked for sim-to-real robustness and terrain before any real-robot attempt.

- **2026-12-02 New machine, Isaac Lab v3 port; first policy trained.** H100 box, user `ubuntu`, no conda. Isaac Sim 6.2.0 standalone in `~/isaacsim`; Isaac Lab `main` (v3.1, targets Isaac Sim 6.2) in `~/IsaacLab` with its uv env and the pinned `isaacsim` 6.2.0.0 wheel. Model rebuilt (`.venv-cad`), URDF imported, PhysX leg sweep within ~1 deg of `kinematics.fk` again (6.2).
- **2026-12-02 Decision: train navbot on PhysX, not Newton.** Newton/MuJoCo-Warp loads the USD (loop joints kept out of the articulation) but its knee differed from `kinematics.fk` by up to 36 deg over the same sweep; cause not found. PhysX is the only backend with the loop verified.
- **2026-12-02 Minimal Isaac Lab v3 env** `src/navbot_en01/lab_env_v3.py` (flat ground, no DR/terrain yet) + `scripts/{smoke_v3,train_v3,play_v3}.py`. v3 API changes hit: `joint_effort_limit` replaces `effort_limit_sim`, no `--headless` flag (headless by default), data fields are wrapped (`.torch`), writes are `*_to_sim_index`, quaternions are xyzw, backend chosen with `SimulationCfg(physics=PhysxCfg())`. The old `lab_env.py`/`train.py`/`play.py` still target the pre-v3 API.
- **2026-12-02 Result: 1000 iters, 4096 envs, ~11 min (lr 3e-4).** Best ep_ret 3749/~4000. Nominal eval (`play_v3.py`): stands and tracks forward 0.2-0.4 m/s with 0 falls; backward (-0.2) 55 resets and yaw drift 0.27 rad/s; leg 85 mm 48 resets; leg 45 mm 7 resets; yaw 1.0 overshoots to 1.36. Constant ~7 deg lean; passive knee ~6.5 deg off the four-bar table (10 deg at 45 mm). Training degraded late (falls 9-14/iter after it 980) so the saved best checkpoint is a noisy pick.

- **2026-12-02 Terrain curriculum + final policy (Isaac Lab v3, PhysX).** Terrain generator (flat/rough/slopes/stairs, 10 rows, mm-scale heights) in `locorl/terrain.py`. First curriculum judged by distance from origin stalled at level ~1 (circling under yaw commands looked like failure); replaced by `curriculum_moves_path` (path length + survival) -> level ~6-8 in 400 iters. Height-field scales set explicitly (default 5 mm vertical scale crashed `random_uniform_terrain`). `trainer.py` got `smooth=` so best.pt is chosen on a moving average of returns.
- **2026-12-02 Result: 2500 iters x 4096 envs, two seeds/lrs (~110 min each, run in parallel).** Eval (`play_v3.py`, 256 envs x 1000 steps, falls summed over 7 commands): terrain2_a (lr 1e-4) 29 falls on terrain / 0 flat; terrain2_b (lr 2e-4) 42 / 1, tracks vx slightly better; terrain_v3 (first run) 107 / 82; balance_v3 (flat only) 297 / 105. Falls are mostly at 0.4 m/s and 85 mm legs on the hardest terrain. **Chosen: terrain2_a -> `policies/policy.pt`** (export in `policies/export/policy_v3.*`). terrain2_b run showed a late collapse (iter 2490, 89 falls), so a is also the stabler.
- Still open: knee offset ~6.5 deg and ~7 deg lean unexplained; hardest terrain rows seem easy; no DR/pushes/sensor noise ported to v3 yet; std collapses to ~0.015 (resume caveat). MicroDuck not started.

## Language-commanded VLA (added 2026-12-04)
- **2026-12-04 Decision: the VLA commands velocity, not joints.** SmolVLA (camera + 12-d state + instruction) outputs a normalised (vx, vy, yaw) command at 10 Hz; the existing RL walking policy tracks it unchanged. Reason: the RL policy is already the robust low-level controller, and a velocity-command interface keeps the VLA's action space tiny (3-d) and transferable. Rejected: VLA emitting joint targets (a 10-16 DoF high-rate regression problem the RL policy already solves).
- **2026-12-04 Shared code in `../common/vla_cmd`** (spec, language, expert, kinsim mock, episode scoring, rollout, http, lerobot_convert, serve, lab_env, cli); this project adds only `src/*/vla.py` (limits + env glue), `scripts/vla_*.py`, `tools/to_lerobot.py`, `train_vla.sh`, `tests/test_vla.py`, `VLA.md`. Scripts are named `vla_*` because `train.py`/`play.py` already mean the RL stack here.
- **2026-12-04 Evidence level: CPU only.** Shared tests: 29 pass; project tests: 4 pass. These use a kinematic mock (`--backend kin`). Isaac env, demo collection, LeRobot conversion, SmolVLA training, serving and evaluation are all **unrun**; no success rate for any VLA exists. uses the v3 env (`NavbotV3Env`, `policies/balance_v3.pt`); non-holonomic, command is [vx, yaw, leg_length].
- Open: camera/ball attachment in Isaac Lab (`vla_cmd/lab_env.py`), `--policy.empty_cameras=2` for one camera, the 10 Hz / chunk 5 settings. See `VLA.md` "Unverified".
