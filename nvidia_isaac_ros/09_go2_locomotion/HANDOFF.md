# HANDOFF: go2_locomotion

## UPDATE 2026-12-05 (new box: RTX 6000 Ada 48 GB shared, conda env_isaacsim, Isaac Sim 6.1.0 pip; NO Isaac Lab)
What ran here (headless, one Isaac process at a time):
- `tools/fetch_assets.sh`: 7 meshes, 25 MB, all sha256 OK (pinned de7f712), 2 s.
- `python scripts/import_urdf.py`: OK. 39 rigid bodies (incl. rotors, calflower, Head), 38 joints, 12 actuated DOFs; FEET/THIGHS/base
  survived (`merge_fixed_joints=False` held; `robot_type="Quadruped"` accepted). Physics variant set to physx. Total mass 16.28 kg.
  Articulation root = `/World/Go2/Geometry/base`; `import_report.json` `link_prefix` = `Geometry/`; links are NESTED
  (`Geometry/base/FL_hip/FL_thigh/FL_calf/FL_foot`).
- `./run.sh --headless --steps 1000` -> **STAND OK** (`logs/stand_check.json`): base z 0.312 m, tilt 1.0 deg, max joint err 0.058 rad,
  steady from t=1 s, at the check servo kp 100 / kd 2.
- Training gains kp 25 / kd 0.5 (same script, `--kp 25 --kd 0.5`, 10 s): upright, z 0.275 m, tilt 3-4 deg, but joint err 0.29-0.46 rad
  (calves sag under load, slow pitch rocking: underdamped). kp 25 / kd 2: z 0.277 m, tilt 0.3 deg, steady calf sag 0.28 rad.
  kp 100 / kd 2: err 0.06 rad. Error scales ~1/kp, so the model is consistent; 25/0.5 simply cannot meet a 0.1 rad hold gate.
- CPU tests (venv with pytest layered on env_isaacsim, CUDA hidden): test_robot 8/8, test_task 10/10, test_vla_safety 25/25
  (7 min: this sandbox gets ~10 % of a core), test_vla_pipeline + test_train_smoke + `../tests/smoke_train.py`: see HISTORY 2026-12-05.
- `scripts/evaluate_vla.py --policy expert --episodes 20` (mock backend, CPU): 20/20 = 100 % (Wilson 95 % CI 84-100 %),
  governor aborted 0, acted in 20 episodes (49 rate-limit flags).
- Sim speed here: ~15 physics steps/s wall for ONE Go2 at 200 Hz (600 steps in ~40 s), CPU-starved sandbox, not a GPU limit.

Fixes (this project only):
1. `scripts/run_sim.py`: **Go2 landed on its back** (tilt 180 deg, z 0.057 m). Cause: `world.reset()` steps with q = 0 (legs straight,
   base origin at 0.03 m, i.e. inside the ground); depenetration left the root spinning at -18 rad/s roll, and `set_world_poses`
   keeps velocities. Fix: `bot.set_velocities(zeros)` after the reset pose. Same pattern applies to any script that teleports after
   `world.reset()` (e.g. `vla/isaac_env.py` if it does that; unchecked, it needs Isaac Lab).
2. `scripts/run_sim.py`: `--kp/--kd` flags; default check servo 100 / 2 (was the training 25 / 0.5, which fails the 0.1 rad gate by
   physics, see above). JSON now records kp/kd. `common/run_training.sh go2` gates on this file and now passes.
3. `run.sh`: vglrun gate `ls /dev/dri/renderD*` (this box has renderD135, not 128). env path was already `../../env.sh`.
4. `setup_lab.sh`: refuses to install into conda `env_isaacsim` (workbench rule; `isaaclab.sh --install` pip-installs into the active
   python). Accepts an active venv (re-activated after `env.sh`, `CONDA_PREFIX` hidden from isaaclab.sh). NOTE: this makes
   `common/run_training.sh go2` stop at step 2 ("Isaac Lab install failed") until Isaac Lab exists somewhere importable.

Blocked: Isaac Lab is not installed (not allowed in this session). Proposed install (needs approval; ~GBs; network):
```bash
cd /root/isaac-workbench && source env.sh
python -m venv --system-site-packages .venv-lab && source .venv-lab/bin/activate   # layered on env_isaacsim, isaacsim visible
cd ~/IsaacLab && git checkout <tag matching Isaac Sim 6.1>   # check the README table first
cd /root/isaac-workbench/nvidia_isaac_ros/09_go2_locomotion && ./setup_lab.sh
```
`common/run_training.sh` sources `env.sh` (conda) and would then not see `.venv-lab`: shared fix needed there
(re-activate `$VIRTUAL_ENV` after `env.sh`, like setup_lab.sh here). Then:
```bash
source ../../env.sh && source ../../.venv-lab/bin/activate
python ../common/preflight.py . --headless      # 4 envs
../common/run_training.sh go2 --quick           # 50 iters, run rough_quick
../common/run_training.sh go2                   # 1500 iters
```
Expected first preflight problem: contact sensor `prim_path = .../Robot/Geometry/.*` (lab_env.py line ~79). Isaac Lab matches regexes
per path level, and the links are nested under `Geometry/base/...`, so it likely finds only `base`, not `FL_foot`/thighs; the chain
will then fall back to `--no-contacts`. Fix in lab_env.py once Lab can be run (e.g. one regex per depth, or rigid-body paths from
`import_report.json`). Unverified until Isaac Lab runs.

---
State on 2026-12-03 (below, unchanged).
State on 2026-12-03. Read `HISTORY.md` (decisions, timeline), `README.md` and `PROCESS.md` too. Update this before you stop.

## Where it stands
| Stage | Status | Evidence |
|---|---|---|
| 1 import + stand | written, CPU-tested, **not run in Isaac Sim** | `tests/test_robot.py` (URDF table, pose, FK stand height 0.33 m) |
| 2 flat PPO | written, unrun | `tests/test_train_smoke.py` (fake env: learns, resume, load, TorchScript) |
| 3 rough + DR | written, unrun | `tests/test_task.py` (kernels, commands, curriculum) |
| 4 play/export | written, unrun | - |
| 5 house waypoints | planned | - |

## VLA layer (2026-12-04) - read `docs/VLA.md`
Written and CPU-tested (mock body), NOT run: `src/go2_locomotion/vla/`, `scripts/{collect_vla_demos,evaluate_vla,run_vla}.py`,
`tools/to_lerobot.py`, `train_vla.sh`. Resume on the GPU box once `policies/policy.pt` exists: expert baseline with
`--backend isaac` first (checks `isaac_env.py`), then collect (resumable), convert, train, serve, evaluate. CPU: `python3 -m pytest tests/test_vla_*.py`.
Gotchas: the governor has no off switch; `protocol/runner/dataset/render.py` are copies of 10's; `isaac_env.py` quaternion order follows `env.v3`;
`.venv-vla` is built by `../07_so101_vla/tools/setup_vla_venv.sh`; training seeds < 1000, eval >= 1000.

## Run it (GPU box)
```bash
cd nvidia_isaac_ros/09_go2_locomotion && source ../../env.sh
tools/fetch_assets.sh                     # needs network; idempotent
python scripts/import_urdf.py             # prints bodies/joints; asserts FEET/THIGHS/base/joints survived
./run.sh --headless --steps 1000          # STAND OK (measured 2026-12-05: z 0.312 m, tilt 1.0 deg, err 0.058 rad)
./setup_lab.sh                            # once, inside a venv layered on env_isaacsim (refuses env_isaacsim itself)
python ../common/preflight.py . --headless          # 4 envs, random actions
../common/run_training.sh go2 --quick     # 50-iter sanity run (run rough_quick)
../common/run_training.sh go2             # full: 1500 iters, background, log in logs/pipeline_*.log
```
On an Isaac Lab v3 box like 04's H100 (no conda; Isaac Lab in `~/IsaacLab`): run the same scripts with
`cd ~/IsaacLab && uv run --extra isaacsim python <project>/scripts/train.py --envs 4096 --iters 1500` (see 04 HANDOFF);
`common/run_training.sh` still assumes the conda `env.sh` setup.
CPU tests: `python3 -m pytest tests/` (or `uv run --with torch --with pytest python -m pytest tests/`).

## Next steps, in order
1. Import. If the assert lists missing names, the importer merged/renamed links: check `merge_fixed_joints=False` held for the
   `dont_collapse` foot joints. If `robot_type="Quadruped"` is rejected, try `"Default"`/omit it.
2. Stand check. If it sinks: drive units (script sets SI gains at runtime via `set_gains`), collision shapes, effort caps.
   If it jitters: raise solver iterations or kd.
3. Preflight. Likely failure: contact sensor path. `lab_env.py` builds `/World/envs/env_.*/Robot/{link_prefix}.*` from
   `assets/usd/go2/import_report.json`; fix `link_prefix` there if the importer nested links differently.
   `ContactSensor.find_bodies` must find `FL_foot`.. `base`. The chain falls back to `--no-contacts`, then `--no-terrain`.
4. Stage 2 first if rough fails to learn: `./train.sh --run flat --no-terrain --iters 800`, then rough with `--resume`
   is NOT valid across runs (different run dir) - start rough fresh or copy `logs/flat/state.pt` to `logs/rough/`.
5. Watch log extras: `track_lin`/`track_ang` toward ~0.8+, `terrain` mean level rising, `falls` dropping.
6. Then stage 4 (`play.py --export`), commit with `tools/push_stage.sh`, then plan stage 5 (house scene asset choice).

## Gotchas (do not re-learn)
- `lab_env.py` targets Isaac Lab v3 (04's `lab_env_v3.py` pattern) with pre-v3 fallbacks; untested on either. If a v3 name
  differs (contact sensor `find_bodies`, `last_air_time`, `compute_first_contact`), fix it there - `--no-contacts` sidesteps it.
- Stand verdict is `logs/stand_check.json`, not run_sim's exit code.
- Meshes are gitignored (`assets/robots/go2/dae/`), as is `assets/usd/`: regenerate, never commit.
- Joint order here is leg-major FL, FR, RL, RR; the Unitree SDK motor order is FR, FL, RR, RL. Map by name.
- USD angular drive gains are per degree; Isaac Lab re-applies SI gains from `Go2Cfg` at runtime.
- Project shell scripts source `../../env.sh` (workbench root). 04_navbot_en01's `train.sh`/`run.sh`/`setup_lab.sh` source
  `../env.sh`, which does not exist in the repo - likely a latent bug there (not touched here).
- `pkill -f` matches your own shell; use `[p]attern`.
