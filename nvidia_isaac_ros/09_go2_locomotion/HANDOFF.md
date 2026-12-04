# HANDOFF: go2_locomotion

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
./run.sh --headless --steps 1000          # STAND OK expected: z 0.30-0.34 m, tilt < 2 deg
./setup_lab.sh                            # once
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
