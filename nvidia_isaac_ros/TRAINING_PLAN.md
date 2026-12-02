# Training plan: RL locomotion for 03_micro_duck, then 04_navbot_en01

Authored on a Mac with no GPU. Everything below the "CPU-verified" line is **unrun**; the remote run is the test.
01_jetbot (already trained) and 02_roarm (SmolVLA, see its HANDOFF) are out of scope for now.

## What exists
- `common/locorl/`: PPO (`ppo.py`) + env-agnostic loop (`trainer.py`) shared by both projects. **CPU-verified**: `python tests/smoke_train.py` (learns, resumes, exports TorchScript).
- Per project: `src/<pkg>/lab_env.py` (Isaac Lab DirectRLEnv, **API calls unverified**), `scripts/train.py`, `play.py` (eval + export), `run_policy.py` (plain Isaac Sim + ROS 2 `/cmd_vel`).

## Remote run: one command
```bash
git pull && cd nvidia_isaac_ros
python tests/smoke_train.py                 # 10 s, CPU: training loop sane
common/run_training.sh duck --quick         # checks + assets + preflight + 50-iter run, then stops
common/run_training.sh duck                 # full pipeline in the background (survives ssh drop); prints the log path
common/run_training.sh navbot               # after duck walks (or `all` for both in parallel)
```
Overrides: `ENVS=2048 ITERS=3000 MAX_MIN=240 SEED=1 LR=1e-4 RUN=walk2 common/run_training.sh duck`. Stop safely with `kill <pid>` (saves state).

Steps it runs (each fails fast with the fix to try): 1 GPU/disk/env checks (drops to 1024 envs if < 20 GB GPU free; refuses < 6 GB)
-> 2 Isaac Lab (installs via `setup_lab.sh` if missing) -> 3 assets (duck URDF import; navbot CAD build + loop check + import)
-> 4 `common/preflight.py` (4 envs, random actions, shape/finite checks) -> 5 quick run (`<run>_quick`, never overwrites `policy.pt`)
-> 6 full run (resumes from `logs/<run>/state.pt`; trains only the remaining iters to reach ITERS; 3 attempts, halving envs on a crash)
-> 7 `play.py` over several commands + TorchScript/ONNX export.

## Scenarios handled
| Scenario | Handling |
|---|---|
| No GPU / low GPU memory / low disk (shared box) | refuse with message / reduce envs / refuse |
| Isaac Lab missing | auto `setup_lab.sh`; version mismatch -> check out the branch matching Isaac Sim 6.1 |
| Assets missing (git-ignored) | built/imported automatically |
| `lab_env.py` API mismatch | preflight fails with the traceback before any long run |
| Duck foot-contact sensor fails (prim path) | preflight retries `--no-contacts`, training continues without the gait term (logged) |
| NaN/Inf from physics in some envs | zeroed per step and counted in the log |
| Diverging update | roll back to last state, halve lr; abort after 5 strikes |
| ssh drop / kill / time limit | detached with setsid+nohup; SIGTERM/SIGINT/`MAX_MIN` save state and exit cleanly |
| Crash / OOM mid-run | resume from state, up to 3 attempts, halving envs |
| Re-running the command | idempotent: skips finished steps, resumes training |
| Policy collapses / just stands | see gates below; tune reward weights in `lab_env.py`, new `RUN=` name |

**CPU-verified on the Mac:** `tests/smoke_train.py` (learning, resume, export, NaN rollback, quick-run isolation, time limit), `bash -n`, `py_compile`. **Everything touching Isaac Sim/Lab is unrun.**

## Stages and gates (duck)
| Stage | Change | Gate |
|---|---|---|
| A stand | cmd range = 0, push disturbances | falls ~0 for 15 s episodes |
| B walk fwd | vx in [0, 0.25] | mean vx within 20% of cmd, falls < 2% |
| C full cmd | vx, vy, yaw as in `cmd_range` | tracking error table in `play.py` |
| D robust | domain randomisation: friction 0.5-1.5, mass +-15%, kp +-15%, obs latency 1 step | A-C gates hold; then sim-to-sim check in MuJoCo |

Foot air-time reward added (ContactSensor on `.*_foot`, `w_air`, only when commanded to move). Still missing: pushes, domain randomisation (stage D).
Known loop approximation: time-out bootstrap uses V(s_t), not V(s_final) (DirectRLEnv exposes no final obs); fine for 15 s episodes.

## navbot_en01 (after duck passes stage B)
Same loop. Stage A is balance in place: pitch < 3 deg, drift < 5 cm. Expect to re-tune: wheel torque sign/limit (0.1 N*m is a guess), reward weights, hip stiffness; four-bar loop joints must survive resets (check in preflight that the loop error stays ~0). Fallback to compare against: classical PD in `scripts/drive_pd.py`.

## Parallelism
Each project is one process; on an 80 GB A100 run duck and navbot concurrently (`--envs 2048` each). Sweeps: vary `--seed`/`--lr`/reward weights via separate `--run` names (logs/<run>).
