# Training plan: RL locomotion for 03_micro_duck, then 04_navbot_en01

Authored on a Mac with no GPU. Everything below the "CPU-verified" line is **unrun**; the remote run is the test.
01_jetbot (already trained) and 02_roarm (SmolVLA, see its HANDOFF) are out of scope for now.

## What exists
- `common/locorl/`: PPO (`ppo.py`) + env-agnostic loop (`trainer.py`) shared by both projects. **CPU-verified**: `python tests/smoke_train.py` (learns, resumes, exports TorchScript).
- Per project: `src/<pkg>/lab_env.py` (Isaac Lab DirectRLEnv, **API calls unverified**), `scripts/train.py`, `play.py` (eval + export), `run_policy.py` (plain Isaac Sim + ROS 2 `/cmd_vel`).

## Remote bring-up (do per project, duck first)
1. `./setup.sh`, install Isaac Lab on the branch matching Isaac Sim 6.1 (`03_micro_duck/setup_lab.sh`, but use the workbench env, not its own venv).
2. Assets: duck `python scripts/import_urdf.py`; navbot `build_model.py` + `import_urdf.py` (see its HANDOFF).
3. **Preflight**: `python common/preflight.py 03_micro_duck --headless`. Fix API errors in `lab_env.py` until it prints `PREFLIGHT OK`.
4. Short run: `./train.sh --envs 512 --iters 50`. Gate: no crash, `falls` falling, ep_ret rising.
5. Full run: `./train.sh --envs 4096 --iters 1500` (resume with `--resume`), then `python scripts/play.py --headless --cmd 0.15 0 0 --export`.

## Stages and gates (duck)
| Stage | Change | Gate |
|---|---|---|
| A stand | cmd range = 0, push disturbances | falls ~0 for 15 s episodes |
| B walk fwd | vx in [0, 0.25] | mean vx within 20% of cmd, falls < 2% |
| C full cmd | vx, vy, yaw as in `cmd_range` | tracking error table in `play.py` |
| D robust | domain randomisation: friction 0.5-1.5, mass +-15%, kp +-15%, obs latency 1 step | A-C gates hold; then sim-to-sim check in MuJoCo |

Known gaps to fix at stage B if the duck just stands or shuffles: **no foot-contact / air-time reward** (standing earns upright+height reward, a local optimum), no gait clock, no pushes, no randomisation. Add a ContactSensor on the feet and an air-time term (`w_air`), or a phase clock in the observation.
Known loop approximation: time-out bootstrap uses V(s_t), not V(s_final) (DirectRLEnv exposes no final obs); fine for 15 s episodes.

## navbot_en01 (after duck passes stage B)
Same loop. Stage A is balance in place: pitch < 3 deg, drift < 5 cm. Expect to re-tune: wheel torque sign/limit (0.1 N*m is a guess), reward weights, hip stiffness; four-bar loop joints must survive resets (check in preflight that the loop error stays ~0). Fallback to compare against: classical PD in `scripts/drive_pd.py`.

## Parallelism
Each project is one process; on an 80 GB A100 run duck and navbot concurrently (`--envs 2048` each). Sweeps: vary `--seed`/`--lr`/reward weights via separate `--run` names (logs/<run>).
