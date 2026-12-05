# HANDOFF: navbot_en01

State on 2026-12-05. Read `HISTORY.md` (decisions, timeline) and `README.md` too.

## UPDATE 2026-12-05 (RTX 6000 Ada box, 48 GB, shared): roaming demo works
`DISPLAY=:1 vglrun -d egl0 python scripts/roam.py` (GUI) or `python scripts/roam.py --headless --seconds 120 --test`.
Balance + waypoint roaming + raycast obstacle avoidance + leg height + pushes + keyboard. Headless test: 7/7 goals, 0 falls,
min clearance 3.5 cm. Assets had to be rebuilt on this box (`.venv-cad`, `build_model.py`, `import_urdf.py`).
Gotchas: never `world.step(render=True)` inside a 200 Hz controller loop (it runs 4 physics steps; `drive_pd.py` GUI still does
this and wobbles). The GPU is shared: a vLLM job once took 47.6/48 GB and the GUI crashed with ERROR_OUT_OF_DEVICE_MEMORY;
check `nvidia-smi` first. Next: wall-following/recovery for dead ends (none in this arena), fix `drive_pd.py` GUI stepping,
Isaac Lab for the learned policies.

## UPDATE 2026-12-02: training is one command (read ../TRAINING_PLAN.md)
`cd nvidia_isaac_ros && common/run_training.sh navbot --quick`, then without `--quick`. Not yet run on a GPU: expect to fix Isaac Lab
API calls in `src/*/lab_env.py` at the preflight step. Paths moved: the workbench root is now `../../` from this project.

## Where it stands
| Stage | Status | Evidence |
|---|---|---|
| 1. CAD -> URDF, four-bar kinematics (CPU) | done | `scripts/check_model.py`: loop closes to 0.002 um over the hip range |
| 2. URDF -> USD in Isaac Sim with the loop joint | **done, verified** | `scripts/import_urdf.py`: 9 bodies, 8 joints, both loop attachments 0.0000 mm |
| 2b. Leg sweep in PhysX | **done, verified** | `./run.sh --headless`: simulated knee within ~1 deg of `kinematics.fk` over the whole hip range |
| 2c. Demo video | done | `scripts/record_demo.py` (+ `tools/encode_mp4.py`); `docs/demos/demo_leg_sweep.mp4` at the repo root |
| 3. Balance / drive | **not working yet** | `scripts/drive_pd.py` (classical controller, experimental, see below) |
| 4. RL policy (Isaac Lab) | **not started**: Isaac Lab not installed on this machine | `./setup_lab.sh`, then `./train.sh`; `lab_env.py` API calls were written from memory and will need fixes |
| 5. ROS 2 runner (`run_policy.py`) | unrun | needs a trained policy |

## Run it (this machine, A100, env `env_isaacsim`)
```bash
source ../../env.sh
# one-time: model assets are git-ignored (upstream CAD is unlicensed). cadquery-ocp lives in a separate venv, NOT in env_isaacsim:
python -m venv --system-site-packages ../../.venv-cad && ../../.venv-cad/bin/pip install cadquery-ocp
../../.venv-cad/bin/python scripts/build_model.py          # clones upstream to ~/.cache/navbot_en01_src, writes assets/model/
python scripts/check_model.py && python scripts/import_urdf.py      # -> assets/usd/navbot_en01/navbot_en01/navbot_en01.usda
./run.sh --headless                                     # leg sweep, prints hip/knee vs expected (1200 steps)
DISPLAY=:1 ./run.sh                                     # GUI on the VNC desktop (:1, web port 6901); no VirtualGL here
python scripts/record_demo.py --out /tmp/frames && ../../.venv-models/bin/python ../../tools/encode_mp4.py /tmp/frames out.mp4
```

## Experimental: classical balance controller (`scripts/drive_pd.py`)
Wheel torque = Kp*pitch + Kd*pitch_rate + Kv*(v - v_cmd) on both wheels, yaw by differential torque; legs held at 0.065 m.
`python scripts/drive_pd.py --tune --headless` grid-searched 45 gain sets (6 s trials). Findings:
- **Kv must be positive** (+0.05..+0.15). With Kv <= 0 the robot lies tilted 30-47 deg and slides 8-10 m.
- With Kv > 0 it holds about 6 deg mean lean and drifts 0.2-2.5 m in 6 s (best: Kp 0.06, Kd 0.025, Kv 0.15, drift 0.2 m).
  **That is "not falling", not "standing still".** The tuner's fall threshold (51 deg) is too lenient: tighten to ~0.5 rad
  and rank by mean |pitch| before drift. Not yet done: standing still, forward/turn commands, a video of it driving.
- The tuner result file (`logs/pd_gains.json`) and log are git-ignored (navbot `logs/*`); re-run `--tune` to regenerate.

## Next steps, in order
1. Tighten the fall check in `drive_pd.py`, tune to stand in place (< 3 deg lean, < 5 cm drift), then add `--cmd` driving and record it.
2. Or go to RL: `./setup_lab.sh` (checkout the Isaac Lab branch that matches Isaac Sim 6.1), `./train.sh`, fix `lab_env.py` (DirectRLEnv, ArticulationCfg, `write_*_to_sim`, data fields). If balance fails: wheel torque sign (forward = +torque, axis +y), reward weights, torque limit (0.1 N*m is a guess), hip stiffness; `cfg.push_vel` (push disturbances) is unused.
3. Check the small dark parts that hover near the back of the body in the render (probably loose fasteners from the CAD; unverified).

## Gotchas (do not re-learn)
- Isaac Sim 6.1's URDF importer leaves the USD `Physics` variant unselected (no rigid bodies on the stage) and never overwrites its output. `import_urdf.py` now selects `physx` and clears `assets/usd/navbot_en01/` first. Output path is `.../navbot_en01/navbot_en01/navbot_en01.usda`.
- numpy >= 2.5 rejects `np.cross` on 2-D vectors; `kinematics.py` uses `_cross2()`.
- `run_sim.py --headless` used to loop forever; it now defaults to 1200 steps.
- `tools/new_project.sh` uses GNU sed (fails on macOS).
- Do not `pkill -f` with broad patterns (matches your own shell / other users' jobs); kill by pid.

## UPDATE 2026-12-02 (H100 box, Isaac Lab v3 / Isaac Sim 6.2, PhysX)
Run from `~/IsaacLab` with `export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_KIT_ALLOW_ROOT=1`:
```bash
uv run --extra isaacsim python <project>/scripts/smoke_v3.py --envs 1024     # builds env, random/zero actions
uv run --extra isaacsim python <project>/scripts/train_v3.py --envs 4096 --iters 1000 --run balance_v3   # ~11 min
uv run --extra isaacsim python <project>/scripts/play_v3.py --export          # 7-command eval + TorchScript/ONNX
```
- Model assets are git-ignored: rebuild with `.venv-cad` (`uv venv --python 3.12 .venv-cad; uv pip install --python .venv-cad/bin/python cadquery-ocp numpy`), `scripts/build_model.py`, then `~/isaacsim/python.sh scripts/import_urdf.py`.
- Policy: `policies/balance_v3.pt` (also `policy.pt`, export in `policies/export/`). Stands and tracks forward; weak backward / tall legs (see HISTORY).
- Next: retrain with lr 1e-4 and a smoother best-checkpoint rule; sample backward/tall-leg commands more; find the 6.5 deg knee offset and 7 deg lean; then port DR/pushes/terrain into `lab_env_v3.py`. Do not use Newton for navbot (loop wrong, 36 deg).
- `libXt.so.6` missing (Kit logs MaterialX errors): harmless headless; `sudo apt install libxt6` before rendering/cameras.
- The workbench's `env.sh`/`setup.sh`/`run_training.sh` still assume conda at `/opt/conda` and `/root`; not updated yet.

## Update 2026-12-02 (night): terrain policy
Current policy = `policies/policy.pt` = `terrain2_a.pt` (Isaac Lab v3/PhysX, terrain curriculum, 2500 iters). Retrain: `train_v3.py --envs 4096 --iters 2500 --lr 1e-4 --seed 0 --run <name>` from `~/IsaacLab` via `uv run --extra isaacsim python`. Evaluate: `play_v3.py --policy policies/<name>.pt [--flat] [--export]`. Next: port DR/pushes/noise from `lab_env.py`, harder terrain, then MicroDuck.

## UPDATE 2026-12-04: language-commanded VLA (read VLA.md)
Written, **never run in Isaac**: instruction -> SmolVLA -> (vx, vy, yaw) -> existing RL walking policy. Uses the v3 env (`NavbotV3Env`, `policies/balance_v3.pt`); non-holonomic, command is [vx, yaw, leg_length].
CPU-tested only on a mock (`python scripts/vla_evaluate.py --backend kin --policy scripted`; `python -m pytest tests/test_vla.py` and `../common/vla_cmd/tests`).
Next on the GPU box: (1) make sure the RL policy exists; (2) `python scripts/vla_evaluate.py --headless --policy scripted --episodes 20` to shake out `vla_cmd/lab_env.py` (camera/ball/reset API fixes expected); (3) collect, convert, `./train_vla.sh start`, serve, evaluate (`--policy scripted`/`zero`/`server`, and `--split heldout`). Gotcha: run pytest per project dir (two `test_vla.py` files share a basename).
