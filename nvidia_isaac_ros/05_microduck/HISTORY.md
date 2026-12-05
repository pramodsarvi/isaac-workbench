# HISTORY: microduck

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands: `HANDOFF.md`.
Workbench-wide decisions: [../../HISTORY.md](../../HISTORY.md).

## Current process
Model fetched and checked in MuJoCo on the Mac. Isaac Sim import, stand check and ROS 2 bridge written, unrun. Walking task (Pollen reward recipe) ported and CPU-tested; Isaac Lab env + train/play + `run_training.sh microduck` written (unrun). Next: `./prepare.sh` on the GPU box (HANDOFF.md).

## Decisions
- **2026-12-02 New project for HF/Pollen Microduck,** separate from 03 (community Open Duck Mini v2, renamed from micro_duck to avoid confusion). User request.
- **2026-12-02 Meshes downloaded at build time, not committed.** They are CC BY-NC-SA 4.0; the user chose download-at-build over bundling. Converted USD is ignored too (an adaptation under the same license).
- **2026-12-02 Source = microduck_rl `robot_walk.xml` at a pinned commit.** It is upstream's velocity-task model (feet are the only ground contacts). No URDF exists upstream; Isaac Sim's MJCF importer is used directly.
- **2026-12-02 Two gain sets.** Derived the BAM XL330 model (firmware kp 200, divisor 256, 7.4 V) to kp 0.55 = upstream MJCF value; it cannot hold a stand open-loop (MuJoCo, falls 0.8 s). A labelled DEMO set (kp 2.0) is used only for import checks and ROS 2 demos.

- **2026-12-02 Asset: Isaac's MJCF importer output is the Isaac asset; no official one exists.** User asked to use Isaac assets. Checked the IsaacSim source, docs and skills (`isaac-sim-assets`, `urdf-mjcf-to-usd-conversion`): no Microduck/Pollen robot; vendors under `Isaac/Robots/` don't include Pollen. `scripts/find_isaac_asset.py` re-checks the live asset root on the GPU box. Training/sim code loads only the USD (foot offsets are constants in `model.py`).
- **2026-12-02 Import follows 6.1 `MJCFImporterConfig` exactly** (fields from the IsaacSim source), with MuJoCo actuator overrides = REAL kp/kd so the transformer's MjcToPhysx rule writes the right drives. Legacy `MJCFCreateAsset` kept only as fallback (deprecated).
- **2026-12-02 Walking reward = Pollen's microduck_rl velocity task** (Apache-2.0, ported in `src/microduck/velocity_task.py` with weights, commands, curricula, obs noise/lag; CPU-tested). Shared PPO gained asymmetric critic, clipped value loss and adaptive-KL lr (defaults unchanged for 03/04).

- **2026-12-02 Isaac Lab env mirrors upstream physics where PhysX allows:** REAL implicit PD + metal-gear caps, per-env 3-6 physics-step target delay ring buffer, flat ground, foot height from ankle body + fixed site offset, angular momentum from link masses (no link inertia), self-collision term dropped (only feet collide). Contact sensor with a foot-height fallback.

## Timeline
- **2026-12-05** First run in Isaac Sim (RTX 6000 Ada box): `./prepare.sh` passed end to end. Model fetched at the pinned commit, MuJoCo check OK, MJCF import OK (15 bodies, all actuated joints, 0.7372 kg = reference, foot/IMU sites found), 10 s stand with demo gains: trunk z 0.116 m vs MuJoCo 0.116, upright 1.000 (STAND OK). Also shown in the GUI. Walking RL still untrained (Isaac Lab not installed here).
- **2026-12-02** Scaffolded; fetch + MuJoCo check pass on the Mac (0.737 kg, trunk 0.116 m, 14 actuators, demo stand survives 0.15 m/s push). Importer, stand check, ROS 2 bridge written.

## Known limits and open questions

## Language-commanded VLA (added 2026-12-04)
- **2026-12-04 Decision: the VLA commands velocity, not joints.** SmolVLA (camera + 12-d state + instruction) outputs a normalised (vx, vy, yaw) command at 10 Hz; the existing RL walking policy tracks it unchanged. Reason: the RL policy is already the robust low-level controller, and a velocity-command interface keeps the VLA's action space tiny (3-d) and transferable. Rejected: VLA emitting joint targets (a 10-16 DoF high-rate regression problem the RL policy already solves).
- **2026-12-04 Shared code in `../common/vla_cmd`** (spec, language, expert, kinsim mock, episode scoring, rollout, http, lerobot_convert, serve, lab_env, cli); this project adds only `src/*/vla.py` (limits + env glue), `scripts/vla_*.py`, `tools/to_lerobot.py`, `train_vla.sh`, `tests/test_vla.py`, `VLA.md`. Scripts are named `vla_*` because `train.py`/`play.py` already mean the RL stack here.
- **2026-12-04 Evidence level: CPU only.** Shared tests: 29 pass; project tests: 4 pass. These use a kinematic mock (`--backend kin`). Isaac env, demo collection, LeRobot conversion, SmolVLA training, serving and evaluation are all **unrun**; no success rate for any VLA exists. RL walking policy not trained yet; commands go through `env.cmds.twist`.
- Open: camera/ball attachment in Isaac Lab (`vla_cmd/lab_env.py`), `--policy.empty_cameras=2` for one camera, the 10 Hz / chunk 5 settings. See `VLA.md` "Unverified".
