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
- **2026-12-02** Scaffolded; fetch + MuJoCo check pass on the Mac (0.737 kg, trunk 0.116 m, 14 actuators, demo stand survives 0.15 m/s push). Importer, stand check, ROS 2 bridge written.

## Known limits and open questions
