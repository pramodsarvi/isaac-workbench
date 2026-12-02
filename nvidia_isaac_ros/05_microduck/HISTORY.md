# HISTORY: microduck

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands: `HANDOFF.md`.
Workbench-wide decisions: [../../HISTORY.md](../../HISTORY.md).

## Current process
Model fetched and checked in MuJoCo on the Mac. Isaac Sim import, stand check and ROS 2 bridge written, unrun. Next: `./prepare.sh` on the GPU box (HANDOFF.md).

## Decisions
- **2026-12-02 New project for HF/Pollen Microduck,** separate from 03 (community Open Duck Mini v2, renamed from micro_duck to avoid confusion). User request.
- **2026-12-02 Meshes downloaded at build time, not committed.** They are CC BY-NC-SA 4.0; the user chose download-at-build over bundling. Converted USD is ignored too (an adaptation under the same license).
- **2026-12-02 Source = microduck_rl `robot_walk.xml` at a pinned commit.** It is upstream's velocity-task model (feet are the only ground contacts). No URDF exists upstream; Isaac Sim's MJCF importer is used directly.
- **2026-12-02 Two gain sets.** Derived the BAM XL330 model (firmware kp 200, divisor 256, 7.4 V) to kp 0.55 = upstream MJCF value; it cannot hold a stand open-loop (MuJoCo, falls 0.8 s). A labelled DEMO set (kp 2.0) is used only for import checks and ROS 2 demos.

## Timeline
- **2026-12-02** Scaffolded; fetch + MuJoCo check pass on the Mac (0.737 kg, trunk 0.116 m, 14 actuators, demo stand survives 0.15 m/s push). Importer, stand check, ROS 2 bridge written.

## Known limits and open questions
