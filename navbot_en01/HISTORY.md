# HISTORY: navbot_en01

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands: `HANDOFF.md`.
Workbench-wide decisions: [../HISTORY.md](../HISTORY.md).

## Current process (as of 2026-12-02)
Stage 1 (CAD -> URDF + kinematics, CPU) works. **Blocked at Isaac Sim import:** `scripts/import_urdf.py` ends with
`AssertionError: link names changed by the importer` (bodies list came back empty). Nothing has trained or run in Isaac Lab yet.
Next: print the importer's real body/joint names, adjust the lookups, then follow the HANDOFF "first things to do" list.

## Decisions
- **2026-12-02 Parked in favour of `roarm_m2s_pick`.** The user wanted the arm project working end to end with a trained VLA; navbot had been started first because its handoff said "first things to do on the GPU".
- **2026-12-02 `cadquery-ocp` goes in a separate `.venv-cad`, not the Isaac conda env** (that env must not be pip-modified). The venv got base Python 3.14 + numpy 2.5.5.
- **2026-12-02 Fixed `np.cross` on 2-D vectors** in `kinematics.py` with an explicit `_cross2()`: numpy >= 2.5 rejects 2-D cross products. Verified on the CPU earlier on a Mac with older numpy.
- **Earlier (Mac, no GPU):** model rebuilt from upstream CAD (unlicensed, so `assets/model` and `assets/usd` are git-ignored); four-bar linkage modelled from CAD pivots; PPO core smoke-tested in micro_duck.

## Timeline
- **2026-12-02** `build_model.py` ran on the A100 box: 74 parts, 0.350 kg, hip limits -41.2..10 deg. `check_model.py`: loop-closure error 0.002 um over the hip range.
- **2026-12-02** `import_urdf.py` failed (see Current process).
- **2026-12-02** numpy fix pushed (`b44a83c` range).

## Known limits and open questions
- Isaac Sim / Isaac Lab steps, `lab_env.py` API calls (written from memory) and the training task are all unrun.
- Isaac Lab is not installed on this machine (`setup_lab.sh` not run).
