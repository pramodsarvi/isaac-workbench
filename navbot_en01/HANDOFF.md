# HANDOFF: navbot_en01

**Status (2026-12-02):** stage 1 done; **stage 2 done on the GPU box**: import OK, loop closed, leg sweep matches kinematics in PhysX (see HISTORY.md). Isaac Lab not installed yet; training unrun.

**Verified:** four-bar loop closes at the CAD pose (1e-14 mm) and across the hip range through the generated URDF
(`scripts/check_model.py`); `tables.py` interpolation matches `kinematics.fk`; all Python compiles; PPO core was smoke-tested in micro_duck.

**First things to do on the GPU:** `python scripts/build_model.py && python scripts/check_model.py && python scripts/import_urdf.py`.
1. (done 2026-12-02) In import_urdf.py output check body/joint names and that each `loop_*` line says OK. If it says WRONG, the importer
   re-framed the links: compute the loop attachment from world poses instead of URDF-local points.
2. (done 2026-12-02, matches within ~1 deg) `./run.sh`: printed knee angle should match "expected". If the knee drifts or the robot explodes, check the loop joint
   (axis, `excludeFromArticulation`) and solver iterations.
3. Isaac Lab API calls in lab_env.py were written from memory (DirectRLEnv, ArticulationCfg, write_*_to_sim, data fields); fix as needed.
4. If training will not balance: check wheel torque sign (forward = +torque, axis +y), reward weights, torque limit (0.1 N*m guess),
   hip stiffness. Add push disturbances later (cfg.push_vel unused so far).

**Gotchas:** `tools/new_project.sh` uses GNU sed (fails on macOS); upstream CAD is unlicensed so assets/model and assets/usd are git-ignored.
