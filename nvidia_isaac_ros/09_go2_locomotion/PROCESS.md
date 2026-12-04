# How 09_go2_locomotion works

**Unitree Go2** is a 15 kg quadruped with 12 actuated joints (hip abduction, thigh, calf per leg). This project imports
Unitree's open URDF, checks it stands under PD in Isaac Sim, then trains a blind walking policy that tracks a commanded
body velocity on rough terrain, and later uses that policy as the low-level controller for waypoint following indoors.

```
unitree_ros @ de7f712 (BSD-3)
  urdf (committed, paths rewritten) + dae meshes (tools/fetch_assets.sh, sha256)
        │
        └─► scripts/import_urdf.py ─► USD (floating base, 12 position drives) ─► run_sim.py: stands under PD   [written, unrun]
                                                   │
             Isaac Lab DirectRLEnv (lab_env.py) ◄──┘  obs 48 ─► policy ─► 12 joint offsets                       [written, unrun]
                  │  rewards/commands: task.py (CPU-tested)   terrain + DR: common/locorl
                  ▼
             common/locorl PPO trainer ─► policies/policy.pt ─► play.py: eval + ONNX/TorchScript export          [written, unrun]
                  ▼
             stage 5: waypoints ─► (vx, vy, wz) ─► frozen policy, in a house scene (+ ROS 2 /cmd_vel)             [planned]
```

## 1. Robot model
- Source: `unitreerobotics/unitree_ros` `robots/go2_description`, pinned to `de7f712`, BSD-3 (see `assets/robots/go2/SOURCE.md`).
- The URDF is committed with mesh paths rewritten to `../dae/` and one material per visual; the 25 MB of meshes are
  fetched and checksum-verified by `tools/fetch_assets.sh` (kept out of git for repo size).
- `src/go2_locomotion/robot.py` holds the joint table (real names `FL_hip_joint` ... `RR_calf_joint`, URDF limits),
  the standing pose from Unitree's legged_gym / Isaac Lab (hip +-0.1, thigh 0.8 front / 1.0 rear, calf -1.5 rad) and gains
  (kp 25, kd 0.5, action scale 0.25). `tests/test_robot.py` re-parses the URDF to keep them honest.
- `scripts/import_urdf.py`: floating base, fixed joints NOT merged (the `*_foot` links carry the contact sensor),
  URDF primitive collisions, selects the importer's `physx` variant, writes per-degree USD drive gains, and records where
  the link prims ended up (`import_report.json`, read by `lab_env.py` for the contact-sensor path).
- `scripts/run_sim.py`: drops the robot from 0.42 m in the standing pose and checks height 0.25-0.40 m, tilt < 10 deg.

## 2. Learning to walk
- `task.py` (pure torch): command sampler, the 48-number observation, Isaac Lab's velocity-task reward kernels,
  and a path tracker for the terrain curriculum (commands change mid-episode, so expected path integrates |cmd|).
- `lab_env.py`: Isaac Lab DirectRLEnv in the 04/05 pattern: implicit PD actuators per joint group, PhysX contact sensor
  on all links (feet air time, thigh contacts, base-contact termination), locorl terrain and DR, flags
  `--no-contacts / --no-terrain / --no-dr` so preflight can drop a broken feature instead of blocking training.
- `scripts/train.py` -> `common/locorl/trainer.py` (checkpoint every 50 iters, `--resume`, SIGTERM-safe, NaN rollback,
  best-by-smoothed-return). `common/run_training.sh go2` runs the whole pipeline.

## 3. Using the policy (stage 5, planned)
The exported policy maps (obs, command) -> joint targets at 50 Hz. A waypoint follower outputs (vx, vy, wz) from the
robot pose and the next waypoint (pure pursuit first); later ROS 2 `/cmd_vel` from Nav2 replaces it.
Note: the observation includes base linear velocity, which the real Go2 does not measure directly (needs a state
estimator) - fine in simulation, flagged for any sim-to-real attempt.

## 4. Language commands on top (VLA, written + CPU-tested, unrun)
A sentence ("walk to the red marker") is turned into a body velocity command by a fine-tuned SmolVLA instead of by the
pure-pursuit follower of section 3. Pipeline: Isaac (or the CPU mock) renders a 256x256 top-down arena image from sim state ->
`policy_server.py` (SmolVLA, `.venv-vla`) answers `(vx, vy, wz)` over localhost HTTP -> `vla/safety.Governor` clips to a range
strictly inside the RL training range, drops sub-0.1 m/s commands, rate-limits, scales velocity so the 1 s look-ahead stays
inside the arena minus 0.4 m, and latches a zero command on fall/tilt/e-stop/stale input -> `env.cmds.cmd` -> the frozen
walking policy at 50 Hz. Training data are scripted-expert episodes (`collect_vla_demos.py`, resumable, seeds < 1000,
governed commands recorded) -> `tools/to_lerobot.py` -> `train_vla.sh`. `evaluate_vla.py` runs seeds >= 1000 for the expert
and the VLA and reports success with Wilson 95% intervals plus how often the governor acted. See `docs/VLA.md`.
