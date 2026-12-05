# HISTORY: alpamayo_nav

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date. Gotchas and resume commands: `HANDOFF.md`.
Workbench-wide decisions: [../../HISTORY.md](../../HISTORY.md).

## Current process
**2026-12-05:** stage 1 done on a Mac and re-verified on the GPU box (CPU tests 6/6, smoke 19/20). Stage 2 (real model) is blocked
only on an OK to download 5.29 GB of ungated weights (HANDOFF UPDATE has the commands).

## Decisions
- **2026-12-05 Standalone project, not part of 06_nova_carter.** First version was wired into 06 and pushed (d603500); the user
  asked for it to be independent, so it was reverted there and rebuilt here with its own contract/HTTP/fake sim (no imports
  from other projects).
- **2026-12-05 Zero-shot, `indoor` embodiment.** Text instruction -> waypoints matches "go to the X box"; `offroad` needs
  odometry history and a point goal. Fine-tuning (repo has a Unitree G1 sample) only if zero-shot fails.
- **2026-12-05 Own venv.** The package pins torch 2.8 / transformers 5.17, which clash with the Isaac and LeRobot envs.
- **2026-12-05 Pure pursuit on the waypoints, replanning every 10 Hz step.** Simplest controller that uses the plan;
  latency unmeasured, may force a lower replan rate.

- **2026-12-05 Do not download the weights without an explicit OK.** 5.29 GB exceeds the bring-up session's 5 GB limit, although
  the repo is ungated; the exact commands are in HANDOFF.

## Timeline
- **2026-12-05 (GPU box)** CPU tests 6/6 (scratch venv, `-p no:launch_testing -p no:launch_ros` because ROS Humble's pytest plugins
  are on PYTHONPATH); integration smoke 19/20 success + 1 wrong_box, same as the Mac. `run.sh` fixed (env.sh path `../../`, vglrun
  gate on any `/dev/dri/renderD*`). Weights checked via the HF API: not gated, 5.29 GB at the pinned revision; **not downloaded**
  (session cap 5 GB). Real model, GPU, Isaac Sim: still not run.
- **2026-12-05** Scaffolded; adapter, server, setup script, fake sim, tests. Integration smoke (fake model through the real HTTP
  server into the fake sim): 19/20 seeded eval layouts success, 1 wrong_box. Real model, GPU, Isaac Sim: not run.

## Known limits and open questions
- The fake model is a colour servo, not Alpamayo: the tests prove plumbing and control, not navigation quality.
- `history_frame_indices` assumed to move forward in time (frames older than its window are dropped).
- Controller gains untuned for any real robot; Isaac Sim scene not built.
