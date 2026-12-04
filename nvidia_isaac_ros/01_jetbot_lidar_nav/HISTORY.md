# HISTORY: jetbot_lidar_nav

Decisions (with reasons), timeline and current process for this project. Add a dated entry for every decision, finished
stage or change of direction, and keep "Current process" up to date.
Workbench-wide decisions: [../HISTORY.md](../HISTORY.md).

## Current process
**2026-12-04: a language-conditioned VLA pipeline ("go to the red box" -> SmolVLA -> v, w) is written and CPU-tested (29
tests) but has not run in Isaac Sim, and no model has been trained or evaluated.** Next: HANDOFF "VLA pipeline" steps 1-6.
The PPO demo below is unchanged.

A Jetbot with an RTX 2D LiDAR navigates a procedural 3-room house using a PPO policy trained in a fast 2D copy of the
house (policies in `policies/`, TorchScript export in `policies/export/`). Demo: `./run.sh --policy policies/policy.pt`.
Not re-run on the A100 machine on 2026-12-02.

## Decisions
- **PPO trained in a fast 2D copy of the house, run in Isaac Sim afterwards** (per README), instead of training inside the full simulator.
- **Assets bundled** (Jetbot USD, LiDAR sensor, scenes), no Nucleus dependency.
- **2026-12-01 Renamed `jetbot_house_nav` to `jetbot_lidar_nav`** (`08671c3`).

- **2026-12-04 VLA task = "go to the {colour} box", expert = A* planner + heading controller** (privileged, pure numpy), not
  the PPO policy alone. Why: the PPO is reactive and its timeouts are mostly goals in another room (86% success), so as the
  only expert it would cap the data at that and fill it with failures to discard; a planner has a path to every layout by
  construction. The PPO stays available (`--expert ppo`): it tracks the planner's waypoints, which is also HANDOFF "next step 3".
- **2026-12-04 Own `sim_env.py`/`rollout.py`, `run_sim.py` untouched.** `run_sim.py` runs and is the only thing here that was
  seen working; the VLA loop needs resets, a camera and a judge, so it is a separate env with the same Jetbot/house code.
- **2026-12-04 State = 18 lidar bins + v, w (20 dims), action = (v, w) physical, 10 Hz.** SmolVLA pads state/action to 32, so
  any size <= 32 works (the 36 PPO bins would not fit with v, w: 38). Lidar bins are analytic raycasts of the true geometry
  (the PPO's own raycaster), not the RTX sensor, to keep the loop simple; real sensor bins are future work.
- **2026-12-04 Success is analytic and shared** (`task.Judge`: centre within 0.55 m of the named pillar; wrong pillar,
  collision and 90 s are failures) so the CPU fake sim and the Isaac env score identically.
- **2026-12-04 Training seeds and eval seeds use disjoint RNG streams** (`[0, run_seed, attempt]` vs `[1, seed]`) instead of
  07's one-seed-space rule, so collection can resume at attempt k and still never produce an evaluation layout.
- **2026-12-04 Training recipe `--policy.type=smolvla --policy.pretrained_path=lerobot/smolvla_base`** (not `--policy.path`):
  our state/action sizes differ from the base's, so features must come from our dataset (07 does the same for pi0.5).
  Execute 10 of the 50 predicted actions (1 s at 10 Hz). Accepted by LeRobot 0.7.0 `lerobot-train` on CPU in a 2-step check (see Timeline).
- **2026-12-04 Code copied from 07/02, not shared via `common/`** (as 07 decided: 02/07 cannot be re-tested from the Mac, so a shared refactor would be unverified).
  `06_nova_carter` has a parallel copy of the generic modules (planner, rollout, dataset, evalkit, policy_http, policy_server).

- **2026-12-04 The expert searches before it drives.** Only 6% (01) / 14% (06) of layouts have the target in the camera's view at the
  start, but a camera-only policy cannot infer a path to something it cannot see. The expert spins left in place until `task.visible`
  holds (max one full turn), then plans. Left-only spin so the behaviour is inferable. Cost: longer episodes; the fake-sim success is unchanged.
- **2026-12-04 No zero-shot baseline; a random-driving floor instead.** `lerobot/smolvla_base` has a 6-d state and 6-d action (an
  arm), so on this robot (state 20, action 2) it cannot run at all. `--policy random` (`evalkit.random_act`) gives the chance floor
  without a model; the scripted expert is the ceiling.

## Timeline
- **2026-12-04** VLA pipeline added (contract, task, planner, expert, rollout, dataset, evalkit, policy_http, policy_server,
  fake_sim, sim_env; scripts vla_collect/vla_evaluate/vla_run; tools to_lerobot/check_vla_env; train.sh, eval.sh; `run.sh`
  now takes a script name). CPU tests 29/29 on the Mac (numpy, pillow, pytest only). In the fake sim the expert (incl. the search spin) reaches the
  named pillar on 80/80 layouts (a finding about the fake sim and the planner, not about Isaac Sim). Isaac Sim, LeRobot
  conversion, training and evaluation: not run.
- **2026-12-04** One-off plumbing check on the Mac with LeRobot 0.7.0 (CPU, venv under the session scratchpad, not in the repo):
  fake-sim demos -> `tools/to_lerobot.py` -> real `LeRobotDataset` (233 frames, state 20, action 2, reloads); `lerobot-train` with
  `train.sh`'s policy arguments, batch 2, 2 steps, loss 2.65 at step 1, checkpoint saved; `policy_server.py` loaded it and `/act`
  returned (v, w) with a new inference every 10th call (n_action_steps 10). Plumbing only: no learning, no GPU, no Isaac Sim. Weights: the saved checkpoint has all 500 tensors of the base with identical shapes and 378 frozen tensors bit-identical to `lerobot/smolvla_base` (so the pretrained weights were loaded, not re-initialised), the other 122 (action expert) changed.
- **2026-12-01** project renamed to `jetbot_lidar_nav`.

## Known limits and open questions
- Older history (before the rename) is in git; this file starts from the rename.
- VLA (2026-12-04): camera mount (`sim_env.CAM_POS`, chassis frame, +x forward), wheel joint names (taken from `run_sim.py`),
  `WheeledRobot.set_world_poses/set_dof_velocities`, moving static-collider pillars between episodes, camera hfov (90 deg via the
  10.4775 mm focal length) and the 0.4 m / 0.12 m robot geometry are all unchecked in Isaac Sim.
- VLA: success is judged from the ground-truth pose against the true layout; physics contact is not consulted.
- VLA: the target is hidden from the start position at every heading in 63% of sampled layouts (another room), so the expert's actions there cannot be inferred from the image, and SmolVLA has no memory beyond its action chunk. Expect a low learned success rate on those; the expert upper bound is unaffected. Same-room layouts or a waypoint input are the likely fix.
