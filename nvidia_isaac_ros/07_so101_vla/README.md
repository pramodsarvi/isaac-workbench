# so101_vla

The **SO-101** (open-source 6-DOF arm by TheRobotStudio / Hugging Face, LeRobot) in **Isaac Sim 6.1**: generate
demonstrations in simulation, fine-tune **open-weights VLAs** (SmolVLA, then pi0.5 and GR00T N1.6), and make them
perform better (more varied data, corrections, RL fine-tuning), measured on a fixed evaluation.

> Stage 1 written on the Mac (kinematics + data contract CPU-tested); Isaac Sim steps not run yet.

## Why the SO-101
Open hardware (Apache-2.0 CAD/URDF), ~$130-250 per arm, a leader arm for teleoperation, and the arm most open VLAs
and LeRobot community datasets use, so pretrained checkpoints fit it. LeIsaac (LightwheelAI) has SO-101 tasks in Isaac Lab
but pins **Isaac Sim 5.1 / Python 3.11**; this workbench runs 6.1 / 3.12, so LeIsaac is used as a reference (actuator
gains, limits, unit conversion), not as a dependency.

## Data contract (`src/so101_vla/contract.py`)
Joints `shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper`; LeRobot units (arm -100..100,
gripper 0..100); 30 fps; cameras `front` + `wrist` at 256x256 (SmolVLA base: state 6, action 6, 3 cameras, chunk 50).

## Evaluation protocol (fixed now, so "better" means something)
- **Task A** (stage 3): "pick up the {colour} cube and place it in the bowl". 3 cubes of different colours, random poses
  in a 20x30 cm area in front of the arm, bowl at a random free spot.
- **Success:** the named cube rests inside the bowl (centre within the bowl radius, height < 4 cm) when the episode ends,
  with no other cube moved into the bowl. Time limit 30 s.
- **Eval set:** seeds 1000-1099 (100 episodes); training data never uses seeds >= 1000. Report success rate and 95% CI.
- **Baselines:** scripted expert (upper bound); every base checkpoint zero-shot; then each fine-tune.
- **Generalisation splits** (stage 6): unseen colours/objects, lighting and camera-pose shifts.

## Run (GPU box)
```bash
source ../../env.sh
python tools/import_urdf.py          # stage 1: URDF -> assets/robots/so101/usd/
python tools/check_fk.py             # numpy FK vs PhysX, expect < 2 mm
python -m pytest tests               # CPU tests (also run on the Mac)
```

## Stages
- [ ] 1. SO-101 imported, FK matches the sim (`tools/check_fk.py`)
- [ ] 2. Scene: table, cubes, bowl, front + wrist cameras; drives with LeIsaac gains
- [ ] 3. Scripted expert (IK + top-down grasp) reaches > 90% on the eval seeds
- [ ] 4. Demos -> LeRobot dataset v3 (`contract.py` units); SmolVLA zero-shot, then fine-tune; eval
- [ ] 5. pi0.5 (openpi) and GR00T N1.6 fine-tunes on the same data; eval
- [ ] 6. Make it better: domain randomisation, DAgger corrections, RL fine-tuning in Isaac Lab; eval + generalisation splits
- [ ] 7. (optional, hardware) real SO-101: sim-to-real check, co-train with real demos
