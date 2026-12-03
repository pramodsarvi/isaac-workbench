Source: https://github.com/waveshareteam/roarm_ws_em0 (src/roarm_main/roarm_description), fetched 2026-12-01.
Local changes to urdf/roarm_m2s.urdf: mesh paths made relative; joint effort/velocity limits 0 -> 3.0 (Nm, rad/s)
so the importer creates usable drives (ST3215 servos ~ 3 Nm). No license file in the upstream repo.

## RoArm-M2-Pro (checked 2026-12-03)
The same URDF serves the **RoArm-M2-Pro**. Waveshare publishes no separate Pro URDF; its single firmware
(github.com/waveshareteam/roarm_m2, `RoArm-M2_example/RoArm-M2_config.h`) covers "RoArm-M2-S, RoArm-M2-Pro" with one set
of link lengths, and they match this URDF:

| Firmware constant | mm | URDF |
|---|---|---|
| ARM_L2_LENGTH_MM_A (shoulder->elbow) | 236.82 | link2_to_link3 x = 236.815 |
| ARM_L2_LENGTH_MM_B (elbow offset) | 30.00 | link2_to_link3 y = 30.002 |
| ARM_L3_LENGTH_MM_A_1 (elbow->claw pivot) | 215.99 | link3_to_gripper_link y = 215.99 |
| ARM_L3_LENGTH_MM_A_0 (elbow->tool tip) | 280.15 | link3_to_hand_tcp y = 280.2 |
| ARM_L1_LENGTH_MM (base height) | 126.06 | base_link_to_link1 z = 123.06 (3 mm lower; check on the real arm) |

Pro differences: all-metal ST3235 servos, 873 g vs 826 g. Handled in `src/roarm/variants.py`
(`ROARM_VARIANT=m2pro|m2s`, default m2pro): link masses x1.057, same drive gains. ST3235 torque not published on pages we
could read, so same effort limits assumed.
