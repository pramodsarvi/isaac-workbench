# How 08_lekiwi_mobile_pick works

**LeKiwi** is LeRobot's open-source mobile manipulator: a round base on three omni wheels 120 deg apart, with an
SO-101-style arm (5 joints + gripper) on top. This project simulates it in Isaac Sim so it can drive to a table and
pick an object by name ("pick up the banana"). Status: stage 1 written, **not yet run in Isaac Sim**.

```
upstream URDF @ efa608d ──fetch_assets.sh──► assets/robots/lekiwi/upstream (gitignored)
        │ import_urdf.py (floating base, wheel velocity drives, arm position drives)
        ▼
assets/robots/lekiwi/usd ──► scene.py: ground, table, 3-5 objects from 02's catalog, robot at a random start
                                   │ pregrasp_pose(target object)
                                   ▼
            omni_base.GoToPose (P control, body frame) ─► twist ─► OmniKinematics.inverse ─► 3 wheel speeds
                                   ▲                                                     │
                                   └──────────── base pose (sim) ◄───────────────────────┘
```

## 1. The robot
- `tools/fetch_assets.sh` sparse-clones URDF + meshes at a pinned commit; `assets/robots/lekiwi/SOURCE.md` has the
  licence and SHA. `tools/import_urdf.py` converts to USD.
- Joint names follow LeRobot: wheels `base_left_wheel`, `base_back_wheel`, `base_right_wheel`; arm
  `arm_shoulder_pan`, `arm_shoulder_lift`, `arm_elbow_flex`, `arm_wrist_flex`, `arm_wrist_roll`, `arm_gripper`.

## 2. Driving the base (`src/lekiwi_mobile_pick/omni_base.py`)
- Body frame: x forward (toward the arm), y left. Each wheel i has a centre p_i, an outward axle a_i and rolls along
  d_i = a_i x z. Wheel speed = (d_i . v + wz * (p_i x d_i)_z) / r. Stacked, that is a 3x3 matrix J; its inverse
  turns wheel speeds back into a body twist.
- Numbers come from the URDF (FK plus wheel mesh bounding boxes): r = 0.0508 m, lever arms 0.122/0.142/0.122 m.
- `GoToPose`: rotate the world position error into the body frame, multiply by a gain, clip to 0.25 m/s and
  1.2 rad/s, then scale the whole twist so no wheel exceeds 4 rad/s. Stops within 1 cm and 2 deg.

## 3. The scene (`src/lekiwi_mobile_pick/scene.py`)
- A 0.15 m high table 1.05 m ahead of the origin. Objects (YCB scans and shapes from 02) sit 6-14 cm behind its near
  edge, at least 9 cm apart.
- Pre-grasp pose: facing the table, centred on the target's y, the arm's shoulder 20 cm behind the object, but the
  robot's front at least 3 cm from the edge.

## 4. The demo (`scripts/run_sim.py --drive-to-table`)
- Every 1/30 s: controller -> twist -> wheel velocity targets. In the default kinematic mode the twist is also
  integrated and written to the root pose (robust, wheels spin for show); in `--base-mode wheels` friction moves it.

## 5. Later stages
Arm IK from 07 and a scripted pick (2), demos at scale (3), SmolVLA with a 9-D base+arm action (4), 02-style eval
splits (5). See README.
