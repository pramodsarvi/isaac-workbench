# How 08_lekiwi_mobile_pick works

**LeKiwi** is LeRobot's open-source mobile manipulator: a round base on three omni wheels 120 deg apart, with an
SO-101-style arm (5 joints + gripper) on top. This project simulates it in Isaac Sim so it can drive to a table and
pick an object by name ("pick up the banana"), and runs the Phase C **fetch & inventory app** on top. Status: stage 1 and
the app are written and CPU-tested; **nothing has run in Isaac Sim or on a real LeKiwi yet**.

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

## 5. The fetch & inventory app (Phase C)
```
 text ("bring me the lemon from the kitchen table")
   │ app/parser.py: 02 catalog aliases + room.yaml place aliases -> [Task(fetch, kitchen table, lemon, -> home)]
   ▼
 FetchApp queue (service.py) ──► Executor (executor.py) ──────────────────────────────────────────────┐
   navigate: nav/planner.py A* on the room grid ─► waypoints ─► nav/navigator.py (GoToPose per waypoint)  │
   dock:     straight slow approach to RoomMap.dock_pose (= scene.pregrasp_pose for any yaw)             │
   look:     front camera ─► perception.decode_qr (cv2) / detector hook (mock truth, layout, VLM)          │
   pick:     robot/arm.py: 07 IK on the SO-101 (mount on the base) ─► 6-joint trajectory; or VLA hook     │
   return + hand over: drive to home, hold the arm out, open on "Take it"                                │
   inventory: 3 frames (pan +-12 deg) ─► SKU counts ─► inventory.py report vs expected_stock (json + md)  │
   ▼                                                                                                     │
 SafeLeKiwi (robot/safety.py): speed caps, geofence on the room map, watchdog, arm limits, latched e-stop ◄┘
   ▼
 backend: MockLeKiwi (numpy) | SimLeKiwi (Isaac Sim room) | LeKiwiLeRobot (LeRobot LeKiwiClient -> ZMQ -> Pi)
```
- **Room map** (`config/room.yaml`): a bounds polygon (the outer walls), thick interior walls, furniture boxes, a
  home pose and places (kitchen table, shelf A, shelf B) with a free-space standoff pose, the furniture to dock to,
  the objects normally there and, for shelves, the expected stock. `RoomMap.clearance(xy)` is the signed distance to
  the nearest wall or furniture; planner, geofence and tests all use it.
- **Planning**: 8-connected A* on 5 cm cells. A cell is usable if the 0.17 m footprint circle fits; cells within a
  further 0.12 m cost more, so paths keep away from walls but still fit the doorway. The path is then shortcut by
  line of sight. GoToPose follows it with a loose 8 cm tolerance on intermediate points and 1 cm / 2 deg at the end,
  turning to the goal yaw while driving (omni base).
- **Odometry**: the real LeKiwi only reports wheel-derived body velocities; the backend integrates them into a pose,
  which drifts. "Robot is at home" in the UI resets it. Nav2 + a lidar (06) is the upgrade path (`Nav2Navigator`).
- **Safety**: every twist is clamped (0.25 m/s, 1.2 rad/s, 4 rad/s per wheel), then rejected (and the base stopped)
  if the footprint now or 0.4 s ahead would touch a wall, furniture or leave the room. While a task runs the
  executor must send a heartbeat at least every second, else the e-stop latches; a twist also expires after 0.5 s
  without a new command (the LeRobot host does the same on the Pi).
- **Inventory**: each box has a QR label `SKU:<name>#<serial>`; the robot reads all labels it can see, counts
  serials per SKU and compares with `expected_stock`: ok / low / missing / unexpected / over, plus what changed since
  the previous visit.
- **Backends**: the mock renders real QR images and simulates grasping (the jaws close within 3.5 cm of the object);
  the sim builds the same room in Isaac (walls, couch, shelves with QR textures) and drives the base kinematically;
  the real one speaks LeRobot's LeKiwiClient dictionary (`arm_*.pos` degrees, `x.vel`/`y.vel` m/s, `theta.vel` deg/s).

## 6. Later stages
Arm IK from 07 and a scripted pick (2), demos at scale (3), SmolVLA with a 9-D base+arm action (4), 02-style eval
splits (5). See README.
