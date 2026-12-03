Source: https://github.com/TheRobotStudio/SO-ARM100 at commit 141aea7 (2026-11-20), `Simulation/SO101/`.
License: Apache-2.0 (`LICENSE`, copied from the repo root).

- `urdf/so101.urdf` = `so101_new_calib_camera.urdf` unchanged: the SO-101 follower with the wrist camera mount
  (32x32 UVC module). "new_calib" = the LeRobot calibration convention current in 2026 (zero = arm straight up/forward).
- `urdf/assets/*.stl`: only the 15 meshes this URDF references.
- Joint limits differ slightly from LeIsaac's USD (elbow +-96.8 deg vs -100..90, wrist_roll -157..163 vs +-160);
  `src/so101_vla/contract.py` uses LeIsaac's table for LeRobot unit conversion, the URDF limits for IK.
