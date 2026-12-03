# OpenArm 2.0 robot description (bundled)

- **Source:** https://github.com/enactic/openarm_description, commit `8e9e367e9313b7752be4308a7ebd5a528dfa7d8a`
  ("Bake the V2 arm visual node rotations and remove duplicated Cell post patches (#164)"). Fetched by
  `tools/fetch_assets.sh` (sparse clone of only the dirs below).
- **License:** Apache License 2.0, Copyright 2026 Enactic, Inc. Full text: `LICENSE.txt` (copied unchanged).
- **What is here**
  - `urdf/openarm_v2.urdf`: upstream `assets/robot/openarm_v2.0/urdf/example/v2.urdf` (xacro output of
    `openarm_v20.urdf.xacro` with its defaults: `robot_preset:=default_bimanual`, `emit_grasp_frame:=false`), with
    two changes: `package://openarm_description/` mesh paths rewritten to `../`, and the ZED Mini mesh
    (`package://zed_description/meshes/zedm.stl`, external package, not in the repo) replaced by a
    0.0265 x 0.1245 x 0.0305 m box (ZED Mini size). `ros2_control` blocks are kept (importers ignore them).
  - `assets/...`: only the mesh files that URDF references (body v2.0, arm openarm_v2.0, pinch gripper, B0495
    camera, ZED mount), same relative layout as upstream. ~10 MB, committed.
  - `assets/end_effector/pinch_gripper/config/struct/`: the gripper's reference points (grasp frame used for the TCP
    in `src/openarm_bimanual/kinematics.py`, checked by `tests/test_kinematics.py`).
- **Changes from upstream:** only the two URDF edits above. Meshes and YAML are byte-identical.
- `PINNED_SHA` holds the commit for scripts.
