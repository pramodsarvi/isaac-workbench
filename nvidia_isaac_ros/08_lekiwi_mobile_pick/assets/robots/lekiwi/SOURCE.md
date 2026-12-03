# LeKiwi robot model

- **Source:** https://github.com/SIGRobotics-UIUC/LeKiwi, commit `efa608d7ee5a495a4803b1d28cd0c955b4f1e033`
  (files `URDF/LeKiwi.urdf`, `URDF/meshes/*.stl`, `URDF/JOINT_NAMES.md`, `LICENSE.txt`).
- **Licence:** Apache License 2.0 (`upstream/LICENSE.txt`). LeKiwi is by SIGRobotics-UIUC; its arm is the SO-100/SO-101
  design by TheRobotStudio / Hugging Face.
- **Not committed:** the URDF directory is ~58 MB (three 15.7 MB omni-wheel STLs). `tools/fetch_assets.sh` sparse-clones
  it into `upstream/` at the pinned SHA; `tools/import_urdf.py` writes `usd/`. Both directories are gitignored.
- **Unmodified upstream.** Any fix-ups (drive types, limits) happen in `tools/import_urdf.py` on the USD.
