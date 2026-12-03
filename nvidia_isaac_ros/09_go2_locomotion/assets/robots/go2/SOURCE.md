# Unitree Go2 model: source and license

- Upstream: https://github.com/unitreerobotics/unitree_ros, path `robots/go2_description/`
- Pinned commit: `de7f712acbe0b9dde77ca4e1c35183396c2a9b82`
- License: BSD 3-Clause, Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics").
  Full text: [LICENSE](LICENSE) (copied from the upstream repo root). Redistribution keeps this notice.

## What is here
| Path | Status | Notes |
|---|---|---|
| `urdf/go2.urdf` | committed (27 KB) | upstream `urdf/go2_description.urdf`, modified (below) |
| `dae/*.dae` | **fetched**, gitignored | `tools/fetch_assets.sh` (7 files, 25.3 MB, sha256-checked) |
| `LICENSE` | committed | upstream BSD-3 text |

Not copied: `meshes/` (byte-identical duplicate of `dae/`), `xacro/` (the URDF is already expanded), `config/`,
`launch/` (ROS 1 / Gazebo), the two collision-model PNGs.

## Modifications to the URDF
1. Mesh paths `package://go2_description/dae/X.dae` -> `../dae/X.dae` (relative to `urdf/`), so the Isaac Sim URDF
   importer finds them without a ROS package path.
2. Each `<visual>` keeps a single `<material>` (URDF allows one). Upstream's base visual lists five, named in Chinese
   (e.g. dark rubber, white logo); the first colour is kept and materials are renamed `go2_mat_NNNN` (ASCII, valid
   USD prim names).
Kinematics, inertias, limits and the (primitive) collision shapes are unchanged.
