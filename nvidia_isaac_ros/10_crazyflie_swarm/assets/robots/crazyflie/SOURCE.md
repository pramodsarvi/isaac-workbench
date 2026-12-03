# Source: Bitcraze Crazyflie 2 (MuJoCo Menagerie)

- Upstream: https://github.com/google-deepmind/mujoco_menagerie/tree/main/bitcraze_crazyflie_2
- Commit: `79a68d43c43bf2a2b281495be4c0fe7759506db2` (menagerie HEAD, sparse checkout, copied 2026-12-03)
- License: MIT, Copyright (c) 2024 whoenig (see `LICENSE`, kept unmodified). Meshes derived from Bitcraze's open
  CAD of the Crazyflie 2.1.
- Files: `cf2.xml` (model), `scene.xml` (MuJoCo scene), `assets/*.obj` (7 visual + 32 collision meshes),
  `README.md`, `CHANGELOG.md` - all unmodified.
- Physical values (mass 0.027 kg, inertia diag 2.3951e-5 / 2.3951e-5 / 3.2347e-5 kg m^2) come from Foerster 2015,
  ETH system identification; mirrored in `src/crazyflie_swarm/params.py`.
- Actuation in cf2.xml is body-level (thrust 0..0.35 N along body z, three moments at the `actuation` site), not
  spinning rotors. The Isaac scene does the same: it applies the mixer's wrench to the rigid body each physics step.
- `tools/import_mjcf.py` converts `cf2.xml` -> `assets/usd/crazyflie/` (generated, git-ignored).
