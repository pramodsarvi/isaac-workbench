"""Build the scaled jumper model from 04_navbot_en01's generated model (CPU, no Isaac Sim).
04's CAD is unlicensed, so neither its model nor this derived one is committed (assets/model is git-ignored).
    (in ../04_navbot_en01: ../../.venv-cad/bin/python scripts/build_model.py   once)
    python scripts/build_model.py            # -> assets/model/{navbot_jumper.urdf, meshes/, model_info.json}
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
from navbot_jumper import scale, spec

src = os.path.join(spec.SRC_PROJECT, "assets", "model")
if not os.path.exists(os.path.join(src, "navbot_en01.urdf")):
    sys.exit(f"missing {src}/navbot_en01.urdf: build 04 first (see ../04_navbot_en01/HANDOFF.md)")
info = scale.build(src, os.path.join(ROOT, "assets", "model"))
print(f"scale {info['scale']}x: total mass {info['total_mass']:.2f} kg, wheel radius {info['wheel_radius']*1000:.1f} mm, "
      f"leg {spec.LEG_MIN*1000:.0f}-{spec.LEG_MAX*1000:.0f} mm; hip {spec.HIP_PEAK_TORQUE} N*m @ {spec.HIP_MAX_SPEED} rad/s")
