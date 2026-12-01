"""URDF -> USD for Open Duck Mini v2.  Run with Isaac Sim's python (GPU not required for conversion).
    python scripts/import_urdf.py            # -> assets/usd/micro_duck/micro_duck.usd
"""
import argparse, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument("--urdf", default=os.path.join(ROOT, "assets/urdf/robot.urdf"))
p.add_argument("--out", default=os.path.join(ROOT, "assets/usd/micro_duck"))
p.add_argument("--kp", type=float, default=6.0)   # N*m/rad, matches the MuJoCo-verified PD
p.add_argument("--kd", type=float, default=0.2)
a = p.parse_args()

from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from isaacsim.core.utils.extensions import enable_extension
for e in ("isaacsim.asset.importer.urdf", "isaacsim.robot.schema"):
    enable_extension(e)
app.update()
from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

cfg = URDFImporterConfig(
    urdf_path=a.urdf, usd_path=a.out,
    merge_fixed_joints=False,        # keep head_frame/foot frames available as sites
    fix_base=False,
    collision_from_visuals=True, collision_type="Convex Hull",
    allow_self_collision=False,
    joint_drive_type="force", joint_target_type="position",
    override_joint_stiffness=a.kp, override_joint_damping=a.kd,
    robot_type="Humanoid",
)
print("USD written:", URDFImporter(cfg).import_urdf())
app.close()
