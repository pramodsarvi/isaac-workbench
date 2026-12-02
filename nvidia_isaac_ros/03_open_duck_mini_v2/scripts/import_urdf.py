"""URDF -> USD for Open Duck Mini v2.  Run with Isaac Sim's python (GPU not required for conversion).
    python scripts/import_urdf.py            # -> assets/usd/open_duck_mini/robot/robot.usda
"""
import argparse, glob, os, shutil
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument("--urdf", default=os.path.join(ROOT, "assets/urdf/robot.urdf"))
p.add_argument("--out", default=os.path.join(ROOT, "assets/usd/open_duck_mini"))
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
# the importer never overwrites (it would write robot_1/, robot_2/, ...): clear our previous generated output first
for old in glob.glob(os.path.join(a.out, "robot*")):
    shutil.rmtree(old)
usd_file = URDFImporter(cfg).import_urdf()
# The converter leaves the "Physics" variant unselected (= no physics, no articulation root). Default it to PhysX.
from pxr import Usd
layer_stage = Usd.Stage.Open(usd_file)
layer_stage.GetDefaultPrim().GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
layer_stage.GetRootLayer().Save()
print("USD written:", usd_file, "(Physics variant = physx)")
app.close()
