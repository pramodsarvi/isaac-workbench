"""Convert assets/robots/roarm_m2s/urdf/roarm_m2s.urdf -> assets/robots/roarm_m2s/usd/ (run once; output is committed)."""
import os
import shutil

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

for ext in ("isaacsim.asset.importer.urdf", "isaacsim.robot.schema", "omni.scene.optimizer.core"):
    enable_extension(ext)
app.update()

from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig  # noqa: E402

root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "robots", "roarm_m2s"))
out = os.path.join(root, "usd")
shutil.rmtree(out, ignore_errors=True)
cfg = URDFImporterConfig(
    urdf_path=os.path.join(root, "urdf", "roarm_m2s.urdf"),
    usd_path=out,
    merge_fixed_joints=False,  # keep hand_tcp frame
    fix_base=True,
    collision_type="Convex Decomposition",
    joint_drive_type="force",
    joint_target_type="position",
    override_joint_stiffness=200.0,
    override_joint_damping=8.0,
    robot_type="Manipulator",
)
usd_file = URDFImporter(cfg).import_urdf()
# The converter leaves the "Physics" variant unselected (= no physics). Default it to PhysX.
from pxr import Usd  # noqa: E402

layer_stage = Usd.Stage.Open(usd_file)
layer_stage.GetDefaultPrim().GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
layer_stage.GetRootLayer().Save()
# The converter writes convexHull colliders regardless of collision_type. A single hull per link fills the gap
# between the claw jaws, so switch every collider to convex decomposition.
from pxr import Sdf  # noqa: E402

inst = Sdf.Layer.FindOrOpen(os.path.join(os.path.dirname(usd_file), "payloads", "instances.usda"))
n = 0
for spec in list(inst.rootPrims):
    stack = [spec]
    while stack:
        p = stack.pop()
        stack.extend(p.nameChildren)
        a = p.attributes.get("physics:approximation")
        if a is not None:
            a.default = "convexDecomposition"
            n += 1
inst.Save()
print("colliders switched to convexDecomposition:", n)
print("IMPORTED:", usd_file)
app.close()
