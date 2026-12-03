"""Convert assets/robots/openarm/urdf/openarm_v2.urdf -> assets/robots/openarm/usd/ (pattern from 07_so101_vla).
Run once on the GPU box (output is committed if small):   source ../../env.sh && python tools/import_urdf.py

NOT RUN YET (written on a Mac without Isaac Sim). Fixed base (the URDF root `world` is pinned), position drives on all
14 arm joints and both finger_joint1; finger_joint2 is a URDF mimic of finger_joint1 (check the importer kept it as a
mimic joint, else drive it with the same target in sim_env). Fixed joints are kept so the camera optical frames and
openarm_<side>_ee_base_link survive as prims.
"""
import os
import shutil

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

for ext in ("isaacsim.asset.importer.urdf", "isaacsim.robot.schema", "omni.scene.optimizer.core"):
    enable_extension(ext)
app.update()

from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig  # noqa: E402

root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "robots", "openarm"))
out = os.path.join(root, "usd")
shutil.rmtree(out, ignore_errors=True)
cfg = URDFImporterConfig(
    urdf_path=os.path.join(root, "urdf", "openarm_v2.urdf"),
    usd_path=out,
    merge_fixed_joints=False,      # keep ee_base_link, camera optical frames, ZED frames
    fix_base=True,
    collision_type="Convex Decomposition",
    joint_drive_type="force",
    joint_target_type="position",
    # Gains are re-set at runtime per joint group through the Articulation (importer units may differ). Start values:
    # stiffness high enough that gravity sag of a 7-DOF arm stays sub-degree; tune on the GPU box (HANDOFF).
    override_joint_stiffness=400.0,
    override_joint_damping=40.0,
    robot_type="Manipulator",
)
usd_file = URDFImporter(cfg).import_urdf()
# The converter leaves the "Physics" variant unselected (= no physics). Default it to PhysX.
from pxr import Usd  # noqa: E402

layer_stage = Usd.Stage.Open(usd_file)
layer_stage.GetDefaultPrim().GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
layer_stage.GetRootLayer().Save()
# The converter writes convexHull colliders regardless of collision_type. A single hull per finger link would fill
# the pinch gap, so switch every collider to convex decomposition (07's fix).
from pxr import Sdf  # noqa: E402

inst = Sdf.Layer.FindOrOpen(os.path.join(os.path.dirname(usd_file), "payloads", "instances.usda"))
n = 0
if inst is None:
    print("WARNING: payloads/instances.usda not found; colliders left as the importer wrote them")
else:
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
