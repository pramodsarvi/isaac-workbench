"""Convert assets/robots/lekiwi/upstream/URDF/LeKiwi.urdf -> assets/robots/lekiwi/usd/ (pattern from
07_so101_vla/tools/import_urdf.py). Run once after tools/fetch_assets.sh; the output is gitignored (meshes are big).

Floating base (fix_base=False). Arm joints get position drives; the three wheel joints are switched to velocity
drives (stiffness 0, damping WHEEL_DAMPING) by authoring overrides on the root layer. NOT RUN YET (no GPU here).
"""
import os
import shutil
import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

for ext in ("isaacsim.asset.importer.urdf", "isaacsim.robot.schema", "omni.scene.optimizer.core"):
    enable_extension(ext)
app.update()

from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig  # noqa: E402
from pxr import Sdf, Usd, UsdPhysics  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from lekiwi_mobile_pick.omni_base import ARM_JOINTS, WHEEL_JOINTS  # noqa: E402

ARM_STIFFNESS, ARM_DAMPING = 17.8, 0.60     # LeIsaac STS3215 cfg (as 07); runtime re-sets gains via Articulation
WHEEL_DAMPING = 1.0e4                       # velocity drive: torque = damping * (target_vel - vel); tune on GPU box

base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "robots", "lekiwi"))
urdf = os.path.join(base, "upstream", "URDF", "LeKiwi.urdf")
if not os.path.exists(urdf):
    sys.exit(f"{urdf} missing: run tools/fetch_assets.sh")
out = os.path.join(base, "usd")
shutil.rmtree(out, ignore_errors=True)
cfg = URDFImporterConfig(
    urdf_path=urdf,
    usd_path=out,
    merge_fixed_joints=False,  # keep camera links and the wheel bodies as separate prims
    fix_base=False,            # mobile robot: floating base
    collision_type="Convex Decomposition",
    joint_drive_type="force",
    joint_target_type="position",
    override_joint_stiffness=ARM_STIFFNESS,
    override_joint_damping=ARM_DAMPING,
)
usd_file = URDFImporter(cfg).import_urdf()

# The converter leaves the "Physics" variant unselected (= no physics). Default it to PhysX (07 gotcha).
stage = Usd.Stage.Open(usd_file)
stage.GetDefaultPrim().GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
stage.GetRootLayer().Save()

# Collider fix from 07: the converter writes convexHull regardless of collision_type. Gripper jaws need decomposition.
# The omni wheels are a single rigid mesh (no free rollers), so their colliders matter only in --base-mode wheels;
# see HANDOFF.md.
# 2026-12-05: NOT the three omni-wheel meshes (15.7 MB STL, ~300k triangles each): decomposing them kept PhysX
# cooking for > 10 min at sim start on the GPU box; they keep convexHull (fine for a wheel without rollers).
inst = Sdf.Layer.FindOrOpen(os.path.join(os.path.dirname(usd_file), "payloads", "instances.usda"))
n, kept = 0, 0
if inst is not None:
    for spec in list(inst.rootPrims):
        stack = [(spec, False)]
        while stack:
            p, wheel = stack.pop()
            wheel = wheel or "OmniDirectionalWheel" in p.name
            stack.extend((c, wheel) for c in p.nameChildren)
            a = p.attributes.get("physics:approximation")
            if a is not None:
                if wheel:
                    a.default = "convexHull"
                    kept += 1
                else:
                    a.default = "convexDecomposition"
                    n += 1
    inst.Save()
print("colliders switched to convexDecomposition:", n, "| wheel colliders kept convexHull:", kept)

# Wheel joints -> velocity drives; arm joints keep position drives. Overrides go on the root layer (edit target).
stage = Usd.Stage.Open(usd_file)
found = {}
for prim in stage.Traverse():
    name = prim.GetName()
    if name in WHEEL_JOINTS or name in ARM_JOINTS:
        drive = UsdPhysics.DriveAPI.Get(prim, "angular") or UsdPhysics.DriveAPI.Apply(prim, "angular")
        if name in WHEEL_JOINTS:
            drive.CreateStiffnessAttr().Set(0.0)
            drive.CreateDampingAttr().Set(WHEEL_DAMPING)
            drive.CreateTargetVelocityAttr().Set(0.0)
        found[name] = str(prim.GetPath())
stage.GetRootLayer().Save()
missing = set(WHEEL_JOINTS + ARM_JOINTS) - set(found)
print("joints:", found)
if missing:
    print("WARNING: joints not found in USD (importer renamed them?):", sorted(missing))
print("IMPORTED:", usd_file)
app.close()
