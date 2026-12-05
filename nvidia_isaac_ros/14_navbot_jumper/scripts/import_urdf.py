"""assets/model/navbot_jumper.urdf -> assets/usd/navbot_jumper/navbot_jumper/navbot_jumper.usda, then add what URDF cannot express:
the two loop-closing revolute joints (rod_s <-> calf_s at pivot P, excluded from the articulation tree) and the drives.
    python scripts/build_model.py && python scripts/import_urdf.py        (run import with Isaac Sim's python)
Copied from 04_navbot_en01; drives come from navbot_jumper.spec and the hip speed limit is set on the joint.
"""
import argparse, glob, json, os, shutil, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
from navbot_jumper import spec
p = argparse.ArgumentParser()
p.add_argument("--urdf", default=os.path.join(ROOT, "assets/model/navbot_jumper.urdf"))
p.add_argument("--out", default=os.path.join(ROOT, "assets/usd/navbot_jumper"))
p.add_argument("--hip-kp", type=float, default=spec.HIP_KP); p.add_argument("--hip-kd", type=float, default=spec.HIP_KD)
a = p.parse_args()
info = json.load(open(os.path.join(os.path.dirname(a.urdf), "model_info.json")))

from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from isaacsim.core.utils.extensions import enable_extension
for e in ("isaacsim.asset.importer.urdf", "isaacsim.robot.schema"): enable_extension(e)
app.update()
from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
cfg = URDFImporterConfig(urdf_path=a.urdf, usd_path=a.out, merge_fixed_joints=False, fix_base=False,
                         collision_from_visuals=False, allow_self_collision=False,
                         joint_drive_type="force", joint_target_type="position", robot_type="Wheeled")
# the importer never overwrites (it would write navbot_en01_1/, ...): clear our previous generated output first
for old in glob.glob(os.path.join(a.out, "*")):
    shutil.rmtree(old) if os.path.isdir(old) else os.remove(old)
usd_path = URDFImporter(cfg).import_urdf()
print("imported:", usd_path)

from pxr import Gf, Usd, UsdGeom, UsdPhysics, PhysxSchema
stage = Usd.Stage.Open(usd_path)
# The converter leaves the "Physics" variant unselected (= no rigid bodies, no joints on the stage). Default it to PhysX.
stage.GetDefaultPrim().GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
bodies = {pr.GetName(): pr for pr in stage.Traverse() if pr.HasAPI(UsdPhysics.RigidBodyAPI)}
joints = {pr.GetName(): pr for pr in stage.Traverse() if pr.IsA(UsdPhysics.Joint)}
print("bodies:", sorted(bodies)); print("joints:", sorted(joints))
assert {"base", "calf_l", "rod_l"} <= set(bodies), "link names changed by the importer; adjust the lookups here"

# --- drives: hip = position servo; knee/rod passive; wheels = pure torque ---------------------------------------
def set_drive(name, kp, kd, max_force):
    d = UsdPhysics.DriveAPI.Apply(joints[name], "angular")
    d.CreateStiffnessAttr(kp); d.CreateDampingAttr(kd); d.CreateMaxForceAttr(max_force); d.CreateTypeAttr("force")
for s in "lr":
    set_drive(f"hip_{s}", a.hip_kp, a.hip_kd, spec.HIP_PEAK_TORQUE)
    PhysxSchema.PhysxJointAPI.Apply(joints[f"hip_{s}"]).CreateMaxJointVelocityAttr(float(spec.HIP_MAX_SPEED * 57.29578))  # deg/s
    set_drive(f"knee_{s}", 0.0, 1e-4, 1.0); set_drive(f"rod_{s}", 0.0, 1e-4, 1.0)
    set_drive(f"wheel_{s}", 0.0, 0.0, spec.WHEEL_PEAK_TORQUE)

# --- loop closure ------------------------------------------------------------------------------------------------
root = bodies["base"].GetParent().GetPath().pathString
cache = UsdGeom.XformCache()
for s in "lr":
    L = info["joints"][f"loop_{s}"]
    j = UsdPhysics.RevoluteJoint.Define(stage, f"{root}/loop_{s}")
    b0, b1 = bodies[L["body0"]], bodies[L["body1"]]
    j.CreateBody0Rel().SetTargets([b0.GetPath()]); j.CreateBody1Rel().SetTargets([b1.GetPath()])
    j.CreateLocalPos0Attr(Gf.Vec3f(*L["local0"])); j.CreateLocalPos1Attr(Gf.Vec3f(*L["local1"]))
    j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0)); j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    j.CreateAxisAttr("Y"); j.GetExcludeFromArticulationAttr().Set(True)
    j.CreateCollisionEnabledAttr(False)
    # self-check: both attachment points must coincide in world space at the rest pose (link frames == URDF frames)
    w0 = cache.GetLocalToWorldTransform(b0).Transform(Gf.Vec3d(*L["local0"]))
    w1 = cache.GetLocalToWorldTransform(b1).Transform(Gf.Vec3d(*L["local1"]))
    err = (w0 - w1).GetLength() * UsdGeom.GetStageMetersPerUnit(stage)       # metres
    print(f"loop_{s}: attachment mismatch {err*1e3:.4f} mm", "OK" if err < 1e-3 else "<<< WRONG: importer changed link frames")
stage.GetRootLayer().Save(); print("saved", usd_path)
app.close()
