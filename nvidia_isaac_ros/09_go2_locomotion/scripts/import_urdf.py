"""assets/robots/go2/urdf/go2.urdf -> assets/usd/go2/go2/go2.usda (+ import_report.json). Run with Isaac Sim's python:
    tools/fetch_assets.sh && python scripts/import_urdf.py
Floating base (fix_base=False), position drives on the 12 leg joints with the gains in src/go2_locomotion/robot.py
(kp 25 N*m/rad, kd 0.5 N*m*s/rad; Isaac Lab Go2). Isaac Lab re-applies gains from Go2Cfg's actuators at runtime, so the
USD drive values matter only for plain Isaac Sim (scripts/run_sim.py). Fixed joints are NOT merged: the *_foot links
(contact sensor / air time) must stay separate bodies. Collisions are the URDF primitives (boxes/cylinders/spheres)."""
import argparse, glob, json, os, shutil, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from go2_locomotion import robot as R
p = argparse.ArgumentParser()
p.add_argument("--urdf", default=os.path.join(ROOT, "assets/robots/go2/urdf/go2.urdf"))
p.add_argument("--out", default=os.path.join(ROOT, "assets/usd/go2"))
a = p.parse_args()
if not glob.glob(os.path.join(os.path.dirname(a.urdf), "..", "dae", "*.dae")):
    sys.exit("meshes missing: run tools/fetch_assets.sh first")

from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from isaacsim.core.utils.extensions import enable_extension
for e in ("isaacsim.asset.importer.urdf", "isaacsim.robot.schema"): enable_extension(e)
app.update()
from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
cfg = URDFImporterConfig(urdf_path=a.urdf, usd_path=a.out, merge_fixed_joints=False, fix_base=False,
                         collision_from_visuals=False, allow_self_collision=False,
                         joint_drive_type="force", joint_target_type="position", robot_type="Quadruped")
# the importer never overwrites (it would write go2_1/, ...): clear our previous generated output first
os.makedirs(a.out, exist_ok=True)
for old in glob.glob(os.path.join(a.out, "*")):
    shutil.rmtree(old) if os.path.isdir(old) else os.remove(old)
usd_path = URDFImporter(cfg).import_urdf()
print("imported:", usd_path)

from pxr import Usd, UsdPhysics
stage = Usd.Stage.Open(usd_path)
# The converter leaves the "Physics" variant unselected (= no rigid bodies, no joints on the stage). Default it to PhysX.
vs = stage.GetDefaultPrim().GetVariantSets()
if vs.HasVariantSet("Physics"): vs.GetVariantSet("Physics").SetVariantSelection("physx")
bodies = {pr.GetName(): pr for pr in stage.Traverse() if pr.HasAPI(UsdPhysics.RigidBodyAPI)}
joints = {pr.GetName(): pr for pr in stage.Traverse() if pr.IsA(UsdPhysics.Joint)}
print("bodies:", sorted(bodies)); print("joints:", sorted(joints))
missing = [j for j in R.JOINTS if j not in joints] + [b for b in R.FEET + R.THIGHS + (R.BASE,) if b not in bodies]
assert not missing, f"importer renamed/merged these (adjust robot.py or the importer config): {missing}"

for j in R.JOINTS:   # position servo: drive gains, effort cap from the URDF
    d = UsdPhysics.DriveAPI.Apply(joints[j], "angular")
    # USD angular drives are per DEGREE: N*m/deg = (N*m/rad) * pi/180
    d.CreateStiffnessAttr(R.KP * 3.141592653589793 / 180); d.CreateDampingAttr(R.KD * 3.141592653589793 / 180)
    d.CreateMaxForceAttr(R.LIMITS[j][2]); d.CreateTypeAttr("force")
    d.CreateTargetPositionAttr(R.DEFAULT_POS[j] * 180 / 3.141592653589793)

# where the link prims sit relative to the default prim (Isaac Lab references the default prim at .../Robot)
dp = stage.GetDefaultPrim().GetPath()
base_path = bodies[R.BASE].GetPath()
prefix = str(base_path.GetParentPath().MakeRelativePath(dp)) if base_path.GetParentPath() != dp else ""
prefix = "" if prefix in ("", ".") else prefix.rstrip("/") + "/"
stage.GetRootLayer().Save()
rep = {"usd": usd_path, "link_prefix": prefix, "bodies": sorted(bodies), "joints": sorted(joints),
       "kp": R.KP, "kd": R.KD, "default_pos": R.DEFAULT_POS}
json.dump(rep, open(os.path.join(a.out, "import_report.json"), "w"), indent=1)
print(f"saved {usd_path}; link prefix under the default prim: '{prefix}'")
app.close()
