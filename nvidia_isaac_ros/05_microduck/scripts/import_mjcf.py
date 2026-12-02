"""MJCF -> USD for Microduck with Isaac Sim 6.1's own importer (isaacsim.asset.importer.mjcf.MJCFImporter, the path
the IsaacSim skill `urdf-mjcf-to-usd-conversion` recommends), then verify the USD against the MuJoCo reference.
Isaac's asset library has no Microduck (checked: IsaacSim source/docs/skills; run scripts/find_isaac_asset.py on the
GPU box to check the live asset root), so Pollen's MJCF is the source and the USD written here is the Isaac asset.
    python scripts/fetch_model.py && python scripts/check_model.py      # once (check_model needs `pip install mujoco`)
    python scripts/import_mjcf.py                                     # -> assets/usd/microduck/...
Config fields follow MJCFImporterConfig in 6.1 (source/libraries/isaacsim/asset/importer/mjcf/python/impl/config.py).
The deprecated MJCFCreateAsset command is only a fallback. Exit code != 0 if the checks fail."""
import argparse, dataclasses, glob, inspect, json, os, shutil, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from microduck.model import ACTUATED, WALK_XML, FEET, IMU_SITE, REAL

p = argparse.ArgumentParser()
p.add_argument("--mjcf", default=os.path.join(ROOT, "assets/mjcf", WALK_XML))
p.add_argument("--out", default=os.path.join(ROOT, "assets/usd/microduck"))
a = p.parse_args()
if not os.path.exists(a.mjcf):
    sys.exit(f"{a.mjcf} missing: run scripts/fetch_model.py first")

from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from isaacsim.core.utils.extensions import enable_extension
for e in ("omni.scene.optimizer.core", "isaacsim.robot.schema", "isaacsim.asset.importer.mjcf"):   # as mjcf_import.py does
    try: enable_extension(e)
    except Exception as ex: print("extension", e, "not enabled:", ex)
app.update()
from pxr import Usd, UsdPhysics, PhysxSchema

shutil.rmtree(a.out, ignore_errors=True); os.makedirs(a.out)     # importers do not overwrite (they add _1, _2 ...)
target = os.path.join(a.out, "microduck.usda")
KP, KD = REAL["kp"], REAL["kd"]      # SI (N*m/rad); MuJoCo position actuator: gain [kp], bias [0, -kp, -kd]
WANT = dict(mjcf_path=a.mjcf, usd_path=a.out, import_scene=False, merge_mesh=False, collision_from_visuals=False,
            allow_self_collision=False, robot_type="Humanoid", fix_base=False,
            joint_drive_type="force", joint_target_type="position",
            override_gain_type="fixed", override_bias_type="affine",
            override_gain_prm=[KP] + [0.0] * 9, override_bias_prm=[0.0, -KP, -KD] + [0.0] * 7,
            run_asset_transformer=True, run_multi_physics_conversion=True)


def filtered(cls, want):
    """Pass only the options this importer version accepts (field names drift between releases)."""
    names = ({f.name for f in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls)
             else set(inspect.signature(cls).parameters))
    used = {k: v for k, v in want.items() if k in names}
    print(f"{cls.__name__}: using {sorted(used)}; ignored {sorted(set(want) - set(used))}")
    return cls(**used)


def import_new_api():
    from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig
    out = MJCFImporter(filtered(MJCFImporterConfig, WANT)).import_mjcf()
    return out if isinstance(out, str) else None


def import_legacy_commands():
    import omni.kit.commands
    _, cfg = omni.kit.commands.execute("MJCFCreateImportConfig")
    for setter, val in (("set_fix_base", False), ("set_import_inertia_tensor", True), ("set_import_sites", True),
                        ("set_self_collision", False), ("set_make_default_prim", True), ("set_create_physics_scene", False)):
        if hasattr(cfg, setter): getattr(cfg, setter)(val)
    omni.kit.commands.execute("MJCFCreateAsset", mjcf_path=a.mjcf, import_config=cfg, prim_path="/microduck",
                              dest_path=target)
    return target


usd_file, used_api, errors = None, None, {}
for name, fn in (("class MJCFImporter", import_new_api), ("kit command MJCFCreateAsset", import_legacy_commands)):
    try:
        usd_file = fn() or None
        if usd_file is None:   # some versions return nothing: look for what they wrote
            hits = sorted(glob.glob(os.path.join(a.out, "**", "*.usd*"), recursive=True))
            usd_file = hits[0] if hits else None
        if usd_file and os.path.exists(usd_file): used_api = name; break
        errors[name] = "no USD written"
    except Exception as ex:
        errors[name] = f"{type(ex).__name__}: {ex}"; print(f"[{name}] failed: {errors[name]}")
if not usd_file:
    print(json.dumps(errors, indent=1)); app.close(); sys.exit("MJCF import failed with both APIs (see errors above)")

stage = Usd.Stage.Open(usd_file)
vs = stage.GetDefaultPrim().GetVariantSets() if stage.GetDefaultPrim() else None
if vs and vs.HasVariantSet("Physics"):          # 6.1 URDF importer leaves this unselected; MJCF may do the same
    vs.GetVariantSet("Physics").SetVariantSelection("physx"); stage.GetRootLayer().Save()
    stage = Usd.Stage.Open(usd_file)

roots = [pr for pr in stage.Traverse() if pr.HasAPI(UsdPhysics.ArticulationRootAPI)]
joints = {pr.GetName(): pr for pr in stage.Traverse() if pr.IsA(UsdPhysics.RevoluteJoint)}
bodies = [pr for pr in stage.Traverse() if pr.HasAPI(UsdPhysics.RigidBodyAPI)]
mass = sum((UsdPhysics.MassAPI(b).GetMassAttr().Get() or 0.0) for b in bodies if b.HasAPI(UsdPhysics.MassAPI))
names = {pr.GetName() for pr in stage.Traverse()}

# write the REAL servo gains into the USD (run_sim.py can switch to demo gains at runtime)
for j, pr in joints.items():
    if j not in REAL["max_torque"]: continue
    d = UsdPhysics.DriveAPI.Apply(pr, "angular")
    d.CreateStiffnessAttr().Set(REAL["kp"] * 3.14159265 / 180)      # USD angular drives are per degree
    d.CreateDampingAttr().Set(REAL["kd"] * 3.14159265 / 180)
    d.CreateMaxForceAttr().Set(REAL["max_torque"][j])
    PhysxSchema.PhysxJointAPI.Apply(pr).CreateArmatureAttr().Set(REAL["armature"])
stage.GetRootLayer().Save()

report = {"usd": usd_file, "api": used_api, "articulation_roots": [r.GetPath().pathString for r in roots],
          "revolute_joints": sorted(joints), "missing_actuated": sorted(set(ACTUATED) - set(joints)),
          "rigid_bodies": len(bodies), "mass_kg": round(mass, 4), "mass_ref_kg": 0.7372,
          "sites_found": {s: s in names for s in (*FEET, IMU_SITE)}, "api_errors": errors}
ok = (len(roots) == 1 and not report["missing_actuated"] and abs(mass - 0.7372) < 0.05 * 0.7372)
report["ok"] = ok
os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
json.dump(report, open(os.path.join(ROOT, "logs/import_report.json"), "w"), indent=1)
print(json.dumps(report, indent=1))
print("IMPORT", "OK" if ok else "CHECK FAILED (see report)")
if usd_file != target and os.path.exists(usd_file):
    print(f"note: USD is at {usd_file}; pass --usd to run_sim.py or update DEFAULT_USD in run_sim.py")
app.close()
sys.exit(0 if ok else 1)
