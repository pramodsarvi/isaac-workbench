"""MJCF -> USD for the Crazyflie 2 with Isaac Sim 6.1's MJCF importer (same pattern as
05_microduck/scripts/import_mjcf.py: new MJCFImporter class first, deprecated MJCFCreateAsset command as fallback,
options filtered to what the installed importer accepts). NOT RUN YET (written on a Mac without Isaac Sim).
    python tools/import_mjcf.py            # -> assets/usd/crazyflie/cf2.usda + logs/import_report.json
cf2.xml has one body with a freejoint and no joints, so the result should be a single rigid body (mass 0.027 kg).
The MJCF <actuator>s (body thrust / moments) have no USD equivalent and are ignored; sim_env.py applies the
wrench itself. If the importer adds an ArticulationRootAPI to the lone body we remove it (a 1-link articulation
would force the articulation view API; a plain rigid body is what RigidPrim expects)."""
import argparse, dataclasses, glob, inspect, json, os, shutil, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from crazyflie_swarm import params as P

p = argparse.ArgumentParser()
p.add_argument("--mjcf", default=os.path.join(ROOT, "assets/robots/crazyflie/cf2.xml"))
p.add_argument("--out", default=os.path.join(ROOT, "assets/usd/crazyflie"))
p.add_argument("--keep-articulation", action="store_true", help="do not strip ArticulationRootAPI")
a = p.parse_args()

from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from isaacsim.core.utils.extensions import enable_extension
for e in ("omni.scene.optimizer.core", "isaacsim.robot.schema", "isaacsim.asset.importer.mjcf"):
    try: enable_extension(e)
    except Exception as ex: print("extension", e, "not enabled:", ex)
app.update()
from pxr import Usd, UsdPhysics, Gf

shutil.rmtree(a.out, ignore_errors=True); os.makedirs(a.out)
target = os.path.join(a.out, "cf2.usda")
WANT = dict(mjcf_path=a.mjcf, usd_path=a.out, import_scene=False, merge_mesh=False, collision_from_visuals=False,
            allow_self_collision=False, fix_base=False, run_asset_transformer=True, run_multi_physics_conversion=True)


def filtered(cls, want):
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
                        ("set_make_default_prim", True), ("set_create_physics_scene", False)):
        if hasattr(cfg, setter): getattr(cfg, setter)(val)
    omni.kit.commands.execute("MJCFCreateAsset", mjcf_path=a.mjcf, import_config=cfg, prim_path="/cf2",
                              dest_path=target)
    return target


usd_file, used_api, errors = None, None, {}
for name, fn in (("class MJCFImporter", import_new_api), ("kit command MJCFCreateAsset", import_legacy_commands)):
    try:
        usd_file = fn() or None
        if usd_file is None:
            hits = sorted(glob.glob(os.path.join(a.out, "**", "*.usd*"), recursive=True))
            usd_file = hits[0] if hits else None
        if usd_file and os.path.exists(usd_file): used_api = name; break
        errors[name] = "no USD written"
    except Exception as ex:
        errors[name] = f"{type(ex).__name__}: {ex}"; print(f"[{name}] failed: {errors[name]}")
if not usd_file:
    print(json.dumps(errors, indent=1)); app.close(); sys.exit("MJCF import failed with both APIs")

stage = Usd.Stage.Open(usd_file)
dp = stage.GetDefaultPrim()
vs = dp.GetVariantSets() if dp else None
if vs and vs.HasVariantSet("Physics"):
    vs.GetVariantSet("Physics").SetVariantSelection("physx"); stage.GetRootLayer().Save(); stage = Usd.Stage.Open(usd_file)

bodies = [pr for pr in stage.Traverse() if pr.HasAPI(UsdPhysics.RigidBodyAPI)]
stripped = []
if not a.keep_articulation:
    for pr in stage.Traverse():
        if pr.HasAPI(UsdPhysics.ArticulationRootAPI):
            pr.RemoveAPI(UsdPhysics.ArticulationRootAPI); stripped.append(pr.GetPath().pathString)
# make mass/inertia exactly the identified values (importer may recompute from collision meshes)
for b in bodies:
    m = UsdPhysics.MassAPI.Apply(b)
    m.CreateMassAttr().Set(P.MASS)
    m.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*[float(x) for x in P.INERTIA.diagonal()]))
    m.CreateCenterOfMassAttr().Set(Gf.Vec3f(0, 0, 0))
stage.GetRootLayer().Save()

report = {"usd": usd_file, "api": used_api, "rigid_bodies": [b.GetPath().pathString for b in bodies],
          "articulation_roots_removed": stripped, "mass_kg": P.MASS, "api_errors": errors,
          "default_prim": dp.GetPath().pathString if dp else None}
report["ok"] = len(bodies) == 1
os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
json.dump(report, open(os.path.join(ROOT, "logs/import_report.json"), "w"), indent=1)
print(json.dumps(report, indent=1)); print("IMPORT", "OK" if report["ok"] else "CHECK FAILED")
if usd_file != target: print(f"note: USD is at {usd_file}; pass --usd to run_sim.py")
app.close()
sys.exit(0 if report["ok"] else 1)
