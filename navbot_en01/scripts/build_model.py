"""Build the NavBot-EN01 robot (URDF + STL meshes + model_info.json) from the upstream CAD.

The upstream repo (github.com/fuwei007/Navbot-EN01) has no license file, so its CAD and meshes are NOT copied into this
repo: this script downloads it to a cache dir and derives everything locally into assets/model/ (git-ignored).

    pip install cadquery-ocp numpy            # CPU only, no GPU or Isaac Sim needed
    python scripts/build_model.py [--src DIR_WITH_Navbot-EN01_clone]

CAD frame: mm, Y up, Z lateral.  Robot frame (ROS): m, X forward, Y left, Z up  ->  (x,y,z)_robot = (x_c, -(z_c-32), y_c).
Joint order per side s in {l, r}: hip_s (servo, driven), knee_s (passive), rod_s (passive), wheel_s (driven);
the loop-closing joint rod_s<->calf_s at point P is added in USD by import_urdf.py (URDF cannot express loops).
Masses use per-material density ESTIMATES (the CAD has no mass data) -- weigh the real robot and edit DENSITY.
"""
import argparse, json, os, subprocess, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from navbot_en01 import kinematics as kin

from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool
from OCP.TDF import TDF_Label, TDF_ChildIterator
from OCP.TDataStd import TDataStd_Name
from OCP.IFSelect import IFSelect_RetDone
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.TopLoc import TopLoc_Location
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.StlAPI import StlAPI_Writer
from OCP.TopoDS import TopoDS_Compound
from OCP.BRep import BRep_Builder
from OCP.gp import gp_Trsf

ap = argparse.ArgumentParser()
ap.add_argument("--src", default=os.path.expanduser("~/.cache/navbot_en01_src"))
ap.add_argument("--out", default=os.path.join(ROOT, "assets/model"))
a = ap.parse_args()
step_rel = "Hardware/RebotModel/OriginalRobotModel.stp"
if not os.path.exists(os.path.join(a.src, step_rel)):
    subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/fuwei007/Navbot-EN01.git", a.src])
os.makedirs(os.path.join(a.out, "meshes"), exist_ok=True)

# ---- read STEP: parts with world placement -------------------------------------------------------------------
doc = TDocStd_Document(TCollection_ExtendedString("d"))
rd = STEPCAFControl_Reader(); rd.SetNameMode(True)
assert rd.ReadFile(os.path.join(a.src, step_rel)) == IFSelect_RetDone; rd.Transfer(doc)
st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

def kids(l):
    it, res = TDF_ChildIterator(l), []
    while it.More(): res.append(it.Value()); it.Next()
    return res
def nm(l):
    t = TDataStd_Name(); return t.Get().ToExtString() if l.FindAttribute(TDataStd_Name.GetID_s(), t) else ""
parts = []
def walk(l, loc):
    if XCAFDoc_ShapeTool.IsAssembly_s(l):
        for c in kids(l):
            if XCAFDoc_ShapeTool.IsComponent_s(c):
                ref = TDF_Label(); XCAFDoc_ShapeTool.GetReferredShape_s(c, ref)
                walk(ref, loc.Multiplied(XCAFDoc_ShapeTool.GetLocation_s(c)))
    else:
        parts.append((nm(l), XCAFDoc_ShapeTool.GetShape_s(l).Moved(loc)))
root = next(l for l in kids(st.Label()) if st.IsTopLevel(l) and XCAFDoc_ShapeTool.IsAssembly_s(l) and "V2.2" in nm(l))
walk(root, TopLoc_Location())
print(len(parts), "parts")

# ---- classify -------------------------------------------------------------------------------------------------
DENSITY = {  # kg/mm^3 ESTIMATES
    "pla": 1.24e-6, "motor": 4.5e-6, "battery": 2.3e-6, "electronics": 3.5e-6, "default_body": 2.0e-6}
def density(n):
    if "2208" in n and "轮胎" not in n: return DENSITY["motor"]
    if "电池" in n: return DENSITY["battery"]
    if any(k in n for k in ("PCB", "AS5600", "舵机驱动板", "STS", "电机")): return DENSITY["electronics"]
    if "轮胎" in n: return 1.1e-6
    return DENSITY["pla"] if any(k in n for k in ("大腿", "小腿", "舵盘")) else DENSITY["default_body"]
def com(shp):
    g = GProp_GProps(); BRepGProp.VolumeProperties_s(shp, g); c = g.CentreOfMass(); return np.array([c.X(), c.Y(), c.Z()]), g.Mass()
def link_of(n, z):
    side = "l" if z < 32 else "r"
    if "大腿" in n or "舵盘" in n: return "thigh_" + side
    if "小腿副拉杆" in n: return "rod_" + side
    if "小腿_2208" in n or "BASE" in n or "AS5600" in n: return "calf_" + side
    if "OUTRUNNER" in n or "轮胎" in n: return "wheel_" + side
    return "base"
groups = {}
for n, shp in parts:
    c, vol = com(shp)
    if vol <= 0: continue
    groups.setdefault(link_of(n, c[2]), []).append((n, shp, c, vol))
print({k: len(v) for k, v in groups.items()})

# ---- link frames (CAD coords, mm) ------------------------------------------------------------------------------
def zc(g): return sum(c[2] * v for _, _, c, v in groups[g]) / sum(v for *_, v in groups[g])
Sx, Bx, Kx, Px, Wx = [p / kin.MM for p in (kin.S, kin.B, kin.K0, kin.P0, kin.W0)]
origin_c = {"base": np.array([0.0, 0.0, 32.0])}
for s in "lr":
    origin_c[f"thigh_{s}"] = np.array([*Sx, zc(f"thigh_{s}")])
    origin_c[f"calf_{s}"] = np.array([*Kx, zc(f"calf_{s}")])
    origin_c[f"wheel_{s}"] = np.array([*Wx, zc(f"wheel_{s}")])
    origin_c[f"rod_{s}"] = np.array([*Bx, zc(f"rod_{s}")])
Mrot = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]])          # CAD -> robot axes
def to_robot(v): return Mrot @ v * 1e-3                        # relative vector, mm -> m

def trsf(origin):  # CAD shape -> link frame, metres
    t = gp_Trsf(); m = Mrot; o = -(m @ origin)
    t.SetValues(m[0, 0], m[0, 1], m[0, 2], o[0], m[1, 0], m[1, 1], m[1, 2], o[1], m[2, 0], m[2, 1], m[2, 2], o[2])
    sc = gp_Trsf(); sc.SetScaleFactor(1e-3); return sc.Multiplied(t)

info = {"links": {}, "joints": {}}
inertial = {}
for g, items in groups.items():
    tot = GProp_GProps()
    for n, shp, c, vol in items:
        p = GProp_GProps(); BRepGProp.VolumeProperties_s(shp, p); tot.Add(p, density(n))
    mass = tot.Mass(); cc = tot.CentreOfMass(); c = np.array([cc.X(), cc.Y(), cc.Z()])
    I = np.array([[tot.MatrixOfInertia().Value(i + 1, j + 1) for j in range(3)] for i in range(3)]) * 1e-6  # kg mm^2 -> kg m^2
    Ir = Mrot @ I @ Mrot.T
    inertial[g] = (mass, to_robot(c - origin_c[g]), Ir)
    # visual mesh: all parts, link frame
    comp = TopoDS_Compound(); b = BRep_Builder(); b.MakeCompound(comp)
    T = trsf(origin_c[g])
    for n, shp, _, _ in items: b.Add(comp, BRepBuilderAPI_Transform(shp, T, True).Shape())
    BRepMesh_IncrementalMesh(comp, 0.0004, False, 0.3, True)
    w = StlAPI_Writer(); w.ASCIIMode = False; w.Write(comp, os.path.join(a.out, "meshes", g + ".stl"))
    info["links"][g] = {"mass": mass, "n_parts": len(items)}
print("total mass kg: %.3f" % sum(v["mass"] for v in info["links"].values()))

# ---- URDF -----------------------------------------------------------------------------------------------------
lo, hi = kin.feasible_range()
margin = np.radians(2.0); hip_lo, hip_hi = float(lo + margin), float(hi - margin)
def f(v): return " ".join(f"{x:.6g}" for x in v)
def link_xml(g, collision):
    m, c, I = inertial[g]
    s = (f'  <link name="{g}">\n    <inertial><origin xyz="{f(c)}"/><mass value="{m:.6g}"/>'
         f'<inertia ixx="{I[0,0]:.6g}" ixy="{I[0,1]:.6g}" ixz="{I[0,2]:.6g}" iyy="{I[1,1]:.6g}" iyz="{I[1,2]:.6g}" izz="{I[2,2]:.6g}"/></inertial>\n'
         f'    <visual><geometry><mesh filename="meshes/{g}.stl"/></geometry></visual>\n')
    if collision: s += collision
    return s + "  </link>\n"
wheel_col = (f'    <collision><origin rpy="1.5707963 0 0"/><geometry><cylinder radius="{kin.WHEEL_RADIUS}" length="{kin.WHEEL_WIDTH}"/></geometry></collision>\n')
# body collision: box from the body parts' bounding extent (robot frame, link coords)
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
bb = Bnd_Box()
for _, shp, _, _ in groups["base"]: BRepBndLib.Add_s(BRepBuilderAPI_Transform(shp, trsf(origin_c["base"]), True).Shape(), bb)
lo_b, hi_b = np.array([bb.CornerMin().X(), bb.CornerMin().Y(), bb.CornerMin().Z()]), np.array([bb.CornerMax().X(), bb.CornerMax().Y(), bb.CornerMax().Z()])
box_c, box_s = (lo_b + hi_b) / 2, hi_b - lo_b
body_col = f'    <collision><origin xyz="{f(box_c)}"/><geometry><box size="{f(box_s)}"/></geometry></collision>\n'

x = ['<?xml version="1.0"?>', '<robot name="navbot_en01">', link_xml("base", body_col).rstrip("\n")]
def joint(name, typ, parent, child, axis, limit=None, effort=None, velocity=None):
    o = to_robot(origin_c[child] - origin_c[parent])
    s = f'  <joint name="{name}" type="{typ}"><parent link="{parent}"/><child link="{child}"/><origin xyz="{f(o)}"/><axis xyz="{f(axis)}"/>'
    if typ == "revolute": s += f'<limit lower="{limit[0]:.6g}" upper="{limit[1]:.6g}" effort="{effort}" velocity="{velocity}"/>'
    else: s += f'<limit effort="{effort}" velocity="{velocity}"/>'
    return s + "</joint>"
AX = (0, -1, 0)   # +angle = CCW in the x-z plane (matches kinematics.py); wheel +angle about +y rolls the robot forward
for s in "lr":
    for g in (f"thigh_{s}", f"calf_{s}", f"rod_{s}"): x.append(link_xml(g, "").rstrip("\n"))
    x.append(link_xml(f"wheel_{s}", wheel_col).rstrip("\n"))
    x += [joint(f"hip_{s}", "revolute", "base", f"thigh_{s}", AX, (hip_lo, hip_hi), 0.45, 8.0),
          joint(f"knee_{s}", "revolute", f"thigh_{s}", f"calf_{s}", AX, (-3.14, 3.14), 0.01, 20.0),
          joint(f"rod_{s}", "revolute", "base", f"rod_{s}", AX, (-3.14, 3.14), 0.01, 20.0),
          joint(f"wheel_{s}", "continuous", f"calf_{s}", f"wheel_{s}", (0, 1, 0), None, 0.1, 100.0)]
x.append("</robot>")
open(os.path.join(a.out, "navbot_en01.urdf"), "w").write("\n".join(x) + "\n")

# loop-closure data: point P expressed in the rod and calf link frames
for s in "lr":
    P_w = np.array([*Px, zc(f"rod_{s}")])        # pivot point, lateral = rod's plane
    info["joints"][f"loop_{s}"] = {"body0": f"rod_{s}", "local0": to_robot(P_w - origin_c[f"rod_{s}"]).tolist(),
                                   "body1": f"calf_{s}", "local1": to_robot(P_w - origin_c[f"calf_{s}"]).tolist(), "axis": list(AX)}
info.update(hip_limits=[hip_lo, hip_hi], wheel_radius=kin.WHEEL_RADIUS,
            base_height_for_ground_contact=float(-(to_robot(origin_c["wheel_l"] - origin_c["base"])[2]) + kin.WHEEL_RADIUS),
            total_mass=sum(v["mass"] for v in info["links"].values()))
json.dump(info, open(os.path.join(a.out, "model_info.json"), "w"), indent=1)
print("wrote", a.out, " hip limits deg:", np.degrees([hip_lo, hip_hi]).round(1), " body box m:", box_s.round(3))
