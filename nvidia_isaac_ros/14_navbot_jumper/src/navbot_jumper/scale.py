"""Scale NavBot-EN01's generated model (URDF + binary STL meshes + model_info.json) and fit the jumper's actuators.
Pure Python + numpy, no Isaac Sim: CPU-testable."""
import copy, json, os, struct
import xml.etree.ElementTree as ET
import numpy as np
from navbot_jumper import spec

INERTIA_KEYS = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")


def _vec(s): return np.array([float(x) for x in s.split()])
def _fmt(v): return " ".join(f"{x:.9g}" for x in v)


def _inertia_matrix(el):
    g = {k: float(el.get(k)) for k in INERTIA_KEYS}
    return np.array([[g["ixx"], g["ixy"], g["ixz"]], [g["ixy"], g["iyy"], g["iyz"]], [g["ixz"], g["iyz"], g["izz"]]])


def _set_inertia(el, I):
    for k, (i, j) in zip(INERTIA_KEYS, ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))):
        el.set(k, f"{I[i, j]:.9g}")


def add_point_masses(mass, com, I, points):
    """Combine a body (mass, com, inertia about com) with point masses [(m, p)] -> (mass, com, inertia about new com)."""
    M = mass + sum(m for m, _ in points)
    c = (mass * com + sum(m * np.asarray(p) for m, p in points)) / M
    def shift(m, d): return m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    I2 = I + shift(mass, com - c) + sum(shift(m, np.asarray(p) - c) for m, p in points)
    return M, c, I2


def scale_urdf(xml_text, k, name="navbot_jumper"):
    """Every length * k, mass * k^3, inertia * k^5; hip/wheel limits from spec; hip actuator masses added to the base."""
    root = ET.fromstring(xml_text); root.set("name", name)
    for o in root.iter("origin"):
        if o.get("xyz"): o.set("xyz", _fmt(_vec(o.get("xyz")) * k))
    for b in root.iter("box"): b.set("size", _fmt(_vec(b.get("size")) * k))
    for c in root.iter("cylinder"):
        c.set("radius", f"{float(c.get('radius')) * k:.9g}"); c.set("length", f"{float(c.get('length')) * k:.9g}")
    for s in root.iter("sphere"): s.set("radius", f"{float(s.get('radius')) * k:.9g}")
    for link in root.iter("link"):
        inr = link.find("inertial")
        if inr is None: continue
        m = inr.find("mass"); m.set("value", f"{float(m.get('value')) * k ** 3:.9g}")
        _set_inertia(inr.find("inertia"), _inertia_matrix(inr.find("inertia")) * k ** 5)
    joints = {j.get("name"): j for j in root.iter("joint")}
    hips = []
    for n, j in joints.items():
        lim = j.find("limit")
        if n.startswith("hip_"):
            lim.set("effort", f"{spec.HIP_PEAK_TORQUE:g}"); lim.set("velocity", f"{spec.HIP_MAX_SPEED:g}")
            hips.append(_vec(j.find("origin").get("xyz")))
        elif n.startswith("wheel_"):
            lim.set("effort", f"{spec.WHEEL_PEAK_TORQUE:g}"); lim.set("velocity", "200")
    base = next(l for l in root.iter("link") if l.get("name") == "base").find("inertial")
    mass = float(base.find("mass").get("value")); com = _vec(base.find("origin").get("xyz"))
    M, c, I = add_point_masses(mass, com, _inertia_matrix(base.find("inertia")), [(spec.HIP_MASS, p) for p in hips])
    base.find("mass").set("value", f"{M:.9g}"); base.find("origin").set("xyz", _fmt(c)); _set_inertia(base.find("inertia"), I)
    return ET.tostring(root, encoding="unicode")


def scale_info(info, k, urdf_text):
    out = copy.deepcopy(info)
    for L in out["joints"].values():
        L["local0"] = [x * k for x in L["local0"]]; L["local1"] = [x * k for x in L["local1"]]
    out["wheel_radius"] = info["wheel_radius"] * k
    out["base_height_for_ground_contact"] = info["base_height_for_ground_contact"] * k
    root = ET.fromstring(urdf_text)
    masses = {l.get("name"): float(l.find("inertial/mass").get("value")) for l in root.iter("link") if l.find("inertial") is not None}
    for n, m in masses.items(): out["links"].setdefault(n, {})["mass"] = m
    out["total_mass"] = sum(masses.values()); out["scale"] = k
    out["actuators"] = {"hip_peak_torque": spec.HIP_PEAK_TORQUE, "hip_max_speed": spec.HIP_MAX_SPEED, "hip_mass": spec.HIP_MASS,
                        "hip_kp": spec.HIP_KP, "hip_kd": spec.HIP_KD, "wheel_peak_torque": spec.WHEEL_PEAK_TORQUE}
    return out


def scale_stl(src, dst, k):
    """Binary STL: scale vertices by k (normals unchanged)."""
    data = open(src, "rb").read()
    n = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + 50 * n: raise ValueError(f"{src}: not a binary STL")
    rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84).copy()
    rec["v"] *= k
    with open(dst, "wb") as f: f.write(data[:84]); f.write(rec.tobytes())


def build(src_dir, dst_dir, k=spec.SCALE):
    """src_dir = ../04_navbot_en01/assets/model -> dst_dir (navbot_jumper.urdf, meshes/, model_info.json)."""
    os.makedirs(os.path.join(dst_dir, "meshes"), exist_ok=True)
    urdf = scale_urdf(open(os.path.join(src_dir, "navbot_en01.urdf")).read(), k)
    open(os.path.join(dst_dir, "navbot_jumper.urdf"), "w").write(urdf)
    for f in os.listdir(os.path.join(src_dir, "meshes")):
        if f.lower().endswith(".stl"): scale_stl(os.path.join(src_dir, "meshes", f), os.path.join(dst_dir, "meshes", f), k)
    info = scale_info(json.load(open(os.path.join(src_dir, "model_info.json"))), k, urdf)
    json.dump(info, open(os.path.join(dst_dir, "model_info.json"), "w"), indent=1)
    return info
