"""CPU self-check of assets/model: parse the URDF, drive the hip through its range using kinematics.py, and verify that
the loop-closing point P computed through the calf chain equals P through the rod chain, for both legs.
    python scripts/check_model.py"""
import json, os, sys, xml.etree.ElementTree as ET
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
from navbot_en01 import kinematics as kin
M = os.path.join(ROOT, "assets/model")
info = json.load(open(os.path.join(M, "model_info.json")))
J = {}
for j in ET.parse(os.path.join(M, "navbot_en01.urdf")).getroot().iter("joint"):
    J[j.get("name")] = (j.find("parent").get("link"), j.find("child").get("link"),
                        np.array(j.find("origin").get("xyz").split(), float), np.array(j.find("axis").get("xyz").split(), float))
def rot(axis, ang):
    ax = axis / np.linalg.norm(axis); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
worst = 0.0
lo, hi = info["hip_limits"]
for s in "lr":
    for th in np.linspace(lo, hi, 25):
        f = kin.fk(th); assert f["ok"], (s, th)
        phi = f["phi"]; rho = np.arctan2(*(f["P"] - kin.B)[::-1]) - np.arctan2(*(kin.P0 - kin.B)[::-1])
        # ang in kinematics.py is CCW in (x,z); URDF axis is (0,-1,0) so joint angle == kinematics angle
        o_h, Rh = J[f"hip_{s}"][2], rot(J[f"hip_{s}"][3], th)
        o_k, Rk = o_h + Rh @ J[f"knee_{s}"][2], Rh @ rot(J[f"knee_{s}"][3], phi - th)
        loop = info["joints"][f"loop_{s}"]
        P_calf = o_k + Rk @ np.array(loop["local1"])
        o_r, Rr = J[f"rod_{s}"][2], rot(J[f"rod_{s}"][3], rho)
        P_rod = o_r + Rr @ np.array(loop["local0"])
        worst = max(worst, np.abs(P_calf - P_rod).max())
        W = o_k + Rk @ J[f"wheel_{s}"][2]          # wheel axle through the URDF chain vs kinematics.py (x,z plane)
        worst = max(worst, abs(W[0] - f["W"][0]), abs(W[2] - f["W"][1]))
print(f"max loop-closure error across hip range, both legs: {worst*1e6:.3f} um   (hip limits deg {np.degrees(info['hip_limits']).round(1)})")
print(f"total mass {info['total_mass']:.3f} kg; wheel radius {info['wheel_radius']*1e3:.1f} mm; "
      f"base height with wheels on ground (hip=0): {info['base_height_for_ground_contact']*1e3:.1f} mm")
assert worst < 1e-6
