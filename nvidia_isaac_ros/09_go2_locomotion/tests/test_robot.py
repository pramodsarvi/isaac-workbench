"""Joint table vs the committed URDF (xml.etree only: no torch, no Isaac).   python3 -m pytest tests/"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from go2_locomotion import robot as R

URDF = os.path.join(ROOT, "assets/robots/go2/urdf/go2.urdf")


def test_joint_names_and_limits_match_urdf():
    u = R.parse_urdf(URDF)
    revolute = sorted(n for n, v in u.items() if v[0] == "revolute")
    assert sorted(R.JOINTS) == revolute and len(R.JOINTS) == 12
    for j in R.JOINTS:
        assert u[j][1:] == R.LIMITS[j], (j, u[j], R.LIMITS[j])


def test_links_exist():
    links = set(R.link_names(URDF))
    for b in R.FEET + R.THIGHS + R.CALVES + (R.BASE,):
        assert b in links, b


def test_default_pose_inside_limits_with_margin():
    for j, q in R.DEFAULT_POS.items():
        lo, hi = R.LIMITS[j][:2]
        # Isaac Lab soft limits = 0.9 of the range around its centre: the pose must sit inside those too
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * 0.9
        assert mid - half < q < mid + half, (j, q, lo, hi)


def test_default_pose_is_legged_gym_go2():
    assert R.DEFAULT_POS["FL_hip_joint"] == 0.1 and R.DEFAULT_POS["FR_hip_joint"] == -0.1
    assert R.DEFAULT_POS["RL_thigh_joint"] == 1.0 and R.DEFAULT_POS["FR_thigh_joint"] == 0.8
    assert all(R.DEFAULT_POS[f"{l}_calf_joint"] == -1.5 for l in R.LEGS)


def test_effort_groups_match_urdf():
    groups = R.effort_limits()
    assert groups["calf"][1] == R.LIMITS["FL_calf_joint"][2] and groups["hip_thigh"][1] == R.LIMITS["FL_hip_joint"][2]


def test_mesh_paths_relative_and_present_when_fetched():
    txt = open(URDF, encoding="utf-8").read()
    assert "package://" not in txt
    dae = os.path.join(ROOT, "assets/robots/go2/dae")
    if os.path.isdir(dae):           # fetched by tools/fetch_assets.sh (gitignored)
        import re
        for m in set(re.findall(r'filename="([^"]+)"', txt)):
            assert os.path.exists(os.path.normpath(os.path.join(os.path.dirname(URDF), m))), m


def test_one_material_per_visual():
    import xml.etree.ElementTree as ET
    for v in ET.parse(URDF).getroot().iter("visual"):
        assert len(v.findall("material")) <= 1


def test_standing_height_plausible_from_kinematics():
    """Forward kinematics of the URDF chain in the default pose: foot below hip by ~0.3 m (sanity for INIT_HEIGHT)."""
    import math, xml.etree.ElementTree as ET
    root = ET.parse(URDF).getroot()
    J = {j.get("name"): j for j in root.iter("joint")}
    def xyz(j): return [float(x) for x in j.find("origin").get("xyz").split()]
    # thigh and calf rotate about y; foot offset along -z of the calf frame (sagittal plane, FL leg)
    th, ca = R.DEFAULT_POS["FL_thigh_joint"], R.DEFAULT_POS["FL_calf_joint"]
    knee = xyz(J["FL_calf_joint"]); foot = xyz(J["FL_foot_joint"])
    def roty(v, a): return [v[0] * math.cos(a) + v[2] * math.sin(a), v[1], -v[0] * math.sin(a) + v[2] * math.cos(a)]
    p_knee = roty(knee, th); p_foot = [a + b for a, b in zip(p_knee, roty(foot, th + ca))]
    hip_z = xyz(J["FL_hip_joint"])[2] + xyz(J["FL_thigh_joint"])[2]
    stand = -(hip_z + p_foot[2]) + 0.022           # + foot sphere radius
    assert 0.25 < stand < R.INIT_HEIGHT, stand
    assert abs(stand - R.STAND_HEIGHT) < 0.04, stand


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
