"""CPU tests of the model scaling (no Isaac Sim). Needs numpy (+ torch for the leg-table test)."""
import os, struct, tempfile
import xml.etree.ElementTree as ET
import numpy as np, pytest
from navbot_jumper import scale, spec

URDF = """<robot name="t"><link name="base"><inertial><origin xyz="0.01 0 0.02"/><mass value="0.1"/>
<inertia ixx="1e-5" ixy="0" ixz="0" iyy="2e-5" iyz="0" izz="3e-5"/></inertial>
<collision><origin xyz="0 0 0.01"/><geometry><box size="0.1 0.1 0.05"/></geometry></collision></link>
<link name="wheel_l"><inertial><origin xyz="0 0 0"/><mass value="0.03"/><inertia ixx="4e-6" ixy="0" ixz="0" iyy="7e-6" iyz="0" izz="4e-6"/></inertial>
<collision><geometry><cylinder radius="0.0185" length="0.013"/></geometry></collision></link>
<joint name="hip_l" type="revolute"><parent link="base"/><child link="wheel_l"/><origin xyz="-0.005 0.04 0.015"/><axis xyz="0 -1 0"/>
<limit lower="-0.7" upper="0.17" effort="0.45" velocity="8.0"/></joint></robot>"""


def test_lengths_masses_inertia_scale():
    k = 2.0; r = ET.fromstring(scale.scale_urdf(URDF, k))
    assert float(r.find(".//cylinder").get("radius")) == pytest.approx(0.037)
    assert [float(x) for x in r.find(".//box").get("size").split()] == pytest.approx([0.2, 0.2, 0.1])
    w = next(l for l in r.iter("link") if l.get("name") == "wheel_l").find("inertial")
    assert float(w.find("mass").get("value")) == pytest.approx(0.03 * 8)
    assert float(w.find("inertia").get("iyy")) == pytest.approx(7e-6 * 32)
    j = r.find(".//joint/origin"); assert [float(x) for x in j.get("xyz").split()] == pytest.approx([-0.01, 0.08, 0.03])
    lim = r.find(".//joint/limit"); assert float(lim.get("effort")) == spec.HIP_PEAK_TORQUE
    assert float(lim.get("velocity")) == spec.HIP_MAX_SPEED


def test_hip_actuator_mass_added_to_base_with_parallel_axis():
    r = ET.fromstring(scale.scale_urdf(URDF, 2.0))
    b = next(l for l in r.iter("link") if l.get("name") == "base").find("inertial")
    assert float(b.find("mass").get("value")) == pytest.approx(0.1 * 8 + spec.HIP_MASS)
    # inertia must stay symmetric positive-definite and grow
    I = scale._inertia_matrix(b.find("inertia")); assert np.all(np.linalg.eigvalsh(I) > 0)
    assert I[0, 0] > 1e-5 * 32


def test_point_mass_combination_matches_direct_sum():
    M, c, I = scale.add_point_masses(1.0, np.zeros(3), np.zeros((3, 3)), [(1.0, np.array([2.0, 0, 0]))])
    assert M == 2.0 and c == pytest.approx([1, 0, 0])
    assert I[1, 1] == pytest.approx(2.0) and I[0, 0] == pytest.approx(0.0)   # two unit masses 1 m from the com


def test_stl_scaling_roundtrip():
    tri = np.array([[0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0]], dtype="<f4")
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "a.stl"), os.path.join(d, "b.stl")
        with open(src, "wb") as f: f.write(b"\0" * 80 + struct.pack("<I", 1) + tri.tobytes() + b"\0\0")
        scale.scale_stl(src, dst, 2.0)
        v = np.frombuffer(open(dst, "rb").read(), dtype="<f4", count=12, offset=84)
        assert v[3:].tolist() == [0, 0, 0, 2, 0, 0, 0, 2, 0]; assert v[:3].tolist() == [0, 0, 1]


def test_leg_tables_scale_lengths_not_angles():
    torch = pytest.importorskip("torch")
    from navbot_jumper.legs import LegTables
    from navbot_en01.tables import LegTables as Base
    t, b = LegTables(), Base("cpu")
    assert t.lmin == pytest.approx(2 * b.lmin) and t.lmax == pytest.approx(2 * b.lmax)
    th, kn, rd, wz = t.joints_for_length(torch.tensor([spec.LEG_NOMINAL]))
    th0, kn0, rd0, wz0 = b.joints_for_length(torch.tensor([spec.LEG_NOMINAL / 2]))
    assert float(th) == pytest.approx(float(th0)) and float(wz) == pytest.approx(2 * float(wz0))
    assert spec.LEG_MIN >= t.lmin - 1e-6 and spec.LEG_MAX <= t.lmax + 1e-6


def test_real_model_if_built():
    src = os.path.join(spec.SRC_PROJECT, "assets", "model", "navbot_en01.urdf")
    if not os.path.exists(src): pytest.skip("04 model not built on this machine")
    with tempfile.TemporaryDirectory() as d:
        info = scale.build(os.path.dirname(src), d)
        assert info["wheel_radius"] == pytest.approx(0.037)
        assert 3.0 < info["total_mass"] < 3.8                    # 0.35 kg * 8 + 2 x 0.35 kg hip actuators
        assert info["joints"]["loop_l"]["local0"][0] == pytest.approx(2 * 0.0422)
