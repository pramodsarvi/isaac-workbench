"""Unitree Go2 joint table, nominal standing pose and actuator gains. Pure Python (no torch, no Isaac): CPU-testable.

Joint names, limits and effort/velocity caps are the ones in assets/robots/go2/urdf/go2.urdf
(unitreerobotics/unitree_ros @ de7f712, robots/go2_description); tests/test_robot.py re-parses the URDF and checks them.

Order used everywhere in this project (actions, obs): leg-major FL, FR, RL, RR, each hip, thigh, calf.
NOTE: the Unitree SDK (unitree_sdk2 LowCmd motor index) uses FR, FL, RR, RL. Always map by NAME when deploying.

Standing pose: unitree_rl_gym legged_gym/envs/go2/go2_config.py (BSD-3), identical in Isaac Lab's UNITREE_GO2_CFG
(isaaclab_assets/robots/unitree.py): hip +-0.1 (left +, right -), front thigh 0.8, rear thigh 1.0, calf -1.5 rad,
base spawned at z = 0.42 m (legged_gym) / 0.40 m (Isaac Lab).
Gains: Isaac Lab's Go2 actuator (DCMotor kp 25, kd 0.5, 23.5 N*m saturation) as a PhysX implicit PD; legged_gym uses
kp 20, kd 0.5. Action scale 0.25 rad (both). Effort caps here come from the URDF (23.7 hip/thigh, 45.43 calf)."""
LEGS = ("FL", "FR", "RL", "RR")
PARTS = ("hip", "thigh", "calf")
JOINTS = tuple(f"{l}_{p}_joint" for l in LEGS for p in PARTS)          # 12, leg-major
FEET = tuple(f"{l}_foot" for l in LEGS)                                # fixed-joint links (dont_collapse in URDF)
THIGHS = tuple(f"{l}_thigh" for l in LEGS)
CALVES = tuple(f"{l}_calf" for l in LEGS)
BASE = "base"

# URDF <limit lower upper effort velocity> (rad, rad, N*m, rad/s)
LIMITS = {}
for _l in LEGS:
    LIMITS[f"{_l}_hip_joint"] = (-1.0472, 1.0472, 23.7, 30.1)
    LIMITS[f"{_l}_thigh_joint"] = ((-1.5708, 3.4907) if _l[0] == "F" else (-0.5236, 4.5379)) + (23.7, 30.1)
    LIMITS[f"{_l}_calf_joint"] = (-2.7227, -0.83776, 45.43, 15.70)


def _default(j):
    leg, part = j.split("_")[0], j.split("_")[1]
    if part == "hip": return 0.1 if leg[1] == "L" else -0.1
    if part == "thigh": return 0.8 if leg[0] == "F" else 1.0
    return -1.5


DEFAULT_POS = {j: _default(j) for j in JOINTS}
INIT_HEIGHT = 0.42            # m, base origin above ground at spawn (drops ~0.1 m onto its feet; standing ~0.30-0.33)
STAND_HEIGHT = 0.32           # m, approximate settled base height in the standing pose (used only for sanity checks)
KP, KD = 25.0, 0.5            # N*m/rad, N*m*s/rad
ACTION_SCALE = 0.25           # rad per unit action
ARMATURE = 0.01               # kg*m^2 reflected rotor inertia (estimate; URDF has none) - tune / randomise later


def default_vector():
    return [DEFAULT_POS[j] for j in JOINTS]


def effort_limits():
    """{group regex: cap} for Isaac Lab actuator groups."""
    return {"hip_thigh": ([".*_hip_joint", ".*_thigh_joint"], 23.7, 30.1), "calf": ([".*_calf_joint"], 45.43, 15.70)}


def parse_urdf(path):
    """{joint name: (type, lower, upper, effort, velocity)} for every joint in a URDF (xml.etree; no ROS)."""
    import xml.etree.ElementTree as ET
    out = {}
    for j in ET.parse(path).getroot().iter("joint"):
        lim = j.find("limit")
        vals = tuple(float(lim.get(k)) for k in ("lower", "upper", "effort", "velocity")) if lim is not None else (None,) * 4
        out[j.get("name")] = (j.get("type"),) + vals
    return out


def link_names(path):
    import xml.etree.ElementTree as ET
    return [l.get("name") for l in ET.parse(path).getroot().iter("link")]
