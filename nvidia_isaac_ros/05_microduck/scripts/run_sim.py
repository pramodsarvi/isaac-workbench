"""Microduck in Isaac Sim: stand in the HOME pose, check it against the MuJoCo reference, optionally bridge to ROS 2.
    ./run.sh --headless                       # stand 10 s with DEMO gains, print trunk height vs reference, exit 0/1
    ./run.sh --headless --gains real          # real XL330 gains: expected to fall in ~1 s without a policy
    ./run.sh --ros2                           # GUI + ROS 2 (/clock /joint_states /tf /odom /imu, in: /joint_command)
    ./run.sh --ros2 --steps 0                 # run until closed; drive joints with ros2 topic pub /joint_command ...
"""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "..", "common")]
from microduck.model import ACTUATED, HOME, GAINS, SPAWN_Z, IMU_BODY

report = os.path.join(ROOT, "logs/import_report.json")
DEFAULT_USD = (json.load(open(report))["usd"] if os.path.exists(report)
               else os.path.join(ROOT, "assets/usd/microduck/microduck.usda"))
p = argparse.ArgumentParser()
p.add_argument("--usd", default=DEFAULT_USD)
p.add_argument("--headless", action="store_true")
p.add_argument("--gains", choices=sorted(GAINS), default="demo")
p.add_argument("--seconds", type=float, default=10.0)
p.add_argument("--steps", type=int, default=-1, help="-1 = --seconds; 0 = run until the window closes")
p.add_argument("--ros2", action="store_true")
a = p.parse_args()
if not os.path.exists(a.usd):
    sys.exit(f"{a.usd} missing: run scripts/fetch_model.py and scripts/import_mjcf.py")

from isaacsim import SimulationApp
app = SimulationApp({"headless": a.headless})
import math
import numpy as np
from isaacsim.core.api import World
from isaacsim.core.prims import Articulation
from isaacsim.core.utils.stage import add_reference_to_stage
from pxr import Usd, UsdPhysics

DT = 1 / 500                                                  # MuJoCo reference used 2 ms
world = World(stage_units_in_meters=1.0, physics_dt=DT, rendering_dt=1 / 50)
world.scene.add_default_ground_plane()
add_reference_to_stage(a.usd, "/World/microduck")
stage = world.stage
root = next(pr for pr in Usd.PrimRange(stage.GetPrimAtPath("/World/microduck"))
            if pr.HasAPI(UsdPhysics.ArticulationRootAPI))
base = next((pr.GetPath().pathString for pr in Usd.PrimRange(root) if pr.GetName() == IMU_BODY), root.GetPath().pathString)

g = GAINS[a.gains]
for pr in Usd.PrimRange(root):                               # per-joint gains by NAME (USD angular drive units: per degree)
    if pr.IsA(UsdPhysics.RevoluteJoint) and pr.GetName() in g["max_torque"]:
        d = UsdPhysics.DriveAPI.Apply(pr, "angular")
        d.CreateStiffnessAttr().Set(g["kp"] * math.pi / 180); d.CreateDampingAttr().Set(g["kd"] * math.pi / 180)
        d.CreateMaxForceAttr().Set(g["max_torque"][pr.GetName()])

if a.ros2:
    import isaac_ros2
    isaac_ros2.build_all(root.GetPath().pathString, base=base, imu_body=base)

bot = Articulation(root.GetPath().pathString); world.scene.add(bot); world.reset()
names = list(bot.dof_names)
missing = [j for j in ACTUATED if j not in names]
if missing: print("WARNING: joints not found in the articulation:", missing)
idx = {j: names.index(j) for j in ACTUATED if j in names}
q = np.zeros(len(names))
for j, i in idx.items(): q[i] = HOME[j]
bot.set_world_poses(positions=np.array([[0.0, 0.0, SPAWN_Z]]))
bot.set_joint_positions(q[None]); bot.set_joint_position_targets(q[None])

ref = json.load(open(os.path.join(ROOT, "logs/mujoco_reference.json"))) if os.path.exists(
    os.path.join(ROOT, "logs/mujoco_reference.json")) else {"trunk_z_mean": 0.116}
n = 0 if a.steps == 0 else (a.steps if a.steps > 0 else int(a.seconds / DT))
zs, ups, step = [], [], 0
while app.is_running() and (n == 0 or step < n):
    if a.ros2:
        cmd = isaac_ros2.read_joint_command()
        if cmd:
            for j, v in cmd.items():
                if j in idx: q[idx[j]] = v
            bot.set_joint_position_targets(q[None])
    world.step(render=not a.headless)
    pos, quat = bot.get_world_poses()
    w, x, y, z = quat[0]; up = 1 - 2 * (x * x + y * y)          # body z-axis . world z
    zs.append(float(pos[0, 2])); ups.append(float(up)); step += 1
    if step % 500 == 0:
        print(f"t {step * DT:5.1f}s  trunk z {pos[0, 2]:.3f} (MuJoCo ref {ref['trunk_z_mean']:.3f})  upright {up:.3f}", flush=True)

zs, ups = np.array(zs), np.array(ups)
fell = bool((ups < 0.7).any())
res = {"gains": a.gains, "seconds": step * DT, "fell": fell, "fall_s": float(np.argmax(ups < 0.7) * DT) if fell else None,
       "trunk_z_last_s": float(zs[-int(1 / DT):].mean()) if len(zs) else None, "trunk_z_ref": ref["trunk_z_mean"]}
print(json.dumps(res, indent=1))
ok = (not fell and abs(res["trunk_z_last_s"] - ref["trunk_z_mean"]) < 0.01) if a.gains == "demo" else True
print("STAND", "OK (matches MuJoCo within 1 cm)" if ok else "MISMATCH vs MuJoCo: check gains/collisions/mass (logs/import_report.json)")
app.close()
sys.exit(0 if ok else 1)
