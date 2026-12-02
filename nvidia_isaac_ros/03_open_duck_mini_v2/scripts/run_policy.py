"""Drive the duck in plain Isaac Sim (no Isaac Lab) with the trained walking policy.
    python scripts/run_policy.py --cmd 0.15 0 0                 # fixed velocity command (vx vy wz)
    python scripts/run_policy.py --ros2                          # command from /cmd_vel, publishes /joint_states
    python scripts/run_policy.py --headless --seconds 20
Obs/action layout and gains mirror src/open_duck_mini/lab_env.py (50 Hz policy, 200 Hz physics, action scale 0.3)."""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument("--usd", default=os.path.join(ROOT, "assets/usd/open_duck_mini/robot/robot.usda"))
p.add_argument("--policy", default=os.path.join(ROOT, "policies/policy.pt"))
p.add_argument("--cmd", type=float, nargs=3, default=[0.15, 0.0, 0.0])
p.add_argument("--seconds", type=float, default=30.0)
p.add_argument("--headless", action="store_true"); p.add_argument("--ros2", action="store_true")
a = p.parse_args()

from isaacsim import SimulationApp
app = SimulationApp({"headless": a.headless})
import numpy as np, torch
from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.prims import Articulation
from pxr import Usd, UsdPhysics
from open_duck_mini import tricks as T
from open_duck_mini.ppo import ActorCritic, Normalizer, Policy

LEG = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
       "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle"]
SCALE, DECIM, MAX_TORQUE = 0.3, 4, 3.5
D, A = 3 + 3 + 3 + 3 + 3 * len(LEG), len(LEG)

pol = Policy(ActorCritic(D, A), Normalizer(D)); pol.load_state_dict(torch.load(a.policy, map_location="cpu")); pol.eval()

world = World(stage_units_in_meters=1.0, physics_dt=1 / 200, rendering_dt=1 / 50)
world.scene.add_default_ground_plane()
add_reference_to_stage(a.usd, "/World/duck")
root = next(pr for pr in Usd.PrimRange(world.stage.GetPrimAtPath("/World/duck")) if pr.HasAPI(UsdPhysics.ArticulationRootAPI))
for pr in Usd.PrimRange(root):
    if pr.IsA(UsdPhysics.RevoluteJoint):
        d = UsdPhysics.DriveAPI.Get(pr, "angular")
        d.CreateStiffnessAttr(6.0); d.CreateDampingAttr(0.2); d.CreateMaxForceAttr(MAX_TORQUE)
if a.ros2:
    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("isaacsim.ros2.bridge"); import ros2_graph
    ros2_graph.build(root.GetPath().pathString); ros2_graph.build_cmdvel()

duck = Articulation(root.GetPath().pathString); world.scene.add(duck); world.reset()
names = list(duck.dof_names)
leg = [names.index(j) for j in LEG]
default = np.zeros(len(names)); default[[names.index(j) for j in T.JOINTS]] = T.targets("stand", 99)
duck.set_world_poses(positions=np.array([[0, 0, 0.17]]))
duck.set_joint_positions(default[None]); duck.set_joint_position_targets(default[None])

def rot_inv(q, v):  # rotate world vector v into body frame; q = (w,x,y,z)
    w, xyz = q[0], q[1:]
    t = 2 * np.cross(xyz, v)
    return v - w * t + np.cross(xyz, t)

last = np.zeros(A); cmd = np.array(a.cmd, dtype=np.float32); step = 0
total = int(a.seconds * 200)
while app.is_running() and step < total:
    if step % DECIM == 0:
        if a.ros2: cmd = np.array(ros2_graph.read_cmdvel(), dtype=np.float32)
        pos, quat = duck.get_world_poses(); q = quat[0]
        vel = duck.get_velocities()[0]
        q_j = duck.get_joint_positions()[0]; qd_j = duck.get_joint_velocities()[0]
        obs = np.concatenate([rot_inv(q, vel[:3]), rot_inv(q, vel[3:]), rot_inv(q, np.array([0, 0, -1.0])), cmd,
                              q_j[leg] - default[leg], qd_j[leg] * 0.05, last]).astype(np.float32)
        with torch.no_grad(): act = pol(torch.from_numpy(obs)[None])[0].clamp(-1, 1).numpy()
        last = act; tgt = default.copy(); tgt[leg] += SCALE * act
        duck.set_joint_position_targets(tgt[None])
        if step % 200 == 0: print(f"t={step/200:5.1f}s z={pos[0][2]:.3f} vx={obs[0]:+.3f} cmd={cmd}", flush=True)
    world.step(render=not a.headless); step += 1
app.close()
