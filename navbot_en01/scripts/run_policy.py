"""Run the trained policy in plain Isaac Sim (no Isaac Lab), with optional ROS 2 /cmd_vel.
    python scripts/run_policy.py --cmd 0.2 0 0.065        # vx [m/s], yaw rate [rad/s], leg length [m]
    python scripts/run_policy.py --ros2 --leg 0.065       # vx, yaw from /cmd_vel; also /joint_states + /tf
Obs/action layout mirrors src/navbot_en01/lab_env.py (50 Hz policy, 200 Hz physics)."""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
p.add_argument("--usd", default=os.path.join(ROOT, "assets/usd/navbot_en01/navbot_en01/navbot_en01.usda"))
p.add_argument("--policy", default=os.path.join(ROOT, "policies/policy.pt"))
p.add_argument("--cmd", type=float, nargs=3, default=[0.2, 0.0, 0.065]); p.add_argument("--leg", type=float, default=None)
p.add_argument("--seconds", type=float, default=30.0); p.add_argument("--headless", action="store_true")
p.add_argument("--ros2", action="store_true")
a = p.parse_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": a.headless})
import numpy as np, torch
from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.prims import Articulation
from pxr import Usd, UsdPhysics
from navbot_en01.ppo import ActorCritic, Normalizer, Policy
from navbot_en01.tables import LegTables
import json
info = json.load(open(os.path.join(ROOT, "assets/model/model_info.json")))
D, A, TORQUE, DECIM = 3 + 3 + 3 + 3 + 2 + 2 + 2, 2, 0.1, 4
pol = Policy(ActorCritic(D, A), Normalizer(D)); pol.load_state_dict(torch.load(a.policy, map_location="cpu")); pol.eval()
tab = LegTables("cpu")

world = World(stage_units_in_meters=1.0, physics_dt=1 / 200, rendering_dt=1 / 50)
world.scene.add_default_ground_plane(); add_reference_to_stage(a.usd, "/World/robot")
root = next(pr for pr in Usd.PrimRange(world.stage.GetPrimAtPath("/World/robot")) if pr.HasAPI(UsdPhysics.ArticulationRootAPI))
if a.ros2:
    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("isaacsim.ros2.bridge"); import ros2_graph
    ros2_graph.build(root.GetPath().pathString); ros2_graph.build_cmdvel()
bot = Articulation(root.GetPath().pathString); world.scene.add(bot); world.reset()
names = list(bot.dof_names); ix = lambda base: [names.index(f"{base}_l"), names.index(f"{base}_r")]
hip, knee, rod, wheel = ix("hip"), ix("knee"), ix("rod"), ix("wheel")
length = torch.tensor([a.leg if a.leg else a.cmd[2]])
th, kn, rd, _ = tab.joints_for_length(length)
q0 = np.zeros(len(names)); q0[hip] = th.item(); q0[knee] = kn.item(); q0[rod] = rd.item()
bot.set_world_poses(positions=np.array([[0, 0, float(tab.base_height(length, info["wheel_radius"])) + 0.002]]))
bot.set_joint_positions(q0[None]); bot.set_joint_position_targets(q0[None])

def rot_inv(q, v):
    w, xyz = q[0], q[1:]; t = 2 * np.cross(xyz, v); return v - w * t + np.cross(xyz, t)
act = np.zeros(2); cmd = np.array([a.cmd[0], a.cmd[1], length.item()], np.float32); step = 0
while app.is_running() and step < int(a.seconds * 200):
    if step % DECIM == 0:
        if a.ros2: v = ros2_graph.read_cmdvel(); cmd[:2] = (v[0], v[2])
        pos, quat = bot.get_world_poses(); q = quat[0]; vel = bot.get_velocities()[0]
        qj, qd = bot.get_joint_positions()[0], bot.get_joint_velocities()[0]
        obs = np.concatenate([rot_inv(q, vel[:3]), rot_inv(q, vel[3:]), rot_inv(q, np.array([0, 0, -1.0])), cmd,
                              qd[wheel] * 0.05, qj[hip] - th.item(), act]).astype(np.float32)
        with torch.no_grad(): act = pol(torch.from_numpy(obs)[None])[0].clamp(-1, 1).numpy()
        eff = np.zeros(len(names)); eff[wheel] = act * TORQUE; bot.set_joint_efforts(eff[None])
        if step % 200 == 0:
            tilt = np.degrees(np.arccos(np.clip(-obs[8], -1, 1)))
            print(f"t={step/200:5.1f}s z={pos[0][2]:.3f} vx={obs[0]:+.2f} tilt={tilt:4.1f} deg cmd={cmd[:2]}", flush=True)
    world.step(render=not a.headless); step += 1
app.close()
