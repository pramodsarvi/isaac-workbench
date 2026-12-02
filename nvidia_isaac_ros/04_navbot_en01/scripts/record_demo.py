"""Record the NavBot-EN01 four-bar leg sweep headless to frames (then tools/encode_mp4.py -> mp4).
    python scripts/record_demo.py --out /tmp/navbot_frames [--seconds 10] [--fps 25]"""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(os.path.dirname(os.path.dirname(ROOT)), "tools")]
p = argparse.ArgumentParser()
p.add_argument("--usd", default=os.path.join(ROOT, "assets/usd/navbot_en01/navbot_en01/navbot_en01.usda"))
p.add_argument("--out", required=True); p.add_argument("--seconds", type=float, default=10.0); p.add_argument("--fps", type=int, default=25)
a = p.parse_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import numpy as np
from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.prims import Articulation
from pxr import Usd, UsdPhysics
from navbot_en01 import kinematics as kin
from sim_record import Recorder

world = World(stage_units_in_meters=1.0, physics_dt=1 / 200, rendering_dt=1 / 50)
world.scene.add_default_ground_plane()
add_reference_to_stage(a.usd, "/World/robot")
root = next(pr for pr in Usd.PrimRange(world.stage.GetPrimAtPath("/World/robot")) if pr.HasAPI(UsdPhysics.ArticulationRootAPI))
bot = Articulation(root.GetPath().pathString); world.scene.add(bot); world.reset()
rec = Recorder(a.out, eye=(0.30, -0.30, 0.30), target=(0, 0, 0.22), res=(640, 480), stage=world.stage)
names = list(bot.dof_names); hip = [names.index("hip_l"), names.index("hip_r")]
lo, hi = kin.feasible_range(); lo, hi = lo + np.radians(3), hi - np.radians(3)
for _ in range(5): world.step(render=True)
every = int(round(200 / a.fps)); n = int(a.seconds * 200)
for step in range(n):
    th = 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.sin(2 * np.pi * 0.2 * step / 200)
    tgt = np.zeros(len(names)); tgt[hip] = th
    bot.set_joint_position_targets(tgt[None])
    bot.set_world_poses(positions=np.array([[0, 0, 0.25]]), orientations=np.array([[1.0, 0, 0, 0]]))   # hold in the air
    bot.set_linear_velocities(np.zeros((1, 3))); bot.set_angular_velocities(np.zeros((1, 3)))
    cap = step % every == 0
    world.step(render=cap)
    if cap: rec.grab()
print("frames:", rec.n); app.close()
