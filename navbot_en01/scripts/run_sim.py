"""Open NavBot-EN01 in plain Isaac Sim and sweep the legs through the real four-bar range (visual check of the linkage).
    ./run.sh                    # GUI;  ./run.sh --headless --steps 2000
The base is held in the air so you can watch the hip drive the linkage: knee/rod follow through the loop-closure joint.
Console prints the loop error (calf-side vs rod-side pivot) so a broken closure is obvious."""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
p = argparse.ArgumentParser()
p.add_argument("--headless", action="store_true"); p.add_argument("--steps", type=int, default=0)
p.add_argument("--usd", default=os.path.join(ROOT, "assets/usd/navbot_en01/navbot_en01/navbot_en01.usda"))
a = p.parse_args()
if a.headless and a.steps == 0:
    a.steps = 1200   # headless has no window to close: default to one sweep period (+20%) instead of running forever
from isaacsim import SimulationApp
app = SimulationApp({"headless": a.headless})
import numpy as np
from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.prims import Articulation
from pxr import Usd, UsdPhysics
from navbot_en01 import kinematics as kin

world = World(stage_units_in_meters=1.0, physics_dt=1 / 200, rendering_dt=1 / 50)
world.scene.add_default_ground_plane()
add_reference_to_stage(a.usd, "/World/robot")
root = next(pr for pr in Usd.PrimRange(world.stage.GetPrimAtPath("/World/robot")) if pr.HasAPI(UsdPhysics.ArticulationRootAPI))
bot = Articulation(root.GetPath().pathString); world.scene.add(bot); world.reset()
names = list(bot.dof_names); hip = [names.index("hip_l"), names.index("hip_r")]
lo, hi = kin.feasible_range(); lo, hi = lo + np.radians(3), hi - np.radians(3)
step = 0
while app.is_running() and (a.steps == 0 or step < a.steps):
    th = 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.sin(2 * np.pi * 0.2 * step / 200)
    tgt = np.zeros(len(names)); tgt[hip] = th
    bot.set_joint_position_targets(tgt[None])
    bot.set_world_poses(positions=np.array([[0, 0, 0.25]]), orientations=np.array([[1.0, 0, 0, 0]]))  # hold in air
    bot.set_linear_velocities(np.zeros((1, 3))); bot.set_angular_velocities(np.zeros((1, 3)))
    world.step(render=not a.headless); step += 1
    if step % 200 == 0:
        q = bot.get_joint_positions()[0]; f = kin.fk(float(th))
        print(f"t={step/200:4.1f}s hip={np.degrees(q[hip[0]]):6.1f} deg (cmd {np.degrees(th):6.1f}) "
              f"knee={np.degrees(q[names.index('knee_l')]):6.1f} (expected {np.degrees(f['phi']-th):6.1f})", flush=True)
app.close()
