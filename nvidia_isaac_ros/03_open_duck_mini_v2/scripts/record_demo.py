"""Record the duck's trick show headless to frames (then tools/encode_mp4.py -> mp4).
    python scripts/record_demo.py --out /tmp/duck_frames [--trick show] [--fps 25]"""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(os.path.dirname(os.path.dirname(ROOT)), "tools")]
p = argparse.ArgumentParser()
p.add_argument("--usd", default=os.path.join(ROOT, "assets/usd/open_duck_mini/robot/robot.usda"))
p.add_argument("--out", required=True); p.add_argument("--trick", default="show"); p.add_argument("--fps", type=int, default=25)
p.add_argument("--max-torque", type=float, default=3.5)
a = p.parse_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import numpy as np
from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.prims import Articulation
from pxr import Usd, UsdPhysics
from open_duck_mini import tricks as T
from sim_record import Recorder

world = World(stage_units_in_meters=1.0, physics_dt=1 / 500, rendering_dt=1 / 50)
world.scene.add_default_ground_plane()
add_reference_to_stage(a.usd, "/World/duck")
root = next(pr for pr in Usd.PrimRange(world.stage.GetPrimAtPath("/World/duck")) if pr.HasAPI(UsdPhysics.ArticulationRootAPI))
for pr in Usd.PrimRange(root):
    if pr.IsA(UsdPhysics.RevoluteJoint):
        UsdPhysics.DriveAPI.Get(pr, "angular").CreateMaxForceAttr(a.max_torque)
duck = Articulation(root.GetPath().pathString); world.scene.add(duck); world.reset()
rec = Recorder(a.out, eye=(0.40, -0.40, 0.22), target=(0, 0, 0.09), res=(640, 480), stage=world.stage)
names = list(duck.dof_names); idx = [names.index(j) for j in T.JOINTS]
pos = np.zeros(len(names)); pos[idx] = T.targets("stand", 99)
duck.set_world_poses(positions=np.array([[0, 0, 0.17]]))
duck.set_joint_positions(pos[None]); duck.set_joint_position_targets(pos[None])
def act(q):
    tgt = np.zeros(len(names)); tgt[idx] = q; duck.set_joint_position_targets(tgt[None])
for _ in range(250): world.step(render=False)
for _ in range(5): world.render()                               # warm up the renderer (no physics advance)
dur = T.SHOW_DURATION if a.trick == "show" else 8.0
every = int(round(500 / a.fps)); step = 0; t = 0.0
while t < dur:
    name, q = T.show_targets(t) if a.trick == "show" else (a.trick, T.targets(a.trick, t))
    act(q)
    cap = step % every == 0
    world.step(render=False)        # step(render=True) would run a whole rendering_dt (10 physics steps)
    if cap: world.render(); rec.grab()
    t += 1 / 500; step += 1
    if step % 2500 == 0: print(f"t={t:5.1f}s {name:13s} base_z={duck.get_world_poses()[0][0][2]:.3f} frames={rec.n}", flush=True)
print("frames:", rec.n); app.close()
