"""Play the scripted trick show on the duck in Isaac Sim.
    python scripts/run_tricks.py                       # GUI
    python scripts/run_tricks.py --headless --ros2     # also publish /joint_states + /clock-free state
    python scripts/run_tricks.py --trick squat --loops 3
Joint targets come from src/open_duck_mini/tricks.py (CPU-verified to stay upright)."""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
p = argparse.ArgumentParser()
p.add_argument("--usd", default=os.path.join(ROOT, "assets/usd/open_duck_mini/robot/robot.usda"))
p.add_argument("--headless", action="store_true")
p.add_argument("--trick", default="show", help="'show' or one of open_duck_mini.tricks.TRICKS")
p.add_argument("--loops", type=int, default=1)
p.add_argument("--max-torque", type=float, default=3.5)   # N*m, ~ real servo stall
p.add_argument("--ros2", action="store_true")
a = p.parse_args()

from isaacsim import SimulationApp
app = SimulationApp({"headless": a.headless})
import numpy as np
from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.prims import Articulation
from pxr import Usd, UsdPhysics
from open_duck_mini import tricks as T

world = World(stage_units_in_meters=1.0, physics_dt=1 / 500, rendering_dt=1 / 50)
world.scene.add_default_ground_plane()
add_reference_to_stage(a.usd, "/World/duck")
stage = world.stage
root = next(pr for pr in Usd.PrimRange(stage.GetPrimAtPath("/World/duck"))
            if pr.HasAPI(UsdPhysics.ArticulationRootAPI))
for pr in Usd.PrimRange(root):          # cap actuator torque like the real servos
    if pr.IsA(UsdPhysics.RevoluteJoint):
        UsdPhysics.DriveAPI.Get(pr, "angular").CreateMaxForceAttr(a.max_torque)
if a.ros2:
    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("isaacsim.ros2.bridge")
    import ros2_graph; ros2_graph.build(root.GetPath().pathString)

duck = Articulation(root.GetPath().pathString)
world.scene.add(duck)
world.reset()
names = list(duck.dof_names)
idx = [names.index(j) for j in T.JOINTS]          # map by NAME, never by position
q0 = T.targets("stand", 99)
pos = np.zeros(len(names)); pos[idx] = q0
duck.set_world_poses(positions=np.array([[0, 0, 0.17]]))
duck.set_joint_positions(pos[None]); duck.set_joint_position_targets(pos[None])

def act(q):
    tgt = np.zeros(len(names)); tgt[idx] = q
    duck.set_joint_position_targets(tgt[None])

# world.step(render=True) runs a whole rendering_dt (10 physics steps) per call: always step physics with render=False
# and render separately (world.render() does not advance physics) at the 50 Hz rendering rate in the GUI.
def sim_step(i):
    world.step(render=False)
    if not a.headless and i % 10 == 0: world.render()

for i in range(250): sim_step(i)   # settle 0.5 s
dur = T.SHOW_DURATION if a.trick == "show" else 8.0
t, step = 0.0, 0
zmin, zmax, upmin = 1e9, -1e9, 1.0
def rot(q):                                        # (w, x, y, z) quaternion -> 3x3 rotation matrix
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
# the root link's own frame is not z-up in this URDF: measure tilt against the body axis that pointed up after settling
up_body = rot(duck.get_world_poses()[1][0]).T @ np.array([0.0, 0.0, 1.0])
z = up = float("nan")
while app.is_running() and t < dur * a.loops:
    tl = t % dur
    name, q = T.show_targets(tl) if a.trick == "show" else (a.trick, T.targets(a.trick, tl))
    act(q); sim_step(step); t += 1 / 500
    step += 1
    if step % 10 == 0:                                                # sample the base at 50 Hz
        P, Q = duck.get_world_poses(); z = P[0][2]
        up = float((rot(Q[0]) @ up_body)[2])     # world-z of the body axis that was "up" after settling (1 = upright)
        zmin, zmax, upmin = min(zmin, z), max(zmax, z), min(upmin, up)
    if step % 500 == 0:
        print(f"t={t:5.1f}s trick={name:13s} base_z={z:.3f} upright={up:.3f}", flush=True)
print(f"done: {t:.1f}s simulated, base_z min={zmin:.3f} max={zmax:.3f} min_uprightness={upmin:.3f} ({'FELL' if zmin < 0.08 or upmin < 0.7 else 'upright'})", flush=True)
app.close()
