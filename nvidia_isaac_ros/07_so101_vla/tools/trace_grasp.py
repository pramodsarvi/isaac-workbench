"""Trace one expert episode: jaw centre vs cube, gripper opening, cube pose; writes logs/trace_grasp.gif (front|wrist).
  ./run.sh tools/trace_grasp.py --headless [--seed 0] [--colour blue]"""
import argparse, os, sys
p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=0)
p.add_argument("--colour", default=None)
p.add_argument("--headless", action="store_true")
args, _ = p.parse_known_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import numpy as np
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from so101_vla import contract as C, expert
from so101_vla import kinematics as K
from so101_vla.sim_env import SO101Sim
sim = SO101Sim(seed=args.seed)
colour, task = sim.reset(colour=args.colour, seed=args.seed)
cp, yaw = sim.cube_pose(colour)
print(task, "cube", cp.round(3), "yaw deg", round(np.degrees(yaw)), "bowl", sim.layout["bowl"].round(3))
frames, t = [], 0
for a in expert.plan(sim.q(), cp[:2], yaw, sim.layout["bowl"], rng=np.random.default_rng(args.seed)):
    sim.control_step(a)
    if t % 3 == 0:
        o = sim.observe(); frames.append(Image.fromarray(np.concatenate([o["front"], o["wrist"]], 1)))
    if t % 6 == 0:
        q = sim.q(); c = sim.cube_pose(colour)[0]
        jc = expert.jaw_centre(q[:5])
        print(f"t{t:4d} grip cmd {np.degrees(a[5]):6.1f} act {np.degrees(q[5]):6.1f}  jaw {jc.round(3)} cube {c.round(3)} "
              f"d {np.linalg.norm(jc - c)*1000:6.1f}mm  roll {np.degrees(q[4]):6.1f}")
    if t == 66:
        from pxr import Usd, UsdGeom
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
        for prim in Usd.PrimRange(sim.stage.GetPrimAtPath("/World/so101")):
            if prim.GetName().endswith("_link") and prim.IsA(UsdGeom.Xformable):
                r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                if not r.IsEmpty():
                    print("LINK", prim.GetName(), "zmin %.3f" % r.GetMin()[2], "min", np.array(r.GetMin()).round(3), "max", np.array(r.GetMax()).round(3))
        print("pitch/tool z axis", K.fk(sim.q()[:5])[:3, :3].round(2).tolist())
    t += 1
frames[0].save(os.path.join(ROOT, "logs", "trace_grasp.gif"), save_all=True, append_images=frames[1:], duration=66, loop=0)
print("success", sim.success(colour))
app.close()
