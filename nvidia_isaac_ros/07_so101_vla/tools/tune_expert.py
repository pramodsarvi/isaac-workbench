"""Grid-search expert constants on training seeds (never >= 1000). One sim, many episodes.
  python tools/tune_expert.py --seeds 10 --roll 0 1.5708 --gz 0.012 --closed -8
Prints per-config success and the lowest jaw-centre height reached before closing (should reach ~GRASP_Z)."""
import argparse, itertools, os, sys
p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, default=10)
p.add_argument("--roll", type=float, nargs="+", default=[0.0])
p.add_argument("--gz", type=float, nargs="+", default=[0.012])
p.add_argument("--jx", type=float, nargs="+", default=[-0.0165])
p.add_argument("--closed", type=float, nargs="+", default=[-8.0])
args, _ = p.parse_known_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from so101_vla import expert
from so101_vla.sim_env import SO101Sim
assert args.seeds <= 1000
sim = SO101Sim(seed=0)
for roll, gz, cl, jx in itertools.product(args.roll, args.gz, args.closed, args.jx):
    expert.JAW_ROLL_OFFSET, expert.GRASP_Z, expert.GRIPPER_CLOSED, expert.JAW_CENTRE_X = roll, gz, np.radians(cl), jx
    wins, zs = 0, []
    for seed in range(args.seeds):
        colour, _ = sim.reset(seed=seed)
        cp, yaw = sim.cube_pose(colour)
        zmin, closing = 9.0, False
        for a in expert.plan(sim.q(), cp[:2], yaw, sim.layout["bowl"], rng=np.random.default_rng(seed)):
            sim.control_step(a)
            if a[5] > np.radians(50):   # jaws open = descending
                zmin = min(zmin, expert.jaw_centre(sim.q()[:5])[2])
        for _ in range(15): sim.control_step()
        wins += sim.success(colour); zs.append(zmin)
    print(f"RESULT roll {roll:.3f} gz {gz:.3f} closed {cl:5.1f} jx {jx:.4f}: {wins}/{args.seeds}  min jaw z (open phase) median {np.median(zs)*1000:.0f} mm", flush=True)
app.close()
