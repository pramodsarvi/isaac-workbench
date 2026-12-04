"""End-to-end app test in Isaac Sim (GPU box): text request -> parser -> executor -> SafeRobot(SimRobot) -> 02 RoArmSim.

  python scripts/sim_e2e.py --headless [--episodes 10] [--policy expert|vla]
Each episode: a 02 "seen" scene (seed 2000+k, never a training seed), a request built from the scene ("put the <target>
in bin <b>", bins rotating 1/2/3; with --policy vla only bin 1 = the tray, which the VLA was trained on), executed
through the same code as the real app. Writes logs/sim_e2e_<policy>.json: outcome per episode, success rate + Wilson CI,
safety violations. UNTESTED: written on a Mac without Isaac; first run is gpu/run_all.sh step 7.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from desk_sorter import paths  # noqa: E402,F401  (sys.path only)

ap = argparse.ArgumentParser()
ap.add_argument("--headless", action="store_true")
ap.add_argument("--episodes", type=int, default=10)
ap.add_argument("--seed", type=int, default=2000)
ap.add_argument("--policy", default="expert", choices=["expert", "vla"])
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

simapp = SimulationApp({"headless": args.headless})

import numpy as np  # noqa: E402

from desk_sorter import stats  # noqa: E402
from desk_sorter.app import parser  # noqa: E402
from desk_sorter.app.executor import Executor  # noqa: E402
from desk_sorter.app.runlog import RunLog  # noqa: E402
from desk_sorter.app.tasks import Cell  # noqa: E402
from desk_sorter.app.world import SimWorld  # noqa: E402
from desk_sorter.robot import SafeRobot  # noqa: E402
from desk_sorter.robot.sim import SimRobot  # noqa: E402
from roarm.sim_env import RoArmSim  # noqa: E402

cell = Cell.load()
sim = RoArmSim(seed=args.seed, headless=args.headless, task="objects")
robot = SafeRobot(SimRobot(sim=sim), {**cell.safety, "watchdog_s": 10.0})  # slow first renders
world = SimWorld(sim, cell)
log = RunLog(f"sim_{args.policy}")
ex = Executor(robot, world, cell, sim.catalog, policy=args.policy, log=log, pace=False, seed=args.seed)
rows = []
plain = sorted(i for i in cell.bins if cell.tray_slot(i)[0] is None)     # the sort bins, not the kit tray slots
for k in range(args.episodes):
    ep = sim.reset_objects(split="seen", seed=args.seed + k)
    b = 1 if args.policy == "vla" else plain[k % len(plain)]
    text = f"put the {(sim.catalog[ep['target']].get('aliases') or [ep['target']])[0]} in bin {b}"
    p = parser.parse(text, sim.catalog, cell, visible=world.visible())
    if p.clarification or not p.tasks:
        rows.append({"seed": args.seed + k, "text": text, "outcome": "parse_error", "detail": p.clarification})
        continue
    t0 = time.time()
    if robot.estopped:
        robot.reset_estop()
    r = ex.run_task(p.tasks[0])
    for _ in range(15):
        sim.control_step()
    r.update(seed=args.seed + k, text=text, target=ep["target"], objects=sim.active,
             final_where=world.where(ep["target"]), wall_s=round(time.time() - t0, 1))
    rows.append(r)
    print(f"[sim_e2e] {k:3d} '{text}' -> {r['outcome']} ({r.get('detail', '')})", flush=True)
n, kk = len(rows), sum(r["outcome"] == "success" for r in rows)
summary = {"policy": args.policy, "episodes": n, "success_rate": kk / max(n, 1), "ci95": stats.wilson(kk, n),
           "outcomes": {o: sum(r["outcome"] == o for r in rows) for o in sorted({r["outcome"] for r in rows})},
           "per_bin": {b: f"{sum(r['outcome'] == 'success' for r in rows if r.get('bin') == b)}/"
                          f"{sum(1 for r in rows if r.get('bin') == b)}" for b in plain},
           "safety_violations": [v for _, v in robot.violations], "run_log": log.path, "rows": rows}
os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
out = os.path.join(ROOT, "logs", f"sim_e2e_{args.policy}.json")
json.dump(summary, open(out, "w"), indent=1, default=str)
print(f"[sim_e2e] {kk}/{n} success (95% CI {summary['ci95'][0]:.0%}-{summary['ci95'][1]:.0%}), "
      f"violations {len(robot.violations)} -> {out}", flush=True)
simapp.close()
