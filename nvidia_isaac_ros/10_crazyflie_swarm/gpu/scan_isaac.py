"""Phase D in Isaac Sim: warehouse shelf scene + Crazyflies + per-drone camera; hover check or full scan mission
through the same planner / runner / perception / report as the mock. NOT RUN YET (written without a GPU).

  python gpu/scan_isaac.py --hover-check --headless            # 1 drone: takeoff 0.6 m, hold 10 s, land; prints z
  python gpu/scan_isaac.py --scan --n 1 --headless             # single-drone scan -> reports/*_isaac.json/.md
  python gpu/scan_isaac.py --scan --n 3 --headless             # multi-drone scan
  --primitive (box stand-in instead of the imported cf2 USD), --hz 500, --save-frames (logs/isaac_frames/*.png)
Pass criteria are printed as PASS/FAIL lines (gpu/run_all.sh greps them).
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--headless", action="store_true")
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--hover-check", action="store_true"); g.add_argument("--scan", action="store_true")
ap.add_argument("--n", type=int, default=1)
ap.add_argument("--config", default=os.path.join(ROOT, "config/warehouse.yaml"))
ap.add_argument("--usd", default=os.path.join(ROOT, "assets/usd/crazyflie/cf2.usda"))
ap.add_argument("--primitive", action="store_true")
ap.add_argument("--hz", type=float, default=500.0)
ap.add_argument("--save-frames", action="store_true")
ap.add_argument("--max-t", type=float, default=900.0)
args = ap.parse_args()

from isaacsim import SimulationApp  # must come before any omni / pxr import

app = SimulationApp({"headless": args.headless})
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from crazyflie_swarm.scan import inventory, warehouse  # noqa: E402
from crazyflie_swarm.scan.isaac_backend import IsaacScanBackend  # noqa: E402
from crazyflie_swarm.scan.planner import Planner, validate  # noqa: E402
from crazyflie_swarm.scan.runner import Runner  # noqa: E402

wh = warehouse.load(args.config)
usd = None if args.primitive or not os.path.exists(args.usd) else args.usd
world = World(stage_units_in_meters=1.0, physics_dt=1.0 / args.hz, rendering_dt=1.0 / 50)
world.scene.add_default_ground_plane()
n = 1 if args.hover_check else args.n
be = IsaacScanBackend(world, wh, n, usd_path=usd, physics_hz=args.hz, tex_dir=os.path.join(ROOT, "logs/isaac_textures"))
world.reset()
print(f"[scan_isaac] n={n} body={'USD ' + usd if usd else 'primitive'} physics {args.hz:.0f} Hz camera {be.cam.W}x{be.cam.H}")

if args.hover_check:
    be.takeoff(0, 0.6, 3.0)
    zs = []
    for k in range(13):
        be.advance(1.0)
        p, y = be.true_pose(0); zs.append(p[2]); print(f"t={be.t:5.1f} pos={np.round(p, 3)} yaw={y:.3f}")
    img = be.capture(0)
    if img is not None:
        import cv2
        cv2.imwrite(os.path.join(ROOT, "logs/isaac_hover_frame.png"), img)
    be.land(0, 3.0); be.advance(5.0)
    ok = abs(np.mean(zs[-5:]) - 0.6) < 0.05 and be.landed(0) and img is not None
    print(("PASS" if ok else "FAIL") + f" hover_check z_mean={np.mean(zs[-5:]):.3f} landed={be.landed(0)} frame={img is not None}")
else:
    pl = Planner(wh)
    m = pl.plan(n)
    bad = validate(wh, m, pl.grid)
    if bad:
        print("FAIL plan validation", bad[:5]); app.close(); sys.exit(1)
    r = Runner(wh, be, m, pl, log=print, keep_frames=args.save_frames)
    rep = r.run(dt=0.02, max_t=args.max_t)
    rep["backend"] = "isaac"
    js, md = inventory.save(rep, os.path.join(ROOT, "reports"))
    if args.save_frames:
        import cv2
        d = os.path.join(ROOT, "logs/isaac_frames"); os.makedirs(d, exist_ok=True)
        for k, (img, p, y) in enumerate(r.frames):
            cv2.imwrite(os.path.join(d, f"{k:04d}.png"), img)
    # expected outcome = what the mock gives for the same map (exact counts are in the map's actual vs expected)
    truth = {}
    for b, items in wh.actual.items():
        for it in items:
            sku = it.split("#")[0]; truth[sku] = truth.get(sku, 0) + 1
    seen = {row["sku"]: row["seen"] for row in rep["rows"]}
    ok = (not rep["partial"]) and all(seen.get(k, 0) == v for k, v in truth.items()) and \
        (rep["mission"]["min_separation_m"] is None or rep["mission"]["min_separation_m"] > 0.2)
    print(json.dumps(rep["mission"]))
    print(("PASS" if ok else "FAIL") + f" scan n={n} counts_match={all(seen.get(k, 0) == v for k, v in truth.items())} "
          f"partial={rep['partial']} report={md}")
app.close()
