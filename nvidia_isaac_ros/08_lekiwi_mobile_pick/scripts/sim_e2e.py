"""Fetch & inventory app end to end in Isaac Sim, unattended. NOT RUN YET (written without a GPU).

  ./run.sh --e2e --headless                     # all checks below, results -> logs/sim_e2e.json, frames -> logs/sim_e2e/
  ./run.sh --e2e --headless --only drive        # just the drive-to-table check

Checks (in order; each one is a line in the JSON):
  drive    "go to the kitchen table": A* + GoToPose in the room scene, pose error at the standoff
  inventory "check shelf A": QR labels decoded from the rendered front camera; report vs room.yaml
  fetch    "bring me the lemon from the kitchen table": dock, 07 IK pick (physics grasp), back home, hand over
Exit code 0 only if every selected check succeeded.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--headless", action="store_true")
ap.add_argument("--only", default="drive,inventory,fetch")
args = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402  (before any omni/pxr import)

sim_app = SimulationApp({"headless": args.headless})
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from lekiwi_mobile_pick import paths  # noqa: E402
from lekiwi_mobile_pick import scene as S  # noqa: E402
from lekiwi_mobile_pick.app import perception as PER  # noqa: E402
from lekiwi_mobile_pick.app.executor import Executor  # noqa: E402
from lekiwi_mobile_pick.app.parser import parse  # noqa: E402
from lekiwi_mobile_pick.app.runlog import RunLog  # noqa: E402
from lekiwi_mobile_pick.nav.room import RoomMap  # noqa: E402
from lekiwi_mobile_pick.robot import Mount, make_robot  # noqa: E402

cfg = paths.load_yaml("app.yaml")
room = RoomMap.load("room.yaml")
catalog = S.load_catalog()
robot = make_robot("sim", room, cfg, catalog=catalog, headless=args.headless)
out_dir = os.path.join(paths.LOGS, "sim_e2e")
os.makedirs(out_dir, exist_ok=True)
ex = Executor(robot, room, catalog, dict(cfg["executor"], pace=False, handover_timeout_s=1.0),
              detector=PER.LayoutDetector(room), log=RunLog("sim"),
              mount=Mount.from_cfg(cfg["robot"]["arm_mount"]))
for _ in range(30):
    robot.step()                                        # let the renderer warm up

checks = {"drive": "go to the kitchen table", "inventory": "check shelf A",
          "fetch": "bring me the lemon from the kitchen table"}
results = []
for name in [c for c in args.only.split(",") if c]:
    for t in parse(checks[name], catalog, room).tasks:
        r = ex.run_task(t)
        f = robot.get_frame("front")
        if f is not None:
            cv2.imwrite(os.path.join(out_dir, f"{name}_front.png"), f)
        if name == "drive":
            goal = room.places["kitchen table"].pose
            r["pose_error_m"] = float(np.linalg.norm(robot.get_pose()[:2] - goal[:2]))
        if name == "fetch":
            r["lemon_pose"] = robot.inner.object_pose("lemon").tolist()
        print(f"[{name}] {r['outcome']}: {r.get('detail')}", flush=True)
        results.append({"check": name, **{k: v for k, v in r.items() if k != "report"},
                        "report_rows": (r.get("report") or {}).get("rows")})
with open(os.path.join(paths.LOGS, "sim_e2e.json"), "w") as fh:
    json.dump(results, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
ok = all(r["outcome"] == "success" for r in results)
print("SIM E2E", "PASS" if ok else "FAIL", "->", os.path.join(paths.LOGS, "sim_e2e.json"), flush=True)
robot.close()
sim_app.close()
sys.exit(0 if ok else 1)
