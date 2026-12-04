"""Fetch & inventory app: web UI + task queue on a LeKiwi backend.

  python scripts/run_app.py --backend mock                 # CPU only: numpy robot + room, http://127.0.0.1:8090
  python scripts/run_app.py --backend real                 # LeKiwi via LeRobot LeKiwiClient (config/app.yaml lerobot)
  ./run.sh --app --headless --backend sim                  # Isaac Sim (scripts/sim_e2e.py runs it unattended)
  python scripts/run_app.py --backend mock --request "check shelf A" --request "bring me the lemon" --exit-when-idle
Options: --policy expert|vla, --port, --host 0.0.0.0 (LAN; no auth: trusted network only), --handover-timeout s.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=("mock", "sim", "real"), default="mock")
ap.add_argument("--headless", action="store_true")
ap.add_argument("--policy", choices=("expert", "vla"), default=None)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8090)
ap.add_argument("--handover-timeout", type=float, default=None, help="s before the jaws open without 'Take it'")
ap.add_argument("--request", action="append", default=[], help="submit this text at start (repeatable)")
ap.add_argument("--exit-when-idle", action="store_true", help="quit once the queue is done (batch / CI)")
ap.add_argument("--no-web", action="store_true")
args = ap.parse_args()

if args.backend == "sim":
    from isaacsim import SimulationApp      # must exist before any omni/pxr import (CLAUDE.md)

    sim_app = SimulationApp({"headless": args.headless})

from lekiwi_mobile_pick import paths  # noqa: E402
from lekiwi_mobile_pick import scene as S  # noqa: E402
from lekiwi_mobile_pick.app import perception as PER  # noqa: E402
from lekiwi_mobile_pick.app.executor import Executor  # noqa: E402
from lekiwi_mobile_pick.app.runlog import RunLog  # noqa: E402
from lekiwi_mobile_pick.app.service import FetchApp  # noqa: E402
from lekiwi_mobile_pick.app.web import serve  # noqa: E402
from lekiwi_mobile_pick.nav.room import RoomMap  # noqa: E402
from lekiwi_mobile_pick.robot import Mount, make_robot  # noqa: E402

cfg = paths.load_yaml("app.yaml")
room = RoomMap.load("room.yaml")
catalog = S.load_catalog()
ex_cfg = dict(cfg.get("executor", {}))
if args.policy:
    ex_cfg["policy"] = args.policy
if args.handover_timeout is not None:
    ex_cfg["handover_timeout_s"] = args.handover_timeout
elif args.backend == "mock":
    ex_cfg["handover_timeout_s"] = 2.0

robot = make_robot(args.backend, room, cfg, catalog=catalog, headless=args.headless)
detector = PER.MockDetector(robot.inner) if args.backend == "mock" else PER.LayoutDetector(room)
log = RunLog(args.backend)
ex = Executor(robot, room, catalog, ex_cfg, detector=detector, log=log,
              mount=Mount.from_cfg(cfg.get("robot", {}).get("arm_mount")))
threaded = args.backend != "sim"
app = FetchApp(robot, room, catalog, ex, log, threaded=threaded)
if not args.no_web:
    serve(app, args.host, args.port, background=True)
    print(f"web UI: http://{args.host}:{args.port}  (backend {args.backend}, log {log.path})", flush=True)
for r in args.request:
    p = app.submit(r)
    print(f"request {r!r} -> {p['clarification'] or [t['kind'] + ' ' + (t['object'] or '') + ' @ ' + t['place'] for t in p['tasks']]}",
          flush=True)

try:
    while True:
        if threaded:
            time.sleep(0.2)
        else:
            if app.process_next() is None:
                robot.step()        # keep Isaac rendering while idle
        if args.exit_when_idle and not app.pending and app.current is None and app.q.empty():
            break
except KeyboardInterrupt:
    pass
for h in reversed(app.history):
    print(f"{h.get('kind')}: {h.get('object') or ''} @ {h.get('place')} -> {h.get('outcome')} ({h.get('detail')})")
app.close()
robot.close()
if args.backend == "sim":
    sim_app.close()
