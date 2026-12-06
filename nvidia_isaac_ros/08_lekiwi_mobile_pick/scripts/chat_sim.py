"""Give the LeKiwi text instructions while the Isaac Sim GUI stays open.  NOT RUN YET (written without a GPU).

  ./run.sh --chat                      # scripted executor (A* + dock + 07 IK pick) on parsed text
  ./run.sh --chat --policy vla         # arm pick by 07's policy server (src/so101_vla/policy_server.py)

Type in the terminal that launched it, or from any other shell:   echo "check shelf A" > logs/chat.fifo
Commands: any instruction | reset | stop | estop | status | help | quit      (logic in src/lekiwi_mobile_pick/app/chat.py)
There is no free-text understanding: instructions go through the app's rule-based parser (app/parser.py), a small
command grammar over the object names/aliases in 02's catalog and the places in config/room.yaml, e.g.
"bring me the lemon from the kitchen table", "take the banana to shelf B", "check shelf A", "go home". Anything else
gets a clarification message. With --policy vla the parser still picks the task; only the arm pick uses the server.
'stop' cancels the running task from the reader thread; other lines are handled between sim steps (instructions
typed while busy are queued).
"""
import argparse
import os
import queue
import sys
import threading

ap = argparse.ArgumentParser()
ap.add_argument("--policy", choices=("expert", "vla"), default="expert")
ap.add_argument("--handover-timeout", type=float, default=None, help="s before the jaws open without 'take it'")
ap.add_argument("--headless", action="store_true")
args, _ = ap.parse_known_args()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
FIFO = os.path.join(ROOT, "logs", "chat.fifo")
lines = queue.Queue()
session = None       # set after the app exists; reader threads call session.interrupt for stop/estop


def feed(line):
    line = line.strip()
    if session is not None and session.interrupt(line):
        return
    lines.put(line)


def reader_stdin():
    for line in sys.stdin:
        feed(line)


def reader_fifo():
    os.makedirs(os.path.dirname(FIFO), exist_ok=True)
    if not os.path.exists(FIFO):
        os.mkfifo(FIFO)
    fd = os.open(FIFO, os.O_RDWR)       # read+write keeps the pipe open between writers (no EOF)
    with os.fdopen(fd, "rb", buffering=0) as f:
        buf = b""
        while True:
            buf += f.read(4096)
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                feed(line.decode(errors="replace"))


threading.Thread(target=reader_stdin, daemon=True).start()
threading.Thread(target=reader_fifo, daemon=True).start()

from isaacsim import SimulationApp  # noqa: E402  (before any omni/pxr import)

sim_app = SimulationApp({"headless": args.headless})

from lekiwi_mobile_pick import paths  # noqa: E402
from lekiwi_mobile_pick import scene as S  # noqa: E402
from lekiwi_mobile_pick.app import perception as PER  # noqa: E402
from lekiwi_mobile_pick.app.chat import ChatSession  # noqa: E402
from lekiwi_mobile_pick.app.executor import Executor  # noqa: E402
from lekiwi_mobile_pick.app.runlog import RunLog  # noqa: E402
from lekiwi_mobile_pick.app.service import FetchApp  # noqa: E402
from lekiwi_mobile_pick.nav.room import RoomMap  # noqa: E402
from lekiwi_mobile_pick.robot import Mount, make_robot  # noqa: E402

cfg = paths.load_yaml("app.yaml")
room = RoomMap.load("room.yaml")
catalog = S.load_catalog()
ex_cfg = dict(cfg.get("executor", {}))
ex_cfg["policy"] = args.policy
if args.handover_timeout is not None:
    ex_cfg["handover_timeout_s"] = args.handover_timeout

robot = make_robot("sim", room, cfg, catalog=catalog, headless=args.headless)
log = RunLog("sim")
ex = Executor(robot, room, catalog, ex_cfg, detector=PER.LayoutDetector(room), log=log,
              mount=Mount.from_cfg(cfg.get("robot", {}).get("arm_mount")))
app = FetchApp(robot, room, catalog, ex, log, threaded=False)    # Isaac only on the main thread
session = ChatSession(app, say=lambda m: print(f"[chat] {m}", flush=True))
print(f"[chat] ready ({args.policy}). Type an instruction, e.g. 'bring me the lemon from the kitchen table'. "
      "'help' for commands.", flush=True)

while sim_app.is_running() and not session.quit:
    try:
        while True:
            session.dispatch(lines.get_nowait())
    except queue.Empty:
        pass
    r = app.process_next()
    if r is None:
        robot.step()                    # keep the GUI rendering while idle
    else:
        print(f"[chat] {r.get('outcome')}: {r.get('detail') or ''}", flush=True)
app.close()
robot.close()
sim_app.close()
