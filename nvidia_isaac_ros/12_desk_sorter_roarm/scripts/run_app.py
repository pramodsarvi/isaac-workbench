"""Desk-sorter app: web UI + task queue + executor on one robot backend.

  python scripts/run_app.py --backend mock                         Mac, no hardware, no Isaac (numpy world)
  python scripts/run_app.py --backend serial --port /dev/cu.usbserial-XXXX     real RoArm over USB (UNVERIFIED)
  python scripts/run_app.py --backend http --host 192.168.4.1                  real RoArm over Wi-Fi (UNVERIFIED)
  python scripts/run_app.py --backend sim [--headless]             Isaac Sim (GPU box; main-thread stepping)
  python scripts/run_app.py --backend serial --port ... --world camera      real arm + calibrated USB camera
  python scripts/run_app.py --backend mock --world camera --camera synthetic   camera pipeline on a Mac (rendered)
  python scripts/chat_sim.py [same options]     = run_app.py --chat: type instructions in the terminal (or logs/chat.fifo)
  python scripts/run_app.py --backend mock --layout kit --fast   kitting demo: "build repair kit A", "check kit"
Options: --layout random|kit (mock scenes; kit = config/kits.yaml demo_layout)  --policy expert|vla  --world mock|fixed|sim|camera  --camera <index|path|sim|synthetic>  --detector color|owlv2|vlm  --fast (mock: no real-time pacing)  --voice  --ui-port 8790
Use ./run.sh, which picks the right Python (env.sh only for sim).
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from desk_sorter import paths  # noqa: E402,F401  (only sys.path: puts 02's src first; no omni/pxr import)

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="mock", choices=["mock", "sim", "serial", "http"])
ap.add_argument("--world", default=None, choices=["mock", "fixed", "sim", "camera"],
                help="default: mock for mock, sim for sim, fixed (cell.yaml fixed_layout) for real arms; camera = "
                     "table camera + detector (config/camera.yaml)")
ap.add_argument("--camera", default=None, help="camera world source: webcam index, /dev/videoN, image folder/video, "
                                              "'sim' or 'synthetic' (default: camera.yaml source)")
ap.add_argument("--detector", default=None, choices=["color", "owlv2", "vlm"], help="default: camera.yaml")
ap.add_argument("--policy", default="expert", choices=["expert", "vla"])
ap.add_argument("--port", default=None, help="serial port")
ap.add_argument("--host", default="192.168.4.1", help="RoArm IP (http backend)")
ap.add_argument("--ui-host", default="127.0.0.1", help="0.0.0.0 to reach the UI from another machine")
ap.add_argument("--ui-port", type=int, default=8790)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--objects", type=int, default=4, help="mock/sim scene size")
ap.add_argument("--layout", default="random", choices=["random", "kit"],
                help="mock/synthetic scene: random (02 sampler) or kit (config/kits.yaml demo_layout)")
ap.add_argument("--fast", action="store_true", help="mock: no real-time pacing")
ap.add_argument("--voice", action="store_true", help="enable Whisper speech input (pip install faster-whisper)")
ap.add_argument("--vlm", action="store_true", help="ask 02's Qwen VLM server when the rule parser finds nothing")
ap.add_argument("--chat", action="store_true",
                help="type instructions in this terminal / logs/chat.fifo while the app runs (see scripts/chat_sim.py)")
ap.add_argument("--headless", action="store_true")
args = ap.parse_args()
world_kind = args.world or {"mock": "mock", "sim": "sim"}.get(args.backend, "fixed")

sim = None
if args.backend == "sim" or world_kind == "sim":
    from isaacsim import SimulationApp  # before any omni/pxr import (CLAUDE.md)

    simapp = SimulationApp({"headless": args.headless})
    from roarm.sim_env import RoArmSim  # noqa: E402

import numpy as np  # noqa: E402

from desk_sorter.app.executor import Executor  # noqa: E402
from desk_sorter.app.parser import VLMHook  # noqa: E402
from desk_sorter.app.runlog import RunLog  # noqa: E402
from desk_sorter.app.service import SorterApp  # noqa: E402
from desk_sorter.app.tasks import Cell  # noqa: E402
from desk_sorter.app.web import serve  # noqa: E402
from desk_sorter.app import world as W  # noqa: E402
from desk_sorter.robot import SafeRobot, make_backend  # noqa: E402
from roarm import objects as O  # noqa: E402

cell = Cell.load()
problems = cell.validate()
if problems:
    sys.exit("config/cell.yaml: " + "; ".join(problems))
catalog, heldout = O.load_catalog()
from desk_sorter.app import kitting, qc  # noqa: E402

kits = kitting.KitBook.load(cell, catalog) if os.path.exists(kitting.KITS_PATH) and cell.trays else None


def mock_scene():
    if args.layout == "kit" and kits is not None:
        return W.MockWorld(catalog, cell, {n: (v["pos"], O.yaw_quat(float(v.get("yaw", 0.0))))
                                           for n, v in kits.demo_layout.items()})
    return W.MockWorld.random(catalog, cell, np.random.default_rng(args.seed), n=args.objects, heldout=heldout)


if args.backend == "sim" or world_kind == "sim":
    sim = RoArmSim(seed=args.seed, headless=args.headless, task="objects")
    sim.reset_objects(split="seen", seed=1000 + args.seed)

inner = make_backend(args.backend, port=args.port, host=args.host, realtime=not args.fast, sim=sim)
robot = SafeRobot(inner, {**cell.safety, "watchdog_s": 10.0} if args.backend == "sim" else cell.safety)
if world_kind == "mock":
    world = mock_scene()
elif world_kind == "sim":
    world = W.SimWorld(sim, cell)
elif world_kind == "camera":
    import yaml  # noqa: E402

    with open(os.path.join(ROOT, "config", "camera.yaml")) as f:
        cam_cfg = yaml.safe_load(f)
    src = args.camera or ("sim" if args.backend == "sim" else None)
    mock_world = None
    if args.backend == "mock":     # the mock robot moves MockWorld objects; a synthetic camera renders them
        src = src or "synthetic"
        mock_world = mock_scene()
    world = W.make_camera_world(catalog, cell, cam_cfg, source=src, detector=args.detector, sim=sim,
                                mock_world=mock_world)
else:
    world = W.FixedWorld(catalog, cell)
log = RunLog(args.backend)
log.event("config", backend=args.backend, world=world_kind, policy=args.policy, objects=world.visible(),
          calibration_verified=getattr(getattr(inner, "cal", None), "verified", None))
pace = not (args.fast and args.backend == "mock")
ex = Executor(robot, world, cell, catalog, policy=args.policy, log=log, pace=pace and args.backend != "sim",
              seed=args.seed)
vlm = VLMHook(cell.executor.get("vlm_server", "http://127.0.0.1:8767")) if args.vlm else None
voice = None
if args.voice:
    from desk_sorter.app.voice import WhisperVoice

    voice = WhisperVoice()
inspector = None
if kits is not None:
    import yaml  # noqa: E402

    with open(os.path.join(ROOT, "config", "camera.yaml")) as f:
        inspector = qc.make_inspector(world, cell, catalog, kits.tray, yaml.safe_load(f))
app = SorterApp(robot, world, cell, catalog, ex, log, vlm=vlm, threaded=args.backend != "sim", kits=kits,
                inspector=inspector)
if kits is not None:
    print(f"[desk_sorter] kits: {', '.join(kits.names())}; QC: {inspector.method if inspector else 'none (no camera)'}",
          flush=True)
print(f"[desk_sorter] backend={args.backend} world={world_kind} policy={args.policy} on table: {world.visible()}",
      flush=True)
print(f"[desk_sorter] run log: {log.path}", flush=True)
chat = None
if args.chat:
    from desk_sorter.app.chat import ChatSession, LineQueue  # noqa: E402

    def reset_scene():
        """New scene on the chosen backend (seed advances so 'reset' gives a different table)."""
        args.seed += 1
        mw = mock_world if world_kind == "camera" and args.backend == "mock" else (world if world_kind == "mock" else None)
        if mw is not None:
            fresh = mock_scene()
            mw.pose, mw.held, mw.prev_g, mw.hidden = fresh.pose, None, None, set()
        elif sim is not None:
            sim.reset_objects(split="seen", seed=1000 + args.seed)
        elif hasattr(world, "reset"):
            world.reset()

    chat = ChatSession(app, reset_fn=reset_scene)
    lines = LineQueue(os.path.join(ROOT, "logs", "chat.fifo")).start()
    chat.say(f"ready. on table: {world.visible()}. Type an instruction (e.g. 'put the lemon in bin 2'); 'help' for commands.")


def chat_tick():
    """Handle one typed line and print progress. -> False when the user quit."""
    line = lines.get_nowait()
    ok = True if line is None else chat.handle(line)
    chat.pump()
    return ok


import signal  # noqa: E402

signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
try:
    if args.backend == "sim":
        serve(app, args.ui_host, args.ui_port, voice, block=False)
        print(f"[desk_sorter] UI on http://{args.ui_host}:{args.ui_port}", flush=True)
        import time

        last = 0.0
        while simapp.is_running():
            if chat is not None and not chat_tick():
                break
            if app.process_next() is None:
                inner.step()
            if time.time() - last > 1.0:      # refresh what the web thread may read (Isaac: main thread only)
                world.visible()
                world.snapshot_png()
                inner.get_joints()
                last = time.time()
    elif chat is not None:
        import time

        serve(app, args.ui_host, args.ui_port, voice, block=False)
        while chat_tick():
            time.sleep(0.05)
    else:
        serve(app, args.ui_host, args.ui_port, voice, block=True)
except KeyboardInterrupt:
    pass
finally:
    app.close()
    robot.close()
    if sim is not None:
        simapp.close()
