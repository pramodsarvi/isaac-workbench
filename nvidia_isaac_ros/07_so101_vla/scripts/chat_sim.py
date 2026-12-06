"""Give the SO-101 text instructions while the Isaac Sim GUI stays open.

  ./run.sh scripts/chat_sim.py                      # scripted expert understands "<colour> cube" instructions
  ./run.sh scripts/chat_sim.py --policy server      # send the raw text to src/so101_vla/policy_server.py (VLA)

Type in the terminal that launched it, or from any other shell:   echo "pick up the red cube" > logs/chat.fifo
Web page: http://<host>:8780/ (--web-port, 0 = off): text box, Stop/Reset buttons, live front|wrist view.
Commands: any instruction | reset | new <colour> (reset, nothing run) | stop | help | quit
The expert only knows "pick {colour} cube and put it in the bowl"; free-form language needs a fine-tuned VLA (--policy server).
"""
import argparse
import base64
import io
import json
import os
import queue
import re
import sys
import threading
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("--policy", choices=["expert", "server"], default="expert")
parser.add_argument("--server", default="http://127.0.0.1:8770")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--max-seconds", type=float, default=30.0)
parser.add_argument("--web-port", type=int, default=8780, help="web page with a text box + live cameras (0 = off)")
parser.add_argument("--headless", action="store_true")
args, _ = parser.parse_known_args()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIFO = os.path.join(ROOT, "logs", "chat.fifo")
cmds = queue.Queue()


def reader_stdin():
    for line in sys.stdin:
        cmds.put(line.strip())


def reader_fifo():
    os.makedirs(os.path.dirname(FIFO), exist_ok=True)
    if not os.path.exists(FIFO):
        os.mkfifo(FIFO)
    fd = os.open(FIFO, os.O_RDWR)   # read+write keeps the pipe open between writers (no EOF)
    with os.fdopen(fd, "rb", buffering=0) as f:
        buf = b""
        while True:
            chunk = f.read(4096)
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                cmds.put(line.decode(errors="replace").strip())


threading.Thread(target=reader_stdin, daemon=True).start()
threading.Thread(target=reader_fifo, daemon=True).start()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless})

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "src"))
from so101_vla import contract as C  # noqa: E402
from so101_vla import expert  # noqa: E402
from so101_vla.sim_env import SO101Sim  # noqa: E402


def post(path, payload=None):
    req = urllib.request.Request(args.server + path, json.dumps(payload or {}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def b64png(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


LOG = []          # recent [chat] lines for the web page
LATEST = {"jpg": b""}


def say(msg):
    print(f"[chat] {msg}", flush=True)
    LOG.append(msg)
    del LOG[:-200]


PAGE = """<!doctype html><meta charset=utf-8><title>SO-101 chat</title>
<style>body{font:15px system-ui;max-width:760px;margin:20px auto;padding:0 12px}img{width:100%;border:1px solid #ccc;background:#222}
input{width:70%;padding:8px}button{padding:8px 12px}pre{background:#111;color:#ddd;padding:10px;height:220px;overflow:auto}</style>
<h3>SO-101: type an instruction</h3>
<img id=cam alt="front | wrist">
<form onsubmit="send(document.getElementById('t').value);return false">
<input id=t placeholder="pick up the red cube and put it in the bowl" autofocus>
<button>Send</button> <button type=button onclick="send('stop')">Stop</button>
<button type=button onclick="send('reset')">Reset scene</button></form>
<pre id=log></pre>
<script>
function send(t){fetch('/cmd',{method:'POST',body:t});document.getElementById('t').value=''}
setInterval(()=>{document.getElementById('cam').src='/frame.jpg?'+Date.now()},500);
setInterval(async()=>{const l=document.getElementById('log');const r=await (await fetch('/log')).text();
 if(l.textContent!==r){l.textContent=r;l.scrollTop=l.scrollHeight}},700);
</script>"""


def serve_web(port):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/frame.jpg"):
                self._send(LATEST["jpg"], "image/jpeg")
            elif self.path == "/log":
                self._send("\n".join(LOG).encode(), "text/plain; charset=utf-8")
            else:
                self._send(PAGE.encode(), "text/html; charset=utf-8")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            line = self.rfile.read(n).decode(errors="replace").strip()
            if line and self.path == "/cmd":
                cmds.put(line)
            self._send(b"ok", "text/plain")

    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()


def grab_frame():
    o = sim.observe()
    b = io.BytesIO()
    Image.fromarray(np.concatenate([o["front"], o["wrist"]], 1)).save(b, "JPEG", quality=80)
    LATEST["jpg"] = b.getvalue()


sim = SO101Sim(seed=args.seed, headless=args.headless)
sim.reset()
if args.web_port:
    threading.Thread(target=serve_web, args=(args.web_port,), daemon=True).start()
    say(f"web page: http://<this host>:{args.web_port}/")
frame_tick = 0
colours = list(sim.cubes)
say(f"ready ({args.policy}). cubes: {', '.join(colours)}. Type an instruction, e.g. 'pick up the {colours[0]} cube and put it in the bowl'. 'help' for commands.")

task = None   # running: {"text", "colour", "gen", "t", "hold"}


def start(text):
    low = text.lower()
    found = [c for c in colours if re.search(rf"\b{c}\b", low)]
    if args.policy == "expert":
        if len(found) != 1 or not re.search(r"\b(pick|grab|put|place|move|take)\b", low):
            say(f"expert needs one colour from {colours} and a verb like pick/put/place. Got: {text!r}")
            return None
        colour = found[0]
        p, yaw = sim.cube_pose(colour)
        gen = expert.plan(sim.q(), p[:2], yaw, sim.layout["bowl"], rng=sim.rng)
    else:
        colour = found[0] if len(found) == 1 else None   # only used to score; the model sees the raw text
        gen = None
        post("/reset")
    say(f"running: {text!r}" + (f" -> {colour} cube" if colour else ""))
    return {"text": text, "colour": colour, "gen": gen, "t": 0, "hold": 0}


def finish(t):
    if t["colour"]:
        ok = sim.success(t["colour"])
        say(f"{'SUCCESS' if ok else 'FAIL'}: {t['colour']} cube now at {sim.cube_pose(t['colour'])[0].round(3)}, "
            f"bowl at {sim.layout['bowl'].round(3)}")
    else:
        say("done")


while app.is_running():
    try:
        while True:
            line = cmds.get_nowait()
            low = line.lower().strip()
            if not low:
                continue
            if low in ("quit", "exit", "q"):
                app.close()
                sys.exit(0)
            if low == "help":
                say("instruction | reset | new <colour> | stop | quit")
            elif low == "stop":
                task = None
                say("stopped")
            elif low == "reset" or low.startswith("new "):
                want = low[4:].strip() if low.startswith("new ") else None
                task = None
                colour, tsk = sim.reset(colour=want if want in colours else None)
                say(f"scene reset. suggestion: {tsk!r}")
            elif task is not None:
                say("busy; 'stop' first")
            else:
                task = start(line)
    except queue.Empty:
        pass

    frame_tick += 1
    if args.web_port and frame_tick % 6 == 0:
        grab_frame()
    if task is None:
        sim.control_step()
        continue
    if task["hold"]:
        sim.control_step()
        task["hold"] -= 1
        if task["hold"] == 0:
            finish(task)
            task = None
        continue
    if args.policy == "expert":
        a = next(task["gen"], None)
        if a is None:
            task["hold"] = 15
            continue
    else:
        o = sim.observe()
        r = post("/act", {"front": b64png(o["front"]), "wrist": b64png(o["wrist"]),
                          "state": C.sim_to_lerobot(o["state"]).tolist(), "task": task["text"]})
        a = C.lerobot_to_sim(r["action"])
    sim.control_step(a)
    task["t"] += 1
    if task["t"] >= args.max_seconds * C.FPS:
        task["hold"] = 15

app.close()
