"""Language-driven pick-and-place: a local VLM (Qwen2.5-VL) reads the instruction + wrist image, our controller acts.

  1. survey: the arm looks at the table with the wrist camera (up to three base angles)
  2. ground: Qwen2.5-VL returns boxes for the object to pick and the place target (src/roarm/vlm_server.py)
  3. locate: box + depth + camera model -> 3D position and yaw of the object / place target
  4. act: the scripted controller (src/roarm/expert.py) grasps and releases at the located positions

  ./run_vlm.sh                                    GUI, demo instructions
  ./run_vlm.sh --headless --record                writes logs/vlm_demo.gif + logs/vlm_ground_*.png
  ./run_vlm.sh -i "put the green cube on top of the red cube"
"""
import argparse
import re
import time
import base64
import io
import json
import os
import sys
import urllib.request

DEMO = ["put the red cube in the tray",
        "stack the blue cube on top of the green cube",
        "put the cube that is on top of another cube into the tray"]

parser = argparse.ArgumentParser()
parser.add_argument("-i", "--instruction", action="append", help="instruction(s); default: a demo sequence")
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--server", default="http://127.0.0.1:8767")
parser.add_argument("--headless", action="store_true")
parser.add_argument("--record", action="store_true")
parser.add_argument("--interactive", action="store_true",
                    help="keep running; take instructions from the web page on --port")
parser.add_argument("--port", type=int, default=8780)
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from roarm import expert  # noqa: E402
from roarm import kinematics as K  # noqa: E402
from roarm import perception, scene  # noqa: E402
from roarm.sim_env import FPS, RoArmSim, home_pose  # noqa: E402

LOGS = os.path.join(ROOT, "logs")
VIEWS = (0.0, 0.65, -0.65, -1.5)  # last one looks at the tray (a cube sitting in it is invisible otherwise)


def ground(rgb, instruction):
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, "PNG")
    req = urllib.request.Request(args.server + "/ground",
                                 json.dumps({"image": base64.b64encode(b.getvalue()).decode(),
                                             "instruction": instruction}).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def locate(box, depth, q):
    """3D object under a VLM box. The box is only a hint: start from the points standing above the table in the
    inner box, then grow over the whole top face (same height, connected in xy) in a wider window, so a loose or
    shifted box does not bias the centre."""
    H, W = depth.shape

    def points(x0, y0, x1, y1):
        x0, x1 = int(max(x0, 0)), int(min(x1, W - 1))
        y0, y1 = int(max(y0, 0)), int(min(y1, H - 1))
        vs, us = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        vs, us = vs.ravel(), us.ravel()
        d = depth[vs, us]
        ok = np.isfinite(d) & (d > 0.01) & (d < 2.0)
        p = K.unproject(us[ok] * 1.0, vs[ok] * 1.0, d[ok], q)
        return p[(p[:, 2] > 0.006) & (p[:, 2] < 0.12)]

    x0, y0, x1, y1 = box
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0), (y1 - y0)
    seed = points(cx - 0.4 * w, cy - 0.4 * h, cx + 0.4 * w, cy + 0.4 * h)
    if len(seed) < 20:
        return None
    top_z = np.percentile(seed[:, 2], 95)
    c = seed[np.abs(seed[:, 2] - top_z) < 0.006].mean(0)[:2]
    wide = points(cx - 1.2 * w, cy - 1.2 * h, cx + 1.2 * w, cy + 1.2 * h)
    face = wide[np.abs(wide[:, 2] - top_z) < 0.006]
    for _ in range(3):  # grow: keep top-height points within one object size of the current centre
        near = face[np.linalg.norm(face[:, :2] - c, axis=1) < 0.03]
        if len(near) < 20:
            break
        c = near[:, :2].mean(0)
    return {"xy": c, "top": float(top_z), "yaw": perception.square_yaw(near[:, :2] if len(near) >= 20 else face[:, :2])}


COLOURS = ("red", "green", "blue")
TABLE_WORDS = re.compile(r"outside|out of|off (of )?the tray|on the table|onto the table|away from the tray|not in the tray")


def wants_table(instruction):
    return bool(TABLE_WORDS.search(instruction.lower()))


def colour_ok(instruction, label):
    """Reject a box whose label has a different colour than the one named in the instruction (the VLM tends to box
    another cube when the requested one is hidden or already in the tray)."""
    want = [c for c in COLOURS if c in instruction.lower().split("tray")[0].split(" in ")[0].split(" on ")[0]]
    return not want or any(c in label.lower() for c in want)


def box_colour_ok(rgb, box, instruction):
    """Pixel check: the box must really contain the colour named for the object to pick (labels from the VLM can be
    wrong: it happily calls a red cube 'blue cube')."""
    want = [c for c in COLOURS if c in instruction.lower().split("tray")[0].split(" in ")[0].split(" on ")[0]]
    if not want:
        return True
    x0, y0, x1, y1 = [int(v) for v in box]
    h, w = rgb.shape[:2]
    patch = rgb[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)].astype(int)
    if patch.size == 0:
        return False
    r, g, b = patch[..., 0], patch[..., 1], patch[..., 2]
    dom = {"red": (r > g + 40) & (r > b + 40), "green": (g > r + 25) & (g > b + 25), "blue": (b > r + 40) & (b > g + 20)}
    frac = dom[want[0]].mean()
    return frac > 0.12


VERB = r"(put|pick|place|move|stack|take|bring|set)"


def decompose(instruction):
    """Split a compound instruction into single pick-and-place steps (the VLM grounds one pick + one place at a time).
    - "stack the three cubes" / "put all cubes on top of each other"  -> tower: green on red, blue on green
    - "A then B", "A and then B", "A; B", and "A and B" when B names another coloured object -> sequential steps
    """
    low = instruction.lower().strip()
    coloured = [c for c in COLOURS if c in low]
    if re.search(r"stack|tower|pile|on top of each other|one on another", low) and (
            len(coloured) != 2 and re.search(r"three|all|3|cubes|them", low) or len(coloured) == 3):
        order = [c for c in COLOURS if c in low] if len(coloured) == 3 else list(COLOURS)
        return [f"put the {upper} cube on the {lower} cube" for lower, upper in zip(order, order[1:])]
    parts = [p.strip() for p in re.split(r"\s*(?:;|,\s*then|\band then\b|\bthen\b)\s*", low) if p.strip()]
    out = []
    for part in parts:
        sub = re.split(r"\s+and\s+(?=" + VERB + r"\b[^.]*\b(?:" + "|".join(COLOURS) + r")\b)", part)
        out += [x.strip() for x in sub if x.strip()]
    return out or [instruction]


def free_table_spot(sim, avoid_xy=()):
    """Reachable table point away from the tray, from the other cubes and from `avoid_xy`; scored by clearance."""
    others = [sim.cube_pose(n)[0][:2] for n in sim.cubes] + [np.asarray(a) for a in avoid_xy]
    best = None
    for r in (0.17, 0.20, 0.23):
        for a in np.arange(-1.2, 1.21, 0.15):
            xy = np.array([r * np.cos(a), r * np.sin(a)])
            if np.all(np.abs(xy - scene.TRAY_CENTER) < scene.TRAY_SIZE / 2 + 0.05):
                continue
            clear = min(np.linalg.norm(xy - o) for o in others)
            if clear < 0.06:
                continue
            _, err = K.ik_grasp(np.array([*xy, scene.CUBE / 2 + 0.012]), gripper=K.GRIPPER_CLOSED)
            if err > 0.004:
                continue
            if best is None or clear > best[0]:
                best = (clear, xy)
    return None if best is None else best[1]


def look_and_ground(sim, instruction, tag):
    """Survey from each view until the VLM finds the object to pick."""
    for i, yaw in enumerate(VIEWS):
        q = K.survey_pose(look_at=(0.21 * np.cos(-yaw), 0.21 * np.sin(-yaw), 0.0), yaw=yaw)
        q[3] = K.GRIPPER_CLOSED
        run(expert_joint_move(sim.q(), q, int(1.2 * FPS)), sim)
        for _ in range(int(0.3 * FPS)):
            sim.control_step()
        rgb, depth, qm = sim.capture_rgbd()
        g = ground(rgb, instruction)
        say(f"[vlm]    view {i}: {g['ms'] / 1000:.1f}s  {g['raw'].strip()}")
        pick = g.get("pick")
        if pick and not colour_ok(instruction, pick.get("label", "")):
            say(f"[vlm]    view {i}: rejected '{pick['label']}' (instruction asks for a different colour)")
            pick = None
        if pick and pick.get("box") and not box_colour_ok(rgb, pick["box"], instruction):
            say(f"[vlm]    view {i}: rejected '{pick['label']}' box: wrong colour inside the box")
            pick = None
        if args.record:
            img = Image.fromarray(rgb)
            dr = ImageDraw.Draw(img)
            for key, col in (("pick", (255, 220, 0)), ("place", (0, 220, 255))):
                if g.get(key) and g[key].get("box"):
                    dr.rectangle(g[key]["box"], outline=col, width=3)
                    dr.text((g[key]["box"][0], g[key]["box"][1] - 12), f"{key}: {g[key]['label']}", fill=col)
            dr.text((8, 8), instruction, fill=(255, 255, 255))
            img.save(os.path.join(LOGS, f"vlm_ground_{tag}_view{i}.png"))
        if pick and pick.get("box"):
            obj = locate(pick["box"], depth, qm)
            if obj is not None:
                place = g.get("place") or {}
                tgt = locate(place["box"], depth, qm) if place.get("box") else None
                return pick, obj, place, tgt
    return None, None, None, None


def refine(sim, est, tag):
    """Second look: aim the wrist camera straight at a grounded object and re-measure it without occlusion."""
    x, y = est["xy"]
    yaw = -np.arctan2(y, x)
    q = K.survey_pose(look_at=(x, y, 0.0), yaw=yaw)
    q[3] = K.GRIPPER_CLOSED
    run(expert_joint_move(sim.q(), q, int(1.0 * FPS)), sim)
    for _ in range(int(0.3 * FPS)):
        sim.control_step()
    rgb, depth, qm = sim.capture_rgbd()
    c = np.linalg.inv(K.camera_pose(qm)) @ np.r_[x, y, est["top"], 1.0]
    u, v = K.CX + K.FX * c[0] / -c[2], K.CY - K.FY * c[1] / -c[2]
    new = locate((u - 45, v - 45, u + 45, v + 45), depth, qm)
    if new is None or np.linalg.norm(new["xy"] - est["xy"]) > 0.04:
        return est
    say(f"[refine] {tag}: {np.round(est['xy'], 3)} -> {np.round(new['xy'], 3)}")
    return new


def expert_joint_move(q_from, q_to, n):
    for s in expert._smooth(n):
        yield (q_from + s * (q_to - q_from)).astype(np.float32)


frames = []


LIVE = {"jpeg": b"", "log": [], "queue": None}


def say(msg):
    print(msg, flush=True)
    LIVE["log"].append(msg)
    del LIVE["log"][:-60]


def publish():
    o = sim.observe()
    b = io.BytesIO()
    Image.fromarray(np.concatenate([o["scene"], o["wrist"]], 1)).save(b, "JPEG", quality=85)
    LIVE["jpeg"] = b.getvalue()


def run(targets, sim):
    for i, t in enumerate(targets):
        sim.control_step(t)
        if args.interactive and i % 2 == 0:
            publish()
        if args.record:
            o = sim.observe()
            if len(frames) % 2 == 0 or True:
                frames.append(Image.fromarray(np.concatenate([o["scene"], o["wrist"]], 1)))


sim = RoArmSim(seed=args.seed, headless=args.headless, hires_wrist=True)
sim.reset()
# a fixed, readable layout for the demo: three cubes spread in front of the arm
for (name, cube), (x, y, yaw) in zip(sim.cubes.items(), ((0.21, -0.09, 0.3), (0.17, 0.06, -0.2), (0.19, -0.17, 0.5))):
    cube.set_world_poses(positions=np.array([[x, y, scene.CUBE / 2 + 0.001]]),
                         orientations=np.array([[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]]))
for _ in range(FPS):
    sim.control_step()

def do_task(k, instruction):
    say(f"[task]   {instruction}")
    pick, obj, place, tgt = look_and_ground(sim, instruction, k)
    if obj is None:
        say("[task]   VLM did not find the object to pick in any view")
        return
    obj = refine(sim, obj, pick["label"])
    if wants_table(instruction):
        spot = free_table_spot(sim, avoid_xy=[obj["xy"]])
        if spot is None:
            say("[task]   no free reachable table spot found")
            return
        place_xyz = np.array([spot[0], spot[1], scene.CUBE / 2 + 0.012])
        where = f"on the table at {place_xyz.round(3)} (outside the tray)"
    elif tgt is not None and "tray" not in place.get("label", "").lower():
        tgt = refine(sim, tgt, place["label"])
        # release just above the target's top surface (stacking)
        place_xyz = np.array([tgt["xy"][0], tgt["xy"][1], tgt["top"] + scene.CUBE / 2 + 0.012])
        where = f"on '{place['label']}' at {place_xyz.round(3)}"
    else:
        place_xyz, where = None, "in the tray"
    say(f"[act]    pick '{pick['label']}' at {obj['xy'].round(3)} (top {obj['top']:.3f} m, yaw "
          f"{np.degrees(obj['yaw']):.0f} deg) -> place {where}")
    # grasp height from the measured top (works for cubes on the table or on top of another cube)
    plan = expert.plan(sim.q(), obj["xy"], obj["yaw"], slot_index=k, fps=FPS, rng=np.random.default_rng(k),
                       place_xyz=place_xyz, grasp_z=obj["top"] - 0.4 * scene.CUBE)
    run(plan, sim)
    for _ in range(FPS):
        sim.control_step()
    state = {n: sim.cube_pose(n)[0].round(3).tolist() for n in sim.cubes}
    say(f"[result] cubes now: {state}  in tray: {[n for n in sim.cubes if sim.in_tray(n)]}")


if args.interactive:
    import queue
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    PAGE = b"""<!doctype html><meta charset=utf-8><title>RoArm-M2-S</title>
<style>body{font:15px system-ui;background:#111;color:#eee;margin:16px;max-width:1100px}
img{width:100%;image-rendering:auto;border:1px solid #444}input{width:75%;padding:8px;font-size:15px}
button{padding:8px 14px;font-size:15px}pre{background:#000;padding:8px;height:200px;overflow:auto}</style>
<h3>RoArm-M2-S &mdash; language control (left: scene camera, right: wrist camera)</h3>
<img id=f src=/frame.jpg><p><input id=t placeholder="e.g. put the red cube in the tray" autofocus>
<button onclick=go()>Send</button> <button onclick=rs()>Reset scene</button>
<pre id=l></pre><script>
const t=document.getElementById('t');t.onkeydown=e=>{if(e.key=='Enter')go()};
function go(){fetch('/instruct',{method:'POST',body:t.value});t.value=''}
function rs(){fetch('/reset',{method:'POST'})}
setInterval(()=>{document.getElementById('f').src='/frame.jpg?'+Date.now()},250);
setInterval(async()=>{const r=await fetch('/log');const l=document.getElementById('l');l.textContent=(await r.text());l.scrollTop=l.scrollHeight},800);
</script>"""

    LIVE["queue"] = queue.Queue()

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
                self._send(LIVE["jpeg"], "image/jpeg")
            elif self.path.startswith("/log"):
                self._send("\n".join(LIVE["log"]).encode(), "text/plain")
            else:
                self._send(PAGE, "text/html")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            text = self.rfile.read(n).decode().strip()
            LIVE["queue"].put(("reset", "") if self.path == "/reset" else ("task", text))
            self._send(b"ok", "text/plain")

    threading.Thread(target=ThreadingHTTPServer(("0.0.0.0", args.port), H).serve_forever, daemon=True).start()
    say(f"[ui]     open http://<host>:{args.port}/  and type an instruction")
    k = 0
    while app.is_running():
        try:
            kind, text = LIVE["queue"].get_nowait()
        except queue.Empty:
            sim.control_step()
            publish()
            time.sleep(0.15)  # idle: ~5 fps; rendering flat out starves training jobs sharing the GPU
            continue
        if kind == "reset":
            args.seed += 1
            sim.reset()
            say("[ui]     scene reset")
        elif text:
            steps = decompose(text)
            if len(steps) > 1:
                say(f"[plan]   {len(steps)} steps: " + " | ".join(steps))
            for step in steps:
                do_task(k, step)
                k += 1
            run(expert_joint_move(sim.q(), home_pose(), FPS), sim)
            say("[ui]     done - waiting for the next instruction")
    app.close()
    sys.exit(0)

k = 0
for instruction in args.instruction or DEMO:
    for step in decompose(instruction):
        do_task(k, step)
        k += 1

run(expert_joint_move(sim.q(), home_pose(), FPS), sim)
if args.record and frames:
    small = [f.resize((384, 192)).quantize(128) for f in frames[::3]]
    small[0].save(os.path.join(LOGS, "vlm_demo.gif"), save_all=True, append_images=small[1:], duration=200, loop=0,
                  optimize=True)
    print(f"[record] logs/vlm_demo.gif ({len(small)} frames)")
if not args.headless:
    while app.is_running():
        sim.control_step()
app.close()
