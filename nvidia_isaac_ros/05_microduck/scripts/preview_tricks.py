"""Play the trick reference motions (src/microduck/tricks.py) open-loop on the Microduck in plain Isaac Sim.
This is a LOOK at the motions with stiff DEMO gains, not the trained skill: with the REAL XL330 gains open-loop playback
falls (balance must come from a policy; see scripts/train_tricks.py). Headless it doubles as a feasibility check:
every trick must stay upright and track its reference trunk height.

    python scripts/preview_tricks.py                          # GUI on the VNC desktop: plays the SHOW playlist, loops
    python scripts/preview_tricks.py --trick dance            # one trick, loops
    python scripts/preview_tricks.py --headless --check       # each trick 8 s: upright? joint/height tracking -> exit 0/1
"""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src")]
from microduck.model import ACTUATED, HOME, GAINS, SPAWN_Z
from microduck import tricks

report = os.path.join(ROOT, "logs/import_report.json")
DEFAULT_USD = (json.load(open(report))["usd"] if os.path.exists(report)
               else os.path.join(ROOT, "assets/usd/microduck/microduck.usda"))
p = argparse.ArgumentParser()
p.add_argument("--usd", default=DEFAULT_USD)
p.add_argument("--headless", action="store_true")
p.add_argument("--gains", choices=sorted(GAINS), default="demo")
p.add_argument("--trick", choices=tricks.NAMES, help="loop one trick instead of the playlist")
p.add_argument("--check", action="store_true", help="run every trick for --seconds each and report (implies headless)")
p.add_argument("--seconds", type=float, default=8.0, help="per trick with --check; total otherwise (0 = until closed)")
a = p.parse_args()
if not os.path.exists(a.usd):
    sys.exit(f"{a.usd} missing: run ./prepare.sh first")
headless = a.headless or a.check

from isaacsim import SimulationApp
app = SimulationApp({"headless": headless})
import math
import numpy as np
from isaacsim.core.api import World
from isaacsim.core.prims import Articulation
from isaacsim.core.utils.stage import add_reference_to_stage
from pxr import Usd, UsdPhysics

DT, RENDER_EVERY = 1 / 500, 10
world = World(stage_units_in_meters=1.0, physics_dt=DT, rendering_dt=DT * RENDER_EVERY)
world.scene.add_default_ground_plane()
add_reference_to_stage(a.usd, "/World/microduck")
root = next(pr for pr in Usd.PrimRange(world.stage.GetPrimAtPath("/World/microduck")) if pr.HasAPI(UsdPhysics.ArticulationRootAPI))
g = GAINS[a.gains]
for pr in Usd.PrimRange(root):                       # per-joint gains by NAME (USD angular drive units: per degree)
    if pr.IsA(UsdPhysics.RevoluteJoint) and pr.GetName() in g["max_torque"]:
        d = UsdPhysics.DriveAPI.Apply(pr, "angular")
        d.CreateStiffnessAttr().Set(g["kp"] * math.pi / 180); d.CreateDampingAttr().Set(g["kd"] * math.pi / 180)
        d.CreateMaxForceAttr().Set(g["max_torque"][pr.GetName()])
bot = Articulation(root.GetPath().pathString); world.scene.add(bot); world.reset()
names = list(bot.dof_names)
missing = [j for j in ACTUATED if j not in names]
assert not missing, f"joints missing in the articulation: {missing}"
idx = np.array([names.index(j) for j in ACTUATED]); home = np.array([HOME[j] for j in ACTUATED])

if not headless:
    from isaacsim.core.utils.viewports import set_camera_view
    set_camera_view(eye=np.array([0.35, -0.35, 0.22]), target=np.array([0.0, 0.0, 0.08]), camera_prim_path="/OmniverseKit_Persp")


def reset():
    q = np.zeros(len(names)); q[idx] = home
    bot.set_world_poses(positions=np.array([[0.0, 0.0, SPAWN_Z]]), orientations=np.array([[1.0, 0, 0, 0]]))
    bot.set_joint_positions(q[None]); bot.set_joint_position_targets(q[None])
    bot.set_joint_velocities(np.zeros((1, len(names)))); bot.set_linear_velocities(np.zeros((1, 3))); bot.set_angular_velocities(np.zeros((1, 3)))
    for _ in range(int(1.0 / DT)): world.step(render=False)          # settle 1 s in HOME
    return float(bot.get_world_poses()[0][0, 2])


def run(plan, seconds, z_home):
    """plan(t) -> (trick name, local time). Returns per-trick stats."""
    stats, step, last = {}, 0, None
    q = np.zeros(len(names))
    while app.is_running() and (seconds == 0 or step * DT < seconds):
        t = step * DT; name, tl = plan(t)
        if name != last:
            print(f"[tricks] t={t:5.1f}s -> {name}", flush=True); last = name
        ramp = min(1.0, tl / 0.5)                                    # blend in over 0.5 s from the previous pose
        off, dz = tricks.reference(name, tl)
        q[:] = bot.get_joint_positions()[0]; tgt = q.copy(); tgt[idx] = home + ramp * off
        bot.set_joint_position_targets(tgt[None])
        world.step(render=False); step += 1
        if not headless and step % RENDER_EVERY == 0: world.render()
        if step % 5 == 0 and tl > 0.5:
            pos, quat = bot.get_world_poses(); w, x, y, z = quat[0]; up = 1 - 2 * (x * x + y * y)
            qa = bot.get_joint_positions()[0][idx] - home
            s = stats.setdefault(name, {"up_min": 1.0, "jerr": [], "zerr": []})
            s["up_min"] = min(s["up_min"], float(up))
            s["jerr"].append(float(np.sqrt(np.mean((qa - off) ** 2))))
            s["zerr"].append(float(pos[0, 2] - (z_home + dz)))
    return stats


z_home = reset()
if a.check:
    ok_all = True; rows = []
    for name in ([a.trick] if a.trick else tricks.NAMES):
        z_home = reset()
        st = run(lambda t, n=name: (n, t), a.seconds, z_home)[name]
        jr = float(np.sqrt(np.mean(np.square(st["jerr"])))); zr = float(np.max(np.abs(st["zerr"])))
        ok = st["up_min"] > 0.85 and zr < 0.02
        ok_all &= ok
        rows.append(dict(trick=name, upright_min=round(st["up_min"], 3), joint_rms_rad=round(jr, 3), height_err_max_mm=round(1000 * zr, 1), ok=ok))
        print(f"[tricks] {name:12s} upright_min {st['up_min']:.3f}  joint rms err {jr:.3f} rad  max height err {1000*zr:5.1f} mm  "
              f"{'OK' if ok else 'FAIL'}", flush=True)
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    json.dump({"gains": a.gains, "seconds_each": a.seconds, "tricks": rows}, open(os.path.join(ROOT, "logs/preview_tricks.json"), "w"), indent=1)
    print("PREVIEW", "OK: every trick stays upright and tracks its height reference" if ok_all else "FAIL (see logs/preview_tricks.json)")
    app.close(); sys.exit(0 if ok_all else 1)
plan = (lambda t: (a.trick, t)) if a.trick else tricks.show
secs = a.seconds if (headless or a.seconds != 8.0) else 0.0           # GUI default: run until the window is closed
run(plan, secs, z_home)
app.close()
