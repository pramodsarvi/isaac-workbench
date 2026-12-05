"""Stage-1 smoke: stand the Go2 under PD in a plain Isaac Sim scene (no Isaac Lab).
    ./run.sh                          # GUI (VNC :1)
    ./run.sh --headless --steps 1000  # batch: prints base height / tilt / joint error every second
Spawns at z = 0.42 m in the nominal pose (robot.py), holds that pose with a PD servo (default kp 100, kd 2; see --kp), and checks
that it settles standing: base height 0.25-0.40 m, tilt < 10 deg, joint error < 0.1 rad. The verdict is written to
logs/stand_check.json ({"ok": ...}) BEFORE app.close() (Kit shutdown can end the process before sys.exit runs);
common/run_training.sh gates on that file. Exit code 1 if not standing (best effort)."""
import argparse, json, math, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
p = argparse.ArgumentParser()
p.add_argument("--headless", action="store_true"); p.add_argument("--steps", type=int, default=0)
p.add_argument("--usd", default=None)
# Check servo, stiffer than the training PD (R.KP 25 / R.KD 0.5). Measured 2026-12-05 (Isaac Sim 6.1): at 25/0.5 the Go2 is
# upright (z 0.275 m, tilt ~4 deg) but sags 0.28-0.46 rad at the calves under its 16.3 kg weight and rocks (underdamped),
# so a 0.1 rad hold gate cannot pass; the trained policy compensates for that sag. At 100/2 it holds z 0.312 m, tilt 1 deg,
# max err 0.06 rad. This check is about the import (mass, collisions, drives); pass --kp 25 --kd 0.5 to see training gains.
p.add_argument("--kp", type=float, default=100.0, help="PD stiffness N*m/rad for the check (training uses R.KP=25)")
p.add_argument("--kd", type=float, default=2.0, help="PD damping N*m*s/rad for the check (training uses R.KD=0.5)")
a = p.parse_args()
if a.headless and a.steps == 0: a.steps = 1000                    # 5 s at 200 Hz
if a.steps: a.steps = max(a.steps, 400)                           # need >= 2 checks (one per second)
rep_path = os.path.join(ROOT, "assets/usd/go2/import_report.json")
usd = a.usd or (json.load(open(rep_path))["usd"] if os.path.exists(rep_path) else None)
if not usd: sys.exit("no USD: run tools/fetch_assets.sh && python scripts/import_urdf.py")

from isaacsim import SimulationApp
app = SimulationApp({"headless": a.headless})
import numpy as np
from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.prims import Articulation
from pxr import Usd, UsdPhysics
from go2_locomotion import robot as R

world = World(stage_units_in_meters=1.0, physics_dt=1 / 200, rendering_dt=1 / 50)
world.scene.add_default_ground_plane()
add_reference_to_stage(usd, "/World/Go2")
root = next(pr for pr in Usd.PrimRange(world.stage.GetPrimAtPath("/World/Go2")) if pr.HasAPI(UsdPhysics.ArticulationRootAPI))
bot = Articulation(root.GetPath().pathString); world.scene.add(bot); world.reset()
names = list(bot.dof_names); idx = [names.index(j) for j in R.JOINTS]
q0 = np.zeros(len(names)); q0[idx] = R.default_vector()
kp = np.full(len(names), a.kp); kd = np.full(len(names), a.kd)
bot.set_gains(kps=kp[None], kds=kd[None])          # runtime gains in SI (rad), whatever the importer wrote
bot.set_world_poses(positions=np.array([[0, 0, R.INIT_HEIGHT]]), orientations=np.array([[1.0, 0, 0, 0]]))
bot.set_joint_positions(q0[None]); bot.set_joint_velocities(np.zeros((1, len(names))))
# world.reset() already stepped with the legs straight (q = 0) through the ground: PhysX depenetration left the root
# spinning (measured -18 rad/s roll on 2026-12-05) and set_world_poses keeps velocities -> it landed on its back. Zero them.
bot.set_velocities(np.zeros((1, 6)))
step, ok, z, tilt, err = 0, False, float("nan"), float("nan"), float("nan")
while app.is_running() and (a.steps == 0 or step < a.steps):
    bot.set_joint_position_targets(q0[None])
    world.step(render=not a.headless); step += 1
    if step % 200 == 0:
        pos, quat = bot.get_world_poses(); z = float(pos[0, 2]); w, x, y, _ = quat[0]
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))
        err = float(np.abs(bot.get_joint_positions()[0][idx] - q0[idx]).max())
        ok = 0.25 < z < 0.40 and tilt < 10 and err < 0.1
        print(f"t={step/200:4.1f}s base z {z:.3f} m  tilt {tilt:4.1f} deg  max joint err {err:.3f} rad  "
              f"{'STANDING' if ok else 'not standing'}", flush=True)
print("STAND OK" if ok else "STAND FAILED", flush=True)
os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
json.dump({"ok": bool(ok), "kp": float(kp[0]), "kd": float(kd[0]), "base_z": z, "tilt_deg": tilt, "max_joint_err": err, "steps": step},
          open(os.path.join(ROOT, "logs/stand_check.json"), "w"), indent=1)
app.close()
sys.exit(0 if ok else 1)
