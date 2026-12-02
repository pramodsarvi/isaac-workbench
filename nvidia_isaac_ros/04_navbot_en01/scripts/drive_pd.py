"""Classical self-balancing drive for NavBot-EN01 in plain Isaac Sim (no Isaac Lab, no learned policy).

Wheel torque (both wheels) = Kp*pitch + Kd*pitch_rate + Kv*(v - v_cmd);  yaw: differential torque Ky*(w_cmd - w).
Legs are position-held at a fixed leg length through the real four-bar tables (same setup as run_policy.py).

    python scripts/drive_pd.py --tune --headless                 # grid-search gains, prints the best, saves logs/pd_gains.json
    python scripts/drive_pd.py --headless --seconds 20 --cmd 0.1 0   # balance/drive with the saved gains
    python scripts/drive_pd.py --cmd 0.1 0.0                      # GUI on the VNC desktop
"""
import argparse, itertools, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(os.path.dirname(os.path.dirname(ROOT)), "tools")]
GAINS_FILE = os.path.join(ROOT, "logs/pd_gains.json")
p = argparse.ArgumentParser()
p.add_argument("--usd", default=os.path.join(ROOT, "assets/usd/navbot_en01/navbot_en01/navbot_en01.usda"))
p.add_argument("--cmd", type=float, nargs=2, default=[0.0, 0.0], help="forward speed [m/s], yaw rate [rad/s]")
p.add_argument("--leg", type=float, default=0.065, help="leg length [m]")
p.add_argument("--seconds", type=float, default=20.0); p.add_argument("--headless", action="store_true")
p.add_argument("--tune", action="store_true"); p.add_argument("--gains", type=float, nargs=4, metavar=("KP", "KD", "KV", "KY"))
p.add_argument("--record", help="write PNG frames to this dir (headless video)"); p.add_argument("--fps", type=int, default=25)
a = p.parse_args()
from isaacsim import SimulationApp
app = SimulationApp({"headless": a.headless or bool(a.record) or a.tune})
import numpy as np, torch
from isaacsim.core.api import World
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.prims import Articulation
from pxr import Usd, UsdPhysics
from navbot_en01.tables import LegTables

info = json.load(open(os.path.join(ROOT, "assets/model/model_info.json")))
TORQUE, DT = 0.1, 1 / 200
tab = LegTables("cpu")
world = World(stage_units_in_meters=1.0, physics_dt=DT, rendering_dt=1 / 50)
world.scene.add_default_ground_plane(); add_reference_to_stage(a.usd, "/World/robot")
root = next(pr for pr in Usd.PrimRange(world.stage.GetPrimAtPath("/World/robot")) if pr.HasAPI(UsdPhysics.ArticulationRootAPI))
bot = Articulation(root.GetPath().pathString); world.scene.add(bot); world.reset()
rec = None
if a.record:
    from sim_record import Recorder
    rec = Recorder(a.record, eye=(0.35, -0.35, 0.16), target=(0, 0, 0.05), res=(640, 480), stage=world.stage)
names = list(bot.dof_names); ix = lambda b: [names.index(f"{b}_l"), names.index(f"{b}_r")]
hip, knee, rod, wheel = ix("hip"), ix("knee"), ix("rod"), ix("wheel")
length = torch.tensor([a.leg]); th, kn, rd, _ = tab.joints_for_length(length)
q0 = np.zeros(len(names)); q0[hip] = th.item(); q0[knee] = kn.item(); q0[rod] = rd.item()
z0 = float(tab.base_height(length, info["wheel_radius"])) + 0.002

def rot_inv(q, v):
    w, xyz = q[0], q[1:]; t = 2 * np.cross(xyz, v); return v - w * t + np.cross(xyz, t)

def reset(pitch0=0.03, yaw0=0.0):
    bot.set_world_poses(positions=np.array([[0.0, 0.0, z0]]),
                        orientations=np.array([[np.cos(pitch0 / 2) * np.cos(yaw0 / 2), 0, np.sin(pitch0 / 2) * np.cos(yaw0 / 2), np.cos(pitch0 / 2) * np.sin(yaw0 / 2)]]))
    bot.set_joint_positions(q0[None]); bot.set_joint_position_targets(q0[None])
    bot.set_joint_velocities(np.zeros((1, len(names)))); bot.set_linear_velocities(np.zeros((1, 3))); bot.set_angular_velocities(np.zeros((1, 3)))
    bot.set_joint_efforts(np.zeros((1, len(names))))
    for _ in range(10): world.step(render=False)

def state():
    pos, quat = bot.get_world_poses(); q = quat[0]; vel = bot.get_velocities()[0]
    g = rot_inv(q, np.array([0, 0, -1.0])); pitch = np.arctan2(g[0], -g[2])      # >0 = leaning forward
    w = rot_inv(q, vel[3:]); v = rot_inv(q, vel[:3])
    return pos[0], pitch, w[1], w[2], v[0], -g[2]

def torques(gn, pitch, wy, wz, v, cmd):
    kp, kd, kv, ky = gn
    t = kp * pitch + kd * wy + kv * (v - cmd[0])
    dy = ky * (cmd[1] - wz)                                  # +yaw (left turn): right wheel faster
    return np.clip([t - dy, t + dy], -TORQUE, TORQUE)

def trial(gn, seconds, cmd=(0.0, 0.0), render_cb=None, log=False):
    reset(); steps = int(seconds / DT); err = 0.0
    for s in range(steps):
        pos, pitch, wy, wz, v, up = state()
        if up < np.cos(0.9) or pos[2] < 0.012:               # fell over
            return s * DT, err / max(s, 1), pos
        eff = np.zeros(len(names)); eff[wheel] = torques(gn, pitch, wy, wz, v, cmd); bot.set_joint_efforts(eff[None])
        err += abs(pitch)
        cap = render_cb is not None
        world.step(render=cap and (s % int(round(1 / DT / a.fps)) == 0) if rec else not a.headless)
        if rec and s % int(round(1 / DT / a.fps)) == 0: rec.grab()
        if log and s % 200 == 0:
            print(f"t={s*DT:5.1f}s x={pos[0]:+.3f} y={pos[1]:+.3f} z={pos[2]:.3f} pitch={np.degrees(pitch):+5.1f} deg v={v:+.3f} "
                  f"cmd={cmd[0]:+.2f}", flush=True)
    pos = state()[0]; return seconds, err / steps, pos

if a.tune:
    grid = itertools.product((0.06, 0.12, 0.2), (0.003, 0.01, 0.025), (-0.15, -0.05, 0.0, 0.05, 0.15))
    results = []
    for kp, kd, kv in grid:
        T, e, pos = trial((kp, kd, kv, 0.01), 6.0)
        drift = float(np.hypot(pos[0], pos[1])); results.append((T, -drift, -e, (kp, kd, kv)))
        print(f"kp={kp:.3f} kd={kd:.3f} kv={kv:+.2f}  survived {T:4.1f}s  drift {drift:.2f} m  mean|pitch| {np.degrees(e):4.1f} deg", flush=True)
    results.sort(key=lambda r: (r[0], r[1], r[2]), reverse=True)
    T, _, _, g = results[0]
    print(f"BEST: kp={g[0]} kd={g[1]} kv={g[2]} survived {T:.1f}s of 6.0s")
    json.dump({"kp": g[0], "kd": g[1], "kv": g[2], "ky": 0.01, "survived_s": T}, open(GAINS_FILE, "w"))
else:
    if a.gains: gn = tuple(a.gains)
    else:
        g = json.load(open(GAINS_FILE)); gn = (g["kp"], g["kd"], g["kv"], g["ky"])
    print("gains", gn)
    T, e, pos = trial(gn, a.seconds, tuple(a.cmd), render_cb=True if (rec or not a.headless) else None, log=True)
    print(f"RESULT survived {T:.1f}s of {a.seconds:.1f}s, final position ({pos[0]:+.2f}, {pos[1]:+.2f}) m, mean|pitch| {np.degrees(e):.1f} deg")
    if rec: print("frames:", rec.n)
app.close()
