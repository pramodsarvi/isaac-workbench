"""NavBot-EN01 roaming demo in plain Isaac Sim (no Isaac Lab, no learned policy): self-balancing, driving, turning,
obstacle avoidance with a simulated range sensor, leg-height changes and push recovery.

Layers (all on one 200 Hz physics loop):
  balance  : wheel torque = Kp*pitch + Kd*pitch_rate + Kv*(v - v_cmd), yaw by differential torque (same law as drive_pd.py,
             but stepped once per physics step in the GUI too: world.step(render=True) would run 4 physics steps per
             controller update and the robot wobbles/falls).
  legs     : hip/knee/rod position targets from the real four-bar tables for the commanded leg length (45..85 mm).
  sensor   : 31 horizontal PhysX raycasts over +-90 deg, 0.8 m range, from the body (yaw only, so the ground is never hit).
  navigate : 20 Hz; steer to the free heading (enough clearance over a +-~20 deg corridor) closest to the goal; slow down
             near obstacles, turn in place when boxed in. Goals cycle through waypoints around the arena.

  python scripts/roam.py                                  # GUI on the VNC desktop (keys below)
  python scripts/roam.py --headless --seconds 120         # autonomous run, prints goals reached / clearance / falls
  python scripts/roam.py --headless --seconds 120 --test  # + scripted leg-height changes and pushes
  python scripts/roam.py --record /tmp/frames --seconds 60  # headless PNG frames (encode with ../../tools/encode_mp4.py)

GUI keys: TAB auto/manual | W/S or Up/Down: forward/back | A/D or Left/Right: turn | R/F: legs up/down
          P: push the robot | SPACE: stop (manual) | the sensor keeps blocking forward motion into obstacles in manual too.
"""
import argparse, json, math, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(os.path.dirname(os.path.dirname(ROOT)), "tools")]
p = argparse.ArgumentParser()
p.add_argument("--usd", default=os.path.join(ROOT, "assets/usd/navbot_en01/navbot_en01/navbot_en01.usda"))
p.add_argument("--headless", action="store_true")
p.add_argument("--seconds", type=float, default=0.0, help="0 = run until the window is closed (GUI); headless default 120")
p.add_argument("--gains", type=float, nargs=4, default=[0.06, 0.025, 0.15, 0.03], metavar=("KP", "KD", "KV", "KY"))
p.add_argument("--speed", type=float, default=0.12, help="max forward speed command [m/s]")
p.add_argument("--leg", type=float, default=0.065, help="initial leg length [m]")
p.add_argument("--test", action="store_true", help="scripted leg-height changes and pushes during the run")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--record", help="write PNG frames to this dir (implies headless)"); p.add_argument("--fps", type=int, default=25)
a = p.parse_args()
headless = a.headless or bool(a.record)
if headless and a.seconds == 0: a.seconds = 120.0

from isaacsim import SimulationApp
app = SimulationApp({"headless": headless})
import numpy as np, torch, carb
from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid, VisualCylinder
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.prims import Articulation
from omni.physx import get_physx_scene_query_interface
from pxr import Usd, UsdPhysics
from navbot_en01.tables import LegTables

info = json.load(open(os.path.join(ROOT, "assets/model/model_info.json")))
TORQUE, DT, NAV_EVERY = 0.1, 1 / 200, 10
LEG_MIN, LEG_MAX = 0.045, 0.085
RAYS = np.radians(np.linspace(-90, 90, 31)); RANGE, RAY_START, RAY_Z = 0.8, 0.07, 0.03
CLEAR, STOP_DIST, ROBOT_R = 0.30, 0.16, 0.07
rng = np.random.default_rng(a.seed)

# ---------------------------------------------------------------- scene: arena walls, box obstacles, goal markers
world = World(stage_units_in_meters=1.0, physics_dt=DT, rendering_dt=1 / 50)
world.scene.add_default_ground_plane()
add_reference_to_stage(a.usd, "/World/robot")
HALF = 1.5
OBST = []   # (x, y, sx, sy) for clearance bookkeeping
def box(name, x, y, sx, sy, h=0.18, color=(0.75, 0.35, 0.15)):
    world.scene.add(FixedCuboid(prim_path=f"/World/arena/{name}", name=name, position=np.array([x, y, h / 2]),
                                scale=np.array([sx, sy, h]), size=1.0, color=np.array(color)))
    OBST.append((x, y, sx, sy))
for i, (x, y, sx, sy) in enumerate([(0, HALF, 2 * HALF, 0.04), (0, -HALF, 2 * HALF, 0.04),
                                    (HALF, 0, 0.04, 2 * HALF), (-HALF, 0, 0.04, 2 * HALF)]):
    box(f"wall{i}", x, y, sx, sy, h=0.12, color=(0.5, 0.5, 0.55))
for i, (x, y, sx, sy) in enumerate([(0.45, 0.0, 0.15, 0.6), (-0.45, 0.35, 0.3, 0.15), (0.0, -0.7, 0.4, 0.15),
                                    (-0.6, -0.55, 0.15, 0.15), (0.75, 0.75, 0.2, 0.2), (-0.15, 0.85, 0.15, 0.3),
                                    (0.9, -0.6, 0.15, 0.15)]):
    box(f"obst{i}", x, y, sx, sy)
GOALS = np.array([[1.1, 1.1], [-1.1, 1.1], [-1.1, -1.1], [1.1, -1.1], [0.0, 0.3], [1.15, 0.0], [-1.1, 0.0]])
markers = []
for i, g in enumerate(GOALS):
    markers.append(world.scene.add(VisualCylinder(prim_path=f"/World/goals/g{i}", name=f"g{i}", radius=0.05, height=0.004,
                                                  position=np.array([g[0], g[1], 0.002]), color=np.array([0.3, 0.3, 0.3]))))

root = next(pr for pr in Usd.PrimRange(world.stage.GetPrimAtPath("/World/robot")) if pr.HasAPI(UsdPhysics.ArticulationRootAPI))
bot = Articulation(root.GetPath().pathString); world.scene.add(bot); world.reset()
names = list(bot.dof_names); ix = lambda b: [names.index(f"{b}_l"), names.index(f"{b}_r")]
hip, knee, rod, wheel = ix("hip"), ix("knee"), ix("rod"), ix("wheel")
tab = LegTables("cpu")
sq = get_physx_scene_query_interface()

rec = None
if a.record:
    from sim_record import Recorder
    rec = Recorder(a.record, eye=(0.0, -2.3, 2.2), target=(0, 0, 0), res=(960, 720), stage=world.stage)
draw = None
if not headless:
    from isaacsim.core.utils.extensions import enable_extension
    from isaacsim.core.utils.viewports import set_camera_view
    enable_extension("isaacsim.util.debug_draw")
    from isaacsim.util.debug_draw import _debug_draw
    draw = _debug_draw.acquire_debug_draw_interface()
    set_camera_view(eye=np.array([0.0, -2.6, 2.4]), target=np.array([0.0, 0.0, 0.0]), camera_prim_path="/OmniverseKit_Persp")

# ---------------------------------------------------------------- robot state / control
def rot_inv(q, v):
    w, xyz = q[0], q[1:]; t = 2 * np.cross(xyz, v); return v - w * t + np.cross(xyz, t)

def leg_joints(length):
    th, kn, rd, _ = tab.joints_for_length(torch.tensor([length]))
    q = np.zeros(len(names)); q[hip] = th.item(); q[knee] = kn.item(); q[rod] = rd.item(); return q

def reset(x=-1.1, y=-1.1, yaw=0.0, leg=a.leg, pitch0=0.02):
    z0 = float(tab.base_height(torch.tensor([leg]), info["wheel_radius"])) + 0.002
    q = leg_joints(leg)
    bot.set_world_poses(positions=np.array([[x, y, z0]]),
                        orientations=np.array([[math.cos(pitch0 / 2) * math.cos(yaw / 2), -math.sin(pitch0 / 2) * math.sin(yaw / 2),
                                                math.sin(pitch0 / 2) * math.cos(yaw / 2), math.cos(pitch0 / 2) * math.sin(yaw / 2)]]))
    bot.set_joint_positions(q[None]); bot.set_joint_position_targets(q[None])
    bot.set_joint_velocities(np.zeros((1, len(names)))); bot.set_linear_velocities(np.zeros((1, 3))); bot.set_angular_velocities(np.zeros((1, 3)))
    bot.set_joint_efforts(np.zeros((1, len(names))))
    for _ in range(10): world.step(render=False)

def state():
    pos, quat = bot.get_world_poses(); q = quat[0]; vel = bot.get_velocities()[0]
    g = rot_inv(q, np.array([0, 0, -1.0])); pitch = math.atan2(g[0], -g[2])          # >0 = leaning forward
    w = rot_inv(q, vel[3:]); v = rot_inv(q, vel[:3])
    fwd = np.array([1 - 2 * (q[2] ** 2 + q[3] ** 2), 2 * (q[1] * q[2] + q[0] * q[3])])  # body x axis in the world xy plane
    return dict(pos=pos[0], yaw=math.atan2(fwd[1], fwd[0]), pitch=pitch, wy=w[1], wz=w[2], v=v[0], up=-g[2])

def wheel_torques(s, v_cmd, w_cmd):
    kp, kd, kv, ky = a.gains
    t = kp * s["pitch"] + kd * s["wy"] + kv * (s["v"] - v_cmd)
    dy = ky * (w_cmd - s["wz"])                               # +yaw (left turn): right wheel faster
    return np.clip([t - dy, t + dy], -TORQUE, TORQUE)

def scan(s):
    """Distance to the nearest obstacle along each ray (RANGE if none), measured from the robot centre."""
    out = np.full(len(RAYS), RANGE); px, py = s["pos"][0], s["pos"][1]
    for i, r in enumerate(RAYS):
        c, sn = math.cos(s["yaw"] + r), math.sin(s["yaw"] + r)
        hit = sq.raycast_closest(carb.Float3(px + RAY_START * c, py + RAY_START * sn, RAY_Z), carb.Float3(c, sn, 0.0), RANGE - RAY_START)
        if hit["hit"] and not str(hit.get("rigidBody", "")).startswith("/World/robot"):
            out[i] = RAY_START + hit["distance"]
    return out

def wrap(x): return (x + math.pi) % (2 * math.pi) - math.pi

def corridor(d):
    """Clearance of each candidate heading: min range over rays whose lateral offset from the heading is < robot width."""
    return np.array([min(d[j] for j in range(len(RAYS))
                         if abs(RAYS[j] - h) < 1e-6 or d[j] * abs(math.sin(RAYS[j] - h)) < ROBOT_R + 0.04 and abs(RAYS[j] - h) < math.pi / 2)
                     for h in RAYS])

class Nav:
    def __init__(self): self.goal_i, self.heading, self.reached, self.turning = 0, 0.0, 0, 0
    def step(self, s, d):
        gx, gy = GOALS[self.goal_i] - s["pos"][:2]; dist = math.hypot(gx, gy)
        if dist < 0.12:
            self.reached += 1; print(f"[roam] goal {self.goal_i} reached ({self.reached} total)", flush=True)
            self.goal_i = (self.goal_i + 1) % len(GOALS); return 0.0, 0.0
        g_rel = wrap(math.atan2(gy, gx) - s["yaw"]); cl = corridor(d)
        need = np.minimum(CLEAR, dist + 0.05)                 # a goal closer than CLEAR just needs a path to the goal
        free = np.where(cl >= need)[0]
        if self.turning > 0 or len(free) == 0 or abs(g_rel) > math.radians(110) and (cl[len(RAYS) // 2] < CLEAR or abs(g_rel) > 2.5):
            # boxed in, or the goal is behind us: turn in place towards the more open side / the goal
            if self.turning <= 0:
                self.turn_dir = math.copysign(1.0, g_rel if len(free) else (d[RAYS > 0].mean() - d[RAYS < 0].mean()))
                self.turning = 8
            self.turning -= 1
            if len(free) and abs(g_rel) < math.radians(60): self.turning = 0
            return 0.0, 0.9 * self.turn_dir
        h = RAYS[free[np.argmin(np.abs(RAYS[free] - g_rel) + 0.15 * np.abs(RAYS[free] - self.heading))]]
        self.heading = h
        front = cl[np.argmin(np.abs(RAYS - h))]
        v = a.speed * float(np.clip((front - STOP_DIST) / 0.25, 0.0, 1.0)) * max(0.0, math.cos(h)) * float(np.clip(dist / 0.25, 0.4, 1.0))
        return v, float(np.clip(2.0 * h, -1.0, 1.0))

def clearance(p):
    """Gap between the robot footprint (circle ROBOT_R) and the nearest obstacle/wall box, from known geometry."""
    best = 9.0
    for x, y, sx, sy in OBST:
        dx = max(abs(p[0] - x) - sx / 2, 0.0); dy = max(abs(p[1] - y) - sy / 2, 0.0)
        best = min(best, math.hypot(dx, dy) - ROBOT_R)
    return best

# ---------------------------------------------------------------- keyboard (GUI)
keys, events = set(), []
if not headless:
    import omni.appwindow
    inp = carb.input.acquire_input_interface()
    def on_key(e, *_):
        n = e.input.name
        if e.type == carb.input.KeyboardEventType.KEY_PRESS:
            keys.add(n); events.append(n)
        elif e.type == carb.input.KeyboardEventType.KEY_RELEASE:
            keys.discard(n)
        return True
    _sub = inp.subscribe_to_keyboard_events(omni.appwindow.get_default_app_window().get_keyboard(), on_key)
    print("[roam] keys: TAB auto/manual | WASD/arrows drive | R/F legs up/down | P push | SPACE stop", flush=True)

# ---------------------------------------------------------------- main loop
reset(); nav = Nav(); auto = True; leg = a.leg; v_cmd = w_cmd = 0.0; d = np.full(len(RAYS), RANGE)
falls = 0; min_clear = 9.0; dist_travelled = 0.0; last = state()["pos"][:2].copy(); pitches = []
schedule = {20.0: ("leg", 0.080), 35.0: ("push", (0.25, 0.0)), 50.0: ("leg", 0.050), 65.0: ("push", (0.0, 0.25)),
            80.0: ("leg", 0.065), 95.0: ("push", (-0.2, 0.15))} if a.test else {}
step = 0; render_every = int(round(1 / 50 / DT)); rec_every = int(round(1 / DT / a.fps)); active_goal = -1
while app.is_running() if not headless else step * DT < a.seconds:
    if a.seconds and step * DT >= a.seconds: break
    s = state(); t = step * DT
    if s["up"] < math.cos(0.9) or s["pos"][2] < 0.012:      # fell over: count it and stand back up where we are
        falls += 1; print(f"[roam] t={t:.1f}s FELL at ({s['pos'][0]:+.2f}, {s['pos'][1]:+.2f}); resetting", flush=True)
        reset(s["pos"][0], s["pos"][1], s["yaw"], leg); continue
    # scripted test events / keyboard
    for ts in [k for k in schedule if k <= t]:
        kind, val = schedule.pop(ts)
        if kind == "leg": leg = val; print(f"[roam] t={t:.1f}s leg length -> {leg*1000:.0f} mm", flush=True)
        else:
            lin = bot.get_linear_velocities(); lin[0, :2] += val; bot.set_linear_velocities(lin)
            print(f"[roam] t={t:.1f}s PUSH {val} m/s", flush=True)
    while events:
        k = events.pop(0)
        if k == "TAB": auto = not auto; v_cmd = w_cmd = 0.0; print(f"[roam] mode: {'auto' if auto else 'manual'}", flush=True)
        elif k == "R": leg = min(LEG_MAX, leg + 0.005); print(f"[roam] leg {leg*1000:.0f} mm", flush=True)
        elif k == "F": leg = max(LEG_MIN, leg - 0.005); print(f"[roam] leg {leg*1000:.0f} mm", flush=True)
        elif k == "P":
            ang = rng.uniform(0, 2 * math.pi); lin = bot.get_linear_velocities(); lin[0, :2] += 0.25 * np.array([math.cos(ang), math.sin(ang)])
            bot.set_linear_velocities(lin); print("[roam] PUSH", flush=True)
    if step % NAV_EVERY == 0:
        d = scan(s)
        if auto: v_cmd, w_cmd = nav.step(s, d)
        else:
            fw = ("W" in keys or "UP" in keys) - ("S" in keys or "DOWN" in keys)
            tn = ("A" in keys or "LEFT" in keys) - ("D" in keys or "RIGHT" in keys)
            v_cmd = a.speed * fw; w_cmd = 1.0 * tn
            if " " in keys or "SPACE" in keys: v_cmd = w_cmd = 0.0
            front = d[np.abs(RAYS) < math.radians(25)].min()      # sensor still guards forward motion in manual mode
            if v_cmd > 0: v_cmd *= float(np.clip((front - STOP_DIST) / 0.25, 0.0, 1.0))
        tgt = leg_joints(leg)
        bot.set_joint_position_targets(tgt[None])
        eff = np.zeros(len(names)); eff[wheel] = wheel_torques(s, v_cmd, w_cmd); bot.set_joint_efforts(eff[None])
    else:
        eff = np.zeros(len(names)); eff[wheel] = wheel_torques(s, v_cmd, w_cmd); bot.set_joint_efforts(eff[None])
    world.step(render=False)
    step += 1
    pitches.append(abs(s["pitch"])); min_clear = min(min_clear, clearance(s["pos"]))
    dist_travelled += float(np.linalg.norm(s["pos"][:2] - last)); last = s["pos"][:2].copy()
    if draw is not None and step % render_every == 0:
        if active_goal != nav.goal_i:
            for i, m in enumerate(markers):
                m.get_applied_visual_material().set_color(np.array([0.1, 0.9, 0.2]) if i == nav.goal_i else np.array([0.3, 0.3, 0.3]))
            active_goal = nav.goal_i
        draw.clear_lines(); px, py = s["pos"][0], s["pos"][1]
        starts, ends, cols = [], [], []
        for r, dd in zip(RAYS, d):
            c, sn = math.cos(s["yaw"] + r), math.sin(s["yaw"] + r)
            starts.append((px, py, RAY_Z)); ends.append((px + dd * c, py + dd * sn, RAY_Z))
            cols.append((1.0, 0.2, 0.2, 1.0) if dd < RANGE - 1e-3 else (0.2, 1.0, 0.3, 0.6))
        draw.draw_lines(starts, ends, cols, [1.0] * len(starts))
        world.render()
    if rec is not None and step % rec_every == 0:
        world.render(); rec.grab()
    if step % 1000 == 0:
        print(f"[roam] t={t:6.1f}s {'auto' if auto else 'manual'} pos=({s['pos'][0]:+.2f},{s['pos'][1]:+.2f}) goal={nav.goal_i} "
              f"pitch={math.degrees(s['pitch']):+5.1f} v={s['v']:+.2f} cmd=({v_cmd:+.2f},{w_cmd:+.2f}) leg={leg*1000:.0f}mm "
              f"front={d[len(RAYS)//2]:.2f} clear={clearance(s['pos']):.2f}", flush=True)

print(f"RESULT {step*DT:.1f}s goals_reached={nav.reached} falls={falls} min_clearance={min_clear*100:.1f}cm "
      f"distance={dist_travelled:.1f}m mean|pitch|={math.degrees(np.mean(pitches)):.1f}deg", flush=True)
if rec: print("frames:", rec.n)
app.close()
