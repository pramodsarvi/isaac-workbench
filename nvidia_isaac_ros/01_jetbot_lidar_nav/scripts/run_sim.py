"""Jetbot + RTX LiDAR in the procedural house (Isaac Sim 6).

  ./run.sh                              rule-based obstacle avoider (default)
  ./run.sh --policy policy.pt           RL policy drives to random goals (red sphere)
Shows: red LiDAR hit points in the viewport, and a "LiDAR map" window (occupancy grid built from the scans,
robot pose = simulator ground truth, i.e. mapping with known pose, not full SLAM).
"""

import argparse
import time
import math
import os
import random
import sys

from isaacsim import SimulationApp

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--seed", type=int, default=0, help="House furniture layout seed")
parser.add_argument("--steps", type=int, default=0, help="Stop after N steps (0 = run forever)")
parser.add_argument("--policy", default="", help="Trained policy .pt, e.g. policies/policy.pt (default: rule-based avoider)")
parser.add_argument("--selfcheck", action="store_true", help="Compare lidar bins with ground-truth raycast and print")
parser.add_argument("--max-goals", type=int, default=0)
args, _ = parser.parse_known_args()

simulation_app = SimulationApp({"headless": args.headless, "enable_motion_bvh": True})

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
import omni.replicator.core as rep
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot.experimental.wheeled_robots.controllers import DifferentialController
from isaacsim.robot.experimental.wheeled_robots.robots import WheeledRobot
from isaacsim.sensors.experimental.rtx import Lidar, LidarSensor, parse_generic_model_output_data
from omni.replicator.core import Writer
from pxr import Gf, UsdGeom, Vt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import jetbot_nav.nav_env as ne
from jetbot_nav.house_builder import build
from jetbot_nav.house_layout import furniture_boxes, walls

ASSETS = os.path.join(ROOT, "assets")
JETBOT_USD = os.path.join(ASSETS, "robots", "jetbot", "jetbot.usda")
LIDAR_USD = os.path.join(ASSETS, "sensors", "Example_Rotary_2D.usda")

AZ_SIGN = 1.0  # +1 if GMO azimuth is CCW-positive (verified by --selfcheck)
# Everything needed is bundled under assets/ (no Nucleus / internet needed for the robot or sensor).

# ---- Scene ----
stage_utils.set_stage_up_axis("Z")
stage_utils.set_stage_units(meters_per_unit=1.0)
house = os.path.join(ASSETS, "scenes", f"house_seed{args.seed}.usda")
build(house, args.seed)
stage_utils.add_reference_to_stage(usd_path=house, path="/World/House_scene")

START = np.array([-2.0, 0.0])
jetbot = WheeledRobot(
    paths="/World/Jetbot",
    wheel_dof_names=["left_wheel_joint", "right_wheel_joint"],
    usd_path=JETBOT_USD,
    positions=[START[0], START[1], 0.05],
)
controller = DifferentialController(wheel_radius=0.03, wheel_base=0.1125)

lidar = Lidar.create("/World/Jetbot/chassis/lidar", usd_path=LIDAR_USD,
                     translations=np.array([0.0, 0.0, 0.1]), aux_output_level="BASIC")
stage = omni.usd.get_context().get_stage()
stage.GetPrimAtPath("/World/Jetbot/chassis/lidar").GetAttribute("omni:sensor:Core:nearRangeM").Set(0.05)
sensor = LidarSensor(lidar, annotators=[], writers=[])

# ---- ground-truth world model (for goal sampling + selfcheck only; the policy only sees the lidar) ----
_rng = random.Random(args.seed)
_furn = furniture_boxes(_rng.uniform)
_boxes = [(cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2) for _, cx, cy, sx, sy, _ in walls()] + \
         [(cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2) for _, cx, cy, sx, sy, _ in _furn]


def free(p, margin=0.35):
    return not any(b[0] - margin < p[0] < b[2] + margin and b[1] - margin < p[1] < b[3] + margin for b in _boxes)


def sample_goal(frm):
    while True:
        g = np.array([random.uniform(-4.5, 4.5), random.uniform(-3.5, 3.5)])
        if free(g, 0.4) and 1.5 < np.linalg.norm(g - frm) < 7.0:
            return g


def true_ranges(p, yaw):
    """Ground-truth 36-bin ranges via the same torch raycaster used in training."""
    import torch
    env = NavEnvGT
    env.pos[0] = torch.tensor(p, device=env.dev, dtype=torch.float32)
    env.th[0] = yaw
    return (env.raycast(env.pos, env.th).view(1, ne.K, ne.SUB).amin(-1)[0]).cpu().numpy()


if args.selfcheck:
    import torch
    NavEnvGT = ne.NavEnv(1, "cuda", noise=0.0)
    NavEnvGT.boxes = torch.tensor([_boxes], device="cuda", dtype=torch.float32)

# ---- lidar state ----
state = {"bins": np.full(ne.K, ne.MAX_R), "pose": (START[0], START[1], 0.0), "front": np.inf, "left": np.inf,
         "right": np.inf, "pts": np.zeros((0, 2)), "scan": None}
RES, GX0, GY0, GW, GH = 0.05, -5.6, -4.6, 224, 184
logodds = np.zeros((GH, GW), np.float32)
trail = []


def update_map(px, py, yaw, az, rng_m):
    """Ray-trace beams into the log-odds grid: free along the ray, occupied at the hit."""
    hit = rng_m < ne.MAX_R - 0.01
    a = yaw + AZ_SIGN * np.radians(az)
    r = np.minimum(rng_m, ne.MAX_R)
    steps = np.arange(0.1, ne.MAX_R, RES)
    for sub in (slice(None),):
        d = steps[None, :] <= (r[:, None] - RES)
        xs = px + np.cos(a)[:, None] * steps[None]
        ys = py + np.sin(a)[:, None] * steps[None]
        ix = ((xs - GX0) / RES).astype(int)[d]
        iy = ((ys - GY0) / RES).astype(int)[d]
        ok = (ix >= 0) & (ix < GW) & (iy >= 0) & (iy < GH)
        np.add.at(logodds, (iy[ok], ix[ok]), -0.15)
    hx = px + np.cos(a[hit]) * r[hit]
    hy = py + np.sin(a[hit]) * r[hit]
    ix = ((hx - GX0) / RES).astype(int)
    iy = ((hy - GY0) / RES).astype(int)
    ok = (ix >= 0) & (ix < GW) & (iy >= 0) & (iy < GH)
    np.add.at(logodds, (iy[ok], ix[ok]), 0.7)
    np.clip(logodds, -3, 4, out=logodds)
    return np.stack([hx, hy], -1)


class LidarWriter(Writer):
    def __init__(self):
        self.data_structure = "renderProduct"
        self.annotators = [rep.annotators.get("GenericModelOutput")]

    def write(self, data):
        for rp in data.get("renderProducts", {}).values():
            raw = rp.get("GenericModelOutput")
            if isinstance(raw, dict):
                raw = raw.get("data")
            gmo = parse_generic_model_output_data(raw)
            if gmo.numElements == 0:
                continue
            az, el, r = np.asarray(gmo.x), np.asarray(gmo.y), np.asarray(gmo.z)
            state['n'] = (gmo.numElements, float(el.min()), float(el.max()))
            st = max(1, len(r) // 4000)  # sensor returns ~430k accumulated points per scan; 4k is plenty
            az, el, r = az[::st], el[::st], r[::st]
            v = np.isfinite(r) & (r > 0.04) & (np.abs(el) < 10.0)
            az, r = az[v], np.minimum(r[v], ne.MAX_R)  # beyond 2.5 m is mostly the floor (sensor tilts -2 deg)
            if r.size == 0:
                continue
            px, py, yaw = state["pose"]
            # 36-bin policy input (bin b = [10b, 10b+10) deg CCW from forward); stale bins keep their last value
            a360 = (AZ_SIGN * az) % 360.0
            b = (a360 // 10).astype(int) % ne.K
            fresh = np.full(ne.K, np.inf)
            np.minimum.at(fresh, b, r)
            m = np.isfinite(fresh)
            state["bins"][m] = fresh[m]
            # rule-based sectors (sensor frame, +az = left)
            for key, lo, hi in (("front", -25, 25), ("left", 25, 90), ("right", -90, -25)):
                aa = (AZ_SIGN * az + 180) % 360 - 180
                mm = (aa >= lo) & (aa < hi)
                state[key] = float(r[mm].min()) if mm.any() else np.inf
            state["pts"] = update_map(px, py, yaw, az, r)
            state["scan"] = (az, r)


rep.WriterRegistry.register(LidarWriter)
sensor.attach_writer("LidarWriter")

# ---- viewport: LiDAR hit points + goal marker + top-down camera ----
if not args.headless:
    from isaacsim.core.utils.viewports import set_camera_view
    set_camera_view(eye=np.array([0.0, -6.0, 9.0]), target=np.array([0.0, 0.0, 0.0]), camera_prim_path="/OmniverseKit_Persp")
pts_prim = UsdGeom.Points.Define(stage, "/World/LidarPoints")
pts_prim.GetWidthsAttr().Set(Vt.FloatArray([0.06]))
pts_prim.CreateDisplayColorAttr().Set(Vt.Vec3fArray([Gf.Vec3f(1.0, 0.1, 0.1)]))
goal_prim = UsdGeom.Sphere.Define(stage, "/World/GoalMarker")
goal_prim.GetRadiusAttr().Set(0.15)
goal_prim.CreateDisplayColorAttr().Set(Vt.Vec3fArray([Gf.Vec3f(0.1, 1.0, 0.2)]))
goal_xf = goal_prim.AddTranslateOp()
goal_prim.GetPrim().SetActive(bool(args.policy))

# ---- map window ----
map_provider = None
if not args.headless:
    import omni.ui as ui
    map_provider = ui.ByteImageProvider()
    win = ui.Window("LiDAR map", width=GW * 3 + 20, height=GH * 3 + 60, position_x=20, position_y=40)
    with win.frame:
        ui.ImageWithProvider(map_provider, width=GW * 3, height=GH * 3)


def render_map(goal):
    p = 1 / (1 + np.exp(-logodds))
    img = np.full((GH, GW, 3), 40, np.uint8)             # unknown = dark grey
    img[logodds < -0.5] = (235, 235, 235)                # free
    img[logodds > 0.5] = (20, 20, 20)                    # occupied
    img[(logodds > 0.5)] = (255, 120, 40)
    for (tx, ty) in trail[-400:]:
        ix, iy = int((tx - GX0) / RES), int((ty - GY0) / RES)
        if 0 <= ix < GW and 0 <= iy < GH:
            img[iy, ix] = (60, 140, 255)
    px, py, yaw = state["pose"]
    ix, iy = int((px - GX0) / RES), int((py - GY0) / RES)
    for k in range(0, 9):  # heading tick
        jx, jy = int(ix + k * math.cos(yaw)), int(iy + k * math.sin(yaw))
        if 0 <= jx < GW and 0 <= jy < GH:
            img[jy, jx] = (255, 0, 0)
    img[max(iy - 2, 0):iy + 3, max(ix - 2, 0):ix + 3] = (255, 0, 0)
    if goal is not None:
        gx, gy = int((goal[0] - GX0) / RES), int((goal[1] - GY0) / RES)
        img[max(gy - 3, 0):gy + 4, max(gx - 3, 0):gx + 4] = (40, 220, 60)
    img = np.flipud(img)                                  # y up
    img = np.repeat(np.repeat(img, 3, 0), 3, 1)
    rgba = np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], -1)
    map_provider.set_bytes_data(rgba.flatten().tolist(), [GW * 3, GH * 3])


# ---- policy ----
net = None
if args.policy:
    import torch
    import torch.nn as nn
    ck = torch.load(args.policy if os.path.isabs(args.policy) else os.path.join(ROOT, args.policy),
                    map_location="cpu")
    net = nn.Sequential(nn.Linear(ck["obs_dim"], 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 2))
    net.load_state_dict(ck["actor"])
    net.eval()

# ---- Run ----
SimulationManager.setup_simulation(dt=1.0 / 60.0, device="cpu")
app_utils.play()
app_utils.update_app(steps=10)

goal = sample_goal(START) if args.policy else None
if goal is not None:
    goal_xf.Set(Gf.Vec3d(float(goal[0]), float(goal[1]), 0.15))
cmd = [0.0, 0.0]
prev_vw = np.zeros(2)
goals_done = 0
step = 0
T0 = time.time()
while simulation_app.is_running():
    pos, quat = jetbot.get_world_poses()
    p = pos.numpy().reshape(-1)[:2]
    q = quat.numpy().reshape(-1)  # w x y z
    yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    state["pose"] = (float(p[0]), float(p[1]), yaw)
    if step % 30 == 0:
        trail.append((p[0], p[1]))

    if net is not None:
        if step % 6 == 0:  # 10 Hz policy, held between ticks
            d = goal - p
            dist = float(np.linalg.norm(d))
            if dist < ne.GOAL_TOL:
                goals_done += 1
                print(f"step {step}: GOAL {goals_done} reached")
                if args.max_goals and goals_done >= args.max_goals:
                    break
                goal = sample_goal(p)
                goal_xf.Set(Gf.Vec3d(float(goal[0]), float(goal[1]), 0.15))
                d = goal - p
                dist = float(np.linalg.norm(d))
            bear = math.atan2(d[1], d[0]) - yaw
            obs = np.concatenate([state["bins"] / ne.MAX_R,
                                  [min(dist / 5, 1.5), math.cos(bear), math.sin(bear), prev_vw[0] / ne.V_MAX, prev_vw[1] / ne.W_MAX]])
            with torch.no_grad():
                a = net(torch.tensor(obs, dtype=torch.float32)).clamp(-1, 1).numpy()
            v = ne.V_MIN + (a[0] + 1) * 0.5 * (ne.V_MAX - ne.V_MIN)
            w = a[1] * ne.W_MAX
            prev_vw = np.array([v, w])
            cmd = [float(v), float(w)]
    else:
        if state["front"] < 0.5:
            cmd = [0.0, (1.0 if state["left"] > state["right"] else -1.0) * math.pi / 4]
        else:
            cmd = [0.15, 0.0]
    jetbot.apply_wheel_actions(controller.forward(cmd))

    simulation_app.update()
    step += 1

    if step % 6 == 0:
        if state["pts"].shape[0]:
            P = state["pts"]
            pts_prim.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(float(x), float(y), 0.1) for x, y in P]))
            pts_prim.GetWidthsAttr().Set(Vt.FloatArray([0.05] * len(P)))
        if map_provider is not None and step % 12 == 0:
            render_map(goal)
    if args.selfcheck and step % 120 == 0 and step > 60:
        gt = true_ranges(state["pose"][:2], state["pose"][2])
        err = np.abs(np.minimum(gt, ne.MAX_R) - state["bins"])
        print(f"selfcheck step {step}: mean|err|={err.mean():.3f}  (az_sign={AZ_SIGN})")
        print("  gt  ", np.round(gt[:12], 2)); print("  lidar", np.round(state["bins"][:12], 2))
    if step % 60 == 0:
        print(f"step {step}: pos={p.round(2).tolist()} yaw={math.degrees(yaw):.0f} goal={None if goal is None else goal.round(2).tolist()} "
              f"min_bin={state['bins'].min():.2f} n={state.get('n')} t={time.time()-T0:.0f}s", flush=True)
    if args.steps and step >= args.steps:
        break

app_utils.stop()
simulation_app.close()
