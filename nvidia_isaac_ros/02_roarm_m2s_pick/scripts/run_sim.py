"""RoArm-M2-S vision-guided pick-and-place.

The wrist camera (on the forearm) surveys the table, colour cubes are detected in RGB, located in 3D with the
depth image + forward kinematics, then each cube is grasped with the claw and dropped into the tray.

  ./run.sh                       GUI
  ./run.sh --headless --record   headless, writes logs/demo.gif + logs/wrist_*.png
"""
import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--seed", type=int, default=0, help="cube layout")
parser.add_argument("--record", action="store_true", help="save logs/demo.gif and wrist-camera detections")
parser.add_argument("--loop", action="store_true", help="GUI: keep running new layouts")
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from roarm import kinematics as K  # noqa: E402
from roarm import perception, scene, variants  # noqa: E402

LOGS = os.path.join(ROOT, "logs")
os.makedirs(LOGS, exist_ok=True)
DT = 1.0 / 120.0

# ---------------- scene ----------------
stage_utils.create_new_stage()
stage_utils.set_stage_up_axis("Z")
stage_utils.set_stage_units(meters_per_unit=1.0)
stage = stage_utils.get_current_stage()
cube_paths = scene.build(stage, args.seed)
VARIANT = variants.current()
variants.scale_link_masses(stage, scene.ROBOT, variants.mass_ratio(VARIANT))

if not args.headless:
    from isaacsim.core.utils.viewports import set_camera_view

    set_camera_view(eye=np.array([0.55, -0.55, 0.45]), target=np.array([0.1, 0.05, 0.1]),
                    camera_prim_path="/OmniverseKit_Persp")

# sensors: wrist camera (RGB + depth) and an overview camera for the recording
wrist_rp = rep.create.render_product(scene.CAMERA, (K.CAM_W, K.CAM_H))
rgb_a = rep.AnnotatorRegistry.get_annotator("rgb")
depth_a = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
rgb_a.attach(wrist_rp)
depth_a.attach(wrist_rp)
over_rgb = None
if args.record:
    over_cam = scene.add_look_at_camera(stage, "/World/OverviewCam", eye=(0.5, -0.42, 0.38), target=(0.1, 0.03, 0.06))
    over_rp = rep.create.render_product(over_cam, (640, 400))
    over_rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    over_rgb.attach(over_rp)

SimulationManager.setup_simulation(dt=DT, device="cpu")
app_utils.play()
app_utils.update_app(steps=2)

arm = Articulation(scene.ROBOT)
IDX = arm.get_dof_indices(K.DOF_NAMES)
arm.set_dof_gains(stiffnesses=np.array([VARIANT.stiffness]), dampings=np.array([VARIANT.damping]), dof_indices=IDX)
arm.set_dof_max_efforts(np.array([VARIANT.max_effort]), dof_indices=IDX)  # gentle claw
print(f"[roarm] variant {VARIANT.name} ({VARIANT.servo})", flush=True)
cubes = {n: RigidPrim(p) for n, p in cube_paths.items()}

frames, step_count = [], 0


def step(n=1):
    global step_count
    for _ in range(n):
        app_utils.update_app(steps=1)
        step_count += 1
        if over_rgb is not None and step_count % 8 == 0:
            o = over_rgb.get_data()
            w = rgb_a.get_data()
            if o is not None and o.size and w is not None and w.size:
                wi = np.asarray(Image.fromarray(w[..., :3]).resize((240, 180)))
                f = o[..., :3].copy()
                f[8:188, 392:632] = wi
                frames.append(Image.fromarray(f))


def q_now():
    return arm.get_dof_positions(dof_indices=IDX).numpy()[0].astype(float)


def move_joints(q_goal, seconds=1.5):
    """Smooth (cosine) joint-space interpolation of the position targets."""
    q0 = q_now()
    n = max(int(seconds / DT), 1)
    for i in range(1, n + 1):
        s = 0.5 - 0.5 * np.cos(np.pi * i / n)
        arm.set_dof_position_targets((q0 + s * (np.asarray(q_goal) - q0))[None], dof_indices=IDX)
        step()
    step(int(0.25 / DT))


def move_line(p_from, p_to, gripper, seconds=1.2, depth=0.012, y_off=K.GRASP_Y):
    """Straight-line TCP motion (IK at each waypoint)."""
    n = max(int(seconds / DT / 4), 2)
    q = q_now()
    for i in range(1, n + 1):
        s = 0.5 - 0.5 * np.cos(np.pi * i / n)
        q, _ = K.ik_grasp(p_from + s * (p_to - p_from), depth, gripper, q0=q, y_off=y_off)
        arm.set_dof_position_targets(q[None], dof_indices=IDX)
        step(4)
    step(int(0.3 / DT))


def set_gripper(g, seconds=0.6):
    q = arm.get_dof_position_targets(dof_indices=IDX).numpy()[0].astype(float)
    q[3] = g
    arm.set_dof_position_targets(q[None], dof_indices=IDX)
    step(int(seconds / DT))


def look(tag):
    """Capture the wrist camera after the arm settles, detect cubes."""
    step(30)
    # synchronous render: guarantees the RGB/depth match the current (settled) arm pose; the asynchronous
    # annotator buffers can lag the simulation by several frames after big camera motions
    rep.orchestrator.step(rt_subframes=2, pause_timeline=False)
    rgb, depth = rgb_a.get_data(), depth_a.get_data()
    if args.record:
        np.save(os.path.join(LOGS, f"depth_{tag}.npy"), depth)
    q = q_now()
    if os.environ.get("ROARM_DEBUG"):
        from isaacsim.core.experimental.prims import XformPrim

        cp = XformPrim(scene.CAMERA).get_world_poses()[0].numpy()[0]
        print(f"[cam]    {tag}: q {q.round(3)} target {arm.get_dof_position_targets(dof_indices=IDX).numpy()[0].round(3)} "
              f"sim cam {cp.round(3)} fk cam {K.camera_pose(q)[:3, 3].round(3)}", flush=True)
    dets = perception.detect(rgb, depth, q, scene.CUBE)
    if args.record:
        Image.fromarray(perception.annotate(rgb, dets)).save(os.path.join(LOGS, f"wrist_{tag}.png"))
    return dets


def in_tray(p):
    return np.all(np.abs(p[:2] - scene.TRAY_CENTER) < scene.TRAY_SIZE / 2) and p[2] < 0.1


SURVEY_YAWS = (0.0, 0.65, -0.65)  # base angles to look from (positive turns towards -y)
DROP_SLOTS = [np.array([0.022, -0.022]), np.array([-0.022, 0.022]), np.array([0.022, 0.022]),
              np.array([-0.022, -0.022])]


def survey():
    """Look from each survey angle until a cube outside the tray is found. Returns (detections, view index)."""
    for i, yaw in enumerate(SURVEY_YAWS):
        q = K.survey_pose(look_at=(0.21 * np.cos(-yaw), 0.21 * np.sin(-yaw), 0.0), yaw=yaw)
        q[3] = K.GRIPPER_CLOSED  # keep the claw out of the camera view
        move_joints(q, 1.5)
        dets = look(f"view{i}")
        truth = {n: c.get_world_poses()[0].numpy()[0] for n, c in cubes.items()}
        for n, d in dets.items():
            print(f"[detect] view {i} {n:5s} est {d['center'].round(3)}  truth {truth[n].round(3)}  "
                  f"err {1000 * np.linalg.norm(d['center'][:2] - truth[n][:2]):.1f} mm  ({d['n']} px)", flush=True)
        todo = {n: d for n, d in dets.items() if not in_tray(d["center"]) and d["center"][2] < 0.03}
        if todo:
            return todo
    return {}


def run_episode():
    results = {}
    for _ in range(len(cubes) + 2):
        todo = {n: d for n, d in survey().items() if n not in results}
        if not todo:
            break
        name = min(todo, key=lambda n: np.linalg.norm(todo[n]["center"][:2]))  # nearest first
        c = todo[name]["center"].copy()
        grasp = np.array([c[0], c[1], 0.6 * scene.CUBE])
        above = grasp + [0, 0, 0.07]
        azimuth = np.arctan2(c[1], c[0])
        y_off = K.grasp_offset(todo[name]["yaw"], azimuth, scene.CUBE)
        q_above, err = K.ik_grasp(above, gripper=K.GRIPPER_OPEN, q0=q_now(), y_off=y_off)
        quat = cubes[name].get_world_poses()[1].numpy()[0]
        true_yaw = np.degrees(2 * np.arctan2(quat[3], quat[0])) % 90
        print(f"[pick]   {name}: target {grasp.round(3)}  yaw est {np.degrees(todo[name]['yaw']):.0f} deg "
              f"(truth {true_yaw:.0f})  side offset {y_off * 1000:.1f} mm", flush=True)
        move_joints(q_above, 1.5)
        move_line(above, grasp, K.GRIPPER_OPEN, 1.0, y_off=y_off)
        set_gripper(K.GRIPPER_CLOSED, 0.8)
        move_line(grasp, grasp + [0, 0, 0.10], K.GRIPPER_CLOSED, 1.0, y_off=y_off)
        lifted = cubes[name].get_world_poses()[0].numpy()[0][2]
        held = lifted > 0.05
        print(f"[grasp]  {name}: claw angle {q_now()[3]:.2f} rad, cube z after lift {lifted:.3f} m "
              f"-> {'HELD' if held else 'MISSED'}", flush=True)
        if not held:
            set_gripper(K.GRIPPER_OPEN, 0.4)
            continue  # re-survey and retry
        # carry to a free slot in the tray and drop
        slot = scene.TRAY_CENTER + DROP_SLOTS[len(results) % len(DROP_SLOTS)]
        drop = np.array([*slot, 0.09])
        q_drop, _ = K.ik_grasp(drop, gripper=K.GRIPPER_CLOSED, q0=q_now(), y_off=y_off)
        move_joints(q_drop, 1.8)
        set_gripper(K.GRIPPER_OPEN, 0.6)
        step(int(0.5 / DT))
        final = cubes[name].get_world_poses()[0].numpy()[0]
        results[name] = bool(in_tray(final))
        print(f"[place]  {name}: final {final.round(3)} -> {'IN TRAY' if results[name] else 'not in tray'}",
              flush=True)
    move_joints(K.survey_pose(), 1.5)
    ok = sum(results.values())
    print(f"[result] seed {args.seed}: {ok}/{len(cubes)} cubes in tray  {results}", flush=True)
    return ok


ok = run_episode()
if args.record and frames:
    small = [f.resize((480, 300)).quantize(128) for f in frames[::3]]  # keep the GIF small enough for git
    small[0].save(os.path.join(LOGS, "demo.gif"), save_all=True, append_images=small[1:], duration=150, loop=0,
                  optimize=True)
    print(f"[record] logs/demo.gif ({len(small)} frames)")
if not args.headless:
    while app.is_running():
        step()
app_utils.stop()
app.close()
