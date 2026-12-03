"""LeKiwi scene + drive-to-table demo.  NOT RUN YET in Isaac Sim (written on a machine without a GPU).

  ./run.sh --headless --drive-to-table --target banana --steps 1200
  ./run.sh --drive-to-table --base-mode wheels            # GUI, physics-driven wheels (see HANDOFF.md caveat)

--base-mode kinematic (default): the omni_base controller's twist is integrated and the root pose is set every
control step; wheel joints get the matching velocity targets so they spin for the camera and the log. This is
reliable whatever the wheel colliders do. --base-mode wheels: only wheel velocity targets are sent and the base moves
by contact friction. The upstream wheel is one rigid mesh (no free rollers), so sideways motion will scrub; this mode
is there to measure that, not to rely on.
"""
import argparse
import os
import sys

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--steps", type=int, default=0, help="control-step limit, 0 = until window closed / goal reached")
parser.add_argument("--drive-to-table", action="store_true", help="drive to the pre-grasp pose of --target")
parser.add_argument("--target", default="banana", help="object name from 02's catalog (must be in --objects)")
parser.add_argument("--objects", default=None, help="comma-separated object names (default: scene.DEFAULT_OBJECTS)")
parser.add_argument("--base-mode", choices=("kinematic", "wheels"), default="kinematic")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

from isaacsim import SimulationApp  # must come before any omni/pxr import

app = SimulationApp({"headless": args.headless})

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
from isaacsim.core.experimental.prims import Articulation  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402

from lekiwi_mobile_pick import omni_base as B  # noqa: E402
from lekiwi_mobile_pick import scene as S  # noqa: E402

PHYSICS_DT, CONTROL_HZ = 1 / 120, 30
SUBSTEPS = int(round(1 / (CONTROL_HZ * PHYSICS_DT)))
ARM_HOLD = np.zeros(len(B.ARM_JOINTS))   # URDF zero pose; stage 2 picks a stowed pose that clears the table

rng = np.random.default_rng(args.seed)
names = tuple(args.objects.split(",")) if args.objects else S.DEFAULT_OBJECTS
if args.target not in names:
    sys.exit(f"--target {args.target!r} not in objects {names}")
layout = S.sample_layout(rng, names)
start = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.5, 0.5), rng.uniform(-np.pi, np.pi)])
goal = S.pregrasp_pose(layout[args.target][:2])
print(f"objects: { {n: np.round(p, 3).tolist() for n, p in layout.items()} }")
print(f"start {np.round(start, 3)} -> pre-grasp for {args.target!r} {np.round(goal, 3)}  mode={args.base_mode}")

stage_utils.create_new_stage()
stage_utils.set_stage_up_axis("Z")
stage_utils.set_stage_units(meters_per_unit=1.0)
stage = stage_utils.get_current_stage()
S.build(stage, layout, start)
if not args.headless:
    from isaacsim.core.utils.viewports import set_camera_view
    set_camera_view(eye=np.array([-0.8, -1.6, 1.4]), target=np.array([0.7, 0.0, 0.1]),
                    camera_prim_path="/OmniverseKit_Persp")

SimulationManager.setup_simulation(dt=PHYSICS_DT, device="cpu")
app_utils.play()
app_utils.update_app(steps=2)

robot = Articulation(S.ROBOT)
print("dof names:", robot.dof_names)
wheel_idx = robot.get_dof_indices(list(B.WHEEL_JOINTS))
arm_idx = robot.get_dof_indices(list(B.ARM_JOINTS))
robot.set_dof_gains(stiffnesses=np.zeros((1, 3)), dampings=np.full((1, 3), 1.0e4), dof_indices=wheel_idx)
robot.set_dof_gains(stiffnesses=np.full((1, 6), 17.8), dampings=np.full((1, 6), 0.6), dof_indices=arm_idx)
robot.set_dof_position_targets(ARM_HOLD[None], dof_indices=arm_idx)

kin = B.OmniKinematics()
ctl = B.GoToPose(kin)


def base_pose():
    p, q = robot.get_world_poses()
    p, q = p.numpy()[0], q.numpy()[0]
    return np.array([p[0], p[1], S.root_quat_to_body_yaw(q)]), p[2]


def set_base_pose(pose, z):
    robot.set_world_poses(positions=np.array([[pose[0], pose[1], z]]),
                          orientations=S.body_to_root_quat(pose[2])[None])
    robot.set_velocities(linear_velocities=np.zeros((1, 3)), angular_velocities=np.zeros((1, 3)))


pose, z0 = base_pose()
step, done = 0, False
while app.is_running() and (args.steps == 0 or step < args.steps):
    if args.drive_to_table and not done:
        twist, done = ctl.step(pose, goal)
        wheels = kin.inverse(twist)
        robot.set_dof_velocity_targets(wheels[None], dof_indices=wheel_idx)
        if args.base_mode == "kinematic":
            pose = B.integrate(pose, twist, 1 / CONTROL_HZ)
            set_base_pose(pose, z0)
        if step % CONTROL_HZ == 0 or done:
            e, eth = ctl.error(pose, goal)
            print(f"t={step / CONTROL_HZ:5.1f}s pose={np.round(pose, 3)} err={np.linalg.norm(e):.3f} m "
                  f"{np.degrees(eth):6.1f} deg wheels={np.round(wheels, 2)} rad/s")
        if done:
            print(f"REACHED pre-grasp pose after {step / CONTROL_HZ:.1f} s")
            if args.headless and args.steps == 0:
                break
    SimulationManager.step(steps=SUBSTEPS - 1)
    app_utils.update_app(steps=1)
    if args.base_mode == "wheels":
        pose, _ = base_pose()
    step += 1

if args.drive_to_table and not done:
    e, eth = ctl.error(base_pose()[0], goal)
    print(f"NOT REACHED in {step} steps: err {np.linalg.norm(e):.3f} m, {np.degrees(eth):.1f} deg")
app.close()
