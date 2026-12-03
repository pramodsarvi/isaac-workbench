"""Watch the scripted bimanual expert (GUI by default). NOT RUN YET (written on a Mac without Isaac Sim).

./run.sh --task handover|lift [--episodes 3] [--seed 0] [--headless] [--steps N]
--steps caps the control steps per episode (0 = whole plan + 1 s settle). One stage per episode (simple, slow);
sim_env (stage 2) will build once and reset object poses instead. APIs follow 07_so101_vla/src/so101_vla/sim_env.py.
"""
import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--task", choices=("handover", "lift"), default="handover")
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--steps", type=int, default=0)
parser.add_argument("--headless", action="store_true")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402  must come before any omni/pxr import

app = SimulationApp({"headless": args.headless})

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, RigidPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402

from openarm_bimanual import contract as C  # noqa: E402
from openarm_bimanual import expert as E  # noqa: E402
from openarm_bimanual import kinematics as K  # noqa: E402
from openarm_bimanual import scene as S  # noqa: E402
from openarm_bimanual import tasks as T  # noqa: E402

PHYSICS_DT = 1.0 / 120.0
SUBSTEPS = int(round(1.0 / (C.FPS * PHYSICS_DT)))   # 4 physics steps per 30 Hz control step


def dof_vector(a16):
    """16-D contract vector -> (names, positions) for the articulation; finger_joint2 gets finger_joint1's angle in
    case the importer exposed the mimic as its own DOF."""
    names, pos = [], []
    for side in K.SIDES:
        names += list(K.ARM_JOINTS[side])
        pos += list(a16[C.SL[side]])
        f = C.gripper_to_joint(side, a16[C.GI[side]])
        names += [K.FINGER_JOINT[side], K.FINGER_MIMIC[side]]
        pos += [f, f]
    return names, np.array(pos, np.float32)


def run_episode(ep, rng):
    task = T.sample(args.task, rng)
    stage_utils.create_new_stage()
    stage_utils.set_stage_up_axis("Z")
    stage_utils.set_stage_units(meters_per_unit=1.0)
    stage = stage_utils.get_current_stage()
    S.build(stage, task)
    if not args.headless:
        from isaacsim.core.utils.viewports import set_camera_view
        set_camera_view(eye=np.array(S.OVERVIEW_EYE), target=np.array(S.OVERVIEW_TARGET),
                        camera_prim_path="/OmniverseKit_Persp")
    SimulationManager.setup_simulation(dt=PHYSICS_DT, device="cpu")
    app_utils.play()
    app_utils.update_app(steps=2)
    arm = Articulation(S.ROBOT)
    names, _ = dof_vector(C.rest())
    have = set(arm.dof_names)
    keep = [i for i, n in enumerate(names) if n in have]      # mimic DOF may not exist
    idx = arm.get_dof_indices([names[i] for i in keep])
    obj = RigidPrim(S.OBJ)

    def drive(a16, teleport=False):
        _, pos = dof_vector(a16)
        if teleport:
            arm.set_dof_positions(pos[keep][None], dof_indices=idx)
            arm.set_dof_velocities(np.zeros((1, len(keep))), dof_indices=idx)
        arm.set_dof_position_targets(pos[keep][None], dof_indices=idx)

    q0 = C.rest(E.G_OPEN)
    drive(q0, teleport=True)
    plan = E.plan(task, q_start=q0, rng=rng)
    print(f"[sim] ep {ep}: {task.instruction()}  plan ok={plan.ok} {plan.why} steps={len(plan.actions)}", flush=True)
    z_hist, tilt_hist = [], []
    seq = plan.actions + [plan.actions[-1]] * C.FPS if plan.actions else []
    for n, a in enumerate(seq):
        if args.steps and n >= args.steps:
            break
        drive(a)
        SimulationManager.step(steps=SUBSTEPS - 1)
        app_utils.update_app(steps=1)
        p, quat = obj.get_world_poses()
        p, (w, x, y, z) = p.numpy()[0], quat.numpy()[0]
        up = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        z_hist.append(p[2])
        tilt_hist.append(float(np.arccos(np.clip(up[2], -1, 1))))
    p = obj.get_world_poses()[0].numpy()[0]
    if task.kind == "lift":
        ok = T.lift_success(task, z_hist, tilt_hist, C.FPS)
    else:  # the plan ends with both grippers open
        ok = T.handover_success(task, p, up if z_hist else np.array([0, 0, 1.0]), False, False)
    print(f"[sim] ep {ep}: {'SUCCESS' if ok else 'fail'}  object at {np.round(p, 3)}", flush=True)
    if hasattr(app_utils, "stop"):   # unverified API name in 6.1; the next create_new_stage replaces the stage anyway
        app_utils.stop()
    return ok


rng = np.random.default_rng(args.seed)
wins = sum(run_episode(ep, rng) for ep in range(args.episodes))
print(f"[sim] expert {args.task}: {wins}/{args.episodes}", flush=True)
if not args.headless:
    while app.is_running():
        app.update()
app.close()
