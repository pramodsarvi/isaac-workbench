"""Check the wrist-camera pose: simulator vs kinematics.camera_pose() for a few joint configurations."""
import os
import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, XformPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from roarm import kinematics as K  # noqa: E402
from roarm import scene  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

stage_utils.create_new_stage()
stage_utils.set_stage_up_axis("Z")
stage = stage_utils.get_current_stage()
scene.build(stage, 0)
SimulationManager.setup_simulation(dt=1 / 120, device="cpu")
app_utils.play()
app_utils.update_app(steps=2)
arm = Articulation(scene.ROBOT)
idx = arm.get_dof_indices(K.DOF_NAMES)
cam = XformPrim(scene.CAMERA)
for yaw in (0.0, 0.65, -0.65):
    q = K.survey_pose(look_at=(0.21 * np.cos(-yaw), 0.21 * np.sin(-yaw), 0), yaw=yaw)
    arm.set_dof_positions(q[None], dof_indices=idx)
    arm.set_dof_position_targets(q[None], dof_indices=idx)
    app_utils.update_app(steps=60)
    qm = arm.get_dof_positions(dof_indices=idx).numpy()[0]
    p, quat = cam.get_world_poses()
    p, quat = p.numpy()[0], quat.numpy()[0]
    T = K.camera_pose(qm)
    fwd_sim = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).apply([0, 0, -1])
    print(f"yaw {yaw:+.2f} q {qm.round(3)}  sim cam {p.round(3)} fwd {fwd_sim.round(2)}  |  fk cam {T[:3, 3].round(3)} "
          f"fwd {(-T[:3, 2]).round(2)}", flush=True)
app_utils.stop()
app.close()
