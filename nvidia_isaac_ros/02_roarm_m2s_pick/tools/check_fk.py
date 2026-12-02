"""Compare numpy FK (src/roarm/kinematics.py) with the simulated articulation; saves a render to logs/check_fk.png."""
import os
import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import isaacsim.core.experimental.utils.app as app_utils  # noqa: E402
import isaacsim.core.experimental.utils.stage as stage_utils  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
from isaacsim.core.experimental.prims import Articulation, XformPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from roarm.kinematics import DOF_NAMES, fk  # noqa: E402

stage_utils.set_stage_up_axis("Z")
stage_utils.set_stage_units(meters_per_unit=1.0)
usd = os.path.join(ROOT, "assets/robots/roarm_m2s/usd/roarm_m2s/roarm_m2s.usda")
stage_utils.add_reference_to_stage(usd_path=usd, path="/World/roarm")
stage = stage_utils.get_current_stage()
for p in stage.Traverse():
    if p.GetName() in ("hand_tcp", "link3", "gripper_link") or "Articulation" in str(p.GetAppliedSchemas()):
        print("PRIM", p.GetPath(), p.GetTypeName(), p.GetAppliedSchemas())
from pxr import UsdLux  # noqa: E402

UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(1500)

SimulationManager.setup_simulation(dt=1.0 / 120.0, device="cpu")
app_utils.play()
app_utils.update_app(steps=5)
arm = Articulation("/World/roarm")
print("DOFS", arm.dof_names)
print("LINKS", arm.link_names)
print("LIMITS", arm.get_dof_limits())
print("GAINS", arm.get_dof_gains(), "MAXEFF", arm.get_dof_max_efforts())
idx = arm.get_dof_indices(DOF_NAMES)
L3 = "/World/roarm/Geometry/base_link/link1/link2/link3"
from isaacsim.core.experimental.prims import RigidPrim  # noqa: E402

l3 = RigidPrim(L3)

cam = rep.create.camera(position=(0.6, -0.6, 0.5), look_at=(0.1, 0, 0.25))
rp = rep.create.render_product(cam, (640, 480))
rgb = rep.AnnotatorRegistry.get_annotator("rgb")
rgb.attach(rp)

for q in ([0, 0, 0, 0], [0, 0, 1.57, 0], [0.5, 0.3, 1.2, 0.8]):
    q = np.array(q, float)
    arm.set_dof_positions(q[None], dof_indices=idx)
    arm.set_dof_position_targets(q[None], dof_indices=idx)
    app_utils.update_app(steps=60)
    sim_q = arm.get_dof_positions(dof_indices=idx).numpy()[0]
    pos, quat = l3.get_world_poses()
    F = fk(sim_q)["link3"]
    print("Q", q, "simq", sim_q.round(3), "fk_link3", F[:3, 3].round(4), "sim_link3", pos.numpy()[0].round(4),
          "fk_x", F[:3, 0].round(3), "sim_quat", quat.numpy()[0].round(3))
rep.orchestrator.step()
from PIL import Image  # noqa: E402

Image.fromarray(rgb.get_data()[..., :3]).save(os.path.join(ROOT, "logs/check_fk.png"))
app_utils.stop()
app.close()
