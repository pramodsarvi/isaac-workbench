"""Compare numpy FK (src/so101_vla/kinematics.py, read from the URDF) with the imported articulation (GPU box).
    python tools/check_fk.py      # prints max tool-point error over random poses; exit 1 if > 2 mm"""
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
from so101_vla import kinematics as K  # noqa: E402

stage_utils.set_stage_up_axis("Z")
stage_utils.set_stage_units(meters_per_unit=1.0)
usd = os.path.join(ROOT, "assets/robots/so101/usd/so101/so101.usda")  # path printed by tools/import_urdf.py
stage_utils.add_reference_to_stage(usd_path=usd, path="/World/so101")
stage = stage_utils.get_current_stage()
tool = base = None
for p in stage.Traverse():
    if p.GetName() == K.TOOL:
        tool = str(p.GetPath())
    if p.GetName() == "base_link" and base is None:
        base = str(p.GetPath())
print("tool prim", tool, "base prim", base)
SimulationManager.setup_simulation(dt=1.0 / 120.0, device="cpu")
app_utils.play()
app_utils.update_app(steps=5)
arm = Articulation("/World/so101")
print("DOFS", arm.dof_names)
idx = arm.get_dof_indices(list(K.ARM))
rng = np.random.default_rng(0)
c = K.arm()
lo = np.array([c.limits[n][0] for n in K.ARM]) * 0.8
hi = np.array([c.limits[n][1] for n in K.ARM]) * 0.8
worst = 0.0
sag = 0.0
for i in range(20):
    q = rng.uniform(lo, hi)
    arm.set_dof_positions(q[None].astype(np.float32), dof_indices=idx)
    arm.set_dof_position_targets(q[None].astype(np.float32), dof_indices=idx)
    app_utils.update_app(steps=3)
    p_sim = XformPrim(tool).get_world_poses()[0].numpy()[0] - XformPrim(base).get_world_poses()[0].numpy()[0]
    # FK at the joint angles PhysX actually holds: the soft servos sag under gravity within 3 frames, so comparing
    # against the commanded q mixes tracking error into the FK check (13.7 mm on 2026-12-05).
    q_meas = np.asarray(arm.get_dof_positions().numpy())[0][np.asarray(idx.numpy() if hasattr(idx, "numpy") else idx)]
    p_np = K.fk(q_meas)[:3, 3]
    err = float(np.linalg.norm(p_sim - p_np))
    worst = max(worst, err)
    sag = max(sag, float(np.linalg.norm(K.fk(q)[:3, 3] - p_sim)))
    if i < 3:
        print("q", q.round(3), "q_meas", q_meas.round(3), "sim", p_sim.round(4), "numpy", p_np.round(4))
print(f"FK max error over 20 poses (at measured q): {worst * 1000:.2f} mm")
print(f"commanded-vs-actual tool offset (sag/tracking after 3 frames): {sag * 1000:.2f} mm")
ok = worst < 2e-3
print("FK_CHECK", "PASS" if ok else "FAIL")
app.close()
sys.exit(0 if ok else 1)
