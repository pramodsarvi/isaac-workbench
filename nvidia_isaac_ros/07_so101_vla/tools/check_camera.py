"""Render both cameras at the rest pose and over a cube, to logs/check_camera_*.png (GPU box).
Check: the front view shows arm, cubes and bowl; the wrist view looks forward/down along the jaws (not at the sky
or upside down). If wrong, fix the rotation in scene.add_wrist_camera()."""
import os
import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from so101_vla import contract as C  # noqa: E402
from so101_vla import expert  # noqa: E402
from so101_vla.sim_env import SO101Sim  # noqa: E402

sim = SO101Sim(seed=0)
colour, _ = sim.reset()
for _ in range(10):
    sim.control_step()
o = sim.observe()
Image.fromarray(np.concatenate([o["front"], o["wrist"]], 1)).save(os.path.join(ROOT, "logs", "check_camera_rest.png"))
p, yaw = sim.cube_pose(colour)
q5, err, pitch = expert.solve(np.array([p[0], p[1], 0.08]), np.array([np.arctan2(p[1], p[0]), 0, 0.3, 1.2, 0]))
target = np.r_[q5, expert.GRIPPER_OPEN].astype(np.float32)
for _ in range(int(2.5 * C.FPS)):
    sim.control_step(target)
o = sim.observe()
Image.fromarray(np.concatenate([o["front"], o["wrist"]], 1)).save(os.path.join(ROOT, "logs", "check_camera_above.png"))
print(f"above {colour} cube (IK err {err * 1000:.1f} mm, pitch {np.degrees(pitch):.0f} deg); joint error "
      f"{np.degrees(np.abs(sim.q() - target)).round(1)} deg -> logs/check_camera_*.png")
app.close()
