"""Headless video capture for Isaac Sim scripts (import AFTER SimulationApp exists).

    from sim_record import Recorder
    rec = Recorder("/path/frames_dir", eye=(0.6, -0.6, 0.35), target=(0, 0, 0.12), res=(640, 480))
    ... world.step(render=True); rec.grab()            # saves frames_dir/000000.png, 000001.png ...
Then encode with the models venv:  .venv-models/bin/python tools/encode_mp4.py frames_dir out.mp4 --fps 25
"""
import os
import sys

import numpy as np
from PIL import Image
from pxr import Gf, UsdGeom, UsdLux


def add_lights(stage, root="/World/Lights"):
    dome = UsdLux.DomeLight.Define(stage, f"{root}/Dome"); dome.CreateIntensityAttr(400)
    key = UsdLux.DistantLight.Define(stage, f"{root}/Key"); key.CreateIntensityAttr(3.0); key.CreateAngleAttr(1.0)
    UsdGeom.Xformable(key).AddRotateXYZOp().Set(Gf.Vec3f(45, 0, 35))


def look_at_camera(stage, path, eye, target, focal=18.0):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = eye - target; z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4); m[:3, :3] = np.c_[x, y, z]; m[:3, 3] = eye
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(focal); cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
    UsdGeom.Xformable(cam).AddTransformOp().Set(Gf.Matrix4d(m.T.tolist()))
    return path


class Recorder:
    def __init__(self, out_dir, eye, target, res=(640, 480), focal=18.0, lights=True, stage=None):
        import omni.replicator.core as rep
        import omni.usd
        stage = stage or omni.usd.get_context().get_stage()
        if lights:
            add_lights(stage)
        self.path = look_at_camera(stage, "/World/RecordCam", eye, target, focal)
        self.rp = rep.create.render_product(self.path, res)
        self.ann = rep.AnnotatorRegistry.get_annotator("rgb"); self.ann.attach([self.rp])
        self.dir = out_dir; os.makedirs(out_dir, exist_ok=True); self.n = 0

    def grab(self):
        d = self.ann.get_data()
        if d is None or getattr(d, "size", 0) == 0:
            return False
        Image.fromarray(np.ascontiguousarray(d[..., :3])).save(os.path.join(self.dir, f"{self.n:06d}.png"))
        self.n += 1
        return True
