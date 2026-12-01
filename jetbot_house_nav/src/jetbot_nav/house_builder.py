"""Procedural house scene for Jetbot navigation training. Pure pxr (no assets, no downloads).

  python build_house_scene.py --out house.usda --seed 0

Layout (meters, z up): house spans x[-5,5] y[-4,4]; living room (left), bedroom (top right),
kitchen (bottom right), doorways ~1 m wide. Furniture positions jitter with --seed for variety.
Everything gets CollisionAPI so the LiDAR sees it and the robot can't pass through.
"""

import argparse
import random

from jetbot_nav.house_layout import furniture_boxes, walls
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

WALL_H, WALL_T = 2.5, 0.15


def box(stage, path, center, size, color=(0.8, 0.8, 0.8)):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.GetSizeAttr().Set(1.0)
    x = UsdGeom.Xformable(cube)
    x.AddTranslateOp().Set(Gf.Vec3d(*center))
    x.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.GetDisplayColorAttr().Set([Gf.Vec3f(*color)])
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def build(out, seed):
    rng = random.Random(seed)
    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene").CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))

    box(stage, "/World/Floor", (0, 0, -0.05), (12, 10, 0.1), (0.55, 0.45, 0.35))

    for name, cx, cy, sx, sy, sz in walls():
        box(stage, f"/World/House/{name}", (cx, cy, sz / 2), (sx, sy, sz), (0.92, 0.9, 0.85))
    for name, cx, cy, sx, sy, sz in furniture_boxes(rng.uniform):
        box(stage, f"/World/House/{name}", (cx, cy, sz / 2), (sx, sy, sz), (0.45, 0.3, 0.2))

    light = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    light.CreateIntensityAttr(800)
    stage.GetRootLayer().Save()
    print(f"Wrote {out} (seed={seed})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="house.usda")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    build(a.out, a.seed)
