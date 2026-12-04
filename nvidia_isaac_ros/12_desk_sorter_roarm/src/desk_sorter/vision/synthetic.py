"""Synthetic table images through a CameraModel: objects drawn as flat coloured footprints (at half their height,
the plane the detector unprojects on), bins as grey squares, a light low-saturation table with a lighting gradient
and noise. For tests and the Mac demo (`--world camera --camera synthetic`), never a stand-in for real images."""
import numpy as np

from desk_sorter import paths  # noqa: F401
from desk_sorter.vision.detect import COLORS, footprint, object_color
from roarm import objects as O


def footprint_polygon(entry, pos, quat, n=48):
    """Robot-frame polygon (N,2) of the object's outline seen from above."""
    import cv2

    f = footprint(entry)
    pos = np.asarray(pos, float)
    if f["round"]:
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return pos[:2] + 0.5 * f["L"] * np.c_[np.cos(a), np.sin(a)]
    if entry.get("kind") == "cube":
        e = np.asarray(entry["extent"], float)
        c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * e[:2] / 2
        R = O.quat_to_mat(quat)[:2, :2]
        return pos[:2] + c @ R.T
    pts = O.world_points(entry, pos, quat)[:, :2].astype(np.float32)
    return cv2.convexHull(pts).reshape(-1, 2).astype(float)


def render(model, objects, catalog, cell=None, colors=None, seed=0, noise=4.0, hidden=()):
    """objects: {name: (pos[3], quat[4])} -> RGB uint8 image (model.image_size)."""
    import cv2

    w, h = model.image_size
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    shade = 0.92 + 0.08 * (xx / w) - 0.05 * (yy / h)
    img = (np.array([214, 206, 192], float)[None, None] * shade[..., None])
    img = np.clip(img, 0, 255).astype(np.uint8)
    S = 16    # subpixel drawing (shift=4)

    def poly(xy, z, col):
        if model.has_pose and not np.all(model.in_front(np.c_[xy, np.full(len(xy), z)])):
            return
        uv = model.project(np.c_[xy, np.full(len(xy), z)])
        cv2.fillPoly(img, [np.round(uv * S).astype(np.int32)], col, cv2.LINE_AA, shift=4)

    if cell is not None:
        for b in cell.bins.values():
            c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * b.size / 2 + b.center
            poly(c, 0.0, (150, 150, 155))
    for name, (pos, quat) in objects.items():
        if name in hidden:
            continue
        e = catalog[name]
        cname = object_color(e, colors)
        if cname not in COLORS:
            continue
        col = tuple(int(v) for v in COLORS[cname][0])
        poly(footprint_polygon(e, pos, quat), 0.5 * footprint(e)["h"], col)
    if noise:
        img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img
