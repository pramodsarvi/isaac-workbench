"""Colour-cube detection from the wrist camera (RGB + depth) -> 3D positions in the robot base frame."""
import numpy as np

from roarm import kinematics as K


def color_masks(rgb):
    """Saturated red / green / blue pixels (simple RGB-ratio thresholds; works for the flat-coloured cubes)."""
    f = rgb[..., :3].astype(np.float32) + 1.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    sat = f.max(-1) - f.min(-1) > 40
    return {"red": sat & (r > 1.8 * g) & (r > 1.8 * b),
            "green": sat & (g > 1.4 * r) & (g > 1.3 * b),
            "blue": sat & (b > 1.6 * r) & (b > 1.3 * g)}


def detect(rgb, depth, q, cube=0.035, min_px=60):
    """Returns {colour: {"center": xyz of the cube centre, "px": (u, v), "n": pixel count}} in the base frame."""
    out = {}
    for name, m in color_masks(rgb).items():
        m = _erode(m)  # edge pixels blend with whatever is next to the cube (often the arm) in depth
        vs, us = np.nonzero(m & np.isfinite(depth) & (depth > 0.01) & (depth < 2.0))
        if len(us) < min_px:
            continue
        pts = K.unproject(us.astype(np.float64), vs.astype(np.float64), depth[vs, us].astype(np.float64), q)
        pts = pts[(pts[:, 2] > -0.01) & (pts[:, 2] < 2.5 * cube)]  # only surfaces a cube on the table can have
        if len(pts) < min_px:
            continue
        top_z = np.percentile(pts[:, 2], 95)
        top = pts[np.abs(pts[:, 2] - top_z) < 0.006]  # top face
        c = top.mean(0)
        out[name] = {"center": np.array([c[0], c[1], cube / 2]), "yaw": square_yaw(top[:, :2]),
                     "top_z": float(top_z),
                     "px": (float(us.mean()), float(vs.mean())), "n": int(len(us))}
    return out


def _erode(m, r=2):
    out = m.copy()
    for dv in range(-r, r + 1):
        for du in range(-r, r + 1):
            out &= np.roll(np.roll(m, dv, 0), du, 1)
    return out


def square_yaw(xy):
    """Yaw (mod 90 deg) of a square from its top-face points: the rotation with the smallest bounding box."""
    angles = np.radians(np.arange(0.0, 90.0, 1.0))
    c, s = np.cos(angles)[:, None], np.sin(angles)[:, None]
    u = c * xy[None, :, 0] + s * xy[None, :, 1]
    v = -s * xy[None, :, 0] + c * xy[None, :, 1]
    area = np.ptp(u, axis=1) * np.ptp(v, axis=1)
    return float(angles[np.argmin(area)])


def annotate(rgb, dets):
    """Draw detection boxes on a copy of the image (no OpenCV needed)."""
    img = rgb[..., :3].copy()
    masks = color_masks(rgb)
    for name, d in dets.items():
        vs, us = np.nonzero(masks[name])
        u0, u1, v0, v1 = us.min(), us.max(), vs.min(), vs.max()
        for t in range(2):
            img[max(v0 - 3 - t, 0), u0:u1 + 1] = img[min(v1 + 3 + t, img.shape[0] - 1), u0:u1 + 1] = (255, 255, 0)
            img[v0:v1 + 1, max(u0 - 3 - t, 0)] = img[v0:v1 + 1, min(u1 + 3 + t, img.shape[1] - 1)] = (255, 255, 0)
    return img

