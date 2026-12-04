"""Pinhole camera fixed to the drone body, looking forward (body x), no pitch. ONE module used by the planner
(footprint, photo spacing), the synthetic renderer (project) and perception (back-project onto a shelf face), so the
three cannot disagree on conventions.

Camera frame (OpenCV): z_c forward = (cos yaw, sin yaw, 0), x_c right = (sin yaw, -cos yaw, 0), y_c down = (0,0,-1).
"""
import numpy as np


class Camera:
    def __init__(self, width=640, height=480, hfov_deg=60.0, gray=False, **_):
        self.W, self.H, self.gray = int(width), int(height), bool(gray)
        self.hfov = np.radians(hfov_deg)
        self.f = self.W / 2 / np.tan(self.hfov / 2)
        self.cx, self.cy = (self.W - 1) / 2, (self.H - 1) / 2
        self.vfov = 2 * np.arctan(self.H / 2 / self.f)

    @property
    def K(self):
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])

    @staticmethod
    def R_wc(yaw):
        """Columns = camera axes in world."""
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[s, 0, c], [-c, 0, s], [0, -1, 0.0]])

    def project(self, pts, pos, yaw):
        """World points (n,3) -> pixels (n,2), depth (n,)."""
        pc = (np.atleast_2d(pts) - np.asarray(pos, float)) @ self.R_wc(yaw)
        z = pc[:, 2]
        zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
        return np.c_[self.f * pc[:, 0] / zs + self.cx, self.f * pc[:, 1] / zs + self.cy], z

    def ray(self, uv, yaw):
        u, v = uv
        d = self.R_wc(yaw) @ np.array([(u - self.cx) / self.f, (v - self.cy) / self.f, 1.0])
        return d / np.linalg.norm(d)

    def backproject_plane(self, uv, pos, yaw, p0, n):
        """Intersect the pixel ray with plane (p0, n). -> world point or None (parallel / behind)."""
        d = self.ray(uv, yaw)
        den = d @ n
        if abs(den) < 1e-9:
            return None
        t = (np.asarray(p0, float) - pos) @ n / den
        return None if t <= 0 else np.asarray(pos, float) + t * d

    def half_footprint(self, dist):
        """Half width / half height (m) seen on a fronto-parallel plane at `dist`."""
        return dist * np.tan(self.hfov / 2), dist * np.tan(self.vfov / 2)

    def px_per_m(self, dist):
        return self.f / dist

    def max_standoff(self, qr_size, modules, min_px_per_module):
        """Farthest distance at which a code of `modules` (incl. quiet zone) still gets min_px_per_module pixels."""
        return self.f * (qr_size / modules) / min_px_per_module


def qr_modules(payload):
    """Modules per side incl. the 2-module quiet zone the encoder adds on each side, for this payload."""
    import cv2
    return int(cv2.QRCodeEncoder.create().encode(payload).shape[0])
