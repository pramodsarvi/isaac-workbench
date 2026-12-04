"""CameraModel: maps the table plane (robot base frame, metres, z = 0 = table) to image pixels and back.

Two levels, both saved in config/camera.yaml by tools/calibrate_camera.py:
  * homography H (3x3): table (x, y, 1) -> pixel (u, v, 1). Needs only the ArUco sheet, no intrinsics. Exact for
    points ON the table; a point at height z is seen displaced (parallax), up to z * tan(view angle).
  * full pinhole model K, dist, R, t (OpenCV convention, world -> camera): needs a checkerboard intrinsics
    calibration first. Lets us unproject at a height (z = half the object height), which removes most of the
    parallax error of an angled camera.
If K/dist are known, pixels are undistorted before the homography too (H is then fitted on undistorted pixels).
"""
import numpy as np
import yaml


def _cv2():
    import cv2  # opencv-contrib-python(-headless): needed for aruco

    return cv2


class CameraModel:
    def __init__(self, image_size, H=None, K=None, dist=None, R=None, t=None, info=None):
        self.image_size = tuple(int(v) for v in image_size)        # (w, h)
        self.H = None if H is None else np.asarray(H, float)
        self.K = None if K is None else np.asarray(K, float)
        self.dist = None if dist is None else np.asarray(dist, float).ravel()
        self.R = None if R is None else np.asarray(R, float)       # 3x3, world -> camera
        self.t = None if t is None else np.asarray(t, float).ravel()
        self.info = dict(info or {})
        if self.H is None and self.R is not None:
            self.H = self.plane_homography(0.0)

    # ---------------- construction ----------------
    @classmethod
    def look_at(cls, eye, target, image_size=(1280, 720), hfov_deg=60.0, up=(1.0, 0.0, 0.0)):
        """Ideal pinhole camera at `eye` looking at `target` (robot frame). Image 'up' ~ `up` projected (default +x,
        away from the robot). Used for tests, the mock demo and the Isaac scene camera."""
        w, h = image_size
        f = 0.5 * w / np.tan(np.radians(hfov_deg) / 2)
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
        eye, target = np.asarray(eye, float), np.asarray(target, float)
        zc = target - eye
        zc /= np.linalg.norm(zc)                       # camera +z = forward
        up = np.asarray(up, float)
        if abs(np.dot(up, zc)) > 0.99:
            up = np.array([0.0, 1.0, 0.0])
        yc = -(up - np.dot(up, zc) * zc)               # camera +y = image down
        yc /= np.linalg.norm(yc)
        xc = np.cross(yc, zc)
        R = np.stack([xc, yc, zc])                     # rows: camera axes in world
        t = -R @ eye
        return cls(image_size, K=K, dist=np.zeros(5), R=R, t=t, info={"source": "look_at"})

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = yaml.safe_load(f) or {}
        return cls.from_dict(d)

    @classmethod
    def from_dict(cls, d):
        intr, ext = d.get("intrinsics") or {}, d.get("extrinsics") or {}
        R = ext.get("R")
        if R is None and ext.get("rvec") is not None:
            R = _cv2().Rodrigues(np.asarray(ext["rvec"], float))[0]
        return cls(d.get("image_size") or intr.get("image_size") or (1920, 1080), H=d.get("homography"),
                   K=intr.get("K"), dist=intr.get("dist"), R=R, t=ext.get("t"), info=d.get("calibration_info"))

    def to_dict(self):
        out = {"image_size": list(self.image_size),
               "homography": None if self.H is None else np.round(self.H, 10).tolist()}
        if self.K is not None:
            out["intrinsics"] = {"K": np.round(self.K, 6).tolist(),
                                 "dist": [] if self.dist is None else np.round(self.dist, 8).tolist(),
                                 "image_size": list(self.image_size)}
        if self.R is not None:
            out["extrinsics"] = {"R": np.round(self.R, 10).tolist(), "t": np.round(self.t, 8).tolist()}
        if self.info:
            out["calibration_info"] = self.info
        return out

    @property
    def calibrated(self):
        return self.H is not None or self.R is not None

    @property
    def has_pose(self):
        return self.K is not None and self.R is not None

    def camera_center(self):
        return -self.R.T @ self.t if self.R is not None else None

    def plane_homography(self, z):
        """Plane z = const (robot frame) -> undistorted pixels, from K R t."""
        Kr = self.K @ np.c_[self.R[:, 0], self.R[:, 1], self.R[:, 2] * z + self.t]
        return Kr / Kr[2, 2]

    # ---------------- pixel <-> table ----------------
    def undistort(self, uv):
        uv = np.asarray(uv, float).reshape(-1, 2)
        if self.K is None or self.dist is None or not np.any(self.dist):
            return uv
        cv2 = _cv2()
        return cv2.undistortPoints(uv.reshape(-1, 1, 2), self.K, self.dist, P=self.K).reshape(-1, 2)

    def distort(self, uv):
        """Undistorted pixels -> raw pixels."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        if self.K is None or self.dist is None or not np.any(self.dist):
            return uv
        cv2 = _cv2()
        n = (uv - self.K[:2, 2]) / [self.K[0, 0], self.K[1, 1]]
        pts = np.c_[n, np.ones(len(n))]
        out, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), self.K, self.dist)
        return out.reshape(-1, 2)

    def project(self, xyz):
        """Robot-frame points (N,2 at z=0 or N,3) -> raw pixels (N,2)."""
        p = np.asarray(xyz, float)
        p = p.reshape(-1, p.shape[-1])
        if p.shape[1] == 2:
            p = np.c_[p, np.zeros(len(p))]
        if self.has_pose:
            c = p @ self.R.T + self.t
            uv = (c @ self.K.T)
            uv = uv[:, :2] / uv[:, 2:3]
            return self.distort(uv)
        h = np.c_[p[:, :2], np.ones(len(p))] @ self.H.T     # homography: z ignored
        return self.distort(h[:, :2] / h[:, 2:3])

    def unproject(self, uv, z=0.0):
        """Raw pixels (N,2) -> robot-frame xy (N,2) on the plane at height z (z used only with the full model)."""
        uv = self.undistort(uv)
        if self.has_pose:
            Hz = self.plane_homography(z)
        else:
            Hz = self.H
        h = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(Hz).T
        return h[:, :2] / h[:, 2:3]

    def in_front(self, xyz):
        if not self.has_pose:
            return np.ones(len(np.atleast_2d(xyz)), bool)
        p = np.atleast_2d(np.asarray(xyz, float))
        if p.shape[1] == 2:
            p = np.c_[p, np.zeros(len(p))]
        return (p @ self.R.T + self.t)[:, 2] > 1e-3

    def mm_per_px(self, xy=(0.2, 0.0)):
        """Approximate table resolution at xy (mm per pixel)."""
        uv = self.project(np.array([xy, np.add(xy, [0.01, 0.0]), np.add(xy, [0.0, 0.01])]))
        d = np.linalg.norm(uv[1:] - uv[0], axis=1).mean()
        return 10.0 / max(d, 1e-9)


# ---------------- calibration ----------------
def fit_from_correspondences(table_xy, image_uv, image_size, K=None, dist=None):
    """table_xy (N,2) metres on z=0 <-> raw pixels (N,2). Returns (CameraModel, report dict)."""
    cv2 = _cv2()
    table_xy = np.asarray(table_xy, float).reshape(-1, 2)
    image_uv = np.asarray(image_uv, float).reshape(-1, 2)
    if len(table_xy) < 4:
        raise ValueError(f"need >= 4 point correspondences, have {len(table_xy)}")
    tmp = CameraModel(image_size, H=np.eye(3), K=K, dist=dist)
    und = tmp.undistort(image_uv)
    H, inl = cv2.findHomography(table_xy, und, 0)
    if H is None:
        raise ValueError("homography fit failed (points collinear?)")
    R = t = None
    if K is not None:
        obj = np.c_[table_xy, np.zeros(len(table_xy))].astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, image_uv.astype(np.float64), np.asarray(K, float),
                                      np.zeros(5) if dist is None else np.asarray(dist, float),
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            R, t = cv2.Rodrigues(rvec)[0], tvec.ravel()
    model = CameraModel(image_size, H=H / H[2, 2], K=K, dist=dist, R=R, t=t)
    # report: reprojection error of the table points (px) and back-projection error on the table (mm)
    hom_only = CameraModel(image_size, H=model.H, K=K, dist=dist)
    rep = {"n_points": int(len(table_xy)),
           "homography_reproj_px": float(np.abs(hom_only.project(table_xy) - image_uv).max()),
           "homography_table_err_mm": float(1000 * np.linalg.norm(hom_only.unproject(image_uv) - table_xy,
                                                                    axis=1).max())}
    if model.has_pose:
        rep["pnp_reproj_px"] = float(np.linalg.norm(model.project(table_xy) - image_uv, axis=1).max())
        rep["camera_center_m"] = np.round(model.camera_center(), 4).tolist()
    model.info = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items()}
    return model, rep


def calibrate_intrinsics(images, pattern=(9, 6), square_m=0.025):
    """Checkerboard intrinsics. images: list of uint8 RGB/BGR/grey. pattern = INNER corners (cols, rows).
    Returns (K, dist, rms_px, n_used, image_size)."""
    cv2 = _cv2()
    objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_m
    obj, img, size = [], [], None
    for im in images:
        g = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        size = (g.shape[1], g.shape[0])
        ok, corners = cv2.findChessboardCorners(g, pattern, None)
        if not ok:
            continue
        corners = cv2.cornerSubPix(g, corners, (11, 11), (-1, -1),
                                   (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
        obj.append(objp)
        img.append(corners)
    if len(obj) < 3:
        raise ValueError(f"checkerboard {pattern} found in only {len(obj)} images (need >= 3, ideally 15-25)")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None)
    return K, dist.ravel(), float(rms), len(obj), size
