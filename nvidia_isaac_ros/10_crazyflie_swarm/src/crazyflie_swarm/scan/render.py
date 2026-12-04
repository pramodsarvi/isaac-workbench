"""Synthetic camera frames of shelf faces with QR + text labels (mock backend now; Isaac's camera replaces it later).
Uses the same Camera model the planner and perception use. Not photo-realistic on purpose: it exercises the
geometry, perspective, scale, blur and noise the decoder must cope with."""
import functools

import numpy as np

from .camera import Camera

BG, FACE, BEAM = (170, 175, 180), (120, 160, 200), (40, 90, 200)   # BGR: grey wall, tan board, orange beams


@functools.lru_cache(maxsize=512)
def qr_image(payload):
    import cv2
    q = cv2.QRCodeEncoder.create().encode(payload)
    return cv2.resize(q, (q.shape[1] * 8, q.shape[0] * 8), interpolation=cv2.INTER_NEAREST)


def render(wh, cam: Camera, pos, yaw, noise=3.0, blur=0.8, rng=None, text=True):
    """-> HxWx3 uint8 BGR (or HxW gray if cam.gray) seen from camera at `pos` (3,) with heading `yaw`."""
    import cv2
    rng = rng if rng is not None else np.random.default_rng()
    pos = np.asarray(pos, float)
    img = np.empty((cam.H, cam.W, 3), np.uint8); img[:] = BG
    # painter's algorithm: faces far -> near, each with its labels, so nearer shelves hide farther ones
    vis = [f for f in wh.faces if f.normal @ (pos - f.center) > 0]
    for f in sorted(vis, key=lambda f: -abs(f.normal @ (pos - f.center))):
        corners = np.array([f.point(0, 0), f.point(f.length, 0), f.point(f.length, f.height), f.point(0, f.height)])
        uv, z = cam.project(corners, pos, yaw)
        if np.any(z < 0.05):
            continue
        cv2.fillConvexPoly(img, np.round(uv).astype(np.int32), FACE)
        for zb in f.levels:
            a, _ = cam.project(np.array([f.point(0, zb), f.point(f.length, zb)]), pos, yaw)
            cv2.line(img, tuple(np.round(a[0]).astype(int)), tuple(np.round(a[1]).astype(int)), BEAM,
                     max(1, int(cam.f * 0.04 / max(np.linalg.norm(pos - f.point(f.length / 2, zb)), 0.1))))
        for lab in wh.labels:
            if lab.bay.startswith(f.id + "."):
                _draw_label(img, cam, lab, pos, yaw, text)
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if noise > 0:
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    if cam.gray:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def face_texture(wh, face, px_per_m=600):
    """Flat texture of one face (for the Isaac shelf scene): -> (image BGR, (width_m, height_m)). Rendered by a virtual
    camera far in front, so labels land exactly where the map puts them."""
    W, H = int(face.length * px_per_m), int(face.height * px_per_m)
    d = 50.0
    f = px_per_m * d
    cam = Camera(W, H, np.degrees(2 * np.arctan(W / 2 / f)))
    pos = face.point(face.length / 2, face.height / 2, off=d)
    return render(wh, cam, pos, face.yaw, noise=0, blur=0, text=True), (face.length, face.height)


def _draw_label(img, cam, lab, pos, yaw, text):
    import cv2
    if lab.normal @ (pos - lab.center) <= 0:
        return
    h = lab.size / 2
    up = np.array([0, 0, 1.0])
    # image-order corners: top-left, top-right, bottom-right, bottom-left as seen by the viewer
    C = np.array([lab.center - lab.right * h + up * h, lab.center + lab.right * h + up * h,
                  lab.center + lab.right * h - up * h, lab.center - lab.right * h - up * h])
    uv, z = cam.project(C, pos, yaw)
    if np.any(z < 0.05) or uv[:, 0].max() < 0 or uv[:, 1].max() < 0 or uv[:, 0].min() >= cam.W or uv[:, 1].min() >= cam.H:
        return
    q = qr_image(lab.payload)
    x0, y0 = np.floor(uv.min(0)).astype(int); x1, y1 = np.ceil(uv.max(0)).astype(int)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1 + 1, cam.W), min(y1 + 1, cam.H)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    src = np.float32([[0, 0], [q.shape[1], 0], [q.shape[1], q.shape[0]], [0, q.shape[0]]])
    H = cv2.getPerspectiveTransform(src, np.float32(uv - [x0, y0]))
    roi = (x1 - x0, y1 - y0)
    warped = cv2.warpPerspective(q, H, roi, flags=cv2.INTER_AREA, borderValue=0)
    mask = cv2.warpPerspective(np.full(q.shape, 255, np.uint8), H, roi, flags=cv2.INTER_LINEAR) > 127
    sub = img[y0:y1, x0:x1]
    sub[mask] = warped[mask][:, None]
    if text and lab.text:
        bl = uv[3]; px = np.linalg.norm(uv[2] - uv[3])
        cv2.putText(img, lab.text, (int(bl[0]), int(bl[1] + 0.25 * px)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.25, px / 160), (20, 20, 20), 1, cv2.LINE_AA)
