"""Photos -> QR payloads -> world positions -> deduplicated codes -> per-bay counts.

Decode: cv2.QRCodeDetectorAruco (more robust than QRCodeDetector on small / perspective codes in the 5.x builds;
measured: decodes from ~3 px per module with blur) on the whole frame, then overlapping tiles (the multi-detector
misses codes when several share a frame), with a crop / upscale / rectify retry for codes that are detected but
not decoded; frames narrower than 400 px (AI-deck QVGA) are also tried 2x upscaled.

Position: the code centre pixel is back-projected with the drone pose *estimate* onto every shelf face that faces the
camera; the nearest hit that lands on the face is the code's world position. That also gives the bay and level.

Dedupe: the same physical code appears in >= 2 overlapping photos. Two detections are the same code when the payload
matches AND their projected positions are within `tol` (labels.dedupe_tol, default 0.10 m: pose-estimate error
between two photos is a few cm with Lighthouse / Flow; item labels sit >= 0.22 m apart, so < half that spacing). Identical stickers on two boxes
(no serial) stay separate because they are at different positions.
"""
from dataclasses import dataclass, field

import numpy as np

from .camera import Camera


def _multi(det, gray, retry=None):
    """detectAndDecodeMulti -> [(text, corners)]. Detected-but-undecoded codes (empty text, common for the Aruco
    detector on clean synthetic and real prints alike) are retried on a crop: plain detector, 2x upscaled, rectified."""
    import cv2
    try:
        ok, texts, pts, _ = det.detectAndDecodeMulti(gray)
    except cv2.error:
        return []
    if not ok or pts is None:
        return []
    out = []
    for t, p in zip(texts, pts):
        p = np.asarray(p, float).reshape(4, 2)
        if not t and retry is not None:
            t = _retry(gray, p, retry)
        if t:
            out.append((t, p))
    return out


def _retry(gray, p, dets):
    import cv2
    c = p.mean(0); r = np.abs(p - c).max() * 1.4 + 2
    x0, y0 = np.maximum((c - r).astype(int), 0); x1, y1 = (c + r).astype(int) + 1
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return ""
    tries = [crop, cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)]
    dst = np.float32([[40, 40], [240, 40], [240, 240], [40, 240]])
    try:
        H = cv2.getPerspectiveTransform(np.float32(p), dst)
        tries.append(cv2.warpPerspective(gray, H, (280, 280), borderValue=255))
    except cv2.error:
        pass
    for im in tries:
        for d in dets:
            try:
                t, _, _ = d.detectAndDecode(im)
            except cv2.error:
                t = ""
            if t:
                return t
    return ""


def decode(img, tiles=(2, 3)):
    """-> list of (payload, corners (4,2) in full-frame pixels); one entry per code (merged across passes)."""
    import cv2
    if img is None:
        return []
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    det, std = cv2.QRCodeDetectorAruco(), cv2.QRCodeDetector()
    retry = (std, det)
    found = list(_multi(det, gray, retry))
    H, W = gray.shape
    if tiles:
        r, c = tiles
        th, tw = H // r, W // c
        for y in range(0, H - th + 1, max(1, th // 2)):
            for x in range(0, W - tw + 1, max(1, tw // 2)):
                found += [(t, p + [x, y]) for t, p in _multi(det, gray[y:y + th, x:x + tw], retry)]
    if W < 400:
        up = cv2.resize(gray, (W * 2, H * 2), interpolation=cv2.INTER_CUBIC)
        found += [(t, p / 2) for t, p in _multi(det, up, retry)]
    out = []
    for t, p in found:                      # merge duplicates of the same code found by several passes
        c = p.mean(0)
        if not any(t == o[0] and np.linalg.norm(c - o[1].mean(0)) < 8 for o in out):
            out.append((t, p))
    return out


@dataclass
class Obs:
    payload: str
    xyz: np.ndarray
    face: str
    bay: str
    frame: int
    drone: int = 0


def locate(wh, cam: Camera, corners, pos, yaw):
    """Pixel corners -> (world xyz, face, bay id) or None."""
    uv = np.asarray(corners, float).mean(0)
    best = None
    for f in wh.faces:
        if f.normal @ (np.asarray(pos) - f.center) <= 0:
            continue
        hit = cam.backproject_plane(uv, np.asarray(pos, float), yaw, f.center, f.normal)
        if hit is None:
            continue
        s = f.s_of(hit)
        if not (-0.1 <= s <= f.length + 0.1 and 0 <= hit[2] <= f.height + 0.1):
            continue
        d = np.linalg.norm(hit - pos)
        if best is None or d < best[0]:
            best = (d, hit, f)
    if best is None:
        return None
    _, hit, f = best
    bl = f.bay_of(hit)
    return hit, f.id, (f.bay_id(*bl) if bl else None)


@dataclass
class Code:
    payload: str
    xyz: np.ndarray
    face: str
    bay: str
    views: int = 1
    frames: list = field(default_factory=list)


class Aggregator:
    """Collects observations from all frames of all drones; dedupes by payload + projected position."""

    def __init__(self, wh, tol=None):
        self.wh = wh
        self.tol = tol if tol is not None else float(wh.label_cfg.get("dedupe_tol", 0.10))
        self.codes, self.frames, self.unlocated = [], 0, []

    def add_frame(self, img, cam, pos_est, yaw_est, drone=0):
        """Decode a photo taken at the *estimated* pose; returns the new observations."""
        self.frames += 1
        obs = []
        for payload, corners in decode(img):
            loc = locate(self.wh, cam, corners, pos_est, yaw_est)
            if loc is None:
                self.unlocated.append(payload); continue
            o = Obs(payload, loc[0], loc[1], loc[2], self.frames, drone)
            self.add(o); obs.append(o)
        return obs

    def add(self, o):
        for c in self.codes:
            if c.payload == o.payload and np.linalg.norm(c.xyz - o.xyz) < self.tol:
                c.xyz = (c.xyz * c.views + o.xyz) / (c.views + 1)
                c.views += 1; c.frames.append(o.frame)
                return c
        c = Code(o.payload, np.asarray(o.xyz, float), o.face, o.bay, 1, [o.frame])
        self.codes.append(c)
        return c

    def items(self):
        return [c for c in self.codes if c.payload.startswith("SKU:")]

    def per_bay(self):
        """-> {bay id: {sku: count}} from deduplicated item codes."""
        from .inventory import parse_label
        out = {}
        for c in self.items():
            sku, _ = parse_label(c.payload)
            out.setdefault(c.bay, {}); out[c.bay][sku] = out[c.bay].get(sku, 0) + 1
        return out

    def location_check(self):
        """LOC:<bay> codes whose projected bay disagrees with their payload (mapping / pose error indicator)."""
        return [{"label": c.payload[4:], "projected": c.bay} for c in self.codes
                if c.payload.startswith("LOC:") and c.payload[4:] != c.bay]
