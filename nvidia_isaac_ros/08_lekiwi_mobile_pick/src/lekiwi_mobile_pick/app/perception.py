"""Look at a place: decode QR labels (cv2.QRCodeDetector, real pixels on every backend) and find table objects.

QR labels: payload "SKU:<name>#<serial>" (one unique serial per box, so two boxes of the same SKU count as 2).
Payloads without the SKU: prefix count as their whole text. Detection is per frame; take several frames (the
executor pans the base a little) and union by payload.

Table objects: an ObjectDetector hook. MockDetector reads the mock world's ground truth (honest about it: the mock has
no vision); VLMDetector asks 02's Qwen2.5-VL server (POST /ground, src/roarm/vlm_server.py) and maps its label onto
the catalog; it needs a calibrated camera -> table projection to turn pixels into room xy, which is NOT done yet
(returns labels only, position from the place's usual layout). Real perception for picking is future work.
"""
import base64
import json
import re
import urllib.request

import numpy as np


def _decode_multi(det, gray):
    import cv2

    try:
        ok, texts, _, _ = det.detectAndDecodeMulti(gray)
        if ok:
            return {t for t in texts if t}
    except cv2.error:
        pass
    return set()


def decode_qr(img, tiles=(2, 3)):
    """-> sorted list of decoded payload strings. Whole frame first (detectAndDecodeMulti), then overlapping tiles
    (rows x cols, 50% overlap): the multi-detector misses codes when several share a frame, tiles recover them."""
    import cv2

    if img is None:
        return []
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    det = cv2.QRCodeDetector()
    out = _decode_multi(det, gray)
    if tiles:
        H, W = gray.shape
        r, c = tiles
        th, tw = H // r, W // c
        for y in range(0, H - th + 1, max(1, th // 2)):
            for x in range(0, W - tw + 1, max(1, tw // 2)):
                tile = gray[y:y + th, x:x + tw]
                got = _decode_multi(det, tile)
                if not got:
                    t, _, _ = det.detectAndDecode(tile)
                    got = {t} if t else set()
                out |= got
    return sorted(out)


def parse_label(payload):
    """'SKU:AA batteries#2' -> ('AA batteries', '2'); 'hello' -> ('hello', None)."""
    m = re.match(r"^SKU:(.+?)(?:#(.+))?$", payload.strip())
    if not m:
        return payload.strip(), None
    return m.group(1).strip(), m.group(2)


def count_skus(payloads):
    counts = {}
    for p in set(payloads):
        sku, _ = parse_label(p)
        counts[sku] = counts.get(sku, 0) + 1
    return counts


class MockDetector:
    """Ground truth from MockLeKiwi (no vision). -> {name: (x, y, z_surface, yaw)} of objects at the place."""

    def __init__(self, mock):
        self.mock = mock

    def detect(self, frame, place):
        return {n: (o["xy"][0], o["xy"][1], o["z"], o["yaw"]) for n, o in self.mock.objects.items()
                if o["place"] == place.name}


class LayoutDetector:
    """Sim/real fallback until camera-based localisation exists: the object is assumed at its room.yaml position."""

    def __init__(self, room):
        self.room = room

    def detect(self, frame, place):
        surf = self.room.obstacles[place.furniture].height if place.furniture else 0.0
        return {n: (v[0], v[1], surf, v[2]) for n, v in place.objects.items()}


class VLMDetector:
    """Hook: 02's VLM server says WHICH catalog object it sees; position still from the layout (see module doc)."""

    def __init__(self, room, catalog, url="http://127.0.0.1:8767", timeout=60, ground=None):
        self.layout = LayoutDetector(room)
        self.catalog, self.url, self.timeout, self._ground = catalog, url.rstrip("/"), timeout, ground

    def _call(self, png, instruction):
        if self._ground:
            return self._ground(png, instruction)
        body = json.dumps({"image": base64.b64encode(png).decode(), "instruction": instruction}).encode()
        req = urllib.request.Request(self.url + "/ground", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def detect(self, frame, place, wanted=None):
        import cv2

        base = self.layout.detect(frame, place)
        if frame is None or wanted is None:
            return base
        ok, png = cv2.imencode(".png", frame)
        g = self._call(png.tobytes(), f"pick up the {wanted}")
        label = ((g or {}).get("pick") or {}).get("label", "").lower()
        return {n: v for n, v in base.items() if n in label or label in n}
