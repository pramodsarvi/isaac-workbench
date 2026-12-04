"""Table-camera calibration -> config/camera.yaml (robot base frame).

  1. (optional, recommended for an angled camera) intrinsics from a printed checkerboard:
       python tools/calibrate_camera.py capture --out logs/checker --count 20 --interval 2   # move the board around
       python tools/calibrate_camera.py intrinsics --images logs/checker --pattern 9 6 --square 0.025
  2. extrinsics / table homography from the ArUco sheet (tools/make_aruco_sheet.py) lying at its origin:
       python tools/calibrate_camera.py extrinsics                 # live frame from camera.yaml `source`
       python tools/calibrate_camera.py extrinsics --image shot.png
  3. check (any time, e.g. after bumping the camera): sheet back on the table, reports the error in mm
       python tools/calibrate_camera.py check

Only the calibration lines of camera.yaml are rewritten (one-line JSON values); comments and other keys stay.
"""
import argparse
import json
import os
import re
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from desk_sorter.vision import aruco_board as A  # noqa: E402
from desk_sorter.vision import camera as C  # noqa: E402
from desk_sorter.vision import geometry as G  # noqa: E402

CAM_YAML = os.path.join(ROOT, "config", "camera.yaml")


def load_cfg(path):
    with open(path) as f:
        return yaml.safe_load(f) or {}


def write_keys(path, updates):
    """Replace top-level `key: value` lines (value on one line) in place; append missing keys."""
    text = open(path).read() if os.path.exists(path) else ""
    for k, v in updates.items():
        line = f"{k}: {json.dumps(v)}"
        pat = re.compile(rf"^{re.escape(k)}:.*$", re.M)
        if pat.search(text):
            def keep_comment(m, line=line):
                old = m.group(0)
                return line + ("   " + old[old.index(" #") + 1:] if " #" in old else "")

            text = pat.sub(keep_comment, text, count=1)
        else:
            text += ("" if text.endswith("\n") or not text else "\n") + line + "\n"
    with open(path, "w") as f:
        f.write(text)


def grab(cfg, image=None, source=None):
    if image:
        img = cv2.imread(image, cv2.IMREAD_COLOR)
        if img is None:
            sys.exit(f"cannot read {image}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    cam = C.make_camera(source or cfg.get("source") or {"kind": "opencv", "index": 0})
    try:
        return cam.read()
    finally:
        cam.close()


def cmd_capture(a, cfg):
    os.makedirs(a.out, exist_ok=True)
    cam = C.make_camera(a.source or cfg.get("source"))
    for i in range(a.count):
        time.sleep(a.interval)
        img = cam.read()
        p = os.path.join(a.out, f"img_{i:03d}.png")
        cv2.imwrite(p, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(f"{p}  (move the board: tilt it, cover the corners of the image too)", flush=True)
    cam.close()


def cmd_intrinsics(a, cfg):
    files = sorted(f for f in os.listdir(a.images) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    imgs = [cv2.imread(os.path.join(a.images, f), cv2.IMREAD_GRAYSCALE) for f in files]
    K, dist, rms, n, size = G.calibrate_intrinsics([i for i in imgs if i is not None], tuple(a.pattern), a.square)
    print(f"intrinsics from {n}/{len(files)} images: rms {rms:.3f} px (good: < 0.5), image {size}")
    print("K =", np.round(K, 2).tolist(), "\ndist =", np.round(dist, 5).tolist())
    if rms > 1.0:
        print("WARNING: rms > 1 px: blurry images or wrong --pattern (INNER corners) / --square")
    write_keys(a.config, {"intrinsics": {"K": np.round(K, 4).tolist(), "dist": np.round(dist, 6).tolist(),
                                         "image_size": list(size), "rms_px": round(rms, 4)},
                          "image_size": list(size)})
    print(f"updated {a.config}: run `extrinsics` next (it uses these intrinsics)")


def _board(a, cfg):
    p = a.board or cfg.get("board") or "config/aruco_board.yaml"
    p = p if os.path.isabs(p) else os.path.join(ROOT, p)
    if not os.path.exists(p):
        sys.exit(f"{p} missing: run tools/make_aruco_sheet.py first")
    return A.load_board(p)


def cmd_extrinsics(a, cfg):
    board = _board(a, cfg)
    img = grab(cfg, a.image, a.source)
    size = (img.shape[1], img.shape[0])
    xy, uv, seen, missing = A.correspondences(img, board)
    print(f"markers seen {seen}, missing {missing}")
    if len(seen) < 2:
        sys.exit("need >= 2 markers (8 corners); better all 6: check lighting, focus, that the sheet is in view")
    intr = cfg.get("intrinsics") or {}
    K = np.asarray(intr["K"], float) if intr.get("K") else None
    dist = np.asarray(intr.get("dist") or np.zeros(5), float) if K is not None else None
    if K is not None and tuple(intr.get("image_size") or size) != size:
        print(f"WARNING: intrinsics were for {intr.get('image_size')}, image is {size}: ignoring them")
        K = dist = None
    model, rep = G.fit_from_correspondences(xy, uv, size, K=K, dist=dist)
    print(json.dumps(rep, indent=1))
    if rep["homography_table_err_mm"] > 3.0:
        print("WARNING: > 3 mm error at the markers: is the sheet flat, printed at 100 %, at the right origin?")
    d = model.to_dict()
    upd = {"calibrated": True, "image_size": list(size), "homography": d["homography"],
           "calibration_info": {**rep, "markers": seen, "date": time.strftime("%Y-%m-%d %H:%M")}}
    if "extrinsics" in d:
        upd["extrinsics"] = d["extrinsics"]
    write_keys(a.config, upd)
    out = os.path.join(ROOT, "logs", "camera_calibration.png")
    vis = img.copy()
    for m in board["markers"]:
        c = A.marker_corners(m)
        cv2.polylines(vis, [model.project(c).astype(np.int32)], True, (0, 255, 0), 2)
    for x in np.arange(0.0, 0.36, 0.05):      # 5 cm grid on the table, robot frame
        for y in np.arange(-0.30, 0.31, 0.05):
            u, v = model.project(np.array([[x, y]]))[0]
            if 0 <= u < size[0] and 0 <= v < size[1]:
                cv2.circle(vis, (int(u), int(v)), 3, (255, 0, 255), -1)
    cv2.imwrite(out, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    print(f"updated {a.config} (calibrated: true); overlay with a 5 cm robot-frame grid: {out}")
    print(f"table resolution ~{model.mm_per_px():.2f} mm/px at (0.20, 0.00)")


def cmd_check(a, cfg):
    board = _board(a, cfg)
    model = G.CameraModel.from_dict(cfg)
    if not model.calibrated:
        sys.exit("not calibrated yet")
    img = grab(cfg, a.image, a.source)
    xy, uv, seen, missing = A.correspondences(img, board)
    if not seen:
        sys.exit("no markers seen")
    err = 1000 * np.linalg.norm(model.unproject(uv) - xy, axis=1)
    print(f"markers {seen}: table error mean {err.mean():.1f} mm, max {err.max():.1f} mm "
          f"({'OK' if err.max() < 5 else 'RECALIBRATE: camera or sheet moved?'})")


ap = argparse.ArgumentParser()
ap.add_argument("--config", default=CAM_YAML)
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("capture")
p.add_argument("--out", required=True)
p.add_argument("--count", type=int, default=20)
p.add_argument("--interval", type=float, default=2.0)
p.add_argument("--source", default=None)
p = sub.add_parser("intrinsics")
p.add_argument("--images", required=True)
p.add_argument("--pattern", type=int, nargs=2, default=[9, 6], help="INNER corners (cols rows)")
p.add_argument("--square", type=float, default=0.025, help="square size (m), measure the print")
for name in ("extrinsics", "check"):
    p = sub.add_parser(name)
    p.add_argument("--image", default=None, help="use a saved image instead of the live camera")
    p.add_argument("--source", default=None, help="camera override (index / path)")
    p.add_argument("--board", default=None)
a = ap.parse_args()
cfg = load_cfg(a.config)
{"capture": cmd_capture, "intrinsics": cmd_intrinsics, "extrinsics": cmd_extrinsics, "check": cmd_check}[a.cmd](a, cfg)
