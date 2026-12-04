"""Printable ArUco calibration sheet (PNG + PDF at true size) and its board definition in the robot frame.

  python tools/make_aruco_sheet.py                         # origin (0.20, -0.03), page top pointing away (+x)
  python tools/make_aruco_sheet.py --origin 0.20 -0.03 --yaw 0.0 --dpi 300 --out config/aruco_sheet

Writes <out>.png, <out>.pdf (needs Pillow; else print the PNG at 300 dpi) and config/aruco_board.yaml.
Print at 100 % / "actual size" (no "fit to page"), MEASURE the 100 mm bar (must be 99-101 mm, else fix the printer
scaling, or pass --scale measured_mm/100 to correct the board file), glue it flat on card. Lay it on the table with
the crosshair at --origin (measured from the centre of the arm's base) and the page top along --yaw.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from desk_sorter.vision import aruco_board as A  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--origin", type=float, nargs=2, default=[0.20, -0.03], help="crosshair position, robot frame (m)")
ap.add_argument("--yaw", type=float, default=0.0, help="page-top direction, rad from robot +x")
ap.add_argument("--marker", type=float, default=0.05, help="marker side (m)")
ap.add_argument("--dpi", type=int, default=300)
ap.add_argument("--scale", type=float, default=1.0, help="measured length of the 100 mm bar / 100 (printer scaling)")
ap.add_argument("--out", default=os.path.join(ROOT, "config", "aruco_sheet"))
ap.add_argument("--board", default=os.path.join(ROOT, "config", "aruco_board.yaml"))
a = ap.parse_args()

layout = A.default_layout(marker=a.marker)
img, mpp = A.render_sheet(layout, dpi=a.dpi, origin=a.origin, yaw=a.yaw)
import cv2  # noqa: E402

cv2.imwrite(a.out + ".png", img)
print(f"wrote {a.out}.png ({img.shape[1]}x{img.shape[0]} px at {a.dpi} dpi)")
try:
    from PIL import Image

    Image.fromarray(img).save(a.out + ".pdf", resolution=float(a.dpi))
    print(f"wrote {a.out}.pdf (A4 landscape, print at 100 %)")
except ImportError:
    print("Pillow missing: no PDF (pip install pillow), print the PNG at", a.dpi, "dpi")
if a.scale != 1.0:   # a mis-scaled print: scale sheet coordinates (marker size and positions) by the measurement
    layout = {**layout, "marker_size": layout["marker_size"] * a.scale,
              "markers": [{**m, "uv": [v * a.scale for v in m["uv"]]} for m in layout["markers"]]}
board = A.board_definition(layout, a.origin, a.yaw)
A.save_board(board, a.board)
print(f"wrote {a.board}")
for m in board["markers"]:
    print(f"  id {m['id']}: centre x={m['center'][0]:.3f} y={m['center'][1]:.3f} m")
