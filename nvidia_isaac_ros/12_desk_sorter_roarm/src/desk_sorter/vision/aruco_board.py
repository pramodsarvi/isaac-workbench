"""Printable ArUco sheet for table calibration, its board definition, and marker detection -> correspondences.

Sheet frame (metres): origin at the printed crosshair, u to the right of the printed page, v towards the page's top.
You lay the sheet flat on the table with the crosshair at `origin` (robot frame) and the page's top pointing along
`yaw` (radians from the robot's +x; default 0 = page top pointing away from the robot). Then

    robot_xy = origin + u * right + v * up,   up = (cos yaw, sin yaw),  right = (sin yaw, -cos yaw)

Each marker's 4 corners (OpenCV order: top-left, top-right, bottom-right, bottom-left of the printed marker) are thus
known in the robot frame. Markers can also be printed singly and taped at measured spots: list them in the board
yaml with their centre and the yaw of their top edge.
"""
import numpy as np
import yaml

DICT = "DICT_4X4_50"


def _cv2():
    import cv2

    return cv2


def dictionary(name=DICT):
    cv2 = _cv2()
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def default_layout(paper=(0.297, 0.210), marker=0.05, ids=(0, 1, 2, 3, 4, 5)):
    """6 markers in a 3 x 2 grid on landscape A4, sheet coordinates of their centres (metres). Leaves >= 10 mm of
    blank quiet zone around every marker (labels and the scale bar stay outside it)."""
    us = [-0.10, 0.0, 0.10]
    vs = [0.05, -0.05]
    out, k = [], 0
    for v in vs:
        for u in us:
            out.append({"id": int(ids[k]), "uv": [round(float(u), 4), round(float(v), 4)]})
            k += 1
    return {"paper": list(paper), "marker_size": marker, "markers": out}


def sheet_to_robot(uv, origin, yaw):
    uv = np.asarray(uv, float).reshape(-1, 2)
    up = np.array([np.cos(yaw), np.sin(yaw)])
    right = np.array([np.sin(yaw), -np.cos(yaw)])
    return np.asarray(origin, float) + uv[:, :1] * right + uv[:, 1:2] * up


def board_definition(layout, origin=(0.20, -0.03), yaw=0.0, dict_name=DICT):
    """-> dict for config/aruco_board.yaml: every marker with its centre, yaw and 4 corners in the robot frame."""
    s = float(layout["marker_size"])
    corners_uv = np.array([[-s / 2, s / 2], [s / 2, s / 2], [s / 2, -s / 2], [-s / 2, -s / 2]])  # TL TR BR BL
    markers = []
    for m in layout["markers"]:
        c = np.asarray(m["uv"], float)
        xy = sheet_to_robot(corners_uv + c, origin, yaw)
        markers.append({"id": int(m["id"]), "center": np.round(sheet_to_robot(c, origin, yaw)[0], 5).tolist(),
                        "yaw": float(yaw), "size": s, "corners": np.round(xy, 5).tolist()})
    return {"dictionary": dict_name, "origin": [float(v) for v in origin], "yaw": float(yaw),
            "paper": layout.get("paper"), "markers": markers}


def marker_corners(m):
    """Robot-frame corners (4,2) of a board marker entry (from 'corners', or from centre + yaw + size)."""
    if m.get("corners"):
        return np.asarray(m["corners"], float)
    s = float(m["size"])
    return sheet_to_robot(np.array([[-s / 2, s / 2], [s / 2, s / 2], [s / 2, -s / 2], [-s / 2, -s / 2]]),
                          m["center"], float(m.get("yaw", 0.0)))


def load_board(path):
    with open(path) as f:
        return yaml.safe_load(f)


def save_board(board, path):
    with open(path, "w") as f:
        f.write("# ArUco board in the ROBOT BASE FRAME (metres). Written by tools/make_aruco_sheet.py.\n"
                "# Place the printed sheet with its crosshair at `origin`, page top along `yaw` (rad from +x).\n")
        yaml.safe_dump(board, f, sort_keys=False, default_flow_style=None)


def render_sheet(layout, dpi=300, dict_name=DICT, origin=None, yaw=0.0):
    """-> (grey uint8 image of the whole page, metres-per-pixel). Draws markers, ids, the crosshair, a 100 mm scale
    bar and (if origin given) each marker's robot-frame centre. Marker corners land exactly on pixel edges."""
    cv2 = _cv2()
    d = dictionary(dict_name)
    ppm = dpi / 0.0254
    W, H = (int(round(v * ppm)) for v in layout["paper"])
    img = np.full((H, W), 255, np.uint8)

    def px(u, v):
        return int(round(W / 2 + u * ppm)), int(round(H / 2 - v * ppm))

    s = float(layout["marker_size"])
    n = int(round(s * ppm))
    font = cv2.FONT_HERSHEY_SIMPLEX
    for m in layout["markers"]:
        mk = cv2.aruco.generateImageMarker(d, int(m["id"]), n)
        u0, v0 = px(m["uv"][0] - s / 2, m["uv"][1] + s / 2)
        img[v0:v0 + n, u0:u0 + n] = mk
        label = f"id {m['id']}"
        if origin is not None:
            xy = sheet_to_robot(m["uv"], origin, yaw)[0]
            label += f": x={xy[0]:.3f} y={xy[1]:.3f}"
        # label 12 mm beyond the marker's outer edge (above top-row markers, below the others)
        top = m["uv"][1] > 0
        base = px(0, m["uv"][1] + s / 2 + 0.012)[1] if top else px(0, m["uv"][1] - s / 2 - 0.017)[1]
        cv2.putText(img, label, (u0, base), font, 0.0002 * ppm, 0, max(1, int(0.0003 * ppm)))
    c = px(0, 0)
    L = int(0.006 * ppm)
    th = max(1, int(0.0004 * ppm))
    cv2.line(img, (c[0] - L, c[1]), (c[0] + L, c[1]), 0, th)
    cv2.line(img, (c[0], c[1] - L), (c[0], c[1] + L), 0, th)
    # in the blank band between the rows: scale bar (left) and orientation note (right), clear of the markers
    y = px(0, -0.004)[1]
    x0 = px(-0.145, 0)[0]
    cv2.line(img, (x0, y), (x0 + int(round(0.1 * ppm)), y), 0, th)
    cv2.putText(img, "100 mm (print at 100%)", (x0, px(0, 0.002)[1]), font, 0.00016 * ppm, 0,
                max(1, int(0.0003 * ppm)))
    note = f"+ = origin; page top -> yaw {yaw:.2f} rad"
    if origin is not None:
        note = f"+ = x {origin[0]:.3f} y {origin[1]:.3f}; top -> yaw {yaw:.2f}"
    cv2.putText(img, note, (px(0.01, 0)[0], px(0, 0.002)[1]), font, 0.00016 * ppm, 0, max(1, int(0.0003 * ppm)))
    return img, 1.0 / ppm


def sheet_pixel_to_sheet_uv(W, H, m_per_px):
    """3x3 affine: sheet image pixel (col, row, 1) -> sheet (u, v, 1) metres (OpenCV: pixel centres at integers)."""
    return np.array([[m_per_px, 0, (0.5 - W / 2) * m_per_px], [0, -m_per_px, (H / 2 - 0.5) * m_per_px], [0, 0, 1.0]])


def detect_markers(img, dict_name=DICT):
    """-> {id: (4,2) pixel corners TL TR BR BL}."""
    cv2 = _cv2()
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(dictionary(dict_name), params)
    corners, ids, _ = det.detectMarkers(g)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(float) for i, c in zip(ids.ravel(), corners)}


def correspondences(img, board):
    """-> (table_xy (N,2), image_uv (N,2), ids_found, ids_missing) for the board's markers seen in img."""
    found = detect_markers(img, board.get("dictionary", DICT))
    xy, uv, seen = [], [], []
    for m in board["markers"]:
        c = found.get(int(m["id"]))
        if c is None:
            continue
        xy.append(marker_corners(m))
        uv.append(c)
        seen.append(int(m["id"]))
    missing = [int(m["id"]) for m in board["markers"] if int(m["id"]) not in seen]
    if not xy:
        return np.zeros((0, 2)), np.zeros((0, 2)), seen, missing
    return np.concatenate(xy), np.concatenate(uv), seen, missing
