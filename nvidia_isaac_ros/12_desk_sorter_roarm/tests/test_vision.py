"""Camera perception on CPU: ArUco calibration round trip, colour detector accuracy on synthetic images, alias
matching, choose() decisions, CameraWorld + MockRobot end to end, verify-after-pick, optional OWLv2 smoke test."""
import os
import time

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
if not hasattr(cv2, "aruco"):
    pytest.skip("opencv-contrib (cv2.aruco) missing: pip install opencv-contrib-python-headless",
                allow_module_level=True)

from desk_sorter.app import tasks as T  # noqa: E402
from desk_sorter.app.executor import Executor  # noqa: E402
from desk_sorter.app.tasks import Cell, PickTask  # noqa: E402
from desk_sorter.app.world import CameraWorld, MockWorld, make_camera_world  # noqa: E402
from desk_sorter.robot import MockRobot, SafeRobot  # noqa: E402
from desk_sorter.vision import aruco_board as A  # noqa: E402
from desk_sorter.vision import detect as D  # noqa: E402
from desk_sorter.vision import synthetic as Syn  # noqa: E402
from desk_sorter.vision.camera import ReplaySource, SimCamera, SyntheticCamera, make_camera  # noqa: E402
from desk_sorter.vision.geometry import CameraModel, fit_from_correspondences  # noqa: E402
from roarm import objects as O  # noqa: E402

CAT, HELD = O.load_catalog()
CELL = Cell.load()
COLORS = {"marker": "black"}
ORIGIN = (0.20, -0.03)

# a top-down-ish camera and an angled one (both see the object area and the bins)
TOP = CameraModel.look_at((0.0, -0.02, 0.62), (0.03, 0.0, 0.0), (960, 960), 70)
ANGLED = CameraModel.look_at((-0.12, -0.30, 0.45), (0.18, 0.0, 0.0), (1280, 720), 70)


def sheet_photo(cam, origin=ORIGIN, yaw=0.0, dpi=150, noise=3.0, seed=0):
    lay = A.default_layout()
    img, mpp = A.render_sheet(lay, dpi=dpi, origin=origin, yaw=yaw)
    S = A.sheet_pixel_to_sheet_uv(img.shape[1], img.shape[0], mpp)
    up, right = np.array([np.cos(yaw), np.sin(yaw)]), np.array([np.sin(yaw), -np.cos(yaw)])
    M = np.array([[right[0], up[0], origin[0]], [right[1], up[1], origin[1]], [0, 0, 1.0]])
    out = cv2.warpPerspective(img, cam.plane_homography(0.0) @ M @ S, cam.image_size, borderValue=175)
    out = np.clip(out + np.random.default_rng(seed).normal(0, noise, out.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2RGB), A.board_definition(lay, origin, yaw)


# ---------------- calibration ----------------
@pytest.mark.parametrize("cam", [TOP, ANGLED], ids=["top", "angled"])
@pytest.mark.parametrize("yaw", [0.0, 0.4])
def test_aruco_homography_round_trip(cam, yaw):
    img, board = sheet_photo(cam, yaw=yaw)
    xy, uv, seen, missing = A.correspondences(img, board)
    assert seen == [0, 1, 2, 3, 4, 5] and not missing
    model, rep = fit_from_correspondences(xy, uv, cam.image_size)
    assert rep["homography_table_err_mm"] < 1.5, rep
    # whole object area + bin centres: pixel -> table -> pixel and table error vs the true camera
    pts = np.array([[x, y] for x in np.linspace(0.1, 0.3, 5) for y in np.linspace(-0.2, 0.2, 5)])
    pts = np.vstack([pts, [b.center for b in CELL.bins.values()]])
    uv_true = cam.project(pts)
    assert np.abs(model.unproject(uv_true) - pts).max() < 0.003       # < 3 mm incl. extrapolation to the bins
    assert np.abs(model.project(model.unproject(uv_true)) - uv_true).max() < 1e-6


def test_full_extrinsics_with_intrinsics_and_height():
    img, board = sheet_photo(ANGLED)
    xy, uv, *_ = A.correspondences(img, board)
    model, rep = fit_from_correspondences(xy, uv, ANGLED.image_size, K=ANGLED.K, dist=np.zeros(5))
    assert model.has_pose and rep["pnp_reproj_px"] < 1.5
    assert np.linalg.norm(model.camera_center() - ANGLED.camera_center()) < 0.01
    p = np.array([[0.22, 0.05, 0.03]])       # 3 cm above the table: full model unprojects at the right height
    uv = ANGLED.project(p)
    assert np.linalg.norm(model.unproject(uv, z=0.03) - p[:, :2]) < 0.003
    hom_only = CameraModel(ANGLED.image_size, H=model.H)
    assert np.linalg.norm(hom_only.unproject(uv) - p[:, :2]) > 0.01   # parallax the homography alone cannot fix


def test_camera_yaml_round_trip_and_distortion(tmp_path):
    m = CameraModel(ANGLED.image_size, K=ANGLED.K, dist=[0.08, -0.05, 0.001, 0.0005, 0.0], R=ANGLED.R, t=ANGLED.t)
    import yaml

    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(m.to_dict()))
    m2 = CameraModel.load(str(p))
    pts = np.array([[0.15, -0.1], [0.25, 0.1], [0.2, 0.0]])
    assert np.abs(m2.unproject(m2.project(pts)) - pts).max() < 1e-4
    assert np.abs(m2.project(pts) - m.project(pts)).max() < 1e-3


def test_make_aruco_sheet_board_coordinates():
    b = A.board_definition(A.default_layout(), (0.2, -0.03), 0.0)
    m = {x["id"]: x for x in b["markers"]}
    assert np.allclose(m[1]["center"], [0.25, -0.03]) and np.allclose(m[3]["center"], [0.15, 0.07])
    c = np.asarray(m[0]["corners"])      # TL TR BR BL: TL is far (+x) and left (+y)
    assert c[0, 0] > c[3, 0] and c[0, 1] > c[1, 1]
    for x in b["markers"]:                # sheet clear of the base (02 BASE_CLEAR 9 cm)
        assert np.hypot(*x["center"]) > 0.12


# ---------------- names, decisions ----------------
def test_alias_matching():
    assert D.resolve_name("Red Blocks", CAT) == "red cube"
    assert D.resolve_name("a yellow banana", CAT) == "banana"
    assert D.resolve_name("the black marker", CAT) == "marker"
    assert D.resolve_name("pen", CAT) == "marker"
    assert D.resolve_name("die", CAT) == "dice"
    assert D.resolve_name("purple cylinder", CAT) == "purple can"
    assert D.resolve_name("stapler", CAT) is None


def _d(name, score, xy, blob):
    return D.Detection(name, score, (0, 0, 1, 1), np.asarray(xy, float), 0.0, "t", blob)


def test_choose_ok_not_found_ambiguous():
    assert D.choose([_d("lemon", 0.9, (0.2, 0), 0)], "lemon")[0] == "ok"
    assert D.choose([_d("lemon", 0.3, (0.2, 0), 0)], "lemon")[0] == "not_found"
    assert D.choose([], "lemon")[0] == "not_found"
    st, c = D.choose([_d("lemon", 0.9, (0.2, 0), 0), _d("lemon", 0.85, (0.15, 0.1), 1)], "lemon")
    assert st == "ambiguous" and len(c) == 2
    assert D.choose([_d("lemon", 0.9, (0.2, 0), 0), _d("lemon", 0.6, (0.15, 0.1), 1)], "lemon")[0] == "ok"
    # a blob that is clearly a banana is not a lemon candidate
    st, c = D.choose([_d("banana", 0.95, (0.2, 0), 0), _d("lemon", 0.55, (0.2, 0), 0)], "lemon")
    assert st == "not_found"


# ---------------- colour detector accuracy ----------------
SCENES = [
    {"red cube": (0.20, 0.08, 0.35), "green can": (0.15, -0.12, 0.0), "banana": (0.24, -0.05, 1.0),
     "marker": (0.15, 0.02, 0.7)},
    {"blue cube": (0.18, -0.06, -0.5), "foam brick": (0.25, 0.10, -0.4), "purple can": (0.13, 0.12, 0.0),
     "lemon": (0.21, -0.17, 0.2), "yellow cube": (0.17, 0.06, 0.1)},
    {"orange ball": (0.22, 0.0, 0.0), "green cube": (0.15, -0.08, 0.2), "strawberry": (0.25, 0.12, 0.9),
     "marker": (0.20, -0.17, -1.2)},
]


def layout(scene):
    return {n: (np.array([x, y, O.rest_z(CAT[n])]), O.yaw_quat(yaw)) for n, (x, y, yaw) in scene.items()}


def yaw_err(est, true, entry):
    f = D.footprint(entry)
    if f["round"]:
        return 0.0
    period = np.pi / 2 if f["square"] else np.pi
    return abs(D._wrap(est - true, period))


@pytest.mark.parametrize("cam", [TOP, ANGLED], ids=["top", "angled"])
@pytest.mark.parametrize("k", range(len(SCENES)))
def test_color_detector_position_and_yaw(cam, k):
    lay = layout(SCENES[k])
    img = Syn.render(cam, lay, CAT, CELL, COLORS, seed=k)
    det = D.ColorDetector(cam, CAT, {"colors": COLORS})
    dets = det.detect(img)
    for n, (p, q) in lay.items():
        st, c = D.choose(dets, n)
        assert st == "ok", (n, st, [d.as_tuple() for d in dets if d.name == n])
        err = np.linalg.norm(c[0].table_xy - p[:2])
        assert err < 0.01, (n, err)
        f = D.footprint(CAT[n])
        if f["L"] / f["W"] > 1.3:                   # elongated: yaw matters for the claw
            assert np.degrees(yaw_err(c[0].yaw, SCENES[k][n][2], CAT[n])) < 10, (n, c[0].yaw)


def test_color_detector_tells_same_colour_objects_apart_and_flags_twins():
    lay = layout({"red cube": (0.2, 0.08, 0.0), "foam brick": (0.18, -0.1, 0.3), "strawberry": (0.25, -0.02, 0.0)})
    img = Syn.render(TOP, lay, CAT, CELL, COLORS)
    dets = D.ColorDetector(TOP, CAT, {"colors": COLORS}).detect(img)
    for n in lay:
        st, c = D.choose(dets, n)
        assert st == "ok" and np.linalg.norm(c[0].table_xy - lay[n][0][:2]) < 0.01, n
    # a second red cube: ambiguous -> ask the user
    two = {"red cube": (np.array([0.2, 0.08, 0.02]), O.yaw_quat(0)),
           "red cube 2": (np.array([0.15, -0.1, 0.02]), O.yaw_quat(0.2))}
    cat2 = {**CAT, "red cube 2": {**CAT["red cube"], "name": "red cube 2"}}
    img3 = Syn.render(TOP, two, cat2, CELL, COLORS)
    st, c = D.choose(D.ColorDetector(TOP, CAT, {"colors": COLORS}).detect(img3), "red cube")
    assert st == "ambiguous"


def test_unknown_colour_object_not_found():
    lay = layout({"golf ball": (0.2, 0.0, 0.0)})      # white: invisible to the colour backend
    img = Syn.render(TOP, lay, CAT, CELL, COLORS)
    assert D.choose(D.ColorDetector(TOP, CAT, {"colors": COLORS}).detect(img), "golf ball")[0] == "not_found"


# ---------------- camera sources ----------------
def test_camera_sources(tmp_path):
    img = Syn.render(TOP, layout(SCENES[0]), CAT, CELL, COLORS)
    for i in range(2):
        cv2.imwrite(str(tmp_path / f"f{i}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    src = make_camera(str(tmp_path))
    assert isinstance(src, ReplaySource) and np.array_equal(src.read(), img) and src.read().shape == img.shape
    assert isinstance(make_camera("synthetic", synthetic_render=lambda: img), SyntheticCamera)
    with pytest.raises(ValueError):
        make_camera("sim")
    m = SimCamera.model()                                  # Isaac scene camera geometry (02 sim_env)
    uv = m.project(np.array([[0.09, 0.05, 0.03]]))[0]
    assert np.allclose(uv, [128, 128], atol=1)             # look-at target in the image centre
    assert SimCamera.main_thread_only


# ---------------- CameraWorld end to end ----------------
LAYOUT = {"red cube": ((0.19, 0.12), O.yaw_quat(0.3)), "banana": ((0.20, -0.05), O.yaw_quat(0.1)),
          "marker": ((0.17, -0.15), O.yaw_quat(-0.5)), "green can": ((0.24, 0.05), O.yaw_quat(0.0))}
CAM_CFG = {"source": "synthetic", "colors": COLORS, "detector": {"backend": "color"},
           "verify": {"bins_visible": True, "frames_per_scan": 1},
           "synthetic_camera": {"eye": (0.0, -0.02, 0.62), "target": (0.03, 0.0, 0.0), "image_size": (960, 960),
                                "hfov_deg": 70}}


def camera_setup(cfg=CAM_CFG, slip=()):
    mock = MockWorld(CAT, CELL, LAYOUT, slip=slip)
    world = make_camera_world(CAT, CELL, cfg, mock_world=mock)
    robot = SafeRobot(MockRobot(), CELL.safety)
    return mock, world, robot, Executor(robot, world, CELL, CAT, pace=False)


def test_camera_world_locate_matches_truth():
    mock, world, _, _ = camera_setup()
    assert sorted(world.visible()) == sorted(LAYOUT)
    for n in LAYOUT:
        p, q = world.locate(n)
        assert np.linalg.norm(p[:2] - mock.pose[n][0][:2]) < 0.01, n
        assert abs(p[2] - O.rest_z(CAT[n])) < 1e-9
    png = world.snapshot_png()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 5000


@pytest.mark.parametrize("obj, b", [("red cube", 1), ("banana", 2), ("marker", 3), ("green can", 2)])
def test_camera_world_pick_verified(obj, b):
    mock, world, robot, ex = camera_setup()
    r = ex.run_task(PickTask(obj, b))
    assert r["outcome"] == T.SUCCESS, r                  # verified by the camera, not "unverified"
    assert mock.where(obj) == b and world.where(obj) == b
    assert obj not in world.visible()
    assert not robot.violations


def test_camera_world_retry_after_slip_then_success():
    mock, world, robot, ex = camera_setup(slip={"banana"})
    r = ex.run_task(PickTask("banana", 2))
    assert r["outcome"] == T.SUCCESS and r["attempts"] == 2, r


def test_camera_world_cant_find_and_ambiguous():
    mock, world, robot, ex = camera_setup()
    r = ex.run_task(PickTask("lemon", 2))
    assert r["outcome"] == T.NOT_FOUND and "can't find the lemon" in r["detail"]
    mock.hidden.add("red cube")
    r = ex.run_task(PickTask("red cube", 2))
    assert r["outcome"] == T.NOT_FOUND
    mock.hidden.discard("red cube")
    # a second red cube on the table -> two candidates within the margin -> ask which one
    cat2 = {**CAT, "red cube 2": {**CAT["red cube"], "name": "red cube 2"}}
    twin = (np.array([0.24, -0.15, 0.0185]), O.yaw_quat(0.0))
    render = world.camera.render
    world.camera.render = lambda: Syn.render(world.model, {**{n: tuple(v) for n, v in mock.pose.items()},
                                                           "red cube 2": twin}, cat2, CELL, COLORS)
    r = ex.run_task(PickTask("red cube", 1))
    assert r["outcome"] == T.NOT_FOUND and "Which one" in r["detail"], r
    world.camera.render = render


def test_verify_after_pick_object_never_left():
    """The grasp silently fails every time: camera still sees it on the table -> retry -> failed (not success)."""
    mock, world, robot, ex = camera_setup()

    def update(q, orig=mock.update):
        mock.slip.add("marker")
        orig(q)
    world.on_update = update
    r = ex.run_task(PickTask("marker", 3))
    assert r["outcome"] == T.FAILED and r["attempts"] == 2 and world.where("marker") == "table"


def test_verify_object_vanished_bins_visible_vs_not():
    """Object disappears (dropped behind the table / still in the claw): bins visible -> failed; bins outside the
    image -> unverified (the operator checks)."""
    for visible, outcome in ((True, T.FAILED), (False, T.UNVERIFIED)):
        cfg = {**CAM_CFG, "verify": {**CAM_CFG["verify"], "bins_visible": visible}}
        mock, world, robot, ex = camera_setup(cfg)

        def update(q, orig=mock.update, mock=mock):
            orig(q)
            if mock.held == "banana":
                mock.hidden.add("banana")         # never seen again
        world.on_update = update
        r = ex.run_task(PickTask("banana", 2))
        assert r["outcome"] == outcome, (visible, r)


def test_wrong_object_detected_by_camera():
    mock, world, robot, ex = camera_setup()
    target = mock.pose["red cube"]
    other = mock.pose["green can"]

    def update(q, orig=mock.update):        # at the first grasp, teleport the green can into bin 3
        orig(q)
        if mock.held == "red cube" and mock.where("green can") == "table":
            other[0][:2] = CELL.bins[3].center
    world.on_update = update
    r = ex.run_task(PickTask("red cube", 1))
    assert r["outcome"] == T.WRONG_OBJECT and "green can" in r["detail"], r
    del target


def test_uncalibrated_camera_yaml_refuses():
    with pytest.raises(SystemExit):
        make_camera_world(CAT, CELL, {"calibrated": False, "source": {"kind": "replay", "path": "/nonexistent"}})


def test_vlm_detector_with_fake_server():
    lay = layout({"lemon": (0.2, 0.0, 0.0), "blue cube": (0.15, 0.1, 0.0)})
    img = Syn.render(TOP, lay, CAT, CELL, COLORS)
    uv = TOP.project(np.array([[0.2, 0.0, 0.026]]))[0]

    def ground(png, instruction):
        assert png[:4] == b"\x89PNG" and "lemon" in instruction
        return {"pick": {"label": "Yellow Lemon", "box": [uv[0] - 50, uv[1] - 50, uv[0] + 50, uv[1] + 50]}}
    det = D.VLMDetector(TOP, CAT, {}, ground=ground)
    st, c = D.choose(det.detect(img, ["lemon"]), "lemon", det.min_score)
    assert st == "ok" and np.linalg.norm(c[0].table_xy - [0.2, 0.0]) < 0.01


# ---------------- OWLv2 (optional extra) ----------------
def test_owlv2_real_inference_cpu():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if os.environ.get("DESK_SORTER_OWLV2", "0") != "1":
        pytest.skip("set DESK_SORTER_OWLV2=1 to download OWLv2 (~620 MB) and run it on the CPU")
    lay = layout({"banana": (0.22, -0.05, 0.6), "blue cube": (0.17, 0.08, 0.2)})
    img = Syn.render(TOP, lay, CAT, CELL, COLORS)
    det = D.OWLv2Detector(TOP, CAT, {})
    det.detect(img, ["banana"])           # load + warm up
    t0 = time.time()
    dets = det.detect(img, ["banana", "blue cube"])
    ms = 1000 * (time.time() - t0)
    print(f"\nOWLv2 CPU latency {ms:.0f} ms for {img.shape[1]}x{img.shape[0]}; "
          f"{[d.as_tuple() for d in dets[:4]]}")
    st, c = D.choose(dets, "blue cube", det.min_score, det.margin)
    assert st in ("ok", "ambiguous") and np.linalg.norm(c[0].table_xy - [0.17, 0.08]) < 0.02
