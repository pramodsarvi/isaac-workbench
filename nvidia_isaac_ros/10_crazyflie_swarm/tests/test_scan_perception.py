"""Synthetic shelf photos -> QR decode -> projected positions -> dedupe -> bays."""
import numpy as np
import pytest
from scan_fixtures import TRUTH, tiny

from crazyflie_swarm.scan import warehouse
from crazyflie_swarm.scan.camera import Camera
from crazyflie_swarm.scan.perception import Aggregator, decode, locate
from crazyflie_swarm.scan.planner import Planner
from crazyflie_swarm.scan.render import render


@pytest.fixture(scope="module")
def wh():
    return warehouse.load(tiny())


def photos(wh, pl):
    m = pl.plan(1)
    return [a for s in m.sorties[0] for a in s.actions if a.kind == "photo"]


def test_camera_project_backproject_roundtrip():
    cam = Camera(640, 480, 60)
    pos, yaw = np.array([1.0, 2.0, 1.0]), 0.7
    p = pos + 0.6 * np.array([np.cos(yaw), np.sin(yaw), 0]) + np.array([0.1 * np.sin(yaw), -0.1 * np.cos(yaw), 0.05])
    uv, z = cam.project(p[None], pos, yaw)
    assert z[0] > 0 and uv[0, 0] > cam.cx and uv[0, 1] < cam.cy      # right of centre, above centre
    n = -np.array([np.cos(yaw), np.sin(yaw), 0])
    assert np.allclose(cam.backproject_plane(uv[0], pos, yaw, p, n), p, atol=1e-9)


def test_decode_and_locate_every_label_in_view(wh):
    """At every planned station: every label wholly in the frame decodes, and LOC labels project into their own bay."""
    pl = Planner(wh)
    rng = np.random.default_rng(1)
    n_vis = 0
    for a in photos(wh, pl):
        f = wh.face(a.face)
        img = render(wh, pl.cam, a.pos, a.yaw, rng=rng)
        got = {t: c for t, c in decode(img)}

        def in_view(l):
            c = np.array([l.center + l.right * dx * l.size / 2 + [0, 0, dy * l.size / 2] for dx in (-1, 1) for dy in (-1, 1)])
            uv, _ = pl.cam.project(c, a.pos, a.yaw)
            return np.all((uv > 5) & (uv < [pl.cam.W - 5, pl.cam.H - 5]))
        visible = [l for l in wh.labels if l.bay.startswith(f.id + ".") and in_view(l)]
        n_vis += len(visible)
        assert {l.payload for l in visible} <= set(got), (a.pos, set(l.payload for l in visible) - set(got))
        for l in visible:
            if l.payload.startswith("LOC:"):
                xyz, fid, bay = locate(wh, pl.cam, got[l.payload], a.pos, a.yaw)
                assert fid == f.id and bay == l.bay and np.linalg.norm(xyz - l.center) < 0.01
    assert n_vis >= 2 * len(wh.labels)


def test_dedupe_with_pose_noise_keeps_identical_stickers_apart(wh):
    """Every code appears in >= 2 photos; photos are decoded with a noisy pose estimate (2 cm, 0.01 rad). Result:
    one code per physical sticker, including two identical 'pallet wrap' stickers 0.22 m apart."""
    pl, rng = Planner(wh), np.random.default_rng(2)
    agg = Aggregator(wh)
    for a in photos(wh, pl):
        img = render(wh, pl.cam, a.pos, a.yaw, rng=rng)
        agg.add_frame(img, pl.cam, a.pos + rng.normal(0, 0.02, 3), a.yaw + rng.normal(0, 0.01))
    counts = {}
    for bay, d in agg.per_bay().items():
        for k, v in d.items():
            counts[k] = counts.get(k, 0) + v
    assert counts == TRUTH
    assert agg.per_bay()["S.back.1.2"] == {"pallet wrap": 2}
    assert sum(c.views >= 2 for c in agg.codes) >= 0.8 * len(agg.codes)   # overlap really produced repeats
    assert len(agg.codes) == len(wh.labels)
    assert agg.location_check() == []
    # without position dedupe (huge tolerance) the two identical stickers would collapse into one
    agg2 = Aggregator(wh, tol=1.0)
    for c in agg.codes:
        from crazyflie_swarm.scan.perception import Obs
        agg2.add(Obs(c.payload, c.xyz, c.face, c.bay, 0))
    assert agg2.per_bay()["S.back.1.2"] == {"pallet wrap": 1}


def test_aideck_needs_close_standoff_or_big_codes():
    """AI-deck (gray 324x244): 12 cm codes at 0.55 m are below the measured px/module limit and do not decode;
    30 cm codes at 0.45 m (the README recommendation) do."""
    cam = Camera(324, 244, 87, gray=True)
    small = warehouse.load(tiny(camera="aideck"))
    big = warehouse.load(tiny(camera="aideck", labels={"qr_size": 0.30, "label_dz": 0.2, "location_labels": False}))
    rng = np.random.default_rng(3)
    f = small.face("S.front")
    img = render(small, cam, f.point(1.2, 0.35, off=0.55), f.yaw, rng=rng)
    assert img.ndim == 2 and img.shape == (244, 324)
    assert not [t for t, _ in decode(img) if t.startswith("SKU:")]
    f = big.face("S.front")
    img = render(big, cam, f.point(1.2, 0.4, off=0.45), f.yaw, rng=rng)
    assert {"SKU:bolts#1", "SKU:bolts#2"} <= {t for t, _ in decode(img)}
