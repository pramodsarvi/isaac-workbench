"""CPU tests of the trick library and the trick task (no Isaac Sim / Isaac Lab). Needs numpy + torch."""
import math, os, re
import numpy as np, pytest
from microduck import tricks
from microduck.model import ACTUATED, HOME

torch = pytest.importorskip("torch")
from microduck import trick_task as tt  # noqa: E402

MJCF = os.path.join(os.path.dirname(__file__), "..", "assets", "mjcf", "robot_walk.xml")


def _mjcf_limits():
    if not os.path.exists(MJCF): pytest.skip("model not fetched (run ./prepare.sh)")
    txt = open(MJCF).read(); lim = {}
    for j in ACTUATED:
        m = re.search(rf'<joint [^>]*name="{j}"[^>]*range="([^"]+)"', txt) or re.search(rf'<joint [^>]*range="([^"]+)"[^>]*name="{j}"', txt)
        lim[j] = tuple(float(x) for x in m.group(1).split())
    return lim


@pytest.mark.parametrize("name", tricks.NAMES)
def test_trick_is_periodic_and_continuous(name):
    period, _ = tricks.TRICKS[name]
    for t in (0.0, 0.37, 1.1):
        a, za = tricks.reference(name, t); b, zb = tricks.reference(name, t + period)
        assert np.allclose(a, b, atol=1e-9) and za == pytest.approx(zb, abs=1e-9)
    q, _ = tricks.table(name, 200)
    step = np.abs(np.diff(np.vstack([q, q[:1]]), axis=0)).max()       # includes the wrap-around
    assert step < 0.08, f"{name}: jump of {step:.3f} rad between 50 Hz-ish samples"


@pytest.mark.parametrize("name", tricks.NAMES)
def test_trick_stays_inside_joint_limits_with_margin(name):
    lim = _mjcf_limits(); q, _ = tricks.table(name, 200)
    for k, j in enumerate(ACTUATED):
        lo, hi = lim[j]; v = HOME[j] + q[:, k]
        assert (v > lo + 0.05).all() and (v < hi - 0.05).all(), f"{name}: {j} leaves [{lo:.2f}, {hi:.2f}]"


def test_squat_is_mirror_symmetric_and_lowers_the_trunk():
    q, dz = tricks.reference("squat", 1.25)                        # deepest point
    i = {j: k for k, j in enumerate(ACTUATED)}
    for part in ("knee", "hip_pitch", "ankle"):
        assert q[i[f"left_{part}"]] == pytest.approx(-q[i[f"right_{part}"]])
    assert q[i["left_knee"]] > 0 and dz < -0.01


def test_show_playlist_covers_known_tricks():
    assert {n for n, _ in tricks.SHOW} <= set(tricks.NAMES)
    assert tricks.show(0.0)[0] == tricks.SHOW[0][0]


def _cmds(n=64, **kw):
    cfg = tt.TrickTaskCfg(**kw); return cfg, tt.TrickCommands(cfg, n, "cpu", seed=0)


def test_commands_shapes_and_obs_dim():
    cfg, c = _cmds()
    q, qd, z = c.reference()
    assert q.shape == (64, len(ACTUATED)) and qd.shape == q.shape and z.shape == (64,)
    assert c.obs(0.02).shape == (64, tt.extra_obs_dim(len(cfg.tricks), len(ACTUATED)))


def test_reference_ramps_in_from_zero_and_matches_library():
    cfg, c = _cmds(n=4)
    c.force("look_around")                                         # t = 0: ramp 0 -> zero offsets
    assert torch.allclose(c.reference()[0], torch.zeros(4, len(ACTUATED)))
    c.t[:] = 3.3                                                   # past the ramp: equals tricks.reference within table error
    ref, _ = tricks.reference("look_around", 3.3)
    assert torch.allclose(c.reference()[0][0], torch.tensor(ref, dtype=torch.float32), atol=2e-3)


def test_reference_velocity_is_finite_difference_of_pose():
    cfg, c = _cmds(n=2); c.force("nod"); c.t[:] = 1.0
    q0, qd, _ = c.reference(); q1, _, _ = c.reference(0.01)
    assert torch.allclose((q1 - q0) / 0.01, qd, atol=0.05)


def test_resampling_switches_tricks_and_restarts_phase():
    cfg, c = _cmds(n=256, resample_s=(0.1, 0.1))
    ids0 = c.id.clone(); c.step(0.15)
    assert (c.t <= 0.15 + 1e-6).all() and (c.id != ids0).any()
    counts = torch.bincount(c.id, minlength=c.K).float()
    assert counts[cfg.tricks.index("stand")] > counts.mean()           # stand is sampled with weight 2


def test_rewards_peak_at_perfect_tracking():
    q = torch.randn(8, 14); assert torch.allclose(tt.joint_tracking(q, q, 0.02), torch.ones(8))
    assert (tt.joint_tracking(q, q + 0.3, 0.02) < 0.05).all()
    z = torch.full((8,), 0.1); assert torch.allclose(tt.height_tracking(z, z, 1e-4), torch.ones(8))
    assert torch.allclose(tt.feet_planted(torch.ones(8, 2, dtype=torch.bool)), torch.ones(8))
    v0 = torch.zeros(8, 3); assert torch.allclose(tt.stay_put(v0, v0, 0.01), torch.ones(8))
    slip = tt.foot_slip(torch.ones(8, 2, dtype=torch.bool), torch.ones(8, 2, 2))
    assert (slip > 0).all() and tt.TrickTaskCfg().w_slip < 0           # positive magnitude, negative weight
