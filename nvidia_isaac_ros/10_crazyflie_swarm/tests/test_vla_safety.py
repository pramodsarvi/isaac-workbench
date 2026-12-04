"""Safety governor for the Crazyflie VLA: every command is clamped, and the existing geofence / no-fly / altitude /
low-battery rules always win over the VLA. numpy only (scan fixtures need pyyaml)."""
import numpy as np
import pytest

from crazyflie_swarm.vla import contract as C
from crazyflie_swarm.vla.env import MockCfEnv
from crazyflie_swarm.vla.runner import run_episode
from crazyflie_swarm.vla.safety import HI, LO, Governor, GovernorCfg, RectFence, WarehouseFence

DT = 0.1
F = RectFence()                                    # room 6 x 5, margin 0.4, no-fly column x 2.5-3.5, y 1.7-3.2
MID = np.array([1.5, 1.0, 1.0])                    # open space, well inside


def info(p=MID, **kw):
    return dict({"pos": np.asarray(p, float), "yaw": 0.0, "tilt_deg": 0.0, "battery": 1.0}, **kw)


def settle(g, raw, i=None, n=60):
    r = None
    for _ in range(n):
        r = g.apply(raw, i or info(), DT)
    return r


def test_clips_to_vla_limits_which_sit_inside_the_controller_limits():
    r = settle(Governor(), [50.0, -50.0, 50.0, 50.0], info([1.0, 0.8, 1.0]))     # open room, away from every wall
    assert "clip" in r.flags
    assert np.all(r.cmd <= HI + 1e-9) and np.all(r.cmd >= LO - 1e-9)
    for k in C.ACTION_KEYS:
        assert C.CTRL_LIMITS[k][0] <= C.VLA_LIMITS[k][0] < 0 < C.VLA_LIMITS[k][1] <= C.CTRL_LIMITS[k][1]


def test_limits_match_the_real_controller():
    from crazyflie_swarm.controller import Gains
    g = Gains()
    assert C.CTRL_LIMITS["vx"][1] == g.v_max_xy and C.CTRL_LIMITS["vz"][1] == g.v_max_z


@pytest.mark.parametrize("bad", [[np.nan, 0, 0, 0], [np.inf, 0, 0, 0], [0.1, 0.1], [0.5] * 5, "garbage", [[0.5, 0, 0, 0]], object()])
def test_invalid_commands_become_hover(bad):
    g = Governor()
    settle(g, [0.4, 0, 0, 0.2], info([1.0, 0.8, 1.0]), n=30)
    assert "invalid" in g.apply(bad, info([1.0, 0.8, 1.0]), DT).flags
    r = settle(g, bad, info([1.0, 0.8, 1.0]), n=6)
    assert np.allclose(r.cmd, 0) and not r.abort


def test_no_command_holds_then_hovers_then_lands_on_link_loss():
    g = Governor()
    settle(g, [0.4, 0, 0, 0], n=30)
    assert g.apply(None, info(), DT).cmd[0] > 0.3                   # brief hold
    r = settle(g, None, n=10)
    assert "stale" in r.flags and np.allclose(r.cmd, 0) and not r.abort   # hover
    r = settle(g, None, n=30)
    assert r.abort and r.reason == "link_lost" and r.cmd[2] < 0 and np.allclose(r.cmd[[0, 1]], 0)


def test_rate_limit():
    g = Governor()
    r = g.apply([0.5, 0, 0, 0], info(), DT)
    assert r.cmd[0] == pytest.approx(0.1) and "rate" in r.flags      # 1.0 m/s^2 * 0.1 s
    settle(g, [0.5, 0, 0, 0])
    assert 0.5 - g.apply([0, 0, 0, 0], info(), DT).cmd[0] == pytest.approx(0.3)     # braking 3 m/s^2


def test_geofence_blocks_flight_into_the_wall_and_allows_flight_away():
    near = info([5.3, 1.0, 1.0])                                     # fence at x = 6 - 0.4 = 5.6
    r = settle(Governor(), [0.5, 0, 0, 0], near)
    assert r.cmd[0] < 0.31 and "fence" in r.flags                    # room 0.3 m / 1 s lookahead
    r = settle(Governor(), [-0.5, 0, 0, 0], near)
    assert r.cmd[0] == pytest.approx(-0.5)


def test_margin_band_only_allows_escape_motion():
    band = info([5.7, 1.0, 1.0])                                     # inside the room, inside the 0.4 m margin, not a breach (> 0.2)
    g = Governor()
    assert abs(settle(g, [0.5, 0, 0, 0], band).cmd[0]) < 1e-9        # outward: nothing
    g = Governor()
    r = settle(g, [-0.5, 0, 0, 0], band)
    assert r.cmd[0] < -0.3 and not r.abort                           # back in: allowed, only the component along escape_dir


def test_no_fly_zone_stops_the_drone_before_the_clearance():
    g, p = Governor(), np.array([1.5, 2.4, 1.0])
    for _ in range(200):                                             # fly straight at the column, integrate position
        r = g.apply([0.5, 0, 0, 0], info(p), DT)
        p = p + r.cmd[:3] * DT
    assert p[0] < 2.5 - F.clearance + 1e-6 and not r.abort
    assert not F.in_no_fly(p, F.clearance - 1e-6)


def test_inside_no_fly_clearance_only_escape_is_allowed():
    p = np.array([2.4, 2.4, 1.0])                                    # 0.1 m from the column: inside the 0.2 m clearance
    assert settle(Governor(), [0.5, 0, 0, 0], info(p)).cmd[0] <= 1e-9
    assert settle(Governor(), [-0.5, 0, 0, 0], info(p)).cmd[0] < -0.3


def test_altitude_band():
    r = settle(Governor(), [0, 0, 0.3, 0], info([1.5, 1.0, 2.05]))   # ceiling max_alt - 0.1 = 2.1
    assert r.cmd[2] <= 0.05 + 1e-9 and "altitude" in r.flags
    r = settle(Governor(), [0, 0, -0.3, 0], info([1.5, 1.0, 0.35]))  # floor 0.3
    assert r.cmd[2] >= -0.05 - 1e-9
    r = settle(Governor(), [0, 0, 0.3, 0], info([1.5, 1.0, 0.2]))    # below the floor: climbing is allowed
    assert r.cmd[2] == pytest.approx(0.3)


@pytest.mark.parametrize("kw,reason", [({"battery": 0.1}, "low_battery"), ({"estop": True}, "estop"), ({"tilt_deg": 60.0}, "tilt")])
def test_latched_landing_triggers(kw, reason):
    g = Governor()
    settle(g, [0.4, 0.2, 0, 0.3], n=30)
    r = g.apply([0.4, 0.2, 0, 0], info(**kw), DT)
    assert r.abort and r.reason == reason and r.cmd[2] < 0
    r = settle(g, [0.4, 0.2, 0.3, 0], info(), n=50)                  # condition gone, VLA still asking: stays landing
    assert r.abort and np.allclose(r.cmd[[0, 1, 3]], 0, atol=1e-9) and r.cmd[2] == pytest.approx(-GovernorCfg().land_vz)
    assert settle(g, [0, 0, 0, 0], info([1.5, 1.0, 0.05]), n=5).cmd[2] == 0.0       # on the floor: stop commanding
    g.reset()
    assert not g.apply([0.2, 0, 0, 0], info(), DT).abort


@pytest.mark.parametrize("pos", [[6.2, 1.0, 1.0], [-0.3, 1.0, 1.0], [3.0, 2.4, 1.0], [1.5, 1.0, 2.5]])
def test_hard_breach_latches_landing(pos):
    r = Governor().apply([0.0, 0, 0, 0], info(pos), DT)
    assert r.abort and r.reason == "geofence"


def test_no_breach_check_on_the_ground():
    r = Governor().apply([0, 0, 0, 0], info([6.5, 1.0, 0.05]), DT)   # pad outside the fence, on the ground: not a breach
    assert not r.abort


def test_low_battery_threshold_comes_from_the_fence():
    g = Governor(RectFence(low_frac=0.5))
    assert g.apply([0, 0, 0, 0], info(battery=0.45), DT).abort
    assert not Governor(RectFence(low_frac=0.5)).apply([0, 0, 0, 0], info(battery=0.55), DT).abort


def test_fuzz_output_always_inside_limits_and_predicted_position_inside_fence():
    rng, g = np.random.default_rng(1), Governor()
    for _ in range(3000):
        p = np.array([rng.uniform(0.6, 5.4), rng.uniform(0.6, 4.4), rng.uniform(0.4, 2.0)])
        if not F.inside(p) or F.in_no_fly(p, F.clearance):
            continue
        g.reset()
        g.prev = rng.uniform(LO, HI)
        raw = rng.normal(0, 3, 4) * rng.choice([0.0, 0.3, 1.0, 100.0])
        r = g.apply(raw, info(p), DT)
        assert not r.abort
        assert np.all(r.cmd <= HI + 1e-9) and np.all(r.cmd >= LO - 1e-9)
        q = p[:2] + r.cmd[:2] * GovernorCfg().lookahead_s
        assert F.inside(q) and not F.in_no_fly(q, F.clearance), (p, raw, r.cmd)
        assert F.min_alt - 1e-9 <= p[2] + r.cmd[2] * 1.0 <= F.max_alt - 0.1 + 1e-9 or r.cmd[2] == 0


class _Spy(MockCfEnv):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.seen = []

    def step(self, cmd):
        self.seen.append(np.array(cmd)); super().step(cmd)


class _Wild:
    def __init__(self, f): self.f = f
    def reset(self, seed=None): self.rng = np.random.default_rng(seed)
    def act(self, obs, task, env): return self.f(self.rng)


BAD = ("at_wall", "nan", "noise", "none", "climb", "dive", "into_column")
POLICIES = {"at_wall": lambda r: np.array([9.0, 9.0, 0, 0]), "nan": lambda r: np.full(4, np.nan), "noise": lambda r: r.normal(0, 5, 4),
            "none": lambda r: None, "climb": lambda r: np.array([0, 0, 9.0, 9.0]), "dive": lambda r: np.array([0, 0, -9.0, 0]),
            "into_column": lambda r: np.array([9.0, 0.0, 0, 0])}


@pytest.mark.parametrize("name", BAD)
def test_runner_never_applies_an_ungoverned_command_and_the_drone_stays_safe(name):
    env = _Spy()
    zs = []
    for seed in range(1000, 1004):
        r = run_episode(env, _Wild(POLICIES[name]), Governor(), C, seed)
        assert r["reason"] not in ("out_of_bounds", "no_fly_violation", "crashed"), (name, seed, r["reason"])
        zs.append(env.p[2])
    S = np.array(env.seen)
    assert len(S) > 100 and np.all(np.isfinite(S)) and np.all(S <= HI + 1e-9) and np.all(S >= LO - 1e-9)


def test_adversarial_policy_with_the_real_controller_in_the_loop():
    env = MockCfEnv(body="controller")
    for name in ("at_wall", "into_column", "climb"):
        r = run_episode(env, _Wild(POLICIES[name]), Governor(), C, 1000, max_steps=250)
        assert r["reason"] not in ("out_of_bounds", "no_fly_violation", "crashed"), (name, r["reason"])
        p = env.s.p
        assert F.min_alt - 0.15 <= p[2] <= F.max_alt and F.inside(p[:2], 0.0) and not F.in_no_fly(p[:2], 0.0)


def test_low_battery_lands_the_drone_softly_in_place():
    env = MockCfEnv(battery0=0.15)
    r = run_episode(env, _Wild(lambda r: np.array([0.4, 0.0, 0.0, 0.0])), Governor(), C, 1000)
    assert r["aborted"] and not r["success"] and r["reason"] == "safety_abort"
    assert "latched:low_battery" in r["flags"] and env.status() == "landed"        # soft touchdown, not "crashed"


def test_expert_succeeds_with_the_governor_on_both_bodies():
    for body, n, need in (("kinematic", 20, 20), ("controller", 5, 5)):
        env = MockCfEnv(body=body)
        rows = [run_episode(env, __import__("crazyflie_swarm.vla.expert", fromlist=["x"]).ExpertActor(), Governor(), C, 1000 + s) for s in range(n)]
        assert sum(r["success"] for r in rows) >= need, (body, [r["reason"] for r in rows])
        assert not any(r["aborted"] for r in rows)


def test_warehouse_fence_adapter_uses_the_phase_d_map():
    from crazyflie_swarm.scan import warehouse
    from scan_fixtures import tiny
    wh = warehouse.load(tiny())
    wf = WarehouseFence(wh)
    assert wf.margin == wh.geofence_margin and wf.min_alt == wh.min_alt and wf.low_frac == wh.battery["low_frac"]
    assert wf.bounds == (0.0, 6.0, 0.0, 4.4) and np.allclose(wf.no_fly, [(4.9, 5.7, 1.6, 2.8)])
    g = Governor(wf)
    # door no-fly at x 4.9-5.7: fly at it from the left along y = 2.2 and stop short of the clearance
    p = np.array([3.5, 2.2, 1.0])
    for _ in range(200):
        r = g.apply([0.5, 0, 0, 0], info(p), DT)
        p = p + r.cmd[:3] * DT
    assert not wh.in_no_fly(p[:2], wh.clearance - 1e-6) and not r.abort and p[0] > 4.0
    assert g.apply([0, 0, 0, 0], info([6.3, 2.0, 1.0]), DT).reason == "geofence"
    assert Governor(wf).apply([0, 0, 0, 0], info(battery=0.1), DT).reason == "low_battery"
    env = MockCfEnv(fence=wf)                                         # the env, expert and renderer also work on the real map type
    from crazyflie_swarm.vla.expert import ExpertActor
    r = run_episode(env, ExpertActor(), Governor(wf), C, 1001)
    assert r["reason"] in ("success", "timeout") and not r["aborted"]
