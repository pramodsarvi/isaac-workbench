"""Safety governor: every VLA command is clamped / zeroed / latched. numpy only."""
import numpy as np
import pytest

from go2_locomotion.vla import contract as C
from go2_locomotion.vla.env import MockGo2Env
from go2_locomotion.vla.safety import Governor, GovernorCfg, HI, LO

DT = 0.1
INFO = {"pos": np.zeros(2), "yaw": 0.0, "tilt_deg": 0.0, "fallen": False}


def settle(g, raw, info=INFO, n=60):
    r = None
    for _ in range(n):
        r = g.apply(raw, info, DT)
    return r


def test_clips_to_vla_limits():
    r = settle(Governor(), [50.0, -50.0, 50.0])
    assert "clip" in r.flags
    assert np.all(r.cmd <= HI + 1e-9) and np.all(r.cmd >= LO - 1e-9)
    assert r.cmd[0] == pytest.approx(C.VLA_LIMITS["vx"][1]) and r.cmd[1] == pytest.approx(C.VLA_LIMITS["vy"][0])


@pytest.mark.parametrize("bad", [[np.nan, 0, 0], [np.inf, 0, 0], [0.1, 0.1], [0.5] * 4, "garbage", [[0.5, 0, 0]], object()])
def test_invalid_commands_become_zero(bad):
    g = Governor()
    settle(g, [0.6, 0, 0], n=30)                                   # moving first
    r = g.apply(bad, INFO, DT)
    assert "invalid" in r.flags
    assert np.all(np.isfinite(r.cmd))
    r = settle(g, bad, n=30)
    assert np.allclose(r.cmd, 0)


def test_no_command_holds_briefly_then_stops():
    g = Governor()
    settle(g, [0.6, 0, 0], n=30)
    r1 = g.apply(None, INFO, DT)
    assert "no_command" in r1.flags and r1.cmd[0] > 0.4 and "stale" not in r1.flags
    r = settle(g, None, n=10)
    assert "stale" in r.flags and np.allclose(r.cmd, 0)


def test_deadband_and_rate_limit():
    g = Governor()
    assert np.allclose(g.apply([0.05, 0.05, 0.0], INFO, DT).cmd, 0)
    g.reset()
    r = g.apply([0.8, 0, 0], INFO, DT)                              # step from rest: accel 1.5 m/s^2 * 0.1 s
    assert r.cmd[0] == pytest.approx(0.15) and "rate" in r.flags
    r = settle(g, [0.8, 0, 0])
    assert r.cmd[0] == pytest.approx(0.8)
    r = g.apply([0, 0, 0], INFO, DT)                                # braking is faster than accelerating
    assert 0.8 - r.cmd[0] == pytest.approx(0.4)


def test_arena_blocks_outward_motion_and_allows_inward():
    lim = C.ARENA_HALF - GovernorCfg().margin
    at_edge = dict(INFO, pos=np.array([lim, 0.0]))
    r = settle(Governor(), [0.8, 0, 0], at_edge)
    assert "arena" in r.flags and abs(r.cmd[0]) < 1e-6
    r = settle(Governor(), [-0.4, 0, 0], at_edge)                   # walking back in is fine
    assert r.cmd[0] == pytest.approx(-0.4)
    beyond = dict(INFO, pos=np.array([lim + 0.3, 0.0]))
    assert abs(settle(Governor(), [0.8, 0, 0], beyond).cmd[0]) < 1e-6
    assert settle(Governor(), [-0.4, 0, 0], beyond).cmd[0] == pytest.approx(-0.4)


def test_arena_uses_world_frame_not_body_frame():
    lim = C.ARENA_HALF - GovernorCfg().margin
    # facing +y (yaw 90 deg) at the +y wall: body +x is world +y (blocked), body +y is world -x (free)
    info = dict(INFO, pos=np.array([0.0, lim]), yaw=np.pi / 2)
    r = settle(Governor(), [0.8, 0.3, 0], info)
    assert abs(r.cmd[0]) < 1e-6 and r.cmd[1] == pytest.approx(0.3)


def test_slows_down_before_the_wall():
    lim = C.ARENA_HALF - GovernorCfg().margin
    r = settle(Governor(), [0.8, 0, 0], dict(INFO, pos=np.array([lim - 0.3, 0.0])))
    assert r.cmd[0] == pytest.approx(0.3, abs=1e-6)                 # room / lookahead_s


@pytest.mark.parametrize("info", [{"tilt_deg": 50.0}, {"fallen": True}, {"estop": True}])
def test_latches_zero_command_until_reset(info):
    g = Governor()
    settle(g, [0.6, 0, 0.3], n=30)
    r = g.apply([0.6, 0, 0], dict(INFO, **info), DT)
    assert r.abort and np.allclose(r.cmd, 0)
    r = g.apply([0.6, 0, 0], INFO, DT)                              # condition gone, still latched
    assert r.abort and np.allclose(r.cmd, 0)
    g.reset()
    assert not g.apply([0.6, 0, 0], INFO, DT).abort


def test_estop_method():
    g = Governor(); g.estop("operator")
    assert g.apply([0.6, 0, 0], INFO, DT).abort


def test_fuzz_output_always_inside_every_limit():
    rng = np.random.default_rng(0)
    g = Governor()
    for _ in range(3000):
        raw = rng.normal(0, 3, 3) * rng.choice([0.0, 1.0, 100.0])
        info = {"pos": rng.uniform(-4, 4, 2), "yaw": rng.uniform(-4, 4), "tilt_deg": 0.0, "fallen": False}
        r = g.apply(raw, info, DT)
        assert np.all(r.cmd <= HI + 1e-9) and np.all(r.cmd >= LO - 1e-9)


class _Spy(MockGo2Env):
    def __init__(self):
        super().__init__()
        self.seen = []

    def step(self, cmd):
        self.seen.append(np.array(cmd)); super().step(cmd)


class _Wild:
    def __init__(self, f): self.f = f
    def reset(self, seed=None): self.rng = np.random.default_rng(seed)
    def act(self, obs, task, env): return self.f(self.rng)


@pytest.mark.parametrize("name,f", [("max_forward", lambda r: np.array([9.0, 9.0, 9.0])), ("nan", lambda r: np.full(3, np.nan)),
                                    ("noise", lambda r: r.normal(0, 5, 3)), ("none", lambda r: None)])
def test_runner_never_applies_an_ungoverned_command(name, f):
    from go2_locomotion.vla.runner import run_episode
    env = _Spy()
    for seed in range(1000, 1004):
        r = run_episode(env, _Wild(f), Governor(), C, seed)
        assert r["reason"] != "out_of_arena", (name, seed)
    S = np.array(env.seen)
    assert len(S) > 100 and np.all(np.isfinite(S)) and np.all(S <= HI + 1e-9) and np.all(S >= LO - 1e-9)


def test_adversarial_policy_cannot_leave_the_arena():
    from go2_locomotion.vla.runner import run_episode
    env = MockGo2Env()
    worst = 0.0
    for seed in range(1000, 1010):
        run_episode(env, _Wild(lambda r: np.array([9.0, 0.0, 0.0])), Governor(), C, seed)
        worst = max(worst, float(np.max(np.abs(env.p))))
    assert worst < C.ARENA_HALF - GovernorCfg().margin + 0.25


def test_fallen_robot_is_commanded_to_stand_and_episode_is_aborted():
    from go2_locomotion.vla.runner import run_episode
    env = MockGo2Env(fall_after=20)
    r = run_episode(env, _Wild(lambda r: np.array([0.8, 0, 0])), Governor(), C, 1000)
    assert r["reason"] in ("fallen", "safety_abort") and not r["success"]


def test_vla_limits_inside_training_range_and_match_task_cfg():
    for k in C.ACTION_KEYS:
        assert C.TRAIN_RANGE[k][0] <= C.VLA_LIMITS[k][0] < 0 < C.VLA_LIMITS[k][1] <= C.TRAIN_RANGE[k][1]
    torch = pytest.importorskip("torch")
    from go2_locomotion.task import TaskCfg
    t = TaskCfg()
    assert (C.TRAIN_RANGE["vx"], C.TRAIN_RANGE["vy"], C.TRAIN_RANGE["wz"]) == (t.lin_x, t.lin_y, t.ang_z)
    assert GovernorCfg().small_cmd_zero == t.small_cmd_zero
