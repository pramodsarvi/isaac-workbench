"""Reward kernels, command sampler, obs layout, curriculum tracker (torch, CPU). Skipped when torch is missing."""
import math, os, sys
import pytest
torch = pytest.importorskip("torch")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "..", "common")]
from go2_locomotion import task as T

C = T.TaskCfg()
close = lambda a, b, tol=1e-6: abs(float(a) - float(b)) < tol


def test_timing_and_obs_dim():
    assert close(C.dt, 0.02) and T.OBS_DIM == 48
    o = T.build_obs(*(torch.zeros(5, n) for _, n in T.OBS_LAYOUT))
    assert o.shape == (5, 48)


def test_tracking_kernels():
    cmd = torch.tensor([[0.5, 0.0, 1.0]])
    assert close(T.track_lin_vel_xy_exp(cmd, torch.tensor([[0.5, 0.0, 9.0]]), 0.25), 1.0)      # z ignored
    assert close(T.track_lin_vel_xy_exp(cmd, torch.tensor([[0.0, 0.5, 0.0]]), 0.25), math.exp(-0.5 / 0.25))
    assert close(T.track_ang_vel_z_exp(cmd, torch.tensor([[3.0, 3.0, 0.5]]), 0.25), math.exp(-0.25 / 0.25))
    # monotone: larger error -> smaller reward
    errs = torch.linspace(0, 2, 20)[:, None]
    r = T.track_lin_vel_xy_exp(torch.zeros(20, 3), torch.cat([errs, torch.zeros(20, 2)], -1), 0.25)
    assert (r[1:] < r[:-1]).all() and close(r[0], 1.0)


def test_penalties():
    assert close(T.lin_vel_z_l2(torch.tensor([[1.0, 2.0, 0.5]])), 0.25)
    assert close(T.ang_vel_xy_l2(torch.tensor([[1.0, 2.0, 5.0]])), 5.0)
    assert close(T.flat_orientation_l2(torch.tensor([[0.0, 0.0, -1.0]])), 0.0)
    assert close(T.flat_orientation_l2(torch.tensor([[0.6, 0.0, -0.8]])), 0.36)
    assert close(T.action_rate_l2(torch.tensor([[1.0, 2.0]]), torch.tensor([[0.0, 0.0]])), 5.0)
    assert close(T.joint_torques_l2(torch.full((1, 12), 2.0)), 48.0)


def test_feet_air_time():
    air = torch.tensor([[0.7, 0.3, 0.0, 0.0]]); first = torch.tensor([[True, True, False, False]])
    moving, still = torch.tensor([[1.0, 0, 0]]), torch.zeros(1, 3)
    assert close(T.feet_air_time(air, first, moving, 0.5), 0.2 - 0.2)              # +0.2 and -0.2
    assert close(T.feet_air_time(torch.tensor([[0.8, 0, 0, 0]]), first, moving, 0.5), 0.3 - 0.5)
    assert close(T.feet_air_time(air, first, still, 0.5), 0.0)                     # gated off when standing
    assert close(T.feet_air_time(air, torch.zeros(1, 4, dtype=torch.bool), moving, 0.5), 0.0)  # no touchdown


def test_contacts():
    h = torch.zeros(2, 3, 4, 3)                    # [N, H, B, 3]
    h[0, 1, 2, 2] = 5.0; h[1, 0, 0, 0] = 0.5
    assert T.undesired_contacts(h, 1.0).tolist() == [1.0, 0.0]
    assert T.illegal_contact(h, 1.0).tolist() == [True, False]


def test_tilt():
    g = torch.tensor([[0.0, 0.0, -1.0], [math.sin(1.2), 0, -math.cos(1.2)]])       # 0 and 68.8 deg
    assert T.tilted(g, 60.0).tolist() == [False, True]


def test_total_reward_and_disabled_contact_terms():
    n = 4; z = torch.zeros(n, 3); cmd = torch.zeros(n, 3)
    terms = T.reward_terms(C, cmd, z, z, torch.tensor([[0, 0, -1.0]] * n), torch.zeros(n, 12), torch.zeros(n, 12),
                           torch.zeros(n, 12), torch.zeros(n, 12))
    assert set(terms) == set(T.TERMS) and terms["air_time"][0] == 0 and terms["undesired"][0] == 0
    r = T.total_reward(terms, C.dt)
    assert torch.allclose(r, torch.full((n,), (C.w_track_lin + C.w_track_ang) * C.dt))   # perfect standing


def test_command_sampler_ranges():
    torch.manual_seed(0)
    cm = T.Commands(C, 20000)
    cm.reset(torch.arange(20000)); c = cm.cmd
    assert (c[:, 0] >= C.lin_x[0]).all() and (c[:, 0] <= C.lin_x[1]).all()
    assert (c[:, 1] >= C.lin_y[0]).all() and (c[:, 1] <= C.lin_y[1]).all()
    assert (c[:, 2] >= C.ang_z[0]).all() and (c[:, 2] <= C.ang_z[1]).all()
    standing = (c == 0).all(-1).float().mean().item()
    assert abs(standing - C.rel_standing) < 0.02, standing
    xy = c[:, :2].norm(dim=-1)
    assert ((xy == 0) | (xy >= C.small_cmd_zero)).all()                           # no tiny shuffling commands
    assert c[:, 0].min() < -0.9 and c[:, 0].max() > 0.9                           # spans the range


def test_command_resample_timer():
    cm = T.Commands(C, 3); cm.reset(torch.arange(3)); before = cm.cmd.clone()
    cm.timer[1] = C.resample_s - 0.01
    due = cm.step(0.02)
    assert due.tolist() == [1] and torch.equal(cm.cmd[0], before[0]) and cm.timer[1] == 0


def test_path_tracker_feeds_locorl_curriculum():
    from locorl.terrain import curriculum_moves_path
    pt = T.PathTracker(3)
    cmd = torch.tensor([[1.0, 0, 0], [1.0, 0, 0], [0.0, 0, 0]])
    v = torch.tensor([[0.9, 0.0], [0.1, 0.0], [0.0, 0.0]])
    for _ in range(1000): pt.step(v, cmd, 0.02)                                  # 20 s
    ids = torch.arange(3)
    assert torch.allclose(pt.mean_cmd_speed(ids), torch.tensor([1.0, 1.0, 0.0]), atol=1e-4)
    up, down = curriculum_moves_path(pt.walked, pt.mean_cmd_speed(ids), pt.elapsed, torch.ones(3, dtype=torch.bool),
                                     torch.zeros(3, dtype=torch.bool))
    assert up.tolist() == [True, False, True] and down.tolist() == [False, True, False]
