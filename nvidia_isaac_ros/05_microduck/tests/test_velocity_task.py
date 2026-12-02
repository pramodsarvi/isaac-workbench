"""CPU tests for the ported Microduck velocity task (no Isaac Sim).   python tests/test_velocity_task.py
Each reward is checked against a value computed by hand from the upstream (mjlab 1.3.0 / microduck_rl) definition."""
import math, os, sys, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from microduck import velocity_task as vt
from microduck.model import LEG, HEAD, ACTUATED
torch.manual_seed(0)
close = lambda a, b, tol=1e-5: torch.allclose(torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(b, dtype=torch.float32), atol=tol)
cfg = vt.VelTaskCfg()

# timing / dims
assert abs(cfg.dt - 0.02) < 1e-12 and vt.actor_obs_dim(14) == 61 and vt.critic_obs_dim(14) == 76

# curriculum stages
assert vt.stage_value(cfg.action_rate_stages, 0) == -0.1 and vt.stage_value(cfg.action_rate_stages, 1499) == -0.8
assert vt.stage_value(cfg.action_rate_stages, 10_000) == -1.0 and vt.stage_value(cfg.head_bias_stages, 599) == 0.0

# tracking: z velocity counts as linear error, xy angular velocity counts as angular error
cmd = torch.tensor([[0.3, 0.0, 0.5]])
assert close(vt.track_linear_velocity(cmd, torch.tensor([[0.2, 0.1, 0.1]]), 0.1), math.exp(-(0.01 + 0.01 + 0.01) / 0.1))
assert close(vt.track_angular_velocity(cmd, torch.tensor([[0.1, 0.2, 0.4]]), 0.5), math.exp(-(0.01 + 0.01 + 0.04) / 0.5))
assert close(vt.upright(torch.tensor([[0.1, 0.0, -0.99]]), 0.05), math.exp(-0.01 / 0.05))

# posture: standing std when total command below threshold
std_s = vt.joint_std_vector(LEG, cfg.std_standing); std_w = vt.joint_std_vector(LEG, cfg.std_walking)
assert std_s[LEG.index("left_hip_roll")] == 0.05 and std_w[LEG.index("right_knee")] == 0.4
q = torch.full((2, 10), 0.1)
r = vt.variable_posture(q, std_s, std_w, torch.tensor([0.0, 1.0]), 0.01)
assert close(r[0], math.exp(-((0.1 / std_s) ** 2).mean().item())) and close(r[1], math.exp(-((0.1 / std_w) ** 2).mean().item()))

# limits, action rate
assert close(vt.joint_pos_limits(torch.tensor([[1.0, -1.0, 0.0]]), torch.tensor([-0.5] * 3), torch.tensor([0.5] * 3)), 1.0)
assert close(vt.action_rate_l2(torch.tensor([[1.0, 2.0]]), torch.tensor([[0.0, 0.0]])), 5.0)

# air time counts feet inside the window, gated by command
air = torch.tensor([[0.2, 0.05], [0.2, 0.2]])
assert vt.feet_air_time(air, torch.tensor([1.0, 0.0]), 0.125, 0.3, 0.01).tolist() == [1.0, 0.0]

# clearance: |h - target| * |v_xy|, summed over feet
assert close(vt.feet_clearance(torch.tensor([[0.01, 0.02]]), torch.tensor([[[3.0, 4.0], [1.0, 0.0]]]), torch.tensor([1.0]), 0.02, 0.01), 0.05)

# swing height: peak tracked in the air, scored at touchdown, then reset
sw = vt.FeetSwingHeight(1, 2, "cpu"); tot = torch.tensor([1.0])
c0 = sw(torch.tensor([[0.03, 0.0]]), torch.tensor([[False, True]]), torch.tensor([[False, False]]), tot, 0.02, 0.01)
c1 = sw(torch.tensor([[0.01, 0.0]]), torch.tensor([[True, True]]), torch.tensor([[True, False]]), tot, 0.02, 0.01)
assert close(c0, 0.0) and close(c1, (0.03 / 0.02 - 1) ** 2) and sw.peak[0, 0] == 0

# slip only counts feet in contact
assert close(vt.feet_slip(torch.tensor([[True, False]]), torch.tensor([[[0.1, 0.0], [5.0, 0.0]]]), torch.tensor([1.0]), 0.01), 0.01)

# head tracking: per-joint Gaussian mean; bias: EMA of the error -> DC part only
assert close(vt.head_pose_tracking(torch.zeros(1, 4), torch.tensor([[0.5, 0, 0, 0]]), 0.5), (math.exp(-1) + 3) / 4)
hb = vt.HeadPoseBias(1, "cpu", 0.02, 1.0)
for k in range(2000):     # pure oscillation (+-0.2) around the command -> EMA ~ 0; constant 0.1 droop -> ~0.1
    osc = hb(torch.tensor([[0.2 * (-1) ** k, 0, 0, 0]]), torch.zeros(1, 4))
assert osc.item() < 0.01, osc
hb2 = vt.HeadPoseBias(1, "cpu", 0.02, 1.0)
for _ in range(500): droop = hb2(torch.tensor([[-0.1, 0, 0, 0]]), torch.zeros(1, 4))
assert abs(droop.item() - 0.025) < 1e-3, droop     # |EMA| = 0.1 on one of 4 joints -> mean 0.025

# commands: fractions, turn-in-place magnitudes, forward envs, standing zeroes the effective command
n = 20000; C = vt.Commands(cfg, n, "cpu"); C.rel_standing = 0.25; C.reset(torch.arange(n))
turn = (C.twist[:, :2].abs().sum(-1) == 0) & (C.twist[:, 2].abs() >= 0.4)
assert 0.13 < turn.float().mean() < 0.17, turn.float().mean()
assert not (C.standing & turn).any(), "turn-in-place envs must not be standing"
fwd = (C.twist[:, 0] >= 0.3) & (C.twist[:, 1] == 0) & (C.twist[:, 2] == 0)
assert fwd.float().mean() > 0.12
assert (C.effective_twist[C.standing] == 0).all() and 0.19 < C.standing.float().mean() < 0.23
assert (C.twist[:, 0].abs() <= 0.4).all() and (C.twist[:, 1].abs() <= 0.3).all() and (C.twist[:, 2].abs() <= 1.0).all()
C.apply_curriculum(2000); assert C.rel_standing == 0.25 and C.head_ranges[2] == 1.40
C.resample_head(torch.arange(n)); assert (C.head[:, 2].abs() <= 1.40).all() and C.head[:, 2].abs().max() > 1.3
t0 = C.t_twist.clone(); C.step(10.0); assert (C.t_twist > 0).all()     # every timer expired and was re-drawn

# observations: dims, misalignment is a rotation, lag and bias only when enabled
ob = vt.ActorObs(cfg, 4, 14, "cpu"); ob.startup()
assert torch.allclose(ob.R @ ob.R.transpose(1, 2), torch.eye(3).expand(4, 3, 3), atol=1e-5)
ang = torch.acos(((ob.R.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1, 1)); assert (ang <= math.radians(6.0) + 1e-4).all()
args = (torch.zeros(4, 3), torch.tensor([[0, 0, -1.0]] * 4), torch.zeros(4, 14), torch.ones(4, 14), torch.zeros(4, 14),
        torch.zeros(4, 3), torch.zeros(4, 4), torch.zeros(4, 6))
o = ob(*args); assert o.shape == (4, 61)
assert o[:, 20:34].abs().max() < 0.3, "joint_vel must be the 1-step-old (zero) value on the first step"
off = vt.ActorObs(cfg, 4, 14, "cpu", enabled=False); off.startup(); o2 = off(*args)
assert torch.equal(o2[:, 20:34], torch.ones(4, 14)) and torch.equal(o2[:, 3:6], args[1]), "disabled = exact passthrough"
print("VELOCITY TASK TESTS OK")

# contact fallback: air time accumulates while above threshold, first contact fires once on touchdown
cf = vt.ContactFromHeight(1, 2, "cpu")
for h in (0.01, 0.01, 0.01): c, air, first = cf.update(torch.tensor([[h, 0.0]]), 0.02)
assert close(air[0, 0], 0.06) and not first.any() and c[0, 1]
c, air, first = cf.update(torch.tensor([[0.0, 0.0]]), 0.02)
assert first[0, 0] and not first[0, 1] and air[0, 0] == 0

# MJCF site offsets (needs assets/mjcf from scripts/fetch_model.py)
xml = os.path.join(ROOT, "assets/mjcf/robot_walk.xml")
if os.path.exists(xml):
    s = vt.mjcf_site_offsets(xml)
    assert s["left_foot"][0] == "ankle_left" and s["right_foot"][0].startswith("ankle"), s
    from microduck.model import FOOT_SITE_OFFSET
    for site, (body, pos, _) in s.items():
        assert all(abs(x - y) < 1e-4 for x, y in zip(pos, FOOT_SITE_OFFSET[body])), (site, pos)
    print("site offsets:", {k: (v[0], [round(x, 4) for x in v[1]]) for k, v in s.items()})
print("CONTACT FALLBACK + SITES OK")
