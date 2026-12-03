"""CPU tests for the torch-only parts of domain randomisation and the terrain curriculum (no Isaac Sim).
    python tests/test_dr_terrain.py"""
import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from locorl.randomization import DRRanges, ActionObsDR, noise_vector
from locorl.terrain import curriculum_moves
torch.manual_seed(0)

# noise vector follows the obs layout
nv = noise_vector([("lin_vel", 3), ("cmd", 3), ("q", 2)], {"lin_vel": 0.05, "q": 0.01})
assert torch.allclose(nv, torch.tensor([0.05] * 3 + [0.0] * 3 + [0.01] * 2)), nv

# disabled = exact no-op
r = DRRanges(); off = ActionObsDR(8, 2, torch.zeros(4), r, "cpu", enabled=False)
a = torch.rand(8, 2); off.reset(torch.arange(8))
assert torch.equal(off.action(a), a) and torch.equal(off.noise(torch.ones(8, 4)), torch.ones(8, 4))

# enabled: strength within range, delayed envs act on the previous action, others act now
n = 4000; dr = ActionObsDR(n, 2, torch.tensor([0.0, 0.1]), r, "cpu"); dr.reset(torch.arange(n))
s = dr.strength.squeeze(1); assert s.min() >= 0.85 and s.max() <= 1.15, (s.min(), s.max())
frac = dr.delayed.float().mean().item(); assert 0.45 < frac < 0.55, frac
a1, a2 = torch.ones(n, 2), 2 * torch.ones(n, 2)
o1 = dr.action(a1); o2 = dr.action(a2)
d = dr.delayed.squeeze(1)
assert torch.allclose(o1[d], torch.zeros_like(o1[d])), "delayed env must act on prev (zero) at step 1"
assert torch.allclose(o2[d], a1[d] * dr.strength[d]), "delayed env acts on step-1 action at step 2"
assert torch.allclose(o2[~d], a2[~d] * dr.strength[~d]), "undelayed env acts now"
# reset clears the delay buffer for those envs only
dr.reset(torch.tensor([0])); assert torch.equal(dr.prev[0], torch.zeros(2)) and torch.equal(dr.prev[1], a2[1])
# noise only where std > 0, with the right magnitude
z = dr.noise(torch.zeros(n, 2)); assert z[:, 0].abs().max() == 0 and 0.09 < z[:, 1].std() < 0.11

# curriculum: up when >= half the expected distance, down when < quarter, never for stand-still commands
speed = torch.tensor([0.2, 0.2, 0.2, 0.0, 0.2]); dist = torch.tensor([1.6, 0.5, 0.1, 0.0, 3.0])
up, down = curriculum_moves(dist, speed, episode_s=15.0, tile=4.0)      # expected = min(3.0, 2.0) = 2.0
assert up.tolist() == [True, False, False, False, True] and down.tolist() == [False, False, True, False, False], (up, down)
print("DR/TERRAIN TESTS OK")


def test_curriculum_moves_path():
    import torch
    from locorl.terrain import curriculum_moves_path as f
    path = torch.tensor([3.0, 0.2, 0.0, 3.0, 0.0]); cmd = torch.tensor([0.2, 0.2, 0.0, 0.2, 0.0])
    surv = torch.tensor([1, 1, 1, 0, 0], dtype=torch.bool); fell = torch.tensor([0, 0, 0, 1, 1], dtype=torch.bool)
    up, down = f(path, cmd, 20.0, surv, fell)
    assert up.tolist() == [True, False, True, False, False]       # tracked / too slow / standing and survived / fell / fell
    assert down.tolist() == [False, True, False, True, True]
