import numpy as np
import pytest
from crazyflie_swarm import params as P
from crazyflie_swarm.controller import CascadedPID
from crazyflie_swarm.dynamics import Quadrotor, State
from crazyflie_swarm.swarm import (Avoidance, assign, assign_greedy, formation, min_pairwise_distance)

MIN_SEP = 0.25
COLLISION = 0.12      # two Crazyflies (92 mm rotor-to-rotor + props ~ 0.13 m wide) touching ~ 0.12 m centre distance


@pytest.mark.parametrize("shape", ["line", "triangle", "circle", "v"])
@pytest.mark.parametrize("n", [3, 4, 5])
def test_formation_spacing(shape, n):
    S = formation(shape, n, spacing=0.5)
    assert S.shape == (n, 3) and min_pairwise_distance(S) >= 0.5 - 1e-9


def test_assignment_optimal_and_greedy_valid():
    rng = np.random.default_rng(0)
    for _ in range(20):
        Pp, S = rng.uniform(-1, 1, (5, 3)), rng.uniform(-1, 1, (5, 3))
        perm = assign(Pp, S)
        assert sorted(perm) == list(range(5))
        cost = lambda pm: ((Pp - S[pm]) ** 2).sum()
        C = ((Pp[:, None] - S[None]) ** 2).sum(-1)
        g = assign_greedy(C)
        assert sorted(g) == list(range(5)) and cost(perm) <= cost(g) + 1e-12


def simulate(starts, goals, T=15.0, dt=0.002, avoid=None):
    quad = Quadrotor(drag=1e-3)
    ctrls = [CascadedPID() for _ in starts]
    S = [State(p=np.array(p, float)) for p in starts]
    avoid = avoid or Avoidance(min_sep=MIN_SEP)
    dmin = np.inf
    for k in range(int(T / dt)):
        pos = np.array([s.p for s in S])
        if k % 5 == 0:                        # swarm layer at 100 Hz, like the firmware's position loop
            vsp = avoid.velocities(pos, goals)
        for i, s in enumerate(S):
            f, _, _ = ctrls[i].update(s.p, s.v, s.q, s.w, dt, vel_sp=vsp[i])
            S[i] = quad.step(s, f, dt)
        dmin = min(dmin, min_pairwise_distance(pos))
    return np.array([s.p for s in S]), dmin


@pytest.mark.parametrize("n,shape", [(3, "triangle"), (4, "circle"), (5, "v"), (5, "line")])
def test_swarm_reaches_formation_without_collision(n, shape):
    rng = np.random.default_rng(n)
    starts = formation("line", n, spacing=0.4, center=(0, 0, 0.6)) + np.c_[rng.uniform(-0.05, 0.05, (n, 2)), np.zeros(n)]
    slots = formation(shape, n, spacing=0.5, center=(1.0, 0.5, 1.0), yaw=0.7)
    goals = slots[assign(starts, slots)]
    final, dmin = simulate(starts, goals)
    assert dmin > COLLISION, dmin
    assert np.all(np.linalg.norm(final - goals, axis=1) < 0.05)


def test_head_on_swap_needs_avoidance():
    """Forced crossing assignment (no Hungarian): avoidance alone must keep them apart."""
    starts = np.array([[-1.0, 0, 1.0], [1.0, 0.0, 1.0], [0, -1.0, 1.0], [0, 1.0, 1.0]])
    goals = starts[[1, 0, 3, 2]]
    final, dmin = simulate(starts, goals, T=20.0)
    assert dmin > COLLISION, dmin
    assert np.all(np.linalg.norm(final - goals, axis=1) < 0.05)
    # and without avoidance they would collide
    _, dmin_off = simulate(starts, goals, T=4.0, avoid=Avoidance(min_sep=MIN_SEP, k_rep=0.0))
    assert dmin_off < COLLISION
