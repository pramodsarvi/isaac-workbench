"""SwarmMission (the numpy part of sim_env) driving the numpy dynamics, as IsaacSwarm.on_physics_step would."""
import numpy as np
import pytest
from crazyflie_swarm.controller import CascadedPID
from crazyflie_swarm.dynamics import Quadrotor, State
from crazyflie_swarm.mixer import motors_from_wrench
from crazyflie_swarm.sim_env import SwarmMission, spawn_grid


@pytest.mark.parametrize("mode,n,T", [("hover", 2, 5.0), ("formation", 4, 16.0)])
def test_mission_runs(mode, n, T):
    dt, quad = 0.002, Quadrotor(drag=1e-3)
    starts = spawn_grid(n); m = SwarmMission(mode, starts, hold=1.0)
    S = [State(p=p.copy()) for p in starts]; C = [CascadedPID() for _ in S]
    dmin, t = np.inf, 0.0
    for _ in range(int(T / dt)):
        pos = np.array([s.p for s in S])
        for i, (kind, val, yaw) in enumerate(m.setpoints(pos, t, dt)):
            kw = dict(target=val) if kind == "pos" else dict(vel_sp=val)
            _, T_, tau = C[i].update(S[i].p, S[i].v, S[i].q, S[i].w, dt, yaw_sp=yaw, **kw)
            S[i] = quad.step(S[i], motors_from_wrench(T_, tau)[0], dt)
        t += dt
        d = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(n) * 1e9; dmin = min(dmin, d.min())
    pos = np.array([s.p for s in S])
    assert dmin > 0.12
    if mode == "hover":
        assert np.allclose(pos, m.hover, atol=0.02)
    else:
        assert m.switches >= 3                           # line -> triangle -> circle at least
