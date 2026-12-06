"""Closed-loop episode: query for a chunk, execute the first N_EXECUTE actions, repeat. `act(images, state, task) -> chunk`
is an adapter method or http.PolicyClient.act. Also holds the scripted stand-in model used on CPU."""
import numpy as np

from cosmos3_droid_franka import contract as C
from cosmos3_droid_franka import fake_sim as F
from cosmos3_droid_franka import panda


def run_episode(act, seed, reset=lambda: None, n_execute=C.N_EXECUTE):
    layout = F.sample_layout(seed)
    env, task = F.FakeFranka().reset(layout), C.instruction(layout["colour"], layout["template"])
    reset()
    queries = 0
    while env.status() == "running":
        obs = env.observe()
        chunk = act(obs["images"], obs["state"], task)
        queries += 1
        for a in chunk[:n_execute]:
            env.step(a)
            if env.status() != "running":
                break
    return {"status": env.status(), "steps": env.t, "queries": queries, "colour": layout["colour"]}


def scripted_predict(images, state, task):
    """Stand-in for the model: finds the named cube's colour in exterior_1 (top-down), then hover / descend / close / lift with
    IK and joint-space interpolation. Same signature/output as the real predict. A servo, not Cosmos: proves plumbing only."""
    colour = C.parse_colour(task)
    q, g = np.asarray(state[:7], np.float64), float(state[7])
    hold = np.tile(np.append(q, g), (C.CHUNK, 1))
    if colour is None:
        return hold
    img = images["exterior_1_left"].astype(int)
    mask = np.abs(img - np.array(F.RGB[colour])).sum(-1) < 40
    if mask.sum() < 20:
        return hold
    rows, cols = np.nonzero(mask)
    cx, cy = F.from_pixel(rows.mean(), cols.mean())
    tcp = panda.fk(q)[:3, 3]
    near = np.hypot(tcp[0] - cx, tcp[1] - cy) < 0.02
    if g < 0.5:
        if not near:
            goal, grip = np.array([cx, cy, 0.15]), 0.0
        elif tcp[2] > 0.04:
            goal, grip = np.array([cx, cy, 0.025]), 0.0
        else:
            return np.tile(np.append(q, 1.0), (C.CHUNK, 1))           # at the cube: close
    else:
        goal, grip = np.array([tcp[0], tcp[1], 0.25]), 1.0              # holding: lift
    qg, _ = panda.ik(goal, q)
    path = q + (qg - q) * np.clip(np.arange(1, C.CHUNK + 1) / 20, 0, 1)[:, None]
    return np.hstack([path, np.full((C.CHUNK, 1), grip)])
