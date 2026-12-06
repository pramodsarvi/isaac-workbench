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


def iter_task(env, act, vlm, request, reset=lambda: None, retries=1, n_execute=C.N_EXECUTE):
    """Generator behind run_task: runs the multi-step task on `env` and yields after every policy chunk so an interactive caller
    can stay responsive. Events: {"event": "plan", "plan": [colour]} | {"event": "chunk", "colour", "attempt"} |
    {"event": "verdict", **log_entry} | {"event": "done", **result}. The scene image for planner/checker is exterior_1.
    Per step the log holds the sim's own status (truth) next to the checker's verdict, so checker accuracy is measurable.
    A step passes only if the VLM checker says yes; then the harness delivers the cube (fake_sim.deliver)."""
    from cosmos3_droid_franka import checker, planner
    steps = planner.plan(vlm, env.observe()["images"]["exterior_1_left"], request)
    yield {"event": "plan", "plan": [c for c, _ in steps]}
    log = []
    for colour, task in steps:
        for attempt in range(retries + 1):
            env.set_target(colour)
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
                yield {"event": "chunk", "colour": colour, "attempt": attempt}
            verdict = checker.verify(vlm, env.observe()["images"]["exterior_1_left"], colour)
            log.append({"colour": colour, "attempt": attempt, "sim": env.status(), "vlm_says_ok": verdict, "queries": queries})
            yield {"event": "verdict", **log[-1]}
            if verdict:
                break
            env.release()                                            # drop the cube where it is, back to a known pose
        if not verdict:
            break
        env.deliver()
    done = [l["colour"] for l in log if l["vlm_says_ok"]]
    yield {"event": "done", "plan": [c for c, _ in steps], "log": log, "delivered": done, "remaining": sorted(env.cubes)}


def run_task(act, vlm, request, seed, reset=lambda: None, retries=1, n_execute=C.N_EXECUTE):
    """Blocking multi-step task in a fresh seeded fake scene (see iter_task)."""
    env = F.FakeFranka().reset(F.sample_layout(seed))
    for ev in iter_task(env, act, vlm, request, reset, retries, n_execute):
        pass
    return {k: v for k, v in ev.items() if k != "event"}
