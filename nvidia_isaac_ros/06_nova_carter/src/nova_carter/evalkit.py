"""Evaluation protocol (README): seeds 1000..1000+N-1, one layout + target colour per seed, success rate with a Wilson
95% interval. Environment-agnostic; scripts/evaluate.py wires it to Isaac Sim, the tests to FakeNavSim."""
import math
import time
from collections import Counter

from nova_carter import contract as C
from nova_carter import rollout as R
from nova_carter import task as T


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes in n episodes."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def random_act(rng):
    """Floor baseline, needs no model: persistent random steering at a random forward speed. Reaching the named
    pillar by chance is the success rate any learned policy has to beat."""
    st = {"w": 0.0}

    def act(obs):
        st["w"] = 0.9 * st["w"] + 0.1 * C.W_MAX * 2.0 * float(rng.standard_normal())
        return C.clip_action((C.V_MAX * float(rng.uniform(0.3, 1.0)), st["w"]))
    return act


def evaluate(env, make_act, first_seed=C.EVAL_SEED_MIN, episodes=100, world=0, phrasing="canonical", name="eval",
             policy="?", log=print):
    """make_act(layout, instruction) -> act(obs) -> (v, w). Returns the summary dict written to logs/eval_<name>.json."""
    rows = []
    for k in range(episodes):
        seed = first_seed + k
        layout = T.sample_layout(C.eval_rng(seed), world)
        task = C.eval_instruction(layout["colour"], phrasing)
        r = R.run_episode(env, layout, make_act(layout, task))
        rows.append({"seed": seed, "colour": layout["colour"], "task": task, "status": r["status"],
                     "success": r["status"] == "success", "steps": r["steps"], "policy_ms": r["act_ms"]})
        n_ok = sum(x["success"] for x in rows)
        log(f"[eval] {name} seed {seed} {layout['colour']:5s} {r['status']:9s} steps {r['steps']:4d}  "
            f"running {n_ok}/{len(rows)} = {n_ok / len(rows):.0%}")
    n_ok = sum(x["success"] for x in rows)
    lo, hi = wilson(n_ok, len(rows))
    return {"name": name, "policy": policy, "world": world, "phrasing": phrasing, "episodes": len(rows),
            "successes": n_ok, "success_rate": n_ok / max(len(rows), 1), "ci95": [lo, hi],
            "outcomes": dict(Counter(x["status"] for x in rows)), "time": time.strftime("%Y-%m-%d %H:%M"),
            "episodes_detail": rows}
