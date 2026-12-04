"""Episode loops shared by scripts/collect_demos.py and scripts/evaluate.py. No Isaac imports: they run against any
object with the Sim interface below (sim_env.OpenArmSim in Isaac Sim, tests/fake_sim.FakeSim on the CPU).

Sim interface:
  reset(task)            build/reset the scene for this task, arms at C.rest(E.G_OPEN), settle
  observe() -> {"head","wrist_left","wrist_right": uint8 HxWx3, "state": float[16]}
  control_step(a16)      hold one 1/30 s control period with this 16-D target (None = keep the last target)
  success(task) -> bool  task success from the true object pose
"""
import json
import os
import time

import numpy as np

from openarm_bimanual import contract as C
from openarm_bimanual import expert as E
from openarm_bimanual import tasks as T
from openarm_bimanual import vla_io as V

SETTLE_S = 1.0


def sample_task(kind, seed, colors=T.SEEN_COLORS):
    """Deterministic: the same (kind, seed) always gives the same layout, colour and expert randomness."""
    return T.sample(kind, np.random.default_rng(seed), colors)


def collect_episode(sim, kind, seed, planner=E.plan):
    """Run the scripted expert once. -> (episode dict or None, why). None if planning failed or the task failed."""
    task = sample_task(kind, seed)
    sim.reset(task)
    obs = sim.observe()
    plan = planner(task, q_start=np.asarray(obs["state"], float), rng=np.random.default_rng(seed + 10_000_019))
    if not plan.ok or not plan.actions:
        return None, f"plan failed: {plan.why}"
    ep = {"images": {k: [] for k in C.CAMERA_KEYS}, "state": [], "action": [], "phase": list(plan.phases),
          "task": task.instruction(), "kind": kind, "color": task.color, "seed": seed}
    for a in plan.actions:
        o = sim.observe()
        for k in C.CAMERA_KEYS:
            ep["images"][k].append(o[k])
        ep["state"].append(np.asarray(o["state"], np.float32))
        ep["action"].append(a)
        sim.control_step(a)
    for _ in range(int(SETTLE_S * C.FPS)):
        sim.control_step(plan.actions[-1])
    return (ep, "ok") if sim.success(task) else (None, "task failed in sim")


def collect(sim, out, kind, episodes, seed0=0, max_tries=None, log=print, planner=E.plan):
    """Resumable: attempt seed s = seed0, seed0+1, ... skipping seeds already saved or recorded as failed, until
    `episodes` successes exist in `out` (counting earlier runs). Training seeds must stay < 1000."""
    if seed0 >= V.TRAIN_SEED_MAX:
        raise ValueError("seeds >= 1000 are reserved for evaluation")
    os.makedirs(out, exist_ok=True)
    ok, failed = V.scan_done(out, kind)
    tried, t0 = 0, time.time()
    seed = seed0
    while len(ok) < episodes and (max_tries is None or tried < max_tries):
        if seed >= V.TRAIN_SEED_MAX:
            raise RuntimeError(f"ran out of training seeds with {len(ok)}/{episodes} episodes")
        if seed not in ok and seed not in failed:
            tried += 1
            ep, why = collect_episode(sim, kind, seed, planner)
            if ep is not None:
                V.save_episode(V.episode_path(out, kind, seed), ep)
                ok.add(seed)
            else:
                V.mark_failed(out, kind, seed)
                failed.add(seed)
            log(f"[collect] {kind} seed {seed:4d} {'OK  ' if ep is not None else 'FAIL'} ({why}) saved {len(ok)}/{episodes}"
                f"  {(time.time() - t0) / tried:.1f}s/try")
        seed += 1
    return len(ok), len(failed)


class ExpertPolicy:
    """Scripted baseline with the policy interface evaluate() uses. Plans from the task (privileged), not from images."""

    def __init__(self, planner=E.plan):
        self.planner, self.plan, self.i = planner, None, 0

    def reset(self, task=None, state=None, seed=0):
        p = self.planner(task, q_start=np.asarray(state, float), rng=np.random.default_rng(seed + 10_000_019))
        self.plan, self.i = p, 0
        return p.ok

    def act(self, obs, task_text):
        if self.plan is None or self.i >= len(self.plan.actions):
            return None
        a = self.plan.actions[self.i]
        self.i += 1
        return a


def eval_episode(sim, kind, seed, policy, colors=T.SEEN_COLORS, max_seconds=30.0, expert=False):
    """-> result dict. policy: ExpertPolicy (expert=True) or PolicyClient/any object with reset() and act(obs, text)."""
    task = sample_task(kind, seed, colors)
    sim.reset(task)
    obs = sim.observe()
    if expert:
        planned = policy.reset(task, obs["state"], seed)
    else:
        policy.reset()
        planned = True
    ms, steps = [], 0
    for _ in range(int(max_seconds * C.FPS)):
        obs = sim.observe()
        if expert:
            a = policy.act(obs, task.instruction())
        else:
            a, t = policy.act(obs, task.instruction())
            if t is not None:
                ms.append(t)
        if a is None:
            break
        sim.control_step(C.clip_action(a))
        steps += 1
    for _ in range(int(SETTLE_S * C.FPS)):
        sim.control_step()
    ok = bool(planned and sim.success(task))
    return {"seed": seed, "kind": kind, "color": task.color, "task": task.instruction(), "success": ok,
            "steps": steps, "planned": bool(planned), "policy_ms": float(np.mean(ms)) if ms else None}


def evaluate(sim, kind, policy, name, episodes=100, first_seed=1000, colors=T.SEEN_COLORS, split="seen",
             max_seconds=30.0, expert=False, out_dir=None, log=print):
    """Seeds first_seed.. (>= 1000), one task per seed. Writes <out_dir>/eval_<name>.json when out_dir is given."""
    if first_seed < V.TRAIN_SEED_MAX:
        raise ValueError("evaluation seeds start at 1000 (training seeds are < 1000)")
    rows = []
    for k in range(episodes):
        r = eval_episode(sim, kind, first_seed + k, policy, colors, max_seconds, expert)
        rows.append(r)
        n_ok = sum(x["success"] for x in rows)
        log(f"[eval] {name} {kind} seed {r['seed']} {r['color']:6s} {'SUCCESS' if r['success'] else 'fail   '} "
            f"running {n_ok}/{len(rows)} = {n_ok / len(rows):.0%}")
    n_ok = sum(x["success"] for x in rows)
    lo, hi = V.wilson(n_ok, len(rows))
    summary = {"name": name, "kind": kind, "split": split, "colors": list(colors), "episodes": len(rows),
               "successes": n_ok, "success_rate": n_ok / max(len(rows), 1), "ci95": [lo, hi],
               "time": time.strftime("%Y-%m-%d %H:%M"), "episodes_detail": rows}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"eval_{name}.json"), "w") as f:
            json.dump(summary, f, indent=1)
    log(f"[eval] FINAL {name} {kind} {split}: {n_ok}/{len(rows)} = {summary['success_rate']:.0%} (95% CI {lo:.0%}-{hi:.0%})")
    return summary
