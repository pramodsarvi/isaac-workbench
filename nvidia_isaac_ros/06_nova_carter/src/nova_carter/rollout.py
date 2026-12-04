"""Episode loops shared by collection, evaluation and the demo viewer. Environment-agnostic and CPU-tested with
fake_sim.FakeNavSim; sim_env.NavSim (Isaac Sim) offers the same four methods:

  env.reset(layout)   env.observe() -> {"image": HxWx3 uint8, "state": float32[STATE_DIM], "pose": (x, y, yaw), ...}
  env.step(v, w)      env.status() -> "running" | "success" | "wrong_box" | "collision" | "timeout"
"""
import json
import os
import time

from nova_carter import contract as C
from nova_carter import dataset as D
from nova_carter import expert as E
from nova_carter import task as T


def expert_act(layout):
    return E.Expert(layout).act


def run_episode(env, layout, act, record=False, max_steps=None):
    """Reset the env to `layout`, call act(obs) -> (v, w) each control step until the episode ends.
    record=True also returns the frames (and, on success, a short zero-command tail so a policy learns to stop)."""
    env.reset(layout)
    max_steps = max_steps or int(C.MAX_SECONDS * C.FPS)
    fr = {"image": [], "state": [], "action": []}
    ms, steps = [], 0

    def push(obs, a):
        fr["image"].append(obs["image"]); fr["state"].append(obs["state"]); fr["action"].append(a)

    for steps in range(1, max_steps + 1):
        obs = env.observe()
        t0 = time.perf_counter()
        a = act(obs)
        ms.append(1000 * (time.perf_counter() - t0))
        if record:
            push(obs, a)
        env.step(*a)
        if env.status() != "running":
            break
    status = env.status() if env.status() != "running" else "timeout"
    if record and status == "success":
        for _ in range(C.STOP_TAIL_STEPS):
            push(env.observe(), (0.0, 0.0))
            env.step(0.0, 0.0)
    return {"status": status, "steps": steps, "act_ms": sum(ms) / len(ms), "frames": fr if record else None}


def collect(env, out, episodes, run_seed, world=0, make_act=expert_act, log=print):
    """Record `episodes` successful scripted-expert episodes into `out` (resumable). Attempt k always uses
    train_rng(run_seed, k), so re-running the same command continues exactly where it stopped."""
    os.makedirs(out, exist_ok=True)
    prog = D.read_progress(out)
    tried, ok = prog["tried"], prog["ok"]
    if ok:
        log(f"[collect] resuming {out}: {ok} episodes kept after {tried} attempts")
    t0 = time.time()
    while ok < episodes:
        if tried >= 20 + 4 * episodes and ok < 0.25 * tried:
            raise RuntimeError(f"expert success {ok}/{tried} is below 25%: fix the expert/scene before collecting")
        layout = T.sample_layout(C.train_rng(run_seed, tried), world)
        r = run_episode(env, layout, make_act(layout), record=True)
        if r["status"] == "success":
            task = C.instruction(layout["colour"], layout["template"])
            D.save_episode(os.path.join(out, f"ep_{ok:05d}.npz"), r["frames"],
                           {"task": task, "colour": layout["colour"], "run_seed": run_seed, "attempt": tried,
                            "world": world, "template": layout["template"], "split": "train",
                            "layout": json.dumps(layout)})
            ok += 1
        tried += 1
        D.write_progress(out, tried, ok)
        log(f"[collect] attempt {tried:4d} {layout['colour']:5s} {r['status']:9s} len {r['steps']:4d}  kept {ok}/{episodes}  "
            f"expert success {ok / tried:.0%}  {(time.time() - t0) / max(tried - prog['tried'], 1):.1f}s/attempt")
    return {"kept": ok, "tried": tried}
