"""Collect demonstrations and evaluate policies. Env protocol (KinSim and lab_env.LabVlaEnv implement it):
reset(scenario), observe() -> {"image": HxWx3 uint8, "state": (12,)}, step(cmd_norm (3,)), get_pose() -> (x,y,yaw), .fell.
Controller protocol: reset(sc, seed), act(obs, scenario, pose) -> normalised cmd (3,)."""
import json
import os
import time
import numpy as np
from . import expert as X
from . import language as L
from .episode import save_episode, score, wilson
from .spec import CMD_HZ

TRAIN_SEED_MAX = 1000          # collection seeds < 1000, evaluation seeds >= 1000 (never overlap)


class ExpertCtrl:
    privileged = True

    def __init__(self, spec, noise=0.0):
        self.spec, self.noise = spec, noise

    def reset(self, sc=None, seed=0):
        self.e = X.Expert(self.spec, sc, self.noise, seed)

    def act(self, obs, sc, pose):
        self.label, ex = self.e.act(pose)
        return ex


class ScriptedBaseline:
    """Rule-parses the instruction and uses true pose: the upper bound a perfect VLA could reach."""
    privileged = True

    def __init__(self, spec):
        self.spec = spec

    def reset(self, sc=None, seed=0):
        pass

    def act(self, obs, sc, pose):
        intent = L.parse(sc.instruction)
        if intent is None:
            return np.zeros(3)
        return self.spec.normalise(X.command(self.spec, intent, pose, sc.balls))


class ZeroBaseline:
    """Always stands still: scores only the 'stop' instructions, i.e. the floor."""
    privileged = False

    def reset(self, sc=None, seed=0):
        pass

    def act(self, obs, sc, pose):
        return np.zeros(3)


def run_episode(env, spec, sc, ctrl, record=False, early_stop=False):
    env.reset(sc)
    ctrl.reset(sc, sc.seed)
    poses, imgs, sts, acts, near, ms = [env.get_pose()], [], [], [], 0, []
    for _ in range(sc.steps):
        obs = env.observe()
        t0 = time.time()
        a = np.clip(np.asarray(ctrl.act(obs, sc, poses[-1]), dtype=np.float64), -1, 1)
        ms.append(1000 * (time.time() - t0))
        if record:
            imgs.append(obs["image"]); sts.append(obs["state"]); acts.append(getattr(ctrl, "label", a))
        env.step(a)
        poses.append(env.get_pose())
        if env.fell:
            break
        if early_stop and sc.intent.kind == "go_to":
            d = np.hypot(*(np.array(sc.balls[sc.intent.colour]) - poses[-1][:2]))
            near = near + 1 if d < spec.goal_radius * 0.7 else 0
            if near >= 2 * CMD_HZ:
                break
    ok, info = score(spec, sc, np.array(poses), env.fell)
    return ok, info, (imgs, sts, acts, np.array(poses)), float(np.mean(ms))


def kind_for(spec, i):
    ks = L.kinds(spec.holonomic)
    return ks[i % len(ks)]


def collect(env, spec, out_dir, episodes, first_seed=0, noise=0.3, split="train", log=print):
    """Kind-balanced scripted demos; only successful episodes are written (rejects counted). Seeds must be < 1000."""
    assert first_seed + episodes <= TRAIN_SEED_MAX, "collection seeds must stay below the evaluation range"
    os.makedirs(out_dir, exist_ok=True)
    kept = rejected = 0
    for i in range(episodes):
        seed = first_seed + i
        sc = X.sample_scenario(seed, spec, split, kind_for(spec, i))
        ok, info, (imgs, sts, acts, poses), _ = run_episode(env, spec, sc, ExpertCtrl(spec, noise=noise),
                                                            record=True, early_stop=True)
        if ok:
            save_episode(os.path.join(out_dir, f"ep_{seed:05d}.npz"), sc, imgs, sts, acts, poses, info)
            kept += 1
        else:
            rejected += 1
        log(f"[collect] seed {seed} {sc.intent.kind:11s} {'kept' if ok else 'REJECT'} ({kept} kept, {rejected} rejected)")
    return {"kept": kept, "rejected": rejected}


def evaluate(env, spec, ctrl, name, episodes=100, first_seed=1000, split="train", out_json=None, log=print):
    """Balanced over instruction kinds. split='heldout' uses phrasings never seen in training."""
    assert first_seed >= TRAIN_SEED_MAX, "evaluation seeds must be >= 1000"
    rows = []
    for i in range(episodes):
        sc = X.sample_scenario(first_seed + i, spec, split, kind_for(spec, i))
        ok, info, _, ms = run_episode(env, spec, sc, ctrl)
        rows.append({"seed": sc.seed, "kind": sc.intent.kind, "instruction": sc.instruction, "success": ok,
                     "policy_ms": ms, **info})
        log(f"[eval] {name} seed {sc.seed} {sc.intent.kind:11s} {'SUCCESS' if ok else 'fail   '} "
            f"running {sum(r['success'] for r in rows)}/{len(rows)}")
    n_ok = sum(r["success"] for r in rows)
    per = {}
    for k in sorted({r["kind"] for r in rows}):
        rr = [r for r in rows if r["kind"] == k]
        s = sum(r["success"] for r in rr)
        per[k] = {"n": len(rr), "successes": s, "rate": s / len(rr), "ci95": list(wilson(s, len(rr)))}
    summary = {"name": name, "robot": spec.name, "split": split, "episodes": len(rows), "successes": n_ok,
               "success_rate": n_ok / max(len(rows), 1), "ci95": list(wilson(n_ok, len(rows))), "per_kind": per,
               "time": time.strftime("%Y-%m-%d %H:%M"), "episodes_detail": rows}
    if out_json:
        os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(summary, f, indent=1)
    lo, hi = summary["ci95"]
    log(f"[eval] FINAL {name} ({split}): {n_ok}/{len(rows)} = {summary['success_rate']:.0%} (95% CI {lo:.0%}-{hi:.0%})")
    return summary
