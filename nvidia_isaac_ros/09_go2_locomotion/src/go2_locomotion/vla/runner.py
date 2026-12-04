"""Episode runner, resumable demo collection and evaluation statistics (numpy + PIL only). Identical copy in
10_crazyflie_swarm. The ONLY place a command reaches `env.step` is here, and it always goes through the governor."""
import io
import json
import os
import time

import numpy as np


def wilson(k, n, z=1.96):
    """Wilson score interval for k successes in n trials."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def run_episode(env, actor, gov, contract, seed, max_steps=None, record=False, abort_grace=None):
    """One episode. Returns a result dict (+ "trace" when record). The raw action from `actor` is passed through
    `gov.apply` and only the governed command is applied and recorded."""
    max_steps = max_steps or env.max_steps
    abort_grace = abort_grace or getattr(contract, "ABORT_GRACE_STEPS", 50)   # steps the env may keep running after a latched abort (a drone needs time to land)
    task = env.reset(seed)
    actor.reset(seed)
    gov.reset()
    flags, n_flag_steps, abort_at, ms = {}, 0, None, []
    imgs, states, acts = [], [], []
    reason = "timeout"
    t = 0
    for t in range(max_steps):
        obs = env.observe()
        raw = actor.act(obs, task, env)
        res = gov.apply(raw, env.info(), env.dt)
        if record:
            imgs.append(obs["image"]); states.append(obs["state"]); acts.append(res.cmd.astype(np.float32))
        if res.flags:
            n_flag_steps += 1
            for f in res.flags:
                flags[f] = flags.get(f, 0) + 1
        if res.abort and abort_at is None:
            abort_at = t
        env.step(res.cmd)
        st = env.status()
        if st is not None:
            reason = st
            break
        if abort_at is not None and t - abort_at >= abort_grace:
            reason = "safety_abort"
            break
    aborted = abort_at is not None
    out = {"seed": seed, "task": task, "target": getattr(env, "target", None), "success": reason == "success" and not aborted,
           "reason": "safety_abort" if aborted and reason != "success" else reason, "steps": t + 1, "safety_steps": n_flag_steps,
           "flags": flags, "aborted": aborted}
    if hasattr(actor, "ms") and actor.ms:
        out["policy_ms"] = float(np.mean(actor.ms)); actor.ms.clear()
    if record:
        out["trace"] = {"image": imgs, "state": np.array(states, np.float32), "action": np.array(acts, np.float32)}
    return out


def summarize(rows, name, policy, extra=None):
    n = len(rows)
    k = sum(r["success"] for r in rows)
    lo, hi = wilson(k, n)
    reasons = {}
    for r in rows:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    by = {}
    for r in rows:
        b = by.setdefault(r.get("target") or "-", [0, 0]); b[0] += r["success"]; b[1] += 1
    flag_tot = {}
    for r in rows:
        for f, c in r["flags"].items():
            flag_tot[f] = flag_tot.get(f, 0) + c
    return {"name": name, "policy": policy, "episodes": n, "successes": k, "success_rate": k / max(n, 1), "ci95": [lo, hi],
            "reasons": reasons, "by_target": {c: {"successes": a, "episodes": b_, "rate": a / b_} for c, (a, b_) in by.items()},
            "safety": {"episodes_with_intervention": sum(r["safety_steps"] > 0 for r in rows),
                       "aborted_episodes": sum(r["aborted"] for r in rows), "flag_counts": flag_tot,
                       "intervention_step_rate": sum(r["safety_steps"] for r in rows) / max(sum(r["steps"] for r in rows), 1)},
            "time": time.strftime("%Y-%m-%d %H:%M"), **(extra or {}), "episodes_detail": rows}


# ------------------------------------------------------------------------------------------------ demo collection
def jpeg_pack(images, quality=92):
    from PIL import Image
    bufs, off = [], [0]
    for a in images:
        b = io.BytesIO()
        Image.fromarray(a).save(b, "JPEG", quality=quality)
        bufs.append(b.getvalue()); off.append(off[-1] + len(bufs[-1]))
    return np.frombuffer(b"".join(bufs), np.uint8), np.array(off, np.int64)


def jpeg_unpack(buf, off):
    from PIL import Image
    raw = np.asarray(buf, np.uint8).tobytes()
    return [np.asarray(Image.open(io.BytesIO(raw[off[i]:off[i + 1]])).convert("RGB")) for i in range(len(off) - 1)]


def _progress_path(out):
    return os.path.join(out, "progress.json")


def load_progress(out):
    try:
        with open(_progress_path(out)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"tried": 0, "kept": 0}


def collect(env, actor, gov, contract, out, n_keep, seed0=0, log=print):
    """Resumable scripted-expert collection into `out/ep_XXXXX.npz`. Attempt k uses seed seed0+k, so a rerun with the same
    arguments continues where it stopped (progress.json is rewritten after every attempt; files are written atomically).
    Keeps only episodes that succeeded with NO safety abort. Seeds must stay < contract.TRAIN_SEED_LIMIT."""
    os.makedirs(out, exist_ok=True)
    pr = load_progress(out)
    kept_files = sorted(f for f in os.listdir(out) if f.startswith("ep_") and f.endswith(".npz"))
    pr["kept"] = len(kept_files)                                  # trust the files over a stale / missing progress.json
    if kept_files:                                                # never reuse a seed that already produced a file
        last = max(int(np.load(os.path.join(out, f))["seed"]) for f in kept_files)
        pr["tried"] = max(pr["tried"], last + 1 - seed0)
    t0 = time.time()
    while pr["kept"] < n_keep:
        seed = seed0 + pr["tried"]
        if seed >= contract.TRAIN_SEED_LIMIT:
            raise SystemExit(f"seed {seed} >= {contract.TRAIN_SEED_LIMIT}: seeds >= {contract.TRAIN_SEED_LIMIT} are reserved for evaluation")
        r = run_episode(env, actor, gov, contract, seed, record=True)
        pr["tried"] += 1
        if r["success"]:
            tr = r["trace"]
            buf, off = jpeg_pack(tr["image"])
            tmp = os.path.join(out, f".tmp_{pr['kept']:05d}.npz")
            np.savez(tmp, img_buf=buf, img_off=off, state=tr["state"], action=tr["action"], task=r["task"],
                     target=str(r["target"]), seed=seed, fps=contract.FPS)
            os.replace(tmp, os.path.join(out, f"ep_{pr['kept']:05d}.npz"))
            pr["kept"] += 1
        with open(_progress_path(out) + ".tmp", "w") as f:
            json.dump(pr, f)
        os.replace(_progress_path(out) + ".tmp", _progress_path(out))
        log(f"[collect] attempt {pr['tried']:4d} seed {seed:4d} {r['reason']:12s} {'OK  ' if r['success'] else 'drop'} "
            f"kept {pr['kept']}/{n_keep}  {(time.time() - t0) / max(pr['tried'], 1):.1f}s/attempt")
    return pr
