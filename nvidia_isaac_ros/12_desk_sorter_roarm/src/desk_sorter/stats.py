"""Trial statistics: success rate with a Wilson 95% interval, wrong-object rate, time per pick.

wilson() is the same formula as 02 scripts/run_vla.py (there it is nested inside the Isaac script, so it cannot be
imported; tests check both give identical numbers on the same inputs).
"""
import math

SPLITS = ("seen", "unseen_phrasing", "unseen_object")


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def summarize(trials):
    """trials: dicts with split, target, outcome (success|fail|wrong_object|not_found|...), seconds.
    -> {split: {n, success, success_rate, ci95, wrong_object_rate, not_found_rate, mean_seconds, per_object}}"""
    out = {}
    for split in sorted({t["split"] for t in trials}):
        rows = [t for t in trials if t["split"] == split]
        n = len(rows)
        k = sum(r["outcome"] == "success" for r in rows)
        wrong = sum(r["outcome"] == "wrong_object" for r in rows)
        nf = sum(r["outcome"] == "not_found" for r in rows)
        secs = [float(r["seconds"]) for r in rows if r.get("seconds") not in (None, "")]
        per = {}
        for r in rows:
            a = per.setdefault(r["target"], [0, 0])
            a[0] += r["outcome"] == "success"
            a[1] += 1
        out[split] = {"n": n, "success": k, "success_rate": k / n if n else 0.0, "ci95": wilson(k, n),
                      "wrong_object_rate": wrong / n if n else 0.0, "not_found_rate": nf / n if n else 0.0,
                      "mean_seconds": sum(secs) / len(secs) if secs else None,
                      "per_object": {o: f"{a}/{b}" for o, (a, b) in sorted(per.items())}}
    return out


def exit_criteria(summary, min_n=20):
    """docs/REAL_WORLD_PLAN.md exit criteria: >= 80% on seen objects and < 5% wrong-object picks (all splits)."""
    seen = summary.get("seen")
    total = sum(s["n"] for s in summary.values())
    wrong = sum(s["wrong_object_rate"] * s["n"] for s in summary.values())
    return {"seen_n_ok": bool(seen and seen["n"] >= min_n),
            "seen_success_ok": bool(seen and seen["success_rate"] >= 0.8),
            "wrong_object_ok": (wrong / total < 0.05) if total else False}
