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


# ---------------- Phase B kitting (eval/PROTOCOL.md "Kitting & QC trials") ----------------
KIT_OUTCOMES = ("complete", "partial", "fail", "estop", "skip")
KIT_CONDITIONS = ("clean", "shortage", "preplaced", "wrong_item", "human_check")


def summarize_kits(rows):
    """rows: {condition, kit, outcome, slots, slot_errors, seconds, qc_verdict, operator_verdict}.
    -> {condition | "robot" | "all": {n, complete, completion_rate, ci95, slots, slot_errors, slot_error_rate,
        slot_ci95, mean_seconds, qc_n, qc_agree, qc_agreement, qc_false_pass}}
    Robot metrics (completion, slot errors, time) only count robot-built conditions; "robot" pools them,
    human_check rows only feed the QC numbers.
      completion: the robot did everything it could, correctly (a correct partial kit after a shortage counts).
      slot_errors: slots the robot had to fill that the operator found wrong / missing / with extras.
    QC numbers use every row with both verdicts. operator_verdict = does the tray match the FULL kit (pass|fail),
    the same question QC answers (so a correct partial kit is operator 'fail' and QC 'fail': agreement).
      false pass: QC said pass, the operator said fail (the number that must stay at zero)."""
    rows = [r for r in rows if r.get("outcome") != "skip"]
    robot = [r for r in rows if r.get("condition", "clean") != "human_check"]
    out = {}
    for cond in ["all", "robot"] + sorted({r.get("condition", "clean") for r in rows}):
        rs = rows if cond == "all" else robot if cond == "robot" else \
            [r for r in rows if r.get("condition", "clean") == cond]
        qc_rows = rs
        rs = [r for r in rs if r.get("condition", "clean") != "human_check"]    # robot metrics
        n = len(rs)
        k = sum(r["outcome"] == "complete" for r in rs)
        slots = sum(int(r.get("slots") or 0) for r in rs)
        errs = sum(int(r.get("slot_errors") or 0) for r in rs)
        secs = [float(r["seconds"]) for r in rs if r.get("seconds") not in (None, "")]
        qc = [r for r in qc_rows if r.get("qc_verdict") and r.get("operator_verdict")]
        agree = sum(r["qc_verdict"] == r["operator_verdict"] for r in qc)
        false_pass = sum(r["qc_verdict"] == "pass" and r["operator_verdict"] == "fail" for r in qc)
        out[cond] = {"n": n, "complete": k, "completion_rate": k / n if n else 0.0, "ci95": wilson(k, n),
                     "slots": slots, "slot_errors": errs, "slot_error_rate": errs / slots if slots else 0.0,
                     "slot_ci95": wilson(errs, slots), "mean_seconds": sum(secs) / len(secs) if secs else None,
                     "qc_n": len(qc), "qc_agree": agree, "qc_agreement": agree / len(qc) if qc else None,
                     "qc_false_pass": false_pass}
    return out


def kit_exit_criteria(summary, min_n=20):
    """Proposed Phase B bar (docs/REAL_WORLD_PLAN.md gives none): >= 90 % kit completion on clean builds (n >= 20),
    < 2 % slot errors overall, QC agrees with the operator >= 95 % and never passes a bad kit."""
    clean, a, rb = summary.get("clean"), summary.get("all") or {}, summary.get("robot") or {}
    return {"clean_n_ok": bool(clean and clean["n"] >= min_n),
            "clean_completion_ok": bool(clean and clean["completion_rate"] >= 0.9),
            "slot_error_ok": bool(rb.get("slots")) and rb["slot_error_rate"] < 0.02,
            "qc_agreement_ok": a.get("qc_agreement") is not None and a["qc_agreement"] >= 0.95,
            "qc_no_false_pass": bool(a.get("qc_n")) and a["qc_false_pass"] == 0}
