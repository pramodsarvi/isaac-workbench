"""Inventory report: observed SKU counts vs the expected stock in room.yaml -> rows, JSON, markdown, diff vs last."""
import json
import os
import time

from lekiwi_mobile_pick import paths

OK, LOW, MISSING, EXTRA, OVER = "ok", "low", "missing", "unexpected", "over"


def diff(expected, seen):
    """-> list of rows {sku, expected, seen, delta, status}, sorted: problems first, then by name."""
    rows = []
    for sku in sorted(set(expected) | set(seen), key=str.lower):
        e, s = int(expected.get(sku, 0)), int(seen.get(sku, 0))
        if e == 0:
            st = EXTRA
        elif s == 0:
            st = MISSING
        elif s < e:
            st = LOW
        elif s > e:
            st = OVER
        else:
            st = OK
        rows.append({"sku": sku, "expected": e, "seen": s, "delta": s - e, "status": st})
    order = {MISSING: 0, LOW: 1, EXTRA: 2, OVER: 3, OK: 4}
    return sorted(rows, key=lambda r: (order[r["status"]], r["sku"].lower()))


def make_report(place, expected, seen, payloads=(), frames=0, pose=None):
    rows = diff(expected, seen)
    return {"place": place, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "frames": frames,
            "labels": sorted(payloads), "rows": rows, "pose": pose,
            "summary": {k: sum(r["status"] == k for r in rows) for k in (OK, LOW, MISSING, EXTRA, OVER)},
            "all_ok": all(r["status"] == OK for r in rows)}


def to_markdown(rep):
    s = rep["summary"]
    lines = [f"# Inventory: {rep['place']}", "", f"{rep['time']} - {rep['frames']} frame(s), "
             f"{len(rep['labels'])} label(s) read. " + ("**All stock as expected.**" if rep["all_ok"] else
             f"**{s['missing']} missing, {s['low']} low, {s['unexpected']} unexpected, {s['over']} over.**"), "",
             "| SKU | expected | seen | delta | status |", "|---|---:|---:|---:|---|"]
    for r in rep["rows"]:
        lines.append(f"| {r['sku']} | {r['expected']} | {r['seen']} | {r['delta']:+d} | {r['status']} |")
    return "\n".join(lines) + "\n"


def save(rep, out_dir=None):
    out_dir = out_dir or paths.REPORTS
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, time.strftime("%Y%m%d-%H%M%S") + "_" + rep["place"].replace(" ", "_"))
    with open(stem + ".json", "w") as f:
        json.dump(rep, f, indent=1)
    with open(stem + ".md", "w") as f:
        f.write(to_markdown(rep))
    return stem + ".json", stem + ".md"


def change_since(prev, cur):
    """Seen-count changes between two reports of the same place: {sku: (before, after)}."""
    a = {r["sku"]: r["seen"] for r in (prev or {}).get("rows", [])}
    b = {r["sku"]: r["seen"] for r in cur["rows"]}
    return {k: (a.get(k, 0), b.get(k, 0)) for k in sorted(set(a) | set(b)) if a.get(k, 0) != b.get(k, 0)}
