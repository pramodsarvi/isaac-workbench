"""Inventory report for the drone scan. The core (status vocabulary, `diff`, `make_report` keys, markdown table,
`change_since`, QR payload "SKU:<name>#<serial>") is copied from 08_lekiwi_mobile_pick/src/lekiwi_mobile_pick/app/
inventory.py + perception.parse_label, so a LeKiwi shelf check and a drone warehouse scan produce comparable reports
(same top-level keys; tests/test_scan_report.py checks the key set is a superset of 08's). Copied rather than
imported so the two projects stay independently runnable; keep them in sync by hand.

Drone-specific additions (extra keys only): `robot`, `bays` (per-bay rows, same row schema), `coverage`
(scanned / unscanned bays) and `partial`. Unscanned bays (aborted mission, low battery, below min altitude) are
excluded from `rows` - an unvisited bay is "not_scanned", never "missing".
"""
import json
import os
import re
import time

OK, LOW, MISSING, EXTRA, OVER = "ok", "low", "missing", "unexpected", "over"
NOT_SCANNED = "not_scanned"


def parse_label(payload):
    """'SKU:AA batteries#2' -> ('AA batteries', '2'); 'hello' -> ('hello', None). (08 perception.parse_label)"""
    m = re.match(r"^SKU:(.+?)(?:#(.+))?$", payload.strip())
    if not m:
        return payload.strip(), None
    return m.group(1).strip(), m.group(2)


def diff(expected, seen):
    """-> list of rows {sku, expected, seen, delta, status}, sorted: problems first, then by name. (08 verbatim)"""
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
    """(08 verbatim)"""
    rows = diff(expected, seen)
    return {"place": place, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "frames": frames,
            "labels": sorted(payloads), "rows": rows, "pose": pose,
            "summary": {k: sum(r["status"] == k for r in rows) for k in (OK, LOW, MISSING, EXTRA, OVER)},
            "all_ok": all(r["status"] == OK for r in rows)}


def _add(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + v
    return out


def make_scan_report(wh, seen_per_bay, scanned_bays, payloads=(), frames=0, poses=None, drones=1, extra=None):
    """Whole-warehouse report. seen_per_bay: {bay: {sku: n}} (deduplicated); scanned_bays: bays actually photographed
    with the required coverage. Totals compare only scanned bays."""
    all_bays = wh.bay_ids()
    scanned = [b for b in all_bays if b in set(scanned_bays)]
    exp_tot, seen_tot, bays = {}, {}, []
    for b in all_bays:
        e, s = wh.expected.get(b, {}), seen_per_bay.get(b, {})
        if b in scanned:
            exp_tot, seen_tot = _add(exp_tot, e), _add(seen_tot, s)
            rows = diff(e, s)
            if rows:
                bays.append({"bay": b, "status": "ok" if all(r["status"] == OK for r in rows) else "check", "rows": rows})
        elif e:
            bays.append({"bay": b, "status": NOT_SCANNED, "rows": [{"sku": k, "expected": v, "seen": None, "delta": None,
                                                                   "status": NOT_SCANNED} for k, v in sorted(e.items())]})
    for b, s in seen_per_bay.items():               # codes that projected outside any known bay
        if b not in set(all_bays) and s:
            bays.append({"bay": str(b), "status": "check", "rows": diff({}, s)})
    rep = make_report(wh.name, exp_tot, seen_tot, payloads, frames, poses)
    unscanned = [b for b in all_bays if b not in scanned]
    rep.update({"robot": "crazyflie", "drones": drones,
                "bays": sorted(bays, key=lambda r: (r["status"] == "ok", r["bay"])),
                "coverage": {"bays_total": len(all_bays), "bays_scanned": len(scanned), "unscanned": unscanned,
                             "unscanned_expected": {b: wh.expected[b] for b in unscanned if wh.expected.get(b)}},
                "partial": bool(unscanned)})
    rep["all_ok"] = rep["all_ok"] and not unscanned
    if extra:
        rep.update(extra)
    return rep


def to_markdown(rep):
    s = rep["summary"]
    lines = [f"# Inventory: {rep['place']}", "", f"{rep['time']} - {rep['frames']} frame(s), "
             f"{len(rep['labels'])} label(s) read. " + ("**All stock as expected.**" if rep["all_ok"] else
             f"**{s['missing']} missing, {s['low']} low, {s['unexpected']} unexpected, {s['over']} over.**"), "",
             "| SKU | expected | seen | delta | status |", "|---|---:|---:|---:|---|"]
    for r in rep["rows"]:
        lines.append(f"| {r['sku']} | {r['expected']} | {r['seen']} | {r['delta']:+d} | {r['status']} |")
    if "coverage" in rep:
        c = rep["coverage"]
        lines += ["", f"## Coverage: {c['bays_scanned']}/{c['bays_total']} bays scanned"
                  + (" (PARTIAL - totals above cover scanned bays only)" if rep.get("partial") else ""), ""]
        if c["unscanned_expected"]:
            lines.append("Not scanned (stock unknown): " + ", ".join(f"{b} {e}" for b, e in c["unscanned_expected"].items()))
            lines.append("")
        lines += ["## Bays needing attention", "", "| bay | SKU | expected | seen | status |", "|---|---|---:|---:|---|"]
        for b in rep["bays"]:
            if b["status"] == "ok":
                continue
            for r in b["rows"]:
                if r["status"] != OK:
                    lines.append(f"| {b['bay']} | {r['sku']} | {r['expected']} | {'-' if r['seen'] is None else r['seen']} | {r['status']} |")
        if rep.get("location_mismatch"):
            lines += ["", "Location labels read in the wrong bay (check map / pose): "
                      + ", ".join(f"{m['label']} -> {m['projected']}" for m in rep["location_mismatch"])]
    return "\n".join(lines) + "\n"


def save(rep, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, time.strftime("%Y%m%d-%H%M%S") + "_" + rep["place"].replace(" ", "_"))
    with open(stem + ".json", "w") as f:
        json.dump(rep, f, indent=1)
    with open(stem + ".md", "w") as f:
        f.write(to_markdown(rep))
    return stem + ".json", stem + ".md"


def change_since(prev, cur):
    """Seen-count changes between two reports of the same place: {sku: (before, after)}. (08 verbatim)"""
    a = {r["sku"]: r["seen"] for r in (prev or {}).get("rows", [])}
    b = {r["sku"]: r["seen"] for r in cur["rows"]}
    return {k: (a.get(k, 0), b.get(k, 0)) for k in sorted(set(a) | set(b)) if a.get(k, 0) != b.get(k, 0)}
