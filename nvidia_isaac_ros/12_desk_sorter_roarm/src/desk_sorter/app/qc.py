"""Phase B kit QC: is the right object in every slot of the kit tray?

  frame -> detector (all catalog colours / names) -> one detection per blob -> table xy -> slot (cell tray slots,
  i.e. the slot ROI = the slot rectangle on the table, projected into the image for the annotation)
  -> per slot: ok | missing | wrong | extra | unexpected (thing in a slot the kit does not use) | empty |
     uncheckable (the expected object is invisible to this detector, e.g. white objects for `color`) |
     uncertain (the expected name is only the runner-up of the blob, within the ambiguity margin)
  -> verdict: pass (all ok/empty) | fail (any missing/wrong/extra/unexpected) | check_by_hand (only uncheckable)
  -> report: JSON + Markdown + annotated PNG in logs/kits/<kit>/, one line per check in history_<backend>.jsonl.

Inspector sources (make_inspector):
  camera        CameraWorld: a fresh frame from the table camera + its detector (real webcam / replay / sim camera)
  synthetic     MockWorld + cv2: the mock scene rendered through config/camera.yaml `synthetic_camera`, colour
                detector (exercises the whole image path on a Mac; not evidence about real images)
  ground_truth  MockWorld / SimWorld without cv2: object positions straight from the world (no image)
  (FixedWorld: no camera -> QC unavailable; the operator checks the tray)
"""
import json
import os
import re
import time

import numpy as np

from desk_sorter import paths

KITS_LOG = os.path.join(paths.LOGS, "kits")
FAIL = ("missing", "wrong", "extra", "unexpected")


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# ---------------- slot ROI ----------------
def slot_polygons(model, tray):
    """{slot: (4,2) pixel polygon} of each slot rectangle on the table (z = 0)."""
    out = {}
    for k, c, sz in tray.slot_rects():
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * sz / 2 + c
        out[k] = model.project(corners)
    return out


def slot_of_xy(tray, xy):
    """table xy -> slot number or None (outside the tray)."""
    xy = np.asarray(xy, float)[:2]
    for k, c, sz in tray.slot_rects():
        if np.all(np.abs(xy - c) <= sz / 2 + 1e-9):
            return k
    return None


def slot_of_pixel(model, tray, uv, z=0.0):
    return slot_of_xy(tray, model.unproject(np.asarray(uv, float).reshape(1, 2), z=z)[0])


# ---------------- judging ----------------
def findings_from_detections(dets, tray, min_score=0.5, margin=0.15):
    """detections -> {slot: [finding]}; finding = {name (best), score, accepted [names], bbox, xy}.
    Blobs whose best score < min_score are reported as name 'unknown'."""
    blobs = {}
    for d in dets:
        blobs.setdefault(d.blob, []).append(d)
    out = {}
    for ds in blobs.values():
        best = max(ds, key=lambda d: d.score)
        k = slot_of_xy(tray, best.table_xy)
        if k is None:
            continue
        acc = sorted({d.name for d in ds if d.score >= min_score and d.score >= best.score - margin})
        out.setdefault(k, []).append({"name": best.name if best.score >= min_score else "unknown",
                                      "score": round(float(best.score), 3), "accepted": acc,
                                      "bbox": [int(v) for v in best.bbox],
                                      "xy": [round(float(v), 4) for v in best.table_xy]})
    return out


def findings_from_world(world, tray, names):
    """Ground truth (mock/sim): {slot: [finding]} from world.where()."""
    out = {}
    for n in names:
        try:
            w = world.where(n)
        except Exception:
            continue
        k = tray.slot_of_bin(w) if isinstance(w, (int, np.integer)) else None
        if k is not None:
            out.setdefault(k, []).append({"name": n, "score": 1.0, "accepted": [n], "bbox": None, "xy": None})
    return out


def judge(kit_slots, findings, n_slots, checkable=lambda name: True):
    """kit_slots {slot: expected}; findings {slot: [finding]} -> (verdict, [slot rows])."""
    rows = []
    for s in range(1, n_slots + 1):
        exp = kit_slots.get(s)
        fs = findings.get(s, [])
        found = [{"name": f["name"], "score": f["score"]} for f in fs]
        if exp is None:
            st = "unexpected" if fs else "empty"
            detail = ("not part of this kit: " + ", ".join(f["name"] for f in fs)) if fs else ""
        elif not fs:
            st = "uncheckable" if not checkable(exp) else "missing"
            detail = (f"{exp} is invisible to this detector: check by hand" if st == "uncheckable"
                      else f"expected {exp}, slot is empty")
        else:
            hit = [f for f in fs if exp in f["accepted"]]
            if hit and len(fs) == 1 and hit[0]["name"] != exp:
                st = "uncertain"
                detail = f"looks like {hit[0]['name']} or {exp} (scores within the margin): check by hand"
            elif hit and len(fs) == 1:
                st, detail = "ok", ""
            elif hit:
                st = "extra"
                detail = "also in the slot: " + ", ".join(f["name"] for f in fs if f is not hit[0])
            else:
                st = "wrong"
                detail = f"expected {exp}, found " + ", ".join(f["name"] for f in fs)
        rows.append({"slot": s, "expected": exp, "status": st, "found": found, "detail": detail})
    sts = {r["status"] for r in rows}
    verdict = "fail" if sts & set(FAIL) else ("check_by_hand" if sts & {"uncheckable", "uncertain"} else "pass")
    return verdict, rows


# ---------------- annotation and reports ----------------
STATUS_RGB = {"ok": (40, 190, 60), "empty": (150, 150, 150), "uncheckable": (240, 160, 20),
              "uncertain": (240, 160, 20)}


def annotate_qc(rgb, model, tray, rows, verdict, dets=()):
    import cv2

    from desk_sorter.vision.detect import annotate, best_per_blob

    img = annotate(rgb, best_per_blob(list(dets)), model, None) if dets else np.ascontiguousarray(rgb.copy())
    sc = max(1, img.shape[1] // 640)
    polys = slot_polygons(model, tray)
    for r in rows:
        col = STATUS_RGB.get(r["status"], (220, 30, 30))
        uv = polys[r["slot"]]
        if not np.all(np.isfinite(uv)):
            continue
        cv2.polylines(img, [np.round(uv).astype(np.int32)], True, col, 2 * sc)
        x, y = uv.min(0).astype(int)
        label = f"S{r['slot']} {r['status']}"
        cv2.putText(img, label, (int(x) + 3, int(y) + 14 * sc), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * sc, col, sc)
        if r["expected"]:
            cv2.putText(img, r["expected"], (int(x) + 3, int(y) + 28 * sc), cv2.FONT_HERSHEY_SIMPLEX, 0.38 * sc,
                        col, sc)
    banner = {"pass": (40, 160, 60), "fail": (200, 30, 30)}.get(verdict, (220, 140, 20))
    cv2.rectangle(img, (0, 0), (img.shape[1], 26 * sc), banner, -1)
    cv2.putText(img, f"QC {verdict.upper()}", (8, 19 * sc), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * sc, (255, 255, 255),
                2 * sc)
    return img


def markdown(rep):
    lines = [f"# Kit QC: {rep['kit']}", "", f"- Verdict: **{rep['verdict'].upper()}**",
             f"- Time: {rep['time']}", f"- Method: {rep['method']} (detector: {rep.get('detector') or '-'})",
             f"- Backend: {rep.get('backend')}", f"- Slots ok: {rep['counts'].get('ok', 0)}/{rep['n_kit_slots']}",
             ""]
    if rep.get("build"):
        b = rep["build"]
        lines += [f"- Build: {b.get('summary', '')}; shortages: "
                  f"{', '.join(x['object'] + ' (slot ' + str(x['slot']) + ')' for x in b.get('shortages', [])) or 'none'}",
                  ""]
    lines += ["| Slot | Expected | Status | Found | Detail |", "|---|---|---|---|---|"]
    for r in rep["slots"]:
        found = ", ".join(f"{f['name']} ({f['score']:.2f})" for f in r["found"]) or "-"
        lines.append(f"| {r['slot']} | {r['expected'] or '-'} | {r['status']} | {found} | {r['detail']} |")
    if rep.get("image"):
        lines += ["", f"![annotated tray]({os.path.basename(rep['image'])})"]
    if rep.get("notes"):
        lines += ["", "Notes:"] + [f"- {n}" for n in rep["notes"]]
    return "\n".join(lines) + "\n"


def save_report(rep, img=None, directory=None):
    """Write <dir>/<kit>/<ts>_<backend>_qc.{json,md,png} and append history_<backend>.jsonl. -> rep (with paths)."""
    d = os.path.join(directory or KITS_LOG, slug(rep["kit"]))
    os.makedirs(d, exist_ok=True)
    be = slug(str(rep.get("backend", "x")))
    base = os.path.join(d, f"{rep['stamp']}_{be}_qc")
    rep["id"] = f"{slug(rep['kit'])}/{os.path.basename(base)}"
    if img is not None:
        from desk_sorter.app.world import png_bytes

        with open(base + ".png", "wb") as f:
            f.write(png_bytes(img))
        rep["image"] = base + ".png"
    rep["json"], rep["markdown"] = base + ".json", base + ".md"
    with open(base + ".json", "w") as f:
        json.dump(rep, f, indent=1, default=str)
    with open(base + ".md", "w") as f:
        f.write(markdown(rep))
    hist = {k: rep[k] for k in ("id", "kit", "time", "verdict", "method", "backend", "counts")}
    hist["failed_slots"] = [r["slot"] for r in rep["slots"] if r["status"] in FAIL]
    if rep.get("build"):
        hist["build"] = {k: rep["build"].get(k) for k in ("seconds", "shortages", "results")}
    with open(os.path.join(d, f"history_{be}.jsonl"), "a") as f:
        f.write(json.dumps(hist, default=str) + "\n")
    return rep


def report_path(rep_id, fmt, directory=None):
    """'kit_slug/<stamp>_<backend>_qc' + json|md|png -> file path, or None (rejects path tricks)."""
    if fmt not in ("json", "md", "png") or not re.fullmatch(r"[a-z0-9_]+/[A-Za-z0-9_\-]+_qc", rep_id or ""):
        return None
    p = os.path.join(directory or KITS_LOG, rep_id + "." + fmt)
    return p if os.path.isfile(p) else None


def history(kit, backend=None, directory=None, last=20):
    d = os.path.join(directory or KITS_LOG, slug(kit))
    rows = []
    if os.path.isdir(d):
        for fn in sorted(os.listdir(d)):
            if fn.startswith("history_") and (backend is None or fn == f"history_{slug(backend)}.jsonl"):
                with open(os.path.join(d, fn)) as f:
                    rows += [json.loads(line) for line in f if line.strip()]
    return sorted(rows, key=lambda r: r.get("time", ""))[-last:]


# ---------------- inspector ----------------
class Inspector:
    """method: camera | synthetic | ground_truth. read() -> (frame or None, dets or None, findings)."""

    def __init__(self, cell, catalog, tray, method, frame_fn=None, detector=None, model=None, world=None):
        self.cell, self.catalog, self.tray, self.method = cell, catalog, tray, method
        self.frame_fn, self.detector, self.model, self.world = frame_fn, detector, model, world

    def checkable(self, name):
        if self.method == "ground_truth" or self.detector is None or self.detector.backend != "color":
            return True
        from desk_sorter.vision.detect import COLORS, object_color

        return object_color(self.catalog[name], getattr(self.detector, "overrides", None)) in COLORS

    def observe(self):
        if self.method == "ground_truth":
            return None, [], findings_from_world(self.world, self.tray, list(self.catalog))
        frame, dets = self.frame_fn()
        return frame, dets, findings_from_detections(dets, self.tray, self.detector.min_score, self.detector.margin)

    def contents(self):
        """{slot: [best names]} for the kit planner."""
        _, _, f = self.observe()
        return {k: [x["name"] for x in v] for k, v in f.items()}

    def inspect(self, kit, backend="mock", build=None, save=True, directory=None):
        t0 = time.time()
        frame, dets, f = self.observe()
        verdict, rows = judge(kit.slots, f, self.tray.n_slots, self.checkable)
        counts = {}
        for r in rows:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        rep = {"kit": kit.name, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
               "stamp": time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}",
               "backend": backend, "method": self.method,
               "detector": getattr(self.detector, "backend", None) if self.method != "ground_truth" else None,
               "verdict": verdict, "slots": rows, "counts": counts, "n_kit_slots": len(kit.slots),
               "seconds": None, "notes": [], "build": build}
        if self.method == "synthetic":
            rep["notes"].append("synthetic render of the mock scene: tests the QC pipeline, not real images")
        if self.method == "ground_truth":
            rep["notes"].append("no image: object positions from the simulator/mock world")
        img = annotate_qc(frame, self.model, self.tray, rows, verdict, dets) if frame is not None else None
        rep["seconds"] = round(time.time() - t0, 3)
        if save:
            save_report(rep, img, directory)
        rep["_image"] = img
        return rep


def make_inspector(world, cell, catalog, tray, cam_cfg=None):
    """-> Inspector or None (this world cannot check a tray)."""
    from desk_sorter.app import world as W

    if isinstance(world, W.CameraWorld):
        def frame_fn():
            with world.lock:
                world.scan(force=True)
                full = world.detector.detect(world.frame, None)   # all objects: extras/wrong items too
                return world.frame, full

        return Inspector(cell, catalog, tray, "camera", frame_fn, world.detector, world.model, world)
    if isinstance(world, W.MockWorld):
        try:
            import cv2  # noqa: F401
        except ImportError:
            return Inspector(cell, catalog, tray, "ground_truth", world=world)
        from desk_sorter.vision import detect as D
        from desk_sorter.vision import synthetic as Syn
        from desk_sorter.vision.geometry import CameraModel

        cam_cfg = cam_cfg or {}
        model = CameraModel.look_at(**(cam_cfg.get("synthetic_camera") or
                                       {"eye": (0.0, -0.02, 0.62), "target": (0.03, 0.0, 0.0),
                                        "image_size": (960, 960), "hfov_deg": 70}))
        dcfg = dict(cam_cfg.get("detector") or {})
        dcfg["colors"] = cam_cfg.get("colors") or {"marker": "black"}
        det = D.ColorDetector(model, catalog, dcfg)
        seed = [100]

        def frame_fn():
            seed[0] += 1
            held = {world.held} if world.held else set()
            img = Syn.render(model, {n: (p, q) for n, (p, q) in world.pose.items()}, catalog, cell, dcfg["colors"],
                             seed=seed[0], hidden=held | set(world.hidden))
            return img, det.detect(img, None)

        return Inspector(cell, catalog, tray, "synthetic", frame_fn, det, model, world)
    if isinstance(world, W.SimWorld):
        return Inspector(cell, catalog, tray, "ground_truth", world=world)
    return None
