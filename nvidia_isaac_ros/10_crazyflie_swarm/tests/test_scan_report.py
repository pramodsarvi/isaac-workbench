"""Inventory report: 08-compatible schema, per-bay diff, unscanned bays never reported as missing."""
import importlib.util
import os

import pytest
from scan_fixtures import tiny

from crazyflie_swarm.scan import inventory as inv
from crazyflie_swarm.scan import warehouse

LEKIWI_INV = os.path.join(os.path.dirname(__file__), "..", "..", "08_lekiwi_mobile_pick", "src", "lekiwi_mobile_pick",
                          "app", "inventory.py")


@pytest.fixture(scope="module")
def wh():
    return warehouse.load(tiny())


SEEN = {"S.front.1.1": {"bolts": 2}, "S.back.1.2": {"pallet wrap": 2}, "S.back.2.1": {"gloves": 1, "glue": 1}}


def test_diff_statuses_same_vocabulary_as_08():
    rows = inv.diff({"a": 2, "b": 1, "c": 1, "d": 1}, {"a": 2, "b": 0, "c": 3, "e": 1, "d": 0})
    st = {r["sku"]: r["status"] for r in rows}
    assert st == {"a": "ok", "b": "missing", "c": "over", "d": "missing", "e": "unexpected"}
    assert rows[0]["status"] == "missing"                       # problems first


def test_full_scan_report(wh):
    rep = inv.make_scan_report(wh, SEEN, wh.bay_ids(), payloads={"SKU:bolts#1"}, frames=10, drones=2)
    st = {r["sku"]: (r["expected"], r["seen"], r["status"]) for r in rep["rows"]}
    assert st == {"bolts": (2, 2, "ok"), "tape": (1, 0, "missing"), "pallet wrap": (2, 2, "ok"),
                  "gloves": (1, 1, "ok"), "glue": (0, 1, "unexpected")}
    assert rep["partial"] is False and rep["all_ok"] is False
    bays = {b["bay"]: b["status"] for b in rep["bays"]}
    assert bays["S.front.2.2"] == "check" and bays["S.back.2.1"] == "check" and bays["S.front.1.1"] == "ok"
    md = inv.to_markdown(rep)
    assert "| tape | 1 | 0 | -1 | missing |" in md and "Coverage: 8/8" in md


def test_unscanned_bays_are_not_missing(wh):
    scanned = [b for b in wh.bay_ids() if not b.startswith("S.front")]
    rep = inv.make_scan_report(wh, SEEN, scanned)
    skus = {r["sku"] for r in rep["rows"]}
    assert "tape" not in skus and "bolts" not in skus              # only scanned bays enter the totals
    assert rep["partial"] and not rep["all_ok"]
    assert rep["coverage"]["unscanned_expected"] == {"S.front.1.1": {"bolts": 2}, "S.front.2.2": {"tape": 1}}
    ns = [b for b in rep["bays"] if b["status"] == inv.NOT_SCANNED]
    assert {b["bay"] for b in ns} == {"S.front.1.1", "S.front.2.2"}
    assert all(r["status"] == "not_scanned" and r["seen"] is None for b in ns for r in b["rows"])
    assert "PARTIAL" in inv.to_markdown(rep)


def test_report_keys_superset_of_08(wh, tmp_path):
    if not os.path.exists(LEKIWI_INV):
        pytest.skip("08_lekiwi_mobile_pick not checked out")
    src = open(LEKIWI_INV).read().replace("from lekiwi_mobile_pick import paths", "paths = None")
    mod = type(os)("lekiwi_inventory")
    exec(compile(src, LEKIWI_INV, "exec"), mod.__dict__)
    ref = mod.make_report("shelf A", {"x": 1}, {"x": 1}, ["SKU:x#1"], 3, [0, 0, 0])
    ours = inv.make_scan_report(wh, SEEN, wh.bay_ids(), ["SKU:bolts#1"], 3)
    assert set(ref) <= set(ours)
    assert set(ref["summary"]) == set(ours["summary"])
    assert set(ref["rows"][0]) == set(ours["rows"][0])
    # 08's markdown renderer can print our report (comparable reports)
    assert "| bolts |" in mod.to_markdown(ours)
    assert inv.change_since(ref, ours) == mod.change_since(ref, ours)


def test_save_writes_json_and_md(wh, tmp_path):
    rep = inv.make_scan_report(wh, SEEN, wh.bay_ids())
    js, md = inv.save(rep, str(tmp_path))
    assert os.path.exists(js) and os.path.exists(md)
