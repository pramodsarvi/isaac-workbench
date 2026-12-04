"""Inventory: QR decoding from rendered pixels, SKU counting, diff vs expected, markdown, change tracking."""
import json

import numpy as np

from lekiwi_mobile_pick.app import inventory as INV
from lekiwi_mobile_pick.app import perception as PER
from lekiwi_mobile_pick.robot.mock import qr_image, render_shelf


def test_qr_roundtrip_single():
    img = np.full((300, 300), 255, np.uint8)
    q = qr_image("SKU:M3 screws#7")
    img[20:20 + q.shape[0], 20:20 + q.shape[1]] = q
    assert PER.decode_qr(img) == ["SKU:M3 screws#7"]


def test_qr_shelf_frame_all_codes_read():
    labels = ["AA batteries#1", "AA batteries#2", "M3 screws#1", "M3 screws#2", "zip ties#1", "pipette tips#1"]
    got = PER.decode_qr(render_shelf(labels))
    assert got == sorted("SKU:" + x for x in labels)


def test_qr_none_and_blank():
    assert PER.decode_qr(None) == []
    assert PER.decode_qr(np.full((480, 640, 3), 200, np.uint8)) == []


def test_parse_and_count():
    assert PER.parse_label("SKU:AA batteries#2") == ("AA batteries", "2")
    assert PER.parse_label("hello") == ("hello", None)
    c = PER.count_skus(["SKU:a#1", "SKU:a#2", "SKU:a#2", "SKU:b#1", "loose"])
    assert c == {"a": 2, "b": 1, "loose": 1}


def test_diff_statuses():
    rows = INV.diff({"A": 3, "B": 2, "C": 1, "D": 1}, {"A": 2, "B": 2, "C": 0, "D": 3, "E": 1})
    st = {r["sku"]: (r["status"], r["delta"]) for r in rows}
    assert st == {"A": ("low", -1), "B": ("ok", 0), "C": ("missing", -1), "D": ("over", 2), "E": ("unexpected", 1)}
    assert [r["status"] for r in rows] == ["missing", "low", "unexpected", "over", "ok"]


def test_report_markdown_json_and_change(tmp_path):
    exp = {"AA batteries": 3, "M3 screws": 2, "pipette tips": 1}
    payloads = PER.decode_qr(render_shelf(["AA batteries#1", "AA batteries#2", "M3 screws#1", "M3 screws#2",
                                           "zip ties#1"]))
    rep = INV.make_report("shelf A", exp, PER.count_skus(payloads), payloads, frames=1)
    assert rep["summary"] == {"ok": 1, "low": 1, "missing": 1, "unexpected": 1, "over": 0} and not rep["all_ok"]
    md = INV.to_markdown(rep)
    assert "| pipette tips | 1 | 0 | -1 | missing |" in md and "| zip ties | 0 | 1 | +1 | unexpected |" in md
    j, m = INV.save(rep, str(tmp_path))
    assert json.load(open(j))["place"] == "shelf A" and open(m).read() == md
    rep2 = INV.make_report("shelf A", exp, {"AA batteries": 3, "M3 screws": 2, "pipette tips": 1})
    assert rep2["all_ok"]
    assert INV.change_since(rep, rep2) == {"AA batteries": (2, 3), "pipette tips": (0, 1), "zip ties": (1, 0)}
