"""Rule-based planner: names/aliases/plurals, bins, multi-step, groups, clear the desk, clarifications, VLM hook."""
import pytest

from desk_sorter.app import parser
from desk_sorter.app.tasks import Cell
from roarm import objects as O

CAT, HELD = O.load_catalog()
CELL = Cell.load()
VIS = ["lemon", "marker", "banana", "dice", "red cube"]


def tasks(text, visible=VIS):
    p = parser.parse(text, CAT, CELL, visible)
    assert p.clarification is None, p.clarification
    return [(t.object, t.bin) for t in p.tasks]


@pytest.mark.parametrize("text, want", [
    ("put the lemon in bin 2", [("lemon", 2)]),
    ("Put the marker in bin two.", [("marker", 2)]),
    ("put the pen into the right bin", [("marker", 2)]),                      # alias + bin name
    ("drop the yellow banana in the tray", [("banana", 1)]),
    ("move the red block to the back bin", [("red cube", 3)]),
    ("put the lemon and the marker in bin 3", [("lemon", 3), ("marker", 3)]),
    ("put the lemon in bin 2 and the dice in bin 3", [("lemon", 2), ("dice", 3)]),
    ("lemon in bin 2, then the die in bin 1", [("lemon", 2), ("dice", 1)]),
    ("pick up the golf balls", [("golf ball", CELL.default_bin)]),            # plural, default bin
])
def test_single_and_multi(text, want):
    assert tasks(text) == want


def test_clear_the_desk_uses_visible_objects():
    assert tasks("clear the desk") == [(n, CELL.default_bin) for n in VIS]
    assert tasks("tidy up the table, put everything in bin 2") == [(n, 2) for n in VIS]
    p = parser.parse("clear the desk", CAT, CELL, visible=[])
    assert p.tasks == [] and p.clarification


def test_groups():
    assert sorted(tasks("put all the fruit in bin 3")) == [("banana", 3), ("lemon", 3)]
    assert sorted(tasks("put the red things in bin 2")) == [("red cube", 2)]


def test_unknown_object_asks():
    p = parser.parse("put the stapler in bin 2", CAT, CELL, VIS)
    assert p.tasks == [] and "stapler" in p.clarification
    p = parser.parse("put the lemmon in bin 2", CAT, CELL, VIS)
    assert "lemon" in p.clarification and "Did you mean" in p.clarification


def test_unknown_bin_and_nothing():
    p = parser.parse("put the lemon in bin 9", CAT, CELL, VIS)
    assert p.tasks == [] and "no bin 9" in p.clarification
    p = parser.parse("hello robot", CAT, CELL, VIS)
    assert p.tasks == [] and p.clarification


def test_vlm_hook_used_only_when_rules_fail():
    calls = []

    def ground(png, text):
        calls.append(text)
        return {"pick": {"label": "the yellow fruit (lemon)", "box": [1, 2, 3, 4]}, "place": {"label": "bin 2"}}

    hook = parser.VLMHook(ground=ground)
    p = parser.plan("put the lemon in bin 3", CAT, CELL, VIS, vlm=hook, image_png=b"x")
    assert [(t.object, t.bin) for t in p.tasks] == [("lemon", 3)] and not calls
    p = parser.plan("put the sour yellow thing over there", CAT, CELL, VIS, vlm=hook, image_png=b"x")
    assert p.source == "vlm" and [(t.object, t.bin) for t in p.tasks] == [("lemon", 2)] and calls
