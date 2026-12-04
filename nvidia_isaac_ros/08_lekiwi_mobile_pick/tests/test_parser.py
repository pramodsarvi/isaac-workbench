"""Rule-based request parser: fetch / inventory / goto, places + 02 catalog aliases, clarifications."""
import pytest

from lekiwi_mobile_pick.app.parser import parse


def tasks(text, catalog, room):
    p = parse(text, catalog, room)
    assert p.clarification is None, p.clarification
    return [(t.kind, t.place, t.object, t.deliver_to if t.kind == "fetch" else None) for t in p.tasks]


@pytest.mark.parametrize("text,want", [
    ("bring me the lemon from the kitchen table", [("fetch", "kitchen table", "lemon", "home")]),
    ("Bring me the lemon from the kitchen table.", [("fetch", "kitchen table", "lemon", "home")]),
    ("fetch the marker", [("fetch", "kitchen table", "marker", "home")]),          # usual place from room.yaml
    ("can you get me a pen from the table please", [("fetch", "kitchen table", "marker", "home")]),  # 02 alias
    ("grab the yellow banana off the kitchen table", [("fetch", "kitchen table", "banana", "home")]),
    ("take the banana to shelf B", [("fetch", "kitchen table", "banana", "shelf B")]),
    ("bring the lemon to me", [("fetch", "kitchen table", "lemon", "home")]),
    ("check shelf A", [("inventory", "shelf A", None, None)]),
    ("inventory shelf b", [("inventory", "shelf B", None, None)]),
    ("scan the first shelf", [("inventory", "shelf A", None, None)]),
    ("check all shelves", [("inventory", "shelf A", None, None), ("inventory", "shelf B", None, None)]),
    ("do an inventory", [("inventory", "shelf A", None, None), ("inventory", "shelf B", None, None)]),
    ("go to shelf B", [("goto", "shelf B", None, None)]),
    ("drive to the kitchen", [("goto", "kitchen table", None, None)]),
    ("come back", [("goto", "home", None, None)]),
    ("go home", [("goto", "home", None, None)]),
    ("check shelf A then bring me the lemon from the kitchen table",
     [("inventory", "shelf A", None, None), ("fetch", "kitchen table", "lemon", "home")]),
    ("bring me the lemon and the marker", [("fetch", "kitchen table", "lemon", "home"),
                                          ("fetch", "kitchen table", "marker", "home")]),
])
def test_parse(text, want, catalog, room):
    assert tasks(text, catalog, room) == want


@pytest.mark.parametrize("text,needle", [
    ("bring me the stapler", "I don't know 'stapler'"),
    ("bring me the lemn", "Did you mean 'lemon'"),
    ("check shelf C", "no shelf C"),
    ("check the kitchen table", "only take inventory of shelves"),
    ("bring me the lemon from shelf A", "only pick things up from a table"),
    ("bring me the plum", "Where is the plum"),
    ("go to the garage", "don't know the place 'garage'"),
    ("hello robot", "Try"),
    ("", "Try"),
])
def test_clarifications(text, needle, catalog, room):
    p = parse(text, catalog, room)
    assert not p.tasks and p.clarification and needle in p.clarification, p.clarification
