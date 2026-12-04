"""Text request -> list of Task (rule-based). Objects: 02's catalog names + aliases (scene.load_catalog); places:
room.yaml names + aliases.

  "bring me the lemon from the kitchen table"   -> [fetch lemon @ kitchen table -> home]
  "fetch the marker"                            -> [fetch marker @ (the place whose usual objects include it)]
  "take the banana to shelf B"                  -> [fetch banana @ kitchen table -> shelf B]
  "check shelf A" / "inventory shelf B"         -> [inventory shelf A]
  "check all shelves" / "do an inventory"       -> [inventory every shelf]
  "go to shelf B" / "come back" / "go home"     -> [goto shelf B] / [goto home]
  "check shelf A then bring me the lemon"       -> two tasks, in order
  "bring me the stapler"                        -> clarification "I don't know 'stapler'. ..."
Alias matching (longest alias first, word boundaries, simple plurals) mirrors
12_desk_sorter_roarm/src/desk_sorter/app/parser.py (_alias_table/_find), copied because 12 is RoArm/bin specific.
"""
import dataclasses
import difflib
import re

from lekiwi_mobile_pick.app.tasks import FETCH, GOTO, INVENTORY, Task

FETCH_VERBS = r"\b(?:bring|fetch|get|grab|take|carry|deliver|pick up|pick|hand)\b"
INV_PATTERNS = r"\b(?:check|inventory|scan|count|audit|stock ?take|stocktake|inspect|look at)\b"
GOTO_PATTERNS = r"\b(?:go|drive|move|navigate|head|come)\b"
ALL_SHELVES = r"\b(?:all (?:the )?shelves|every shelf|each shelf|(?:an |the |full )?inventory)\b"
OBJ_RE = re.compile(rf"{FETCH_VERBS}\s+(?:me\s+|us\s+)?(?:the|a|an|my|some|that|this)?\s*([a-z][a-z \-]*?)\s*"
                    r"(?:\b(?:from|off|on|in|at|to|over|here|please)\b|$)")
SKIP = {"it", "them", "that", "this", "something", "", "me", "back", "home"}


@dataclasses.dataclass
class Plan:
    tasks: list
    clarification: str = None
    notes: list = dataclasses.field(default_factory=list)

    def as_dict(self):
        return {"tasks": [t.as_dict() for t in self.tasks], "clarification": self.clarification, "notes": self.notes}


def normalize(text):
    t = (text or "").lower().replace("’", "'")
    t = re.sub(r"[^a-z0-9' ,;.\-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def split_clauses(t):
    parts = re.split(r"\bthen\b|;|\.(?:\s|$)|,\s*and\b|\band then\b|\band also\b|\bafter that\b", t)
    return [p.strip(" ,.") for p in parts if p and p.strip(" ,.")]


def alias_table(catalog):
    rows = []
    for name, e in catalog.items():
        for a in set([name] + list(e.get("aliases") or [])):
            a = a.lower()
            rows.append((a, name))
            rows.append((a + ("es" if a.endswith(("s", "x", "ch")) else "s"), name))
    return sorted(set(rows), key=lambda r: -len(r[0]))


def place_table(room):
    rows = []
    for p in room.all_places().values():
        for a in set(p.aliases + [p.name.lower()]):
            rows.append((a, p.name))
    return sorted(set(rows), key=lambda r: -len(r[0]))


def find(clause, table):
    """Non-overlapping word-boundary matches, longest first -> ([(start, end, value)], taken mask)."""
    taken = [False] * len(clause)
    hits = []
    for alias, val in table:
        for m in re.finditer(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", clause):
            if any(taken[m.start():m.end()]):
                continue
            taken[m.start():m.end()] = [True] * (m.end() - m.start())
            hits.append((m.start(), m.end(), val))
    return sorted(hits), taken


def _mask(s, taken):
    return "".join(" " if taken[i] else c for i, c in enumerate(s))


def where_is(obj, room):
    """Place whose usual objects include obj (room.yaml places.*.objects), else None."""
    for p in room.places.values():
        if obj in p.objects:
            return p.name
    return None


def parse(text, catalog, room):
    places, objs = place_table(room), alias_table(catalog)
    shelves = [p.name for p in room.places.values() if p.kind == "shelf"]
    tasks, notes = [], []
    for clause in split_clauses(normalize(text)):
        p_hits, p_taken = find(clause, places)
        rest = _mask(clause, p_taken)
        o_hits, o_taken = find(rest, objs)
        rest2 = _mask(rest, o_taken)
        is_fetch = bool(re.search(FETCH_VERBS, rest2))
        is_inv = bool(re.search(INV_PATTERNS, rest2)) or bool(re.search(r"\binventory\b", clause))
        is_goto = bool(re.search(GOTO_PATTERNS, rest2))
        # ---- fetch ----
        if o_hits or (is_fetch and not is_inv):
            if not o_hits:
                m = OBJ_RE.search(rest2)
                phrase = re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
                if phrase in SKIP:
                    return Plan([], "What should I bring? Try 'bring me the lemon from the kitchen table'.", notes)
                known = sorted({a for a, _ in objs})
                close = difflib.get_close_matches(phrase, known, n=2, cutoff=0.6)
                hint = f" Did you mean {' or '.join(repr(c) for c in close)}?" if close else \
                    f" I know: {', '.join(sorted(catalog))}."
                return Plan([], f"I don't know '{phrase}'.{hint}", notes)
            for start, _, name in o_hits:
                frm = [v for s, _, v in p_hits if re.search(r"\b(?:from|off|on|at|in)\s+(?:the\s+)?$", clause[:s])]
                dest = [v for s, _, v in p_hits if re.search(r"\b(?:to|into|onto)\s+(?:the\s+)?$", clause[:s])]
                src = frm[0] if frm else None
                if src is None:
                    others = [v for _, _, v in p_hits if v not in dest and v != "home"]
                    src = others[0] if others else where_is(name, room)
                if src is None:
                    tables = [p.name for p in room.places.values() if p.kind == "table"]
                    return Plan([], f"Where is the {name}? Say e.g. 'bring me the {name} from the "
                                    f"{tables[0] if tables else 'table'}'.", notes)
                if src not in room.places or room.places[src].kind != "table":
                    return Plan([], f"I can only pick things up from a table ({src} is a {room.all_places()[src].kind}).",
                                notes)
                tasks.append(Task(FETCH, src, name, (dest or ["home"])[0], clause))
            continue
        # ---- inventory ----
        if is_inv:
            targets = [v for _, _, v in p_hits if v in shelves]
            if not targets and re.search(ALL_SHELVES, clause):
                targets = list(shelves)
            if not targets:
                bad = [v for _, _, v in p_hits]
                if bad:
                    return Plan([], f"I can only take inventory of shelves ({', '.join(shelves)}), not {bad[0]}.", notes)
                m = re.search(r"\bshelf ([a-z0-9]+)\b", clause)
                if m:
                    return Plan([], f"There is no shelf {m.group(1).upper()}. Shelves: {', '.join(shelves)}.", notes)
                return Plan([], f"Which shelf? I know {', '.join(shelves)} (or say 'check all shelves').", notes)
            tasks += [Task(INVENTORY, t, text=clause) for t in targets]
            continue
        # ---- go to ----
        if p_hits:                   # "go to shelf B", "kitchen table", "come back" ("back" is a home alias)
            tasks.append(Task(GOTO, p_hits[-1][2], text=clause))
            continue
        m = re.search(r"\b(?:to|at)\s+(?:the\s+)?([a-z][a-z0-9 ]*)$", clause)
        if is_goto and m:
            return Plan([], f"I don't know the place '{m.group(1)}'. Places: "
                            f"{', '.join(room.all_places())}.", notes)
        return Plan([], "Try 'bring me the lemon from the kitchen table', 'check shelf A' or 'go to shelf B'.", notes)
    if not tasks:
        return Plan([], "Try 'bring me the lemon from the kitchen table', 'check shelf A' or 'go to shelf B'.", notes)
    return Plan(tasks, None, notes)
