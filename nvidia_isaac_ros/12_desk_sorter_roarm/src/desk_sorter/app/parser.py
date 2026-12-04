"""Text request -> list of PickTask (rule-based, using 02's object catalog names/aliases/groups).

  "put the marker in bin 2"                      -> [marker -> 2]
  "put the lemon and the marker in the tray"     -> [lemon -> 1, marker -> 1]
  "lemon in bin 2, then the dice in bin 3"       -> [lemon -> 2, dice -> 3]
  "put all the fruit in bin 3"                   -> every visible object in catalog group "fruit" -> 3
  "clear the desk"                               -> every visible object -> default bin
  "put the stapler in bin 2"                     -> clarification "I don't know 'stapler' ..."
Each object is sent to the next bin mentioned after it in its clause (else the last one before it, else the default).

Optional: when the rules find nothing, `plan(..., vlm=VLMHook(...), image=...)` asks 02's Qwen2.5-VL server
(src/roarm/vlm_server.py, POST /ground) what to pick and maps its label back onto the catalog.
"""
import base64
import dataclasses
import difflib
import json
import re
import urllib.request

from desk_sorter import paths  # noqa: F401
from desk_sorter.app.tasks import PickTask

NUM_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "first": "1", "second": "2",
             "third": "3"}
CLEAR_PATTERNS = [r"\bclear (?:off )?(?:the |my )?(?:desk|table|bench|workspace)\b",
                  r"\btidy (?:up )?(?:the |my )?(?:desk|table|bench|workspace)\b", r"\btidy up\b",
                  r"\bput (?:everything|it all|all of it) away\b", r"\beverything\b", r"\ball (?:the )?(?:objects|things|"
                  r"items|stuff)\b"]
QUANT = r"\b(?:all|every|everything|each|any)\b"
PICK_VERBS = r"(?:put|place|move|grab|pick up|pick|take|get|drop|throw|bring|sort|stick)"
UNKNOWN_RE = re.compile(rf"\b{PICK_VERBS}\s+(?:up\s+)?(?:the|a|an|my|that|this|those|these)?\s*([a-z][a-z \-]*?)\s*"
                        r"(?:\bup\b\s*)?(?:\b(?:in|into|to|on|onto|inside|away|over)\b|$)")
SKIP_WORDS = {"it", "them", "that", "this", "everything", "all", "stuff", "things", "", "up", "something"}


@dataclasses.dataclass
class Plan:
    tasks: list
    clarification: str = None
    notes: list = dataclasses.field(default_factory=list)
    source: str = "rules"

    def as_dict(self):
        return {"tasks": [t.as_dict() for t in self.tasks], "clarification": self.clarification, "notes": self.notes,
                "source": self.source}


def normalize(text):
    t = text.lower().replace("’", "'")
    t = re.sub(r"[^a-z0-9' ,;.\-]", " ", t)
    for w, d in NUM_WORDS.items():
        t = re.sub(rf"\bbin {w}\b", f"bin {d}", t)
        t = re.sub(rf"\b{w} bin\b", f"bin {d}", t)
    return re.sub(r"\s+", " ", t).strip()


def _alias_table(catalog):
    """[(alias, name)] longest first, incl. simple plurals."""
    rows = []
    for name, e in catalog.items():
        for a in set([name] + list(e.get("aliases") or [])):
            a = a.lower()
            rows.append((a, name))
            rows.append((a + ("es" if a.endswith(("s", "x", "ch")) else "s"), name))
    if "dice" in catalog:
        rows.append(("die", "dice"))
    return sorted(set(rows), key=lambda r: -len(r[0]))


def _bin_table(cell):
    rows = []
    for b in cell.bins.values():
        for n in set(b.names + [b.name, f"bin {b.id}"]):
            rows.append((n.lower(), b.id))
    for t in getattr(cell, "trays", {}).values():      # the kit tray as a whole: ask which slot
        for n in set(t.names + [t.name, f"bin {t.id}"]):
            rows.append((n.lower(), ("tray", t.id)))
    return sorted(set(rows), key=lambda r: -len(r[0]))


def _find(clause, table):
    """Non-overlapping word-boundary matches, longest alias first -> [(start, end, value)] sorted by start."""
    taken = [False] * len(clause)
    hits = []
    for alias, val in table:
        for m in re.finditer(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", clause):
            if any(taken[m.start():m.end()]):
                continue
            taken[m.start():m.end()] = [True] * (m.end() - m.start())
            hits.append((m.start(), m.end(), val))
    return sorted(hits), taken


def split_clauses(text):
    parts = re.split(r"\bthen\b|;|\.(?:\s|$)|,\s*and\b|\band also\b", text)
    return [p.strip(" ,.") for p in parts if p and p.strip(" ,.")]


def parse(text, catalog, cell, visible=None):
    """-> Plan. `visible`: names currently on the table (for "clear the desk" / "all the fruit"); None = catalog."""
    aliases, bins = _alias_table(catalog), _bin_table(cell)
    groups = sorted({g for e in catalog.values() for g in e.get("groups", [])}, key=len, reverse=True)
    pool = list(visible) if visible is not None else list(catalog)
    t = normalize(text)
    tasks, notes = [], []
    for clause in split_clauses(t):
        # a numbered bin that does not exist
        for m in re.finditer(r"\bbin (\d+)\b", clause):
            if int(m.group(1)) not in cell.bins and int(m.group(1)) not in getattr(cell, "trays", {}):
                have = ", ".join(f"{b.id} ({b.name})" for b in cell.bins.values())
                return Plan([], f"There is no bin {m.group(1)}. Bins: {have}.")
        bin_hits, bin_taken = _find(clause, bins)
        trays = [v for _, _, v in bin_hits if isinstance(v, tuple)]
        if trays:
            t = cell.trays[trays[0][1]]
            return Plan([], f"Which slot of the {t.name}? Say 'put the lemon in {t.name} slot 2' (slots 1-"
                            f"{t.n_slots}), or 'build <kit name>' to pack a whole kit.")
        masked = "".join(" " if bin_taken[i] else c for i, c in enumerate(clause))
        obj_hits, obj_taken = _find(masked, aliases)
        rest = "".join(" " if obj_taken[i] else c for i, c in enumerate(masked))
        objs = [(s, name) for s, _, name in obj_hits]
        # quantified groups: "all the fruit", "every red thing", "the yellow things"
        if re.search(QUANT, rest) or re.search(r"\b(?:things|objects|ones|items|stuff)\b", rest):
            for g in groups:
                gm = re.search(rf"(?<![a-z]){re.escape(g)}s?(?![a-z])", rest)
                if gm:
                    for n in pool:
                        if g in catalog.get(n, {}).get("groups", []):
                            objs.append((gm.start(), n))
                    rest = rest[:gm.start()] + " " * (gm.end() - gm.start()) + rest[gm.end():]
        # clear the desk / everything
        if not objs and any(re.search(p, clause) for p in CLEAR_PATTERNS):
            objs = [(0, n) for n in pool]
            if not pool:
                notes.append("nothing on the table")
        if not objs:
            m = UNKNOWN_RE.search(rest)
            if m:
                phrase = re.sub(r"\b(?:the|a|an|my|some)\b", " ", m.group(1)).strip()
                phrase = re.sub(r"\s+", " ", phrase)
                if phrase not in SKIP_WORDS:
                    known = sorted({a for a, _ in aliases if not a.endswith("s") or a[:-1] not in catalog})
                    close = difflib.get_close_matches(phrase, known, n=2, cutoff=0.6)
                    hint = f" Did you mean {' or '.join(repr(c) for c in close)}?" if close else \
                        f" I know: {', '.join(sorted(catalog))}."
                    return Plan([], f"I don't know '{phrase}'.{hint}")
            continue
        if not bin_hits:
            notes.append(f"no bin given in '{clause}': using bin {cell.default_bin}")
        for pos, name in sorted(objs, key=lambda o: o[0]):
            after = [b for s, _, b in bin_hits if s > pos]
            before = [b for s, _, b in bin_hits if s < pos]
            b = after[0] if after else (before[-1] if before else cell.default_bin)
            if not any(x.object == name for x in tasks):
                tasks.append(PickTask(name, int(b), clause))
    if not tasks:
        return Plan([], "What should I pick up? Try 'put the marker in bin 2' or 'clear the desk'.", notes)
    return Plan(tasks, None, notes)


class VLMHook:
    """Ask 02's VLM server what to pick when the rules found nothing. `ground` is injectable for tests."""

    def __init__(self, url="http://127.0.0.1:8767", timeout=60, ground=None):
        self.url, self.timeout = url.rstrip("/"), timeout
        self._ground = ground

    def ground(self, png_bytes, instruction):
        if self._ground:
            return self._ground(png_bytes, instruction)
        body = json.dumps({"image": base64.b64encode(png_bytes).decode(), "instruction": instruction}).encode()
        req = urllib.request.Request(self.url + "/ground", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def available(self):
        if self._ground:
            return True
        try:
            urllib.request.urlopen(self.url + "/ground", timeout=1)
        except urllib.error.HTTPError:
            return True       # server is up (it only answers POST)
        except OSError:
            return False
        return True


def plan(text, catalog, cell, visible=None, vlm=None, image_png=None):
    """Rules first; if they produce no task and a VLM + image are available, try the VLM's pick label."""
    p = parse(text, catalog, cell, visible)
    if p.tasks or vlm is None or image_png is None or not vlm.available():
        return p
    try:
        g = vlm.ground(image_png, text)
    except OSError as e:
        p.notes.append(f"VLM unavailable: {e}")
        return p
    label = ((g or {}).get("pick") or {}).get("label", "")
    hits, _ = _find(normalize(label), _alias_table(catalog))
    if not hits:
        p.notes.append(f"VLM suggested {label!r}, not in the catalog")
        return p
    place = normalize(((g or {}).get("place") or {}).get("label", ""))
    bh, _ = _find(place, _bin_table(cell))
    b = bh[0][2] if bh and not isinstance(bh[0][2], tuple) else cell.default_bin
    return Plan([PickTask(hits[0][2], int(b), text)], None, p.notes + [f"VLM grounded {label!r}"], source="vlm")
