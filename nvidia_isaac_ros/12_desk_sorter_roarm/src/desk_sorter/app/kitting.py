"""Phase B kitting: kit definitions (config/kits.yaml), kit commands, and the kit planner.

  "build repair kit A"  -> look at the tray (QC inspector) and the table (stock) -> plan_kit():
        1. wrong / extra items in the tray: move to the slot that needs them (relocate) or to the reject bin
        2. picks from the table into the empty kit slots, in slot order
        3. slots that already hold the right object are left alone
        4. not enough stock -> shortage: the app asks "build a partial kit?" (continue / cancel)
  "check kit" / "check repair kit A" -> QC only (app/qc.py), e.g. on a tray packed by a person.

plan_kit() is pure (no world, no robot): tray contents and stock come in as dicts, so it is unit-tested directly.
"""
import dataclasses
import difflib
import os
import re

import yaml

from desk_sorter import paths
from desk_sorter.app.parser import normalize

KITS_PATH = os.path.join(paths.CONFIG, "kits.yaml")


@dataclasses.dataclass
class Kit:
    name: str
    aliases: list
    tray: int
    slots: dict                    # slot number -> expected object name (one object per slot)

    def as_dict(self):
        return {"name": self.name, "aliases": self.aliases, "tray": self.tray,
                "slots": {int(k): v for k, v in sorted(self.slots.items())}}

    def bill(self):
        """{object: qty}"""
        out = {}
        for o in self.slots.values():
            out[o] = out.get(o, 0) + 1
        return out


class KitBook:
    def __init__(self, cfg, cell, catalog=None):
        self.cfg = cfg or {}
        self.tray_id = int(self.cfg.get("tray", min(cell.trays) if cell.trays else 0))
        if self.tray_id not in cell.trays:
            raise ValueError(f"kits.yaml tray {self.tray_id} is not a `slots:` bin in cell.yaml")
        self.tray = cell.trays[self.tray_id]
        self.reject_bin = int(self.cfg.get("reject_bin", 3))
        if self.reject_bin not in cell.bins or cell.tray_slot(self.reject_bin)[0] is not None:
            raise ValueError(f"kits.yaml reject_bin {self.reject_bin} must be a plain bin in cell.yaml")
        self.demo_layout = self.cfg.get("demo_layout") or {}
        self.kits = {}
        for name, k in (self.cfg.get("kits") or {}).items():
            slots = {}
            for it in k.get("items") or []:
                qty = int(it.get("qty", 1))
                ss = it.get("slots") if it.get("slots") is not None else [it.get("slot")]
                ss = [int(x) for x in ss if x is not None]
                if len(ss) != qty:
                    raise ValueError(f"kit {name!r}: {it['object']} qty {qty} needs {qty} slot(s), got {ss}")
                for s in ss:
                    if not 1 <= s <= self.tray.n_slots:
                        raise ValueError(f"kit {name!r}: slot {s} outside 1-{self.tray.n_slots}")
                    if s in slots:
                        raise ValueError(f"kit {name!r}: slot {s} used twice")
                    if catalog is not None and it["object"] not in catalog:
                        raise ValueError(f"kit {name!r}: unknown object {it['object']!r}")
                    slots[s] = it["object"]
            self.kits[name] = Kit(name, list(k.get("aliases") or []), self.tray_id, slots)
        self.default = self.cfg.get("default_kit") or (next(iter(self.kits)) if self.kits else None)

    @classmethod
    def load(cls, cell, catalog=None, path=KITS_PATH):
        with open(path) as f:
            return cls(yaml.safe_load(f), cell, catalog)

    def names(self):
        return list(self.kits)

    def find(self, text):
        """Free text ('repair kit a', 'kit B') -> kit name, or None."""
        t = normalize(text or "")
        t = re.sub(r"^(?:the|a|an|my)\s+", "", t).strip(" .")
        if not t:
            return None
        table = []
        for name, k in self.kits.items():
            for a in [name] + k.aliases:
                table.append((normalize(a), name))
        for a, name in sorted(table, key=lambda r: -len(r[0])):
            if t == a or re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", t):
                return name
        close = difflib.get_close_matches(t, [a for a, _ in table], n=1, cutoff=0.85)
        return dict(table)[close[0]] if close else None


# ---------------- commands ----------------
BUILD_RE = re.compile(r"^(?:please\s+)?(?:build|make|assemble|pack|prepare|kit up)\s+(?:me\s+)?(.*\bkit\b.*)$")
CHECK_RE = re.compile(r"^(?:please\s+)?(?:check|inspect|qc|verify|audit)\s+(?:the\s+)?(.*\bkit\b.*|tray|kit tray)$")
LIST_RE = re.compile(r"\b(?:list|which|what)\b.*\bkits\b|^kits$")
CONTINUE_WORDS = {"continue", "yes", "go ahead", "build partial kit", "build the partial kit", "partial kit", "ok",
                  "yes continue", "build it anyway", "go"}
CANCEL_WORDS = {"cancel", "no", "stop", "abort", "don't", "do not"}


def parse_command(text, book, pending=False):
    """-> dict(cmd=build|check|list|continue|cancel, kit=name|None, unknown=phrase|None) or None (not a kit
    command: the normal pick parser handles it). continue/cancel only while a shortage question is pending."""
    t = normalize(text or "").strip(" .!?")
    if pending and t in CONTINUE_WORDS:
        return {"cmd": "continue"}
    if pending and t in CANCEL_WORDS:
        return {"cmd": "cancel"}
    if LIST_RE.search(t):
        return {"cmd": "list"}
    m = CHECK_RE.match(t)
    if m:
        rest = re.sub(r"\b(?:the|kit tray|tray)\b", " ", m.group(1)).strip()
        kit = book.find(rest)
        generic = re.fullmatch(r"(?:the\s+)?(?:kit|tray|kit tray)?", rest.strip()) is not None
        return {"cmd": "check", "kit": kit, "unknown": None if kit or generic else rest}
    m = BUILD_RE.match(t)
    if m:
        kit = book.find(m.group(1))
        return {"cmd": "build", "kit": kit, "unknown": None if kit else m.group(1)}
    return None


# ---------------- planner ----------------
@dataclasses.dataclass
class KitStep:
    action: str            # reject | relocate | pick
    object: str
    slot: int              # target slot (pick/relocate) or the slot it is removed from (reject)
    source_slot: int = None

    def as_dict(self):
        return dataclasses.asdict(self)


@dataclasses.dataclass
class KitPlan:
    kit: str
    steps: list
    already: list          # slots that already hold the right object
    shortages: list        # [{"object", "slot"}]: no stock on the table
    notes: list
    blocked: list = dataclasses.field(default_factory=list)   # slots with something the robot cannot remove

    @property
    def partial(self):
        return bool(self.shortages or self.blocked)

    def as_dict(self):
        return {"kit": self.kit, "steps": [s.as_dict() for s in self.steps], "already": self.already,
                "shortages": self.shortages, "blocked": self.blocked, "notes": self.notes, "partial": self.partial}

    def summary(self):
        n = {a: sum(s.action == a for s in self.steps) for a in ("pick", "relocate", "reject")}
        parts = [f"{n['pick']} pick(s)"]
        if n["relocate"]:
            parts.append(f"{n['relocate']} move(s) inside the tray")
        if n["reject"]:
            parts.append(f"{n['reject']} reject(s)")
        if self.already:
            parts.append(f"slot(s) {', '.join(map(str, self.already))} already done")
        return f"{self.kit}: " + ", ".join(parts)


def plan_kit(kit, contents, stock, n_slots):
    """kit: Kit. contents: {slot: [object names seen in it]} (unknown things as 'unknown').
    stock: {name: copies on the table}. -> KitPlan (rejects, then relocations, then picks in slot order)."""
    stock = dict(stock)
    expected = dict(kit.slots)
    already, loose = [], []                              # loose: (name, slot) that must leave its slot
    for s in range(1, n_slots + 1):
        kept = False
        for n in contents.get(s, []) or []:
            if n == expected.get(s) and not kept:
                kept = True
                continue
            loose.append((n, s))
        if kept:
            already.append(s)
    unmet = [s for s in sorted(expected) if s not in already]
    notes = []
    # misplaced kit parts go straight to the slot that needs them
    reloc = {}
    for s in unmet:
        for i, (n, src) in enumerate(loose):
            if n == expected[s] and src != s and i not in reloc.values():
                reloc[s] = i
                break
    used = set(reloc.values())
    blocked = sorted({src for n, src in loose if n == "unknown"})
    steps = [KitStep("reject", n, src) for i, (n, src) in enumerate(loose) if i not in used and n != "unknown"]
    if blocked:
        notes.append(f"something unrecognised is in slot(s) {', '.join(map(str, blocked))}: the robot cannot pick "
                     "what it cannot name, remove it by hand (those slots are skipped)")
    # order relocations so each target slot is already empty (its own loose item left first); break cycles
    occupied = {}
    for i, (n, src) in enumerate(loose):
        if i in used:
            occupied.setdefault(src, set()).add(i)
    pending = dict(reloc)
    while pending:
        ready = [t for t in sorted(pending) if not occupied.get(t)]
        if not ready:                                     # A<->B swap: reject one to break the cycle
            t = min(pending)
            i = pending.pop(t)
            n, src = loose[i]
            steps.append(KitStep("reject", n, src))
            occupied[src].discard(i)
            notes.append(f"slots {src} and {t} hold each other's parts: {n} goes to the reject bin to break the "
                         "swap (put it back on the table to reuse it)")
            reloc.pop(t, None)                            # slot t: picked from the table below, if stock
            continue
        for t in ready:
            i = pending.pop(t)
            n, src = loose[i]
            steps.append(KitStep("relocate", n, t, src))
            occupied[src].discard(i)
    shortages = []
    for s in unmet:
        if s in reloc or s in blocked:
            continue
        o = expected[s]
        if stock.get(o, 0) > 0:
            stock[o] -= 1
            steps.append(KitStep("pick", o, s))
        else:
            shortages.append({"object": o, "slot": s})
    if shortages:
        notes.append("short: " + ", ".join(f"{x['object']} (slot {x['slot']})" for x in shortages))
    return KitPlan(kit.name, steps, already, shortages, notes, blocked)


def steps_to_tasks(plan, tray, reject_bin):
    """KitPlan -> PickTasks for the executor queue."""
    from desk_sorter.app.tasks import PickTask

    out = []
    for st in plan.steps:
        if st.action == "pick":
            out.append(PickTask(st.object, tray.slot_bin(st.slot), f"kit {plan.kit}: slot {st.slot}", None, True,
                                plan.kit, st.slot, "pick"))
        elif st.action == "relocate":
            out.append(PickTask(st.object, tray.slot_bin(st.slot), f"kit {plan.kit}: move slot {st.source_slot} -> "
                                f"{st.slot}", tray.slot_bin(st.source_slot), True, plan.kit, st.slot, "relocate"))
        else:
            out.append(PickTask(st.object, reject_bin, f"kit {plan.kit}: reject from slot {st.slot}",
                                tray.slot_bin(st.slot), True, plan.kit, st.slot, "reject"))
    return out


def shortage_question(plan):
    why = []
    if plan.shortages:
        why.append("missing " + ", ".join(f"{x['object']} for slot {x['slot']}" for x in plan.shortages))
    if plan.blocked:
        why.append(f"slot(s) {', '.join(map(str, plan.blocked))} hold something I cannot identify (remove it "
                   "by hand)")
    can = sum(s.action in ("pick", "relocate") for s in plan.steps)
    left = len(plan.shortages) + len(plan.blocked)
    return (f"I cannot complete {plan.kit}: {'; '.join(why)}. I can build a partial kit ({can} part(s) placed, "
            f"{left} slot(s) left unfinished). Say 'continue' to build it or 'cancel'.")
