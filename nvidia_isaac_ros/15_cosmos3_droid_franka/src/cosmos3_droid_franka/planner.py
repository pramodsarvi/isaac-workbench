"""VLM planner: free-text request + scene image -> ordered list of colours, each rebuilt as a contract instruction.

The VLM's text is NEVER passed to the policy as-is. We extract a JSON list, keep only known colours, drop duplicates and cap the
length, then rebuild every step with contract.instruction(). Garbage or hostile output therefore yields [] or a safe subset.
"""
import json
import re

from cosmos3_droid_franka import contract as C

MAX_STEPS = 3
PROMPT = ("PLAN. You see a table with coloured cubes. Reply with ONLY a JSON list of cube colours to pick up, in order, "
          "using only: " + ", ".join(sorted(C.COLOURS)) + ". Cubes that are not on the table must be left out.\nREQUEST: {request}")


def parse_plan(text):
    items, dec = [], json.JSONDecoder()
    for m in re.finditer(r"\[", text):                              # first '[' that starts a valid JSON list
        try:
            items = dec.raw_decode(text[m.start():])[0]
            break
        except ValueError:
            continue
    out = []
    for it in items if isinstance(items, list) else []:
        c = str(it).strip().lower()
        if c in C.COLOURS and c not in out:
            out.append(c)
    return out[:MAX_STEPS]


def plan(vlm, image, request):
    """-> [(colour, instruction)] ."""
    return [(c, C.instruction(c)) for c in parse_plan(vlm.ask(image, PROMPT.format(request=request)))]
