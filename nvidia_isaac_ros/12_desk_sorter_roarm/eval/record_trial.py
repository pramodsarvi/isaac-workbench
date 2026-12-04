"""Real-trial bookkeeping for eval/PROTOCOL.md: fixed schedule, one line per trial, success + Wilson CI + wrong-object.

  python eval/record_trial.py schedule --session s1 [--per-split 20] [--seed 0] [--objects lemon,marker,...]
  python eval/record_trial.py next     --session s1                  what to set up and say for the next trial
  python eval/record_trial.py add      --session s1 --outcome success [--seconds 14.2] [--picked banana] [--notes ..]
        (split/target/phrase default to the next scheduled trial; give --split/--target/--phrase to override)
        outcome: success | fail | wrong_object | not_found | estop | skip
  python eval/record_trial.py summary  --session s1 [--json]
Files: eval/trials/<session>_schedule.json and eval/trials/<session>.jsonl (commit them: they are the results).

Phase B kitting (PROTOCOL.md "Kitting & QC trials"):
  python eval/record_trial.py kit-schedule --session k1 [--kits "repair kit A,repair kit B"] [--per-condition 10]
  python eval/record_trial.py kit-next     --session k1        kit, condition and how to set the tray/table up
  python eval/record_trial.py kit-add      --session k1 --outcome complete|partial|fail|estop|skip \
        --slot-errors 0 [--seconds 95] [--qc-report logs/kits/<kit>/<id>_qc.json] [--operator-verdict pass|fail]
        (--qc-report fills slots, qc_verdict and seconds from the app's QC report)
  python eval/record_trial.py kit-summary  --session k1 [--json]
Files: eval/trials/<session>_kit_schedule.json and eval/trials/<session>_kits.jsonl.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from desk_sorter import paths  # noqa: E402,F401
from desk_sorter import stats  # noqa: E402

OUTCOMES = ("success", "fail", "wrong_object", "not_found", "estop", "skip")
TRIALS = os.path.join(HERE, "trials")


def _paths(session, directory=None):
    directory = directory or TRIALS
    return os.path.join(directory, f"{session}_schedule.json"), os.path.join(directory, f"{session}.jsonl")


def make_schedule(per_split=20, seed=0, seen_objects=None, unseen_objects=None):
    """Seeded, balanced schedule: seen = 02 training templates on seen objects; unseen_phrasing = 02's eval-only
    templates; unseen_object = held-out objects (02 catalog heldout_targets unless given)."""
    from roarm import objects as O

    catalog, heldout = O.load_catalog()
    unseen = list(unseen_objects or heldout)
    seen = list(seen_objects or [n for n in catalog if n not in unseen])
    rng = np.random.default_rng(seed)
    rows = []
    for split, objs, temps in (("seen", seen, O.TEMPLATES), ("unseen_phrasing", seen, O.EVAL_ONLY_TEMPLATES),
                               ("unseen_object", unseen, O.TEMPLATES)):
        order = [objs[i % len(objs)] for i in range(per_split)]
        rng.shuffle(order)
        for i, obj in enumerate(order):
            alias = (catalog[obj].get("aliases") or [obj])[0] if obj in catalog else obj
            rows.append({"idx": len(rows), "split": split, "target": obj,
                         "phrase": temps[int(rng.integers(len(temps)))].format(name=alias),
                         "distractors": int(rng.integers(2, 5)), "layout_seed": int(rng.integers(1 << 30))})
    return rows


def load(session, directory=None):
    sp, tp = _paths(session, directory)
    sched = json.load(open(sp)) if os.path.exists(sp) else []
    trials = [json.loads(line) for line in open(tp) if line.strip()] if os.path.exists(tp) else []
    return sched, trials


def next_trial(sched, trials):
    done = {t.get("idx") for t in trials if t.get("idx") is not None}
    return next((s for s in sched if s["idx"] not in done), None)


def add(session, outcome, directory=None, **kw):
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {OUTCOMES}")
    sched, trials = load(session, directory)
    nxt = next_trial(sched, trials) or {}
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "idx": nxt.get("idx"), "split": nxt.get("split"),
           "target": nxt.get("target"), "phrase": nxt.get("phrase"), "outcome": outcome}
    row.update({k: v for k, v in kw.items() if v is not None})
    if not row.get("split") or not row.get("target"):
        raise ValueError("no scheduled trial left: give --split and --target")
    os.makedirs(directory or TRIALS, exist_ok=True)
    with open(_paths(session, directory)[1], "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def summary(trials):
    s = stats.summarize([t for t in trials if t["outcome"] != "skip"])
    return s, stats.exit_criteria(s)


# ---------------- Phase B kitting ----------------
KIT_SETUP = {
    "clean": "empty tray; every part of the kit on the table + 1-2 distractors",
    "shortage": "empty tray; remove ONE kit part from the table (answer 'continue': a correct partial kit = complete)",
    "preplaced": "put 1-2 kit parts in their correct slots by hand first; the rest on the table",
    "wrong_item": "put one wrong object in a kit slot (or a kit part in the wrong slot); the rest on the table",
    "human_check": "pack the tray by hand (correct ~50 %, else swap / omit / add one item); send only 'check kit'",
}


def _kit_paths(session, directory=None):
    directory = directory or TRIALS
    return os.path.join(directory, f"{session}_kit_schedule.json"), os.path.join(directory, f"{session}_kits.jsonl")


def make_kit_schedule(kits, per_condition=10, seed=0, conditions=None):
    rng = np.random.default_rng(seed)
    conds = list(conditions or stats.KIT_CONDITIONS)
    rows = []
    for c in conds:
        for i in range(per_condition):
            rows.append({"condition": c, "kit": kits[i % len(kits)], "setup": KIT_SETUP[c],
                         "human_correct": bool(rng.random() < 0.5) if c == "human_check" else None,
                         "say": f"{'check' if c == 'human_check' else 'build'} {kits[i % len(kits)]}"})
    order = rng.permutation(len(rows))
    rows = [rows[i] for i in order]
    for i, r in enumerate(rows):
        r["idx"] = i
    return rows


def kit_load(session, directory=None):
    sp, tp = _kit_paths(session, directory)
    sched = json.load(open(sp)) if os.path.exists(sp) else []
    rows = [json.loads(line) for line in open(tp) if line.strip()] if os.path.exists(tp) else []
    return sched, rows


def kit_add(session, outcome, directory=None, qc_report=None, **kw):
    if outcome not in stats.KIT_OUTCOMES:
        raise ValueError(f"outcome must be one of {stats.KIT_OUTCOMES}")
    sched, rows = kit_load(session, directory)
    nxt = next_trial(sched, rows) or {}
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "idx": nxt.get("idx"), "condition": nxt.get("condition"),
           "kit": nxt.get("kit"), "outcome": outcome}
    if qc_report:
        rep = json.load(open(qc_report))
        row.update(kit=rep["kit"], qc_verdict=rep["verdict"], qc_report=os.path.relpath(qc_report, ROOT),
                   slots=sum(1 for r in rep["slots"] if r["expected"]) - len((rep.get("build") or {})
                                                                              .get("shortages") or []))
        if (rep.get("build") or {}).get("seconds") is not None:
            row["seconds"] = rep["build"]["seconds"]
    row.update({k: v for k, v in kw.items() if v is not None})
    # operator_verdict answers QC's question: does the tray hold the FULL kit, nothing else?
    if row.get("operator_verdict") is None:
        if row.get("condition") == "human_check":
            raise ValueError("human_check trials need --operator-verdict (your own check of the tray)")
        if row.get("slot_errors") is not None and outcome != "estop":
            full = outcome == "complete" and int(row["slot_errors"]) == 0 and row.get("condition") != "shortage"
            row["operator_verdict"] = "pass" if full else "fail"
    if not row.get("kit") or not row.get("condition"):
        raise ValueError("no scheduled kit trial left: give --kit and --condition")
    os.makedirs(directory or TRIALS, exist_ok=True)
    with open(_kit_paths(session, directory)[1], "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("schedule")
    a.add_argument("--session", required=True)
    a.add_argument("--per-split", type=int, default=20)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--objects", default=None, help="comma list of your real seen objects (default: 02 catalog)")
    a.add_argument("--unseen", default=None, help="comma list of held-out objects (default: 02 heldout_targets)")
    a.add_argument("--force", action="store_true")
    a = sub.add_parser("next")
    a.add_argument("--session", required=True)
    a = sub.add_parser("add")
    a.add_argument("--session", required=True)
    a.add_argument("--outcome", required=True, choices=OUTCOMES)
    a.add_argument("--split", choices=stats.SPLITS)
    a.add_argument("--target")
    a.add_argument("--phrase")
    a.add_argument("--seconds", type=float)
    a.add_argument("--picked", help="what it actually picked (wrong_object)")
    a.add_argument("--policy", help="expert | vla:<checkpoint>")
    a.add_argument("--notes")
    a = sub.add_parser("summary")
    a.add_argument("--session", required=True)
    a.add_argument("--json", action="store_true")
    a = sub.add_parser("kit-schedule")
    a.add_argument("--session", required=True)
    a.add_argument("--kits", default=None, help="comma list (default: every kit in config/kits.yaml)")
    a.add_argument("--per-condition", type=int, default=10)
    a.add_argument("--conditions", default=None, help=f"comma list of {','.join(stats.KIT_CONDITIONS)}")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--force", action="store_true")
    a = sub.add_parser("kit-next")
    a.add_argument("--session", required=True)
    a = sub.add_parser("kit-add")
    a.add_argument("--session", required=True)
    a.add_argument("--outcome", required=True, choices=stats.KIT_OUTCOMES)
    a.add_argument("--slot-errors", type=int, help="slots wrong / missing / with extras on YOUR check of the tray")
    a.add_argument("--slots", type=int, help="kit slots the robot had to fill (default: from --qc-report)")
    a.add_argument("--seconds", type=float, help="request -> QC done (default: from --qc-report)")
    a.add_argument("--qc-report", help="the app's QC json (logs/kits/<kit>/<id>_qc.json)")
    a.add_argument("--qc-verdict", choices=["pass", "fail", "check_by_hand"])
    a.add_argument("--operator-verdict", choices=["pass", "fail"])
    a.add_argument("--kit")
    a.add_argument("--condition", choices=stats.KIT_CONDITIONS)
    a.add_argument("--notes")
    a = sub.add_parser("kit-summary")
    a.add_argument("--session", required=True)
    a.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd.startswith("kit-"):
        return kit_main(args)

    if args.cmd == "schedule":
        sp, _ = _paths(args.session)
        if os.path.exists(sp) and not args.force:
            sys.exit(f"{sp} exists (--force to overwrite)")
        rows = make_schedule(args.per_split, args.seed, args.objects and args.objects.split(","),
                             args.unseen and args.unseen.split(","))
        os.makedirs(TRIALS, exist_ok=True)
        json.dump(rows, open(sp, "w"), indent=1)
        print(f"{len(rows)} trials -> {sp}")
    elif args.cmd == "next":
        sched, trials = load(args.session)
        n = next_trial(sched, trials)
        if n is None:
            print("schedule complete")
        else:
            print(f"trial {n['idx'] + 1}/{len(sched)}  split={n['split']}\n  target: {n['target']} + "
                  f"{n['distractors']} distractors (layout seed {n['layout_seed']})\n  say/type: \"{n['phrase']}\"")
    elif args.cmd == "add":
        row = add(args.session, args.outcome, split=args.split, target=args.target, phrase=args.phrase,
                  seconds=args.seconds, picked=args.picked, policy=args.policy, notes=args.notes)
        print("recorded", row)
    elif args.cmd == "summary":
        _, trials = load(args.session)
        s, crit = summary(trials)
        if args.json:
            print(json.dumps({"splits": s, "exit_criteria": crit}, indent=1))
        else:
            for split, v in s.items():
                secs = "" if v["mean_seconds"] is None else f"{v['mean_seconds']:.1f} s/pick"
                print(f"{split:16s} {v['success']}/{v['n']} = {v['success_rate']:.0%} "
                      f"(95% CI {v['ci95'][0]:.0%}-{v['ci95'][1]:.0%})  wrong object {v['wrong_object_rate']:.0%}  "
                      f"not found {v['not_found_rate']:.0%}  {secs}")
            print("exit criteria:", crit)


def kit_main(args):
    if args.cmd == "kit-schedule":
        sp, _ = _kit_paths(args.session)
        if os.path.exists(sp) and not args.force:
            sys.exit(f"{sp} exists (--force to overwrite)")
        if args.kits:
            kits = args.kits.split(",")
        else:
            import yaml

            kits = list(yaml.safe_load(open(os.path.join(ROOT, "config", "kits.yaml")))["kits"])
        rows = make_kit_schedule(kits, args.per_condition, args.seed, args.conditions and args.conditions.split(","))
        os.makedirs(TRIALS, exist_ok=True)
        json.dump(rows, open(sp, "w"), indent=1)
        print(f"{len(rows)} kit trials -> {sp}")
    elif args.cmd == "kit-next":
        sched, rows = kit_load(args.session)
        n = next_trial(sched, rows)
        if n is None:
            print("kit schedule complete")
        else:
            hc = "" if n["human_correct"] is None else f"\n  pack it {'CORRECTLY' if n['human_correct'] else 'WRONG'}"
            print(f"kit trial {n['idx'] + 1}/{len(sched)}  condition={n['condition']}  kit={n['kit']}\n  setup: "
                  f"{n['setup']}{hc}\n  say/type: \"{n['say']}\"")
    elif args.cmd == "kit-add":
        row = kit_add(args.session, args.outcome, qc_report=args.qc_report, slot_errors=args.slot_errors,
                      slots=args.slots, seconds=args.seconds, qc_verdict=args.qc_verdict,
                      operator_verdict=args.operator_verdict, kit=args.kit, condition=args.condition, notes=args.notes)
        print("recorded", row)
    elif args.cmd == "kit-summary":
        _, rows = kit_load(args.session)
        s = stats.summarize_kits(rows)
        crit = stats.kit_exit_criteria(s)
        if args.json:
            print(json.dumps({"conditions": s, "exit_criteria": crit}, indent=1))
        else:
            for c, v in s.items():
                secs = "" if v["mean_seconds"] is None else f"{v['mean_seconds']:.0f} s/kit"
                qa = "" if v["qc_agreement"] is None else (f"QC agrees {v['qc_agree']}/{v['qc_n']} "
                                                           f"(false pass {v['qc_false_pass']})")
                print(f"{c:12s} complete {v['complete']}/{v['n']} = {v['completion_rate']:.0%} "
                      f"(95% CI {v['ci95'][0]:.0%}-{v['ci95'][1]:.0%})  slot errors {v['slot_errors']}/{v['slots']} "
                      f"= {v['slot_error_rate']:.1%}  {secs}  {qa}")
            print("exit criteria:", crit)


if __name__ == "__main__":
    main()
