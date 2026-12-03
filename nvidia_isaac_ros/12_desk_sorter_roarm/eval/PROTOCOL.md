# Real-trial protocol: desk sorter

This protocol applies the plan's exit criteria (docs/REAL_WORLD_PLAN.md):
- **>= 80 % success on seen objects** over 20 trials;
- **< 5 % wrong-object picks** across all splits;
- **30 min unattended without a crash**.

The splits and metrics match 02's sim eval (`scripts/run_vla.py --objects --split ...`), so sim and real numbers
can be compared directly.

## Splits (20 trials each, 60 in total)
| Split | Target objects | Phrasing |
|---|---|---|
| `seen` | objects in the training data | 02 `objects.TEMPLATES` (training wordings) |
| `unseen_phrasing` | the same seen objects | 02 `objects.EVAL_ONLY_TEMPLATES`, never in training ("the lemon goes in the tray") |
| `unseen_object` | held-out objects: 02 `heldout_targets` (plum, dice), or your own via `--unseen` | training wordings |

All trials use **bin 1 (the tray)**. That makes the numbers comparable with 02's sim eval, and the VLA was only trained
on the tray. Test bins 2 and 3 separately with the expert and report those numbers on their own.

## Before a session
1. Run `python eval/record_trial.py schedule --session <date>_<policy> --objects lemon,marker,...` with the real
   objects you own (`--unseen` for the held-out set). The schedule is seeded, so rerunning it gives the same trials.
2. Check the cell against `config/cell.yaml`:
   - the arm is clamped;
   - the bins sit at their measured centres;
   - the lighting is noted (room lights on, blinds state);
   - the cameras are where the sim puts them.
3. Home the arm (UI "Home"), and check that the e-stop works once (press it, then reset).
4. Write the policy (expert, or `vla:<checkpoint>`) and the calibration file state in the session name or `--notes`.

## Each trial
1. Run `python eval/record_trial.py next --session S`. It prints the target, the number of distractors (2-4) and the
   exact sentence.
2. **Reset the scene:**
   - Empty all bins.
   - Place the target and the distractors in the object area: the arc 16-26 cm from the base axis, from 43° right to
     29° left of straight ahead.
   - Keep objects at least 1.5 cm apart and at least 9 cm from the base.
   - Lay long objects (banana, marker) pointing away from the base. The claw closes across the arm's heading, so
     02 places them radially.
   - When the split's object has a look-alike (lemon and golf ball, strawberry and red cube, ...), include it about
     70 % of the time, as 02's `sample_episode` does.
   - Vary the positions between trials. Never use the same layout twice in a row.
3. Type or say the sentence **exactly as printed** into the UI. Start a stopwatch when you press Enter.
4. Stop the clock when the arm is back home or after **60 s**, whichever comes first.
5. Record the trial with `python eval/record_trial.py add --session S --outcome <o> --seconds <t> [--picked X] [--notes ...]`.

## What counts
| Outcome | Rule |
|---|---|
| `success` | The **target** rests inside bin 1, **nothing else** went into any bin, and the arm returned home. One retry (the app's retry-once) is allowed inside the 60 s. |
| `wrong_object` | **Any other object** ended up in a bin, or the arm lifted another object clear of the table, whether or not the target also made it. This is the "did it read the name" metric: report it separately and never fold it into `fail`. |
| `fail` | The target did not end up in the bin (missed grasp, dropped on the way, timeout) and no wrong object moved. |
| `not_found` | The app answered "I can't find the X" while the X was on the table. Also count a correct "can't find" when the object really was absent, but log that in `--notes` (it is a separate sanity check, not a trial). |
| `estop` | You had to press the e-stop. Write why in `--notes`. It counts as a failure in the success rate. |
| `skip` | The setup was wrong (you misplaced something), not the robot. It is excluded from statistics. Use it rarely and always explain. |

A knocked-over distractor that stays on the table is not a wrong object; note it. An object resting on the bin's rim
is not "in the bin" and counts as `fail`.

## After a session
1. Run `python eval/record_trial.py summary --session S`. It prints per-split success with a Wilson 95% CI (the same
   formula as 02's `run_vla.py`), the wrong-object rate, the not-found rate, seconds per pick and the exit criteria.
2. Commit `eval/trials/S_schedule.json` and `eval/trials/S.jsonl`. They are the results. Add a dated entry to
   `HISTORY.md` with the numbers and the main failure modes.
3. Running 20 trials gives a wide interval: 16/20 = 80 % has a 95 % CI of 58-92 %. Claim ">= 80 %" only with that
   caveat, or run 50 trials.

## Unattended run (exit criterion 3)
Queue "clear the desk" repeatedly with 3-5 objects for 30 min, resetting by hand between requests. Pass: no crash, no
watchdog e-stop and no safety violation in `logs/runs/*.jsonl`. Every `pick_result` is in the log.
