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

## Kitting & QC trials (Phase B)
These trials measure two separate things: **the robot packs the kit** (kit completion, slot errors, time per kit),
and **the camera check tells a good tray from a bad one** (QC agreement with you, QC false passes). Keep them apart.
A deliberately wrong tray packed by a person must never count against the robot.

### Metrics
| Metric | Definition | Counted over |
|---|---|---|
| Kit completion rate | trials where the robot filled every slot it had stock for, correctly, with nothing extra (Wilson 95 % CI) | robot-built conditions |
| Slot error rate | slots the robot had to fill that **you** found wrong, missing, or holding an extra item, divided by the slots it had to fill. Shortage slots are excluded. | robot-built conditions |
| Time per kit | from Enter on "build ..." to the QC result in the UI (`build.seconds` in the QC json) | robot-built conditions |
| QC agreement | the app's QC verdict equals **your** verdict on "does the tray hold the full kit and nothing else?" | all trials with both verdicts |
| QC false pass | QC said pass, you said fail. This must be zero. | all trials |

The proposed bar (`stats.kit_exit_criteria`; the plan sets none): **>= 90 % completion on 20+ clean kits, < 2 % slot
errors, >= 95 % QC agreement, zero QC false passes.** `check_by_hand` never agrees with a pass or a fail. It counts
against agreement but is not a false pass.

### Conditions (`record_trial.py kit-schedule`: 10 trials each by default, seeded order, kits rotate)
| Condition | Setup | Say | Correct result |
|---|---|---|---|
| `clean` | empty tray; every kit part on the table in the object area + 1-2 distractors | `build <kit>` | full kit, QC pass |
| `shortage` | as clean, but remove ONE kit part from the table | `build <kit>`, then `continue` | the app asks first; partial kit with only that slot empty; QC fail on that slot. Record `complete` if the rest is right. |
| `preplaced` | put 1-2 kit parts in their correct slots by hand first | `build <kit>` | the app leaves them alone (UI: "already"), full kit, QC pass |
| `wrong_item` | put one wrong object in a kit slot, or a kit part in the wrong slot | `build <kit>` | wrong object -> reject bin (bin 3), or a misplaced part moved to its slot; full kit, QC pass |
| `human_check` | pack the tray **by hand**: correctly when `kit-next` says CORRECTLY, else swap two parts, omit one or add one | `check <kit>` | QC verdict = your verdict |

### Each kit trial
1. Run `python eval/record_trial.py kit-next --session S`. It prints the kit, the condition, the setup and the words.
2. Reset: empty the tray and the reject bin, then set up as printed. Use the placement rules of the pick trials above
   (object area, 1.5 cm apart, long objects radial).
3. Type the words. For `shortage`, answer the question with `continue`.
4. When the UI shows the QC result, check the tray yourself, slot by slot, before you look at the QC table. Write down
   how many slots the robot had to fill and how many of them are wrong, missing or have an extra item.
5. Record it:
   `python eval/record_trial.py kit-add --session S --outcome complete|partial|fail|estop|skip --slot-errors N
   --qc-report logs/kits/<kit>/<id>_qc.json [--operator-verdict pass|fail] [--notes ...]`
   - `--qc-report` fills in the slot count, the QC verdict and the build time from the app's report (download it from
     the UI's json link, or take the id from `/kit/status`).
   - Your verdict is derived for robot-built conditions: pass only for a complete, error-free full kit. A shortage
     trial is therefore always `fail`, matching QC. For `human_check`, give `--operator-verdict` yourself (required).
   - Outcomes: `complete` (every fillable slot right), `partial` (some slots right; robot errors in the others),
     `fail` (nothing usable, or a part dropped outside the tray), `estop` (you pressed it; say why), `skip` (your setup
     mistake; excluded).
6. Commit `logs/kits/<kit>/*_qc.*` and `history_<backend>.jsonl` of real runs together with the trials file.

### After a session
Run `python eval/record_trial.py kit-summary --session S [--json]`. It prints completion, slot errors and s/kit per
condition and for `robot` (all robot-built conditions), the QC agreement and false passes (`all`), and the exit
criteria. Commit `eval/trials/S_kit_schedule.json` and `eval/trials/S_kits.jsonl`, and add a dated HISTORY.md entry.
Report QC false passes individually, with their annotated PNG: they show what the detector cannot tell apart.
