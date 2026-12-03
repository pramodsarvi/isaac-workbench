"""Wilson CI (same formula as 02 run_vla.py), split summaries, exit criteria, record_trial CLI."""
import os
import re

import numpy as np
import pytest

import record_trial as RT
from desk_sorter import paths, stats


def _wilson_02():
    """Pull the nested wilson() out of 02's run_vla.py source (it cannot be imported: it starts Isaac Sim)."""
    src = open(os.path.join(paths.ROARM02, "scripts", "run_vla.py")).read()
    m = re.search(r"    def wilson\(k, n, z=1.96\):\n(?:        .*\n)+", src)
    ns = {"np": np}
    exec(m.group(0).replace("\n    ", "\n").strip(), ns)
    return ns["wilson"]


def test_wilson_matches_02():
    w02 = _wilson_02()
    for k, n in ((0, 20), (5, 20), (16, 20), (20, 20), (37, 100)):
        assert np.allclose(stats.wilson(k, n), np.clip(w02(k, n), 0, 1), atol=1e-12)
    lo, hi = stats.wilson(16, 20)
    assert 0.57 < lo < 0.60 and 0.91 < hi < 0.93


def test_summary_and_exit_criteria():
    trials = [{"split": "seen", "target": "lemon", "outcome": "success", "seconds": 10}] * 17 + \
             [{"split": "seen", "target": "marker", "outcome": "fail", "seconds": 20}] * 3 + \
             [{"split": "unseen_object", "target": "plum", "outcome": "wrong_object"}] + \
             [{"split": "unseen_object", "target": "plum", "outcome": "success"}] * 19
    s = stats.summarize(trials)
    assert s["seen"]["success_rate"] == 0.85 and s["seen"]["per_object"] == {"lemon": "17/17", "marker": "0/3"}
    assert s["seen"]["mean_seconds"] == pytest.approx(11.5)
    assert s["unseen_object"]["wrong_object_rate"] == 0.05
    c = stats.exit_criteria(s)
    assert c["seen_success_ok"] and c["seen_n_ok"] and c["wrong_object_ok"]    # 1/40 = 2.5% < 5%


def test_record_trial_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(RT, "TRIALS", str(tmp_path))
    RT.main(["schedule", "--session", "t", "--per-split", "20", "--objects", "lemon,marker,red cube"])
    sched, trials = RT.load("t", str(tmp_path))
    assert len(sched) == 60 and trials == []
    assert {s["split"] for s in sched} == set(stats.SPLITS)
    up = [s for s in sched if s["split"] == "unseen_phrasing"]
    from roarm import objects as O
    assert all(any(s["phrase"] == t.format(name=a) for t in O.EVAL_ONLY_TEMPLATES
                   for a in ("lemon", "marker", "red cube")) for s in up)
    assert {s["target"] for s in sched if s["split"] == "unseen_object"} <= {"plum", "dice"}
    for i in range(20):
        RT.add("t", "success" if i < 17 else "fail", str(tmp_path), seconds=12.0)
    RT.add("t", "wrong_object", str(tmp_path), picked="banana")
    _, trials = RT.load("t", str(tmp_path))
    s, crit = RT.summary(trials)
    assert s["seen"]["n"] == 20 and s["seen"]["success"] == 17
    assert s["unseen_phrasing"]["wrong_object_rate"] == 1.0
    assert crit["seen_success_ok"] and crit["wrong_object_ok"]              # 1/21 = 4.8% < 5%
    RT.add("t", "wrong_object", str(tmp_path))
    assert not RT.summary(RT.load("t", str(tmp_path))[1])[1]["wrong_object_ok"]   # 2/22 > 5%
    with pytest.raises(ValueError):
        RT.add("t", "great", str(tmp_path))
