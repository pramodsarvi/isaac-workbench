"""CPU tests for the open_duck_mini_v2 VLA glue (no Isaac): spec matches the RL command ranges, thin scripts compile, the
mock pipeline runs end to end with this robot's limits."""
import os, sys, glob
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "..", "common"))
from open_duck_mini.vla import SPEC  # noqa: E402  (imports vla_cmd only: no torch/isaac at module level)
from vla_cmd import rollout as R  # noqa: E402
from vla_cmd.kinsim import KinSim  # noqa: E402


def test_spec_ranges_and_layout():
    assert SPEC.name == "open_duck_mini_v2" and SPEC.to_env_cmd([0.1, 0.0, 0.2]).shape == (3,)
    assert SPEC.holonomic is True
    assert "torch" not in sys.modules


def test_all_vla_scripts_compile():
    for f in glob.glob(os.path.join(ROOT, "scripts/vla_*.py")) + [os.path.join(ROOT, "tools/to_lerobot.py")]:
        compile(open(f).read(), f, "exec")


def test_scripted_baseline_on_mock_with_this_robot():
    r = R.evaluate(KinSim(SPEC, render=False), SPEC, R.ScriptedBaseline(SPEC), "t", episodes=24, log=lambda *_: None)
    assert r["success_rate"] == 1.0


def test_collect_mock(tmp_path):
    r = R.collect(KinSim(SPEC), SPEC, str(tmp_path), 6, log=lambda *_: None)
    assert r["kept"] >= 4
