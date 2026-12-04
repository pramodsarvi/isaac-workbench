"""CPU tests of the data contract (no Isaac Sim, no torch):  python -m pytest tests"""
import os

import numpy as np
import pytest

from jetbot_nav import contract as C

SRC = os.path.join(os.path.dirname(__file__), "..", "src", "jetbot_nav")


def test_dims_fit_smolvla_padding_and_names_are_consistent():
    assert C.STATE_DIM == len(C.STATE_KEYS) == C.LIDAR_BINS + 2 == 20
    assert C.ACTION_DIM == len(C.ACTION_KEYS) == 2
    assert C.STATE_DIM <= 32 and C.ACTION_DIM <= 32            # smolvla_base max_state_dim / max_action_dim
    assert C.STATE_KEYS[-2:] == C.ACTION_KEYS and C.IMG == 256


def test_limits_match_the_ppo_env_source():
    """nav_env imports torch so read its constants from the source: the contract must not drift from the PPO limits."""
    import ast
    consts = {}
    for node in ast.parse(open(os.path.join(SRC, "nav_env.py")).read()).body:
        if isinstance(node, ast.Assign):
            try:
                val = ast.literal_eval(node.value)
            except ValueError:
                continue
            for t in node.targets:
                if isinstance(t, ast.Name):
                    consts[t.id] = val
                elif isinstance(t, ast.Tuple):
                    consts.update(zip([e.id for e in t.elts], val))
    get = consts.__getitem__
    assert (get("V_MAX"), get("V_MIN"), get("W_MAX"), get("MAX_R")) == (C.V_MAX, C.V_MIN, C.W_MAX, C.LIDAR_MAX_R)
    assert get("K") == C.LIDAR_RAW_BINS and round(1 / get("DT")) == C.FPS and get("ROBOT_R") == 0.12


def test_pack_state_pools_normalises_and_appends_velocity():
    raw = np.linspace(0.05, 2.5, 36)
    s = C.pack_state(raw, 0.2, -0.5)
    assert s.shape == (20,) and s.dtype == np.float32
    assert np.allclose(s[:18], raw.reshape(18, 2).min(-1) / 2.5)
    assert np.allclose(s[-2:], [0.2, -0.5])
    assert C.pack_state(np.full(36, 9.0), 0, 0)[:18].max() == 1.0       # clipped at the lidar cap


def test_clip_action_respects_robot_limits():
    assert C.clip_action([5, -9]) == (C.V_MAX, -C.W_MAX)
    assert C.clip_action([-1, 9]) == (C.V_MIN, C.W_MAX)


def test_instructions_and_colour_parsing():
    assert C.instruction("red") == "go to the red box"
    assert C.eval_instruction("blue") == "go to the blue box"
    held = C.eval_instruction("blue", "heldout")
    assert all(held != t.format(c="blue") for t in C.TRAIN_TEMPLATES)
    for c in C.COLOURS:
        for i in range(len(C.TRAIN_TEMPLATES)):
            assert C.parse_colour(C.instruction(c, i)) == c
        assert C.parse_colour(C.eval_instruction(c, "heldout")) == c
    assert C.parse_colour("go to the box") is None and C.parse_colour("red or blue") is None
    with pytest.raises(ValueError):
        C.eval_instruction("red", "nope")


def test_train_and_eval_rng_streams_are_disjoint_and_guarded():
    with pytest.raises(ValueError):
        C.train_rng(1000, 0)
    with pytest.raises(ValueError):
        C.eval_rng(999)
    a, b = C.train_rng(5, 7).integers(1 << 30, size=8), C.eval_rng(1007).integers(1 << 30, size=8)
    assert (a != b).any()
    assert (C.train_rng(5, 7).integers(1 << 30, size=8) == a).all()     # deterministic
