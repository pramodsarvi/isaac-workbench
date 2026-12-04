"""CPU tests of the data contract (no Isaac Sim, no torch):  python -m pytest tests"""
import numpy as np
import pytest

from nova_carter import contract as C


def test_dims_fit_smolvla_padding_and_names_are_consistent():
    assert C.STATE_DIM == len(C.STATE_KEYS) == 2 and C.ACTION_DIM == len(C.ACTION_KEYS) == 2
    assert C.STATE_DIM <= 32 and C.ACTION_DIM <= 32            # smolvla_base max_state_dim / max_action_dim
    assert C.IMG == 256 and C.CAMERA_KEY == "observation.images.camera1"


def test_pack_state_is_the_measured_velocity():
    s = C.pack_state(0.25, -0.5)
    assert s.shape == (2,) and s.dtype == np.float32 and np.allclose(s, [0.25, -0.5])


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
