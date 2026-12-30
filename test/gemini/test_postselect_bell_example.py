"""Run the local Bell example and check selection against known Steane rows."""

import runpy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def example():
    root = Path(__file__).resolve().parents[2]
    path = root / "docs/digital/examples/gemini_logical/postselect_bell.py"
    return runpy.run_path(str(path))


def test_bell_shots_keep_original_ids(example):
    raw = np.full((5, 14), False, dtype=object)
    raw[0, :] = None  # All lost would look quiet if converted to ones.
    raw[1, :7] = True  # Logical 10.
    raw[2, 0] = True  # Trigger a detector.
    raw[3, 7] = None  # Loss in the second block.
    raw[4, 7:] = True  # Logical 01.

    loss, ids, bits = example["select_shots"](raw, example["converter"])

    np.testing.assert_array_equal(loss, [True, False, False, True, False])
    np.testing.assert_array_equal(ids, [1, 4])
    np.testing.assert_array_equal(bits, [[1, 0], [0, 1]])


@pytest.mark.parametrize("lost", [True, False])
def test_no_kept_bell_shots(example, lost):
    raw = np.full((3, 14), False, dtype=object)
    raw[:, 0] = None if lost else True

    loss, ids, bits = example["select_shots"](raw, example["converter"])

    assert np.all(loss == lost)
    assert ids.size == 0
    assert bits.shape == (0, 2)
