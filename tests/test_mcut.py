"""MCut tests: filter >= 0.05, descending, midpoint of the largest gap, edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from booru_dataset_tagger.core.pipeline import (
    MCUT_FALLBACK,
    MCUT_MIN_PROBABILITY,
    mcut,
)


def test_constants() -> None:
    assert MCUT_MIN_PROBABILITY == 0.05
    assert MCUT_FALLBACK == 0.5


def test_filters_below_floor_sorts_and_takes_the_midpoint_of_the_largest_gap() -> None:
    # p = [0.9, 0.8, 0.1]; gaps 0.1 and 0.7 -> k = 1 -> (0.8 + 0.1) / 2
    assert mcut([0.1, 0.9, 0.04, 0.8]) == pytest.approx(0.45)
    # a second layout: p = [0.7, 0.65, 0.6, 0.2]; gaps 0.05, 0.05, 0.4 -> k = 2
    assert mcut([0.2, 0.7, 0.65, 0.6]) == pytest.approx(0.4)


def test_floor_is_inclusive() -> None:
    assert mcut([0.9, 0.05]) == pytest.approx((0.9 + 0.05) / 2.0)
    assert mcut([0.05, 0.04]) == pytest.approx(0.5)  # only one value reaches the floor
    assert mcut([0.05, 0.05]) == pytest.approx(0.05)


def test_fallback_when_fewer_than_two_values_reach_the_floor() -> None:
    assert mcut([]) == 0.5
    assert mcut([0.9]) == 0.5
    assert mcut([0.04, 0.03, 0.01]) == 0.5
    assert mcut(np.array([], dtype=np.float32)) == 0.5
    assert mcut(np.array([0.0499], dtype=np.float32)) == 0.5


def test_all_equal_returns_the_common_value() -> None:
    assert mcut([0.7, 0.7, 0.7]) == pytest.approx(0.7)
    assert mcut([0.2, 0.2]) == pytest.approx(0.2)
    assert mcut([0.05, 0.05, 0.05]) == pytest.approx(0.05)


def test_tied_largest_gaps_take_the_first_highest_gap() -> None:
    # gaps 0.25 and 0.25 (exact in binary) -> argmax picks index 0 -> the
    # gap at the highest scores: (0.75 + 0.5) / 2
    assert mcut([0.75, 0.5, 0.25]) == pytest.approx(0.625)
    assert mcut([0.25, 0.5, 0.75]) == pytest.approx(0.625)
    assert mcut([1.0, 0.5, 0.0]) == pytest.approx(0.75)


def test_accepts_numpy_arrays_and_ignores_nan() -> None:
    assert mcut(np.array([0.9, 0.8, 0.1], dtype=np.float32)) == pytest.approx(0.45)
    assert mcut(np.array([0.9, np.nan, 0.1], dtype=np.float32)) == pytest.approx(0.5)


def test_does_not_mutate_the_input() -> None:
    scores = np.array([0.1, 0.9, 0.8], dtype=np.float32)
    original = scores.copy()
    mcut(scores)
    np.testing.assert_array_equal(scores, original)
