"""Promotion tests: the D-003 curve, the once-per-tag rule, immunity."""

from __future__ import annotations

import itertools
import math

import pytest
from pipeline_helpers import make_output

from booru_dataset_tagger.core.pipeline import (
    PROMOTION_KNEE,
    PROMOTION_TAIL,
    PredictOptions,
    evaluate_pipeline,
    promote,
    run_pipeline,
)


def _tail(s: float) -> float:
    return PROMOTION_KNEE + PROMOTION_TAIL * (
        1.0 - math.exp(-(s - PROMOTION_KNEE) / PROMOTION_TAIL)
    )


def test_constants() -> None:
    assert PROMOTION_KNEE == 0.9
    assert PROMOTION_TAIL == 0.1


def test_c1_doubles_below_the_knee() -> None:
    for p in (0.0, 0.1, 0.2, 0.3, 0.45):
        assert promote(p, 1.0) == pytest.approx(2.0 * p)
    assert promote(0.2, 0.5) == pytest.approx(0.3)
    assert promote(0.4, 0.25) == pytest.approx(0.5)


def test_knee_is_continuous_with_matching_slope() -> None:
    assert promote(0.45, 1.0) == pytest.approx(0.9)  # s = 0.45 * 2 = 0.9
    eps = 1e-6
    # with c = 1, s = 2p: d(promote)/dp = 2 * d(promote)/ds = 2 on both sides
    left = (promote(0.45, 1.0) - promote(0.45 - eps, 1.0)) / eps
    right = (promote(0.45 + eps, 1.0) - promote(0.45, 1.0)) / eps
    assert left == pytest.approx(2.0, abs=1e-4)
    assert right == pytest.approx(2.0, abs=1e-4)


def test_above_the_knee_follows_the_exponential_tail() -> None:
    # p = 0.8, c = 1 -> s = 1.6 -> 0.9 + 0.1 * (1 - exp(-7))
    assert promote(0.8, 1.0) == pytest.approx(_tail(1.6))
    assert promote(0.9, 1.0) == pytest.approx(_tail(1.8))
    assert promote(0.95, 0.1) == pytest.approx(_tail(0.95 * 1.1))


def test_asymptote_never_reaches_one() -> None:
    for p in (0.9, 0.95, 0.999, 1.0):
        for c in (0.01, 0.1, 1.0, 10.0, 1000.0):
            value = promote(p, c)
            assert value < 1.0
            assert value >= min(p, PROMOTION_KNEE)
    assert promote(0.99, 1000.0) > 0.999999


def test_monotone_in_score_and_coefficient() -> None:
    scores = [0.0, 0.05, 0.2, 0.45, 0.6, 0.9, 0.95, 0.999]
    coefficients = [0.0, 0.1, 0.5, 1.0, 2.0, 10.0]
    for c in coefficients:
        values = [promote(p, c) for p in scores]
        assert all(b >= a for a, b in itertools.pairwise(values))
    # monotone in the coefficient below the knee (above it, c=0 is the
    # identity while c>0 applies the cap, so the curve compresses a p > 0.9)
    for p in (0.0, 0.05, 0.2, 0.45, 0.6, 0.9):
        values = [promote(p, c) for c in coefficients]
        assert all(b >= a for a, b in itertools.pairwise(values))


def test_c0_is_a_noop_everywhere() -> None:
    for p in (0.0, 0.2, 0.45, 0.9, 0.95, 0.999):
        assert promote(p, 0.0) == p


def test_negative_coefficient_is_rejected() -> None:
    with pytest.raises(ValueError, match="finite number >= 0"):
        promote(0.5, -0.1)
    with pytest.raises(ValueError, match="finite number >= 0"):
        promote(0.5, float("nan"))


def test_applied_once_per_tag_after_the_ensemble_average() -> None:
    # mean(0.8, 0.4) = 0.6 -> promote(0.6, 1) = tail(1.2) ~= 0.99502.
    # Promoting each model first and averaging would give ~0.8995 instead.
    a = make_output("a", ["x"], [0.8])
    b = make_output("b", ["x"], [0.4])
    request = PredictOptions(positives=[("x", 1.0)], static_threshold=0.0, max_tags=None)
    tags = run_pipeline({"a": a, "b": b}, request)
    assert len(tags) == 1
    expected = _tail(1.2)
    per_model_then_mean = (_tail(1.6) + promote(0.4, 1.0)) / 2.0
    assert tags[0].score == pytest.approx(expected, abs=1e-9)
    assert abs(tags[0].score - per_model_then_mean) > 0.05
    assert tags[0].promoted is True
    assert tags[0].sources == ("a", "b")


def test_promoted_tag_is_kept_below_threshold_and_flagged() -> None:
    model = make_output("m", ["x", "y"], [0.2, 0.9])
    plain = run_pipeline({"m": model}, PredictOptions(max_tags=None))
    assert [tag.tag for tag in plain] == ["y"]  # x misses the 0.5 default

    request = PredictOptions(positives=[("x", 0.1)], max_tags=None)
    tags = {tag.tag: tag for tag in run_pipeline({"m": model}, request)}
    assert set(tags) == {"x", "y"}
    assert tags["x"].promoted is True
    assert tags["x"].score == pytest.approx(0.22, abs=1e-7)  # 0.2 * 1.1
    assert tags["y"].promoted is False


def test_promoted_tag_is_kept_below_the_mcut_cutoff_and_does_not_move_it() -> None:
    model = make_output(
        "m",
        ["a", "b", "c", "d", "e", "f"],
        [0.9, 0.85, 0.8, 0.75, 0.51, 0.3],
    )
    without = evaluate_pipeline({"m": model}, PredictOptions(mcut=True, max_tags=None))
    assert without.mcut_threshold == pytest.approx(0.63)  # (0.75 + 0.51) / 2
    assert [tag.tag for tag in without.tags] == ["a", "b", "c", "d"]

    # f is promoted far above the cutoff but the cutoff stays on the un-promoted scores
    with_promotion = evaluate_pipeline(
        {"m": model},
        PredictOptions(mcut=True, positives=[("f", 10.0)], max_tags=None),
    )
    assert with_promotion.mcut_threshold == pytest.approx(0.63)
    by_name = {tag.tag: tag for tag in with_promotion.tags}
    assert by_name["f"].promoted is True
    assert by_name["f"].score == pytest.approx(_tail(0.3 * 11.0))


def test_promoted_tag_is_kept_even_below_the_mcut_cutoff() -> None:
    model = make_output("m", ["a", "b", "c", "d"], [0.9, 0.85, 0.8, 0.3])
    outcome = evaluate_pipeline(
        {"m": model}, PredictOptions(mcut=True, max_tags=None)
    )
    # p = [0.9, 0.85, 0.8, 0.3]; gaps 0.05, 0.05, 0.5 -> cutoff 0.55
    assert outcome.mcut_threshold == pytest.approx(0.55)
    assert [tag.tag for tag in outcome.tags] == ["a", "b", "c"]
    promoted = evaluate_pipeline(
        {"m": model},
        PredictOptions(mcut=True, positives=[("d", 0.1)], max_tags=None),
    )
    by_name = {tag.tag: tag for tag in promoted.tags}
    assert by_name["d"].promoted is True
    assert by_name["d"].score == pytest.approx(0.33, abs=1e-7)  # below the 0.55 cutoff


def test_immune_positives_skips_promotion() -> None:
    model = make_output("m", ["x", "y"], [0.2, 0.6])
    request = PredictOptions(
        positives=[("x", 10.0), ("y", 1.0)],
        immune_positives=True,
        max_tags=None,
    )
    tags = run_pipeline({"m": model}, request)
    assert [tag.tag for tag in tags] == ["y"]  # x is scored normally and misses
    assert tags[0].promoted is False
    assert tags[0].score == pytest.approx(0.6, abs=1e-7)


def test_c0_positive_is_flagged_promoted_and_kept() -> None:
    model = make_output("m", ["x"], [0.2])
    tags = run_pipeline(
        {"m": model},
        PredictOptions(positives=[("x", 0.0)], max_tags=None),
    )
    assert len(tags) == 1
    assert tags[0].promoted is True
    assert tags[0].score == pytest.approx(0.2, abs=1e-7)


def test_positive_matching_is_case_insensitive_and_uses_the_vocabulary_spelling() -> None:
    model = make_output("m", ["1girl", "solo"], [0.2, 0.1])
    request = PredictOptions(positives=[("1GIRL", 0.1)], max_tags=None)
    tags = run_pipeline({"m": model}, request)
    assert [tag.tag for tag in tags] == ["1girl"]
    assert tags[0].promoted is True
