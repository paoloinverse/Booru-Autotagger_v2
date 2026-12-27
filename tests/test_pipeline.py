"""run_pipeline end-to-end tests with synthetic vectors (no weights)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pipeline_helpers import make_output

from booru_dataset_tagger.core.pipeline import (
    ImageResult,
    ModelOutput,
    PredictOptions,
    TagResult,
    evaluate_pipeline,
    filter_negatives,
    run_pipeline,
    validate_positives,
)
from booru_dataset_tagger.core.thresholds import ThresholdArtifacts


def _per_category(slug: str, values: dict[str, float]) -> ThresholdArtifacts:
    return ThresholdArtifacts(slug=slug, kind="per_category", per_category=dict(values))


def test_run_pipeline_end_to_end() -> None:
    # model a: general threshold 0.4, character threshold 0.6
    a = make_output(
        "a",
        ["1girl", "solo", "watermark", "character_x", "low"],
        [0.8, 0.5, 0.9, 0.5, 0.1],
        ["general", "general", "general", "character", "general"],
        artifacts=_per_category("a", {"general": 0.4, "character": 0.6}),
    )
    # model b: only knows 1girl and solo, general threshold 0.6
    b = make_output(
        "b",
        ["1girl", "solo"],
        [0.2, 0.7],
        ["general", "general"],
        artifacts=_per_category("b", {"general": 0.6}),
    )
    request = PredictOptions(
        positives=[("low", 2.0)],  # 0.1 * 3 = 0.3 -> kept despite the threshold
        negatives=["water"],
        max_tags=10,
    )
    tags = run_pipeline({"a": a, "b": b}, request)
    by_name = {tag.tag: tag for tag in tags}
    assert set(by_name) == {"1girl", "solo", "low"}
    # 1girl: mean(0.8, 0.2) = 0.5; a clears 0.4 -> emitted
    assert by_name["1girl"].score == pytest.approx(0.5, abs=1e-7)
    assert by_name["1girl"].sources == ("a", "b")
    assert by_name["1girl"].promoted is False
    # solo: mean(0.5, 0.7) = 0.6; b clears 0.6 -> emitted
    assert by_name["solo"].score == pytest.approx(0.6, abs=1e-7)
    # watermark: 0.9 clears, but the negative substring drops it
    # character_x: 0.5 < 0.6 -> not emitted
    # low: promoted to 0.3, flagged and kept despite 0.1 < 0.4
    assert by_name["low"].score == pytest.approx(0.3, abs=1e-7)
    assert by_name["low"].promoted is True
    # order: general bin descending (solo 0.6, 1girl 0.5, low 0.3)
    assert [tag.tag for tag in tags] == ["solo", "1girl", "low"]


def test_negative_substrings_are_case_insensitive_and_substring() -> None:
    model = make_output(
        "m",
        ["watermark", "Watermark_text", "text_box", "1girl", "solo"],
        [0.9, 0.9, 0.9, 0.9, 0.9],
    )
    tags = run_pipeline(
        {"m": model},
        PredictOptions(static_threshold=0.0, negatives=["WATER", "Text"], max_tags=None),
    )
    assert [tag.tag for tag in tags] == ["1girl", "solo"]
    # empty / whitespace-only negatives are ignored (equal scores tie-break by name)
    assert [
        tag.tag
        for tag in run_pipeline(
            {"m": model},
            PredictOptions(static_threshold=0.0, negatives=["", "   "], max_tags=None),
        )
    ] == ["1girl", "Watermark_text", "solo", "text_box", "watermark"]


def test_filter_negatives_direct() -> None:
    tags = [
        TagResult("watermark", 0.9, "general", False, ("m",)),
        TagResult("1girl", 0.9, "general", False, ("m",)),
    ]
    assert [tag.tag for tag in filter_negatives(tags, ["WATER"])] == ["1girl"]
    assert [tag.tag for tag in filter_negatives(tags, ["WATER"], immune=True)] == [
        "watermark",
        "1girl",
    ]
    assert [tag.tag for tag in filter_negatives(tags, [])] == ["watermark", "1girl"]


def test_immune_negatives_skips_the_negative_filter() -> None:
    model = make_output("m", ["watermark", "1girl"], [0.9, 0.9])
    request = PredictOptions(
        static_threshold=0.0,
        negatives=["water"],
        immune_negatives=True,
        max_tags=None,
    )
    assert [tag.tag for tag in run_pipeline({"m": model}, request)] == ["1girl", "watermark"]


def test_promoted_tag_vs_negative_collision_is_not_resolved_per_image() -> None:
    # D-002: the promoted tag wins by removing the conflicting negative entry in
    # the list editor; the per-image filter itself is mechanical.
    model = make_output("m", ["watermark", "1girl"], [0.2, 0.9])
    request = PredictOptions(positives=[("watermark", 5.0)], negatives=["water"], max_tags=None)
    assert [tag.tag for tag in run_pipeline({"m": model}, request)] == ["1girl"]


def test_positive_validation_accepts_vocabulary_spellings_and_rejects_unknown() -> None:
    a = make_output("a", ["1girl", "solo"], [0.1, 0.1])
    b = make_output("b", ["1girl", "smile"], [0.1, 0.1])
    result = validate_positives(
        [
            ("1GIRL", 1.0),
            {"tag": "Smile", "coefficient": 0.5},
            ("not_a_tag", 2.0),
            ("", 1.0),
            ("solo", -1.0),
        ],
        {"a": a, "b": b},
    )
    assert result.valid == [("1girl", 1.0), ("smile", 0.5)]
    assert [entry.tag for entry in result.rejected] == ["not_a_tag", "", "solo"]
    assert all(entry.message for entry in result.rejected)
    assert len(result.warnings) == 3
    assert any("not in the vocabulary" in message for message in result.warnings)
    assert any("empty tag name" in message for message in result.warnings)
    assert any("coefficient must be a finite number >= 0" in message for message in result.warnings)


def test_positive_validation_accepts_name_lists_and_single_objects() -> None:
    result = validate_positives([("A", 1.0)], [{"a", "b"}])
    assert result.valid == [("a", 1.0)]
    assert result.rejected == []
    single = make_output("m", ["only"], [0.1])
    result = validate_positives([("ONLY", 1.0)], single)
    assert result.valid == [("only", 1.0)]


def test_validate_positives_then_run_pipeline() -> None:
    model = make_output("m", ["1girl", "solo"], [0.1, 0.9])
    validation = validate_positives([("1GIRL", 2.0), ("bogus", 1.0)], {"m": model})
    assert validation.warnings
    assert validation.rejected[0].message
    tags = run_pipeline(
        {"m": model},
        PredictOptions(positives=validation.valid, max_tags=None),
    )
    by_name = {tag.tag: tag for tag in tags}
    assert set(by_name) == {"1girl", "solo"}
    assert by_name["1girl"].promoted is True
    assert by_name["1girl"].score == pytest.approx(0.3, abs=1e-7)


def test_mcut_on_vs_off_on_the_same_scores() -> None:
    names = ["a", "b", "c", "d", "e", "f"]
    probs = [0.9, 0.85, 0.8, 0.75, 0.51, 0.3]
    model = make_output("m", names, probs)
    off = evaluate_pipeline({"m": model}, PredictOptions(max_tags=None))
    assert off.mcut_threshold is None
    assert [tag.tag for tag in off.tags] == ["a", "b", "c", "d", "e"]  # >= 0.5

    on = evaluate_pipeline({"m": model}, PredictOptions(mcut=True, max_tags=None))
    assert on.mcut_threshold == pytest.approx(0.63)  # (0.75 + 0.51) / 2
    assert [tag.tag for tag in on.tags] == ["a", "b", "c", "d"]

    # MCut leaves the per-model values untouched: off again gives the same result
    again = evaluate_pipeline({"m": model}, PredictOptions(max_tags=None))
    assert again.tags == off.tags
    assert again.mcut_threshold is None


def test_mcut_ignores_the_per_model_thresholds_and_restores_them_when_off() -> None:
    model = make_output("m", ["a", "b", "c"], [0.9, 0.8, 0.3])
    request_off = PredictOptions(
        user_thresholds={"general": 0.85}, max_tags=None
    )
    off = run_pipeline({"m": model}, request_off)
    assert [tag.tag for tag in off] == ["a"]
    on = run_pipeline(
        {"m": model},
        PredictOptions(user_thresholds={"general": 0.85}, mcut=True, max_tags=None),
    )
    # p = [0.9, 0.8, 0.3]; gaps 0.1, 0.5 -> cutoff 0.55 -> a, b
    assert [tag.tag for tag in on] == ["a", "b"]
    assert [tag.tag for tag in run_pipeline({"m": model}, request_off)] == ["a"]


def test_per_model_thresholds_are_not_mutated() -> None:
    artifacts = ThresholdArtifacts(
        slug="m",
        kind="per_category+per_tag",
        per_category={"general": 0.4},
        per_tag=np.array([0.1, np.nan], dtype=np.float32),
        per_tag_enabled_by_default=False,
    )
    model = make_output("m", ["a", "b"], [0.9, 0.2], artifacts=artifacts)
    user = {"general": 0.3, ("m", "general"): 0.25}
    user_copy = dict(user)
    per_tag_copy = artifacts.per_tag.copy()
    request = PredictOptions(user_thresholds=user, max_tags=None)
    run_pipeline({"m": model}, request)
    run_pipeline({"m": model}, PredictOptions(user_thresholds=user, mcut=True, max_tags=None))
    assert user == user_copy
    assert request.user_thresholds == user_copy
    np.testing.assert_array_equal(artifacts.per_tag, per_tag_copy)
    assert artifacts.per_category == {"general": 0.4}
    # the per-tag layer default is untouched too
    assert artifacts.per_tag_enabled_by_default is False


def test_mcut_threshold_recorded_in_image_result() -> None:
    model = make_output("m", ["a", "b", "c"], [0.9, 0.8, 0.3])
    outcome = evaluate_pipeline({"m": model}, PredictOptions(mcut=True, max_tags=None))
    result = ImageResult(
        path=Path("img.png"),
        tags=outcome.tags,
        per_model={"m": model},
        mcut_threshold=outcome.mcut_threshold,
        errors=[],
    )
    assert result.path == Path("img.png")
    assert result.mcut_threshold == pytest.approx(0.55)
    assert result.per_model["m"] is model
    assert result.errors == []
    assert result.tags == outcome.tags


def test_image_result_defaults_and_tag_result_coercion() -> None:
    result = ImageResult(path="img.png", tags=[], per_model={})
    assert result.path == Path("img.png")
    assert result.mcut_threshold is None
    assert result.errors == []
    tag = TagResult(tag="x", score=np.float32(0.5), category="general", promoted=0, sources=["m"])
    assert isinstance(tag.score, float)
    assert tag.sources == ("m",)
    assert tag.promoted is False
    assert TagResult("x", 0.5, "general", False, "m").sources == ("m",)


def test_predict_options_defaults_and_normalisation() -> None:
    options = PredictOptions()
    assert options.user_thresholds is None
    assert options.per_tag_layers is None
    assert options.mcut is False
    assert options.enabled_categories is None
    assert options.max_tags == 75
    assert options.positives == ()
    assert options.negatives == ()
    assert options.immune_negatives is False
    assert options.immune_positives is False
    assert options.static_threshold is None

    options = PredictOptions(
        positives=[{"tag": "1girl", "coefficient": 1.5}],
        negatives=["watermark"],
        max_tags=None,
        static_threshold=0.25,
    )
    assert options.positives == (("1girl", 1.5),)
    assert options.negatives == ("watermark",)
    assert options.max_tags is None
    assert options.static_threshold == 0.25
    with pytest.raises(ValueError, match="static_threshold"):
        PredictOptions(static_threshold=1.5)
    with pytest.raises(ValueError, match="static_threshold"):
        PredictOptions(static_threshold=float("nan"))


def test_model_output_accepts_a_one_row_matrix_and_rejects_bad_shapes() -> None:
    output = ModelOutput(
        slug="m",
        probs=np.array([[0.5, 0.25]], dtype=np.float32),
        names=["a", "b"],
        categories=np.array(["general", "rating"], dtype=object),
    )
    assert output.probs.shape == (2,)
    assert output.embedding is None
    assert output.artifacts is None
    with pytest.raises(ValueError, match="probabilities for 1 tag names"):
        ModelOutput("m", np.array([0.5, 0.5]), ["a"], np.array(["general"], dtype=object))


def test_pipeline_ordering_and_category_filter_in_run_pipeline() -> None:
    model = make_output(
        "m",
        ["r_tag", "g_low", "c_tag", "g_high", "artist_tag"],
        [0.99, 0.6, 0.9, 0.8, 0.7],
        ["rating", "general", "character", "general", "artist"],
    )
    tags = run_pipeline(
        {"m": model}, PredictOptions(static_threshold=0.0, max_tags=None)
    )
    assert [tag.tag for tag in tags] == [
        "g_high",
        "g_low",
        "c_tag",
        "r_tag",
        "artist_tag",
    ]
    filtered = run_pipeline(
        {"m": model},
        PredictOptions(static_threshold=0.0, enabled_categories={"general", "rating"}, max_tags=None),
    )
    assert [tag.tag for tag in filtered] == ["g_high", "g_low", "r_tag"]
