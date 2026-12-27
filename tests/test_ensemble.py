"""Ensemble tests: the D-017 mean, per-model thresholds, order independence."""

from __future__ import annotations

import numpy as np
import pytest
from pipeline_helpers import make_output

from booru_dataset_tagger.core.pipeline import (
    PredictOptions,
    ensemble_average,
    evaluate_pipeline,
    run_pipeline,
)
from booru_dataset_tagger.core.thresholds import ThresholdArtifacts, empty_artifacts


def _per_category(slug: str, values: dict[str, float]) -> ThresholdArtifacts:
    return ThresholdArtifacts(
        slug=slug,
        kind="per_category",
        per_category=dict(values),
    )


def test_arithmetic_mean_per_tag_over_the_models_that_contain_it() -> None:
    a = make_output(
        "a",
        ["1girl", "solo", "only_a"],
        [0.8, 0.2, 0.9],
        ["general", "general", "character"],
    )
    b = make_output("b", ["1girl", "only_b"], [0.4, 0.7], ["general", "meta"])

    average = ensemble_average({"a": a, "b": b})

    assert average["1girl"].score == pytest.approx((0.8 + 0.4) / 2, abs=1e-7)
    assert average["1girl"].sources == ("a", "b")
    assert average["1girl"].category == "general"
    # a tag only one model knows is not penalised by the other model's absence
    assert average["only_a"].score == pytest.approx(0.9, abs=1e-7)
    assert average["only_a"].sources == ("a",)
    assert average["only_b"].score == pytest.approx(0.7, abs=1e-7)
    assert average["only_b"].sources == ("b",)
    assert average["only_b"].category == "meta"
    assert average["solo"].score == pytest.approx(0.2, abs=1e-7)
    assert set(average) == {"1girl", "solo", "only_a", "only_b"}


def test_single_model_reduces_to_its_own_probabilities() -> None:
    a = make_output("a", ["x", "y"], [0.3, 0.75], ["general", "rating"])
    average = ensemble_average({"a": a})
    assert average["x"].score == pytest.approx(float(np.float32(0.3)), abs=1e-7)
    assert average["y"].score == pytest.approx(float(np.float32(0.75)), abs=1e-7)
    assert average["y"].category == "rating"
    assert average["y"].sources == ("a",)


def test_empty_per_model() -> None:
    assert ensemble_average({}) == {}
    assert run_pipeline({}) == []
    assert evaluate_pipeline({}, PredictOptions(mcut=True)).mcut_threshold == 0.5


def test_order_independence_shuffle_per_model() -> None:
    a = make_output("a", ["shared", "a_only"], [0.6, 0.2], ["general", "general"])
    b = make_output("b", ["shared", "b_only"], [0.2, 0.8], ["general", "meta"])
    c = make_output("c", ["shared", "c_only"], [0.9, 0.1], ["general", "character"])

    reference = ensemble_average({"a": a, "b": b, "c": c})
    for mapping in ({"c": c, "b": b, "a": a}, {"b": b, "a": a, "c": c}):
        shuffled = ensemble_average(mapping)
        assert set(shuffled) == set(reference)
        for name in reference:
            assert shuffled[name].score == pytest.approx(reference[name].score, abs=1e-12)
            assert shuffled[name].sources == reference[name].sources
            assert shuffled[name].category == reference[name].category

    # a list is accepted too and the result is the same
    as_list = ensemble_average([c, a, b])
    assert as_list == reference

    request = PredictOptions(static_threshold=0.0, max_tags=None)
    expected = run_pipeline({"a": a, "b": b, "c": c}, request)
    assert run_pipeline({"c": c, "b": b, "a": a}, request) == expected
    assert run_pipeline([b, c, a], request) == expected


def test_merged_category_and_sources_follow_ascending_slug_order() -> None:
    # "shared" is rating in wd and general in pixai (D-033 proposed: ascending slug)
    wd = make_output("wd", ["shared"], [0.6], ["rating"])
    pixai = make_output("pixai", ["shared"], [0.8], ["general"])
    for mapping in ({"wd": wd, "pixai": pixai}, {"pixai": pixai, "wd": wd}):
        average = ensemble_average(mapping)
        assert average["shared"].category == "general"  # pixai < wd
        assert average["shared"].sources == ("pixai", "wd")
        assert average["shared"].score == pytest.approx(0.7, abs=1e-7)
    tags = run_pipeline({"wd": wd, "pixai": pixai}, PredictOptions(static_threshold=0.0))
    assert tags[0].category == "general"
    assert tags[0].sources == ("pixai", "wd")


def test_per_model_threshold_rule_any_model_clears_its_own_threshold() -> None:
    # D-017: each model compares its own probability with its own threshold;
    # a tag is emitted when at least one model clears its own threshold, and
    # the reported score is the mean over the models that contain the tag.
    a = make_output("a", ["from_a", "from_b", "none", "a_clears"],
                    [0.6, 0.1, 0.4, 0.95])
    b = make_output("b", ["from_a", "from_b", "none", "a_clears"],
                    [0.1, 0.6, 0.4, 0.1])
    request = PredictOptions(
        user_thresholds={
            ("a", "general"): 0.5,
            ("b", "general"): 0.5,
        },
        max_tags=None,
    )
    tags = {tag.tag: tag for tag in run_pipeline({"a": a, "b": b}, request)}
    assert set(tags) == {"from_a", "from_b", "a_clears"}
    assert tags["from_a"].score == pytest.approx(0.35, abs=1e-7)
    assert tags["from_a"].sources == ("a", "b")
    assert tags["from_b"].score == pytest.approx(0.35, abs=1e-7)
    assert tags["a_clears"].score == pytest.approx(0.525, abs=1e-7)
    assert tags["a_clears"].sources == ("a", "b")


def test_does_not_compare_the_mean_against_an_averaged_or_lowest_threshold() -> None:
    a = make_output("a", ["x"], [0.8])
    b = make_output("b", ["x"], [0.1])
    # mean 0.45 would clear the lowest threshold 0.2, but neither model clears
    # its own threshold (a 0.8 < 0.9, b 0.1 < 0.2) -> not emitted
    request = PredictOptions(
        user_thresholds={("a", "general"): 0.9, ("b", "general"): 0.2},
        max_tags=None,
    )
    assert run_pipeline({"a": a, "b": b}, request) == []
    # ... and a tag whose mean is below the average threshold is emitted when
    # one model clears its own threshold (a 0.95 >= 0.9, mean 0.525)
    a2 = make_output("a", ["y"], [0.95])
    b2 = make_output("b", ["y"], [0.1])
    request2 = PredictOptions(
        user_thresholds={("a", "general"): 0.9, ("b", "general"): 0.9},
        max_tags=None,
    )
    tags = run_pipeline({"a": a2, "b": b2}, request2)
    assert [tag.tag for tag in tags] == ["y"]
    assert tags[0].score == pytest.approx(0.525, abs=1e-7)


def test_user_value_overrides_the_artifact_and_clearing_restores_it() -> None:
    model = make_output(
        "m",
        ["x"],
        [0.3],
        artifacts=_per_category("m", {"general": 0.4}),
    )
    assert run_pipeline({"m": model}, PredictOptions(max_tags=None)) == []  # 0.3 < 0.4
    tags = run_pipeline(
        {"m": model}, PredictOptions(user_thresholds={"general": 0.2}, max_tags=None)
    )
    assert [tag.tag for tag in tags] == ["x"]
    # clearing the value (None or absent) restores the artifact default 0.4
    for cleared in ({"general": None}, {}):
        assert (
            run_pipeline({"m": model}, PredictOptions(user_thresholds=cleared, max_tags=None))
            == []
        )


def test_static_threshold_overrides_the_per_model_values() -> None:
    model = make_output(
        "m",
        ["x"],
        [0.3],
        artifacts=_per_category("m", {"general": 0.1}),
    )
    assert [tag.tag for tag in run_pipeline({"m": model}, PredictOptions(max_tags=None))] == ["x"]
    assert run_pipeline({"m": model}, PredictOptions(static_threshold=0.5)) == []
    assert [
        tag.tag
        for tag in run_pipeline({"m": model}, PredictOptions(static_threshold=0.2))
    ] == ["x"]


def test_per_tag_layer_toggle_in_the_request() -> None:
    artifacts = ThresholdArtifacts(
        slug="m",
        kind="per_category+per_tag",
        per_category={"general": 0.4},
        per_tag=np.array([0.1], dtype=np.float32),
        per_tag_enabled_by_default=False,
    )
    model = make_output("m", ["x"], [0.2], artifacts=artifacts)
    # layer off (artifact default): threshold 0.4 -> 0.2 misses
    assert run_pipeline({"m": model}, PredictOptions(max_tags=None)) == []
    # layer on: threshold 0.1 -> 0.2 clears
    tags = run_pipeline(
        {"m": model},
        PredictOptions(per_tag_layers={"m": True}, max_tags=None),
    )
    assert [tag.tag for tag in tags] == ["x"]
    # explicit None / absent slug = artifact default
    assert (
        run_pipeline(
            {"m": model},
            PredictOptions(per_tag_layers={"m": None}, max_tags=None),
        )
        == []
    )
    assert (
        run_pipeline(
            {"m": model},
            PredictOptions(per_tag_layers={"other": True}, max_tags=None),
        )
        == []
    )


def test_single_model_run_returns_its_own_vector() -> None:
    model = make_output(
        "m",
        ["b", "a"],
        [0.9, 0.4],
        ["general", "rating"],
        artifacts=empty_artifacts("m"),
    )
    tags = run_pipeline(
        {"m": model},
        PredictOptions(static_threshold=0.0, max_tags=None),
    )
    by_name = {tag.tag: tag for tag in tags}
    assert by_name["b"].score == pytest.approx(0.9, abs=1e-7)
    assert by_name["b"].sources == ("m",)
    assert by_name["a"].score == pytest.approx(0.4, abs=1e-7)
    assert [tag.tag for tag in tags] == ["b", "a"]  # general before rating


def test_model_output_validation() -> None:
    with pytest.raises(ValueError, match="probabilities for 2 tag names"):
        make_output("m", ["a", "b"], [0.5])
    with pytest.raises(ValueError, match="categories for 2 tag names"):
        make_output("m", ["a", "b"], [0.5, 0.5], ["general"])
    with pytest.raises(ValueError, match="1-D"):
        make_output("m", ["a"], [[0.5], [0.5]])
    # a [1, n] row is squeezed
    squeezed = make_output("m", ["a"], np.array([[0.5]], dtype=np.float32))
    assert squeezed.probs.shape == (1,)
    # duplicate names in one vocabulary are rejected by the merge
    bad = make_output("m", ["a", "a"], [0.5, 0.5])
    with pytest.raises(ValueError, match="duplicate tag name"):
        ensemble_average({"m": bad})
    # the mapping key must match the ModelOutput slug
    with pytest.raises(ValueError, match="does not match ModelOutput.slug"):
        ensemble_average({"other": make_output("m", ["a"], [0.5])})
