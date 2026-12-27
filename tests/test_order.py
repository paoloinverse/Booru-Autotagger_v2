"""Category toggles, D-016 bin order, descending scores and the max-tag cap."""

from __future__ import annotations

import pytest
from pipeline_helpers import make_output, make_tag

from booru_dataset_tagger.core.categories import CATEGORY_ORDER, EXTRA_CATEGORIES
from booru_dataset_tagger.core.pipeline import (
    DEFAULT_MAX_TAGS,
    MAX_MAX_TAGS,
    MIN_MAX_TAGS,
    PredictOptions,
    apply_categories,
    clamp_max_tags,
    order_and_cap,
    run_pipeline,
)


def test_category_order_is_d016_with_alphabetical_extras() -> None:
    assert CATEGORY_ORDER == (
        "general",
        "quality",
        "character",
        "copyright",
        "rating",
        "meta",
        "model",
        "artist",
        "style",
        "year",
    )
    assert EXTRA_CATEGORIES == ("artist", "style", "year")


def test_category_toggles_drop_disabled_categories() -> None:
    tags = [
        make_tag("g", 0.9, "general"),
        make_tag("r", 0.9, "rating"),
        make_tag("ar", 0.9, "artist"),
        make_tag("st", 0.9, "style"),
        make_tag("yr", 0.9, "year"),
    ]
    assert [t.tag for t in apply_categories(tags, None)] == ["g", "r", "ar", "st", "yr"]
    assert [t.tag for t in apply_categories(tags, {"general", "artist"})] == ["g", "ar"]
    # the config's {category: bool} mapping is accepted too
    assert [
        t.tag
        for t in apply_categories(tags, {"general": True, "rating": False, "artist": True})
    ] == ["g", "ar"]
    assert apply_categories(tags, set()) == []
    assert [t.tag for t in apply_categories(tags, "general")] == ["g"]
    # extras are toggled like the seven canonical categories
    assert [t.tag for t in apply_categories(tags, {"style", "year"})] == ["st", "yr"]


def test_unknown_category_id_raises() -> None:
    tags = [make_tag("g", 0.9, "general")]
    with pytest.raises(ValueError, match="unknown category id"):
        apply_categories(tags, {"nope"})
    with pytest.raises(ValueError, match="unknown category id"):
        apply_categories(tags, {"general": True, "nope": False})
    with pytest.raises(ValueError, match="unknown category id"):
        order_and_cap([make_tag("x", 0.9, "nope")])


def test_bin_order_including_alphabetical_extras() -> None:
    categories = list(reversed(CATEGORY_ORDER))
    tags = [make_tag(f"t_{category}", 0.5, category) for category in categories]
    ordered = order_and_cap(tags, None)
    assert [tag.category for tag in ordered] == list(CATEGORY_ORDER)
    # extras are alphabetical at the end
    assert [tag.category for tag in ordered[-3:]] == ["artist", "style", "year"]


def test_descending_score_within_a_bin_and_tie_break() -> None:
    tags = [
        make_tag("a", 0.2),
        make_tag("b", 0.9),
        make_tag("d", 0.5),
        make_tag("c", 0.5),
        make_tag("r", 0.99, "rating"),
    ]
    ordered = order_and_cap(tags, None)
    assert [tag.tag for tag in ordered] == ["b", "c", "d", "a", "r"]
    # rating comes after general even with the higher score
    assert ordered[-1].tag == "r"


def test_cap_is_applied_after_category_and_negative_filters() -> None:
    names = [f"g{index:02d}" for index in range(12)]
    probs = [0.99 - index * 0.01 for index in range(12)]
    names += ["r0", "r1", "watermark_a", "watermark_b"]
    probs += [0.999, 0.998, 0.9999, 0.9998]
    categories = ["general"] * 12 + ["rating", "rating", "general", "general"]
    model = make_output("m", names, probs, categories)
    request = PredictOptions(
        static_threshold=0.0,
        enabled_categories={"general"},
        negatives=["WATERMARK"],
        max_tags=10,
    )
    tags = run_pipeline({"m": model}, request)
    assert len(tags) == 10
    assert [tag.tag for tag in tags] == [f"g{index:02d}" for index in range(10)]
    assert all(tag.category == "general" for tag in tags)
    assert all("watermark" not in tag.tag.lower() for tag in tags)


def test_cap_truncates_after_ordering() -> None:
    tags = [
        make_tag("g_low", 0.1, "general"),
        make_tag("g_high", 0.9, "general"),
        make_tag("r_high", 0.99, "rating"),
    ]
    assert [tag.tag for tag in order_and_cap(tags, 2)] == ["g_high", "g_low"]
    assert order_and_cap(tags, 0) == []
    assert [tag.tag for tag in order_and_cap(tags, None)] == ["g_high", "g_low", "r_high"]
    with pytest.raises(ValueError, match="max_tags"):
        order_and_cap(tags, -1)


def test_max_tags_default_and_range() -> None:
    assert DEFAULT_MAX_TAGS == 75
    assert MIN_MAX_TAGS == 10
    assert MAX_MAX_TAGS == 300
    assert PredictOptions().max_tags == 75
    assert PredictOptions(max_tags=None).max_tags is None
    with pytest.raises(ValueError, match="max_tags"):
        PredictOptions(max_tags=MIN_MAX_TAGS - 1)
    with pytest.raises(ValueError, match="max_tags"):
        PredictOptions(max_tags=MAX_MAX_TAGS + 1)
    assert clamp_max_tags(None) == 75
    assert clamp_max_tags(5) == 10
    assert clamp_max_tags(999) == 300
    assert clamp_max_tags(75) == 75


def test_default_request_caps_at_75() -> None:
    names = [f"t{index:03d}" for index in range(100)]
    probs = [0.99 - index * 0.005 for index in range(100)]
    model = make_output("m", names, probs)
    tags = run_pipeline({"m": model}, PredictOptions(static_threshold=0.0))
    assert len(tags) == 75
    assert tags[0].tag == "t000"
    assert tags[-1].tag == "t074"


def test_order_and_cap_empty() -> None:
    assert order_and_cap([], 75) == []
    assert order_and_cap([], None) == []
