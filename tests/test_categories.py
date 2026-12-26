"""Canonical category mapping and ordering tests (D-016)."""

from __future__ import annotations

import pytest

from booru_dataset_tagger.core import categories, registry


def test_canonical_ids_and_order() -> None:
    assert categories.CANONICAL_CATEGORIES == (
        "general",
        "quality",
        "character",
        "copyright",
        "rating",
        "meta",
        "model",
    )
    assert categories.CATEGORY_ORDER == (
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
    assert set(categories.EXTRA_CATEGORIES) == {"artist", "year", "style"}


def test_map_category_accepts_card_labels() -> None:
    assert categories.map_category("General") == "general"
    assert categories.map_category("general") == "general"
    assert categories.map_category("Rating") == "rating"
    assert categories.map_category("Character") == "character"
    assert categories.map_category("Copyright") == "copyright"
    assert categories.map_category("Meta") == "meta"
    assert categories.map_category("Model") == "model"
    assert categories.map_category("Quality") == "quality"
    assert categories.map_category("artist") == "artist"
    assert categories.map_category("year") == "year"
    assert categories.map_category("style") == "style"


def test_category_shapes_are_normalised() -> None:
    assert categories.category_labels({"0": "general", "4": "character"}) == (
        "general",
        "character",
    )
    assert categories.category_labels({"General": 4, "Character": 2}) == (
        "General",
        "Character",
    )
    assert categories.map_categories({"General": 4, "Character": 2}) == {
        "General": "general",
        "Character": "character",
    }


def test_every_model_category_label_maps_to_canonical_id() -> None:
    all_extras: set[str] = set()
    for slug in registry.all_slugs():
        spec = registry.get(slug)
        assert spec.tags.category_map, slug
        for raw_label, canonical in spec.tags.category_map.items():
            assert categories.map_category(raw_label) == canonical
            assert canonical in categories.CATEGORY_ORDER
        assert spec.tags.category_order == categories.ordered_category_ids(
            spec.tags.categories
        )
        all_extras.update(
            category
            for category in spec.tags.category_order
            if categories.is_extra(category)
        )
    assert all_extras == {"artist", "year", "style"}


def test_unknown_category_raises() -> None:
    with pytest.raises(ValueError, match="unknown category label"):
        categories.map_category("mystery-category")
