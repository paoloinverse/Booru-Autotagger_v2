"""Canonical tag categories and the output hierarchy (D-016).

The 17 model cards name their categories differently and with different sets.
Every raw label is mapped to one canonical id; an unknown label is an error,
never a silent drop.  The seven fixed categories are ordered as the GUI and
exports expect; the per-model extras follow in alphabetical order.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

CANONICAL_CATEGORIES: tuple[str, ...] = (
    "general",
    "quality",
    "character",
    "copyright",
    "rating",
    "meta",
    "model",
)

# Extras pulled per model; kept alphabetical for the output hierarchy.
EXTRA_CATEGORIES: tuple[str, ...] = ("artist", "style", "year")

CATEGORY_ORDER: tuple[str, ...] = CANONICAL_CATEGORIES + EXTRA_CATEGORIES

CATEGORY_DISPLAY_NAMES: dict[str, str] = {
    "general": "General Attributes",
    "quality": "Quality",
    "character": "Characters",
    "copyright": "Copyright/Series",
    "rating": "Content Ratings",
    "meta": "Meta",
    "model": "Model Specs",
    "artist": "Artist",
    "style": "Style",
    "year": "Year",
}

_ALIASES: dict[str, str] = {
    "general": "general",
    "general attributes": "general",
    "quality": "quality",
    "character": "character",
    "characters": "character",
    "copyright": "copyright",
    "copyright series": "copyright",
    "copyright/series": "copyright",
    "series": "copyright",
    "rating": "rating",
    "ratings": "rating",
    "content ratings": "rating",
    "meta": "meta",
    "model": "model",
    "models": "model",
    "model specs": "model",
    "artist": "artist",
    "style": "style",
    "year": "year",
}


def _normalise_label(label: str) -> str:
    if not isinstance(label, str):
        raise TypeError(f"category label must be a string, got {type(label).__name__}")
    return re.sub(r"[\s_]+", " ", label.strip().lower())


def map_category(label: str) -> str:
    """Map a raw model category label to its canonical id.

    Raises ``ValueError`` for an unknown label; callers must not silently drop
    categories they do not recognise.
    """
    key = _normalise_label(label)
    try:
        return _ALIASES[key]
    except KeyError as exc:
        raise ValueError(f"unknown category label: {label!r}") from exc


def category_labels(categories: Mapping[str, object]) -> tuple[str, ...]:
    """Extract the human labels from a card's ``tags.categories`` mapping.

    The cards use two shapes:

    * ``{"0": "general", "4": "character"}`` — values are labels;
    * ``{"General": 48993, "Character": 49652}`` — keys are labels and the
      values are counts.
    """
    labels: list[str] = []
    for key, value in categories.items():
        if isinstance(value, str):
            label = value
        elif isinstance(value, (int, float)):
            label = key
        else:
            raise ValueError(
                f"unsupported category entry {key!r}: {value!r}"
            )
        labels.append(label)
    return tuple(labels)


def map_categories(categories: Mapping[str, object]) -> dict[str, str]:
    """Return the per-model ``raw label -> canonical id`` map."""
    return {label: map_category(label) for label in category_labels(categories)}


def ordered_category_ids(categories: Mapping[str, object]) -> tuple[str, ...]:
    """Return the model's canonical ids in the D-016 output order."""
    present = set(map_categories(categories).values())
    return tuple(category for category in CATEGORY_ORDER if category in present)


def is_extra(category: str) -> bool:
    """Return whether a canonical id is a per-model extra category."""
    return category in EXTRA_CATEGORIES
