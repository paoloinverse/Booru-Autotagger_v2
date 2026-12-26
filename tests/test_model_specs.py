"""Typed model spec loading and validation tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from booru_dataset_tagger import paths
from booru_dataset_tagger.core.model_specs import (
    ModelSpec,
    SpecValidationError,
    load_spec,
)

SPECS_DIR = paths.workspace_root() / "src" / "booru_dataset_tagger" / "data" / "specs"


def _card_path(slug: str = "wd-vit-v3") -> Path:
    return SPECS_DIR / f"{slug}.json"


def test_loads_all_17_cards_into_typed_specs() -> None:
    cards = sorted(SPECS_DIR.glob("*.json"))
    assert len(cards) == 17

    specs = [load_spec(card) for card in cards]
    assert all(isinstance(spec, ModelSpec) for spec in specs)
    assert len({spec.slug for spec in specs}) == 17
    for spec in specs:
        assert spec.output_kind in {"logits", "probs"}
        assert spec.input_layout in {"NCHW", "NHWC"}
        assert spec.n_classes == spec.tags.n_tags
        assert spec.tags.category_map
        assert spec.tags.category_order


def test_missing_sigmoid_included_is_rejected(tmp_path) -> None:
    raw = json.loads(_card_path().read_text(encoding="utf-8"))
    del raw["output"]["sigmoid_included"]
    broken = tmp_path / "wd-vit-v3.json"
    broken.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(SpecValidationError) as excinfo:
        load_spec(broken)
    message = str(excinfo.value)
    assert "wd-vit-v3" in message
    assert "output.sigmoid_included" in message


def test_unknown_category_label_is_rejected(tmp_path) -> None:
    raw = json.loads(_card_path().read_text(encoding="utf-8"))
    raw["tags"]["categories"]["9"] = "mystery-category"
    broken = tmp_path / "wd-vit-v3.json"
    broken.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(SpecValidationError) as excinfo:
        load_spec(broken)
    message = str(excinfo.value)
    assert "wd-vit-v3" in message
    assert "tags.categories" in message
    assert "unknown category label" in message
