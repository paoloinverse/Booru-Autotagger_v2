"""Registry and capability tests for the 17 bundled models."""

from __future__ import annotations

import pytest

from booru_dataset_tagger.core import registry


def test_registry_has_exactly_17_entries() -> None:
    assert len(registry.MODEL_REGISTRY) == 17
    slugs = registry.all_slugs()
    assert len(slugs) == 17
    assert set(slugs) == set(registry.MODEL_REGISTRY)


def test_spot_checks() -> None:
    assert registry.get("wd-vit-v3").n_classes == 10_861
    assert registry.get("cl-tagger-v2").n_classes == 108_139

    pixai = registry.get("pixai-tagger-v1")
    assert [tag.index for tag in pixai.tags.rating_tags] == [30873, 30874, 30875, 30876]

    camie = registry.get("camie-tagger-v2")
    assert [tag.index for tag in camie.tags.rating_tags] == [20, 21, 22, 23]

    danbooru = registry.get("danbooru-tagger-v1")
    assert danbooru.tags.rating_tags == ()
    assert danbooru.tags.rating_indices == {}

    wd_v3 = (
        "wd-eva02-large-v3",
        "wd-vit-large-v3",
        "wd-swinv2-v3",
        "wd-convnext-v3",
        "wd-vit-v3",
    )
    assert all(registry.get(slug).output_kind == "probs" for slug in wd_v3)


def test_final_group_uses_card_facts_not_group_guide() -> None:
    spec = registry.get("cl-tagger-v2")
    assert spec.group_guide == "C"
    assert spec.group == "B"

    counts = {"A": 0, "B": 0, "C": 0}
    for slug in registry.all_slugs():
        counts[registry.get(slug).group] += 1
    assert counts == {"A": 12, "B": 4, "C": 1}


def test_gated_is_normalised_to_bool() -> None:
    assert registry.normalise_gated(True) is True
    assert registry.normalise_gated(False) is False
    assert registry.normalise_gated("auto") is True
    assert registry.normalise_gated("false") is False

    assert sum(registry.is_gated(slug) for slug in registry.all_slugs()) == 7
    assert registry.is_gated("cl-tagger-v2") is True
    assert registry.is_gated("animetimm-caformer-b36") is True
    assert registry.MODELS_YAML["cl-tagger-v2"]["gated"] is True


def test_capability_counts() -> None:
    slugs = registry.all_slugs()
    assert sum(registry.has_embeddings(slug) for slug in slugs) == 13
    assert sum(registry.has_threshold_artifacts(slug) for slug in slugs) == 10
    assert sum(registry.is_gated(slug) for slug in slugs) == 7

    flags = registry.capability_flags("wd-vit-v3")
    assert flags == {
        "has_embeddings": True,
        "has_threshold_artifacts": False,
        "is_gated": False,
        "suggested_device": "cpu",
    }


def test_get_unknown_slug_raises() -> None:
    with pytest.raises(KeyError, match="unknown model slug"):
        registry.get("not-a-model")
