"""Placement suggestion tests against the SPEC §1.2 table."""

from __future__ import annotations

from booru_dataset_tagger.core import registry

EXPECTED: dict[str, str] = {
    "animetimm-caformer-b36": "cpu",
    "animetimm-convnextv2-huge": "gpu",
    "animetimm-eva-giant-560": "gpu",
    "animetimm-eva02-large-448": "gpu",
    "animetimm-swinv2-base-256": "cpu",
    "animetimm-vit-giantopt-siglip-384": "gpu",
    "ashen-wd-eva02-2026-canary": "gpu",
    "camie-tagger-v2": "cpu",
    "cl-tagger": "either",
    "cl-tagger-v2": "either",
    "danbooru-tagger-v1": "gpu",
    "pixai-tagger-v1": "gpu",
    "wd-convnext-v3": "cpu",
    "wd-eva02-large-v3": "either",
    "wd-swinv2-v3": "cpu",
    "wd-vit-large-v3": "gpu",
    "wd-vit-v3": "cpu",
}


def test_placement_table_for_all_17_models() -> None:
    assert set(EXPECTED) == set(registry.all_slugs())
    for slug, expected in EXPECTED.items():
        assert registry.suggested_device(slug) == expected, slug


def test_placement_labels_exist() -> None:
    assert set(registry.SUGGESTED_DEVICE_LABELS) == {"cpu", "either", "gpu"}
