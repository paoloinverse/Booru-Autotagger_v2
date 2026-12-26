"""Decoder tests: the five decoders, sigmoid policy, rating indices, errors.

The default run uses synthetic metadata written into ``tmp_path`` (see
``tests/synth_metadata.py``) and never loads weights; the ``real metadata``
tests skip when ``models/<slug>/`` is absent.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
import synth_metadata

from booru_dataset_tagger import paths
from booru_dataset_tagger.core import registry
from booru_dataset_tagger.core.categories import CATEGORY_ORDER
from booru_dataset_tagger.core.decoders import (
    BaseTagDecoder,
    CamieMetadataDecoder,
    DecoderError,
    ModelVocabularyJsonDecoder,
    PixaiConfigDecoder,
    RatingTagMismatchError,
    SelectedTagsCsvDecoder,
    TagCountMismatchError,
    TagDecoder,
    TagMappingJsonDecoder,
    build_decoder,
    decoder_class_for,
    sigmoid,
    sigmoid_policy,
)
from booru_dataset_tagger.core.thresholds import (
    KIND_NONE,
    KIND_OPERATING_POINT,
    KIND_PER_CATEGORY,
    KIND_PER_CATEGORY_AND_PER_TAG,
    KIND_PER_TAG,
    ThresholdArtifacts,
    empty_artifacts,
)

EXPECTED_DECODER = {
    "animetimm-caformer-b36": SelectedTagsCsvDecoder,
    "animetimm-convnextv2-huge": SelectedTagsCsvDecoder,
    "animetimm-eva-giant-560": SelectedTagsCsvDecoder,
    "animetimm-eva02-large-448": SelectedTagsCsvDecoder,
    "animetimm-swinv2-base-256": SelectedTagsCsvDecoder,
    "animetimm-vit-giantopt-siglip-384": SelectedTagsCsvDecoder,
    "ashen-wd-eva02-2026-canary": SelectedTagsCsvDecoder,
    "camie-tagger-v2": CamieMetadataDecoder,
    "cl-tagger": TagMappingJsonDecoder,
    "cl-tagger-v2": ModelVocabularyJsonDecoder,
    "danbooru-tagger-v1": SelectedTagsCsvDecoder,
    "pixai-tagger-v1": PixaiConfigDecoder,
    "wd-convnext-v3": SelectedTagsCsvDecoder,
    "wd-eva02-large-v3": SelectedTagsCsvDecoder,
    "wd-swinv2-v3": SelectedTagsCsvDecoder,
    "wd-vit-large-v3": SelectedTagsCsvDecoder,
    "wd-vit-v3": SelectedTagsCsvDecoder,
}

PROBS_MODELS = {
    "wd-convnext-v3",
    "wd-eva02-large-v3",
    "wd-swinv2-v3",
    "wd-vit-large-v3",
    "wd-vit-v3",
    "danbooru-tagger-v1",
}

EXPECTED_THRESHOLD_KIND = {
    "animetimm": KIND_PER_CATEGORY_AND_PER_TAG,
    "pixai": KIND_PER_CATEGORY,
    "camie": KIND_OPERATING_POINT,
    "danbooru": KIND_OPERATING_POINT,
    "cl_tagger_v2": KIND_PER_TAG,
    "wd_v3": KIND_NONE,
    "ashen": KIND_NONE,
    "cl_tagger": KIND_NONE,
}


def _real_dir(slug: str) -> Path:
    return paths.default_model_dir() / slug


def _real_metadata_available(slug: str) -> bool:
    spec = registry.get(slug)
    return (_real_dir(slug) / spec.tags.file).is_file()


def _tiny_decoder(names=None, categories=None, artifacts=None) -> BaseTagDecoder:
    names = names or ["a", "b", "c", "d", "e"]
    categories = categories or ["general"] * len(names)
    return BaseTagDecoder(
        slug="tiny",
        names=names,
        categories=categories,
        rating_indices={},
        artifacts=artifacts or empty_artifacts("tiny"),
        source="tiny.csv",
    )


# ---------------------------------------------------------------------------
# coverage, names, categories, rating indices
# ---------------------------------------------------------------------------


def test_synthetic_metadata_covers_all_17_slugs() -> None:
    assert set(synth_metadata.FAMILIES) == set(registry.all_slugs())


def test_decoder_class_per_slug_covers_all_17() -> None:
    assert set(EXPECTED_DECODER) == set(registry.all_slugs())
    for slug, expected in EXPECTED_DECODER.items():
        assert decoder_class_for(registry.get(slug)) is expected, slug


def test_five_decoders_cover_all_17_models(synthetic_bundles: dict) -> None:
    seen: set[type] = set()
    for slug in registry.all_slugs():
        spec = registry.get(slug)
        decoder = synthetic_bundles[slug].decoder
        assert isinstance(decoder, EXPECTED_DECODER[slug]), slug
        assert isinstance(decoder, TagDecoder), slug
        assert decoder.slug == slug
        assert len(decoder.names) == spec.tags.n_tags == spec.n_classes
        assert isinstance(decoder.names, list) and all(isinstance(n, str) for n in decoder.names)
        assert decoder.categories.shape == (spec.tags.n_tags,)
        assert set(decoder.categories.tolist()) <= set(CATEGORY_ORDER)
        assert decoder.rating_indices == spec.tags.rating_indices
        seen.add(type(decoder))
    assert len(seen) == 5


def test_categories_are_canonical_ids(synthetic_bundles: dict) -> None:
    for slug in registry.all_slugs():
        decoder = synthetic_bundles[slug].decoder
        values = set(decoder.categories.tolist())
        assert values, slug
        for value in values:
            assert value in CATEGORY_ORDER, f"{slug}: {value!r}"


def test_rating_indices_come_from_the_metadata(synthetic_bundles: dict) -> None:
    expected = {
        "animetimm-caformer-b36": {"general": 0, "sensitive": 1, "questionable": 2, "explicit": 3},
        "wd-vit-v3": {"general": 0, "sensitive": 1, "questionable": 2, "explicit": 3},
        "ashen-wd-eva02-2026-canary": {
            "general": 0, "sensitive": 1, "questionable": 2, "explicit": 3,
        },
        "cl-tagger": {"general": 0, "sensitive": 1, "questionable": 2, "explicit": 3},
        "camie-tagger-v2": {
            "rating_general": 20,
            "rating_sensitive": 21,
            "rating_questionable": 22,
            "rating_explicit": 23,
        },
        "pixai-tagger-v1": {
            "rating:s": 30873,
            "rating:g": 30874,
            "rating:q": 30875,
            "rating:e": 30876,
        },
        "cl-tagger-v2": {
            "explicit": 12672,
            "general": 15632,
            "questionable": 34491,
            "sensitive": 37462,
        },
        "danbooru-tagger-v1": {},
    }
    for slug, indices in expected.items():
        decoder = synthetic_bundles[slug].decoder
        assert decoder.rating_indices == indices, slug
        for name, index in indices.items():
            assert decoder.names[index] == name, f"{slug}: index {index}"


# ---------------------------------------------------------------------------
# sigmoid policy
# ---------------------------------------------------------------------------


def test_sigmoid_policy_is_per_model() -> None:
    for slug in registry.all_slugs():
        spec = registry.get(slug)
        assert sigmoid_policy(spec) == (spec.output_kind == "logits"), slug
        assert sigmoid_policy(spec) == (slug not in PROBS_MODELS), slug
    assert len(PROBS_MODELS) == 6  # WD v3 x5 + danbooru model_prob.onnx


def test_decode_known_logit_vector() -> None:
    decoder = _tiny_decoder()
    raw = np.array([[0.0, 1.0, -1.0, 1000.0, -1000.0]], dtype=np.float32)
    probabilities = decoder.decode(raw, apply_sigmoid=True)
    assert probabilities.dtype == np.float32
    assert probabilities.shape == (1, 5)
    expected = np.array(
        [[0.5, 1.0 / (1.0 + math.exp(-1.0)), 1.0 / (1.0 + math.exp(1.0)), 1.0, 0.0]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(probabilities, expected, rtol=0, atol=1e-6)
    # the identity path returns the raw values untouched
    raw_copy = decoder.decode(raw, apply_sigmoid=False)
    assert raw_copy.dtype == np.float32
    np.testing.assert_array_equal(raw_copy, raw)


def test_probs_models_are_not_sigmoided_twice(synthetic_bundles: dict) -> None:
    for slug in ("wd-vit-v3", "danbooru-tagger-v1"):
        spec = registry.get(slug)
        decoder = synthetic_bundles[slug].decoder
        raw = np.full((1, spec.n_classes), 0.75, dtype=np.float32)
        out = decoder.decode(raw, apply_sigmoid=sigmoid_policy(spec))
        assert sigmoid_policy(spec) is False
        np.testing.assert_array_equal(out, raw)  # probs stay as they are

    # a logits model with the same value is sigmoided exactly once
    spec = registry.get("animetimm-caformer-b36")
    decoder = synthetic_bundles[spec.slug].decoder
    raw = np.full((2, spec.n_classes), 0.75, dtype=np.float32)
    out = decoder.decode(raw, apply_sigmoid=sigmoid_policy(spec))
    assert sigmoid_policy(spec) is True
    expected = 1.0 / (1.0 + math.exp(-0.75))
    np.testing.assert_allclose(out, np.float32(expected), rtol=0, atol=1e-6)
    # and it is not the double-sigmoid value
    assert not np.isclose(float(out[0, 0]), 1.0 / (1.0 + math.exp(-expected)), atol=1e-4)


def test_sigmoid_is_numerically_stable() -> None:
    values = np.array([-10000.0, -100.0, 0.0, 100.0, 10000.0], dtype=np.float32)
    out = sigmoid(values)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, [0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-7)


def test_decode_rejects_wrong_shape() -> None:
    decoder = _tiny_decoder()
    with pytest.raises(ValueError):
        decoder.decode(np.zeros((1, 3), dtype=np.float32), apply_sigmoid=False)
    with pytest.raises(ValueError):
        decoder.decode(np.zeros((5,), dtype=np.float32), apply_sigmoid=False)


# ---------------------------------------------------------------------------
# errors: count mismatch, unknown labels, rating name mismatch
# ---------------------------------------------------------------------------


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_csv(path: Path, header: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def test_count_mismatch_raises_typed_error_for_every_family(tmp_path: Path) -> None:
    cases = {
        "animetimm-caformer-b36": SelectedTagsCsvDecoder,
        "cl-tagger": TagMappingJsonDecoder,
        "camie-tagger-v2": CamieMetadataDecoder,
        "pixai-tagger-v1": PixaiConfigDecoder,
        "cl-tagger-v2": ModelVocabularyJsonDecoder,
    }
    for slug, decoder_class in cases.items():
        spec = registry.get(slug)
        directory = tmp_path / slug
        directory.mkdir(parents=True)
        if decoder_class is SelectedTagsCsvDecoder:
            _write_csv(
                directory / spec.tags.file,
                ["tag_id", "name", "category", "count"],
                [{"tag_id": str(i), "name": f"t{i}", "category": "0", "count": "0"} for i in range(3)],
            )
        elif decoder_class is TagMappingJsonDecoder:
            _write_text(
                directory / spec.tags.file,
                json.dumps({str(i): {"tag": f"t{i}", "category": "General"} for i in range(3)}),
            )
        elif decoder_class is CamieMetadataDecoder:
            _write_text(
                directory / spec.tags.file,
                json.dumps(
                    {
                        "dataset_info": {
                            "total_tags": 3,
                            "tag_mapping": {
                                "idx_to_tag": {str(i): f"t{i}" for i in range(3)},
                                "tag_to_category": {f"t{i}": "general" for i in range(3)},
                            },
                        }
                    }
                )
            )
        elif decoder_class is PixaiConfigDecoder:
            _write_text(
                directory / spec.tags.file,
                json.dumps(
                    {
                        "tags": ["t0", "t1", "t2"],
                        "tags_split": [["general", 3]],
                        "category_best_threshold": {"general": 0.17},
                    }
                ),
            )
        else:  # cl-tagger-v2
            _write_text(
                directory / spec.tags.file,
                json.dumps(
                    {
                        "idx_to_tag": {str(i): f"t{i}" for i in range(3)},
                        "tag_to_category": {f"t{i}": "General" for i in range(3)},
                        "num_tags": 3,
                    }
                ),
            )
        with pytest.raises(TagCountMismatchError) as info:
            decoder_class.from_model_dir(spec, directory)
        error = info.value
        assert isinstance(error, DecoderError)
        assert error.slug == slug
        assert error.expected == spec.tags.n_tags
        assert error.found == 3
        message = str(error)
        assert slug in message and str(spec.tags.n_tags) in message and "3" in message


def test_unknown_category_code_in_csv_raises(synthetic_models: Path, tmp_path: Path) -> None:
    spec = registry.get("animetimm-caformer-b36")
    source = synthetic_models / spec.slug
    target = tmp_path / spec.slug
    target.mkdir()
    # copy the small metadata files and break one category code
    for name in ("categories.json", "thresholds.csv", "preprocess.json"):
        (target / name).write_text((source / name).read_text(encoding="utf-8"), encoding="utf-8")
    with (source / spec.tags.file).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[5]["category"] = "7"
    header = list(rows[0].keys())
    with (target / spec.tags.file).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(DecoderError, match="unknown category code '7'"):
        SelectedTagsCsvDecoder.from_model_dir(spec, target)


def test_unknown_category_label_raises(synthetic_models: Path, tmp_path: Path) -> None:
    spec = registry.get("pixai-tagger-v1")
    source = synthetic_models / spec.slug / spec.tags.file
    data = json.loads(source.read_text(encoding="utf-8"))
    data["tags_split"][0][0] = "Bogus"
    target = tmp_path / spec.slug
    target.mkdir()
    (target / spec.tags.file).write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(DecoderError, match="unknown category label"):
        PixaiConfigDecoder.from_model_dir(spec, target)


def test_pixai_tags_split_disagreeing_with_the_card_raises(
    synthetic_models: Path, tmp_path: Path
) -> None:
    spec = registry.get("pixai-tagger-v1")
    data = json.loads((synthetic_models / spec.slug / spec.tags.file).read_text(encoding="utf-8"))
    data["tags_split"][0][1] -= 1
    data["tags_split"][1][1] += 1
    target = tmp_path / spec.slug
    target.mkdir()
    (target / spec.tags.file).write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(DecoderError, match="tags_split counts"):
        PixaiConfigDecoder.from_model_dir(spec, target)


def test_categories_json_disagreeing_with_card_raises(synthetic_models: Path, tmp_path: Path) -> None:
    spec = registry.get("animetimm-caformer-b36")
    target = tmp_path / spec.slug
    target.mkdir()
    for name in (spec.tags.file, "thresholds.csv", "preprocess.json"):
        (target / name).write_text(
            (synthetic_models / spec.slug / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    (target / "categories.json").write_text(
        json.dumps([{"category": 0, "name": "character"}]), encoding="utf-8"
    )
    with pytest.raises(DecoderError, match="disagrees with the card"):
        SelectedTagsCsvDecoder.from_model_dir(spec, target)


def test_rating_name_mismatch_raises(synthetic_models: Path, tmp_path: Path) -> None:
    spec = registry.get("animetimm-caformer-b36")
    source = synthetic_models / spec.slug
    target = tmp_path / spec.slug
    target.mkdir()
    for name in ("categories.json", "thresholds.csv", "preprocess.json"):
        (target / name).write_text((source / name).read_text(encoding="utf-8"), encoding="utf-8")
    with (source / spec.tags.file).open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["name"] = "not_general"
    with (target / spec.tags.file).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(RatingTagMismatchError) as info:
        SelectedTagsCsvDecoder.from_model_dir(spec, target)
    assert info.value.index == 0
    assert info.value.expected == "general"
    assert info.value.found == "not_general"


def test_missing_metadata_file_raises(tmp_path: Path) -> None:
    spec = registry.get("wd-vit-v3")
    with pytest.raises(DecoderError):
        build_decoder(spec, tmp_path)


def test_threshold_kind_per_family(synthetic_bundles: dict) -> None:
    for slug in registry.all_slugs():
        decoder = synthetic_bundles[slug].decoder
        family = synth_metadata.family_of(slug)
        assert decoder.threshold_artifacts().kind == EXPECTED_THRESHOLD_KIND[family], slug
        assert isinstance(decoder.threshold_artifacts(), ThresholdArtifacts)


# ---------------------------------------------------------------------------
# real metadata files (skip when models/<slug>/ is absent)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("slug", list(registry.all_slugs()))
def test_real_metadata_decodes(slug: str) -> None:
    if not _real_metadata_available(slug):
        pytest.skip(f"metadata for {slug} is not present in {paths.default_model_dir()}")
    spec = registry.get(slug)
    decoder = build_decoder(spec, _real_dir(slug))
    assert isinstance(decoder, EXPECTED_DECODER[slug])
    assert len(decoder.names) == spec.tags.n_tags
    assert set(decoder.categories.tolist()) <= set(CATEGORY_ORDER)
    assert decoder.rating_indices == spec.tags.rating_indices
    for name, index in decoder.rating_indices.items():
        assert decoder.names[index] == name
    family = synth_metadata.family_of(slug)
    assert decoder.threshold_artifacts().kind == EXPECTED_THRESHOLD_KIND[family]


def test_real_known_tags_and_thresholds() -> None:
    if not _real_metadata_available("animetimm-caformer-b36"):
        pytest.skip("animetimm metadata not present")
    spec = registry.get("animetimm-caformer-b36")
    decoder = build_decoder(spec, _real_dir(spec.slug))
    assert decoder.names[0:4] == ["general", "sensitive", "questionable", "explicit"]
    assert list(decoder.categories[0:4]) == ["rating"] * 4
    assert decoder.names[4] == "1girl"
    assert decoder.categories[4] == "general"
    artifacts = decoder.threshold_artifacts()
    assert artifacts.per_category == pytest.approx(
        {"general": 0.39, "character": 0.47, "rating": 0.39}, abs=1e-6
    )
    assert artifacts.per_tag is not None
    assert artifacts.per_tag_column == "best_threshold"
    assert float(artifacts.per_tag.min()) == pytest.approx(0.01, abs=1e-6)
    assert float(artifacts.per_tag.max()) == pytest.approx(0.96, abs=1e-6)


def test_real_cl_tagger_v2_vocabulary_and_metrics() -> None:
    if not _real_metadata_available("cl-tagger-v2"):
        pytest.skip("cl-tagger-v2 metadata not present")
    spec = registry.get("cl-tagger-v2")
    decoder = build_decoder(spec, _real_dir(spec.slug))
    assert decoder.rating_indices == {
        "explicit": 12672,
        "general": 15632,
        "questionable": 34491,
        "sensitive": 37462,
    }
    artifacts = decoder.threshold_artifacts()
    assert artifacts.per_tag is not None and artifacts.per_tag.shape == (108139,)
    assert artifacts.per_tag_enabled_by_default is True
    assert float(artifacts.per_tag.min()) == pytest.approx(0.12, abs=1e-6)
    assert float(artifacts.per_tag.max()) == pytest.approx(0.72, abs=1e-6)
    assert float(artifacts.per_tag.mean()) == pytest.approx(0.5218, abs=1e-4)
    assert artifacts.calibration_table is not None
    assert artifacts.calibration_table.shape == (108139, 100)
    assert artifacts.calibration_table.dtype == np.float16
    assert artifacts.tag_names_verified is True


def test_real_pixai_camie_danbooru_thresholds() -> None:
    if not _real_metadata_available("pixai-tagger-v1"):
        pytest.skip("pixai metadata not present")
    spec = registry.get("pixai-tagger-v1")
    decoder = build_decoder(spec, _real_dir(spec.slug))
    assert decoder.threshold_artifacts().per_category == pytest.approx(
        {
            "general": 0.17,
            "character": 0.27,
            "copyright": 0.24,
            "style": 0.15,
            "meta": 0.17,
            "rating": 0.41,
        },
        abs=1e-9,
    )
    assert decoder.names[30873:] == ["rating:s", "rating:g", "rating:q", "rating:e"]

    if not _real_metadata_available("camie-tagger-v2"):
        pytest.skip("camie metadata not present")
    camie = build_decoder(registry.get("camie-tagger-v2"), _real_dir("camie-tagger-v2"))
    camie_artifacts = camie.threshold_artifacts()
    assert camie_artifacts.operating_point == pytest.approx(0.49183673469387756, abs=1e-9)
    assert camie_artifacts.profiles["MICRO OPT"] == pytest.approx(0.6142857142857143, abs=1e-9)
    assert camie_artifacts.profiles["BALANCED"] == pytest.approx(0.6142857142857143, abs=1e-9)

    if not _real_metadata_available("danbooru-tagger-v1"):
        pytest.skip("danbooru metadata not present")
    danbooru = build_decoder(registry.get("danbooru-tagger-v1"), _real_dir("danbooru-tagger-v1"))
    danbooru_artifacts = danbooru.threshold_artifacts()
    assert danbooru_artifacts.operating_point == pytest.approx(0.38, abs=1e-9)
    assert danbooru_artifacts.profiles["micro_f1"] == pytest.approx(0.73, abs=1e-9)
    assert danbooru.rating_indices == {}
    assert set(danbooru.categories.tolist()) == {"general"}
