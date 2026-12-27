"""Threshold tests: the five artifact kinds and the D-030 resolution chain.

Default run: synthetic metadata in ``tmp_path`` (no weights).  Real-file
checks skip when ``models/<slug>/`` is absent.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from booru_dataset_tagger import paths
from booru_dataset_tagger.core import registry
from booru_dataset_tagger.core.decoders import (
    BaseTagDecoder,
    SelectedTagsCsvDecoder,
    build_decoder,
)
from booru_dataset_tagger.core.thresholds import (
    DEFAULT_THRESHOLD,
    KIND_NONE,
    KIND_OPERATING_POINT,
    KIND_PER_CATEGORY,
    KIND_PER_CATEGORY_AND_PER_TAG,
    KIND_PER_TAG,
    ThresholdArtifactError,
    ThresholdArtifacts,
    empty_artifacts,
    operating_point_artifacts,
    parse_animetimm_thresholds,
    parse_camie_thresholds,
    parse_cl_tagger_v2_metrics,
    parse_pixai_thresholds,
    resolve,
)


class FakeModel:
    """Minimal decoder-like object for the pure ``resolve`` tests."""

    def __init__(self, categories, artifacts, slug="m"):
        self.slug = slug
        self.categories = np.asarray(categories, dtype=object)
        self._artifacts = artifacts

    def threshold_artifacts(self) -> ThresholdArtifacts:
        return self._artifacts


def _real_dir(slug: str) -> Path:
    return paths.default_model_dir() / slug


def _real_metadata_available(slug: str) -> bool:
    return (_real_dir(slug) / registry.get(slug).tags.file).is_file()


# ---------------------------------------------------------------------------
# resolve — the D-030 chain, all five levels
# ---------------------------------------------------------------------------


def _chain_artifacts() -> ThresholdArtifacts:
    return ThresholdArtifacts(
        slug="m",
        kind=KIND_PER_CATEGORY_AND_PER_TAG,
        per_category={"general": 0.4},
        operating_point=0.6,
        per_tag=np.array([0.2, np.nan, np.nan, np.nan], dtype=np.float32),
        per_tag_column="best_threshold",
        per_tag_enabled_by_default=False,
    )


def _chain_model() -> FakeModel:
    return FakeModel(["general", "character", "general", "rating"], _chain_artifacts())


def test_resolve_level_1_per_tag_layer_wins_over_user_value() -> None:
    model = _chain_model()
    # D-030: with the layer enabled the per-tag value beats the user value
    assert resolve(model, 0, {"general": 0.9}, per_tag_layer=True) == pytest.approx(
        0.2, abs=1e-6
    )
    assert resolve(model, 0, {("m", "general"): 0.9}, per_tag_layer=True) == pytest.approx(
        0.2, abs=1e-6
    )


def test_resolve_level_2_user_value_when_the_tag_has_no_layer_value() -> None:
    model = _chain_model()
    # tag 1 has NaN in the per-tag array -> the layer falls through to the user value
    assert resolve(model, 1, {"character": 0.35}, per_tag_layer=True) == pytest.approx(0.35)
    # layer off (the animetimm default): the user value wins over the per-category value
    assert resolve(model, 0, {"general": 0.3}) == pytest.approx(0.3)
    # both key shapes are accepted; the (slug, category) pair wins
    assert resolve(model, 0, {("m", "general"): 0.33}) == pytest.approx(0.33)
    assert resolve(model, 0, {("m", "general"): 0.33, "general": 0.3}) == pytest.approx(0.33)
    # None means "unset" and falls through
    assert resolve(model, 0, {"general": None}) == pytest.approx(0.4)


def test_resolve_level_3_per_category_artifact() -> None:
    model = _chain_model()
    assert resolve(model, 0) == pytest.approx(0.4)
    assert resolve(model, 2) == pytest.approx(0.4)


def test_resolve_level_4_operating_point() -> None:
    model = _chain_model()
    # tag 1 is a character tag: no per-category value -> the operating point
    assert resolve(model, 1) == pytest.approx(0.6)
    assert resolve(model, 3) == pytest.approx(0.6)


def test_resolve_level_5_default_half() -> None:
    model = FakeModel(["general"], empty_artifacts("m"))
    assert resolve(model, 0) == DEFAULT_THRESHOLD == 0.5
    # an artifact with a per-tag layer but no other level still resolves to 0.5
    bare = ThresholdArtifacts(
        slug="m",
        kind=KIND_PER_TAG,
        per_tag=np.array([np.nan], dtype=np.float32),
        per_tag_enabled_by_default=True,
    )
    assert resolve(FakeModel(["general"], bare), 0) == 0.5


def test_resolve_uses_the_artifact_default_for_the_per_tag_layer() -> None:
    enabled = replace(_chain_artifacts(), per_tag_enabled_by_default=True)
    model = FakeModel(["general"], enabled)
    assert resolve(model, 0) == pytest.approx(0.2, abs=1e-6)  # default on
    assert resolve(model, 0, {"general": 0.9}) == pytest.approx(0.2, abs=1e-6)
    assert resolve(model, 0, per_tag_layer=False) == pytest.approx(0.4)  # explicit off


def test_resolve_rejects_out_of_range_index() -> None:
    model = _chain_model()
    with pytest.raises(IndexError):
        resolve(model, 4)
    with pytest.raises(IndexError):
        resolve(model, -1)


# ---------------------------------------------------------------------------
# artifact kinds from synthetic metadata
# ---------------------------------------------------------------------------


def test_animetimm_per_category_and_per_tag(synthetic_bundles: dict) -> None:
    spec = registry.get("animetimm-caformer-b36")
    decoder = synthetic_bundles[spec.slug].decoder
    artifacts = decoder.threshold_artifacts()
    assert artifacts.kind == KIND_PER_CATEGORY_AND_PER_TAG
    assert artifacts.per_category == pytest.approx(
        {"general": 0.39, "character": 0.47, "rating": 0.39}, abs=1e-6
    )
    assert artifacts.per_tag is not None
    assert artifacts.per_tag_column == "best_threshold"
    assert artifacts.per_tag_enabled_by_default is False
    low, high = spec.tags.thresholds.per_tag_threshold_range
    assert float(artifacts.per_tag.min()) == pytest.approx(low, abs=1e-6)
    assert float(artifacts.per_tag.max()) == pytest.approx(high, abs=1e-6)

    # the layer is off by default: the category value wins
    rating_index = decoder.rating_indices["general"]
    assert resolve(decoder, rating_index) == pytest.approx(0.39, abs=1e-6)
    # ... and overrides the category value when switched on
    assert resolve(decoder, rating_index, per_tag_layer=True) == pytest.approx(
        float(artifacts.per_tag[rating_index]), abs=1e-6
    )


def test_pixai_per_category_thresholds(synthetic_bundles: dict) -> None:
    spec = registry.get("pixai-tagger-v1")
    decoder = synthetic_bundles[spec.slug].decoder
    artifacts = decoder.threshold_artifacts()
    assert artifacts.kind == KIND_PER_CATEGORY
    assert artifacts.per_category == pytest.approx(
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
    assert artifacts.operating_point is None
    general_index = next(i for i, c in enumerate(decoder.categories) if c == "general")
    assert resolve(decoder, general_index) == pytest.approx(0.17)
    rating_index = decoder.rating_indices["rating:s"]
    assert resolve(decoder, rating_index) == pytest.approx(0.41)


def test_danbooru_operating_point(synthetic_bundles: dict) -> None:
    spec = registry.get("danbooru-tagger-v1")
    decoder = synthetic_bundles[spec.slug].decoder
    artifacts = decoder.threshold_artifacts()
    assert artifacts.kind == KIND_OPERATING_POINT
    assert artifacts.operating_point == pytest.approx(0.38)
    assert artifacts.profiles == pytest.approx({"macro_f1": 0.38, "micro_f1": 0.73})
    assert resolve(decoder, 0) == pytest.approx(0.38)
    assert resolve(decoder, 123) == pytest.approx(0.38)
    # a user value still overrides the operating point
    assert resolve(decoder, 0, {"general": 0.2}) == pytest.approx(0.2)


def test_camie_operating_point_from_validation_results(synthetic_bundles: dict) -> None:
    spec = registry.get("camie-tagger-v2")
    decoder = synthetic_bundles[spec.slug].decoder
    artifacts = decoder.threshold_artifacts()
    assert artifacts.kind == KIND_OPERATING_POINT
    assert artifacts.operating_point == pytest.approx(0.49183673469387756, abs=1e-9)
    assert artifacts.profiles["MICRO OPT"] == pytest.approx(0.6142857142857143, abs=1e-9)
    assert artifacts.profiles["BALANCED"] == pytest.approx(0.6142857142857143, abs=1e-9)
    assert resolve(decoder, 20) == pytest.approx(0.49183673469387756, abs=1e-9)


def test_cl_tagger_v2_per_tag_layer_default_on(synthetic_bundles: dict) -> None:
    spec = registry.get("cl-tagger-v2")
    decoder = synthetic_bundles[spec.slug].decoder
    artifacts = decoder.threshold_artifacts()
    assert artifacts.kind == KIND_PER_TAG
    assert artifacts.per_tag is not None and artifacts.per_tag.shape == (108139,)
    assert artifacts.per_tag_column == "best_thr"
    assert artifacts.per_tag_enabled_by_default is True
    assert artifacts.per_category == {}
    # the layer is on by default: resolve returns the best_thr value, not 0.5
    assert resolve(decoder, 0) == pytest.approx(float(artifacts.per_tag[0]), abs=1e-6)
    assert resolve(decoder, 0, {"general": 0.9}) == pytest.approx(
        float(artifacts.per_tag[0]), abs=1e-6
    )
    # switched off -> the user value, else 0.5 (no per-category artifact)
    assert resolve(decoder, 0, {"general": 0.9}, per_tag_layer=False) == pytest.approx(0.9)
    assert resolve(decoder, 0, per_tag_layer=False) == 0.5


def test_models_without_an_artifact_resolve_to_half(synthetic_bundles: dict) -> None:
    for slug in ("wd-vit-v3", "wd-eva02-large-v3", "ashen-wd-eva02-2026-canary", "cl-tagger"):
        decoder = synthetic_bundles[slug].decoder
        artifacts = decoder.threshold_artifacts()
        assert artifacts.kind == KIND_NONE, slug
        assert artifacts.has_artifact is False
        assert resolve(decoder, 0) == 0.5
        general_index = next(i for i, c in enumerate(decoder.categories) if c == "general")
        assert resolve(decoder, general_index, {"general": 0.3}) == pytest.approx(0.3)


def test_per_tag_layer_default_only_for_cl_tagger_v2(synthetic_bundles: dict) -> None:
    defaults = {}
    for slug in registry.all_slugs():
        decoder = synthetic_bundles[slug].decoder
        artifacts = decoder.threshold_artifacts()
        if artifacts.per_tag is not None:
            defaults[slug] = artifacts.per_tag_enabled_by_default
    assert defaults == {
        "animetimm-caformer-b36": False,
        "animetimm-convnextv2-huge": False,
        "animetimm-eva-giant-560": False,
        "animetimm-eva02-large-448": False,
        "animetimm-swinv2-base-256": False,
        "animetimm-vit-giantopt-siglip-384": False,
        "cl-tagger-v2": True,
    }


# ---------------------------------------------------------------------------
# cl-tagger-v2 calibration table: parsed and exposed, never applied (D-029)
# ---------------------------------------------------------------------------


def test_cl_tagger_v2_calibration_table_is_parsed_but_not_applied(tmp_path: Path) -> None:
    names = ["a", "b", "c"]
    best = np.array([0.2, 0.5, 0.7], dtype=np.float32)
    calibration = np.full((3, 100), 0.25, dtype=np.float16)
    path = tmp_path / "model_tag_metrics.npz"
    np.savez(
        path,
        best_thr=best,
        tag_names=np.array(names, dtype=object),
        calibration_table=calibration,
        calib_method=np.array(["jeffreys"], dtype=object),
    )
    artifacts = parse_cl_tagger_v2_metrics(path, slug="cl-tagger-v2", tag_names=names)
    assert artifacts.kind == KIND_PER_TAG
    assert artifacts.calibration_table is not None
    assert artifacts.calibration_table.shape == (3, 100)
    assert artifacts.calibration_table.dtype == np.float16
    assert artifacts.calibration_method == "jeffreys"
    assert artifacts.tag_names_verified is True
    np.testing.assert_array_equal(artifacts.per_tag, best)

    decoder = BaseTagDecoder(
        slug="cl-tagger-v2",
        names=names,
        categories=["general", "general", "general"],
        rating_indices={},
        artifacts=artifacts,
    )
    # resolve returns best_thr, not the calibration table value (0.25)
    assert resolve(decoder, 0) == pytest.approx(0.2, abs=1e-6)
    assert resolve(decoder, 2) == pytest.approx(0.7, abs=1e-6)
    # decode returns the raw sigmoid probability, not a calibrated one
    raw = np.array([[0.0, 1.0, -1.0]], dtype=np.float32)
    probabilities = decoder.decode(raw, apply_sigmoid=True)
    assert probabilities[0, 0] == pytest.approx(0.5, abs=1e-6)
    assert probabilities[0, 1] == pytest.approx(1.0 / (1.0 + np.exp(-1.0)), abs=1e-6)


def test_cl_tagger_v2_tag_names_must_match_the_vocabulary_order(tmp_path: Path) -> None:
    names = ["a", "b", "c"]
    path = tmp_path / "model_tag_metrics.npz"
    np.savez(
        path,
        best_thr=np.zeros(3, dtype=np.float32),
        tag_names=np.array(["a", "c", "b"], dtype=object),
    )
    with pytest.raises(ThresholdArtifactError) as info:
        parse_cl_tagger_v2_metrics(path, slug="cl-tagger-v2", tag_names=names)
    assert "tag_names[1]" in str(info.value)
    assert "'c'" in str(info.value)


def test_cl_tagger_v2_best_thr_shape_mismatch_raises(tmp_path: Path) -> None:
    names = ["a", "b", "c"]
    path = tmp_path / "model_tag_metrics.npz"
    np.savez(
        path,
        best_thr=np.zeros(2, dtype=np.float32),
        tag_names=np.array(names, dtype=object),
    )
    with pytest.raises(ThresholdArtifactError, match="best_thr shape"):
        parse_cl_tagger_v2_metrics(path, slug="cl-tagger-v2", tag_names=names)


# ---------------------------------------------------------------------------
# parser errors and card verification
# ---------------------------------------------------------------------------


def test_animetimm_thresholds_unknown_code_raises(tmp_path: Path) -> None:
    path = tmp_path / "thresholds.csv"
    path.write_text("category,name,alpha,threshold,f1,precision,recall\n7,general,1.0,0.4,0,0,0\n")
    with pytest.raises(ThresholdArtifactError, match="unknown category code '7'"):
        parse_animetimm_thresholds(path, {"0": "general"}, slug="animetimm-caformer-b36")


def test_animetimm_thresholds_missing_column_raises(tmp_path: Path) -> None:
    path = tmp_path / "thresholds.csv"
    path.write_text("category,name\n0,general\n")
    with pytest.raises(ThresholdArtifactError, match="missing column 'threshold'"):
        parse_animetimm_thresholds(path, {"0": "general"}, slug="animetimm-caformer-b36")


def test_pixai_thresholds_empty_raises() -> None:
    with pytest.raises(ThresholdArtifactError):
        parse_pixai_thresholds({}, slug="pixai-tagger-v1")
    with pytest.raises(ThresholdArtifactError):
        parse_pixai_thresholds(None, slug="pixai-tagger-v1")


def test_camie_conflicting_profiles_raise(tmp_path: Path) -> None:
    path = tmp_path / "full_validation_results.json"
    path.write_text(
        json.dumps(
            {
                "results": [
                    {"CATEGORY": "OVERALL", "PROFILE": "MACRO OPT", "THRESHOLD": 0.49},
                    {"CATEGORY": "OVERALL", "PROFILE": "MACRO OPT", "THRESHOLD": 0.51},
                ]
            }
        )
    )
    with pytest.raises(ThresholdArtifactError, match="conflicting thresholds"):
        parse_camie_thresholds(path, slug="camie-tagger-v2")


def test_camie_without_macro_profile_raises(tmp_path: Path) -> None:
    path = tmp_path / "full_validation_results.json"
    path.write_text(
        json.dumps(
            {"results": [{"CATEGORY": "OVERALL", "PROFILE": "MICRO OPT", "THRESHOLD": 0.61}]}
        )
    )
    with pytest.raises(ThresholdArtifactError, match="MACRO OPT"):
        parse_camie_thresholds(path, slug="camie-tagger-v2")


def test_operating_point_requires_a_value() -> None:
    with pytest.raises(ThresholdArtifactError):
        operating_point_artifacts("x", operating_point=None)
    artifacts = operating_point_artifacts("x", operating_point=0.4, profiles={"a": 0.4})
    assert artifacts.kind == KIND_OPERATING_POINT
    assert artifacts.operating_point == 0.4


def test_artifact_disagreeing_with_the_card_raises(synthetic_models: Path, tmp_path: Path) -> None:
    spec = registry.get("animetimm-caformer-b36")
    source = synthetic_models / spec.slug
    target = tmp_path / spec.slug
    target.mkdir()
    for name in (spec.tags.file, "categories.json", "preprocess.json"):
        (target / name).write_text((source / name).read_text(encoding="utf-8"), encoding="utf-8")
    (target / "thresholds.csv").write_text(
        "category,name,alpha,threshold,f1,precision,recall\n"
        "0,general,1.0,0.99,0,0,0\n4,character,1.0,0.47,0,0,0\n9,rating,1.0,0.39,0,0,0\n",
        encoding="utf-8",
    )
    with pytest.raises(ThresholdArtifactError, match="general"):
        SelectedTagsCsvDecoder.from_model_dir(spec, target)


def test_pixai_threshold_disagreeing_with_the_card_raises(
    synthetic_models: Path, tmp_path: Path
) -> None:
    spec = registry.get("pixai-tagger-v1")
    data = json.loads((synthetic_models / spec.slug / spec.tags.file).read_text(encoding="utf-8"))
    data["category_best_threshold"]["general"] = 0.99
    target = tmp_path / spec.slug
    target.mkdir()
    (target / spec.tags.file).write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ThresholdArtifactError, match="general"):
        build_decoder(spec, target)


# ---------------------------------------------------------------------------
# real metadata files (skip when models/<slug>/ is absent)
# ---------------------------------------------------------------------------


def test_real_threshold_artifacts() -> None:
    if not _real_metadata_available("cl-tagger-v2"):
        pytest.skip("cl-tagger-v2 metadata not present")
    spec = registry.get("cl-tagger-v2")
    decoder = build_decoder(spec, _real_dir(spec.slug))
    artifacts = decoder.threshold_artifacts()
    assert artifacts.calibration_table is not None
    assert artifacts.calibration_table.shape == (108139, 100)
    assert artifacts.calibration_table.dtype == np.float16
    assert artifacts.calibration_method == "jeffreys"
    assert artifacts.tag_names_verified is True
    assert float(artifacts.per_tag.min()) == pytest.approx(0.12, abs=1e-6)
    assert float(artifacts.per_tag.max()) == pytest.approx(0.72, abs=1e-6)
    assert float(artifacts.per_tag.mean()) == pytest.approx(0.5218, abs=1e-4)
    assert resolve(decoder, 0) == pytest.approx(float(artifacts.per_tag[0]), abs=1e-6)
    assert resolve(decoder, 0, per_tag_layer=False) == 0.5

    animetimm = registry.get("animetimm-caformer-b36")
    if _real_metadata_available(animetimm.slug):
        a = build_decoder(animetimm, _real_dir(animetimm.slug)).threshold_artifacts()
        assert a.per_category == pytest.approx(
            {"general": 0.39, "character": 0.47, "rating": 0.39}, abs=1e-6
        )
        assert a.per_tag is not None and a.per_tag.shape == (12476,)
        assert a.per_tag_enabled_by_default is False

    pixai = registry.get("pixai-tagger-v1")
    if _real_metadata_available(pixai.slug):
        p = build_decoder(pixai, _real_dir(pixai.slug)).threshold_artifacts()
        assert p.per_category == pytest.approx(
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


# ---------------------------------------------------------------------------
# subplan 07: user values override the artifact, clearing restores it, and
# the pipeline's resolve_thresholds() vector uses the same D-030 chain
# ---------------------------------------------------------------------------


def test_user_value_overrides_the_artifact_default_and_clearing_restores_it() -> None:
    model = _chain_model()
    # no user value: the per-category artifact (tag 0) / operating point (tag 1)
    assert resolve(model, 0) == pytest.approx(0.4)
    assert resolve(model, 1) == pytest.approx(0.6)
    # the user value overrides the artifact default
    assert resolve(model, 0, {"general": 0.25}) == pytest.approx(0.25)
    assert resolve(model, 0, {("m", "general"): 0.22}) == pytest.approx(0.22)
    assert resolve(model, 1, {"character": 0.33}) == pytest.approx(0.33)
    # clearing the value (absent / None) restores the artifact value
    assert resolve(model, 0, {}) == pytest.approx(0.4)
    assert resolve(model, 0, {"general": None}) == pytest.approx(0.4)
    assert resolve(model, 1, {"character": None}) == pytest.approx(0.6)
    assert resolve(model, 0, {("m", "general"): None}) == pytest.approx(0.4)
    # a cleared pair falls back to the bare category value, then to the artifact
    assert resolve(model, 0, {("m", "general"): None, "general": 0.25}) == pytest.approx(0.25)
    assert resolve(model, 0, {("m", "general"): None, "general": None}) == pytest.approx(0.4)


def test_pipeline_resolve_thresholds_returns_the_whole_vector() -> None:
    from booru_dataset_tagger.core.pipeline import resolve_threshold, resolve_thresholds

    model = _chain_model()
    # tag 0 general -> per-category 0.4; tag 1 character -> operating point 0.6;
    # tag 2 general -> 0.4; tag 3 rating -> operating point 0.6
    assert list(resolve_thresholds(model)) == pytest.approx([0.4, 0.6, 0.4, 0.6])
    assert resolve_threshold(model, 0) == pytest.approx(0.4)
    assert resolve_threshold(model, 1) == pytest.approx(0.6)
    with pytest.raises(IndexError):
        resolve_threshold(model, 4)


def test_pipeline_resolve_thresholds_user_override_and_clearing() -> None:
    from booru_dataset_tagger.core.pipeline import resolve_thresholds

    model = _chain_model()
    assert list(resolve_thresholds(model, {"general": 0.3, "character": 0.25})) == pytest.approx(
        [0.3, 0.25, 0.3, 0.6]
    )
    # the (slug, category) pair wins over the bare category
    assert list(resolve_thresholds(model, {("m", "general"): 0.21, "general": 0.3})) == (
        pytest.approx([0.21, 0.6, 0.21, 0.6])
    )
    # clearing the values restores the artifact defaults
    cleared = {"general": None, "character": None}
    assert list(resolve_thresholds(model, cleared)) == pytest.approx([0.4, 0.6, 0.4, 0.6])
    assert list(resolve_thresholds(model, {})) == pytest.approx([0.4, 0.6, 0.4, 0.6])


def test_pipeline_resolve_thresholds_reads_a_model_outputs_artifacts() -> None:
    from booru_dataset_tagger.core.pipeline import ModelOutput, resolve_thresholds

    output = ModelOutput(
        slug="m",
        probs=np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32),
        names=["a", "b", "c", "d"],
        categories=np.asarray(["general", "character", "general", "rating"], dtype=object),
        artifacts=_chain_artifacts(),
    )
    assert list(resolve_thresholds(output)) == pytest.approx([0.4, 0.6, 0.4, 0.6])
    assert list(resolve_thresholds(output, {"general": 0.3})) == pytest.approx(
        [0.3, 0.6, 0.3, 0.6]
    )
    # the per-tag layer toggle still follows D-030 (layer on -> tag 0 = 0.2)
    assert list(resolve_thresholds(output, per_tag_layer=True)) == pytest.approx(
        [0.2, 0.6, 0.4, 0.6]
    )
    # a ModelOutput without artifacts resolves to 0.5 / the user value
    bare = ModelOutput(
        slug="m",
        probs=np.array([0.5, 0.5], dtype=np.float32),
        names=["a", "b"],
        categories=np.asarray(["general", "rating"], dtype=object),
    )
    assert list(resolve_thresholds(bare)) == pytest.approx([0.5, 0.5])
    assert list(resolve_thresholds(bare, {"general": 0.2})) == pytest.approx([0.2, 0.5])
