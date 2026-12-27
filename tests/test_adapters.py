"""Adapter registry tests: the 17 bundles and findings §4 row for row.

The default run builds all 17 bundles from synthetic metadata in ``tmp_path``
(no weights); the real-model check skips when ``models/<slug>/`` is absent.
"""

from __future__ import annotations

import importlib.util
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from booru_dataset_tagger import paths
from booru_dataset_tagger.core import registry
from booru_dataset_tagger.core.adapters import (
    AdapterBundle,
    build_adapter,
    describe_bundle,
    preprocessor_recipe,
    resolve_model_dir,
)
from booru_dataset_tagger.core.backends.onnx_backend import OnnxBackend
from booru_dataset_tagger.core.decoders import DecoderError
from booru_dataset_tagger.core.embeddings import (
    OnnxEmbedding,
    TimmEmbedding,
    WdV3TorchEmbedding,
    build_embedding,
    has_onnx_alt,
)
from booru_dataset_tagger.core.interfaces import TaggerBackend
from booru_dataset_tagger.core.layout import LayoutAdapter
from booru_dataset_tagger.core.model_store import ModelStatus, ModelStore

HANDOFF = paths.workspace_root() / "booru_taggers_abstraction_layer_handoff"

RECIPE_BY_ADAPTER = {
    "PreprocessJsonAdapter": "letterbox_pad_to_size",
    "WDv3Adapter": "pad_to_square_white",
    "DanbooruAdapter": "pad_to_square_white",
    "CamieAdapter": "letterbox_aspect_preserve",
    "RescalePadAdapter": "resize_then_center_pad",
    "ClTaggerV2Adapter": "stretch",
}

NORMALISATIONS = {
    "ImageNet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "CLIP": ((0.481, 0.458, 0.408), (0.269, 0.261, 0.276)),
    "\u00b10.5": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    "none": (None, None),
}


def _load_script(name: str):
    path = paths.workspace_root() / "scripts" / f"{name}.py"
    module_spec = importlib.util.spec_from_file_location(f"{name}_script", path)
    module = importlib.util.module_from_spec(module_spec)
    assert module_spec.loader is not None
    module_spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# findings §4: the per-model adapter assignment table
# ---------------------------------------------------------------------------


def parse_findings_section4() -> dict[str, dict[str, str]]:
    text = (HANDOFF / "docs" / "abstraction_layer_findings.md").read_text(encoding="utf-8")
    section = text.split("## 4. Per-model adapter assignment", 1)[1].split("\n## ", 1)[0]
    rows: dict[str, dict[str, str]] = {}
    header: list[str] | None = None
    for line in section.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        if set(stripped) <= set("|-: "):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split(" | ")]
        if cells[0] == "slug":
            header = cells
            continue
        if header is None:
            continue
        assert len(cells) == len(header) == 6, cells
        rows[cells[0]] = dict(zip(header, cells))
    return rows


def _expected_layout(cell: str) -> dict:
    match = re.match(r"LayoutAdapter\(([^,]+),\s*([^,]+),\s*(\[[^\]]*\]),\s*(.+)\)", cell)
    assert match, cell
    layout, channel_order, scale, norm = (part.strip() for part in match.groups())
    mean, std = NORMALISATIONS[norm]
    return {
        "layout": layout,
        "channel_order": channel_order,
        "scale": scale,
        "mean": mean,
        "std": std,
    }


def _expected_embedding(cell: str) -> dict:
    if cell.startswith("\u2014") or cell.strip() in ("-", ""):
        return {"available": False}
    match = re.match(r"(\w+Embedding)\s+\((\d+)-d", cell)
    assert match, cell
    class_name, dim = match.group(1), int(match.group(2))
    torch_only = "torch weights only" in cell
    if class_name == "TimmEmbedding" and torch_only:
        class_name = "WdV3TorchEmbedding"
    return {
        "available": True,
        "class": class_name,
        "dim": dim,
        "onnx_alt": "ONNX embedding output" in cell,
    }


def _assert_close_tuple(ours, theirs) -> None:
    if theirs is None:
        assert ours is None
        return
    assert ours is not None
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs):
        # the findings doc rounds the statistics to 3 decimals (e.g. CLIP 0.481)
        assert math.isclose(float(a), float(b), abs_tol=1e-3), (ours, theirs)


def test_adapters_match_findings_section4_row_for_row(synthetic_bundles: dict) -> None:
    table = parse_findings_section4()
    assert len(table) == 17
    assert set(table) == set(registry.all_slugs())

    bundles = synthetic_bundles
    assert len(bundles) == 17

    for slug in registry.all_slugs():
        row = table[slug]
        bundle = bundles[slug]
        described = describe_bundle(bundle)
        spec = registry.get(slug)

        # backend class (the first class named in the cell is the primary one)
        expected_backend = row["TaggerBackend"].split()[0]
        assert described["backend"] == expected_backend, slug
        assert isinstance(bundle.backend, TaggerBackend)

        # preprocessor: the findings' adapter family maps to one of the 5 recipes
        adapter_name = row["Preprocessor"].split()[0]
        expected_recipe = RECIPE_BY_ADAPTER[adapter_name]
        assert described["preprocess_mode"] == expected_recipe, slug
        assert preprocessor_recipe(bundle.preprocessor) == expected_recipe
        assert spec.preprocess.resize_mode == expected_recipe or (
            expected_recipe == "resize_then_center_pad"
        )

        # layout fields
        expected_layout = _expected_layout(row["LayoutAdapter"])
        assert described["layout"]["layout"] == expected_layout["layout"], slug
        assert described["layout"]["channel_order"] == expected_layout["channel_order"], slug
        # The findings §4 cell writes the scale as the post-/255 range when the
        # recipe normalises: ashen's card carries scale "[0,255]" + mean/std 0.5
        # (the same transform the findings calls "[0,1], ±0.5"); model_matrix
        # agrees with the card ("[0,255] · ±0.5").  The card is the source of
        # truth for the adapter; accept the [0,1] shorthand when mean/std are set.
        scale_ok = described["layout"]["scale"] == expected_layout["scale"] or (
            expected_layout["scale"] == "[0,1]" and bundle.layout.mean is not None
        )
        assert scale_ok, (slug, described["layout"]["scale"], expected_layout["scale"])
        _assert_close_tuple(bundle.layout.mean, expected_layout["mean"])
        _assert_close_tuple(bundle.layout.std, expected_layout["std"])
        assert isinstance(bundle.layout, LayoutAdapter)

        # decoder class
        expected_decoder = row["TagDecoder"].split()[0]
        assert described["decoder"] == expected_decoder, slug

        # embedding capability
        expected_embedding = _expected_embedding(row["EmbeddingCapability"])
        ours = described["embedding"]
        if not expected_embedding["available"]:
            assert ours is None, slug
            assert bundle.embedding is None
        else:
            assert ours is not None, slug
            assert ours["class"] == expected_embedding["class"], slug
            assert ours["dim"] == expected_embedding["dim"], slug
            assert has_onnx_alt(spec) == expected_embedding["onnx_alt"], slug


def test_onnx_alt_embedding_attaches_to_the_onnx_backend(synthetic_models: Path) -> None:
    for slug in ("animetimm-caformer-b36", "animetimm-eva02-large-448", "animetimm-swinv2-base-256"):
        spec = registry.get(slug)
        backend = OnnxBackend(spec.slug, spec.output_kind, spec.n_classes)
        capability = build_embedding(spec, backend, synthetic_models / slug)
        assert isinstance(capability, OnnxEmbedding)
        assert capability.backend is backend
        assert capability.dim == spec.embeddings.dim

    for slug in (
        "animetimm-convnextv2-huge",
        "animetimm-eva-giant-560",
        "animetimm-vit-giantopt-siglip-384",
    ):
        spec = registry.get(slug)
        backend = OnnxBackend(spec.slug, spec.output_kind, spec.n_classes)
        capability = build_embedding(spec, backend, synthetic_models / slug)
        assert isinstance(capability, TimmEmbedding)


# ---------------------------------------------------------------------------
# bundle construction
# ---------------------------------------------------------------------------


def test_build_adapter_builds_all_parts_without_loading(synthetic_bundles: dict) -> None:
    for slug in registry.all_slugs():
        spec = registry.get(slug)
        bundle = synthetic_bundles[slug]
        assert isinstance(bundle, AdapterBundle)
        assert bundle.slug == slug
        assert bundle.spec is spec
        assert bundle.backend.loaded is False
        assert bundle.preprocessor.target_size == spec.preprocess.target_size
        assert isinstance(bundle.layout, LayoutAdapter)
        assert len(bundle.decoder.names) == spec.tags.n_tags
        assert bundle.has_embeddings == (bundle.embedding is not None)
        assert (bundle.embedding is not None) == spec.embeddings.available


def test_build_adapter_accepts_a_custom_backend(synthetic_models: Path) -> None:
    class FakeBackend:
        slug = "wd-vit-v3"
        output_kind = "probs"
        n_classes = 10861
        loaded = False

        def load(self, local_dir, spec) -> None:
            self.loaded = True

        def predict_batch(self, batch):
            return np.zeros((batch.shape[0], self.n_classes), dtype=np.float32)

        def close(self) -> None:
            self.loaded = False

    fake = FakeBackend()
    bundle = build_adapter("wd-vit-v3", synthetic_models / "wd-vit-v3", backend=fake)
    assert bundle.backend is fake
    assert bundle.backend.loaded is False


def test_build_adapter_passes_device_to_the_backend(synthetic_models: Path) -> None:
    directory = synthetic_models / "animetimm-caformer-b36"
    bundle = build_adapter("animetimm-caformer-b36", directory, device="cuda:0")
    assert bundle.backend.device == "cuda:0"
    default = build_adapter("animetimm-caformer-b36", directory)
    assert default.backend.device == "cpu"
    pixai = build_adapter("pixai-tagger-v1", synthetic_models / "pixai-tagger-v1", device="cuda:1")
    assert pixai.backend.device == "cuda:1"


def test_build_adapter_unknown_slug_raises(synthetic_models: Path) -> None:
    with pytest.raises(KeyError):
        build_adapter("no-such-model", synthetic_models)


def test_build_adapter_missing_metadata_raises(tmp_path: Path) -> None:
    with pytest.raises(DecoderError):
        build_adapter("wd-vit-v3", tmp_path / "missing")


def test_bundle_close_releases_the_embedding(synthetic_models: Path) -> None:
    bundle = build_adapter("wd-vit-v3", synthetic_models / "wd-vit-v3")
    assert isinstance(bundle.embedding, WdV3TorchEmbedding)
    bundle.close()  # must not raise even when nothing is loaded
    assert bundle.backend.loaded is False
    assert bundle.embedding.loaded is False


def test_resolve_model_dir_defaults_to_the_model_store(tmp_path: Path) -> None:
    assert resolve_model_dir("wd-vit-v3") == paths.default_model_dir() / "wd-vit-v3"
    assert resolve_model_dir("wd-vit-v3", tmp_path) == tmp_path


def test_describe_bundle_fields(synthetic_models: Path) -> None:
    described = describe_bundle(build_adapter("pixai-tagger-v1", synthetic_models / "pixai-tagger-v1"))
    assert described["slug"] == "pixai-tagger-v1"
    assert described["group"] == "C"
    assert described["framework"] == "transformers"
    assert described["backend"] == "TransformersTrustRemoteCodeBackend"
    assert described["decoder"] == "PixaiConfigDecoder"
    assert described["threshold_kind"] == "per_category"
    assert described["n_classes"] == 30877
    assert described["n_tags"] == 30877
    assert described["output_kind"] == "logits"
    assert described["embedding"] == {"class": "HeadHookEmbedding", "dim": 1024}
    assert described["rating_indices"]["rating:e"] == 30876
    assert described["batching"]["supported"] is True
    assert described["preprocess_mode"] == "resize_then_center_pad"
    assert described["tag_file"] == "config.json"


# ---------------------------------------------------------------------------
# capability_check.py
# ---------------------------------------------------------------------------


def test_capability_check_parses_the_handoff_matrix() -> None:
    script = _load_script("capability_check")
    matrix = script.parse_model_matrix(
        (HANDOFF / "docs" / "model_matrix.md").read_text(encoding="utf-8")
    )
    assert len(matrix) == 17
    assert set(matrix) == set(registry.all_slugs())
    row = matrix["animetimm-caformer-b36"]
    assert row["group"] == "**A**"
    assert row["loader"].startswith("timm")
    assert row["embeddings"] == "768"
    batching = script.parse_findings_batching(
        (HANDOFF / "docs" / "abstraction_layer_findings.md").read_text(encoding="utf-8")
    )
    assert len(batching) == 17
    assert "1.5e-05" in batching["animetimm-caformer-b36"]


def test_capability_check_detects_a_mismatch() -> None:
    script = _load_script("capability_check")
    matrix_text = (HANDOFF / "docs" / "model_matrix.md").read_text(encoding="utf-8")
    matrix = script.parse_model_matrix(matrix_text)
    row = matrix["wd-vit-v3"]
    assert script.compare_row(
        {
            "slug": "wd-vit-v3",
            "group": "A",
            "framework": "onnxruntime",
            "n_classes": 10861,
            "output_kind": "probs",
            "layout": {"layout": "NHWC"},
            "rating_indices": {"general": 0, "sensitive": 1, "questionable": 2, "explicit": 3},
            "threshold_kind": "none",
            "tag_file": "selected_tags.csv",
            "n_tags": 10861,
            "embedding": {"class": "WdV3TorchEmbedding", "dim": 768},
            "batching": {"supported": True, "max_abs_diff": 0.0},
            "threshold_details": {},
        },
        row,
        None,
    ) == []
    tampered = dict(row)
    tampered["embeddings"] = "1024"
    mismatches = script.compare_row(
        {
            "slug": "wd-vit-v3",
            "group": "A",
            "framework": "onnxruntime",
            "n_classes": 10861,
            "output_kind": "probs",
            "layout": {"layout": "NHWC"},
            "rating_indices": {"general": 0, "sensitive": 1, "questionable": 2, "explicit": 3},
            "threshold_kind": "none",
            "tag_file": "selected_tags.csv",
            "n_tags": 10861,
            "embedding": {"class": "WdV3TorchEmbedding", "dim": 768},
            "batching": {"supported": True, "max_abs_diff": 0.0},
            "threshold_details": {},
        },
        tampered,
        None,
    )
    assert any("embedding_dim" in item for item in mismatches)


@lru_cache(maxsize=1)
def _model_store_ready() -> bool:
    states = ModelStore(paths.default_model_dir()).inspect()
    return all(
        states[slug].status == ModelStatus.READY for slug in registry.all_slugs()
    )


def test_capability_check_matches_all_17_real_models() -> None:
    if not _model_store_ready():
        pytest.skip(f"the 17 models are not ready in {paths.default_model_dir()}")
    script = _load_script("capability_check")
    matrix = script.parse_model_matrix(
        (HANDOFF / "docs" / "model_matrix.md").read_text(encoding="utf-8")
    )
    findings = script.parse_findings_batching(
        (HANDOFF / "docs" / "abstraction_layer_findings.md").read_text(encoding="utf-8")
    )
    rows, errors = script.build_rows(paths.default_model_dir())
    assert errors == []
    assert len(rows) == 17
    mismatches: list[str] = []
    for row in rows:
        mismatches.extend(script.compare_row(row, matrix[row["slug"]], findings.get(row["slug"])))
    assert mismatches == []
