"""Embedding tests: 13/17 capabilities, the four paths, lazy loading.

The default run builds capabilities from synthetic metadata only (no weights).
The weight-loading tests (``@pytest.mark.weights``) are opt-in via
``BDT_WEIGHT_TESTS=1`` and use cheap models only (animetimm-swinv2-base-256,
wd-vit-v3).
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from booru_dataset_tagger import paths
from booru_dataset_tagger.core import registry
from booru_dataset_tagger.core.backends import create_backend
from booru_dataset_tagger.core.backends.onnx_backend import OnnxBackend
from booru_dataset_tagger.core.backends.timm_backend import TimmBackend
from booru_dataset_tagger.core.embeddings import (
    EmbeddingCapability,
    HeadHookEmbedding,
    OnnxEmbedding,
    TimmEmbedding,
    WdV3TorchEmbedding,
    build_embedding,
    has_onnx_alt,
)
from booru_dataset_tagger.core.layout import LayoutAdapter
from booru_dataset_tagger.core.model_store import ModelStatus, ModelStore
from booru_dataset_tagger.core.preprocess import build_preprocessor, load_image

NO_EMBEDDINGS = {
    "danbooru-tagger-v1",
    "cl-tagger",
    "camie-tagger-v2",
    "cl-tagger-v2",
}

ONNX_ALT_SLUGS = {
    "animetimm-caformer-b36",
    "animetimm-eva02-large-448",
    "animetimm-swinv2-base-256",
}

FIXTURE = (
    paths.workspace_root()
    / "booru_taggers_abstraction_layer_handoff"
    / "fixtures"
    / "images"
    / "01_portrait.png"
)


def _capabilities(synthetic_models: Path) -> dict[str, tuple[object, object]]:
    result = {}
    for slug in registry.all_slugs():
        spec = registry.get(slug)
        backend = create_backend(spec)
        result[slug] = (backend, build_embedding(spec, backend, synthetic_models / slug))
    return result


def test_13_of_17_have_an_embedding_capability(synthetic_models: Path) -> None:
    capabilities = _capabilities(synthetic_models)
    have = []
    for slug, (_, capability) in capabilities.items():
        spec = registry.get(slug)
        if capability is None:
            assert slug in NO_EMBEDDINGS, slug
            assert spec.embeddings.available is False
        else:
            have.append(slug)
            assert isinstance(capability, EmbeddingCapability), slug
            assert capability.dim == spec.embeddings.dim
    assert len(have) == 13
    assert set(registry.all_slugs()) - set(have) == NO_EMBEDDINGS
    # the 4 ONNX-only Group B models report no embeddings, not an error
    assert NO_EMBEDDINGS == {
        "danbooru-tagger-v1",
        "cl-tagger",
        "camie-tagger-v2",
        "cl-tagger-v2",
    }


def test_embedding_dim_per_model(synthetic_models: Path) -> None:
    expected = {
        "animetimm-caformer-b36": 768,
        "animetimm-convnextv2-huge": 2816,
        "animetimm-eva02-large-448": 1024,
        "animetimm-swinv2-base-256": 1024,
        "animetimm-vit-giantopt-siglip-384": 1536,
        "animetimm-eva-giant-560": 1408,
        "ashen-wd-eva02-2026-canary": 1024,
        "wd-eva02-large-v3": 1024,
        "wd-vit-large-v3": 1024,
        "wd-swinv2-v3": 1024,
        "wd-convnext-v3": 1024,
        "wd-vit-v3": 768,
        "pixai-tagger-v1": 1024,
    }
    capabilities = _capabilities(synthetic_models)
    for slug, dim in expected.items():
        capability = capabilities[slug][1]
        assert capability is not None, slug
        assert capability.dim == dim, slug


def test_embedding_class_per_family(synthetic_models: Path) -> None:
    capabilities = _capabilities(synthetic_models)
    for slug, (_, capability) in capabilities.items():
        if slug in NO_EMBEDDINGS:
            assert capability is None
        elif slug.startswith("animetimm-"):
            assert isinstance(capability, TimmEmbedding), slug
        elif slug == "ashen-wd-eva02-2026-canary":
            assert isinstance(capability, TimmEmbedding)
        elif slug.startswith("wd-"):
            assert isinstance(capability, WdV3TorchEmbedding), slug
        elif slug == "pixai-tagger-v1":
            assert isinstance(capability, HeadHookEmbedding)
        else:  # pragma: no cover - guarded by the sets above
            raise AssertionError(slug)


def test_animetimm_onnx_alt_uses_the_onnx_embedding_output(synthetic_models: Path) -> None:
    for slug in registry.all_slugs():
        spec = registry.get(slug)
        if not slug.startswith("animetimm-"):
            continue
        expected_alt = slug in ONNX_ALT_SLUGS
        assert has_onnx_alt(spec) is expected_alt, slug
        onnx_backend = OnnxBackend(spec.slug, spec.output_kind, spec.n_classes)
        capability = build_embedding(spec, onnx_backend, synthetic_models / slug)
        if expected_alt:
            assert isinstance(capability, OnnxEmbedding), slug
            assert capability.output_name == "embedding"
        else:
            assert isinstance(capability, TimmEmbedding), slug
        assert capability.dim == spec.embeddings.dim


def test_building_never_loads_weights(synthetic_models: Path) -> None:
    capabilities = _capabilities(synthetic_models)
    for slug, (backend, capability) in capabilities.items():
        assert backend.loaded is False, slug
        if isinstance(capability, WdV3TorchEmbedding):
            assert capability.loaded is False, slug
        if isinstance(capability, (TimmEmbedding, HeadHookEmbedding)):
            with pytest.raises(RuntimeError, match="not loaded"):
                capability.extract(np.zeros((1, 4), dtype=np.float32))
        if isinstance(capability, OnnxEmbedding):
            with pytest.raises(RuntimeError, match="before load"):
                capability.extract(np.zeros((1, 3, 8, 8), dtype=np.float32))


def test_onnx_embedding_runs_the_embedding_output() -> None:
    class FakeOnnxBackend:
        slug = "fake"

        def __init__(self) -> None:
            self.calls: list[tuple[tuple[int, ...], str]] = []

        def run_output(self, batch: np.ndarray, output_name: str) -> np.ndarray:
            self.calls.append((tuple(batch.shape), output_name))
            return np.full((batch.shape[0], 8), 1.5, dtype=np.float32)

    backend = FakeOnnxBackend()
    capability = OnnxEmbedding(backend, 8)
    batch = np.zeros((2, 3, 4, 4), dtype=np.float32)
    out = capability.extract(batch)
    assert out.shape == (2, 8)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, np.full((2, 8), 1.5, dtype=np.float32))
    assert backend.calls == [((2, 3, 4, 4), "embedding")]

    wrong = OnnxEmbedding(backend, 9)
    with pytest.raises(ValueError, match=r"expected \[2, 9\]"):
        wrong.extract(batch)


def test_onnx_embedding_requires_a_loaded_session() -> None:
    spec = registry.get("animetimm-caformer-b36")
    backend = OnnxBackend(spec.slug, spec.output_kind, spec.n_classes)
    capability = OnnxEmbedding(backend, spec.embeddings.dim)
    with pytest.raises(RuntimeError, match="before load"):
        capability.extract(np.zeros((1, 3, 8, 8), dtype=np.float32))


def test_head_hook_embedding_requires_a_loaded_backend() -> None:
    class FakeBackend:
        slug = "pixai-tagger-v1"
        model = None

    capability = HeadHookEmbedding(FakeBackend(), 1024)
    with pytest.raises(RuntimeError, match="not loaded"):
        capability.extract(np.zeros((1, 3, 8, 8), dtype=np.float32))


def test_wd_v3_torch_embedding_is_lazy(tmp_path: Path) -> None:
    spec = registry.get("wd-vit-v3")
    capability = WdV3TorchEmbedding(spec.slug, tmp_path, spec)
    assert capability.dim == 768
    assert capability.loaded is False
    with pytest.raises(FileNotFoundError):
        capability.extract(np.zeros((1, 448, 448, 3), dtype=np.float32))
    assert capability.loaded is False
    capability.close()
    assert capability.loaded is False


def test_build_embedding_requires_a_dir_for_wd_v3() -> None:
    spec = registry.get("wd-vit-v3")
    backend = create_backend(spec)
    with pytest.raises(ValueError, match="model directory"):
        build_embedding(spec, backend, None)


# ---------------------------------------------------------------------------
# weight-loading tests (opt-in: BDT_WEIGHT_TESTS=1) — cheap models only
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _inspect() -> dict:
    return ModelStore(paths.default_model_dir()).inspect()


def require_ready(slug: str) -> Path:
    state = _inspect().get(slug)
    if state is None or state.status != ModelStatus.READY:
        pytest.skip(f"weights for {slug} are not present in {paths.default_model_dir()}")
    return Path(state.path)


def _fixture_batch(spec) -> np.ndarray:
    pre = build_preprocessor(spec, paths.default_model_dir() / spec.slug)
    layout = LayoutAdapter.from_spec(spec)
    tensor = layout.apply(pre(load_image(FIXTURE)))
    return np.ascontiguousarray(tensor[None, ...], dtype=np.float32)


@pytest.mark.weights
def test_timm_embedding_extract_animetimm_swinv2() -> None:
    slug = "animetimm-swinv2-base-256"
    local_dir = require_ready(slug)
    spec = registry.get(slug)
    batch = _fixture_batch(spec)
    backend = TimmBackend(spec.slug, spec.output_kind, spec.n_classes)
    backend.load(local_dir, spec)
    try:
        capability = build_embedding(spec, backend, local_dir)
        assert isinstance(capability, TimmEmbedding)
        out = capability.extract(batch)
    finally:
        backend.close()
    assert out.shape == (1, spec.embeddings.dim)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    assert float(np.linalg.norm(out[0])) > 0.0


@pytest.mark.weights
def test_onnx_embedding_output_matches_timm_animetimm_swinv2() -> None:
    slug = "animetimm-swinv2-base-256"
    local_dir = require_ready(slug)
    spec = registry.get(slug)
    batch = _fixture_batch(spec)

    # the ONNX alt graph is model.onnx; the card's primary weights_file is the
    # timm model.safetensors, so point the backend at the alt file explicitly
    alt_spec = replace(spec, loader=replace(spec.loader, weights_file="model.onnx"))
    onnx_backend = OnnxBackend(spec.slug, spec.output_kind, spec.n_classes)
    onnx_backend.load(local_dir, alt_spec)
    try:
        assert "embedding" in onnx_backend.output_names()
        capability = build_embedding(spec, onnx_backend, local_dir)
        assert isinstance(capability, OnnxEmbedding)
        onnx_embedding = capability.extract(batch)
    finally:
        onnx_backend.close()

    timm_backend = TimmBackend(spec.slug, spec.output_kind, spec.n_classes)
    timm_backend.load(local_dir, spec)
    try:
        timm_embedding = TimmEmbedding(timm_backend, spec.embeddings.dim).extract(batch)
    finally:
        timm_backend.close()

    assert onnx_embedding.shape == timm_embedding.shape == (1, 1024)
    max_diff = float(np.abs(onnx_embedding - timm_embedding).max())
    # recorded parity: embedding_max_abs_diff 3.58e-06
    assert max_diff < 1e-3


@pytest.mark.weights
def test_wd_v3_torch_embedding_extract_wd_vit_v3() -> None:
    slug = "wd-vit-v3"
    local_dir = require_ready(slug)
    spec = registry.get(slug)
    batch = _fixture_batch(spec)
    assert batch.shape == (1, 448, 448, 3)  # NHWC BGR [0,255] (the ONNX layout)

    capability = WdV3TorchEmbedding(slug, local_dir, spec)
    assert capability.loaded is False
    out = capability.extract(batch)
    assert capability.loaded is True
    assert out.shape == (1, 768)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    assert float(np.linalg.norm(out[0])) > 0.0
    capability.close()
    assert capability.loaded is False

    # the context-manager form releases the torch model on exit
    with WdV3TorchEmbedding(slug, local_dir, spec) as scoped:
        second = scoped.extract(batch)
        assert scoped.loaded is True
    assert scoped.loaded is False
    np.testing.assert_allclose(second, out, atol=1e-5)
