"""The adapter registry: one :class:`AdapterBundle` per slug (findings §4).

``build_adapter(slug, local_dir)`` assembles the five swappable parts of the
abstraction layer for one model:

* ``backend`` — ``TaggerBackend`` from ``spec.loader.framework`` (constructed,
  **not loaded**);
* ``preprocessor`` — ``build_preprocessor(spec, local_dir)``;
* ``layout`` — ``LayoutAdapter.from_spec(spec)``;
* ``decoder`` — ``build_decoder(spec, local_dir)`` (tag metadata + threshold
  artifacts, read from the model directory);
* ``embedding`` — ``build_embedding(spec, backend, local_dir)`` or ``None``.

**Attaching an embedding capability to a loaded model.**  The capability is
built with the bundle and holds a reference to the *same backend instance*
the caller will load:

* timm models — :class:`TimmEmbedding` reads ``backend.model`` at extract time;
* animetimm with an ONNX alt (3 models) when the active backend is
  ``OnnxBackend`` — :class:`OnnxEmbedding` runs the graph's ``embedding``
  output through ``backend.run_output``;
* WD v3 (5 models) — :class:`WdV3TorchEmbedding` owns its own lazy torch model
  (``model.safetensors`` + timm, strict), created on the first ``extract()``
  and released by ``close()`` (use it as a context manager for a batch);
* pixai — :class:`HeadHookEmbedding` installs a forward hook on
  ``backend.model.head`` at extract time and removes it on ``close()``.

Building a bundle never loads weights: the decoders read metadata files only
and the embedding capabilities are inert until ``extract()``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .. import paths
from . import registry
from .backends.factory import create_backend
from .decoders import TagDecoder, build_decoder
from .embeddings import EmbeddingCapability, build_embedding
from .interfaces import Preprocessor, TaggerBackend
from .layout import LayoutAdapter
from .model_specs import ModelSpec
from .preprocess import (
    LetterboxPreprocessor,
    PadToSquarePreprocessor,
    PreprocessJsonAdapter,
    ResizeThenCenterPadPreprocessor,
    StretchPreprocessor,
    build_preprocessor,
)

PREPROCESSOR_RECIPES: dict[type, str] = {
    PadToSquarePreprocessor: "pad_to_square_white",
    LetterboxPreprocessor: "letterbox_aspect_preserve",
    StretchPreprocessor: "stretch",
    ResizeThenCenterPadPreprocessor: "resize_then_center_pad",
    PreprocessJsonAdapter: "letterbox_pad_to_size",
}


@dataclass(frozen=True)
class AdapterBundle:
    """The five abstraction-layer parts of one model (backend not loaded)."""

    slug: str
    spec: ModelSpec
    backend: TaggerBackend
    preprocessor: Preprocessor
    layout: LayoutAdapter
    decoder: TagDecoder
    embedding: EmbeddingCapability | None

    @property
    def has_embeddings(self) -> bool:
        return self.embedding is not None

    def close(self) -> None:
        """Release the backend and the embedding capability (if any)."""
        self.backend.close()
        close = getattr(self.embedding, "close", None)
        if callable(close):
            close()


def preprocessor_recipe(preprocessor: Any) -> str:
    """Return the recipe id of a preprocessor instance (one of ``RESIZE_MODES``)."""
    for cls, recipe in PREPROCESSOR_RECIPES.items():
        if isinstance(preprocessor, cls):
            return recipe
    raise TypeError(f"unknown preprocessor type: {type(preprocessor).__name__}")


def resolve_model_dir(slug: str, local_dir: str | Path | None = None) -> Path:
    """The model directory: *local_dir* when given, else ``<model dir>/<slug>``."""
    if local_dir is not None:
        return Path(local_dir)
    return paths.default_model_dir() / slug


def build_adapter(
    slug: str,
    local_dir: str | Path | None = None,
    *,
    backend: TaggerBackend | None = None,
    threads: int | None = None,
    providers: Any = None,
    device: str | None = None,
) -> AdapterBundle:
    """Assemble the bundle for *slug* from its model directory (no weights loaded)."""
    spec = registry.get(slug)
    directory = resolve_model_dir(slug, local_dir)
    if backend is None:
        backend = create_backend(spec, threads=threads, providers=providers, device=device)
    preprocessor = build_preprocessor(spec, directory)
    layout = LayoutAdapter.from_spec(spec)
    decoder = build_decoder(spec, directory)
    embedding = build_embedding(spec, backend, directory, threads=threads)
    return AdapterBundle(
        slug=slug,
        spec=spec,
        backend=backend,
        preprocessor=preprocessor,
        layout=layout,
        decoder=decoder,
        embedding=embedding,
    )


def build_all(
    local_dir: str | Path | None = None,
    *,
    slugs: Iterable[str] | None = None,
    threads: int | None = None,
    device: str | None = None,
) -> dict[str, AdapterBundle]:
    """Build the bundles for all 17 slugs (or *slugs*), keyed by slug.

    When *local_dir* is a root directory, each model is read from
    ``<local_dir>/<slug>``; when it is ``None`` the default model store is used.
    """
    wanted = list(slugs) if slugs is not None else list(registry.all_slugs())
    root = Path(local_dir) if local_dir is not None else None
    bundles: dict[str, AdapterBundle] = {}
    for slug in wanted:
        directory = (root / slug) if root is not None else None
        bundles[slug] = build_adapter(slug, directory, threads=threads, device=device)
    return bundles


def describe_bundle(bundle: AdapterBundle) -> dict[str, Any]:
    """A plain-data summary of a bundle (capability matrix row / tests)."""
    spec = bundle.spec
    artifacts = bundle.decoder.threshold_artifacts()
    embedding = bundle.embedding
    per_tag_range = None
    if artifacts.per_tag is not None:
        finite = artifacts.per_tag[~np.isnan(artifacts.per_tag)]
        if finite.size:
            per_tag_range = (float(finite.min()), float(finite.max()))
    return {
        "slug": bundle.slug,
        "group": spec.group,
        "backend": type(bundle.backend).__name__,
        "framework": spec.loader.framework,
        "preprocessor": type(bundle.preprocessor).__name__,
        "preprocess_mode": preprocessor_recipe(bundle.preprocessor),
        "layout": {
            "layout": bundle.layout.layout,
            "channel_order": bundle.layout.channel_order,
            "scale": bundle.layout.scale,
            "mean": bundle.layout.mean,
            "std": bundle.layout.std,
        },
        "decoder": type(bundle.decoder).__name__,
        "tag_file": spec.tags.file,
        "n_classes": spec.n_classes,
        "n_tags": len(bundle.decoder.names),
        "output_kind": spec.output_kind,
        "rating_indices": dict(bundle.decoder.rating_indices),
        "threshold_kind": artifacts.kind,
        "threshold_source": artifacts.source,
        "threshold_details": {
            "operating_point": artifacts.operating_point,
            "profiles": dict(artifacts.profiles),
            "per_category": dict(artifacts.per_category),
            "per_tag_range": per_tag_range,
        },
        "embedding": None
        if embedding is None
        else {"class": type(embedding).__name__, "dim": int(embedding.dim)},
        "batching": {
            "supported": spec.batching.supported,
            "max_abs_diff": spec.batching.max_abs_diff_batch2_vs_single,
        },
    }


__all__ = [
    "PREPROCESSOR_RECIPES",
    "AdapterBundle",
    "build_adapter",
    "build_all",
    "describe_bundle",
    "preprocessor_recipe",
    "resolve_model_dir",
]
