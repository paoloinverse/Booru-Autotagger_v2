"""Backend factory: ``spec.loader.framework`` → backend class.

The three frameworks of the 17 spec cards map to the three backend classes:
``onnxruntime`` (9 models), ``timm`` (7 models: 6 animetimm + ashen) and
``transformers`` (pixai).  The heavy runtimes (onnxruntime, torch, timm,
transformers) are imported lazily inside each backend's ``load()``, so
importing this factory is cheap and the default test-suite never loads a
runtime.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Union

from .. import registry
from ..interfaces import TaggerBackend
from ..model_specs import ModelSpec
from .onnx_backend import OnnxBackend
from .timm_backend import TimmBackend
from .transformers_backend import TransformersTrustRemoteCodeBackend

BACKEND_CLASSES: dict[str, type] = {
    "onnxruntime": OnnxBackend,
    "timm": TimmBackend,
    "transformers": TransformersTrustRemoteCodeBackend,
}

SlugOrSpec = Union[str, ModelSpec]


def backend_class_for(framework: str) -> type:
    """Return the backend class for a ``loader.framework`` value."""
    try:
        return BACKEND_CLASSES[framework]
    except KeyError:
        raise ValueError(
            f"no backend for loader.framework={framework!r} (known: {sorted(BACKEND_CLASSES)})"
        ) from None


def framework_for(spec: ModelSpec) -> str:
    """Return the ``loader.framework`` of a spec card."""
    return spec.loader.framework


def create_backend(
    slug_or_spec: SlugOrSpec,
    *,
    threads: int | None = None,
    providers: Sequence[str | tuple[str, Mapping[str, Any]]] | None = None,
    device: str | None = None,
) -> TaggerBackend:
    """Build (but do not load) the backend for a slug or a :class:`ModelSpec`.

    ``providers`` is the ONNX Runtime provider list (from
    ``core.devices.build_ort_providers``); ``device`` is the torch device
    string (``"cpu"`` by default, e.g. ``"cuda:0"``) for the timm and
    transformers backends.  ONNX placement goes through ``providers``.
    """
    if isinstance(slug_or_spec, ModelSpec):
        spec = slug_or_spec
    else:
        spec = registry.get(str(slug_or_spec))
    backend_class = backend_class_for(spec.loader.framework)
    if backend_class is OnnxBackend:
        return OnnxBackend(
            spec.slug,
            spec.output_kind,
            spec.n_classes,
            providers=providers,
            threads=threads,
        )
    return backend_class(
        spec.slug,
        spec.output_kind,
        spec.n_classes,
        threads=threads,
        device=device or "cpu",
    )


__all__ = [
    "BACKEND_CLASSES",
    "backend_class_for",
    "create_backend",
    "framework_for",
]
