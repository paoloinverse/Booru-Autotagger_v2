"""Embedding capabilities (D-019): 13 of the 17 models expose embeddings.

The capability is a small object attached to the model's *backend* (built by
:mod:`core.adapters`, never loading weights):

* **timm** — 6 animetimm + ashen: ``forward_head(forward_features(x),
  pre_logits=True)`` on the loaded timm model (:class:`TimmEmbedding`);
* **ONNX embedding output** — the 3 animetimm models that ship ``model.onnx``
  (caformer-b36, eva02-large-448, swinv2-base-256; graph outputs ``embedding``,
  ``logits``, ``prediction``) when the ONNX session is the active backend
  (:class:`OnnxEmbedding`);
* **lazy WD v3 torch** — 5 WD v3: ``timm.create_model(config.architecture,
  pretrained=False, num_classes=n, **config.model_args)`` + ``model.safetensors``
  + ``strict=True``, loaded **only when embeddings are requested** and released
  afterwards (:class:`WdV3TorchEmbedding`);
* **pixai head hook** — forward hook on ``model.head`` input = MHAttnPool
  output, 1024-d (:class:`HeadHookEmbedding`);
* **none** — danbooru, cl-tagger, camie, cl-tagger-v2 (4 models): reported as
  *no embeddings*, not an error.

``extract(batch)`` returns ``[B, dim]`` ``float32``.  ``batch`` is the same
tensor the model's backend consumes (the layout adapter's output).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .model_specs import ModelSpec

EMBEDDING_OUTPUT_NAME = "embedding"


@runtime_checkable
class EmbeddingCapability(Protocol):
    """``dim`` + ``extract(batch) -> [B, dim] float32``."""

    dim: int

    def extract(self, batch: np.ndarray) -> np.ndarray:
        """Return the ``[B, dim]`` ``float32`` embeddings for *batch*."""


def _check_embedding(
    cap: Any, batch: np.ndarray, result: np.ndarray, what: str
) -> np.ndarray:
    array = np.ascontiguousarray(result, dtype=np.float32)
    n_batch = int(batch.shape[0]) if getattr(batch, "ndim", 0) >= 1 else 0
    if array.ndim != 2 or array.shape[0] != n_batch or array.shape[1] != int(cap.dim):
        raise ValueError(
            f"{what}: expected [{n_batch}, {int(cap.dim)}] embeddings, got {array.shape}"
        )
    return array


class TimmEmbedding:
    """timm ``forward_head(forward_features(x), pre_logits=True)`` (6 animetimm + ashen).

    Attached to the loaded ``TimmBackend``: the capability reads
    ``backend.model`` at extract time, so constructing it never loads weights.
    """

    def __init__(self, backend: Any, dim: int) -> None:
        self.backend = backend
        self.dim = int(dim)

    def extract(self, batch: np.ndarray) -> np.ndarray:
        model = getattr(self.backend, "model", None)
        if model is None:
            raise RuntimeError(
                f"{getattr(self.backend, 'slug', '<backend>')}: backend is not loaded"
            )
        import torch

        array = np.ascontiguousarray(batch, dtype=np.float32)
        with torch.inference_mode():
            features = model.forward_features(torch.from_numpy(array))
            pre = model.forward_head(features, pre_logits=True)
        result = pre.detach().to(torch.float32).cpu().numpy()
        return _check_embedding(self, array, result, f"{getattr(self.backend, 'slug', 'timm')} embedding")


class OnnxEmbedding:
    """The ONNX graph's ``embedding`` output (3 animetimm models with ``model.onnx``).

    Uses the active ``OnnxBackend`` session: the same input tensor as
    ``predict_batch`` (NCHW, RGB, [0,1], ImageNet/CLIP normalised).
    """

    def __init__(
        self, backend: Any, dim: int, output_name: str = EMBEDDING_OUTPUT_NAME
    ) -> None:
        self.backend = backend
        self.dim = int(dim)
        self.output_name = output_name

    def extract(self, batch: np.ndarray) -> np.ndarray:
        array = np.ascontiguousarray(batch, dtype=np.float32)
        result = self.backend.run_output(array, self.output_name)
        return _check_embedding(
            self, array, result, f"{getattr(self.backend, 'slug', 'onnx')} embedding"
        )


class WdV3TorchEmbedding:
    """WD v3 embeddings via the torch weights, loaded lazily (D-019).

    The ONNX session stays the inference path.  This capability creates the
    timm model from the repo's ``config.json`` (``architecture``,
    ``num_classes``, ``model_args``) + ``model.safetensors``
    (``load_state_dict(strict=True)``) **only when ``extract()`` is first
    called**; ``close()`` (or leaving a ``with`` block) releases it.

    ``extract(batch)`` takes the same batch the ONNX backend receives — NHWC,
    BGR, [0, 255] — and converts it to NCHW, ``/255``, ``(x - mean) / std``
    using the repo ``pretrained_cfg.mean/std`` (0.5/0.5 for WD v3).
    """

    def __init__(
        self,
        slug: str,
        local_dir: str | Path,
        spec: "ModelSpec",
        dim: int | None = None,
        *,
        threads: int | None = None,
    ) -> None:
        self.slug = slug
        self.local_dir = Path(local_dir)
        self.spec = spec
        self.dim = int(dim if dim is not None else spec.embeddings.dim)
        self.threads = int(threads) if threads else None
        self._model = None
        self._mean: tuple[float, ...] = (0.5, 0.5, 0.5)
        self._std: tuple[float, ...] = (0.5, 0.5, 0.5)

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the torch model (timm + safetensors, strict); idempotent."""
        if self._model is not None:
            return
        weights = self.local_dir / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"{self.slug}: torch weights not found: {weights}")
        config_path = self.local_dir / "config.json"
        config: dict[str, Any] = {}
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
        architecture = config.get("architecture")
        if not architecture:
            raise ValueError(f"{self.slug}: config.json has no architecture")
        n_classes = int(config.get("num_classes") or self.spec.n_classes)
        model_args = dict(config.get("model_args") or {})
        pretrained_cfg = config.get("pretrained_cfg") or {}
        mean = pretrained_cfg.get("mean") or [0.5, 0.5, 0.5]
        std = pretrained_cfg.get("std") or [0.5, 0.5, 0.5]

        import timm
        import torch
        from safetensors.torch import load_file

        if self.threads:
            torch.set_num_threads(self.threads)
        elif os.cpu_count():
            torch.set_num_threads(max(1, os.cpu_count() or 1))
        model = timm.create_model(
            architecture, pretrained=False, num_classes=n_classes, **model_args
        )
        model.load_state_dict(load_file(str(weights)), strict=True)
        model.eval()
        self._model = model
        self._mean = tuple(float(v) for v in mean)
        self._std = tuple(float(v) for v in std)

    def extract(self, batch: np.ndarray) -> np.ndarray:
        self.load()
        import torch

        array = np.asarray(batch, dtype=np.float32)
        if array.ndim != 4 or array.shape[-1] != 3:
            raise ValueError(
                f"{self.slug}: expected an NHWC batch [B, H, W, 3] (the ONNX layout), "
                f"got {array.shape}"
            )
        chw = np.moveaxis(array, -1, 1) / np.float32(255.0)
        mean = np.asarray(self._mean, dtype=np.float32).reshape(-1, 1, 1)
        std = np.asarray(self._std, dtype=np.float32).reshape(-1, 1, 1)
        x = np.ascontiguousarray((chw - mean) / std, dtype=np.float32)
        with torch.inference_mode():
            features = self._model.forward_features(torch.from_numpy(x))
            pre = self._model.forward_head(features, pre_logits=True)
        result = pre.detach().to(torch.float32).cpu().numpy()
        return _check_embedding(self, array, result, f"{self.slug} embedding")

    def close(self) -> None:
        self._model = None

    def __enter__(self) -> "WdV3TorchEmbedding":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001 - context manager
        self.close()


class HeadHookEmbedding:
    """pixai: forward hook on ``model.head`` input = MHAttnPool output (1024-d).

    The hook is installed lazily on the loaded ``TransformersTrustRemoteCode``
    model (``backend.model.head``), captures the head's input tensor during a
    normal forward pass, and is removed by ``close()``.  The recorded L2 norm
    on fixture 01 is 73.6176 — a cheap check of the hook.
    """

    def __init__(self, backend: Any, dim: int, head_name: str = "head") -> None:
        self.backend = backend
        self.dim = int(dim)
        self.head_name = head_name
        self._handle = None
        self._head_id: int | None = None
        self._captured: np.ndarray | None = None

    def _ensure_hook(self, model: Any) -> None:
        head = getattr(model, self.head_name, None)
        if head is None or not hasattr(head, "register_forward_hook"):
            raise RuntimeError(
                f"{getattr(self.backend, 'slug', 'pixai')}: model has no {self.head_name!r} "
                "module to hook"
            )
        if self._handle is not None and self._head_id == id(head):
            return
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

        def _hook(module, inputs, output):  # noqa: ARG001 - hook signature
            if inputs:
                self._captured = inputs[0].detach().float().cpu().numpy()

        self._handle = head.register_forward_hook(_hook)
        self._head_id = id(head)

    def extract(self, batch: np.ndarray) -> np.ndarray:
        model = getattr(self.backend, "model", None)
        if model is None:
            raise RuntimeError(
                f"{getattr(self.backend, 'slug', '<backend>')}: backend is not loaded"
            )
        self._ensure_hook(model)
        import torch

        array = np.ascontiguousarray(batch, dtype=np.float32)
        self._captured = None
        with torch.inference_mode():
            model(torch.from_numpy(array))
        captured = self._captured
        if captured is None:
            raise RuntimeError(
                f"{getattr(self.backend, 'slug', 'pixai')}: the head hook captured nothing"
            )
        return _check_embedding(self, array, captured, f"{getattr(self.backend, 'slug', 'pixai')} embedding")

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
        self._handle = None
        self._head_id = None
        self._captured = None


def has_onnx_alt(spec: "ModelSpec") -> bool:
    """Whether the card lists an alternate ``model.onnx`` with an embedding output.

    True for the 3 animetimm models that ship ``model.onnx`` next to
    ``model.safetensors`` (their graph outputs ``embedding``/``logits``/
    ``prediction``).  The WD v3 ``model.onnx`` is the primary inference graph
    and outputs logits only, so it is not an embedding-capable alt.
    """
    if spec.loader.framework != "timm":
        return False
    weights = spec.files.get("weights") if spec.files else None
    if not weights:
        return False
    return any(str(name).lower().endswith(".onnx") for name in weights)


def build_embedding(
    spec: "ModelSpec",
    backend: Any,
    local_dir: str | Path | None = None,
    *,
    threads: int | None = None,
) -> EmbeddingCapability | None:
    """Build the embedding capability for *spec* attached to *backend*.

    Returns ``None`` for the 4 ONNX-only Group B models (danbooru, cl-tagger,
    camie, cl-tagger-v2) — *no embeddings*, not an error.  Nothing is loaded:
    the capabilities resolve the model/session at ``extract()`` time (and the
    WD v3 torch model is only created on the first ``extract()``).
    """
    if not spec.embeddings.available:
        return None
    dim = int(spec.embeddings.dim)
    framework = spec.loader.framework
    if framework == "timm":
        from .backends.onnx_backend import OnnxBackend

        if isinstance(backend, OnnxBackend) and has_onnx_alt(spec):
            return OnnxEmbedding(backend, dim)
        return TimmEmbedding(backend, dim)
    if framework == "onnxruntime":
        if local_dir is None:
            raise ValueError(f"{spec.slug}: WD v3 embeddings need the model directory")
        return WdV3TorchEmbedding(spec.slug, local_dir, spec, dim=dim, threads=threads)
    if framework == "transformers":
        return HeadHookEmbedding(backend, dim)
    raise ValueError(f"{spec.slug}: no embedding path for framework {framework!r}")


__all__ = [
    "EMBEDDING_OUTPUT_NAME",
    "EmbeddingCapability",
    "HeadHookEmbedding",
    "OnnxEmbedding",
    "TimmEmbedding",
    "WdV3TorchEmbedding",
    "build_embedding",
    "has_onnx_alt",
]
