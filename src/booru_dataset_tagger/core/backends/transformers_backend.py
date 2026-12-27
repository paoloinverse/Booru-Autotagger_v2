"""transformers ``trust_remote_code`` backend (pixai-tagger-v1, the only group C model).

The repo ships ``tagger_pipeline.py`` (``ViTDetCls`` + ``RescalePadProcessor``
+ ``TaggerPipeline``) and points at it through ``config.json`` ``auto_map``.
``AutoModel.from_pretrained(local_dir, trust_remote_code=True,
local_files_only=True)`` loads the code from the local directory — no network.
The repo's ``AutoImageProcessor`` is loaded as well so the local
``preprocessor_config.json`` is proven to resolve; inference itself uses this
package's PIL+numpy preprocessor, whose pixels match the processor (see
``tests/test_preprocess.py``).

The model returns raw logits ``[B, 30877]``; the sigmoid is applied by the
decoder (``output_kind == "logits"``).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..model_specs import ModelSpec
from .common import weights_path


def default_threads() -> int:
    return max(1, os.cpu_count() or 1)


class TransformersTrustRemoteCodeBackend:
    """``AutoModel`` with ``trust_remote_code=True`` from a local directory."""

    def __init__(
        self,
        slug: str,
        output_kind: str,
        n_classes: int,
        *,
        threads: int | None = None,
        device: str = "cpu",
    ) -> None:
        self.slug = slug
        self.output_kind = output_kind
        self.n_classes = int(n_classes)
        self.threads = int(threads) if threads else default_threads()
        self.device = str(device) if device else "cpu"
        self._model = None
        self._processor = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def model(self):
        """The loaded ``AutoModel`` (``None`` before ``load()``)."""
        return self._model

    def load(self, local_dir: Path, spec: ModelSpec) -> None:
        directory = Path(local_dir)
        if not directory.is_dir():
            raise FileNotFoundError(f"{self.slug}: model directory not found: {directory}")
        weights = weights_path(spec, directory)
        if not weights.is_file():
            raise FileNotFoundError(f"{self.slug}: weights not found: {weights}")

        import torch
        from transformers import AutoImageProcessor, AutoModel

        torch.set_num_threads(self.threads)
        model = AutoModel.from_pretrained(
            str(directory), trust_remote_code=True, local_files_only=True
        )
        model.eval()
        model = model.to(self.device)
        processor = AutoImageProcessor.from_pretrained(
            str(directory), trust_remote_code=True, local_files_only=True
        )
        self._model = model
        self._processor = processor

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError(f"{self.slug}: predict_batch() called before load()")
        import torch

        array = np.ascontiguousarray(batch, dtype=np.float32)
        if array.ndim < 2:
            raise ValueError(f"{self.slug}: expected a batched tensor, got shape {array.shape}")
        with torch.inference_mode():
            logits = self._model(torch.from_numpy(array).to(self.device))
        result = np.ascontiguousarray(logits.detach().to(torch.float32).cpu().numpy(), dtype=np.float32)
        if result.ndim != 2 or result.shape[0] != array.shape[0] or result.shape[1] != self.n_classes:
            raise ValueError(
                f"{self.slug}: expected [{array.shape[0]}, {self.n_classes}], got {result.shape}"
            )
        return result

    def close(self) -> None:
        self._model = None
        self._processor = None


# The short name used in DESIGN.md §1.
TransformersBackend = TransformersTrustRemoteCodeBackend

__all__ = [
    "TransformersBackend",
    "TransformersTrustRemoteCodeBackend",
    "default_threads",
]
