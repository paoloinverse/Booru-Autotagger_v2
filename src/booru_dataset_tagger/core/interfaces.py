"""The abstraction-layer interfaces: ``TaggerBackend``, ``Preprocessor``, ``LayoutAdapter``.

The dense-score pipeline of SPEC §1.2 is five small swappable parts; this
module holds the three interfaces that the image → tensor half needs (the
decoder and embedding interfaces arrive with subplan 06):

* :class:`TaggerBackend` — loads one model from its local directory and turns a
  batch tensor into ``[B, n_classes]`` ``float32``.  ``output_kind`` is
  mandatory: WD v3 ONNX and danbooru ``model_prob.onnx`` already include the
  sigmoid (``probs``); the other models emit raw ``logits``.
* :class:`Preprocessor` — image → raw ``float32`` HWC tensor in ``[0, 255]``.
  Model-specific, never a global default (SPEC §1.2 *Preprocessing and layout*).
* :class:`LayoutAdapter` — channel order, scale, mean/std and the NCHW/NHWC
  transpose (defined in :mod:`booru_dataset_tagger.core.layout` and re-exported
  here so the three interfaces live under one import).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

import numpy as np
from PIL import Image

from .layout import LayoutAdapter

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .model_specs import ModelSpec

OutputKind = Literal["logits", "probs"]


@runtime_checkable
class TaggerBackend(Protocol):
    """Loads one tagger model and returns dense scores for a batch.

    Implementations set ``slug``, ``output_kind`` and ``n_classes`` at
    construction time; :meth:`load` reads the weights from ``local_dir`` (the
    directory ``download_models.py`` filled) using the spec card;
    :meth:`predict_batch` accepts the already-laid-out tensor (NCHW or NHWC
    ``float32``) and returns ``[B, n_classes]`` ``float32``.
    """

    slug: str
    output_kind: OutputKind
    n_classes: int

    def load(self, local_dir: Path, spec: "ModelSpec") -> None:
        """Load the model weights from *local_dir* according to *spec*."""

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        """Return ``[B, n_classes]`` ``float32`` scores (logits or probs per ``output_kind``)."""

    def close(self) -> None:
        """Release the model and its memory."""


@runtime_checkable
class Preprocessor(Protocol):
    """Turns a PIL image into the raw ``float32`` HWC tensor the layout adapter expects."""

    target_size: tuple[int, int]

    def __call__(self, image: Image.Image) -> np.ndarray:
        """Return a ``float32`` ``(H, W, 3)`` array in raw ``[0, 255]`` pixel units."""


__all__ = [
    "LayoutAdapter",
    "OutputKind",
    "Preprocessor",
    "TaggerBackend",
]
