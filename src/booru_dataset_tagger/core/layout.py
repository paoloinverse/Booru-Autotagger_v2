"""Layout adapter: channel order, scale, mean/std and the NCHW/NHWC transpose.

The preprocessor turns an image into a raw ``float32`` HWC array in ``[0, 255]``
(the pixels as PIL sees them).  The layout adapter then applies the four
model-specific layout parameters measured in the spec cards — channel order
(RGB/BGR), scale (``[0,255]`` / ``[0,1]`` / ``[-1,1]``), per-channel mean/std
and memory layout (NCHW or NHWC) — so the array is exactly what the graph
expects.

Layout is independent of the resize recipe and of the channel order: only the
5 WD v3 models are NHWC (``[B, 448, 448, 3]``); the other 12 are NCHW.  All
values come from ``spec.preprocess`` and ``spec.input_layout``; nothing is
inferred from a graph's input shape (SPEC §1.2, Appendix A).

Normalisation semantics (from the cards' own notes):

* ``mean``/``std`` present -> ``(x / 255 - mean) / std``.  The card's ``scale``
  then names the resulting range: ``[0,1]`` (no mean/std), ``[-1,1]`` with
  mean = std = 0.5, or ImageNet/CLIP statistics.
* no ``mean``/``std`` -> the ``scale`` is applied directly: ``[0,255]`` keeps
  the raw pixels (WD v3), ``[0,1]`` divides by 255, ``[-1,1]`` maps 0..255 to
  -1..1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .model_specs import ModelSpec

LAYOUTS = ("NCHW", "NHWC")
CHANNEL_ORDERS = ("RGB", "BGR")
SCALES = ("[0,255]", "[0,1]", "[-1,1]")

Layout = Literal["NCHW", "NHWC"]
ChannelOrder = Literal["RGB", "BGR"]
Scale = Literal["[0,255]", "[0,1]", "[-1,1]"]


def _as_stats(values: tuple[float, ...] | None, name: str) -> tuple[float, ...] | None:
    """Normalise a mean/std field: empty -> None, validate the length."""
    if values is None:
        return None
    items = tuple(float(value) for value in values)
    if not items:
        return None
    if len(items) not in (1, 3):
        raise ValueError(f"{name} must have 1 or 3 values, got {len(items)}")
    return items


@dataclass(frozen=True)
class LayoutAdapter:
    """Turn a raw HWC ``[0, 255]`` image array into the model's input tensor."""

    layout: Layout
    channel_order: ChannelOrder
    scale: Scale
    mean: tuple[float, ...] | None = None
    std: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, got {self.layout!r}")
        if self.channel_order not in CHANNEL_ORDERS:
            raise ValueError(
                f"channel_order must be one of {CHANNEL_ORDERS}, got {self.channel_order!r}"
            )
        if self.scale not in SCALES:
            raise ValueError(f"scale must be one of {SCALES}, got {self.scale!r}")
        mean = _as_stats(self.mean, "mean")
        std = _as_stats(self.std, "std")
        if (mean is None) != (std is None):
            raise ValueError("mean and std must be given together (or both empty)")
        if mean is not None and std is not None and len(mean) != len(std):
            raise ValueError(f"mean has {len(mean)} values but std has {len(std)}")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "std", std)

    # ------------------------------------------------------------------ build
    @classmethod
    def from_spec(cls, spec: "ModelSpec") -> "LayoutAdapter":
        """Build the adapter from the spec card (``preprocess`` + ``input_layout``)."""
        preprocess = spec.preprocess
        return cls(
            layout=spec.input_layout,
            channel_order=preprocess.channel_order,  # type: ignore[arg-type]
            scale=preprocess.scale,  # type: ignore[arg-type]
            mean=tuple(preprocess.mean) or None,
            std=tuple(preprocess.std) or None,
        )

    # ------------------------------------------------------------------ apply
    def apply(self, tensor: np.ndarray) -> np.ndarray:
        """Apply channel order, scale, mean/std and the memory layout.

        *tensor* is a float HWC array ``(H, W, 3)`` or a batch ``(B, H, W, 3)``
        in raw pixel units ``[0, 255]``.  Returns a C-contiguous ``float32``
        array shaped ``(3, H, W)`` / ``(B, 3, H, W)`` for NCHW or
        ``(H, W, 3)`` / ``(B, H, W, 3)`` for NHWC.
        """
        array = np.asarray(tensor, dtype=np.float32)
        if array.ndim not in (3, 4):
            raise ValueError(
                f"expected an HWC image (H, W, 3) or a batch (B, H, W, 3), got shape {array.shape}"
            )
        if array.shape[-1] != 3:
            raise ValueError(f"expected 3 channels on the last axis, got shape {array.shape}")

        if self.channel_order == "BGR":
            array = array[..., ::-1]

        if self.mean is not None and self.std is not None:
            array = array / np.float32(255.0)
            mean = np.asarray(self.mean, dtype=np.float32)
            std = np.asarray(self.std, dtype=np.float32)
            array = (array - mean) / std
        elif self.scale == "[0,1]":
            array = array / np.float32(255.0)
        elif self.scale == "[-1,1]":
            array = array / np.float32(127.5) - np.float32(1.0)
        # scale "[0,255]" without mean/std keeps the raw pixel values.

        if self.layout == "NCHW":
            if array.ndim == 3:
                array = np.moveaxis(array, -1, 0)
            else:
                array = np.moveaxis(array, -1, 1)

        return np.ascontiguousarray(array, dtype=np.float32)


__all__ = [
    "CHANNEL_ORDERS",
    "LAYOUTS",
    "SCALES",
    "LayoutAdapter",
]
