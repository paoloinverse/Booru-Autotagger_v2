"""Shared helpers for the backend classes."""

from __future__ import annotations

from pathlib import Path

from ..model_specs import ModelSpec


def weights_relative_path(spec: ModelSpec) -> str:
    """Return the weights file path relative to the model directory.

    ``spec.loader.weights_file`` is the card's weights file name.  For
    cl-tagger-v2 the card appends the external-data note
    (``v2_01a/model.onnx (+ model.onnx.data)``), so only the path before the
    `` (`` note is used; the ``.data`` file sits next to the graph and is
    resolved by onnxruntime itself.
    """
    return spec.loader.weights_file.strip().split(" (", 1)[0].strip()


def weights_path(spec: ModelSpec, local_dir: str | Path) -> Path:
    """Absolute path of the model's weights file inside *local_dir*."""
    return Path(local_dir) / weights_relative_path(spec)


__all__ = ["weights_path", "weights_relative_path"]
