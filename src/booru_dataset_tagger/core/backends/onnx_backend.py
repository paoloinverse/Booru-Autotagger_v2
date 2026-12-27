"""ONNX Runtime backend (WD v3 ×5, danbooru, cl-tagger, camie, cl-tagger-v2).

The session is created from ``<local_dir>/<weights_file>`` — never from a copy
of the graph alone — so ONNX external data (cl-tagger-v2's
``v2_01a/model.onnx.data``, 2.21 GB) resolves relative to the graph's own
directory.  The provider list defaults to the CPU provider; the device layer
(subplan 08) supplies the ordered list.

``predict_batch`` returns the main output as ``[B, n_classes]`` ``float32``.
The main output is chosen from the spec card: camie's main output is
``refined_predictions`` (``outputs[1]``), not the first graph output.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..model_specs import ModelSpec
from .common import weights_path

DEFAULT_PROVIDERS = ("CPUExecutionProvider",)


def default_threads() -> int:
    """The CPU thread count used when the caller does not pass one."""
    return max(1, os.cpu_count() or 1)


class OnnxBackend:
    """``ort.InferenceSession`` over one model's ONNX graph."""

    def __init__(
        self,
        slug: str,
        output_kind: str,
        n_classes: int,
        *,
        providers: Sequence[str | tuple[str, Mapping[str, Any]]] | None = None,
        threads: int | None = None,
    ) -> None:
        self.slug = slug
        self.output_kind = output_kind
        self.n_classes = int(n_classes)
        self.providers = list(providers) if providers else list(DEFAULT_PROVIDERS)
        self.threads = int(threads) if threads else default_threads()
        self._session = None
        self._input_name: str | None = None
        self._output_name: str | None = None

    # ------------------------------------------------------------------ state
    @property
    def loaded(self) -> bool:
        return self._session is not None

    @property
    def session(self):
        """The loaded ``ort.InferenceSession`` (``None`` before ``load()``)."""
        return self._session

    @property
    def input_name(self) -> str | None:
        """The graph input name chosen at ``load()`` time."""
        return self._input_name

    def output_names(self) -> tuple[str, ...]:
        """Names of the loaded graph's outputs."""
        if self._session is None:
            raise RuntimeError(f"{self.slug}: output_names() called before load()")
        return tuple(item.name for item in self._session.get_outputs())

    def run_output(self, batch: np.ndarray, output_name: str) -> np.ndarray:
        """Run the graph and return one named output as ``float32``.

        Used by the embedding capability for the animetimm ONNX alt graphs,
        whose ``embedding`` output sits next to ``logits``/``prediction``.
        """
        if self._session is None:
            raise RuntimeError(f"{self.slug}: run_output() called before load()")
        array = np.ascontiguousarray(batch, dtype=np.float32)
        if array.ndim < 2:
            raise ValueError(f"{self.slug}: expected a batched tensor, got shape {array.shape}")
        outputs = self._session.run([output_name], {self._input_name: array})
        return np.ascontiguousarray(outputs[0], dtype=np.float32)

    # ------------------------------------------------------------------- load
    def load(self, local_dir: Path, spec: ModelSpec) -> None:
        weights = weights_path(spec, local_dir)
        if not weights.is_file():
            raise FileNotFoundError(f"{self.slug}: ONNX weights not found: {weights}")

        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        session = ort.InferenceSession(str(weights), sess_options=options, providers=self.providers)
        self._session = session
        self._input_name = self._pick_input(session, spec)
        self._output_name = self._pick_output(session, spec)

    @staticmethod
    def _pick_input(session, spec: ModelSpec) -> str:
        names = [item.name for item in session.get_inputs()]
        if spec.input_name and spec.input_name in names:
            return spec.input_name
        return names[0]

    @staticmethod
    def _pick_output(session, spec: ModelSpec) -> str:
        names = [item.name for item in session.get_outputs()]
        if spec.main_output:
            candidate = spec.main_output.split()[0].strip()
            if candidate in names:
                return candidate
        for name in spec.output_names:
            if name in names:
                return name
        return names[0]

    # ---------------------------------------------------------------- predict
    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        if self._session is None:
            raise RuntimeError(f"{self.slug}: predict_batch() called before load()")
        array = np.ascontiguousarray(batch, dtype=np.float32)
        if array.ndim < 2:
            raise ValueError(f"{self.slug}: expected a batched tensor, got shape {array.shape}")

        outputs = self._session.run([self._output_name], {self._input_name: array})
        result = np.ascontiguousarray(outputs[0], dtype=np.float32)
        if result.ndim != 2 or result.shape[0] != array.shape[0] or result.shape[1] != self.n_classes:
            raise ValueError(
                f"{self.slug}: expected [{array.shape[0]}, {self.n_classes}] from "
                f"{self._output_name!r}, got {result.shape}"
            )
        return result

    def close(self) -> None:
        self._session = None
        self._input_name = None
        self._output_name = None


__all__ = ["OnnxBackend", "default_threads"]
