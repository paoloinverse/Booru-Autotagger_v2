"""timm backend (6 animetimm models, ashen canary).

``timm.create_model(arch, pretrained=False, num_classes=n, **model_args)`` +
``safetensors.torch.load_file`` + ``load_state_dict(strict=True)``, exactly as
measured; no network.  ``model_args`` come from the repo's ``config.json``
(``drop_path_rate``, ``img_size``, ``act_layer`` …).  ``predict_batch`` runs
under ``torch.inference_mode()``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from ..model_specs import ModelSpec
from .common import weights_path


def default_threads() -> int:
    return max(1, os.cpu_count() or 1)


class TimmBackend:
    """timm model + safetensors weights (strict state-dict load)."""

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

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def model(self):
        """The loaded timm model (``None`` before ``load()``)."""
        return self._model

    def load(self, local_dir: Path, spec: ModelSpec) -> None:
        directory = Path(local_dir)
        weights = weights_path(spec, directory)
        if not weights.is_file():
            raise FileNotFoundError(f"{self.slug}: weights not found: {weights}")

        import timm
        import torch
        from safetensors.torch import load_file

        model_args: dict = {}
        config_path = directory / "config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            model_args = dict(config.get("model_args") or {})

        torch.set_num_threads(self.threads)
        model = timm.create_model(
            spec.loader.arch,
            pretrained=False,
            num_classes=self.n_classes,
            **model_args,
        )
        state = load_file(str(weights))
        model.load_state_dict(state, strict=True)
        model.eval()
        model = model.to(self.device)
        self._model = model

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError(f"{self.slug}: predict_batch() called before load()")
        import torch

        array = np.ascontiguousarray(batch, dtype=np.float32)
        if array.ndim < 2:
            raise ValueError(f"{self.slug}: expected a batched tensor, got shape {array.shape}")
        with torch.inference_mode():
            output = self._model(torch.from_numpy(array).to(self.device))
        result = np.ascontiguousarray(output.detach().to(torch.float32).cpu().numpy(), dtype=np.float32)
        if result.ndim != 2 or result.shape[0] != array.shape[0] or result.shape[1] != self.n_classes:
            raise ValueError(
                f"{self.slug}: expected [{array.shape[0]}, {self.n_classes}], got {result.shape}"
            )
        return result

    def close(self) -> None:
        self._model = None


__all__ = ["TimmBackend", "default_threads"]
