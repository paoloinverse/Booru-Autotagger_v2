"""Shared fakes for the engine and worker tests (no weights, no heavy runtimes).

:class:`FakeFactory` is a ``bundle_factory`` for
:class:`~booru_dataset_tagger.core.engine.InferenceEngine` that builds
hand-made :class:`AdapterBundle` objects: a deterministic
:class:`FakeBackend`, a tiny vocabulary decoder (``BaseTagDecoder`` with a
``RecordingDecoder`` wrapper), a 4x4 preprocessor, an NCHW ``[0,255]`` layout
and an optional :class:`FakeEmbedding`.  Nothing here touches ``models/``,
torch or onnxruntime.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from booru_dataset_tagger.core import registry
from booru_dataset_tagger.core.adapters import AdapterBundle
from booru_dataset_tagger.core.decoders import BaseTagDecoder
from booru_dataset_tagger.core.devices import DeviceList, GpuInfo, ProbeResult
from booru_dataset_tagger.core.engine import InferenceEngine
from booru_dataset_tagger.core.layout import LayoutAdapter
from booru_dataset_tagger.core.thresholds import empty_artifacts

# ---------------------------------------------------------------------------
# fake device lists
# ---------------------------------------------------------------------------


def cpu_only_list(
    *,
    logical: int = 12,
    physical: int | None = 6,
    ram_total_mb: float = 96000.0,
    ram_available_mb: float = 70000.0,
    providers: tuple[str, ...] = ("CPUExecutionProvider",),
) -> DeviceList:
    return DeviceList.from_probe(
        ProbeResult(
            cpu_logical=logical,
            cpu_physical=physical,
            ram_total_mb=ram_total_mb,
            ram_available_mb=ram_available_mb,
            gpus=(),
            ort_providers=providers,
        )
    )


def two_cuda_list() -> DeviceList:
    return DeviceList.from_probe(
        ProbeResult(
            cpu_logical=12,
            cpu_physical=6,
            ram_total_mb=96000.0,
            ram_available_mb=70000.0,
            gpus=(
                GpuInfo(0, "RTX 4090", 24564.0, 20000.0, "cuda"),
                GpuInfo(1, "RTX 4090", 24564.0, 18000.0, "cuda"),
            ),
            ort_providers=(
                "CUDAExecutionProvider",
                "TensorrtExecutionProvider",
                "CPUExecutionProvider",
            ),
        )
    )


def amd_list(kind: str = "rocm") -> DeviceList:
    provider = "ROCMExecutionProvider" if kind == "rocm" else "DmlExecutionProvider"
    return DeviceList.from_probe(
        ProbeResult(
            cpu_logical=12,
            cpu_physical=6,
            ram_total_mb=96000.0,
            ram_available_mb=70000.0,
            gpus=(GpuInfo(0, "AMD Radeon RX 7900 XTX", 24576.0, 22000.0, kind),),
            ort_providers=(provider, "CPUExecutionProvider"),
        ),
        experimental_amd=True,
    )


# ---------------------------------------------------------------------------
# fake bundles
# ---------------------------------------------------------------------------


class ConcurrencyTracker:
    """Shared concurrency probe for the fake backends (max overlapping calls)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.starts = 0
        self.order: list[str] = []

    def enter(self, slug: str) -> None:
        with self._lock:
            self.active += 1
            self.starts += 1
            self.max_active = max(self.max_active, self.active)
            self.order.append(slug)

    def leave(self) -> None:
        with self._lock:
            self.active -= 1


class FakeBackend:
    """Deterministic backend: returns the model's fixed score row for each image."""

    def __init__(
        self,
        slug: str,
        values: list[float],
        *,
        output_kind: str = "probs",
        delay: float = 0.0,
        on_predict: Callable[[FakeBackend, np.ndarray], None] | None = None,
        tracker: ConcurrencyTracker | None = None,
        load_error: Exception | None = None,
        predict_error: Exception | None = None,
    ) -> None:
        self.slug = slug
        self.output_kind = output_kind
        self.values = np.asarray(values, dtype=np.float32)
        self.n_classes = int(self.values.shape[0])
        self.delay = float(delay)
        self.on_predict = on_predict
        self.tracker = tracker
        self.load_error = load_error
        self.predict_error = predict_error
        self.loaded = False
        self.closed = False
        self.load_calls: list[Path] = []
        self.calls: list[tuple[int, ...]] = []
        self.batches: list[np.ndarray] = []

    def load(self, local_dir: Path, spec: Any) -> None:
        self.load_calls.append(Path(local_dir))
        if self.load_error is not None:
            raise self.load_error
        self.loaded = True

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        if self.tracker is not None:
            self.tracker.enter(self.slug)
        try:
            self.calls.append(tuple(batch.shape))
            self.batches.append(np.asarray(batch).copy())
            if self.on_predict is not None:
                self.on_predict(self, batch)
            if self.delay:
                time.sleep(self.delay)
            if self.predict_error is not None:
                raise self.predict_error
            n = int(batch.shape[0])
            return np.repeat(self.values[None, :], n, axis=0).astype(np.float32)
        finally:
            if self.tracker is not None:
                self.tracker.leave()

    def close(self) -> None:
        self.closed = True
        self.loaded = False


class RecordingDecoder(BaseTagDecoder):
    """``BaseTagDecoder`` that records the ``apply_sigmoid`` policy it was given."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.apply_sigmoid_flags: list[bool] = []

    def decode(self, raw: np.ndarray, *, apply_sigmoid: bool) -> np.ndarray:
        self.apply_sigmoid_flags.append(bool(apply_sigmoid))
        return super().decode(raw, apply_sigmoid=apply_sigmoid)


class TinyPreprocessor:
    """A 4x4 RGB preprocessor (float32 HWC [0, 255])."""

    target_size = (4, 4)

    def __call__(self, image: Image.Image) -> np.ndarray:
        return np.asarray(image.convert("RGB").resize(self.target_size), dtype=np.float32)


class FakeEmbedding:
    """Deterministic embedding capability: a ``dim``-wide row of ones per image."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = int(dim)
        self.calls: list[tuple[int, ...]] = []
        self.closed = 0

    def extract(self, batch: np.ndarray) -> np.ndarray:
        self.calls.append(tuple(batch.shape))
        return np.ones((int(batch.shape[0]), self.dim), dtype=np.float32)

    def close(self) -> None:
        self.closed += 1


@dataclass
class FakeModel:
    """What the fake factory builds for one slug."""

    slug: str
    values: list[float]
    names: list[str] = field(default_factory=lambda: ["1girl", "solo", "cat"])
    categories: list[str] | None = None
    with_embedding: bool = False
    delay: float = 0.0
    on_predict: Callable[[FakeBackend, np.ndarray], None] | None = None
    tracker: ConcurrencyTracker | None = None
    load_error: Exception | None = None
    predict_error: Exception | None = None


@dataclass
class FactoryCall:
    slug: str
    local_dir: Path | None
    threads: int | None
    providers: Any
    device: str | None


class FakeFactory:
    """A ``bundle_factory`` that builds tiny fake bundles (never loads weights)."""

    def __init__(
        self,
        models: dict[str, FakeModel],
        *,
        factory_errors: dict[str, Exception] | None = None,
    ) -> None:
        self.models = models
        self.factory_errors = factory_errors or {}
        self.calls: list[FactoryCall] = []
        self.bundles: dict[str, AdapterBundle] = {}
        self.backends: dict[str, FakeBackend] = {}
        self.decoders: dict[str, RecordingDecoder] = {}
        self.embeddings: dict[str, FakeEmbedding] = {}

    def __call__(
        self,
        slug: str,
        local_dir: Path | None = None,
        *,
        threads: int | None = None,
        providers: Any = None,
        device: str | None = None,
    ) -> AdapterBundle:
        self.calls.append(
            FactoryCall(
                slug=slug,
                local_dir=Path(local_dir) if local_dir is not None else None,
                threads=threads,
                providers=providers,
                device=device,
            )
        )
        if slug in self.factory_errors:
            raise self.factory_errors[slug]
        model = self.models[slug]
        spec = registry.get(slug)
        backend = FakeBackend(
            slug,
            model.values,
            output_kind=spec.output_kind,
            delay=model.delay,
            on_predict=model.on_predict,
            tracker=model.tracker,
            load_error=model.load_error,
            predict_error=model.predict_error,
        )
        names = list(model.names)
        categories = list(model.categories) if model.categories else ["general"] * len(names)
        decoder = RecordingDecoder(
            slug=slug,
            names=names,
            categories=categories,
            rating_indices={},
            artifacts=empty_artifacts(slug),
        )
        embedding = (
            FakeEmbedding(dim=8) if model.with_embedding else None
        )
        bundle = AdapterBundle(
            slug=slug,
            spec=spec,
            backend=backend,
            preprocessor=TinyPreprocessor(),
            layout=LayoutAdapter(layout="NCHW", channel_order="RGB", scale="[0,255]"),
            decoder=decoder,
            embedding=embedding,
        )
        self.bundles[slug] = bundle
        self.backends[slug] = backend
        self.decoders[slug] = decoder
        if embedding is not None:
            self.embeddings[slug] = embedding
        return bundle


def make_image(path: Path, color: tuple[int, int, int] = (200, 30, 30)) -> Path:
    Image.new("RGB", (8, 8), color).save(path)
    return path


def build_engine(
    models: dict[str, FakeModel],
    *,
    device_list: DeviceList | None = None,
    **kwargs: Any,
) -> tuple[InferenceEngine, FakeFactory]:
    factory = FakeFactory(models)
    engine = InferenceEngine(
        device_list=device_list if device_list is not None else cpu_only_list(),
        bundle_factory=factory,
        **kwargs,
    )
    return engine, factory
