"""Tests for the abstraction-layer interfaces (``core/interfaces.py``)."""

from __future__ import annotations

import dataclasses
import inspect
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from booru_dataset_tagger.core import interfaces
from booru_dataset_tagger.core.interfaces import LayoutAdapter, Preprocessor, TaggerBackend
from booru_dataset_tagger.core.layout import LayoutAdapter as LayoutAdapterFromLayout


class FakeBackend:
    """Minimal in-memory backend implementing the protocol."""

    def __init__(self, slug: str = "fake", output_kind: str = "logits", n_classes: int = 4) -> None:
        self.slug = slug
        self.output_kind = output_kind
        self.n_classes = n_classes
        self.loaded = False
        self.closed = False

    def load(self, local_dir: Path, spec) -> None:
        self.loaded = True

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        assert batch.ndim == 4
        return np.full((batch.shape[0], self.n_classes), 0.25, dtype=np.float32)

    def close(self) -> None:
        self.closed = True


class FakePreprocessor:
    target_size = (2, 2)

    def __call__(self, image: Image.Image) -> np.ndarray:
        return np.zeros((2, 2, 3), dtype=np.float32)


def test_fake_backend_satisfies_the_protocol() -> None:
    backend = FakeBackend()
    assert isinstance(backend, TaggerBackend)
    assert backend.slug == "fake"
    assert backend.output_kind == "logits"
    assert backend.n_classes == 4


def test_backend_protocol_requires_every_member() -> None:
    class MissingPredict:
        slug = "x"
        output_kind = "logits"
        n_classes = 1

        def load(self, local_dir, spec): ...

        def close(self): ...

    class MissingOutputKind:
        slug = "x"
        n_classes = 1

        def load(self, local_dir, spec): ...

        def predict_batch(self, batch): ...

        def close(self): ...

    class MissingLoad:
        slug = "x"
        output_kind = "logits"
        n_classes = 1

        def predict_batch(self, batch): ...

        def close(self): ...

    assert not isinstance(MissingPredict(), TaggerBackend)
    assert not isinstance(MissingOutputKind(), TaggerBackend)
    assert not isinstance(MissingLoad(), TaggerBackend)
    assert not isinstance(object(), TaggerBackend)


def test_backend_protocol_signatures() -> None:
    assert list(inspect.signature(TaggerBackend.load).parameters) == ["self", "local_dir", "spec"]
    assert list(inspect.signature(TaggerBackend.predict_batch).parameters) == ["self", "batch"]
    assert list(inspect.signature(TaggerBackend.close).parameters) == ["self"]


def test_preprocessor_protocol() -> None:
    pre = FakePreprocessor()
    assert isinstance(pre, Preprocessor)
    assert pre.target_size == (2, 2)
    result = pre(Image.new("RGB", (4, 4)))
    assert result.shape == (2, 2, 3)
    assert result.dtype == np.float32

    class NoCall:
        target_size = (1, 1)

    class NoTargetSize:
        def __call__(self, image):
            return np.zeros((1, 1, 3), dtype=np.float32)

    assert not isinstance(NoCall(), Preprocessor)
    assert not isinstance(NoTargetSize(), Preprocessor)


def test_layout_adapter_exposes_the_five_fields_and_apply() -> None:
    names = [field.name for field in dataclasses.fields(LayoutAdapter)]
    assert names == ["layout", "channel_order", "scale", "mean", "std"]
    adapter = LayoutAdapter(layout="NCHW", channel_order="RGB", scale="[0,1]")
    assert callable(adapter.apply)
    assert adapter.mean is None and adapter.std is None


def test_layout_adapter_is_reexported_from_interfaces() -> None:
    assert LayoutAdapter is LayoutAdapterFromLayout
    assert set(interfaces.__all__) == {"LayoutAdapter", "OutputKind", "Preprocessor", "TaggerBackend"}
    for name in interfaces.__all__:
        assert hasattr(interfaces, name)


def test_fake_pipeline_contract_preprocessor_layout_backend() -> None:
    """preprocessor -> layout -> backend yields [B, n_classes] float32."""
    pre = FakePreprocessor()
    layout = LayoutAdapter(layout="NCHW", channel_order="RGB", scale="[0,255]")
    backend = FakeBackend(n_classes=5)

    raw = pre(Image.new("RGB", (4, 4)))
    assert raw.dtype == np.float32 and raw.shape == (2, 2, 3)
    tensor = layout.apply(raw)
    assert tensor.shape == (3, 2, 2) and tensor.dtype == np.float32
    batch = tensor[None, ...]

    backend.load(Path("."), spec=None)
    assert backend.loaded
    scores = backend.predict_batch(batch)
    assert scores.shape == (1, 5) and scores.dtype == np.float32

    backend.close()
    assert backend.closed


@pytest.mark.parametrize("output_kind", ["logits", "probs"])
def test_output_kind_values_are_accepted(output_kind: str) -> None:
    backend = FakeBackend(output_kind=output_kind)
    assert isinstance(backend, TaggerBackend)
    assert backend.output_kind == output_kind
