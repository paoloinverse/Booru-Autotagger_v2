"""Backend tests: the fake-backend contract plus opt-in weight-loading tests.

The weight-loading tests (``@pytest.mark.weights``) are skipped unless
``BDT_WEIGHT_TESTS=1`` is set *and* the model's directory is ready in the
model store; the default ``pytest`` run never loads weights.
"""

from __future__ import annotations

import importlib.util
import math
import sys
import types
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from booru_dataset_tagger import paths
from booru_dataset_tagger.core import registry
from booru_dataset_tagger.core.backends import (
    OnnxBackend,
    TimmBackend,
    TransformersTrustRemoteCodeBackend,
    weights_path,
    weights_relative_path,
)
from booru_dataset_tagger.core.interfaces import TaggerBackend
from booru_dataset_tagger.core.layout import LayoutAdapter
from booru_dataset_tagger.core.model_store import ModelStatus, ModelStore
from booru_dataset_tagger.core.preprocess import build_preprocessor, load_image

FIXTURE = (
    paths.workspace_root()
    / "booru_taggers_abstraction_layer_handoff"
    / "fixtures"
    / "images"
    / "01_portrait.png"
)


class FakeBackend:
    """Deterministic in-memory backend used for the contract tests."""

    def __init__(self, slug: str = "fake", output_kind: str = "logits", n_classes: int = 6) -> None:
        self.slug = slug
        self.output_kind = output_kind
        self.n_classes = n_classes
        self.loaded = False

    def load(self, local_dir: Path, spec) -> None:
        self.loaded = True

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        assert batch.dtype == np.float32
        means = batch.reshape(batch.shape[0], -1).mean(axis=1)
        return np.repeat(means[:, None], self.n_classes, axis=1).astype(np.float32)

    def close(self) -> None:
        self.loaded = False


def test_fake_backend_predict_batch_returns_b_n_classes_float32() -> None:
    backend = FakeBackend(n_classes=6)
    assert isinstance(backend, TaggerBackend)
    backend.load(Path("."), None)
    batch = np.ones((3, 3, 4, 4), dtype=np.float32)
    scores = backend.predict_batch(batch)
    assert scores.shape == (3, 6)
    assert scores.dtype == np.float32
    assert np.allclose(scores, 1.0)


@pytest.mark.parametrize(
    "backend_class", [OnnxBackend, TimmBackend, TransformersTrustRemoteCodeBackend]
)
def test_predict_before_load_raises(backend_class) -> None:
    backend = backend_class("slug", "logits", 3)
    assert backend.slug == "slug"
    assert backend.output_kind == "logits"
    assert backend.n_classes == 3
    assert not backend.loaded
    with pytest.raises(RuntimeError, match="before load"):
        backend.predict_batch(np.zeros((1, 3, 8, 8), dtype=np.float32))
    backend.close()


def test_backends_report_missing_weights(tmp_path: Path) -> None:
    spec = registry.get("wd-vit-v3")
    onnx = OnnxBackend(spec.slug, spec.output_kind, spec.n_classes)
    with pytest.raises(FileNotFoundError):
        onnx.load(tmp_path, spec)

    timm_spec = registry.get("animetimm-caformer-b36")
    timm = TimmBackend(timm_spec.slug, timm_spec.output_kind, timm_spec.n_classes)
    with pytest.raises(FileNotFoundError):
        timm.load(tmp_path, timm_spec)

    pixai_spec = registry.get("pixai-tagger-v1")
    transformers = TransformersTrustRemoteCodeBackend(
        pixai_spec.slug, pixai_spec.output_kind, pixai_spec.n_classes
    )
    with pytest.raises(FileNotFoundError):
        transformers.load(tmp_path / "missing", pixai_spec)


def test_weights_path_strips_the_cl_tagger_v2_card_note() -> None:
    spec = registry.get("cl-tagger-v2")
    assert spec.loader.weights_file == "v2_01a/model.onnx (+ model.onnx.data)"
    assert weights_relative_path(spec) == "v2_01a/model.onnx"
    assert weights_path(spec, "/models/cl-tagger-v2") == Path("/models/cl-tagger-v2/v2_01a/model.onnx")
    for slug in registry.all_slugs():
        if slug == "cl-tagger-v2":
            continue
        card = registry.get(slug)
        assert weights_relative_path(card) == card.loader.weights_file


def test_torch_backends_default_to_cpu_and_accept_a_device_string() -> None:
    for cls in (TimmBackend, TransformersTrustRemoteCodeBackend):
        assert cls("slug", "logits", 3).device == "cpu"
        assert cls("slug", "logits", 3, device="cuda:0").device == "cuda:0"
        assert cls("slug", "logits", 3, device="").device == "cpu"
    assert not hasattr(OnnxBackend("slug", "logits", 3), "device")


class _FakeTorchTensor:
    def __init__(self, array, device: str = "cpu") -> None:
        self.array = np.asarray(array, dtype=np.float32)
        self.device = device

    def to(self, target):
        if isinstance(target, str):
            return _FakeTorchTensor(self.array, device=target)
        return self  # dtype conversion sentinel (torch.float32)

    def detach(self):
        return self

    def cpu(self):
        return _FakeTorchTensor(self.array, device="cpu")

    def numpy(self):
        return self.array


class _FakeTorchModel:
    def __init__(self, n_classes: int = 3) -> None:
        self.n_classes = int(n_classes)
        self.to_calls: list[str] = []
        self.inputs: list[_FakeTorchTensor] = []
        self.strict: bool | None = None
        self.eval_called = False

    def load_state_dict(self, state, strict=True) -> None:
        self.strict = strict

    def eval(self) -> None:
        self.eval_called = True

    def to(self, device):
        self.to_calls.append(device)
        return self

    def __call__(self, x: _FakeTorchTensor) -> _FakeTorchTensor:
        self.inputs.append(x)
        return _FakeTorchTensor(np.ones((x.array.shape[0], self.n_classes), dtype=np.float32))


def _install_fake_torch_runtime(monkeypatch: pytest.MonkeyPatch) -> dict[str, _FakeTorchModel]:
    """Fake torch/timm/safetensors/transformers modules that record device moves."""
    created: dict[str, _FakeTorchModel] = {}

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = object()
    fake_torch.set_num_threads = lambda n: None

    class _InferenceMode:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    fake_torch.inference_mode = lambda: _InferenceMode()
    fake_torch.from_numpy = lambda array: _FakeTorchTensor(array)

    fake_timm = types.ModuleType("timm")

    def create_model(arch, pretrained=False, num_classes=None, **kwargs):
        model = _FakeTorchModel(num_classes or 3)
        created["model"] = model
        return model

    fake_timm.create_model = create_model

    fake_safetensors = types.ModuleType("safetensors")
    fake_safetensors_torch = types.ModuleType("safetensors.torch")
    fake_safetensors_torch.load_file = lambda path: {}
    fake_safetensors.torch = fake_safetensors_torch

    fake_transformers = types.ModuleType("transformers")

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(directory, trust_remote_code=True, local_files_only=True):
            model = _FakeTorchModel()
            created["model"] = model
            return model

    class _FakeAutoImageProcessor:
        @staticmethod
        def from_pretrained(directory, trust_remote_code=True, local_files_only=True):
            return object()

    fake_transformers.AutoModel = _FakeAutoModel
    fake_transformers.AutoImageProcessor = _FakeAutoImageProcessor

    for name, module in {
        "torch": fake_torch,
        "timm": fake_timm,
        "safetensors": fake_safetensors,
        "safetensors.torch": fake_safetensors_torch,
        "transformers": fake_transformers,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    return created


def test_torch_backends_move_the_model_and_the_input_to_the_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created = _install_fake_torch_runtime(monkeypatch)

    spec = registry.get("animetimm-caformer-b36")
    local_dir = tmp_path / "animetimm"
    local_dir.mkdir()
    (local_dir / "model.safetensors").write_bytes(b"")
    timm = TimmBackend(spec.slug, spec.output_kind, spec.n_classes, device="cuda:0")
    timm.load(local_dir, spec)
    model = created["model"]
    assert model.to_calls == ["cuda:0"]
    assert model.eval_called and model.strict is True
    scores = timm.predict_batch(np.zeros((2, 3, 4, 4), dtype=np.float32))
    assert scores.shape == (2, spec.n_classes)
    assert model.inputs[0].device == "cuda:0"
    assert model.inputs[0].array.shape == (2, 3, 4, 4)
    assert scores.dtype == np.float32

    pixai = registry.get("pixai-tagger-v1")
    pixai_dir = tmp_path / "pixai"
    pixai_dir.mkdir()
    (pixai_dir / "model.safetensors").write_bytes(b"")
    transformers = TransformersTrustRemoteCodeBackend(
        pixai.slug, pixai.output_kind, pixai.n_classes, device="cuda:1"
    )
    transformers.load(pixai_dir, pixai)
    model = created["model"]
    model.n_classes = pixai.n_classes
    assert model.to_calls == ["cuda:1"]
    scores = transformers.predict_batch(np.zeros((1, 3, 4, 4), dtype=np.float32))
    assert scores.shape == (1, pixai.n_classes)
    assert model.inputs[0].device == "cuda:1"
    assert scores.dtype == np.float32


# ---------------------------------------------------------------------------
# Weight-loading tests (opt-in)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _inspect() -> dict:
    return ModelStore(paths.default_model_dir()).inspect()


def require_ready(slug: str) -> Path:
    state = _inspect().get(slug)
    if state is None or state.status != ModelStatus.READY:
        pytest.skip(f"weights for {slug} are not present in {paths.default_model_dir()}")
    return Path(state.path)


def _fixture_batch(spec) -> np.ndarray:
    pre = build_preprocessor(spec, paths.default_model_dir() / spec.slug)
    layout = LayoutAdapter.from_spec(spec)
    tensor = layout.apply(pre(load_image(FIXTURE)))
    return np.ascontiguousarray(tensor[None, ...], dtype=np.float32)


def _recorded_top1(spec) -> tuple[str, float]:
    name, prob = spec.raw["outputs"]["01_portrait.png"]["top"][0]
    return str(name), float(prob)


def _tag_names(spec) -> list[str]:
    path = paths.workspace_root() / "scripts" / "load_check.py"
    module_spec = importlib.util.spec_from_file_location("load_check_script", path)
    module = importlib.util.module_from_spec(module_spec)
    assert module_spec.loader is not None
    module_spec.loader.exec_module(module)
    return module.read_tag_names(spec, paths.default_model_dir() / spec.slug)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values.astype(np.float64)))


def _check_top1(slug: str, scores: np.ndarray) -> None:
    spec = registry.get(slug)
    assert scores.shape == (1, spec.n_classes)
    assert scores.dtype == np.float32
    row = scores[0].astype(np.float64)
    probabilities = row if spec.output_kind == "probs" else _sigmoid(row)
    names = _tag_names(spec)
    assert len(names) == spec.n_classes
    top_index = int(probabilities.argmax())
    recorded_name, recorded_prob = _recorded_top1(spec)
    assert names[top_index] == recorded_name
    assert probabilities[top_index] == pytest.approx(recorded_prob, abs=1e-3)


@pytest.mark.weights
def test_onnx_backend_loads_external_data_model_cl_tagger_v2() -> None:
    """cl-tagger-v2: model.onnx + model.onnx.data (2.21 GB) from the local dir."""
    slug = "cl-tagger-v2"
    local_dir = require_ready(slug)
    assert (local_dir / "v2_01a" / "model.onnx").is_file()
    assert (local_dir / "v2_01a" / "model.onnx.data").is_file()

    spec = registry.get(slug)
    backend = OnnxBackend(spec.slug, spec.output_kind, spec.n_classes)
    backend.load(local_dir, spec)
    try:
        scores = backend.predict_batch(_fixture_batch(spec))
    finally:
        backend.close()
    assert not backend.loaded
    _check_top1(slug, scores)


@pytest.mark.weights
def test_onnx_backend_wd_vit_v3_nhwc_input() -> None:
    slug = "wd-vit-v3"
    local_dir = require_ready(slug)
    spec = registry.get(slug)
    batch = _fixture_batch(spec)
    assert batch.shape == (1, 448, 448, 3)  # NHWC, sigmoid already included

    backend = OnnxBackend(spec.slug, spec.output_kind, spec.n_classes)
    backend.load(local_dir, spec)
    try:
        scores = backend.predict_batch(batch)
    finally:
        backend.close()
    assert spec.output_kind == "probs"
    _check_top1(slug, scores)


@pytest.mark.weights
def test_onnx_backend_camie_uses_the_refined_predictions_output() -> None:
    slug = "camie-tagger-v2"
    local_dir = require_ready(slug)
    spec = registry.get(slug)
    assert spec.main_output is not None and "refined_predictions" in spec.main_output

    backend = OnnxBackend(spec.slug, spec.output_kind, spec.n_classes)
    backend.load(local_dir, spec)
    try:
        assert backend._output_name == "refined_predictions"
        scores = backend.predict_batch(_fixture_batch(spec))
    finally:
        backend.close()
    _check_top1(slug, scores)


@pytest.mark.weights
def test_timm_backend_loads_animetimm_swinv2_with_strict_state_dict() -> None:
    slug = "animetimm-swinv2-base-256"
    local_dir = require_ready(slug)
    spec = registry.get(slug)
    backend = TimmBackend(spec.slug, spec.output_kind, spec.n_classes)
    backend.load(local_dir, spec)
    try:
        scores = backend.predict_batch(_fixture_batch(spec))
    finally:
        backend.close()
    _check_top1(slug, scores)


@pytest.mark.weights
def test_timm_backend_loads_ashen_with_strict_state_dict() -> None:
    slug = "ashen-wd-eva02-2026-canary"
    local_dir = require_ready(slug)
    spec = registry.get(slug)
    backend = TimmBackend(spec.slug, spec.output_kind, spec.n_classes)
    backend.load(local_dir, spec)
    try:
        scores = backend.predict_batch(_fixture_batch(spec))
    finally:
        backend.close()
    _check_top1(slug, scores)


@pytest.mark.weights
def test_transformers_backend_loads_pixai_from_the_local_dir_without_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slug = "pixai-tagger-v1"
    local_dir = require_ready(slug)
    spec = registry.get(slug)
    # Belt and braces: the backend passes local_files_only=True; also force the
    # hub offline so any network attempt would raise instead of downloading.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    backend = TransformersTrustRemoteCodeBackend(spec.slug, spec.output_kind, spec.n_classes)
    backend.load(local_dir, spec)
    try:
        assert backend._processor is not None
        scores = backend.predict_batch(_fixture_batch(spec))
    finally:
        backend.close()
    _check_top1(slug, scores)
