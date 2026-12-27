"""Tests for the backend factory (``core/backends/factory.py``)."""

from __future__ import annotations

import dataclasses
import subprocess
import sys

import pytest

from booru_dataset_tagger import paths
from booru_dataset_tagger.core import registry
from booru_dataset_tagger.core.backends import (
    BACKEND_CLASSES,
    OnnxBackend,
    TimmBackend,
    TransformersTrustRemoteCodeBackend,
    backend_class_for,
    create_backend,
    framework_for,
)
from booru_dataset_tagger.core.interfaces import TaggerBackend

EXPECTED_CLASSES = {
    "timm": TimmBackend,
    "onnxruntime": OnnxBackend,
    "transformers": TransformersTrustRemoteCodeBackend,
}


def test_factory_selects_a_backend_for_all_17_slugs() -> None:
    counts: dict[str, int] = {}
    for slug in registry.all_slugs():
        spec = registry.get(slug)
        backend = create_backend(slug)
        expected = EXPECTED_CLASSES[spec.loader.framework]
        assert type(backend) is expected, slug
        assert isinstance(backend, TaggerBackend), slug
        assert backend.slug == spec.slug
        assert backend.output_kind == spec.output_kind
        assert backend.n_classes == spec.n_classes
        assert framework_for(spec) == spec.loader.framework
        counts[spec.loader.framework] = counts.get(spec.loader.framework, 0) + 1
    assert counts == {"timm": 7, "onnxruntime": 9, "transformers": 1}
    assert sum(counts.values()) == 17


def test_factory_maps_the_three_frameworks() -> None:
    assert set(BACKEND_CLASSES) == set(EXPECTED_CLASSES)
    for framework, expected in EXPECTED_CLASSES.items():
        assert backend_class_for(framework) is expected


def test_create_backend_accepts_a_spec_card() -> None:
    spec = registry.get("wd-vit-v3")
    backend = create_backend(spec)
    assert isinstance(backend, OnnxBackend)
    assert backend.slug == "wd-vit-v3"


def test_unknown_framework_raises() -> None:
    with pytest.raises(ValueError, match="tensorflow"):
        backend_class_for("tensorflow")

    spec = registry.get("wd-vit-v3")
    unknown = dataclasses.replace(spec, loader=dataclasses.replace(spec.loader, framework="tensorflow"))
    with pytest.raises(ValueError, match="tensorflow"):
        create_backend(unknown)


def test_unknown_slug_raises() -> None:
    with pytest.raises(KeyError):
        create_backend("no-such-model")


def test_create_backend_passes_device_to_torch_backends_and_defaults_to_cpu() -> None:
    for slug in ("animetimm-caformer-b36", "ashen-wd-eva02-2026-canary", "pixai-tagger-v1"):
        assert create_backend(slug).device == "cpu", slug
        assert create_backend(slug, device="cuda:0").device == "cuda:0", slug
    # ONNX placement goes through the provider list; device is not used there.
    providers = [("CUDAExecutionProvider", {"device_id": 0}), ("CPUExecutionProvider", {})]
    onnx = create_backend("wd-vit-v3", providers=providers, device="cuda:0")
    assert isinstance(onnx, OnnxBackend)
    assert onnx.providers == providers


def test_factory_import_does_not_import_the_heavy_runtimes() -> None:
    """Importing the factory/backends must not import torch, onnxruntime, timm or transformers."""
    script = (
        "import sys;"
        "import booru_dataset_tagger.core.backends as b;"
        "import booru_dataset_tagger.core.interfaces as i;"
        "print(int('torch' in sys.modules), int('onnxruntime' in sys.modules),"
        " int('transformers' in sys.modules), int('timm' in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=paths.workspace_root(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0 0 0 0"
