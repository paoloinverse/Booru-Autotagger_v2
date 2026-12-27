"""InferenceEngine tests: lifecycle, budgets, placement, batching, refilter,
device locks, schedules and the results store — fake backends, no weights.

Every test drives the engine with the :class:`FakeFactory` from
``tests/engine_helpers.py`` (a ``bundle_factory`` returning hand-made
:class:`AdapterBundle` objects), so the default ``pytest`` run never touches
``models/`` and never imports torch / onnxruntime.
"""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from engine_helpers import (
    ConcurrencyTracker,
    FakeFactory,
    FakeModel,
    amd_list,
    build_engine,
    cpu_only_list,
    make_image,
    two_cuda_list,
)

from booru_dataset_tagger import paths
from booru_dataset_tagger.core import devices
from booru_dataset_tagger.core.decoders import DecoderError
from booru_dataset_tagger.core.devices import DeviceList, GpuInfo, ProbeResult
from booru_dataset_tagger.core.engine import (
    InferenceEngine,
    LoadedModel,
    ResultStore,
    probe_result_from_device_list,
)
from booru_dataset_tagger.core.pipeline import ImageResult, PredictOptions

# ---------------------------------------------------------------------------
# model lifecycle
# ---------------------------------------------------------------------------


def test_load_model_registers_a_ready_model_and_loaded_lists_it() -> None:
    engine, factory = build_engine({"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])})
    record = engine.load_model("wd-vit-v3", "cpu")
    assert isinstance(record, LoadedModel)
    assert record.slug == "wd-vit-v3"
    assert record.device == "cpu"
    assert record.batch_size == 1
    assert record.state == "ready"
    assert record.error is None
    assert record.ok
    assert record.threads == 6  # DeviceList.default_cpu_threads(): physical cores
    assert engine.loaded() == [record]
    assert engine.status("wd-vit-v3") == record
    assert engine.errors() == {}
    backend = factory.backends["wd-vit-v3"]
    assert backend.loaded is True
    assert backend.load_calls == [paths.default_model_dir() / "wd-vit-v3"]
    call = factory.calls[0]
    assert call.slug == "wd-vit-v3"
    assert call.threads == 6
    # ONNX placement goes through the provider list, not a device string
    assert call.providers == [("CPUExecutionProvider", {})]
    assert call.device is None


def test_load_model_accepts_a_model_root_and_passes_the_model_directory() -> None:
    root = Path("/models-root")
    engine, factory = build_engine(
        {"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])}, model_root=root
    )
    engine.load_model("wd-vit-v3", "cpu")
    assert factory.calls[0].local_dir == root / "wd-vit-v3"
    assert factory.backends["wd-vit-v3"].load_calls == [root / "wd-vit-v3"]


def test_unload_model_closes_the_bundle_releases_the_lock_entry_and_removes_it() -> None:
    engine, factory = build_engine(
        {"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1], with_embedding=True)}
    )
    engine.load_model("wd-vit-v3", "cpu")
    assert "cpu" in engine._device_locks
    engine.unload_model("wd-vit-v3")
    assert factory.backends["wd-vit-v3"].closed is True
    assert factory.backends["wd-vit-v3"].loaded is False
    assert factory.embeddings["wd-vit-v3"].closed == 1
    assert engine.loaded() == []
    assert engine.status("wd-vit-v3") is None
    assert engine._device_locks == {}


def test_unload_model_removes_an_error_state_and_ignores_unknown_slugs() -> None:
    engine, _ = build_engine({"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])})
    engine._record_error("wd-vit-v3", "cpu", 1, 6, "boom")
    assert engine.status("wd-vit-v3").state == "error"
    engine.unload_model("wd-vit-v3")
    assert engine.status("wd-vit-v3") is None
    engine.unload_model("never-loaded")  # no-op
    assert engine.loaded() == []


def test_loading_an_already_loaded_slug_replaces_the_previous_bundle() -> None:
    engine, factory = build_engine({"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])})
    engine.load_model("wd-vit-v3", "cpu")
    first = factory.bundles["wd-vit-v3"]
    engine.load_model("wd-vit-v3", "cpu", batch_size=2)
    second = factory.bundles["wd-vit-v3"]
    assert first is not second
    assert first.backend.closed is True
    assert len(engine.loaded()) == 1
    assert engine.loaded()[0].batch_size == 2


def test_unknown_slug_raises_key_error() -> None:
    engine, _ = build_engine({})
    with pytest.raises(KeyError):
        engine.load_model("no-such-model", "cpu")


# ---------------------------------------------------------------------------
# load failures -> error state
# ---------------------------------------------------------------------------


def test_factory_failure_is_an_error_state_and_other_models_keep_working(
    tmp_path: Path,
) -> None:
    factory_errors = {"wd-vit-v3": DecoderError("wd-vit-v3: tag metadata count mismatch")}
    factory = FakeFactory(
        {"cl-tagger": FakeModel("cl-tagger", [2.0, 0.0, -2.0])},
        factory_errors=factory_errors,
    )
    engine = InferenceEngine(device_list=cpu_only_list(), bundle_factory=factory)
    record = engine.load_model("wd-vit-v3", "cpu")
    assert record.state == "error"
    assert record.error is not None and "tag metadata count mismatch" in record.error
    assert engine.loaded() == []
    assert engine.status("wd-vit-v3") == record
    assert engine.errors() == {"wd-vit-v3": record.error}

    ok = engine.load_model("cl-tagger", "cpu")
    assert ok.state == "ready"
    assert [m.slug for m in engine.loaded()] == ["cl-tagger"]
    image = make_image(tmp_path / "a.png")
    result = engine.predict(image)
    assert [tag.tag for tag in result.tags] == ["1girl", "solo"]
    assert result.errors == []


def test_backend_load_failure_is_an_error_state_and_closes_the_bundle() -> None:
    engine, factory = build_engine(
        {"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1], load_error=RuntimeError("bad weights"))}
    )
    record = engine.load_model("wd-vit-v3", "cpu")
    assert record.state == "error"
    assert "bad weights" in record.error
    assert "RuntimeError" in record.error
    assert engine.loaded() == []
    assert factory.backends["wd-vit-v3"].closed is True


def test_budget_refuse_is_an_error_state_and_the_factory_is_not_called() -> None:
    engine, factory = build_engine(
        {"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])},
        device_list=cpu_only_list(ram_available_mb=100.0),
    )
    record = engine.load_model("wd-vit-v3", "cpu")
    assert record.state == "error"
    assert "exceeds available RAM" in record.error
    assert factory.calls == []
    assert engine.loaded() == []


def test_budget_warn_needs_confirmation() -> None:
    seen: list[Any] = []

    def deny(check: Any) -> bool:
        seen.append(check)
        return False

    engine, factory = build_engine(
        {"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])},
        ram_budget_mb=1000.0,
        confirm_budget=deny,
    )
    record = engine.load_model("wd-vit-v3", "cpu")
    assert record.state == "error"
    assert "not confirmed" in record.error
    assert "RAM budget" in record.error
    assert len(seen) == 1 and seen[0].status == "warn"
    assert factory.calls == []

    # no callback at all -> also refused
    engine2, factory2 = build_engine(
        {"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])}, ram_budget_mb=1000.0
    )
    assert engine2.load_model("wd-vit-v3", "cpu").state == "error"
    assert factory2.calls == []

    # a confirming callback lets the load proceed
    engine3, factory3 = build_engine(
        {"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])},
        ram_budget_mb=1000.0,
        confirm_budget=lambda check: True,
    )
    record3 = engine3.load_model("wd-vit-v3", "cpu")
    assert record3.state == "ready"
    assert len(factory3.calls) == 1


def test_a_disabled_device_is_refused_into_an_error_state() -> None:
    device_list = cpu_only_list()
    device_list.cpu.enabled = False
    engine, factory = build_engine(
        {"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])}, device_list=device_list
    )
    record = engine.load_model("wd-vit-v3", "cpu")
    assert record.state == "error"
    assert "disabled" in record.error
    assert factory.calls == []


def test_amd_load_failure_calls_the_bug_report_hook_and_never_falls_back_to_cpu() -> None:
    reports: list[Any] = []
    engine, factory = build_engine(
        {
            "cl-tagger": FakeModel(
                "cl-tagger", [2.0, 0.0, -2.0], load_error=RuntimeError("ROCM init failed")
            )
        },
        device_list=amd_list("rocm"),
        amd_bug_report_hook=reports.append,
    )
    record = engine.load_model("cl-tagger", "rocm:0")
    assert record.state == "error"
    assert record.device == "rocm:0"
    assert "bug report" in record.error
    assert "no CPU fallback" in record.error
    assert len(reports) == 1
    report = reports[0]
    assert report.slug == "cl-tagger"
    assert report.device_id == "rocm:0"
    assert "ROCM init failed" in report.error
    # no silent CPU fallback: the only build/load attempt was on the AMD device
    assert [call.slug for call in factory.calls] == ["cl-tagger"]
    assert factory.calls[0].providers == [
        ("ROCMExecutionProvider", {"device_id": 0}),
        ("CPUExecutionProvider", {}),
    ]
    assert engine.loaded() == []
    assert factory.backends["cl-tagger"].closed is True


def test_non_amd_load_failure_does_not_call_the_hook() -> None:
    reports: list[Any] = []
    engine, _ = build_engine(
        {"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1], load_error=RuntimeError("boom"))},
        amd_bug_report_hook=reports.append,
    )
    record = engine.load_model("wd-vit-v3", "cpu")
    assert record.state == "error"
    assert reports == []


# ---------------------------------------------------------------------------
# budget clamp, placement, threads
# ---------------------------------------------------------------------------


def test_batch_size_is_clamped_to_the_budget_and_never_below_one() -> None:
    # wd-vit-v3: batch 1 = 2072 MB, +999.9 MB per extra item
    engine, _ = build_engine(
        {"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])},
        ram_budget_mb=3500.0,  # batch 2 (3071.9) fits, batch 3 (4071.8) does not
    )
    record = engine.load_model("wd-vit-v3", "cpu", batch_size=8)
    assert record.batch_size == 2
    assert record.state == "ready"

    engine2, _ = build_engine({"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])})
    assert engine2.load_model("wd-vit-v3", "cpu", batch_size=0).batch_size == 1
    assert engine2.load_model("wd-vit-v3", "cpu", batch_size=-3).batch_size == 1
    assert engine2.load_model("wd-vit-v3", "cpu", batch_size=4).batch_size == 4


def test_predict_batch_chunks_by_the_clamped_batch_size(tmp_path: Path) -> None:
    engine, factory = build_engine(
        {"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])}, ram_budget_mb=3500.0
    )
    engine.load_model("wd-vit-v3", "cpu", batch_size=8)  # clamped to 2
    images = [make_image(tmp_path / f"{i}.png") for i in range(5)]
    results = list(engine.predict_batch(images))
    assert len(results) == 5
    assert factory.backends["wd-vit-v3"].calls == [
        (2, 3, 4, 4),
        (2, 3, 4, 4),
        (1, 3, 4, 4),
    ]


def test_placement_resolves_the_device_and_builds_backend_arguments() -> None:
    engine, factory = build_engine(
        {
            "wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1]),        # ONNX, probs
            "animetimm-caformer-b36": FakeModel("animetimm-caformer-b36", [0.0, 2.0, -2.0]),  # timm
            "pixai-tagger-v1": FakeModel("pixai-tagger-v1", [0.0, 2.0, -2.0]),  # transformers
        },
        device_list=two_cuda_list(),
    )
    onnx = engine.load_model("wd-vit-v3", ["cuda:1", "cpu"])
    timm = engine.load_model("animetimm-caformer-b36", ["cuda:0", "cpu"])
    pixai = engine.load_model("pixai-tagger-v1", ["cuda:1", "cpu"])
    assert onnx.device == "cuda:1"
    assert timm.device == "cuda:0"
    assert pixai.device == "cuda:1"
    by_slug = {call.slug: call for call in factory.calls}
    assert by_slug["wd-vit-v3"].providers == [
        ("TensorrtExecutionProvider", {"device_id": 1}),
        ("CUDAExecutionProvider", {"device_id": 1}),
        ("CPUExecutionProvider", {}),
    ]
    assert by_slug["wd-vit-v3"].device is None
    assert by_slug["animetimm-caformer-b36"].providers is None
    assert by_slug["animetimm-caformer-b36"].device == "cuda:0"
    assert by_slug["pixai-tagger-v1"].providers is None
    assert by_slug["pixai-tagger-v1"].device == "cuda:1"


def test_an_unavailable_device_preference_falls_back_to_cpu() -> None:
    engine, factory = build_engine(
        {"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])}, device_list=two_cuda_list()
    )
    record = engine.load_model("wd-vit-v3", ["cuda:7", "cpu"])
    assert record.device == "cpu"
    assert record.state == "ready"
    assert factory.calls[0].providers == [("CPUExecutionProvider", {})]


def test_cpu_threads_default_to_physical_cores_and_can_be_overridden() -> None:
    engine, factory = build_engine({"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])})
    assert engine.load_model("wd-vit-v3", "cpu").threads == 6
    assert factory.calls[0].threads == 6

    engine2, factory2 = build_engine(
        {"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])}, cpu_threads=3
    )
    assert engine2.load_model("wd-vit-v3", "cpu").threads == 3
    assert factory2.calls[0].threads == 3


def test_experimental_amd_providers_only_with_the_flag() -> None:
    off = DeviceList.from_probe(
        ProbeResult(
            cpu_logical=12,
            cpu_physical=6,
            ram_total_mb=96000.0,
            ram_available_mb=70000.0,
            gpus=(GpuInfo(0, "AMD Radeon RX 7900 XTX", 24576.0, 22000.0, "rocm"),),
            ort_providers=("ROCMExecutionProvider", "CPUExecutionProvider"),
        ),
        experimental_amd=False,
    )
    assert [entry.id for entry in off.entries] == ["cpu"]

    engine, factory = build_engine(
        {"cl-tagger": FakeModel("cl-tagger", [2.0, 0.0, -2.0])}, device_list=amd_list("rocm")
    )
    record = engine.load_model("cl-tagger", "rocm:0")
    assert record.device == "rocm:0"
    assert factory.calls[0].providers == [
        ("ROCMExecutionProvider", {"device_id": 0}),
        ("CPUExecutionProvider", {}),
    ]


# ---------------------------------------------------------------------------
# predict / predict_batch
# ---------------------------------------------------------------------------


def test_predict_returns_image_result_with_per_model_tags_and_mcut(tmp_path: Path) -> None:
    engine, factory = build_engine({"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])})
    engine.load_model("wd-vit-v3", "cpu")
    image = make_image(tmp_path / "a.png")

    result = engine.predict(image)
    assert isinstance(result, ImageResult)
    assert result.path == image
    assert result.errors == []
    assert result.mcut_threshold is None
    assert [tag.tag for tag in result.tags] == ["1girl", "solo"]
    assert [round(tag.score, 6) for tag in result.tags] == [0.9, 0.6]
    assert result.tags[0].sources == ("wd-vit-v3",)
    assert result.tags[0].category == "general"
    output = result.per_model["wd-vit-v3"]
    assert output.names == ["1girl", "solo", "cat"]
    assert np.allclose(output.probs, [0.9, 0.6, 0.1])
    assert output.artifacts is factory.decoders["wd-vit-v3"].threshold_artifacts()
    assert output.embedding is None
    assert factory.backends["wd-vit-v3"].calls == [(1, 3, 4, 4)]

    # static threshold and MCut are the pipeline's (PredictOptions), not re-implemented
    restricted = engine.predict(image, request=PredictOptions(static_threshold=0.7))
    assert [tag.tag for tag in restricted.tags] == ["1girl"]
    with_mcut = engine.predict(image, request=PredictOptions(mcut=True))
    assert with_mcut.mcut_threshold is not None
    assert [tag.tag for tag in with_mcut.tags] == ["1girl", "solo"]


def test_predict_decodes_with_the_sigmoid_policy_of_the_spec(tmp_path: Path) -> None:
    engine, factory = build_engine(
        {
            "wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1]),               # probs
            "animetimm-caformer-b36": FakeModel("animetimm-caformer-b36", [0.0, 2.0, -2.0]),  # logits
        }
    )
    engine.load_model("wd-vit-v3", "cpu")
    engine.load_model("animetimm-caformer-b36", "cpu")
    image = make_image(tmp_path / "a.png")
    result = engine.predict(image)
    assert factory.decoders["wd-vit-v3"].apply_sigmoid_flags == [False]
    assert factory.decoders["animetimm-caformer-b36"].apply_sigmoid_flags == [True]
    probs = result.per_model["animetimm-caformer-b36"].probs
    assert probs[1] == pytest.approx(1.0 / (1.0 + np.exp(-2.0)), abs=1e-6)
    assert probs[2] == pytest.approx(1.0 / (1.0 + np.exp(2.0)), abs=1e-6)


def test_predict_batch_reports_progress_per_image(tmp_path: Path) -> None:
    engine, factory = build_engine({"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])})
    engine.load_model("wd-vit-v3", "cpu", batch_size=2)
    images = [make_image(tmp_path / f"{i}.png") for i in range(5)]
    progress: list[tuple[int, int]] = []
    results = list(engine.predict_batch(images, progress=lambda done, total: progress.append((done, total))))
    assert [result.path for result in results] == images
    assert progress == [(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]
    assert factory.backends["wd-vit-v3"].calls == [
        (2, 3, 4, 4),
        (2, 3, 4, 4),
        (1, 3, 4, 4),
    ]


def test_predict_batch_continues_after_a_per_image_decode_error(tmp_path: Path) -> None:
    engine, factory = build_engine({"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])})
    engine.load_model("wd-vit-v3", "cpu")
    good1 = make_image(tmp_path / "good1.png")
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image at all")
    missing = tmp_path / "missing.png"
    good2 = make_image(tmp_path / "good2.png")
    results = list(engine.predict_batch([good1, bad, missing, good2]))
    assert len(results) == 4
    assert results[0].errors == [] and results[0].per_model
    assert results[3].errors == [] and results[3].per_model
    for result, path in ((results[1], bad), (results[2], missing)):
        assert result.path == path
        assert result.tags == []
        assert result.per_model == {}
        assert result.mcut_threshold is None
        assert len(result.errors) == 1
        assert str(path) in result.errors[0]
    assert "bad.png" in results[1].errors[0]
    assert "missing.png" in results[2].errors[0]
    # the batch really continued: only the two good images reached the backend
    assert factory.backends["wd-vit-v3"].calls == [(1, 3, 4, 4), (1, 3, 4, 4)]


def test_model_failure_is_recorded_in_errors_and_other_models_still_run(tmp_path: Path) -> None:
    engine, _factory = build_engine(
        {
            "cl-tagger": FakeModel("cl-tagger", [2.0, 0.0, -2.0], predict_error=RuntimeError("session died")),
            "camie-tagger-v2": FakeModel("camie-tagger-v2", [2.0, 0.0, -2.0]),
        }
    )
    engine.load_model("cl-tagger", "cpu")
    engine.load_model("camie-tagger-v2", "cpu")
    image = make_image(tmp_path / "a.png")
    result = engine.predict(image)
    assert list(result.per_model) == ["camie-tagger-v2"]
    assert [tag.tag for tag in result.tags] == ["1girl", "solo"]
    assert len(result.errors) == 1
    assert "cl-tagger" in result.errors[0] and "session died" in result.errors[0]
    assert str(image) in result.errors[0]


def test_predict_without_loaded_models_raises(tmp_path: Path) -> None:
    engine, _ = build_engine({})
    image = make_image(tmp_path / "a.png")
    with pytest.raises(RuntimeError, match="no models loaded"):
        engine.predict(image)
    with pytest.raises(RuntimeError, match="no models loaded"):
        list(engine.predict_batch([image]))


def test_predict_batch_of_zero_images_yields_nothing() -> None:
    engine, _ = build_engine({})
    assert list(engine.predict_batch([])) == []


def test_predict_with_a_models_subset_runs_only_those_models(tmp_path: Path) -> None:
    engine, factory = build_engine(
        {
            "cl-tagger": FakeModel("cl-tagger", [2.0, 0.0, -2.0]),
            "camie-tagger-v2": FakeModel("camie-tagger-v2", [2.0, 0.0, -2.0]),
        }
    )
    engine.load_model("cl-tagger", "cpu")
    engine.load_model("camie-tagger-v2", "cpu")
    image = make_image(tmp_path / "a.png")
    result = engine.predict(image, models=["camie-tagger-v2"])
    assert list(result.per_model) == ["camie-tagger-v2"]
    assert factory.backends["cl-tagger"].calls == []
    with pytest.raises(ValueError, match="not loaded"):
        engine.predict(image, models=["wd-vit-v3"])


def test_predict_batch_stops_between_images_when_cancel_returns_true(tmp_path: Path) -> None:
    engine, factory = build_engine({"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])})
    engine.load_model("wd-vit-v3", "cpu")
    images = [make_image(tmp_path / f"{i}.png") for i in range(4)]
    checks = {"n": 0}

    def cancel() -> bool:
        checks["n"] += 1
        return checks["n"] > 1  # False on the first check, True from then on

    results = list(engine.predict_batch(images, cancel=cancel))
    assert [result.path for result in results] == images[:1]
    assert factory.backends["wd-vit-v3"].calls == [(1, 3, 4, 4)]
    assert len(engine.results) == 1


def test_predict_batch_cancel_lets_the_in_flight_window_finish(tmp_path: Path) -> None:
    engine, factory = build_engine({"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])})
    engine.load_model("wd-vit-v3", "cpu", batch_size=2)
    images = [make_image(tmp_path / f"{i}.png") for i in range(4)]
    checks = {"n": 0}

    def cancel() -> bool:
        checks["n"] += 1
        return checks["n"] > 1

    results = list(engine.predict_batch(images, cancel=cancel))
    # the whole in-flight window (2 images, one batch) completed; nothing after it ran
    assert [result.path for result in results] == images[:2]
    assert all(result.errors == [] and result.per_model for result in results)
    assert factory.backends["wd-vit-v3"].calls == [(2, 3, 4, 4)]


def test_engine_builds_its_device_list_from_a_probe_snapshot() -> None:
    snapshot = ProbeResult(
        cpu_logical=8,
        cpu_physical=4,
        ram_total_mb=32000.0,
        ram_available_mb=20000.0,
        gpus=(),
        ort_providers=("CPUExecutionProvider",),
    )
    engine = InferenceEngine(probe=snapshot)
    assert [entry.id for entry in engine.device_list.entries] == ["cpu"]
    assert engine.device_list.cpu_logical == 8
    assert engine.device_list.cpu_physical == 4
    assert engine.cpu_threads == 4  # default_cpu_threads(): physical cores
    assert engine.probe_result is snapshot
    assert engine.ram_budget_mb is None
    assert engine.schedule_mode == "concurrent"
    with pytest.raises(ValueError, match="schedule_mode"):
        engine.schedule_mode = "parallel"


def test_embeddings_are_extracted_only_when_requested_and_released(tmp_path: Path) -> None:
    engine, factory = build_engine(
        {
            "wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1], with_embedding=True),
            "cl-tagger": FakeModel("cl-tagger", [2.0, 0.0, -2.0]),  # no embedding capability
        }
    )
    engine.load_model("wd-vit-v3", "cpu", batch_size=2)
    engine.load_model("cl-tagger", "cpu")
    image = make_image(tmp_path / "a.png")

    plain = engine.predict(image)
    assert plain.per_model["wd-vit-v3"].embedding is None
    assert factory.embeddings["wd-vit-v3"].calls == []

    with_emb = engine.predict(image, with_embeddings=True)
    vector = with_emb.per_model["wd-vit-v3"].embedding
    assert vector is not None and vector.shape == (8,)
    assert np.allclose(vector, 1.0)
    assert with_emb.per_model["cl-tagger"].embedding is None
    assert with_emb.errors == []
    assert factory.embeddings["wd-vit-v3"].calls == [(1, 3, 4, 4)]
    assert factory.embeddings["wd-vit-v3"].closed == 1

    batch = list(engine.predict_batch([image, image], with_embeddings=True))
    assert all(r.per_model["wd-vit-v3"].embedding.shape == (8,) for r in batch)
    assert factory.embeddings["wd-vit-v3"].calls[-1] == (2, 3, 4, 4)
    assert factory.embeddings["wd-vit-v3"].closed == 2


# ---------------------------------------------------------------------------
# threshold re-application from per_model
# ---------------------------------------------------------------------------


def test_refilter_reapplies_thresholds_from_per_model_without_re_inference(
    tmp_path: Path,
) -> None:
    engine, factory = build_engine(
        {
            "wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1]),
            "cl-tagger": FakeModel("cl-tagger", [2.0, 0.0, -2.0]),
        }
    )
    engine.load_model("wd-vit-v3", "cpu")
    engine.load_model("cl-tagger", "cpu")
    image = make_image(tmp_path / "a.png")
    result = engine.predict(image, request=PredictOptions(static_threshold=0.85))
    assert [tag.tag for tag in result.tags] == ["1girl"]
    calls_before = (list(factory.backends["wd-vit-v3"].calls), list(factory.backends["cl-tagger"].calls))
    assert len(calls_before[0]) == 1 and len(calls_before[1]) == 1

    refiltered = engine.refilter(result, PredictOptions(static_threshold=0.5))
    assert [tag.tag for tag in refiltered.tags] == ["1girl", "solo"]
    assert refiltered.path == result.path
    assert list(refiltered.per_model) == list(result.per_model)
    assert all(refiltered.per_model[slug] is result.per_model[slug] for slug in result.per_model)
    assert refiltered.errors == result.errors
    assert refiltered.mcut_threshold is None
    # no second inference
    assert factory.backends["wd-vit-v3"].calls == calls_before[0]
    assert factory.backends["cl-tagger"].calls == calls_before[1]

    with_mcut = engine.refilter(result, PredictOptions(mcut=True))
    assert with_mcut.mcut_threshold is not None
    assert factory.backends["wd-vit-v3"].calls == calls_before[0]


def test_refilter_keeps_errors_and_updates_the_stored_result(tmp_path: Path) -> None:
    engine, factory = build_engine({"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])})
    engine.load_model("wd-vit-v3", "cpu")
    image = make_image(tmp_path / "a.png")
    stored = next(engine.predict_batch([image], request=PredictOptions(static_threshold=0.85)))
    stored.errors.append("note: synthetic error")
    engine.results.update(stored)
    refiltered = engine.refilter(stored, PredictOptions(static_threshold=0.5))
    assert refiltered.errors == ["note: synthetic error"]
    assert [tag.tag for tag in refiltered.tags] == ["1girl", "solo"]
    assert engine.results.get(image) is refiltered
    assert factory.backends["wd-vit-v3"].calls == [(1, 3, 4, 4)]


# ---------------------------------------------------------------------------
# per-device locks (D-027)
# ---------------------------------------------------------------------------


def test_two_concurrent_callers_on_one_device_serialize(tmp_path: Path) -> None:
    tracker = ConcurrencyTracker()
    engine, _ = build_engine(
        {"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1], delay=0.05, tracker=tracker)}
    )
    engine.load_model("wd-vit-v3", "cpu")
    images = [make_image(tmp_path / "a.png"), make_image(tmp_path / "b.png")]
    results: dict[str, ImageResult] = {}

    def call(key: str, path: Path) -> None:
        results[key] = engine.predict(path)

    threads = [
        threading.Thread(target=call, args=(key, path)) for key, path in zip(("a", "b"), images)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    assert all(not thread.is_alive() for thread in threads)
    assert tracker.starts == 2
    assert tracker.max_active == 1  # the device lock serialised the two callers
    assert results["a"].tags[0].tag == "1girl"
    assert results["b"].tags[0].tag == "1girl"


def test_two_devices_do_not_block_each_other(tmp_path: Path) -> None:
    tracker = ConcurrencyTracker()
    engine, _ = build_engine(
        {
            "cl-tagger": FakeModel("cl-tagger", [2.0, 0.0, -2.0], delay=0.08, tracker=tracker),
            "camie-tagger-v2": FakeModel(
                "camie-tagger-v2", [2.0, 0.0, -2.0], delay=0.08, tracker=tracker
            ),
        },
        device_list=two_cuda_list(),
    )
    assert engine.load_model("cl-tagger", ["cuda:0", "cpu"]).device == "cuda:0"
    assert engine.load_model("camie-tagger-v2", ["cuda:1", "cpu"]).device == "cuda:1"
    image = make_image(tmp_path / "a.png")
    results: dict[str, ImageResult] = {}

    def call(key: str, slug: str) -> None:
        results[key] = engine.predict(image, models=[slug])

    threads = [
        threading.Thread(target=call, args=("a", "cl-tagger")),
        threading.Thread(target=call, args=("b", "camie-tagger-v2")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    assert all(not thread.is_alive() for thread in threads)
    assert tracker.starts == 2
    assert tracker.max_active == 2  # different device locks -> overlap
    assert set(results) == {"a", "b"}


def test_the_device_lock_is_released_before_each_result_is_yielded(tmp_path: Path) -> None:
    engine, _ = build_engine({"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])})
    engine.load_model("wd-vit-v3", "cpu")
    lock = engine._device_locks["cpu"]
    images = [make_image(tmp_path / f"{i}.png") for i in range(3)]
    held_while_yielding = []
    for _result in engine.predict_batch(images):
        held_while_yielding.append(lock.locked())
    assert held_while_yielding == [False, False, False]
    assert lock.locked() is False


# ---------------------------------------------------------------------------
# concurrent vs serial schedules (D-017 / D-033 order independence)
# ---------------------------------------------------------------------------


def test_concurrent_and_serial_schedules_produce_identical_results(tmp_path: Path) -> None:
    tracker = ConcurrencyTracker()
    models = {
        "wd-vit-v3": FakeModel(
            "wd-vit-v3", [0.9, 0.6, 0.1], names=["1girl", "solo", "cat"], tracker=tracker
        ),
        "wd-convnext-v3": FakeModel(
            "wd-convnext-v3", [0.5, 0.8, 0.7], names=["1girl", "cat", "dog"], tracker=tracker
        ),
        "danbooru-tagger-v1": FakeModel(
            "danbooru-tagger-v1", [0.4, 0.2], names=["solo", "dog"], tracker=tracker
        ),
    }
    device_list = two_cuda_list()
    placement = {
        "wd-vit-v3": ["cuda:0", "cpu"],
        "wd-convnext-v3": ["cuda:1", "cpu"],
        "danbooru-tagger-v1": ["cpu"],
    }
    request = PredictOptions(static_threshold=0.0, max_tags=None)
    images = [make_image(tmp_path / "a.png"), make_image(tmp_path / "b.png", (0, 200, 0))]

    def run(mode: str) -> tuple[list[ImageResult], list[str], Any]:
        tracker.order.clear()
        plan = devices.schedule(placement, device_list, mode=mode)
        engine, _ = build_engine(
            models, device_list=device_list, schedule_mode=mode
        )
        for item in plan.assignments:
            record = engine.load_model(item.slug, item.device_id)
            assert record.device == item.device_id
        results = list(engine.predict_batch(images, request=request))
        return results, list(tracker.order), plan

    concurrent_results, concurrent_order, concurrent_plan = run("concurrent")
    serial_results, serial_order, serial_plan = run("serial")

    # the two plans really schedule differently: 3 device groups vs 1 queue
    assert len(concurrent_plan.groups) == 3
    assert len(serial_plan.groups) == 1
    assert serial_order == ["danbooru-tagger-v1", "wd-convnext-v3", "wd-vit-v3"] * len(images)
    assert sorted(concurrent_order) == sorted(serial_order)

    def rows(results: list[ImageResult]) -> list[list[tuple[Any, ...]]]:
        return [
            [
                (tag.tag, round(tag.score, 6), tag.category, tag.promoted, tag.sources)
                for tag in result.tags
            ]
            for result in results
        ]

    assert rows(concurrent_results) == rows(serial_results)
    assert [r.mcut_threshold for r in concurrent_results] == [
        r.mcut_threshold for r in serial_results
    ]
    assert [tag.tag for tag in concurrent_results[0].tags] == ["1girl", "solo", "cat", "dog"]
    assert concurrent_results[0].tags[0].sources == ("wd-convnext-v3", "wd-vit-v3")
    assert concurrent_results[0].tags[0].score == pytest.approx((0.9 + 0.5) / 2)
    for concurrent, serial in zip(concurrent_results, serial_results):
        assert sorted(concurrent.per_model) == sorted(serial.per_model)
        for slug in concurrent.per_model:
            assert np.array_equal(
                concurrent.per_model[slug].probs, serial.per_model[slug].probs
            )
            assert concurrent.per_model[slug].names == serial.per_model[slug].names


# ---------------------------------------------------------------------------
# results store
# ---------------------------------------------------------------------------


def _result(path: Path, tag: str = "1girl") -> ImageResult:
    from booru_dataset_tagger.core.pipeline import TagResult

    return ImageResult(
        path=path,
        tags=[TagResult(tag=tag, score=0.9, category="general", promoted=False, sources=("m",))],
        per_model={},
        mcut_threshold=None,
        errors=[],
    )


def test_result_store_keeps_the_latest_result_per_path_and_replaces_on_a_new_run() -> None:
    store = ResultStore()
    p1, p2, p3 = Path("/data/1.png"), Path("/data/2.png"), Path("/data/3.png")
    old1, old2 = _result(p1, "old1"), _result(p2, "old2")
    store.update(old1)
    store.update(old2)
    assert len(store) == 2
    assert p1 in store and store.get(p1) is old1
    assert store.get(p3) is None

    new1 = _result(p1, "new1")
    store.update(new1)
    assert len(store) == 2
    assert store.get(p1) is new1  # latest result per path
    assert store.paths() == [p1, p2]

    store.update_many([_result(p2, "new2"), _result(p3, "new3")])
    assert len(store) == 3
    assert [r.tags[0].tag for r in store.results()] == ["new1", "new2", "new3"]
    assert dict(store.items())[p2].tags[0].tag == "new2"

    # a new run replaces the whole store: images from the older run are dropped
    replacement = _result(p1, "fresh1")
    store.replace([replacement])
    assert len(store) == 1
    assert store.paths() == [p1]
    assert store.get(p1) is replacement
    assert store.get(p2) is None and p2 not in store

    store.clear()
    assert len(store) == 0 and store.results() == []


def test_predict_batch_commits_results_to_the_engine_store(tmp_path: Path) -> None:
    engine, _ = build_engine({"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])})
    engine.load_model("wd-vit-v3", "cpu")
    img1, img2, img3 = (make_image(tmp_path / f"{i}.png") for i in range(3))

    first = list(engine.predict_batch([img1, img2]))
    assert len(engine.results) == 2
    assert engine.results.get(img1) is first[0]
    assert engine.results.get(img2) is first[1]

    # single-shot predict is the MCP path: it does not touch the batch store
    engine.predict(img3)
    assert len(engine.results) == 2
    assert img3 not in engine.results

    # a new run replaces the stored result for every image it processed ...
    second = list(engine.predict_batch([img1], request=PredictOptions(static_threshold=0.85)))
    assert [tag.tag for tag in second[0].tags] == ["1girl"]
    assert engine.results.get(img1) is second[0]
    assert engine.results.get(img2) is first[1]  # not processed -> older result stays

    # ... and replace() swaps the store for a new run, dropping older images
    engine.results.replace([second[0]])
    assert len(engine.results) == 1
    assert img2 not in engine.results


# ---------------------------------------------------------------------------
# lazy imports
# ---------------------------------------------------------------------------


def test_engine_import_does_not_import_qt_or_the_heavy_runtimes() -> None:
    script = (
        "import sys;"
        "import booru_dataset_tagger.core.engine as e;"
        "print(int('PySide6' in sys.modules), int('torch' in sys.modules),"
        " int('onnxruntime' in sys.modules), int('psutil' in sys.modules))"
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


def test_probe_result_from_device_list_round_trips_the_snapshot() -> None:
    device_list = two_cuda_list()
    snapshot = probe_result_from_device_list(device_list)
    assert snapshot.cpu_logical == 12
    assert snapshot.cpu_physical == 6
    assert snapshot.ram_total_mb == pytest.approx(96000.0)
    assert snapshot.ram_available_mb == pytest.approx(70000.0)
    assert [gpu.device_id for gpu in snapshot.gpus] == ["cuda:0", "cuda:1"]
    assert snapshot.gpus[0].vram_free_mb == pytest.approx(20000.0)
    assert snapshot.ort_providers == device_list.ort_providers
    assert snapshot.cpu_threads_default == 6
