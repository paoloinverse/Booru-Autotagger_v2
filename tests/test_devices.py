"""Hardware layer tests: fake probes, device list, placement, ORT providers,
budgets, batch clamp, scheduling and experimental AMD (no GPU, no weights).

Every test drives the device layer with a fake :class:`DeviceProbe` and/or a
hand-built :class:`ProbeResult`; the real probe is exercised by
``scripts/device_check.py`` (the GPU paths are untested here, D-025).
"""

from __future__ import annotations

import dataclasses
import subprocess
import sys

import numpy as np
import pytest
from pipeline_helpers import make_output

from booru_dataset_tagger import paths
from booru_dataset_tagger.core import devices, registry
from booru_dataset_tagger.core.devices import (
    CPU_DEVICE_ID,
    AmdBugReport,
    BudgetCheck,
    DeviceList,
    ExperimentalAmdLoadError,
    GpuInfo,
    ProbeResult,
    SchedulePlan,
    SystemDeviceProbe,
)
from booru_dataset_tagger.core.pipeline import (
    PredictOptions,
    ensemble_average,
    run_pipeline,
)


# ---------------------------------------------------------------------------
# fake probes
# ---------------------------------------------------------------------------


class FakeProbe:
    """A DeviceProbe backed by a fixed ProbeResult."""

    def __init__(self, result: ProbeResult) -> None:
        self.result = result
        self.calls = 0

    def probe(self) -> ProbeResult:
        self.calls += 1
        return self.result


def cpu_only_probe(
    *,
    logical: int = 12,
    physical: int | None = 6,
    ram_total_mb: float = 96000.0,
    ram_available_mb: float = 70000.0,
    providers: tuple[str, ...] = ("CPUExecutionProvider",),
) -> FakeProbe:
    return FakeProbe(
        ProbeResult(
            cpu_logical=logical,
            cpu_physical=physical,
            ram_total_mb=ram_total_mb,
            ram_available_mb=ram_available_mb,
            gpus=(),
            ort_providers=providers,
        )
    )


def two_cuda_probe(*, providers: tuple[str, ...] | None = None) -> FakeProbe:
    if providers is None:
        providers = (
            "CUDAExecutionProvider",
            "TensorrtExecutionProvider",
            "AzureExecutionProvider",
            "CPUExecutionProvider",
        )
    return FakeProbe(
        ProbeResult(
            cpu_logical=12,
            cpu_physical=6,
            ram_total_mb=96000.0,
            ram_available_mb=70000.0,
            gpus=(
                GpuInfo(
                    index=0,
                    name="NVIDIA GeForce RTX 4090",
                    vram_total_mb=24564.0,
                    vram_free_mb=20000.0,
                    kind="cuda",
                ),
                GpuInfo(
                    index=1,
                    name="NVIDIA GeForce RTX 4090",
                    vram_total_mb=24564.0,
                    vram_free_mb=18000.0,
                    kind="cuda",
                ),
            ),
            ort_providers=providers,
        )
    )


def amd_probe(kind: str = "rocm") -> FakeProbe:
    provider = "ROCMExecutionProvider" if kind == "rocm" else "DmlExecutionProvider"
    return FakeProbe(
        ProbeResult(
            cpu_logical=12,
            cpu_physical=6,
            ram_total_mb=96000.0,
            ram_available_mb=70000.0,
            gpus=(
                GpuInfo(
                    index=0,
                    name="AMD Radeon RX 7900 XTX",
                    vram_total_mb=24576.0,
                    vram_free_mb=22000.0,
                    kind=kind,
                ),
            ),
            ort_providers=(provider, "CPUExecutionProvider"),
        )
    )


# ---------------------------------------------------------------------------
# probe enumeration and device list
# ---------------------------------------------------------------------------


def test_cpu_only_probe_reports_cores_ram_and_the_cpu_entry() -> None:
    probe = cpu_only_probe()
    device_list = DeviceList.from_probe(probe)
    assert [entry.id for entry in device_list.entries] == ["cpu"]
    cpu = device_list.cpu
    assert cpu.id == CPU_DEVICE_ID
    assert cpu.kind == "cpu"
    assert cpu.enabled and cpu.available and not cpu.experimental
    assert cpu.priority == 0
    assert device_list.cpu_logical == 12
    assert device_list.cpu_physical == 6
    assert device_list.ram_total_mb == pytest.approx(96000.0)
    assert device_list.ram_available_mb == pytest.approx(70000.0)
    assert device_list.ort_providers == ("CPUExecutionProvider",)
    assert device_list.to_config() == [{"id": "cpu", "enabled": True, "priority": 0}]
    # SPEC §1.2: default CPU threads = physical cores
    assert device_list.default_cpu_threads() == 6
    assert devices.default_cpu_threads(probe) == 6
    assert probe.calls == 2  # once for from_probe, once for default_cpu_threads


@pytest.mark.parametrize(
    ("logical", "physical", "expected"),
    [
        (12, 6, 6),
        (16, 8, 8),
        (8, 4, 4),
        (4, 2, 2),
        (2, 1, 1),
        (1, 1, 1),
        (8, None, 8),
        (12, 0, 12),
    ],
)
def test_cpu_threads_default_adapts_to_any_core_count(
    logical: int, physical: int | None, expected: int
) -> None:
    # physical cores when psutil reports them, logical fallback, never below 1
    result = ProbeResult(logical, physical, 1.0, 1.0)
    assert result.cpu_threads_default == expected
    assert devices.default_cpu_threads(result) == expected
    device_list = DeviceList.from_probe(FakeProbe(result))
    assert device_list.default_cpu_threads() == expected


def test_two_cuda_gpus_are_enumerated_with_index_name_and_vram() -> None:
    probe = two_cuda_probe()
    device_list = DeviceList.from_probe(probe)
    assert [entry.id for entry in device_list.entries] == ["cpu", "cuda:0", "cuda:1"]
    first, second = device_list.gpu_entries()
    assert first.id == "cuda:0" and first.kind == "cuda" and first.index == 0
    assert first.name == "NVIDIA GeForce RTX 4090"
    assert first.vram_mb == pytest.approx(24564.0)
    assert first.vram_free_mb == pytest.approx(20000.0)
    assert first.enabled and first.available and not first.experimental
    assert first.priority == 1
    assert second.id == "cuda:1" and second.index == 1
    assert second.vram_free_mb == pytest.approx(18000.0)
    assert second.priority == 2
    assert [entry.id for entry in device_list.enabled_gpus()] == ["cuda:0", "cuda:1"]


def test_device_list_entries_carry_enabled_order_priority_and_config_shape() -> None:
    probe = two_cuda_probe()
    device_list = DeviceList.from_probe(probe)
    assert device_list.to_config() == [
        {"id": "cpu", "enabled": True, "priority": 0},
        {"id": "cuda:0", "enabled": True, "priority": 1},
        {"id": "cuda:1", "enabled": True, "priority": 2},
    ]
    # The user's order is the list order; enabled/priority persist (D-021).
    device_list.entries[1].enabled = False
    device_list.entries[1].priority = 7
    device_list.entries.reverse()
    config = device_list.to_config()
    assert config == [
        {"id": "cuda:1", "enabled": True, "priority": 2},
        {"id": "cuda:0", "enabled": False, "priority": 7},
        {"id": "cpu", "enabled": True, "priority": 0},
    ]
    rebuilt = DeviceList.from_config(config, probe)
    assert [entry.id for entry in rebuilt.entries] == ["cuda:1", "cuda:0", "cpu"]
    assert rebuilt.get("cuda:0").enabled is False
    assert rebuilt.get("cuda:0").priority == 7
    assert rebuilt.to_config() == config


def test_from_config_keeps_a_configured_device_the_probe_does_not_see() -> None:
    probe = cpu_only_probe()
    config = [
        {"id": "cpu", "enabled": True, "priority": 0},
        {"id": "cuda:1", "enabled": True, "priority": 1},
    ]
    device_list = DeviceList.from_config(config, probe)
    assert [entry.id for entry in device_list.entries] == ["cpu", "cuda:1"]
    missing = device_list.get("cuda:1")
    assert missing is not None
    assert missing.available is False
    assert missing.enabled is True
    assert missing.kind == "cuda"
    assert missing.index == 1
    assert "unavailable" in missing.label
    # never silently dropped: it is still in the persisted shape
    assert device_list.to_config() == config
    # ... and it is never used for placement or resolution
    assert devices.resolve_device(["cuda:1", "cpu"], device_list) == "cpu"
    assert devices.suggest_placement("wd-vit-large-v3", device_list) == ["cpu"]


def test_from_config_appends_detected_devices_the_config_does_not_list() -> None:
    probe = two_cuda_probe()
    device_list = DeviceList.from_config([{"id": "cpu", "enabled": True, "priority": 0}], probe)
    assert [entry.id for entry in device_list.entries] == ["cpu", "cuda:0", "cuda:1"]
    assert all(entry.enabled and entry.available for entry in device_list.gpu_entries())
    assert [entry.priority for entry in device_list.entries] == [0, 1, 2]


def test_from_config_validates_entry_shape() -> None:
    probe = cpu_only_probe()
    with pytest.raises(ValueError, match="no id"):
        DeviceList.from_config([{"enabled": True}], probe)
    with pytest.raises(ValueError, match="duplicate"):
        DeviceList.from_config(
            [{"id": "cpu"}, {"id": "cpu", "priority": 1}], probe
        )
    with pytest.raises(ValueError, match="enabled must be a bool"):
        DeviceList.from_config([{"id": "cpu", "enabled": "yes"}], probe)
    with pytest.raises(ValueError, match="priority must be an int"):
        DeviceList.from_config([{"id": "cpu", "priority": "high"}], probe)
    with pytest.raises(ValueError, match="must be an object"):
        DeviceList.from_config(["cpu"], probe)  # type: ignore[list-item]


def test_device_list_gpu_helpers_ignore_disabled_and_unavailable_entries() -> None:
    probe = two_cuda_probe()
    device_list = DeviceList.from_probe(probe)
    device_list.get("cuda:0").enabled = False
    assert [entry.id for entry in device_list.gpu_entries()] == ["cuda:0", "cuda:1"]
    assert [entry.id for entry in device_list.enabled_gpus()] == ["cuda:1"]
    device_list.get("cuda:0").enabled = True
    device_list.get("cuda:0").available = False
    assert [entry.id for entry in device_list.enabled_gpus()] == ["cuda:1"]


# ---------------------------------------------------------------------------
# probe fallbacks (nvidia-smi parsing, torch/pynvml/smi order, providers)
# ---------------------------------------------------------------------------


def test_parse_nvidia_smi_output_reads_rows_and_skips_garbage() -> None:
    text = (
        "0, NVIDIA GeForce RTX 4090, 24564, 20000\n"
        "\n"
        "not a row\n"
        "1, NVIDIA RTX A6000, 49140, 48000\n"
    )
    gpus = devices.parse_nvidia_smi_output(text)
    assert [gpu.device_id for gpu in gpus] == ["cuda:0", "cuda:1"]
    assert gpus[0].name == "NVIDIA GeForce RTX 4090"
    assert gpus[0].vram_total_mb == pytest.approx(24564.0)
    assert gpus[0].vram_free_mb == pytest.approx(20000.0)
    assert gpus[1].vram_free_mb == pytest.approx(48000.0)
    assert devices.parse_nvidia_smi_output("") == ()
    assert devices.parse_nvidia_smi_output("NVIDIA-SMI has failed") == ()


def test_nvidia_smi_failure_and_timeout_return_no_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="nvidia-smi", timeout=1.0)

    monkeypatch.setattr(devices.subprocess, "run", fail)
    assert devices._nvidia_gpus_via_nvidia_smi(1.0) == ()

    completed = subprocess.CompletedProcess(args=[], returncode=9, stdout="", stderr="no driver")
    monkeypatch.setattr(devices.subprocess, "run", lambda *a, **k: completed)
    assert devices._nvidia_gpus_via_nvidia_smi(1.0) == ()

    completed_ok = subprocess.CompletedProcess(
        args=[], returncode=0, stdout="0, RTX 4090, 24564, 20000\n", stderr=""
    )
    monkeypatch.setattr(devices.subprocess, "run", lambda *a, **k: completed_ok)
    gpus = devices._nvidia_gpus_via_nvidia_smi(1.0)
    assert [gpu.device_id for gpu in gpus] == ["cuda:0"]


def test_probe_gpus_falls_back_to_pynvml_then_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    fallback = (GpuInfo(index=0, name="Fallback GPU", vram_total_mb=8192.0, vram_free_mb=4096.0),)
    monkeypatch.setattr(devices, "_probe_torch_gpus", lambda: (None, ()))
    monkeypatch.setattr(devices, "_nvidia_gpus_via_pynvml", lambda: ())
    monkeypatch.setattr(devices, "_nvidia_gpus_via_nvidia_smi", lambda timeout: fallback)
    gpus = devices._probe_gpus(("CPUExecutionProvider",), subprocess_timeout=1.0)
    assert gpus == fallback

    # pynvml wins over nvidia-smi when both work
    pynvml_gpu = (GpuInfo(index=0, name="Pynvml GPU", vram_total_mb=8192.0, vram_free_mb=4096.0),)
    monkeypatch.setattr(devices, "_nvidia_gpus_via_pynvml", lambda: pynvml_gpu)
    gpus = devices._probe_gpus(("CPUExecutionProvider",), subprocess_timeout=1.0)
    assert gpus == pynvml_gpu


def test_probe_gpus_skips_the_nvidia_fallback_on_a_rocm_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rocm_gpu = (GpuInfo(index=0, name="AMD Instinct MI250", vram_total_mb=65536.0, vram_free_mb=60000.0, kind="rocm"),)
    monkeypatch.setattr(devices, "_probe_torch_gpus", lambda: ("rocm", rocm_gpu))

    def fail() -> tuple[GpuInfo, ...]:
        raise AssertionError("the NVIDIA fallback must not run on a ROCm build")

    monkeypatch.setattr(devices, "_nvidia_gpus_via_pynvml", fail)
    monkeypatch.setattr(devices, "_nvidia_gpus_via_nvidia_smi", lambda timeout: fail())
    gpus = devices._probe_gpus(("ROCMExecutionProvider", "CPUExecutionProvider"), subprocess_timeout=1.0)
    assert [gpu.device_id for gpu in gpus] == ["rocm:0"]


def test_probe_gpus_adds_amd_devices_from_ort_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(devices, "_probe_torch_gpus", lambda: (None, ()))
    monkeypatch.setattr(devices, "_nvidia_gpus_via_pynvml", lambda: ())
    monkeypatch.setattr(devices, "_nvidia_gpus_via_nvidia_smi", lambda timeout: ())
    gpus = devices._probe_gpus(
        ("ROCMExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"),
        subprocess_timeout=1.0,
    )
    assert [gpu.device_id for gpu in gpus] == ["rocm:0", "directml:0"]
    assert [gpu.kind for gpu in gpus] == ["rocm", "directml"]


def test_system_device_probe_is_a_device_probe() -> None:
    probe = SystemDeviceProbe(subprocess_timeout=1.0)
    assert isinstance(probe, devices.DeviceProbe)
    assert probe.subprocess_timeout == 1.0


# ---------------------------------------------------------------------------
# ORT providers
# ---------------------------------------------------------------------------


def test_ort_providers_are_mapped_with_device_id_and_cpu_last() -> None:
    probe = two_cuda_probe()
    assert devices.build_ort_providers("cuda:0", probe) == [
        ("TensorrtExecutionProvider", {"device_id": 0}),
        ("CUDAExecutionProvider", {"device_id": 0}),
        ("CPUExecutionProvider", {}),
    ]
    assert devices.build_ort_providers("cuda:1", probe) == [
        ("TensorrtExecutionProvider", {"device_id": 1}),
        ("CUDAExecutionProvider", {"device_id": 1}),
        ("CPUExecutionProvider", {}),
    ]
    assert devices.build_ort_providers("cpu", probe) == [("CPUExecutionProvider", {})]
    # AzureExecutionProvider is not one of the five mapped providers -> ignored
    flattened = [name for name, _ in devices.build_ort_providers("cuda:0", probe)]
    assert "AzureExecutionProvider" not in flattened


def test_ort_providers_cuda_only_when_tensorrt_is_absent() -> None:
    probe = two_cuda_probe(providers=("CUDAExecutionProvider", "CPUExecutionProvider"))
    assert devices.build_ort_providers("cuda:0", probe) == [
        ("CUDAExecutionProvider", {"device_id": 0}),
        ("CPUExecutionProvider", {}),
    ]


def test_ort_providers_fall_back_to_cpu_when_the_gpu_provider_is_missing() -> None:
    probe = cpu_only_probe()
    assert devices.build_ort_providers("cuda:0", probe) == [("CPUExecutionProvider", {})]
    assert devices.build_ort_providers("cuda:0", cpu_only_probe(providers=("AzureExecutionProvider", "CPUExecutionProvider"))) == [
        ("CPUExecutionProvider", {})
    ]
    assert devices.build_ort_providers("not-a-device", probe) == [("CPUExecutionProvider", {})]


def test_ort_providers_rocm_and_directml_only_with_experimental_amd() -> None:
    rocm = amd_probe("rocm")
    directml = amd_probe("directml")
    assert devices.build_ort_providers("rocm:0", rocm) == [("CPUExecutionProvider", {})]
    assert devices.build_ort_providers("rocm:0", rocm, experimental_amd=True) == [
        ("ROCMExecutionProvider", {"device_id": 0}),
        ("CPUExecutionProvider", {}),
    ]
    assert devices.build_ort_providers("directml:0", directml) == [("CPUExecutionProvider", {})]
    assert devices.build_ort_providers("directml:0", directml, experimental_amd=True) == [
        ("DmlExecutionProvider", {"device_id": 0}),
        ("CPUExecutionProvider", {}),
    ]


def test_ort_provider_list_is_what_onnx_backend_stores() -> None:
    from booru_dataset_tagger.core.backends import OnnxBackend

    providers = devices.build_ort_providers("cuda:0", two_cuda_probe())
    backend = OnnxBackend("wd-vit-v3", "probs", 10861, providers=providers)
    assert backend.providers == providers
    assert backend.providers[-1] == ("CPUExecutionProvider", {})


# ---------------------------------------------------------------------------
# placement
# ---------------------------------------------------------------------------


def test_placement_follows_the_20_30_rule_for_all_17_models() -> None:
    device_list = DeviceList.from_probe(two_cuda_probe())
    for slug in registry.all_slugs():
        suggestion = registry.suggested_device(slug)
        placement = devices.suggest_placement(slug, device_list)
        if suggestion == "cpu":
            assert placement == ["cpu"], slug
        elif suggestion == "either":
            assert placement == ["cpu", "cuda:0", "cuda:1"], slug
        else:
            assert placement == ["cuda:0", "cuda:1", "cpu"], slug
        assert "cpu" in placement, slug


def test_placement_with_no_enabled_gpu_is_always_cpu() -> None:
    cpu_list = DeviceList.from_probe(cpu_only_probe())
    gpu_list = DeviceList.from_probe(two_cuda_probe())
    for entry in gpu_list.gpu_entries():
        entry.enabled = False
    for slug in registry.all_slugs():
        assert devices.suggest_placement(slug, cpu_list) == ["cpu"], slug
        assert devices.suggest_placement(slug, gpu_list) == ["cpu"], slug


def test_placement_uses_enabled_gpus_in_device_order() -> None:
    device_list = DeviceList.from_probe(two_cuda_probe())
    device_list.get("cuda:0").enabled = False
    assert devices.suggest_placement("wd-vit-large-v3", device_list) == ["cuda:1", "cpu"]
    assert devices.suggest_placement("cl-tagger", device_list) == ["cpu", "cuda:1"]
    # list order is the user's order: put cuda:1 before cuda:0
    device_list.get("cuda:0").enabled = True
    device_list.entries = [device_list.get("cpu"), device_list.get("cuda:1"), device_list.get("cuda:0")]
    assert devices.suggest_placement("wd-vit-large-v3", device_list) == ["cuda:1", "cuda:0", "cpu"]


def test_resolve_device_picks_first_enabled_available_and_falls_back_to_cpu() -> None:
    device_list = DeviceList.from_probe(two_cuda_probe())
    assert devices.resolve_device(["cuda:1", "cuda:0", "cpu"], device_list) == "cuda:1"
    assert devices.resolve_device("cuda:0", device_list) == "cuda:0"
    assert devices.resolve_device(["cuda:9", "cpu"], device_list) == "cpu"
    assert devices.resolve_device([], device_list) == "cpu"
    device_list.get("cuda:1").enabled = False
    assert devices.resolve_device(["cuda:1", "cuda:0", "cpu"], device_list) == "cuda:0"
    device_list.get("cuda:0").available = False
    assert devices.resolve_device(["cuda:1", "cuda:0", "cpu"], device_list) == "cpu"


# ---------------------------------------------------------------------------
# budgets and batch size
# ---------------------------------------------------------------------------


def test_estimated_peak_multiplies_the_activation_share_not_the_weights() -> None:
    for slug in registry.all_slugs():
        spec = registry.get(slug)
        base = float(spec.runtime.peak_rss_mb)
        activation = max(0.0, base - float(spec.loader.peak_rss_mb))
        assert devices.activation_share_mb(slug) == pytest.approx(activation)
        assert devices.weights_estimate_mb(slug) == pytest.approx(float(spec.loader.peak_rss_mb))
        assert devices.estimated_peak_mb(slug, 1) == pytest.approx(base)
        increment = devices.estimated_peak_mb(slug, 2) - devices.estimated_peak_mb(slug, 1)
        assert increment == pytest.approx(activation)
        assert increment != pytest.approx(base)
        assert devices.estimated_peak_mb(slug, 3) == pytest.approx(base + 2 * activation)
        assert devices.estimated_peak_mb(slug, 5) == pytest.approx(base + 4 * activation)
    with pytest.raises(ValueError, match=">= 1"):
        devices.estimated_peak_mb("wd-vit-v3", 0)
    with pytest.raises(ValueError, match="must be an int"):
        devices.estimated_peak_mb("wd-vit-v3", 1.5)  # type: ignore[arg-type]


def test_budget_check_cpu_ok_warn_refuse() -> None:
    probe = cpu_only_probe(ram_available_mb=70000.0)
    device_list = DeviceList.from_probe(probe)
    slug = "wd-vit-v3"
    base = devices.estimated_peak_mb(slug, 1)

    ok = devices.budget_check(slug, "cpu", 1, ram_budget_mb=60000.0, device_list=device_list, probe=probe)
    assert isinstance(ok, BudgetCheck)
    assert ok.status == "ok" and ok.ok and not ok.warn and not ok.refuse
    assert ok.estimated_mb == pytest.approx(base)
    assert ok.limit_mb == pytest.approx(60000.0)
    assert ok.available_mb == pytest.approx(70000.0)

    warn = devices.budget_check(slug, "cpu", 1, ram_budget_mb=base - 100.0, device_list=device_list, probe=probe)
    assert warn.status == "warn" and warn.warn
    assert warn.estimated_mb == pytest.approx(base)
    assert warn.limit_mb == pytest.approx(base - 100.0)
    assert warn.available_mb == pytest.approx(70000.0)
    assert "needs confirmation" in warn.message

    refuse = devices.budget_check(
        slug, "cpu", 1, ram_budget_mb=60000.0, device_list=device_list, probe=cpu_only_probe(ram_available_mb=base - 100.0)
    )
    assert refuse.status == "refuse" and refuse.refuse
    assert refuse.estimated_mb == pytest.approx(base)
    assert refuse.available_mb == pytest.approx(base - 100.0)
    assert "exceeds available RAM" in refuse.message

    # over both: refuse wins over warn
    both = devices.budget_check(
        slug, "cpu", 1, ram_budget_mb=base - 100.0, device_list=device_list, probe=cpu_only_probe(ram_available_mb=base - 50.0)
    )
    assert both.status == "refuse"


def test_budget_check_gpu_uses_free_vram_for_warn_and_total_for_refuse() -> None:
    slug = "wd-vit-v3"
    base = devices.estimated_peak_mb(slug, 1)
    batch2 = devices.estimated_peak_mb(slug, 2)

    def gpu_probe(total: float, free: float) -> FakeProbe:
        return FakeProbe(
            ProbeResult(
                cpu_logical=12,
                cpu_physical=6,
                ram_total_mb=96000.0,
                ram_available_mb=70000.0,
                gpus=(GpuInfo(0, "RTX 4090", total, free, "cuda"),),
                ort_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
            )
        )

    ok_probe = gpu_probe(total=16000.0, free=12000.0)
    ok = devices.budget_check(
        slug, "cuda:0", 1, ram_budget_mb=60000.0, device_list=DeviceList.from_probe(ok_probe), probe=ok_probe
    )
    assert ok.status == "ok"
    assert ok.limit_mb == pytest.approx(12000.0)
    assert ok.available_mb == pytest.approx(16000.0)

    warn_probe = gpu_probe(total=16000.0, free=base - 100.0)
    warn = devices.budget_check(
        slug, "cuda:0", 1, ram_budget_mb=60000.0, device_list=DeviceList.from_probe(warn_probe), probe=warn_probe
    )
    assert warn.status == "warn"
    assert warn.limit_mb == pytest.approx(base - 100.0)
    assert warn.available_mb == pytest.approx(16000.0)
    assert "free VRAM" in warn.message

    refuse_probe = gpu_probe(total=batch2 - 100.0, free=batch2 - 200.0)
    refuse = devices.budget_check(
        slug, "cuda:0", 2, ram_budget_mb=60000.0, device_list=DeviceList.from_probe(refuse_probe), probe=refuse_probe
    )
    assert refuse.status == "refuse"
    assert "total VRAM" in refuse.message


def test_budget_check_refuses_unknown_disabled_and_unavailable_devices() -> None:
    probe = cpu_only_probe()
    device_list = DeviceList.from_config(
        [{"id": "cpu", "enabled": True, "priority": 0}, {"id": "cuda:1", "enabled": True, "priority": 1}],
        probe,
    )
    unknown = devices.budget_check("wd-vit-v3", "cuda:9", 1, ram_budget_mb=60000.0, device_list=device_list, probe=probe)
    assert unknown.status == "refuse"
    unavailable = devices.budget_check("wd-vit-v3", "cuda:1", 1, ram_budget_mb=60000.0, device_list=device_list, probe=probe)
    assert unavailable.status == "refuse"
    assert "not available" in unavailable.message
    device_list.get("cpu").enabled = False
    disabled = devices.budget_check("wd-vit-v3", "cpu", 1, ram_budget_mb=60000.0, device_list=device_list, probe=probe)
    assert disabled.status == "refuse"
    assert "disabled" in disabled.message


def test_budget_check_warns_when_vram_or_available_ram_is_unknown() -> None:
    directml_probe = FakeProbe(
        ProbeResult(
            cpu_logical=12,
            cpu_physical=6,
            ram_total_mb=96000.0,
            ram_available_mb=70000.0,
            gpus=(GpuInfo(0, "DirectML device", None, None, "directml"),),
            ort_providers=("DmlExecutionProvider", "CPUExecutionProvider"),
        )
    )
    device_list = DeviceList.from_probe(directml_probe, experimental_amd=True)
    check = devices.budget_check(
        "wd-vit-v3", "directml:0", 1, ram_budget_mb=60000.0, device_list=device_list, probe=directml_probe
    )
    assert check.status == "warn"
    assert "VRAM is unknown" in check.message

    cpu_probe = cpu_only_probe(ram_available_mb=0.0)
    cpu_list = DeviceList.from_probe(cpu_probe)
    ram_unknown = devices.budget_check("wd-vit-v3", "cpu", 1, ram_budget_mb=60000.0, device_list=cpu_list, probe=cpu_probe)
    assert ram_unknown.status == "warn"
    assert "available RAM is unknown" in ram_unknown.message


def test_clamp_batch_size_defaults_to_one_and_clamps_to_the_budget() -> None:
    probe = cpu_only_probe(ram_available_mb=70000.0)
    device_list = DeviceList.from_probe(probe)
    slug = "wd-vit-v3"
    base = devices.estimated_peak_mb(slug, 1)
    activation = devices.activation_share_mb(slug)
    # budget fits batch 3 (base + 2*activation) but not batch 4
    budget = base + 2 * activation + 1.0
    assert devices.clamp_batch_size(slug, "cpu", 1, ram_budget_mb=budget, device_list=device_list, probe=probe) == 1
    assert devices.clamp_batch_size(slug, "cpu", 4, ram_budget_mb=budget, device_list=device_list, probe=probe) == 3
    assert devices.clamp_batch_size(slug, "cpu", 1000, ram_budget_mb=budget, device_list=device_list, probe=probe) == 3
    assert devices.clamp_batch_size(slug, "cpu", 0, ram_budget_mb=budget, device_list=device_list, probe=probe) == 1
    assert devices.clamp_batch_size(slug, "cpu", -5, ram_budget_mb=budget, device_list=device_list, probe=probe) == 1
    # never below 1, even when batch 1 itself is over budget
    assert devices.clamp_batch_size(slug, "cpu", 8, ram_budget_mb=1.0, device_list=device_list, probe=probe) == 1


def test_clamp_batch_size_pins_unsupported_batching_to_one() -> None:
    spec = registry.get("wd-vit-v3")
    unsupported = dataclasses.replace(
        spec, batching=dataclasses.replace(spec.batching, supported=False)
    )
    probe = cpu_only_probe()
    device_list = DeviceList.from_probe(probe)
    assert (
        devices.clamp_batch_size(
            unsupported, "cpu", 16, ram_budget_mb=60000.0, device_list=device_list, probe=probe
        )
        == 1
    )
    assert all(registry.get(slug).batching.supported for slug in registry.all_slugs())


def test_clamp_batch_size_on_a_gpu() -> None:
    slug = "wd-vit-v3"
    batch2 = devices.estimated_peak_mb(slug, 2)
    batch3 = devices.estimated_peak_mb(slug, 3)
    probe = FakeProbe(
        ProbeResult(
            cpu_logical=12,
            cpu_physical=6,
            ram_total_mb=96000.0,
            ram_available_mb=70000.0,
            gpus=(
                GpuInfo(
                    0,
                    "RTX 4090",
                    vram_total_mb=batch3 + 1000.0,
                    vram_free_mb=batch2 + 1.0,
                    kind="cuda",
                ),
            ),
            ort_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        )
    )
    device_list = DeviceList.from_probe(probe)
    assert (
        devices.clamp_batch_size(slug, "cuda:0", 8, ram_budget_mb=60000.0, device_list=device_list, probe=probe)
        == 2
    )


# ---------------------------------------------------------------------------
# scheduling
# ---------------------------------------------------------------------------


def test_schedule_concurrent_groups_by_device_order_and_models_by_slug() -> None:
    device_list = DeviceList.from_probe(two_cuda_probe())
    placement = {
        "wd-vit-v3": ["cpu"],
        "wd-vit-large-v3": ["cuda:0", "cpu"],
        "animetimm-eva-giant-560": ["cuda:1", "cpu"],
        "cl-tagger": ["cpu", "cuda:0", "cuda:1"],
        "pixai-tagger-v1": ["cuda:1", "cpu"],
    }
    plan = devices.schedule(placement, device_list, mode="concurrent")
    assert isinstance(plan, SchedulePlan)
    assert plan.mode == "concurrent"
    # one group per device, devices in device-list order
    assert [group.device_id for group in plan.groups] == ["cpu", "cuda:0", "cuda:1"]
    assert [model.slug for model in plan.groups[0].models] == ["cl-tagger", "wd-vit-v3"]
    assert [model.slug for model in plan.groups[1].models] == ["wd-vit-large-v3"]
    assert [model.slug for model in plan.groups[2].models] == [
        "animetimm-eva-giant-560",
        "pixai-tagger-v1",
    ]
    assert all(model.device_id == group.device_id for group in plan.groups for model in group.models)
    assert plan.device_of("cl-tagger") == "cpu"
    assert plan.device_of("pixai-tagger-v1") == "cuda:1"


def test_schedule_serial_is_one_queue_in_slug_order_with_pins() -> None:
    device_list = DeviceList.from_probe(two_cuda_probe())
    placement = {
        "wd-vit-v3": ["cpu"],
        "wd-vit-large-v3": ["cuda:0", "cpu"],
        "cl-tagger": ["cpu", "cuda:0", "cuda:1"],
    }
    plan = devices.schedule(placement, device_list, mode="serial")
    assert plan.mode == "serial"
    assert len(plan.groups) == 1
    group = plan.groups[0]
    assert group.device_id is None
    assert [model.slug for model in group.models] == ["cl-tagger", "wd-vit-large-v3", "wd-vit-v3"]
    assert [model.device_id for model in group.models] == ["cpu", "cuda:0", "cpu"]


def test_schedule_rejects_an_unknown_mode() -> None:
    device_list = DeviceList.from_probe(cpu_only_probe())
    with pytest.raises(ValueError, match="mode"):
        devices.schedule({"wd-vit-v3": ["cpu"]}, device_list, mode="parallel")


def test_concurrent_and_serial_schedules_produce_identical_merged_results() -> None:
    class FakeScoresBackend:
        def __init__(self, slug: str, values: list[float]) -> None:
            self.slug = slug
            self.output_kind = "probs"
            self.values = np.asarray(values, dtype=np.float32)
            self.n_classes = len(values)
            self.calls: list[str] = []

        def load(self, local_dir, spec) -> None:
            pass

        def predict_batch(self, batch: np.ndarray) -> np.ndarray:
            assert batch.ndim >= 2 and batch.shape[0] == 1
            return self.values[None, :].copy()

        def close(self) -> None:
            pass

    vocabularies = {
        "model-a": (["1girl", "solo", "cat"], [0.9, 0.6, 0.1]),
        "model-b": (["1girl", "cat", "dog"], [0.5, 0.8, 0.7]),
        "model-c": (["solo", "dog"], [0.4, 0.2]),
    }
    backends = {
        slug: FakeScoresBackend(slug, values) for slug, (_, values) in vocabularies.items()
    }
    device_list = DeviceList.from_probe(two_cuda_probe())
    placement = {
        "model-a": ["cuda:0", "cpu"],
        "model-b": ["cuda:1", "cpu"],
        "model-c": ["cpu"],
    }
    request = PredictOptions(static_threshold=0.0, max_tags=None)
    batch = np.zeros((1, 3, 4, 4), dtype=np.float32)

    def execute(plan: SchedulePlan):
        per_model = {}
        order = []
        for item in plan.assignments:
            order.append((item.slug, item.device_id))
            scores = backends[item.slug].predict_batch(batch)
            names, _ = vocabularies[item.slug]
            per_model[item.slug] = make_output(item.slug, names, scores[0])
        tags = run_pipeline(per_model, request)
        ensemble = ensemble_average(per_model)
        return order, tags, ensemble

    concurrent = devices.schedule(placement, device_list, mode="concurrent")
    serial = devices.schedule(placement, device_list, mode="serial")
    assert len(concurrent.groups) == 3  # one worker per device
    assert len(serial.groups) == 1  # one queue

    concurrent_order, concurrent_tags, concurrent_ensemble = execute(concurrent)
    serial_order, serial_tags, serial_ensemble = execute(serial)
    # the two plans really run the models in different orders ...
    assert concurrent_order == [
        ("model-c", "cpu"),
        ("model-a", "cuda:0"),
        ("model-b", "cuda:1"),
    ]
    assert serial_order == [
        ("model-a", "cuda:0"),
        ("model-b", "cuda:1"),
        ("model-c", "cpu"),
    ]
    # ... but the merged result is identical (the mean is order-independent)
    assert [
        (tag.tag, tag.score, tag.category, tag.promoted, tag.sources)
        for tag in concurrent_tags
    ] == [
        (tag.tag, tag.score, tag.category, tag.promoted, tag.sources)
        for tag in serial_tags
    ]
    assert [tag.tag for tag in concurrent_tags] == ["1girl", "solo", "cat", "dog"]
    assert concurrent_tags[0].score == pytest.approx((0.9 + 0.5) / 2)
    assert concurrent_tags[0].sources == ("model-a", "model-b")
    assert concurrent_ensemble == serial_ensemble

    # a third execution order (reversed assignment list) gives the same rows
    reversed_plan = SchedulePlan(
        mode="concurrent",
        groups=tuple(
            devices.ScheduleGroup(
                device_id=group.device_id, models=tuple(reversed(group.models))
            )
            for group in reversed(concurrent.groups)
        ),
    )
    _, reversed_tags, _ = execute(reversed_plan)
    assert [(tag.tag, tag.score) for tag in reversed_tags] == [
        (tag.tag, tag.score) for tag in concurrent_tags
    ]


# ---------------------------------------------------------------------------
# experimental AMD (D-004)
# ---------------------------------------------------------------------------


def test_experimental_amd_off_hides_amd_devices_and_on_labels_them() -> None:
    for kind in ("rocm", "directml"):
        probe = amd_probe(kind)
        hidden = DeviceList.from_probe(probe, experimental_amd=False)
        assert [entry.id for entry in hidden.entries] == ["cpu"]
        shown = DeviceList.from_probe(probe, experimental_amd=True)
        assert [entry.id for entry in shown.entries] == ["cpu", f"{kind}:0"]
        entry = shown.get(f"{kind}:0")
        assert entry.experimental is True
        assert entry.kind == kind
        assert "experimental" in entry.label.lower()
        assert entry.vram_mb == pytest.approx(24576.0)
        assert shown.experimental_amd is True


def test_experimental_amd_off_hides_a_configured_amd_device() -> None:
    probe = amd_probe("rocm")
    config = [
        {"id": "cpu", "enabled": True, "priority": 0},
        {"id": "rocm:0", "enabled": True, "priority": 1},
    ]
    hidden = DeviceList.from_config(config, probe, experimental_amd=False)
    assert [entry.id for entry in hidden.entries] == ["cpu"]
    shown = DeviceList.from_config(config, probe, experimental_amd=True)
    assert [entry.id for entry in shown.entries] == ["cpu", "rocm:0"]
    assert shown.get("rocm:0").experimental is True
    assert shown.to_config() == config


def test_amd_load_failure_calls_the_bug_report_hook_and_never_falls_back_to_cpu() -> None:
    device_list = DeviceList.from_probe(amd_probe("rocm"), experimental_amd=True)
    calls: list[AmdBugReport] = []
    with pytest.raises(ExperimentalAmdLoadError) as excinfo:
        devices.handle_load_failure(
            "pixai-tagger-v1",
            "rocm:0",
            RuntimeError("kernel launch failed"),
            device_list=device_list,
            hook=calls.append,
        )
    assert len(calls) == 1
    report = calls[0]
    assert report.slug == "pixai-tagger-v1"
    assert report.device_id == "rocm:0"
    assert "RuntimeError: kernel launch failed" in report.error
    assert "no CPU fallback" in report.message
    assert excinfo.value.report is report
    assert "rocm:0" in str(excinfo.value)


def test_amd_load_failure_with_a_string_error_and_directml() -> None:
    device_list = DeviceList.from_probe(amd_probe("directml"), experimental_amd=True)
    calls: list[AmdBugReport] = []
    with pytest.raises(ExperimentalAmdLoadError):
        devices.handle_load_failure(
            "wd-vit-v3", "directml:0", "D3D12 device removed", device_list=device_list, hook=calls.append
        )
    assert len(calls) == 1
    assert "D3D12 device removed" in calls[0].error


def test_non_amd_load_failure_does_not_call_the_hook_and_reraises() -> None:
    device_list = DeviceList.from_probe(two_cuda_probe())
    calls: list[AmdBugReport] = []
    with pytest.raises(RuntimeError, match="out of memory"):
        devices.handle_load_failure(
            "wd-vit-large-v3",
            "cuda:0",
            RuntimeError("out of memory"),
            device_list=device_list,
            hook=calls.append,
        )
    assert calls == []
    with pytest.raises(RuntimeError, match="cpu failure"):
        devices.handle_load_failure(
            "wd-vit-v3", "cpu", RuntimeError("cpu failure"), device_list=device_list, hook=calls.append
        )
    assert calls == []


def test_hidden_amd_device_failure_does_not_call_the_hook() -> None:
    # experimental_amd off: the rocm entry is not in the list -> not treated as AMD
    device_list = DeviceList.from_probe(amd_probe("rocm"), experimental_amd=False)
    calls: list[AmdBugReport] = []
    with pytest.raises(RuntimeError, match="boom"):
        devices.handle_load_failure(
            "pixai-tagger-v1", "rocm:0", RuntimeError("boom"), device_list=device_list, hook=calls.append
        )
    assert calls == []


def test_default_amd_bug_report_hook_logs(caplog: pytest.LogCaptureFixture) -> None:
    report = AmdBugReport(slug="s", device_id="rocm:0", error="boom", message="file a bug report")
    with caplog.at_level("WARNING"):
        devices.default_amd_bug_report_hook(report)
    assert "file a bug report" in caplog.text


# ---------------------------------------------------------------------------
# lazy imports
# ---------------------------------------------------------------------------


def test_devices_import_does_not_import_the_heavy_runtimes() -> None:
    script = (
        "import sys;"
        "import booru_dataset_tagger.core.devices as d;"
        "print(int('torch' in sys.modules), int('onnxruntime' in sys.modules),"
        " int('psutil' in sys.modules), int('timm' in sys.modules),"
        " int('transformers' in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=paths.workspace_root(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0 0 0 0 0"
