"""Hardware layer: device probe, device list, placement, ORT providers, budgets,
batching and scheduling (DESIGN §6, SPEC §1.2 *Devices, placement and batching*).

The module is pure Python over probe data: importing it imports neither torch
nor onnxruntime nor psutil — the heavy runtimes are imported lazily inside
:class:`SystemDeviceProbe`.  It never loads weights and has no Qt dependency.

What lives here
---------------
* :class:`DeviceProbe` / :class:`SystemDeviceProbe` — the injectable hardware
  probe (D-025): CPU cores, RAM, NVIDIA GPUs (torch → pynvml → nvidia-smi
  fallback), ORT providers and AMD devices (ROCm / DirectML).
* :class:`DeviceEntry` / :class:`DeviceList` — the ordered device list with
  the D-021 config shape (``[{"id", "enabled", "priority"}, ...]``); a
  configured device the probe does not see is kept and marked unavailable.
* :func:`suggest_placement` / :func:`resolve_device` — the 20/30 placement
  rule from :func:`core.registry.suggested_device`.
* :func:`build_ort_providers` — the ONNX Runtime provider list with a
  ``device_id`` per provider, always ending in ``CPUExecutionProvider``.
* :func:`estimated_peak_mb` / :func:`budget_check` / :func:`clamp_batch_size` —
  the RAM / VRAM budget checks and the per-model batch-size clamp (D-008).
* :func:`schedule` — concurrent (one worker per device) or serial (one queue)
  plans; the per-device locks belong to subplan 09's ``InferenceEngine``.
* :func:`handle_load_failure` — the D-004 experimental-AMD bug-report hook;
  there is no silent CPU fallback.

GPU paths are written against the injectable probe and are **untested here**
(no GPU in this sandbox, D-025); see DESIGN §6 for the manual GPU check.
"""

from __future__ import annotations

import logging
import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol, runtime_checkable

from . import registry
from .model_specs import ModelSpec

logger = logging.getLogger(__name__)

#: Device id of the always-present CPU entry.
CPU_DEVICE_ID = "cpu"
#: Default batch size per model (D-008).
DEFAULT_BATCH_SIZE = 1
#: All ``_mb`` values are MiB (1024**2 bytes), matching ``peak_rss_mb``.
MB = 1024 * 1024

PROVIDER_CUDA = "CUDAExecutionProvider"
PROVIDER_TENSORRT = "TensorrtExecutionProvider"
PROVIDER_ROCM = "ROCMExecutionProvider"
PROVIDER_DIRECTML = "DmlExecutionProvider"
PROVIDER_CPU = "CPUExecutionProvider"
#: The five providers the device layer maps; anything else (e.g. Azure) is ignored.
KNOWN_ORT_PROVIDERS: tuple[str, ...] = (
    PROVIDER_CUDA,
    PROVIDER_TENSORRT,
    PROVIDER_ROCM,
    PROVIDER_DIRECTML,
    PROVIDER_CPU,
)

#: AMD kinds (hidden unless ``experimental_amd`` is on, D-004).
AMD_KINDS: tuple[str, ...] = ("rocm", "directml")
#: Every GPU kind the probe can report.
GPU_KINDS: tuple[str, ...] = ("cuda", "rocm", "directml")

_KIND_ORDER = {"cpu": 0, "cuda": 1, "rocm": 2, "directml": 3}
_DEFAULT_SUBPROCESS_TIMEOUT = 5.0

DeviceKind = Literal["cpu", "cuda", "rocm", "directml"]
BudgetStatus = Literal["ok", "warn", "refuse"]
ScheduleMode = Literal["concurrent", "serial"]

__all__ = [
    "AMD_KINDS",
    "CPU_DEVICE_ID",
    "DEFAULT_BATCH_SIZE",
    "GPU_KINDS",
    "KNOWN_ORT_PROVIDERS",
    "MB",
    "PROVIDER_CPU",
    "PROVIDER_CUDA",
    "PROVIDER_DIRECTML",
    "PROVIDER_ROCM",
    "PROVIDER_TENSORRT",
    "AmdBugReport",
    "BudgetCheck",
    "DeviceEntry",
    "DeviceList",
    "DeviceProbe",
    "ExperimentalAmdLoadError",
    "GpuInfo",
    "ProbeResult",
    "ScheduleGroup",
    "SchedulePlan",
    "ScheduledModel",
    "SystemDeviceProbe",
    "activation_share_mb",
    "budget_check",
    "build_ort_providers",
    "clamp_batch_size",
    "default_amd_bug_report_hook",
    "default_cpu_threads",
    "estimated_peak_mb",
    "handle_load_failure",
    "parse_nvidia_smi_output",
    "probe_system",
    "resolve_device",
    "schedule",
    "suggest_placement",
    "weights_estimate_mb",
]


# ---------------------------------------------------------------------------
# probe data
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GpuInfo:
    """One GPU reported by the probe (NVIDIA CUDA, AMD ROCm or AMD DirectML)."""

    index: int
    name: str
    vram_total_mb: float | None = None
    vram_free_mb: float | None = None
    kind: str = "cuda"

    @property
    def device_id(self) -> str:
        return f"{self.kind}:{int(self.index)}"


@dataclass(frozen=True)
class ProbeResult:
    """A hardware snapshot (what :class:`DeviceProbe` returns)."""

    cpu_logical: int
    cpu_physical: int | None
    ram_total_mb: float
    ram_available_mb: float
    gpus: tuple[GpuInfo, ...] = ()
    ort_providers: tuple[str, ...] = ()

    @property
    def cpu_threads_default(self) -> int:
        """SPEC §1.2: default CPU threads = physical cores (fall back to logical)."""
        if self.cpu_physical is not None and self.cpu_physical > 0:
            return int(self.cpu_physical)
        return max(1, int(self.cpu_logical or 1))


@runtime_checkable
class DeviceProbe(Protocol):
    """Injectable hardware probe (D-025); tests pass fake implementations."""

    def probe(self) -> ProbeResult:
        """Return the current hardware snapshot."""


class SystemDeviceProbe:
    """The real probe: torch / pynvml / nvidia-smi, psutil, onnxruntime.

    Every runtime is imported inside :meth:`probe`, so importing this module
    stays free of torch / onnxruntime / psutil.  Every failure degrades to an
    empty or zero value — the probe never raises and never hangs
    (``nvidia-smi`` runs with a timeout).
    """

    def __init__(self, *, subprocess_timeout: float = _DEFAULT_SUBPROCESS_TIMEOUT) -> None:
        self.subprocess_timeout = float(subprocess_timeout)

    def probe(self) -> ProbeResult:
        cpu_logical, cpu_physical = _probe_cpu_cores()
        ram_total_mb, ram_available_mb = _probe_ram_mb()
        ort_providers = _probe_ort_providers()
        gpus = _probe_gpus(ort_providers, subprocess_timeout=self.subprocess_timeout)
        return ProbeResult(
            cpu_logical=cpu_logical,
            cpu_physical=cpu_physical,
            ram_total_mb=ram_total_mb,
            ram_available_mb=ram_available_mb,
            gpus=gpus,
            ort_providers=ort_providers,
        )


def probe_system(*, subprocess_timeout: float = _DEFAULT_SUBPROCESS_TIMEOUT) -> ProbeResult:
    """Run :class:`SystemDeviceProbe` once and return its snapshot."""
    return SystemDeviceProbe(subprocess_timeout=subprocess_timeout).probe()


def _probe_cpu_cores() -> tuple[int, int | None]:
    logical = os.cpu_count() or 1
    physical: int | None = None
    try:
        import psutil

        physical = psutil.cpu_count(logical=False)
    except Exception:
        physical = None
    if physical is not None and physical <= 0:
        physical = None
    return max(1, int(logical)), (int(physical) if physical is not None else None)


def _probe_ram_mb() -> tuple[float, float]:
    try:
        import psutil

        memory = psutil.virtual_memory()
        return float(memory.total) / MB, float(memory.available) / MB
    except Exception:
        pass
    total = 0.0
    try:
        total = float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / MB
    except (AttributeError, OSError, ValueError):
        total = 0.0
    return total, 0.0


def _probe_ort_providers() -> tuple[str, ...]:
    try:
        import onnxruntime as ort

        return tuple(str(provider) for provider in ort.get_available_providers())
    except Exception:
        return ()


def _probe_torch_gpus() -> tuple[str | None, tuple[GpuInfo, ...]]:
    """Enumerate torch devices; the kind is ``rocm`` on a HIP build else ``cuda``."""
    try:
        import torch
    except Exception:
        return None, ()
    try:
        hip = getattr(getattr(torch, "version", None), "hip", None)
        kind = "rocm" if hip else "cuda"
        if not torch.cuda.is_available():
            return kind, ()
        count = int(torch.cuda.device_count())
        gpus: list[GpuInfo] = []
        for index in range(count):
            name = str(torch.cuda.get_device_name(index))
            total_mb: float | None = None
            free_mb: float | None = None
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info(index)
                total_mb = float(total_bytes) / MB
                free_mb = float(free_bytes) / MB
            except Exception:
                pass
            gpus.append(
                GpuInfo(
                    index=index,
                    name=name,
                    vram_total_mb=total_mb,
                    vram_free_mb=free_mb,
                    kind=kind,
                )
            )
        return kind, tuple(gpus)
    except Exception:
        return None, ()


def _nvidia_gpus_via_pynvml() -> tuple[GpuInfo, ...]:
    try:
        import pynvml
    except Exception:
        return ()
    initialised = False
    try:
        pynvml.nvmlInit()
        initialised = True
        count = int(pynvml.nvmlDeviceGetCount())
        gpus: list[GpuInfo] = []
        for index in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", "replace")
            total_mb: float | None = None
            free_mb: float | None = None
            try:
                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                total_mb = float(memory.total) / MB
                free_mb = float(memory.free) / MB
            except Exception:
                pass
            gpus.append(
                GpuInfo(
                    index=index,
                    name=str(name),
                    vram_total_mb=total_mb,
                    vram_free_mb=free_mb,
                    kind="cuda",
                )
            )
        return tuple(gpus)
    except Exception:
        return ()
    finally:
        if initialised:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


def parse_nvidia_smi_output(text: str) -> tuple[GpuInfo, ...]:
    """Parse ``nvidia-smi --query-gpu=index,name,memory.total,memory.free`` output."""
    gpus: list[GpuInfo] = []
    for line in str(text).splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [part.strip() for part in stripped.split(",")]
        if len(parts) < 4:
            continue
        try:
            index = int(parts[0])
            total_mb = float(parts[2])
            free_mb = float(parts[3])
        except ValueError:
            continue
        name = parts[1]
        if not name:
            continue
        gpus.append(
            GpuInfo(
                index=index,
                name=name,
                vram_total_mb=total_mb,
                vram_free_mb=free_mb,
                kind="cuda",
            )
        )
    return tuple(gpus)


def _nvidia_gpus_via_nvidia_smi(timeout: float) -> tuple[GpuInfo, ...]:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=float(timeout),
            check=False,
        )
    except Exception:
        return ()
    if completed.returncode != 0:
        return ()
    return parse_nvidia_smi_output(completed.stdout)


def _probe_gpus(ort_providers: Sequence[str], *, subprocess_timeout: float) -> tuple[GpuInfo, ...]:
    gpus: list[GpuInfo] = []
    torch_kind, torch_gpus = _probe_torch_gpus()
    if torch_gpus:
        gpus.extend(torch_gpus)
    if torch_kind != "rocm" and not any(gpu.kind == "cuda" for gpu in gpus):
        gpus.extend(_nvidia_gpus_via_pynvml())
        if not any(gpu.kind == "cuda" for gpu in gpus):
            gpus.extend(_nvidia_gpus_via_nvidia_smi(subprocess_timeout))
    providers = set(ort_providers)
    if not any(gpu.kind == "rocm" for gpu in gpus) and PROVIDER_ROCM in providers:
        gpus.append(GpuInfo(index=0, name="ROCm device", kind="rocm"))
    if PROVIDER_DIRECTML in providers:
        gpus.append(GpuInfo(index=0, name="DirectML device", kind="directml"))
    return tuple(gpus)


# ---------------------------------------------------------------------------
# device list (D-021 config shape)
# ---------------------------------------------------------------------------


@dataclass
class DeviceEntry:
    """One device in the ordered list.

    ``vram_mb`` / ``vram_free_mb`` are the total / free VRAM (MiB) of a GPU
    from the probe snapshot (``None`` for CPU or unknown); only ``id``,
    ``enabled`` and ``priority`` persist in the config (D-021).
    """

    id: str
    kind: str
    name: str
    vram_mb: float | None = None
    vram_free_mb: float | None = None
    enabled: bool = True
    priority: int = 0
    available: bool = True
    experimental: bool = False
    index: int | None = None

    @property
    def is_cpu(self) -> bool:
        return self.kind == "cpu"

    @property
    def label(self) -> str:
        """Display label: hardware name plus *(experimental)* / *(unavailable)*."""
        parts = [self.name]
        if self.experimental:
            parts.append("(experimental)")
        if not self.available:
            parts.append("(unavailable)")
        return " ".join(parts)


def _as_probe_result(probe: DeviceProbe | ProbeResult | None) -> ProbeResult | None:
    if probe is None:
        return None
    if isinstance(probe, ProbeResult):
        return probe
    method = getattr(probe, "probe", None)
    if callable(method):
        result = method()
        if isinstance(result, ProbeResult):
            return result
        raise TypeError(f"probe.probe() must return ProbeResult, got {type(result).__name__}")
    raise TypeError(
        "probe must be a DeviceProbe (with .probe()) or a ProbeResult, "
        f"got {type(probe).__name__}"
    )


def _parse_device_id(device_id: str) -> tuple[str | None, int | None]:
    text = str(device_id).strip()
    if text == CPU_DEVICE_ID:
        return "cpu", None
    for kind in GPU_KINDS:
        prefix = f"{kind}:"
        if text.startswith(prefix):
            try:
                index = int(text[len(prefix) :])
            except ValueError:
                return None, None
            if index < 0:
                return None, None
            return kind, index
    return None, None


def _entries_from_probe(result: ProbeResult, *, experimental_amd: bool) -> list[DeviceEntry]:
    entries = [
        DeviceEntry(
            id=CPU_DEVICE_ID,
            kind="cpu",
            name="CPU",
            enabled=True,
            priority=0,
            available=True,
            experimental=False,
            index=None,
        )
    ]
    gpus = sorted(
        (gpu for gpu in result.gpus if gpu.kind in GPU_KINDS),
        key=lambda gpu: (_KIND_ORDER.get(gpu.kind, 99), int(gpu.index)),
    )
    for gpu in gpus:
        if gpu.kind in AMD_KINDS and not experimental_amd:
            continue
        entries.append(
            DeviceEntry(
                id=gpu.device_id,
                kind=gpu.kind,
                name=str(gpu.name),
                vram_mb=gpu.vram_total_mb,
                vram_free_mb=gpu.vram_free_mb,
                enabled=True,
                priority=len(entries),
                available=True,
                experimental=gpu.kind in AMD_KINDS,
                index=int(gpu.index),
            )
        )
    return entries


@dataclass
class DeviceList:
    """The ordered device list plus the probe's CPU / RAM / provider facts."""

    entries: list[DeviceEntry]
    cpu_logical: int = 1
    cpu_physical: int | None = None
    ram_total_mb: float = 0.0
    ram_available_mb: float = 0.0
    ort_providers: tuple[str, ...] = ()
    experimental_amd: bool = False

    def __iter__(self):
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def cpu(self) -> DeviceEntry:
        for entry in self.entries:
            if entry.id == CPU_DEVICE_ID:
                return entry
        raise LookupError("device list has no cpu entry")

    def get(self, device_id: str) -> DeviceEntry | None:
        for entry in self.entries:
            if entry.id == device_id:
                return entry
        return None

    def gpu_entries(self) -> list[DeviceEntry]:
        """Every non-CPU entry, in list order (available or not)."""
        return [entry for entry in self.entries if not entry.is_cpu]

    def enabled_gpus(self) -> list[DeviceEntry]:
        """Enabled and available GPUs, in list order (the user's order)."""
        return [
            entry
            for entry in self.entries
            if not entry.is_cpu and entry.enabled and entry.available
        ]

    def enabled_entries(self) -> list[DeviceEntry]:
        return [entry for entry in self.entries if entry.enabled and entry.available]

    def default_cpu_threads(self) -> int:
        if self.cpu_physical is not None and self.cpu_physical > 0:
            return int(self.cpu_physical)
        return max(1, int(self.cpu_logical or 1))

    def to_config(self) -> list[dict[str, Any]]:
        """The D-021 persisted shape, in list order (the user's order)."""
        return [
            {
                "id": entry.id,
                "enabled": bool(entry.enabled),
                "priority": int(entry.priority),
            }
            for entry in self.entries
        ]

    @classmethod
    def from_probe(
        cls, probe: DeviceProbe | ProbeResult, *, experimental_amd: bool = False
    ) -> "DeviceList":
        result = _as_probe_result(probe)
        if result is None:
            raise TypeError("from_probe requires a DeviceProbe or a ProbeResult")
        entries = _entries_from_probe(result, experimental_amd=experimental_amd)
        return cls(
            entries=entries,
            cpu_logical=result.cpu_logical,
            cpu_physical=result.cpu_physical,
            ram_total_mb=result.ram_total_mb,
            ram_available_mb=result.ram_available_mb,
            ort_providers=tuple(result.ort_providers),
            experimental_amd=bool(experimental_amd),
        )

    @classmethod
    def from_config(
        cls,
        entries: Sequence[Mapping[str, Any]] | None,
        probe: DeviceProbe | ProbeResult,
        *,
        experimental_amd: bool = False,
    ) -> "DeviceList":
        """Rebuild the list from the persisted entries and a fresh probe.

        The config's order is kept; ``enabled`` and ``priority`` come from the
        config.  A configured id the probe does not see (e.g. ``cuda:1`` on a
        CPU-only machine) is kept with ``available=False`` — never silently
        dropped (D-021).  Devices the probe sees but the config does not list
        are appended enabled.  AMD entries are hidden while
        ``experimental_amd`` is off (D-004); when on they are labelled
        *experimental*.
        """
        result = _as_probe_result(probe)
        if result is None:
            raise TypeError("from_config requires a DeviceProbe or a ProbeResult")
        detected = _entries_from_probe(result, experimental_amd=experimental_amd)
        by_id = {entry.id: entry for entry in detected}
        out: list[DeviceEntry] = []
        seen: set[str] = set()
        for position, raw in enumerate(entries or ()):
            if not isinstance(raw, Mapping):
                raise ValueError(
                    f"device config entry #{position} must be an object, got {type(raw).__name__}"
                )
            device_id = str(raw.get("id", "")).strip()
            if not device_id:
                raise ValueError(f"device config entry #{position} has no id")
            if device_id in seen:
                raise ValueError(f"duplicate device id in config: {device_id!r}")
            kind, index = _parse_device_id(device_id)
            if kind in AMD_KINDS and not experimental_amd:
                # D-004: AMD devices are hidden while the experimental flag is off.
                seen.add(device_id)
                continue
            enabled = raw.get("enabled", True)
            if not isinstance(enabled, bool):
                raise ValueError(
                    f"device {device_id!r}: enabled must be a bool, got {enabled!r}"
                )
            priority = raw.get("priority", position)
            if isinstance(priority, bool) or not isinstance(priority, int):
                raise ValueError(
                    f"device {device_id!r}: priority must be an int, got {priority!r}"
                )
            if device_id in by_id:
                entry = replace(by_id[device_id], enabled=enabled, priority=priority)
            else:
                entry = DeviceEntry(
                    id=device_id,
                    kind=kind or "unknown",
                    name=device_id,
                    vram_mb=None,
                    vram_free_mb=None,
                    enabled=enabled,
                    priority=priority,
                    available=False,
                    experimental=kind in AMD_KINDS,
                    index=index,
                )
            out.append(entry)
            seen.add(device_id)
        for entry in detected:
            if entry.id in seen:
                continue
            out.append(replace(entry, priority=len(out)))
            seen.add(entry.id)
        if not any(entry.id == CPU_DEVICE_ID for entry in out):
            out.insert(0, replace(by_id[CPU_DEVICE_ID], priority=0))
        return cls(
            entries=out,
            cpu_logical=result.cpu_logical,
            cpu_physical=result.cpu_physical,
            ram_total_mb=result.ram_total_mb,
            ram_available_mb=result.ram_available_mb,
            ort_providers=tuple(result.ort_providers),
            experimental_amd=bool(experimental_amd),
        )


def default_cpu_threads(probe: DeviceProbe | ProbeResult) -> int:
    """SPEC §1.2: default CPU threads = physical cores, falling back to logical."""
    result = _as_probe_result(probe)
    if result is None:
        return 1
    return result.cpu_threads_default


# ---------------------------------------------------------------------------
# placement
# ---------------------------------------------------------------------------


def resolve_device(preference: str | Sequence[str], device_list: DeviceList) -> str:
    """Return the first enabled + available device in *preference*, else ``cpu``."""
    if isinstance(preference, str):
        candidates = [preference]
    else:
        candidates = [str(item) for item in preference]
    for device_id in candidates:
        entry = device_list.get(device_id)
        if entry is not None and entry.enabled and entry.available:
            return entry.id
    return CPU_DEVICE_ID


def suggest_placement(slug: str, device_list: DeviceList) -> list[str]:
    """Ordered device preference list for *slug* (the 20/30 rule).

    Reuses :func:`core.registry.suggested_device`: ``cpu`` (< 20 CPU-s/img) →
    ``["cpu"]``; ``either`` (20–30, CPU preselected) → ``["cpu", *gpus]``;
    ``gpu`` (>= 30) → ``[*gpus, "cpu"]``.  With no enabled + available GPU
    every list is ``["cpu"]``.
    """
    suggestion = registry.suggested_device(slug)
    gpu_ids = [entry.id for entry in device_list.enabled_gpus()]
    if suggestion == "cpu" or not gpu_ids:
        return [CPU_DEVICE_ID]
    if suggestion == "either":
        return [CPU_DEVICE_ID, *gpu_ids]
    return [*gpu_ids, CPU_DEVICE_ID]


# ---------------------------------------------------------------------------
# ONNX Runtime providers
# ---------------------------------------------------------------------------


def build_ort_providers(
    device_id: str,
    probe: DeviceProbe | ProbeResult,
    *,
    experimental_amd: bool = False,
) -> list[tuple[str, dict[str, Any]]]:
    """Return the ONNX Runtime provider list for *device_id*.

    The result is what :class:`~core.backends.OnnxBackend` passes straight to
    ``ort.InferenceSession``: a list of ``(provider_name, options)`` tuples
    with ``device_id`` set per GPU provider and always ending in
    ``("CPUExecutionProvider", {})``.  A CPU device gives just that entry.
    Unknown providers in the probe list (e.g. ``AzureExecutionProvider``) are
    ignored; the AMD providers (``ROCMExecutionProvider``,
    ``DmlExecutionProvider``) are included only when ``experimental_amd`` is on
    (D-004).
    """
    result = _as_probe_result(probe)
    available = set(result.ort_providers) if result is not None else set()
    cpu_entry: tuple[str, dict[str, Any]] = (PROVIDER_CPU, {})
    if device_id == CPU_DEVICE_ID:
        return [cpu_entry]
    kind, index = _parse_device_id(device_id)
    if kind is None or index is None:
        return [cpu_entry]
    providers: list[tuple[str, dict[str, Any]]] = []
    if kind == "cuda":
        if PROVIDER_TENSORRT in available:
            providers.append((PROVIDER_TENSORRT, {"device_id": index}))
        if PROVIDER_CUDA in available:
            providers.append((PROVIDER_CUDA, {"device_id": index}))
    elif kind == "rocm":
        if experimental_amd and PROVIDER_ROCM in available:
            providers.append((PROVIDER_ROCM, {"device_id": index}))
    elif kind == "directml":
        if experimental_amd and PROVIDER_DIRECTML in available:
            providers.append((PROVIDER_DIRECTML, {"device_id": index}))
    providers.append(cpu_entry)
    return providers


# ---------------------------------------------------------------------------
# budgets and batch size
# ---------------------------------------------------------------------------


def _get_spec(slug_or_spec: str | ModelSpec) -> ModelSpec:
    if isinstance(slug_or_spec, ModelSpec):
        return slug_or_spec
    return registry.get(str(slug_or_spec))


def weights_estimate_mb(slug_or_spec: str | ModelSpec) -> float:
    """The measured RSS right after loading the weights (``loader.peak_rss_mb``)."""
    return float(_get_spec(slug_or_spec).loader.peak_rss_mb)


def activation_share_mb(slug_or_spec: str | ModelSpec) -> float:
    """The batch-1 peak minus the loaded-weights RSS: the share batching multiplies."""
    spec = _get_spec(slug_or_spec)
    return max(0.0, float(spec.runtime.peak_rss_mb) - float(spec.loader.peak_rss_mb))


def estimated_peak_mb(slug_or_spec: str | ModelSpec, batch_size: int = 1) -> float:
    """Estimated peak memory in MB for *batch_size* (DESIGN §6).

    ``runtime.peak_rss_mb`` was measured at batch 1.  Batching multiplies the
    activation share, not the weights::

        weights_mb    = spec.loader.peak_rss_mb      # measured RSS after load
        activation_mb = max(0, runtime.peak_rss_mb - weights_mb)
        estimate(b)   = runtime.peak_rss_mb + activation_mb * (b - 1)

    so ``estimate(1) == runtime.peak_rss_mb`` and the increment per extra
    batch item is the activation share (never the whole ``peak_rss_mb``).
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise ValueError(f"batch_size must be an int, got {batch_size!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    spec = _get_spec(slug_or_spec)
    base = float(spec.runtime.peak_rss_mb)
    activation = max(0.0, base - float(spec.loader.peak_rss_mb))
    return base + activation * (batch_size - 1)


@dataclass(frozen=True)
class BudgetCheck:
    """The outcome of :func:`budget_check` (ok / warn / refuse)."""

    slug: str
    device_id: str
    batch_size: int
    estimated_mb: float
    limit_mb: float | None
    available_mb: float | None
    status: BudgetStatus
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def warn(self) -> bool:
        return self.status == "warn"

    @property
    def refuse(self) -> bool:
        return self.status == "refuse"


def _find_gpu(result: ProbeResult | None, entry: DeviceEntry) -> GpuInfo | None:
    if result is None:
        return None
    for gpu in result.gpus:
        if gpu.device_id == entry.id:
            return gpu
    return None


def budget_check(
    slug: str | ModelSpec,
    device_id: str,
    batch_size: int,
    *,
    ram_budget_mb: float | None,
    device_list: DeviceList,
    probe: DeviceProbe | ProbeResult | None = None,
) -> BudgetCheck:
    """Compare the estimated peak against the RAM budget / free VRAM.

    CPU: the budget is the user's ``ram_budget_mb`` (warn) and the available
    RAM is the hard ceiling (refuse).  GPU: the budget is the selected GPU's
    free VRAM (warn) and its total VRAM is the hard ceiling (refuse).  Over
    the budget needs confirmation (DESIGN §12); over the available memory is
    refused.  An unavailable or disabled device is refused.
    """
    spec = _get_spec(slug)
    estimated = estimated_peak_mb(spec, batch_size)
    result = _as_probe_result(probe)
    entry = device_list.get(device_id)

    def check(
        status: BudgetStatus,
        limit: float | None,
        available: float | None,
        message: str,
    ) -> BudgetCheck:
        return BudgetCheck(
            slug=spec.slug,
            device_id=device_id,
            batch_size=batch_size,
            estimated_mb=estimated,
            limit_mb=limit,
            available_mb=available,
            status=status,
            message=message,
        )

    if entry is None:
        return check("refuse", None, None, f"device {device_id!r} is not in the device list")
    if not entry.available:
        return check(
            "refuse", None, None, f"device {device_id!r} is not available on this machine"
        )
    if not entry.enabled:
        return check("refuse", None, None, f"device {device_id!r} is disabled")

    if entry.is_cpu:
        limit = float(ram_budget_mb) if ram_budget_mb is not None else None
        available = (
            float(result.ram_available_mb)
            if result is not None
            else float(device_list.ram_available_mb)
        )
        if available <= 0.0:
            return check(
                "warn",
                limit,
                None,
                f"available RAM is unknown; estimated peak {estimated:.0f} MB cannot be checked",
            )
        if estimated > available:
            return check(
                "refuse",
                limit,
                available,
                f"estimated peak {estimated:.0f} MB exceeds available RAM {available:.0f} MB",
            )
        if limit is not None and estimated > limit:
            return check(
                "warn",
                limit,
                available,
                f"estimated peak {estimated:.0f} MB exceeds the RAM budget {limit:.0f} MB "
                "(needs confirmation)",
            )
        return check("ok", limit, available, "")

    gpu = _find_gpu(result, entry)
    free_mb = (
        gpu.vram_free_mb
        if gpu is not None and gpu.vram_free_mb is not None
        else entry.vram_free_mb
    )
    total_mb = (
        gpu.vram_total_mb
        if gpu is not None and gpu.vram_total_mb is not None
        else entry.vram_mb
    )
    if free_mb is None and total_mb is None:
        return check(
            "warn",
            None,
            None,
            f"VRAM is unknown for {device_id!r}; estimated peak {estimated:.0f} MB cannot be checked",
        )
    limit = float(free_mb) if free_mb is not None else None
    available = float(total_mb) if total_mb is not None else None
    if available is not None and estimated > available:
        return check(
            "refuse",
            limit,
            available,
            f"estimated peak {estimated:.0f} MB exceeds {device_id!r} total VRAM {available:.0f} MB",
        )
    if limit is not None and estimated > limit:
        return check(
            "warn",
            limit,
            available,
            f"estimated peak {estimated:.0f} MB exceeds {device_id!r} free VRAM {limit:.0f} MB "
            "(needs confirmation)",
        )
    return check("ok", limit, available, "")


def clamp_batch_size(
    slug: str | ModelSpec,
    device_id: str,
    requested: int,
    *,
    ram_budget_mb: float | None,
    device_list: DeviceList,
    probe: DeviceProbe | ProbeResult | None = None,
) -> int:
    """Largest batch size <= *requested* that passes :func:`budget_check`.

    Default 1, per model; never below 1.  A spec whose
    ``batching.supported`` is false is pinned to 1.  The search is a binary
    search because :func:`estimated_peak_mb` is monotone in the batch size.
    """
    spec = _get_spec(slug)
    if isinstance(requested, bool) or not isinstance(requested, int):
        try:
            requested = int(requested)
        except (TypeError, ValueError):
            return DEFAULT_BATCH_SIZE
    if requested < 1:
        return DEFAULT_BATCH_SIZE
    if not spec.batching.supported:
        return DEFAULT_BATCH_SIZE
    if requested == 1:
        return DEFAULT_BATCH_SIZE
    result = _as_probe_result(probe)

    def passes(batch_size: int) -> bool:
        return budget_check(
            spec,
            device_id,
            batch_size,
            ram_budget_mb=ram_budget_mb,
            device_list=device_list,
            probe=result,
        ).ok

    if passes(requested):
        return requested
    best = DEFAULT_BATCH_SIZE
    low, high = DEFAULT_BATCH_SIZE, requested - 1
    while low <= high:
        middle = (low + high) // 2
        if passes(middle):
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    return max(DEFAULT_BATCH_SIZE, best)


# ---------------------------------------------------------------------------
# scheduling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScheduledModel:
    """One model and the device it is pinned to."""

    slug: str
    device_id: str


@dataclass(frozen=True)
class ScheduleGroup:
    """One worker's queue: a device (concurrent) or the single serial queue."""

    device_id: str | None
    models: tuple[ScheduledModel, ...]


@dataclass(frozen=True)
class SchedulePlan:
    """The schedule returned by :func:`schedule` (no locks, no threads)."""

    mode: str
    groups: tuple[ScheduleGroup, ...]

    @property
    def assignments(self) -> tuple[ScheduledModel, ...]:
        """Every (slug, device) in execution order."""
        return tuple(model for group in self.groups for model in group.models)

    def device_of(self, slug: str) -> str:
        for model in self.assignments:
            if model.slug == slug:
                return model.device_id
        raise KeyError(slug)


def schedule(
    placement_map: Mapping[str, str | Sequence[str]],
    device_list: DeviceList,
    *,
    mode: str = "concurrent",
) -> SchedulePlan:
    """Build a concurrent or serial plan from a placement map.

    ``placement_map`` maps slug → ordered preference list (the config's
    ``hardware.placement``); a plain device id is accepted too.  Each model
    is pinned with :func:`resolve_device`.

    * ``concurrent`` — one group per device with its models pinned; devices
      in device-list order, models by slug.
    * ``serial`` — one queue in slug order; each entry keeps its pinned
      device.

    The device locks themselves belong to subplan 09's ``InferenceEngine``.
    """
    if mode not in ("concurrent", "serial"):
        raise ValueError(f"mode must be 'concurrent' or 'serial', got {mode!r}")
    resolved: dict[str, str] = {}
    for slug in sorted(placement_map):
        resolved[str(slug)] = resolve_device(placement_map[slug], device_list)
    if mode == "serial":
        models = tuple(ScheduledModel(slug, resolved[slug]) for slug in sorted(resolved))
        return SchedulePlan(mode="serial", groups=(ScheduleGroup(device_id=None, models=models),))
    order = {entry.id: position for position, entry in enumerate(device_list.entries)}
    buckets: dict[str, list[str]] = {}
    for slug in sorted(resolved):
        buckets.setdefault(resolved[slug], []).append(slug)
    groups: list[ScheduleGroup] = []
    for device_id in sorted(buckets, key=lambda device: (order.get(device, len(order)), device)):
        models = tuple(ScheduledModel(slug, device_id) for slug in buckets[device_id])
        groups.append(ScheduleGroup(device_id=device_id, models=models))
    return SchedulePlan(mode="concurrent", groups=tuple(groups))


# ---------------------------------------------------------------------------
# experimental AMD (D-004)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AmdBugReport:
    """The report passed to the D-004 bug-report hook on an AMD load failure."""

    slug: str
    device_id: str
    error: str
    message: str


class ExperimentalAmdLoadError(RuntimeError):
    """Raised after the bug-report hook ran; there is no silent CPU fallback."""

    def __init__(self, report: AmdBugReport) -> None:
        super().__init__(report.message)
        self.report = report


def default_amd_bug_report_hook(report: AmdBugReport) -> None:
    """Default D-004 hook: log the bug-report request (the GUI shows the dialog)."""
    logger.warning("%s", report.message)


def handle_load_failure(
    slug: str,
    device_id: str,
    error: BaseException | str,
    *,
    device_list: DeviceList,
    hook: Callable[[AmdBugReport], None] | None = None,
) -> None:
    """Handle a backend load failure on *device_id* (D-004).

    On an experimental AMD device the named bug-report hook is called and
    :class:`ExperimentalAmdLoadError` is raised — there is **no** silent CPU
    fallback.  On any other device the failure is re-raised unchanged and the
    hook is not called.
    """
    entry = device_list.get(device_id)
    if isinstance(error, BaseException):
        error_text = f"{type(error).__name__}: {error}"
    else:
        error_text = str(error)
    if entry is not None and entry.experimental and entry.kind in AMD_KINDS:
        report = AmdBugReport(
            slug=str(slug),
            device_id=str(device_id),
            error=error_text,
            message=(
                f"{slug}: failed to load on experimental AMD device {device_id} "
                f"({error_text}). Please file a bug report; no CPU fallback was attempted."
            ),
        )
        (hook if hook is not None else default_amd_bug_report_hook)(report)
        if isinstance(error, BaseException):
            raise ExperimentalAmdLoadError(report) from error
        raise ExperimentalAmdLoadError(report)
    if isinstance(error, BaseException):
        raise error
    raise RuntimeError(f"{slug}: load failed on {device_id}: {error_text}")
