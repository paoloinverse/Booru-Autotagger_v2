#!/usr/bin/env python3
"""Print the live hardware probe report for the Booru Dataset Tagger.

Runs the real :class:`SystemDeviceProbe` (torch / onnxruntime / psutil are
imported lazily inside the probe), prints CPU cores, RAM, GPUs, the ORT
providers, the device list with ``experimental_amd`` off and on, and the
placement suggestion for all 17 models.  The GPU paths are **untested here**
(no GPU in this sandbox, D-025); on a GPU machine this script is the first
step of the manual GPU check in DESIGN §6.

Always exits 0: the report is diagnostic, not a gate.

Usage::

    python scripts/device_check.py
    python scripts/device_check.py --timeout 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from booru_dataset_tagger import __version__  # noqa: E402
from booru_dataset_tagger.core import devices, registry  # noqa: E402


def _format_mb(value: float | None) -> str:
    if value is None:
        return "unknown"
    return f"{value:.0f} MB ({value / 1024:.1f} GB)"


def _print_probe(result: devices.ProbeResult) -> None:
    physical = result.cpu_physical if result.cpu_physical is not None else "unknown"
    print("hardware probe:")
    print(f"  cpu_logical: {result.cpu_logical}")
    print(f"  cpu_physical: {physical}")
    print(f"  default_cpu_threads: {result.cpu_threads_default}")
    print(f"  ram_total: {_format_mb(result.ram_total_mb)}")
    print(f"  ram_available: {_format_mb(result.ram_available_mb)}")
    providers = ", ".join(result.ort_providers) if result.ort_providers else "(none)"
    print(f"  ort_providers: {providers}")
    if not result.gpus:
        print("  gpus: none")
    else:
        print(f"  gpus: {len(result.gpus)}")
        for gpu in result.gpus:
            print(
                f"    {gpu.device_id:12s} kind={gpu.kind:8s} name={gpu.name!r} "
                f"vram_total={_format_mb(gpu.vram_total_mb)} "
                f"vram_free={_format_mb(gpu.vram_free_mb)}"
            )


def _print_device_list(title: str, device_list: devices.DeviceList) -> None:
    print(f"{title}: experimental_amd={device_list.experimental_amd}")
    for entry in device_list.entries:
        state = "enabled" if entry.enabled else "disabled"
        vram = ""
        if entry.vram_mb is not None:
            vram = f" vram={_format_mb(entry.vram_mb)}"
        if entry.vram_free_mb is not None:
            vram += f" free={_format_mb(entry.vram_free_mb)}"
        print(
            f"  {entry.id:12s} kind={entry.kind:8s} priority={entry.priority} "
            f"{state:8s} available={entry.available} label={entry.label!r}{vram}"
        )


def _print_placements(device_list: devices.DeviceList) -> None:
    print(f"placement suggestions (experimental_amd={device_list.experimental_amd}):")
    for slug in registry.all_slugs():
        suggestion = registry.suggested_device(slug)
        placement = devices.suggest_placement(slug, device_list)
        print(f"  {slug:35s} {suggestion:6s} {placement}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="nvidia-smi subprocess timeout in seconds (default: 5)",
    )
    args = parser.parse_args(argv)

    print(f"booru-dataset-tagger {__version__} — device check")
    probe = devices.SystemDeviceProbe(subprocess_timeout=args.timeout)
    result = probe.probe()
    _print_probe(result)

    default_list = devices.DeviceList.from_probe(result, experimental_amd=False)
    experimental_list = devices.DeviceList.from_probe(result, experimental_amd=True)
    _print_device_list("device list (experimental AMD off)", default_list)
    _print_device_list("device list (experimental AMD on)", experimental_list)
    _print_placements(default_list)
    print("device_check: OK (exit 0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
